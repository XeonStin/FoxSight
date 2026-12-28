import csv
import json
import math
from pathlib import Path
from datetime import datetime
from queue import Queue, Empty, Full
from threading import Thread, Event
from time import perf_counter

import cv2 as cv

from camera_picker import stream_summary
from smoothing import Filters
from tracking import Tracker, angles, neutral, overlay, ROOT

DATA = ROOT / 'sessions'
STEPS = [(10, '正视屏幕，保持静止'), (16, '慢慢向左转头，再回正'), (22, '慢慢向右转头，再回正'),
         (30, '较快左右转头，幅度以舒适为准'), (38, '缓慢抬头、低头，再回正'),
         (46, '左右侧倾，耳朵靠近肩膀'), (54, '自然小幅扫视，模拟查看仪表'), (60, '回到正中，保持静止')]


def cue(t):
    for end, text in STEPS:
        if t < end:
            return f'{text}  ·  {end - int(t)} 秒'
    return '已完成'


def recording_fps(info):
    """Measured source frame rate, falling back to 60 for old mock info dicts."""
    value = info.get('fps') if isinstance(info, dict) else None
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return 60.
    return fps if math.isfinite(fps) and fps > 0 else 60.


class Recording:
    def __init__(self, info, lock, center):
        DATA.mkdir(exist_ok=True)
        self.folder = DATA / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.folder.mkdir()
        fps = recording_fps(info)
        self.fps = fps
        requested = info.get('requested_fps', 60) if isinstance(info, dict) else 60
        self.meta = dict(camera=info, settings=lock, center=center.tolist(), script=STEPS,
                         timestamps='camera frame_time for ordinary cameras, host perf_counter after read for PS3 Eye, seconds',
                         fps=fps, requested_fps=requested)
        self.writer = cv.VideoWriter(str(self.folder / 'raw.avi'), cv.VideoWriter_fourcc(*'MJPG'), fps, (640, 480), False)
        if not self.writer.isOpened():
            raise OSError('无法创建灰度 MJPEG 文件，请检查磁盘和路径')
        self.file = (self.folder / 'frames.csv').open('w', newline='', encoding='utf8')
        self.csv = csv.writer(self.file)
        self.csv.writerow(['frame', 'time_s'])
        self.count = 0
        self.start = None

    def append(self, t, gray):
        if self.start is None:
            self.start = t
        self.writer.write(gray)
        self.csv.writerow([self.count, f'{t - self.start:.9f}'])
        self.count += 1
        return t - self.start

    def close(self, complete):
        self.writer.release()
        self.file.close()
        self.meta.update(frames=self.count, complete=complete)
        (self.folder / 'session.json').write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding='utf8')


def read_camera(output, stop, lock_request, camera_id='ps3eye'):
    from cameras import open_camera
    cam = None
    try:
        cam = open_camera(camera_id or 'ps3eye')
        lock, info = None, cam.info
        next_info = 0.
        while not stop.is_set():
            if lock is None and lock_request.is_set():
                lock = cam.lock(warmup_seconds=0)
                info = cam.info
                next_info = 0.
            frame = cam.read()
            t = getattr(cam, 'frame_time', None)
            if not isinstance(t, (int, float)):
                t = perf_counter()
            # Automatic exposure can change the source rate after warm-up.
            if camera_id != 'ps3eye' and t >= next_info:
                info = cam.info
                next_info = t + 1.
            if frame.shape != (480, 640) or frame.dtype.name != 'uint8':
                raise ValueError('摄像头没有返回 640×480 灰度帧')
            output.put_nowait((t, frame, info, lock))
    except Exception as exc:
        if isinstance(exc, Full):
            exc = RuntimeError('处理队列已满；请关闭关键点叠加或其他高占用程序再试')
        while not stop.is_set():
            try:
                output.put(exc, timeout=.2)
                break
            except Full:
                continue
    finally:
        if cam is not None:
            cam.close()


def live(ui, commands, stop, draw, camera_id='ps3eye'):
    camera_id = camera_id or 'ps3eye'
    tracker = Tracker()
    bank = Filters()
    frames, request = Queue(40), Event()
    # Keep the 3-argument call shape used by older tests and test doubles.
    args = (frames, stop, request) if camera_id == 'ps3eye' else (frames, stop, request, camera_id)
    thread = Thread(target=read_camera, args=args, daemon=True)
    thread.start()
    rec = center = calibration = start = None
    shown = fps = count = 0
    last_info = summary = None
    try:
        while not stop.is_set():
            try:
                item = frames.get(timeout=.5)
            except Empty:
                if not thread.is_alive():
                    raise RuntimeError('摄像头线程已停止')
                continue
            if isinstance(item, Exception):
                raise item
            t, gray, info, lock = item
            if info is not last_info:
                text = stream_summary(info)
                if text and text != summary:
                    ui.event('camera', text)
                    summary = text
                last_info = info
            if start is None:
                start = timer = t
            count += 1
            if t - timer >= .75:
                fps, count, timer = count / (t - timer), 0, t
            if t - start >= 2 and lock is None and not request.is_set():
                request.set()
            if lock is not None and not getattr(ui, 'locked', False):
                ui.locked = True
                ui.event('ready', lock.get('status', '曝光状态未知'))
            if not commands.empty():
                command = commands.get()
                if command == 'center' and rec is None and lock is not None:
                    center, calibration, samples, total = None, t, [], 0
                elif command == 'record' and center is not None and rec is None:
                    rec = Recording(info, lock, center)
            pose = tracker.update(gray, t) if draw.is_set() or calibration is not None else None
            text = '正在预热摄像头…' if lock is None else '请正视屏幕，点击「校准」' if center is None else '校准完成，可以开始录制'
            if calibration is not None:
                total += 1
                if pose.rotation is not None:
                    samples.append(pose.rotation)
                text = f'正视屏幕，保持静止  ·  {max(0, 2 - t + calibration):.1f} 秒'
                if t - calibration >= 2:
                    calibration = None
                    try:
                        center = neutral(samples, total)
                        bank = Filters()
                        ui.event('centered', '已设为正前方')
                    except ValueError as exc:
                        ui.event('retry', str(exc))
            elapsed = 0.
            if rec is not None:
                elapsed = rec.append(t, gray)
                text = cue(elapsed)
                if elapsed >= 60:
                    rec.close(True)
                    ui.event('session', rec.folder)
                    rec = None
                    break
            filtered = None
            if pose is not None and pose.rotation is not None and center is not None:
                filtered = bank.step(t, angles(pose.rotation, center))[2]
            if t - shown >= 1/30:
                shown = t
                image = overlay(gray, pose, filtered) if pose is not None else gray
                ui.frame(image, text, fps, elapsed)
    finally:
        stop.set()
        thread.join(3)
        if rec is not None:
            rec.close(False)
            ui.event('session', rec.folder)


def times(folder):
    with (Path(folder) / 'frames.csv').open(encoding='utf8') as file:
        values = [float(row['time_s']) for row in csv.DictReader(file)]
    if not values or any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError('录制不完整或时间戳无效')
    return values


def replay(ui, folder, stop):
    ts = times(folder)
    cap = cv.VideoCapture(str(folder / 'raw.avi'))
    start = perf_counter()
    try:
        for t in ts:
            ok, frame = cap.read()
            if not ok:
                raise OSError('找不到原片或视频提前结束')
            if stop.wait(max(0., start + t - perf_counter())):
                break
            ui.frame(frame, cue(t), (len(ts)-1) / max(ts[-1], .01), t)
    finally:
        cap.release()

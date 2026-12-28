"""Replay the same capture for each backend. Export only after the measured pass."""
import csv
import json
from datetime import datetime
from time import perf_counter, process_time

import cv2 as cv
import numpy as np
import psutil
import pynvml as nv
from PIL import Image, ImageDraw, ImageFont

from recording import times
from smoothing import Filters, NAMES
from tracking import Tracker, angles, neutral, overlay

AXES = ('yaw', 'pitch', 'roll')


class Resources:
    def __init__(self):
        self.proc = psutil.Process()
        self.rss, self.gpu, self.vram = [], [], []
        self.handle = None
        try:
            nv.nvmlInit()
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
        except nv.NVMLError:
            pass

    def sample(self):
        self.rss.append(self.proc.memory_info().rss / 2**20)
        if self.handle is not None:
            try:
                self.gpu.append(nv.nvmlDeviceGetUtilizationRates(self.handle).gpu)
                self.vram.append(nv.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20)
            except nv.NVMLError:
                pass

    def close(self):
        if self.handle is not None:
            nv.nvmlShutdown()


def lag_ms(t, raw, smooth):
    # Estimate relative lag on active segments; do not bridge long tracking gaps.
    valid = np.isfinite(raw[:, 0]) & (t >= 10) & (t <= 54)
    tv = t[valid]
    if len(tv) < 30:
        return None
    x = raw[valid]
    if np.ptp(x, axis=0).max() < 5:
        return None
    keep = (tv > tv[0] + .25) & (np.diff(tv, prepend=tv[0]) < .08)
    for i in np.flatnonzero(np.diff(tv) > .08):
        keep &= (tv <= tv[i]) | (tv > tv[i+1] + .25)
    if keep.sum() < 20:
        return None
    target = smooth[valid][keep]
    scores = []
    for ms in range(0, 251, 5):
        shifted = np.stack([np.interp(tv[keep] - ms/1000, tv, axis) for axis in x.T], axis=1)
        scores.append(np.mean((shifted - target)**2))
    return int(np.argmin(scores)) * 5


def metrics(t, data):
    valid = np.isfinite(data[:, 0, 0])
    still = valid & (t >= 2) & (t < 9.5)
    end = valid & (t >= 56)
    results = {}
    for i, name in enumerate(NAMES):
        series = data[:, i]
        jitter = np.std(series[still], axis=0).tolist() if still.sum() >= 10 else None
        drift = np.median(series[end], axis=0).tolist() if end.sum() >= 10 else None
        results[name] = dict(jitter_deg=jitter, return_offset_deg=drift,
                             lag_ms=lag_ms(t, data[:, 0], series))
    return results


def render_plot(path, t, data):
    image = Image.new('RGB', (1500, 850), '#101b26')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('segoeui.ttf', 19)
    colors = ['#8394a4', '#fdb46e', '#46e6bb', '#ae9afa']
    for i, name in enumerate(NAMES):
        draw.text((100 + i*255, 15), name, font=font, fill=colors[i])
    for j, axis in enumerate(AXES):
        y = 170 + 252*j
        draw.text((12, y-111), axis + ' (deg)', font=font)
        limit = max(10, 5*np.ceil(np.nanmax(abs(data[:, :, j])) / 5))
        for v in (-limit, 0, limit):
            line_y = y - v * 95 / limit
            draw.line((95, line_y, 1470, line_y), '#394956')
            draw.text((35, line_y-9), f'{v:g}', font=font)
        for sec in range(0, int(t[-1])+1, 5):
            x = 95 + 1375 * sec / t[-1]
            draw.line((x, y-95, x, y+95), '#253543')
            draw.text((x-12, y+98), f'{sec}s', font=font)
        for i, color in enumerate(colors):
            points = []
            for time, angle in zip(t, data[:, i, j]):
                if not np.isfinite(angle):
                    if len(points) > 1:
                        draw.line(points, color, 2)
                    points = []
                else:
                    points.append((95 + 1375*time/t[-1], y - 95*angle/limit))
            if len(points) > 1:
                draw.line(points, color, 2)
    image.save(path)


def export(folder, out, t, poses, costs, data, stop):
    cap = cv.VideoCapture(str(folder / 'raw.avi'))
    video = cv.VideoWriter(str(out / 'overlay.avi'), cv.VideoWriter_fourcc(*'MJPG'), (len(t)-1)/t[-1], (640, 480))
    try:
        if not video.isOpened():
            raise OSError('无法写入叠加视频')
        with (out / 'angles.csv').open('w', newline='', encoding='utf8') as file:
            writer = csv.writer(file)
            writer.writerow(['time_s', 'source', 'quality', 'lost', 'detected', 'inference_ms', 'track_ms'] +
                            [f'{name}_{axis}' for name in NAMES for axis in AXES])
            for time, pose, cost, values in zip(t, poses, costs, data):
                if stop.is_set():
                    raise InterruptedError
                ok, frame = cap.read()
                if not ok:
                    raise OSError('叠加时视频提前结束')
                missing = pose.rotation is None
                writer.writerow([time, pose.source, pose.confidence, int(missing), int(pose.detected),
                                 pose.inference_ms, cost, *values.ravel()])
                video.write(overlay(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), pose, None if missing else values[2]))
    finally:
        video.release()
        cap.release()
    render_plot(out / 'angles.png', t, data)


def run_one(folder, out, t, model, device, progress, stop):
    tracker = Tracker(model, device)
    cap = cv.VideoCapture(str(folder / 'raw.avi'))
    resources = Resources()
    poses, costs, decode_costs = [], [], []
    try:
        if not cap.isOpened():
            raise OSError('原片无法打开')
        # Warm up only the landmark session. All runs begin with an empty tracker.
        for _ in range(3):
            tracker.landmarker.predict(np.zeros((480, 640), np.uint8), (170, 65, 300, 350))
        begin, cpu = perf_counter(), process_time()
        for i, ts in enumerate(t):
            if stop.is_set():
                raise InterruptedError
            decode_start = perf_counter()
            ok, image = cap.read()
            decode_costs.append((perf_counter() - decode_start)*1000)
            if not ok:
                raise OSError(f'视频提前结束：只读到 {i} / {len(t)} 帧')
            start = perf_counter()
            pose = tracker.update(cv.cvtColor(image, cv.COLOR_BGR2GRAY), ts)
            costs.append((perf_counter() - start)*1000)
            poses.append(pose)
            if i % 30 == 0:
                resources.sample()
                progress(f'跟踪 {i + 1} / {len(t)}')
        elapsed, used = perf_counter() - begin, process_time() - cpu
        if cap.read()[0]:
            raise ValueError('视频帧数多于时间戳数量')
    finally:
        cap.release()
        resources.close()
    calibration = [p.rotation for p, ts in zip(poses, t) if ts < 2 and p.rotation is not None]
    lost = sum(p.rotation is None for p in poses) / len(t) * 100
    try:
        center = neutral(calibration, int((t < 2).sum()))
    except ValueError as exc:
        raise ValueError(f'首两秒校准失败：{exc}；全片丢跟踪 {lost:.1f}%') from exc
    bank = Filters()
    data = np.full((len(t), 4, 3), np.nan)
    filter_start = perf_counter()
    for i, pose in enumerate(poses):
        if pose.rotation is not None:
            data[i] = bank.step(t[i], angles(pose.rotation, center))
    filter_ms = (perf_counter() - filter_start) * 1000 / len(t)
    inference = [p.inference_ms for p in poses if p.inference_ms is not None]
    report = dict(model=model, device=device, frames=len(t), lost_pct=lost,
                  inference_count=len(inference), inference_mean_ms=np.mean(inference),
                  detection_count=sum(p.detected for p in poses), track_mean_ms=np.mean(costs),
                  track_p95_ms=np.percentile(costs, 95), over_budget_frames=int(np.sum(np.array(costs) > 1000/60)),
                  filter_bank_ms=filter_ms,
                  decode_ms=np.mean(decode_costs), decode_track_fps=len(t)/elapsed, cpu_cores=used/elapsed,
                  process_peak_mib=max(resources.rss), gpu_system_pct=float(np.mean(resources.gpu)) if resources.gpu else None,
                  vram_system_peak_mib=max(resources.vram, default=None), filters=metrics(t, data))
    progress('绘图并导出叠加视频')
    export(folder, out, t, poses, costs, data, stop)
    return report


def summary(report):
    def fmt(v):
        if v is None:
            return '—'
        if isinstance(v, list):
            return ' / '.join(fmt(x) for x in v)
        return f'{v:.2f}'
    text = [f"视频：{report['frames']} 帧，实收 {report['capture_fps']:.2f} FPS，超过 25 ms 间隔 {report['gaps']} 次。",
            '角度顺序：偏航 / 俯仰 / 翻滚。静止抖动为标准差，回中为末段相对零位的中位数。',
            '滞后只比较滤波与未滤波信号，不代表相机到游戏延迟。— 表示样本不足。',
            'CPU 为进程等效满载逻辑核数；GPU 和显存是整张 NVIDIA 卡的采样值，并非进程独占。']
    for key, r in report['runs'].items():
        text.append('\n' + key)
        if 'error' in r:
            text.append(r['error'])
            continue
        text += [f"丢跟踪 {r['lost_pct']:.2f}% ｜ 解码+跟踪 {r['decode_track_fps']:.1f} FPS ｜ 跟踪均值/P95 {r['track_mean_ms']:.2f}/{r['track_p95_ms']:.2f} ms",
                 f"解码 {r['decode_ms']:.2f} ms/帧 ｜ 关键点推理 {r['inference_count']} 次，平均 {r['inference_mean_ms']:.2f} ms ｜ 三滤波合计 {r['filter_bank_ms']:.3f} ms/帧",
                 f"CPU {r['cpu_cores']:.2f} 核 ｜ 进程内存峰值 {r['process_peak_mib']:.0f} MiB ｜ GPU {fmt(r['gpu_system_pct'])}% ｜ 显存峰值 {fmt(r['vram_system_peak_mib'])} MiB"]
        if 'over_budget_frames' in r:
            text.append(f"跟踪耗时超过 60 FPS 帧预算（16.67 ms）：{r['over_budget_frames']} / {r['frames']} 帧；不等于实际丢帧。")
        for name, m in r['filters'].items():
            text.append(f"{name:10s} 抖动 {fmt(m['jitter_deg'])}° ｜ 回中 {fmt(m['return_offset_deg'])}° ｜ 估计滞后 {fmt(m['lag_ms'])} ms")
    return '\n'.join(text)


def benchmark(ui, folder, stop):
    t = np.array(times(folder))
    if t[-1] < 9.5:
        raise ValueError('请至少完成最初的静止段，再开始分析')
    dest = folder / datetime.now().strftime('analysis-%Y%m%d-%H%M%S-%f')
    dest.mkdir()
    report = dict(frames=len(t), capture_fps=(len(t)-1)/t[-1], gaps=int(sum(np.diff(t) > .025)), runs={})
    for k, (model, device) in enumerate([('osf','cpu'), ('mp','cpu'), ('osf','gpu'), ('mp','gpu')], 1):
        name = model + '-' + device
        out = dest / name
        out.mkdir()
        def progress(text):
            ui.event('progress', f'{k}/4   {name}   ·   {text}')
        progress('加载模型')
        try:
            report['runs'][name] = run_one(folder, out, t, model, device, progress, stop)
        except InterruptedError:
            return
        except Exception as exc:
            report['runs'][name] = {'error': str(exc)}
        (dest / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        (dest / 'report.txt').write_text(summary(report), encoding='utf-8-sig')
    ui.event('report', dest)

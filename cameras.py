"""Windows camera selection and low-latency capture. Listing devices does not stream."""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from threading import Condition, Thread
from time import perf_counter

import cv2 as cv
import numpy as np

from camera import CameraError, CameraTimeoutError


@dataclass(frozen=True)
class Device:
    id: str
    label: str
    index: int = -1
    backend: int = 0


PS3 = Device('ps3eye', 'PS3 Eye · WinUSB / opentrack')
BACKENDS = ((cv.CAP_DSHOW, 'DirectShow'), (cv.CAP_MSMF, 'Media Foundation'))


def devices():
    # The backend-specific index is only valid for this particular enumeration.
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except (ImportError, OSError):
        return [PS3]  # Existing PS3 Eye source installs can still run before Setup.cmd.
    result = []
    for backend, label in BACKENDS:
        try:
            entries = enumerate_cameras(backend)
        except (RuntimeError, OSError, NotImplementedError):
            continue
        for entry in entries:
            name = entry.name or 'Camera'
            if (entry.vid, entry.pid) == (0x1415, 0x2000) or name == 'PS3 Eye Universal':
                continue
            # Avoid persisting USB serial numbers. Some virtual cameras have no path.
            key = (entry.path or name).casefold().encode('utf8')
            device_id = f'{backend}:{sha256(key).hexdigest()[:24]}'
            result.append(Device(device_id, f'{name} · {label} #{entry.index + 1}', entry.index, backend))
    return result + [PS3]


def open_camera(camera_id='ps3eye'):
    if camera_id == PS3.id:
        from camera import Camera
        return Camera()
    matches = [item for item in devices() if item.id == camera_id]
    if len(matches) != 1:
        raise CameraError('所选摄像头已断开或无法唯一识别，请刷新列表并重新选择。')
    return Webcam(matches[0])


def gray_frame(image):
    """Keep the tracker/recorder geometry without stretching widescreen faces."""
    if image is None or not image.size or image.dtype != np.uint8:
        raise CameraError('摄像头返回了空画面或不支持的像素格式。')
    h, w = image.shape[:2]
    width, height = min(w, h * 4 // 3), min(h, w * 3 // 4)
    x, y = (w - width) // 2, (h - height) // 2
    crop = image[y:y+height, x:x+width]
    if crop.ndim == 3 and crop.shape[2] in (3, 4):
        crop = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    elif crop.ndim != 2:
        raise CameraError('不支持的摄像头像素格式，请换用另一种采集方式。')
    if crop.shape != (480, 640):
        crop = cv.resize(crop, (640, 480), interpolation=cv.INTER_AREA if width > 640 else cv.INTER_LINEAR)
    return np.ascontiguousarray(crop)


class Webcam:
    """One capture owner and a replaceable one-frame slot, never a FIFO."""
    def __init__(self, device):
        self.device = device
        self.condition = Condition()
        self.closed = False
        self.latest = self.error = self.frame_time = None
        self.release_error = None
        self.times = deque(maxlen=45)
        self.size = (0, 0)
        self.worker = Thread(target=self._capture, name='webcam', daemon=True)
        self.worker.start()

    def _capture(self):
        cap = None
        try:
            if self.closed:
                return
            cap = cv.VideoCapture(self.device.index, self.device.backend)
            if not cap.isOpened():
                raise CameraError('无法打开摄像头。请检查 Windows 相机隐私权限、设备占用或换用另一种采集方式。')
            # Requests only: keep the driver's negotiated format and exposure settings.
            for setting, value in ((cv.CAP_PROP_FRAME_WIDTH, 640), (cv.CAP_PROP_FRAME_HEIGHT, 480),
                                   (cv.CAP_PROP_FPS, 60)):
                if self.closed:
                    return
                cap.set(setting, value)
            while not self.closed:
                ok, image = cap.read()
                t = perf_counter()
                if not ok or image is None:
                    raise CameraError('摄像头无画面或已断开。请检查占用、重新连接或换用另一种采集方式。')
                with self.condition:
                    self.size = image.shape[:2]
                    self.latest = (t, image)
                    self.times.append(t)
                    self.condition.notify()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception as exc:
                    self.release_error = exc

    def read(self, timeout=2.):
        with self.condition:
            if not self.condition.wait_for(lambda: self.latest is not None or self.closed or self.error, timeout):
                raise CameraTimeoutError('等待摄像头画面超时，请检查设备或换用另一种采集方式。')
            if self.error:
                raise self.error
            if self.closed:
                raise CameraError('摄像头已关闭。')
            self.frame_time, image = self.latest
            self.latest = None
        return gray_frame(image)

    @property
    def info(self):
        with self.condition:
            h, w = self.size
            stamps = tuple(self.times)
        # Average over real captures; burst delivery can bias single-frame estimates.
        duration = stamps[-1] - stamps[0] if stamps else 0.
        fps = round((len(stamps) - 1) / duration, 2) if duration > .05 else 0.
        return dict(name=self.device.label, source_width=w, source_height=h, fps=fps,
                    width=640, height=480, requested_fps=60)

    def lock(self, warmup_seconds=.6):
        if warmup_seconds:
            self.read(timeout=6.)
            start = perf_counter()
            while perf_counter() - start < warmup_seconds:
                self.read()
        return {'status': self.status(), 'fps': self.info['fps']}

    def status(self):
        info = self.info
        return f"{info['source_width']}×{info['source_height']} · {info['fps']:.1f} FPS · 驱动曝光"

    def close(self):
        with self.condition:
            self.closed = True
            self.latest = None
            self.condition.notify_all()
        # DirectShow must be released on its owner thread, not concurrently with read().
        self.worker.join(timeout=1.)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        # The flight session may immediately hand off to another capture backend.
        if self.worker.is_alive():
            raise CameraError('摄像头驱动尚未释放，请稍后重试。')
        if self.release_error is not None:
            raise CameraError('摄像头释放失败，请检查设备。') from self.release_error

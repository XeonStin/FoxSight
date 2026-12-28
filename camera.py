"""Sony PS3 Eye (USB VID:PID 1415:2000) 摄像头封装。

要求 PS3 Eye 的视频接口绑定 WinUSB，不依赖 DirectShow 或 CLEye SDK。
复用已安装的 opentrack PS3 Eye helper（ps3eye-subprocess.exe，
使用 libusb 的 WinUSB 后端），通过其固定布局的命名共享内存取流。

只打开 helper，由 helper 按 VID/PID=1415:2000 打开 PS3 Eye；
不调用其他摄像头 API，不修改驱动或系统设置。
"""

from __future__ import annotations

import copy
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np


WIDTH = 640
HEIGHT = 480
FPS = 60
CHANNELS = 1
FRAME_BYTES = WIDTH * HEIGHT

# 与 opentrack video-ps3eye/shm-layout.hpp 及 2026.1.0 ps3eye-subprocess.exe 一致。
SHM_NAME = "ps3eye-driver-shm"
OWNER_MUTEX_NAME = r"Local\face-tracker-ps3eye-shm-owner-v1"
SHM_SIZE = 922048                 # sizeof(ps3eye::shm)

_OFF_TIMECODE = 0                 # shm_out.timecode (uint32)
_OFF_ACK = 4                      # shm_out.settings_updated_ack (uint32)
_OFF_STATUS = 8                   # shm_out.status_ (uint8)
_OFF_ERROR = 9                    # shm_out.error_string[256]
_ERROR_LEN = 256
_OFF_FRAME = 265                  # shm_out.data_640x480 起始地址
_OFF_IN = 921984                  # shm_in 起始地址（0xE1180，128 字节对齐）

_IN_SETTINGS_UPDATED = 0
_IN_FRAMERATE = 4
_IN_CHANNELS = 5
_IN_RESOLUTION = 6
_IN_GAIN = 7
_IN_EXPOSURE = 8
_IN_AUTO_GAIN = 9
_IN_TEST_PATTERN = 10
_IN_DO_EXIT = 11

_RES_QVGA = 0
_RES_VGA = 1

_STATUS_STARTING = 0
_STATUS_RUNNING = 1
_STATUS_FAIL = 2
_STATUS_TERMINATE = 3

_GAIN_MIN, _GAIN_MAX = 0, 63
_EXPOSURE_MIN, _EXPOSURE_MAX = 0, 255

_ERROR_FILE_NOT_FOUND = 2
_ERROR_ALREADY_EXISTS = 183
_PAGE_READWRITE = 0x04
_FILE_MAP_READ = 0x0004
_FILE_MAP_WRITE = 0x0002


class CameraError(RuntimeError):
    """PS3 Eye 采集或 helper 状态错误。"""


class CameraTimeoutError(TimeoutError):
    """等待 PS3 Eye 帧或 helper 启动/应用参数超时。"""


if sys.platform != "win32":
    raise RuntimeError("camera.py 仅支持 Windows")

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)

_k32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
_k32.CreateMutexW.restype = wintypes.HANDLE
_k32.CreateFileMappingW.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPCWSTR,
]
_k32.CreateFileMappingW.restype = wintypes.HANDLE
_k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenFileMappingW.restype = wintypes.HANDLE
_k32.MapViewOfFile.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.c_size_t,
]
_k32.MapViewOfFile.restype = ctypes.c_void_p
_k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
_k32.UnmapViewOfFile.restype = wintypes.BOOL
_k32.CloseHandle.argtypes = [wintypes.HANDLE]
_k32.CloseHandle.restype = wintypes.BOOL


def _format_last_error(code: int) -> str:
    try:
        return ctypes.FormatError(code).strip()
    except Exception:
        return f"WinError {code}"


def _default_helper_path() -> Path:
    override = os.environ.get("FACE_TRACKER_PS3EYE_HELPER")
    if override:
        return Path(override).expanduser()
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    return Path(program_files_x86) / "opentrack" / "modules" / "ps3eye-subprocess.exe"


def _resolve_helper_path(helper_path: str | os.PathLike[str] | None) -> Path:
    path = Path(helper_path).expanduser() if helper_path is not None else _default_helper_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到 opentrack PS3 Eye helper: {path}；"
            "请确认已安装 opentrack，或通过 helper_path / FACE_TRACKER_PS3EYE_HELPER 指定。"
        )
    libusb = path.parent / "libusb-1.0.dll"
    if not libusb.is_file():
        raise FileNotFoundError(
            f"helper 同目录缺少 {libusb.name}: {path.parent}；"
            "本模块依赖 opentrack 自带的 libusb-1.0.dll。"
        )
    return path.resolve()


def _validate_timeout(value: float, name: str = "timeout", *, allow_zero: bool = True) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数字") from exc
    if not math.isfinite(val) or val < 0 or (not allow_zero and val == 0):
        relation = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} 必须是有限数且 {relation}")
    return val


def _validate_gain(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("gain 必须是 0..63 的整数")
    try:
        val = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("gain 必须是 0..63 的整数") from exc
    if val != value or not (_GAIN_MIN <= val <= _GAIN_MAX):
        raise ValueError(f"gain 必须在 {_GAIN_MIN}..{_GAIN_MAX} 之间")
    return val


def _validate_exposure(value: int) -> int:
    if isinstance(value, bool):
        raise ValueError("exposure 必须是 0..255 的整数")
    try:
        val = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("exposure 必须是 0..255 的整数") from exc
    if val != value or not (_EXPOSURE_MIN <= val <= _EXPOSURE_MAX):
        raise ValueError(f"exposure 必须在 {_EXPOSURE_MIN}..{_EXPOSURE_MAX} 之间")
    return val


def _decode_gray(raw: bytes) -> np.ndarray:
    if len(raw) != FRAME_BYTES:
        raise ValueError(f"灰度帧长度应为 {FRAME_BYTES}，实际为 {len(raw)}")
    frame = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH).copy()
    return frame


def _build_lock_result(
    *,
    target_gain: int,
    target_exposure: int,
    warmup_frames: int,
    warmup_seconds: float,
    warmup_mean_luma: float,
    post_mean_luma: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    wb_reason = (
        "opentrack ps3eye-subprocess 的共享内存接口没有 AWB/白平衡字段，"
        "helper 始终保留自动白平衡，无法锁定。"
    )
    status = (
        f"已预热 {warmup_frames} 帧（{warmup_seconds:.2f} 秒），并锁定曝光={target_exposure}、"
        f"增益={target_gain}（手动预设，并非自动值回读）；"
        f"白平衡未锁定：{wb_reason}"
    )
    return {
        "status": status,
        "locked": {
            "exposure": True,
            "gain": True,
            "white_balance": False,
        },
        "auto_gain": False,
        "warmup": {
            "frames": int(warmup_frames),
            "seconds": round(float(warmup_seconds), 3),
            "mean_luma": round(float(warmup_mean_luma), 2),
        },
        "exposure": {
            "value": int(target_exposure),
            "locked": True,
            "source": "manual_preset",
            "note": "helper 不支持回读自动曝光值，此值为显式手动预设。",
        },
        "gain": {
            "value": int(target_gain),
            "locked": True,
            "source": "manual_preset",
            "note": "helper 不支持回读自动增益值，此值为显式手动预设。",
        },
        "white_balance": {
            "locked": False,
            "mode": "auto",
            "reason": wb_reason,
        },
        "mean_luma": round(float(post_mean_luma), 2),
        "elapsed_seconds": round(float(elapsed_seconds), 3),
    }


class _Ps3EyeShm:
    """创建并持有 opentrack helper 的命名共享内存，同时承担单实例互斥。"""

    def __init__(
        self,
        shm_name: str = SHM_NAME,
        owner_mutex_name: str = OWNER_MUTEX_NAME,
    ) -> None:
        self._shm_name = shm_name
        self._owner_mutex_name = owner_mutex_name
        self._owner_mutex: int | None = None
        self._mapping: int | None = None
        self._base = 0
        try:
            self._acquire()
        except Exception:
            self.close()
            raise

    def _acquire(self) -> None:
        ctypes.set_last_error(0)
        mutex = _k32.CreateMutexW(None, False, self._owner_mutex_name)
        err = ctypes.get_last_error()
        if not mutex:
            raise CameraError(
                f"无法创建 PS3 Eye 实例互斥量（WinError {err}: {_format_last_error(err)}）"
            )
        if err == _ERROR_ALREADY_EXISTS:
            _k32.CloseHandle(mutex)
            raise CameraError(
                "另一个 Camera 实例正在使用 PS3 Eye，拒绝接管共享内存"
                f"（互斥量 {self._owner_mutex_name} 已存在）。"
            )
        self._owner_mutex = mutex

        # 如果同名共享内存已存在，说明 opentrack、旧版采集器或其它进程正在使用，
        # 不接管也不覆盖它的内容。
        ctypes.set_last_error(0)
        existing = _k32.OpenFileMappingW(
            _FILE_MAP_READ | _FILE_MAP_WRITE, False, self._shm_name
        )
        err = ctypes.get_last_error()
        if existing:
            _k32.CloseHandle(existing)
            raise CameraError(
                f"共享内存 {self._shm_name} 已存在（可能 opentrack 或其他采集实例正在运行），"
                "拒绝接管。请先关闭占用该共享内存的程序。"
            )
        if err not in (0, _ERROR_FILE_NOT_FOUND):
            raise OSError(
                err,
                f"OpenFileMappingW({self._shm_name}) 失败: {_format_last_error(err)}",
            )

        ctypes.set_last_error(0)
        mapping = _k32.CreateFileMappingW(
            wintypes.HANDLE(-1),
            None,
            _PAGE_READWRITE,
            0,
            SHM_SIZE,
            self._shm_name,
        )
        err = ctypes.get_last_error()
        if not mapping:
            raise OSError(
                err,
                f"CreateFileMappingW({self._shm_name}) 失败: {_format_last_error(err)}",
            )
        if err == _ERROR_ALREADY_EXISTS:
            _k32.CloseHandle(mapping)
            raise CameraError(
                f"共享内存 {self._shm_name} 刚刚被其他实例创建，拒绝接管。"
            )
        self._mapping = mapping

        ctypes.set_last_error(0)
        view = _k32.MapViewOfFile(
            mapping, _FILE_MAP_READ | _FILE_MAP_WRITE, 0, 0, SHM_SIZE
        )
        if not view:
            err = ctypes.get_last_error()
            raise OSError(
                err,
                f"MapViewOfFile({self._shm_name}) 失败: {_format_last_error(err)}",
            )
        self._base = int(view)
        ctypes.memset(self._base, 0, SHM_SIZE)

    def _require_open(self) -> None:
        if not self._base:
            raise CameraError("共享内存已关闭")

    def _read_u32(self, offset: int) -> int:
        self._require_open()
        return int(ctypes.c_uint32.from_address(self._base + offset).value)

    def _write_u32(self, offset: int, value: int) -> None:
        self._require_open()
        ctypes.c_uint32.from_address(self._base + offset).value = value & 0xFFFFFFFF

    def _write_u8(self, offset: int, value: int) -> None:
        self._require_open()
        ctypes.c_uint8.from_address(self._base + offset).value = value & 0xFF

    @property
    def timecode(self) -> int:
        return self._read_u32(_OFF_TIMECODE)

    @property
    def ack(self) -> int:
        return self._read_u32(_OFF_ACK)

    @property
    def status(self) -> int:
        self._require_open()
        return int(ctypes.c_uint8.from_address(self._base + _OFF_STATUS).value)

    @property
    def settings_updated(self) -> int:
        return self._read_u32(_OFF_IN + _IN_SETTINGS_UPDATED)

    def error_string(self) -> str:
        if not self._base:
            return ""
        raw = ctypes.string_at(self._base + _OFF_ERROR, _ERROR_LEN)
        return raw.split(b"\x00", 1)[0].decode("utf-8", "replace").strip()

    def initialize(
        self,
        *,
        gain: int,
        exposure: int,
        auto_gain: bool,
        framerate: int = FPS,
    ) -> None:
        self._require_open()
        self._write_u8(_OFF_IN + _IN_FRAMERATE, framerate)
        self._write_u8(_OFF_IN + _IN_CHANNELS, CHANNELS)
        self._write_u8(_OFF_IN + _IN_RESOLUTION, _RES_VGA)
        self._write_u8(_OFF_IN + _IN_GAIN, gain)
        self._write_u8(_OFF_IN + _IN_EXPOSURE, exposure)
        self._write_u8(_OFF_IN + _IN_AUTO_GAIN, 1 if auto_gain else 0)
        self._write_u8(_OFF_IN + _IN_TEST_PATTERN, 0)
        self._write_u8(_OFF_IN + _IN_DO_EXIT, 0)
        self._write_u32(_OFF_IN + _IN_SETTINGS_UPDATED, 0)

    def set_settings(
        self,
        cookie: int,
        *,
        gain: int,
        exposure: int,
        auto_gain: bool,
        test_pattern: int = 0,
    ) -> None:
        self._require_open()
        # 先写参数字段，最后发布 cookie，避免 helper 看到半更新的设置。
        self._write_u8(_OFF_IN + _IN_GAIN, gain)
        self._write_u8(_OFF_IN + _IN_EXPOSURE, exposure)
        self._write_u8(_OFF_IN + _IN_AUTO_GAIN, 1 if auto_gain else 0)
        self._write_u8(_OFF_IN + _IN_TEST_PATTERN, test_pattern)
        self._write_u32(_OFF_IN + _IN_SETTINGS_UPDATED, cookie)

    def request_exit(self) -> None:
        self._write_u8(_OFF_IN + _IN_DO_EXIT, 1)

    def read_frame_bytes(self) -> bytes:
        self._require_open()
        return ctypes.string_at(self._base + _OFF_FRAME, FRAME_BYTES)

    def close(self) -> None:
        if self._base:
            try:
                _k32.UnmapViewOfFile(ctypes.c_void_p(self._base))
            finally:
                self._base = 0
        if self._mapping:
            try:
                _k32.CloseHandle(self._mapping)
            finally:
                self._mapping = None
        if self._owner_mutex:
            try:
                _k32.CloseHandle(self._owner_mutex)
            finally:
                self._owner_mutex = None


class Camera:
    """PS3 Eye 640x480 @ 60 fps 灰度摄像头。

    用法::

        from camera import Camera
        cam = Camera()
        try:
            frame = cam.read()             # np.uint8, (480, 640)
            lock_info = cam.lock()         # 预热后锁定曝光/增益并返回状态字典
            print(cam.info)
        finally:
            cam.close()
    """

    def __init__(
        self,
        *,
        timeout: float = 5.0,
        startup_timeout: float = 10.0,
        helper_path: str | os.PathLike[str] | None = None,
        gain: int = 20,
        exposure: int = 255,
        warmup_seconds: float = 1.5,
        warmup_frames: int = 12,
    ) -> None:
        self.timeout = _validate_timeout(timeout, "timeout", allow_zero=True)
        self.startup_timeout = _validate_timeout(
            startup_timeout, "startup_timeout", allow_zero=False
        )
        self.warmup_seconds = _validate_timeout(
            warmup_seconds, "warmup_seconds", allow_zero=True
        )
        if isinstance(warmup_frames, bool) or int(warmup_frames) != warmup_frames or warmup_frames < 0:
            raise ValueError("warmup_frames 必须是非负整数")
        self.warmup_frames = int(warmup_frames)

        self._preset_gain = _validate_gain(gain)
        self._preset_exposure = _validate_exposure(exposure)
        self._helper_path = _resolve_helper_path(helper_path)

        self._shm: _Ps3EyeShm | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._state = "opening"
        self._last_tc = 0

        self._auto_gain = True
        self._gain = self._preset_gain
        self._exposure = self._preset_exposure
        self._lock_result: dict[str, Any] | None = None
        self._last_error = ""

        try:
            shm = _Ps3EyeShm()
            self._shm = shm
            shm.initialize(
                gain=self._gain,
                exposure=self._exposure,
                auto_gain=True,
                framerate=FPS,
            )
            self._proc = subprocess.Popen(
                [str(self._helper_path)],
                cwd=str(self._helper_path.parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._wait_until_streaming(self.startup_timeout)
            self._state = "open"
        except Exception:
            self._shutdown(grace=0.5)
            self._state = "closed"
            raise

    # ---- 状态检查 ----

    def _ensure_open(self) -> None:
        if self._state != "open" or self._shm is None or self._proc is None:
            raise CameraError("PS3 Eye 摄像头未打开或已关闭")

    def _helper_alive_or_raise(self) -> None:
        proc = self._proc
        if proc is None:
            raise CameraError("PS3 Eye helper 尚未启动")
        rc = proc.poll()
        if rc is not None:
            detail = self._helper_error_detail()
            message = f"PS3 Eye helper 已退出（退出码 {rc}）"
            if detail:
                message += f": {detail}"
            self._last_error = message
            raise CameraError(message)
        shm = self._shm
        if shm is not None and shm.status in (_STATUS_FAIL, _STATUS_TERMINATE):
            detail = shm.error_string()
            message = f"PS3 Eye helper 报告失败（status={shm.status}）"
            if detail:
                message += f": {detail}"
            self._last_error = message
            raise CameraError(message)

    def _helper_error_detail(self) -> str:
        if not getattr(self, "_last_error", ""):
            shm = getattr(self, "_shm", None)
            if shm is not None:
                try:
                    detail = shm.error_string()
                    if detail:
                        self._last_error = detail
                except Exception:
                    pass
        return self._last_error

    def _wait_until_streaming(self, timeout: float) -> None:
        shm = self._shm
        if shm is None:
            raise CameraError("共享内存尚未创建")
        deadline = time.monotonic() + timeout
        while True:
            self._helper_alive_or_raise()
            if shm.timecode != 0:
                # 首帧已可用；让第一次 read() 立即拿到它。
                self._last_tc = 0
                return
            if time.monotonic() >= deadline:
                raise CameraTimeoutError(
                    f"等待 PS3 Eye 启动并输出首帧超时（{timeout:.2f} 秒）"
                )
            time.sleep(0.002)

    # ---- 设置 ----

    def _apply_settings(
        self,
        *,
        auto_gain: bool,
        gain: int,
        exposure: int,
        timeout: float = 5.0,
    ) -> None:
        self._ensure_open()
        shm = self._shm
        if shm is None:
            raise CameraError("共享内存已关闭")
        cookie = (shm.settings_updated + 1) & 0xFFFFFFFF
        if cookie == 0:
            cookie = 1
        shm.set_settings(
            cookie,
            gain=gain,
            exposure=exposure,
            auto_gain=auto_gain,
            test_pattern=0,
        )
        deadline = time.monotonic() + timeout
        while True:
            self._helper_alive_or_raise()
            if shm.ack == cookie:
                self._auto_gain = bool(auto_gain)
                self._gain = int(gain)
                self._exposure = int(exposure)
                # 丢弃设置生效前的旧帧，下一次 read() 取重启后的新帧。
                self._last_tc = shm.timecode
                return
            if time.monotonic() >= deadline:
                raise CameraTimeoutError(
                    f"等待 PS3 Eye helper 应用参数超时（{timeout:.2f} 秒）"
                )
            time.sleep(0.002)

    # ---- 公开接口 ----

    def read(self, timeout: float | None = None) -> np.ndarray:
        """阻塞读取一帧，返回可写的 np.uint8 (480, 640) 灰度图。

        timeout 为单次等待上限（秒）；省略时使用构造函数的 timeout。
        超时抛出 CameraTimeoutError，helper 异常退出抛出 CameraError。
        """
        self._ensure_open()
        wait = self.timeout if timeout is None else _validate_timeout(
            timeout, "timeout", allow_zero=True
        )
        shm = self._shm
        if shm is None:
            raise CameraError("共享内存已关闭")

        deadline = time.monotonic() + wait
        while True:
            self._helper_alive_or_raise()
            tc1 = shm.timecode
            if tc1 != 0 and tc1 != self._last_tc:
                raw = shm.read_frame_bytes()
                tc2 = shm.timecode
                if tc2 == tc1:
                    self._last_tc = tc1
                    return _decode_gray(raw)
                # 拷贝期间 helper 又写入了新帧，重试，避免返回撕裂帧。
                continue
            if time.monotonic() >= deadline:
                raise CameraTimeoutError(f"读取 PS3 Eye 帧超时（{wait:.2f} 秒）")
            time.sleep(0.001)

    def lock(
        self,
        *,
        warmup_seconds: float | None = None,
        gain: int | None = None,
        exposure: int | None = None,
    ) -> dict[str, Any]:
        """预热后锁定曝光和增益（手动预设），返回可 JSON 序列化的状态字典。

        白平衡无法通过 opentrack helper 锁定，结果中会明确标记
        white_balance.locked=False 并保持自动，不会伪称已锁定。
        """
        self._ensure_open()
        warmup = self.warmup_seconds if warmup_seconds is None else _validate_timeout(
            warmup_seconds, "warmup_seconds", allow_zero=True
        )
        target_gain = (
            self._preset_gain if gain is None else _validate_gain(gain)
        )
        target_exposure = (
            self._preset_exposure if exposure is None else _validate_exposure(exposure)
        )

        start = time.monotonic()
        # 首次打开时 auto_gain 已为 True；重复 lock() 时重新开启自动模式预热。
        if not self._auto_gain:
            self._apply_settings(
                auto_gain=True,
                gain=self._gain,
                exposure=self._exposure,
            )

        frames = 0
        luma_sum = 0.0
        while frames < self.warmup_frames or time.monotonic() < start + warmup:
            frame = self.read()
            frames += 1
            luma_sum += float(frame.mean())
        warmup_elapsed = time.monotonic() - start
        warmup_mean = luma_sum / frames if frames else 0.0

        # auto_gain=False 在 PS3EYEDriver 中同时关闭 AEC 和 AGC。
        self._apply_settings(
            auto_gain=False,
            gain=target_gain,
            exposure=target_exposure,
        )
        # 等待重启后的新帧稳定；helper 不提供自动曝光值回读，使用显式手动预设。
        frame = self.read()
        frame = self.read()
        post_mean = float(frame.mean())

        result = _build_lock_result(
            target_gain=target_gain,
            target_exposure=target_exposure,
            warmup_frames=frames,
            warmup_seconds=warmup_elapsed,
            warmup_mean_luma=warmup_mean,
            post_mean_luma=post_mean,
            elapsed_seconds=time.monotonic() - start,
        )
        self._lock_result = copy.deepcopy(result)
        return copy.deepcopy(result)

    @property
    def info(self) -> dict[str, Any]:
        """可 JSON 序列化的当前状态字典。"""
        state = getattr(self, "_state", "closed")
        proc = getattr(self, "_proc", None)
        proc_alive = proc is not None and proc.poll() is None
        auto_gain = bool(getattr(self, "_auto_gain", True))
        source = "manual_preset" if not auto_gain else "manual_preset_pending_lock"

        helper_path = getattr(self, "_helper_path", None)
        if helper_path is None:
            helper_path = _default_helper_path()

        if state == "open":
            if not proc_alive:
                status = "PS3 Eye helper 已退出，摄像头不可用。"
            elif auto_gain:
                status = (
                    "PS3 Eye 已打开（640x480 @ 60 fps 灰度），当前为自动增益/曝光；"
                    "尚未调用 lock()。"
                )
            else:
                status = (
                    "PS3 Eye 已打开；曝光和增益已按手动预设锁定；"
                    "白平衡保持自动，无法通过当前 helper 锁定。"
                )
        elif state == "closed":
            status = "摄像头已关闭。"
        else:
            status = "摄像头正在初始化。"

        controls: dict[str, Any] = {
            "auto_gain": auto_gain,
            "gain": int(getattr(self, "_gain", 20)),
            "exposure": int(getattr(self, "_exposure", 255)),
            "gain_source": source,
            "exposure_source": source,
            "white_balance": "auto",
            "white_balance_locked": False,
        }
        lock_result = getattr(self, "_lock_result", None)
        if lock_result is not None:
            controls["lock"] = copy.deepcopy(lock_result)

        return {
            "backend": "opentrack-ps3eye-subprocess",
            "device": {
                "name": "Sony PS3 Eye",
                "vendor_id": 0x1415,
                "product_id": 0x2000,
                "vid_pid": "1415:2000",
            },
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "format": "gray",
            "dtype": "uint8",
            "channels": CHANNELS,
            "frame_bytes": FRAME_BYTES,
            "helper": {
                "path": str(helper_path),
                "pid": getattr(proc, "pid", None),
                "running": proc_alive,
            },
            "shared_memory": {
                "name": SHM_NAME,
                "map_size": SHM_SIZE,
            },
            "state": state,
            "open": state == "open" and proc_alive,
            "timeout": float(getattr(self, "timeout", 5.0)),
            "controls": controls,
            "status": status,
            "last_error": getattr(self, "_last_error", "") or None,
        }

    def close(self) -> None:
        """关闭 helper 并释放共享内存；可重复调用。"""
        self._shutdown(grace=1.0)
        self._state = "closed"

    def _shutdown(self, grace: float = 1.0) -> None:
        proc = getattr(self, "_proc", None)
        shm = getattr(self, "_shm", None)

        if proc is not None:
            rc = proc.poll()
            if rc not in (None, 0) and not getattr(self, "_last_error", "") and shm is not None:
                try:
                    detail = shm.error_string()
                    if detail:
                        self._last_error = detail
                except Exception:
                    pass
            if rc is None:
                if shm is not None:
                    try:
                        shm.request_exit()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=max(0.0, grace))
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
            self._proc = None

        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            self._shm = None

    def __enter__(self) -> "Camera":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def __del__(self) -> None:
        try:
            self._shutdown(grace=0.1)
        except Exception:
            pass

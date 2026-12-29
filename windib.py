"""OpenGL-unavailable fallback: present a bounded RGB frame via GDI.

``present`` stretches an already bounded HxWx3 uint8 RGB projection straight
into a dedicated blank Tk Frame's window DC with ``StretchDIBits``.  Only that
bounded frame is converted to BGRA; no 4K frame copy or Python-side resize is
performed.  All failures raise an ``Exception`` so the caller can fall back to
its Tk renderer.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

import cv2
import numpy as np

_BI_RGB = 0
_DIB_RGB_COLORS = 0
_SRCCOPY = 0x00CC0020
_COLORONCOLOR = 3
_INT_MAX = 0x7FFFFFFF
_UINTPTR_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_void_p))) - 1


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = (
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    )


# Explicit prototypes keep HWND/HDC and buffer pointers pointer-sized on x64.
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

GetDC = _user32.GetDC
GetDC.argtypes = [wintypes.HWND]
GetDC.restype = wintypes.HDC

ReleaseDC = _user32.ReleaseDC
ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
ReleaseDC.restype = ctypes.c_int

SetStretchBltMode = _gdi32.SetStretchBltMode
SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
SetStretchBltMode.restype = ctypes.c_int

StretchDIBits = _gdi32.StretchDIBits
StretchDIBits.argtypes = [
    wintypes.HDC,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(_BITMAPINFOHEADER),
    wintypes.UINT,
    wintypes.DWORD,
]
StretchDIBits.restype = ctypes.c_int


def _error(api: str) -> OSError:
    return OSError(f"{api} failed (WinError {ctypes.get_last_error()})")


def _positive_int(value, name: str, limit: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if not 0 < value <= limit:
        raise ValueError(f"{name} must be in 1..{limit}")
    return value


def _validate_image(image) -> tuple[int, int]:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if image.dtype != np.uint8:
        raise TypeError("image must have dtype uint8")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape HxWx3")
    h, w = image.shape[:2]
    if not (0 < h <= _INT_MAX and 0 < w <= _INT_MAX):
        raise ValueError("image dimensions must be positive INT values")
    if w * h * 4 > 0xFFFFFFFF:
        raise ValueError("image is too large for a 32-bit DIB")
    return h, w


def _blit(hdc: int, image: np.ndarray, width: int, height: int) -> None:
    h, w = _validate_image(image)

    # One conversion of the bounded image only.  A 32-bpp BI_RGB DIB keeps
    # every row 4-byte aligned (stride = width * 4); its byte order is B,G,R,X.
    bgra = cv2.cvtColor(image, cv2.COLOR_RGB2BGRA)
    if not bgra.flags.c_contiguous:
        bgra = np.ascontiguousarray(bgra)

    # Negative biHeight selects a top-down DIB, matching numpy row order.
    bmi = _BITMAPINFOHEADER(
        ctypes.sizeof(_BITMAPINFOHEADER),
        w, -h, 1, 32, _BI_RGB, w * h * 4,
        0, 0, 0, 0,
    )

    if not SetStretchBltMode(hdc, _COLORONCOLOR):
        raise _error("SetStretchBltMode")

    copied = StretchDIBits(
        hdc,
        0, 0, width, height,
        0, 0, w, h,
        ctypes.c_void_p(bgra.ctypes.data),
        ctypes.byref(bmi),
        _DIB_RGB_COLORS,
        _SRCCOPY,
    )
    if copied <= 0:
        raise _error("StretchDIBits")


def present(hwnd: int, image: np.ndarray, width: int, height: int) -> None:
    """Scale ``image`` (HxWx3 RGB uint8) into the client area of ``hwnd``.

    Raises an Exception on invalid input or any GDI failure.  No window or
    GDI bitmap is created here; the window DC obtained with GetDC is always
    released with ReleaseDC.
    """
    hwnd = _positive_int(hwnd, "hwnd", _UINTPTR_MAX)
    width = _positive_int(width, "width", _INT_MAX)
    height = _positive_int(height, "height", _INT_MAX)
    _validate_image(image)

    hdc = GetDC(hwnd)
    if not hdc:
        raise _error("GetDC")
    try:
        _blit(hdc, image, width, height)
    finally:
        if not ReleaseDC(hwnd, hdc):
            raise _error("ReleaseDC")

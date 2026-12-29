"""Windowless tests for windib: real GDI memory DC plus mocks only."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import windib

FAKE_HWND = 0x123456789ABCD  # above 32 bits to catch handle truncation
_DIB = windib._BITMAPINFOHEADER

_gdi = ctypes.WinDLL("gdi32", use_last_error=True)
_gdi.CreateCompatibleDC.argtypes = [wintypes.HDC]
_gdi.CreateCompatibleDC.restype = wintypes.HDC
_gdi.CreateDIBSection.argtypes = [
    wintypes.HDC, ctypes.POINTER(_DIB), wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
]
_gdi.CreateDIBSection.restype = wintypes.HBITMAP
_gdi.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
_gdi.SelectObject.restype = wintypes.HGDIOBJ
_gdi.DeleteObject.argtypes = [wintypes.HGDIOBJ]
_gdi.DeleteObject.restype = wintypes.BOOL
_gdi.DeleteDC.argtypes = [wintypes.HDC]
_gdi.DeleteDC.restype = wintypes.BOOL
_gdi.GdiFlush.argtypes = []
_gdi.GdiFlush.restype = wintypes.BOOL


class WindibTests(unittest.TestCase):
    def make_target(self, width: int, height: int):
        """Return a memory DC and a top-down 32-bpp DIB view; no window."""
        memdc = _gdi.CreateCompatibleDC(None)
        self.assertTrue(memdc)
        self.addCleanup(_gdi.DeleteDC, memdc)

        bmi = _DIB(ctypes.sizeof(_DIB), width, -height, 1, 32, 0,
                   width * height * 4, 0, 0, 0, 0)
        bits = ctypes.c_void_p()
        hbmp = _gdi.CreateDIBSection(memdc, ctypes.byref(bmi), 0,
                                     ctypes.byref(bits), None, 0)
        self.assertTrue(hbmp and bits.value)
        self.addCleanup(_gdi.DeleteObject, hbmp)

        old = _gdi.SelectObject(memdc, hbmp)
        self.assertTrue(old)
        self.addCleanup(_gdi.SelectObject, memdc, old)

        raw = (ctypes.c_ubyte * (width * height * 4)).from_address(bits.value)
        return memdc, np.ctypeslib.as_array(raw).reshape(height, width, 4)

    @staticmethod
    def as_rgb(dib: np.ndarray) -> np.ndarray:
        _gdi.GdiFlush()
        return dib[:, :, 2::-1].copy()  # B,G,R,X -> R,G,B

    def test_native_odd_width_row_alignment_colors_and_orientation(self):
        image = np.empty((3, 5, 3), dtype=np.uint8)
        for y in range(3):
            for x in range(5):
                image[y, x] = (y * 70 + x * 11 + 1,
                               y * 50 + x * 17 + 2,
                               y * 30 + x * 23 + 3)

        memdc, dib = self.make_target(5, 3)
        with patch.object(windib, "GetDC", return_value=memdc) as getdc, \
             patch.object(windib, "ReleaseDC", return_value=1) as release:
            self.assertIsNone(windib.present(FAKE_HWND, image, 5, 3))

        np.testing.assert_array_equal(self.as_rgb(dib), image)
        getdc.assert_called_once_with(FAKE_HWND)
        release.assert_called_once_with(FAKE_HWND, memdc)

    def test_stretch_to_target_preserves_orientation_and_colors(self):
        image = np.array([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ], dtype=np.uint8)
        expected = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)

        memdc, dib = self.make_target(4, 4)
        with patch.object(windib, "GetDC", return_value=memdc), \
             patch.object(windib, "ReleaseDC", return_value=1):
            windib.present(FAKE_HWND, image, 4, 4)

        np.testing.assert_array_equal(self.as_rgb(dib), expected)

    def test_non_contiguous_projection_view_is_accepted(self):
        base = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
        original = base.copy()
        view = base[::2, 1::2]
        self.assertFalse(view.flags.c_contiguous)

        memdc, dib = self.make_target(3, 3)
        with patch.object(windib, "GetDC", return_value=memdc), \
             patch.object(windib, "ReleaseDC", return_value=1):
            windib.present(FAKE_HWND, view, 3, 3)

        np.testing.assert_array_equal(self.as_rgb(dib), view)
        np.testing.assert_array_equal(base, original)

    def test_64bit_hwnd_is_forwarded_intact(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        memdc, _ = self.make_target(2, 2)
        hwnd = 0x800012345678ABCD  # > 2**63-1, still a valid 64-bit value
        with patch.object(windib, "GetDC", return_value=memdc) as getdc, \
             patch.object(windib, "ReleaseDC", return_value=1) as release:
            windib.present(hwnd, image, 2, 2)
        getdc.assert_called_once_with(hwnd)
        release.assert_called_once_with(hwnd, memdc)

    def test_64bit_ctypes_prototypes_use_pointer_sized_types(self):
        self.assertEqual(ctypes.sizeof(wintypes.HWND),
                         ctypes.sizeof(ctypes.c_void_p))
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(ctypes.sizeof(wintypes.HWND), 8)
        self.assertEqual(list(windib.GetDC.argtypes), [wintypes.HWND])
        self.assertIs(windib.GetDC.restype, wintypes.HDC)
        self.assertEqual(list(windib.ReleaseDC.argtypes),
                         [wintypes.HWND, wintypes.HDC])
        self.assertIs(windib.SetStretchBltMode.argtypes[0], wintypes.HDC)
        args = windib.StretchDIBits.argtypes
        self.assertIs(args[0], wintypes.HDC)
        self.assertIs(args[9], ctypes.c_void_p)
        self.assertIs(args[10]._type_, _DIB)
        self.assertIs(windib.StretchDIBits.restype, ctypes.c_int)

    def test_invalid_inputs_raise_before_any_dc_call(self):
        valid = np.zeros((2, 2, 3), dtype=np.uint8)
        cases = [
            ("hwnd zero", (0, valid, 2, 2), ValueError),
            ("hwnd negative", (-1, valid, 2, 2), ValueError),
            ("hwnd bool", (True, valid, 2, 2), TypeError),
            ("hwnd str", ("123", valid, 2, 2), TypeError),
            ("image list", (FAKE_HWND, [[[0, 0, 0]]], 2, 2), TypeError),
            ("image 2d", (FAKE_HWND, np.zeros((2, 2), np.uint8), 2, 2),
             ValueError),
            ("image 4ch", (FAKE_HWND, np.zeros((2, 2, 4), np.uint8), 2, 2),
             ValueError),
            ("image dtype", (FAKE_HWND, np.zeros((2, 2, 3), np.uint16), 2, 2),
             TypeError),
            ("image empty", (FAKE_HWND, np.zeros((0, 2, 3), np.uint8), 2, 2),
             ValueError),
            ("width zero", (FAKE_HWND, valid, 0, 2), ValueError),
            ("width negative", (FAKE_HWND, valid, -2, 2), ValueError),
            ("width bool", (FAKE_HWND, valid, True, 2), TypeError),
            ("width float", (FAKE_HWND, valid, 2.0, 2), TypeError),
            ("width too big", (FAKE_HWND, valid, 2**31, 2), ValueError),
            ("height zero", (FAKE_HWND, valid, 2, 0), ValueError),
            ("height float", (FAKE_HWND, valid, 2, 2.0), TypeError),
        ]
        for name, args, exc in cases:
            with self.subTest(case=name), \
                 patch.object(windib, "GetDC") as getdc, \
                 patch.object(windib, "ReleaseDC") as release:
                with self.assertRaises(exc):
                    windib.present(*args)
                getdc.assert_not_called()
                release.assert_not_called()

    def test_getdc_failure_raises_without_release(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch.object(windib, "GetDC", return_value=0) as getdc, \
             patch.object(windib, "ReleaseDC") as release:
            with self.assertRaises(OSError) as caught:
                windib.present(FAKE_HWND, image, 2, 2)
        getdc.assert_called_once_with(FAKE_HWND)
        release.assert_not_called()
        self.assertIn("GetDC", str(caught.exception))

    def test_gdi_failure_always_releases_dc(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        memdc, _ = self.make_target(4, 4)
        for api in ("SetStretchBltMode", "StretchDIBits"):
            with self.subTest(api=api), \
                 patch.object(windib, "GetDC", return_value=memdc) as getdc, \
                 patch.object(windib, "ReleaseDC", return_value=1) as release, \
                 patch.object(windib, api, return_value=0):
                with self.assertRaises(OSError) as caught:
                    windib.present(FAKE_HWND, image, 4, 4)
                getdc.assert_called_once_with(FAKE_HWND)
                release.assert_called_once_with(FAKE_HWND, memdc)
                self.assertIn(api, str(caught.exception))

    def test_conversion_failure_releases_dc(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        memdc, _ = self.make_target(2, 2)
        with patch.object(windib, "GetDC", return_value=memdc) as getdc, \
             patch.object(windib, "ReleaseDC", return_value=1) as release, \
             patch.object(windib.cv2, "cvtColor",
                          side_effect=RuntimeError("conversion failed")) as conv:
            with self.assertRaises(RuntimeError):
                windib.present(FAKE_HWND, image, 2, 2)
        self.assertIs(conv.call_args.args[0], image)
        self.assertEqual(conv.call_args.args[1], cv2.COLOR_RGB2BGRA)
        getdc.assert_called_once_with(FAKE_HWND)
        release.assert_called_once_with(FAKE_HWND, memdc)

    def test_releasedc_failure_raises(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        memdc, _ = self.make_target(2, 2)
        with patch.object(windib, "GetDC", return_value=memdc), \
             patch.object(windib, "ReleaseDC", return_value=0) as release:
            with self.assertRaises(OSError) as caught:
                windib.present(FAKE_HWND, image, 2, 2)
        release.assert_called_once_with(FAKE_HWND, memdc)
        self.assertIn("ReleaseDC", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

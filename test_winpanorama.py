"""No HWNDs or Tk roots: test real GL projection into a memory bitmap."""
import ctypes as ct
import unittest
from unittest.mock import Mock, patch

import numpy as np

import headview
import scene
import test_windib as dib
import winpanorama as native


class PanoramaTests(unittest.TestCase):
    def test_offscreen_projection(self):
        w, h = 161, 91
        mem = dib.WindibTests()
        self.addCleanup(mem.doCleanups)
        dc, pixels = mem.make_target(w, h)
        _, gdi, gl = native._functions()
        desc = native._PixelFormat(40, 1, 0x28, 0, 32)  # bitmap, not a window
        self.assertEqual(ct.sizeof(desc), 40)
        index = gdi.ChoosePixelFormat(dc, ct.byref(desc))
        if not index or not gdi.DescribePixelFormat(dc, index, 40, ct.byref(desc)):
            self.skipTest('No bitmap pixel format')
        if not desc.flags & 8 or not gdi.SetPixelFormat(dc, index, ct.byref(desc)):
            self.skipTest('No OpenGL memory DC')
        rc = gl.wglCreateContext(dc)
        if not rc:
            self.skipTest('No OpenGL bitmap driver')
        self.addCleanup(gl.wglDeleteContext, rc)
        self.assertTrue(gl.wglMakeCurrent(dc, rc))
        self.addCleanup(gl.wglMakeCurrent, None, None)
        # The Windows 1.1 bitmap driver lacks CLAMP_TO_EDGE and double buffering.
        texparam = gl.glTexParameteri
        gl.glTexParameteri = lambda t, k, v: texparam(t, k, 0x2900 if v == 0x812F else v)
        gl.glReadPixels.restype = None
        gl.glReadPixels.argtypes = [ct.c_int] * 4 + [ct.c_uint, ct.c_uint, ct.c_void_p]
        rgba = np.empty((h, w, 4), np.uint8)
        pan = native.Panorama.__new__(native.Panorama)
        pan.gl, pan.gdi, pan.dc, pan.viewport = gl, Mock(), dc, None
        src = scene.Scene.__new__(scene.Scene)
        src.size = None
        y, x = np.mgrid[0:256, 0:512]
        lon, lat = x * (np.pi / 256), y * (np.pi / 256)
        src.image = np.stack((126 + 120*np.sin(lon)*np.sin(lat), 126 + 120*np.cos(lat),
                              126 + 120*np.cos(lon)*np.sin(lat)), axis=2).astype(np.uint8)
        pan._upload(src.image)
        for yaw, pitch, fov in [(0, 0, 90), (45, -20, 65), (-125, 38, 110),
                                (180, 0, 110), (-180, 0, 110), (30, 89, 90), (79, -89, 90)]:
            pan.draw(yaw, pitch, fov, w, h)
            # Read from the GL lower-left origin, independent of DIB scan order.
            gl.glReadPixels(0, 0, w, h, 0x1908, 0x1401, rgba.ctypes.data)
            expected = src.render(yaw, pitch, fov, w, h)
            error = np.abs(rgba[::-1, :, :3].astype(float) - expected)
            self.assertLess(np.percentile(error, 99), 5, (yaw, pitch, error.mean()))
            self.assertLess(error.mean(), 1.5)

    def test_init_failure_and_double_close(self):
        user, gdi, gl = Mock(), Mock(), Mock()
        user.GetDC.return_value = 2**35
        gl.wglCreateContext.return_value = 2**36
        gl.wglGetProcAddress.return_value = None
        with patch.object(native, '_functions', return_value=(user, gdi, gl)), \
                patch.object(native.Panorama, '_upload', side_effect=OSError):
            with self.assertRaises(OSError):
                native.Panorama(123, None)
        gl.wglDeleteContext.assert_called_once_with(2**36)
        user.ReleaseDC.assert_called_once_with(123, 2**35)
        user.reset_mock()
        gl.reset_mock()
        with patch.object(native, '_functions', return_value=(user, gdi, gl)), \
                patch.object(native.Panorama, '_upload'):
            pan = native.Panorama(456, None)
        pan.close()
        pan.close()
        gl.wglDeleteContext.assert_called_once()
        user.ReleaseDC.assert_called_once()

    def test_static_frame_no_copy_and_runtime_fallback(self):
        view = headview.HeadView.__new__(headview.HeadView)
        view._backend, view._gpu, view._scene = 'pending', None, Mock()
        view._surface, view.canvas = Mock(), Mock()
        view._make_surface = Mock()
        view._panel, view._labels, view.hud_hint, view._hud_cache = Mock(), {1: Mock()}, 1, {}
        view.readouts, view._photo = True, None
        view.image_id, view._rendered_key, view._fps_frames = 1, None, 0
        view.winfo_viewable = lambda: True
        view.canvas.winfo_width.return_value = 3840
        view.canvas.winfo_height.return_value = 2160
        view.fov, view.mapping, view.running, view._manual_view = 90, 'dcs', False, (0., 0.)
        with patch.object(native, 'Panorama') as create, patch('windib.present') as present:
            gpu = create.return_value
            view._render_if_needed()
            view._render_if_needed()
            view._manual_view = (60., 10.)
            view._render_if_needed()
            create.assert_called_once()
            self.assertEqual(gpu.draw.call_count, 2)
            self.assertEqual(view._fps_frames, 2)
            view._scene.render.assert_not_called()
            view._scene.render_bounded.assert_not_called()
            gpu.draw.side_effect = OSError('device lost')
            view._manual_view = (70., 10.)
            view._render_if_needed()
            gpu.close.assert_called_once()
            self.assertEqual(view._backend, 'GDI')
            self.assertEqual(view._fps_frames, 2)  # Surface replacement is not a draw.
            view._render_if_needed()
            self.assertEqual(view._fps_frames, 3)
            present.assert_called_once()
            view._scene.render_bounded.assert_called_once_with(70., 10., 90., 3840, 2160)
            present.side_effect = OSError('GDI unavailable')
            view._manual_view = (80., 10.)
            view._scene.render.return_value = np.zeros((2, 4, 3), np.uint8)
            with patch('headview.ImageTk.PhotoImage') as photo:
                view._render_if_needed()
                photo.assert_called_once()
            self.assertEqual(view._backend, 'Tk')
            self.assertEqual(view.view, view._manual_view)

"""Windows OpenGL panorama for a dedicated child HWND. No window creation here."""
import ctypes as ct
from ctypes import wintypes as wt
import math

import numpy as np


class _PixelFormat(ct.Structure):
    _fields_ = [('size', wt.WORD), ('version', wt.WORD), ('flags', wt.DWORD),
                ('type', ct.c_ubyte), ('color', ct.c_ubyte), ('channels', ct.c_ubyte * 18),
                ('layerMask', wt.DWORD), ('visibleMask', wt.DWORD), ('damageMask', wt.DWORD)]


def _functions():
    user, gdi, gl = (ct.WinDLL(name, use_last_error=True)
                     for name in ('user32', 'gdi32', 'opengl32'))
    ptr, uint, integer, real = ct.c_void_p, ct.c_uint, ct.c_int, ct.c_double
    for dll, name, result, *args in (
        (user, 'GetDC', ptr, ptr), (user, 'ReleaseDC', integer, ptr, ptr),
        (gdi, 'ChoosePixelFormat', integer, ptr, ptr),
        (gdi, 'DescribePixelFormat', integer, ptr, integer, uint, ptr),
        (gdi, 'SetPixelFormat', integer, ptr, integer, ptr), (gdi, 'SwapBuffers', integer, ptr),
        (gl, 'wglCreateContext', ptr, ptr), (gl, 'wglDeleteContext', integer, ptr),
        (gl, 'wglMakeCurrent', integer, ptr, ptr), (gl, 'wglGetProcAddress', ptr, ct.c_char_p),
        (gl, 'glGetIntegerv', None, uint, ptr), (gl, 'glGetError', uint),
        (gl, 'glEnable', None, uint), (gl, 'glTexParameteri', None, uint, uint, integer),
        (gl, 'glPixelStorei', None, uint, integer),
        (gl, 'glTexImage2D', None, uint, integer, integer, integer, integer, integer, uint, uint, ptr),
        (gl, 'glInterleavedArrays', None, uint, integer, ptr),
        (gl, 'glNewList', None, uint, uint), (gl, 'glEndList', None),
        (gl, 'glDrawArrays', None, uint, integer, integer), (gl, 'glCallList', None, uint),
        (gl, 'glViewport', None, integer, integer, integer, integer),
        (gl, 'glMatrixMode', None, uint), (gl, 'glLoadIdentity', None),
        (gl, 'glFrustum', None, real, real, real, real, real, real),
        (gl, 'glRotated', None, real, real, real, real),
    ):
        fn = getattr(dll, name)
        fn.restype, fn.argtypes = result, args
    return user, gdi, gl


def _sphere(width, height):
    # A duplicated seam keeps interpolation local even when looking backwards.
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 361),
                           np.linspace(-np.pi / 2, np.pi / 2, 181))
    points = np.stack((lon / (2 * np.pi) + .5 + .5 / width,
                       lat / np.pi + .5 + .5 / height,
                       np.sin(lon) * np.cos(lat), -np.sin(lat),
                       -np.cos(lon) * np.cos(lat)), axis=-1).astype(np.float32)
    points[:, -1, 2:] = points[:, 0, 2:]
    points[[0, -1], :, 2::2] = 0
    return np.stack((points[:-1], points[1:]), axis=2).reshape(180, -1, 5)


class Panorama:
    """Own one compatibility context. All calls are made on the window thread."""
    def __init__(self, hwnd, image):
        self.hwnd = hwnd
        self.user, self.gdi, self.gl = _functions()
        self.rc = self.dc = self.viewport = None
        try:
            self._open()
            self._upload(image)
        except Exception:
            self.close()
            raise

    def _open(self):
        gl, gdi = self.gl, self.gdi
        self.dc = dc = self.user.GetDC(self.hwnd)
        if not dc:
            raise OSError('GetDC failed')
        # PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER
        desc = _PixelFormat(ct.sizeof(_PixelFormat), 1, 0x25, 0, 24)
        index = gdi.ChoosePixelFormat(dc, ct.byref(desc))
        if not index or not gdi.DescribePixelFormat(dc, index, desc.size, ct.byref(desc)):
            raise OSError('No OpenGL pixel format')
        if (desc.flags & 0x25) != 0x25 or desc.flags & 0x40:  # generic software driver
            raise OSError('Hardware OpenGL unavailable')
        if not gdi.SetPixelFormat(dc, index, ct.byref(desc)):
            raise OSError('SetPixelFormat failed')
        self.rc = gl.wglCreateContext(dc)
        if not self.rc or not gl.wglMakeCurrent(dc, self.rc):
            raise OSError('Cannot activate OpenGL')
        swap = gl.wglGetProcAddress(b'wglSwapIntervalEXT')
        if swap not in (None, 0, 1, 2, 3, ct.c_void_p(-1).value):
            ct.WINFUNCTYPE(ct.c_int, ct.c_int)(swap)(0)

    def _upload(self, image):
        gl = self.gl
        h, w, channels = image.shape
        if channels != 3 or image.dtype != np.uint8 or not image.flags.c_contiguous:
            raise ValueError('Expected packed RGB pixels')
        limit = ct.c_int()
        gl.glGetIntegerv(0x0D33, ct.byref(limit))  # GL_MAX_TEXTURE_SIZE
        if limit.value < max(w, h):
            raise OSError('Panorama exceeds texture limit')
        texture = 0x0DE1  # GL_TEXTURE_2D, default texture object in this private context
        gl.glEnable(texture)
        gl.glPixelStorei(0x0CF5, 1)  # GL_UNPACK_ALIGNMENT
        for param in (0x2800, 0x2801):  # MAG/MIN filter: linear, no mipmaps
            gl.glTexParameteri(texture, param, 0x2601)
        gl.glTexParameteri(texture, 0x2803, 0x812F)  # clamp T at poles, wrap S
        gl.glTexImage2D(texture, 0, 0x1907, w, h, 0, 0x1907, 0x1401, image.ctypes.data)
        vertices = _sphere(w, h)
        gl.glInterleavedArrays(0x2A27, 0, vertices.ctypes.data)  # GL_T2F_V3F
        gl.glNewList(1, 0x1300)  # GL_COMPILE captures vertex data, not the pointer
        for row in range(len(vertices)):
            gl.glDrawArrays(5, row * vertices.shape[1], vertices.shape[1])
        gl.glEndList()
        if gl.glGetError():
            raise OSError('OpenGL texture or geometry upload failed')

    def draw(self, yaw, pitch, fov, width, height):
        gl = self.gl
        if self.viewport != (width, height, fov):
            gl.glViewport(0, 0, width, height)
            gl.glMatrixMode(0x1701)  # projection
            gl.glLoadIdentity()
            x = .1 * math.tan(math.radians(fov) / 2)
            y = x * height / width
            gl.glFrustum(-x, x, -y, y, .1, 2.)
            gl.glMatrixMode(0x1700)  # modelview
            self.viewport = width, height, fov
        gl.glLoadIdentity()
        gl.glRotated(pitch, 1., 0., 0.)
        gl.glRotated(yaw, 0., 1., 0.)
        gl.glCallList(1)
        if gl.glGetError() or not self.gdi.SwapBuffers(self.dc):
            raise OSError('OpenGL presentation failed')

    def close(self):
        if self.rc:
            self.gl.wglMakeCurrent(None, None)
            self.gl.wglDeleteContext(self.rc)  # frees this context's texture and list
            self.rc = None
        if self.dc:
            self.user.ReleaseDC(self.hwnd, self.dc)
            self.dc = None

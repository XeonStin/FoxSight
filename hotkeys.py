"""Windows hotkeys run on a dedicated message loop, never a keyboard hook."""
import ctypes as ct
from ctypes import wintypes as wt
from threading import Event, Thread

user = ct.WinDLL('user32', use_last_error=True)
kernel = ct.WinDLL('kernel32', use_last_error=True)
user.GetMessageW.argtypes = [ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
user.GetMessageW.restype = ct.c_int
user.RegisterHotKey.argtypes = [wt.HWND, ct.c_int, wt.UINT, wt.UINT]
user.PostThreadMessageW.argtypes = [wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM]
WM_QUIT, WM_HOTKEY = 0x12, 0x312
CTRL_ALT_NOREPEAT = 0x4003
KEYS = {1: (0x77, 'center', 'Ctrl+Alt+F8'), 2: (0x78, 'pause', 'Ctrl+Alt+F9')}


class Hotkeys:
    def __init__(self, commands):
        self.commands = commands
        self.ready = Event()
        self.failed = []
        self.thread = Thread(target=self.listen, daemon=True)
        self.thread.start()
        self.ready.wait(1.)

    def listen(self):
        msg = wt.MSG()
        self.tid = kernel.GetCurrentThreadId()
        user.PeekMessageW(ct.byref(msg), None, 0, 0, 0)
        registered = []
        try:
            for key, (vk, _, title) in KEYS.items():
                if user.RegisterHotKey(None, key, CTRL_ALT_NOREPEAT, vk):
                    registered.append(key)
                else:
                    self.failed.append(title)
            self.ready.set()
            while user.GetMessageW(ct.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam in registered:
                    self.commands.put(KEYS[msg.wParam][1])
        finally:
            for key in registered:
                user.UnregisterHotKey(None, key)

    def close(self):
        if self.thread.is_alive() and self.ready.wait(1.):
            user.PostThreadMessageW(self.tid, WM_QUIT, 0, 0)
            self.thread.join(1.)

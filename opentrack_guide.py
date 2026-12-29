"""Illustrated, non-modal opentrack setup guide for FoxSight.

The cockpit owns when this window opens and whether an existing instance is
reused. This module only builds the guide window, navigates its steps and
opens Flight.txt on request. It never grabs focus or sends UDP.
"""
from __future__ import annotations

import os
from pathlib import Path
import tkinter as tk

BG = '#0e151e'
PANEL = '#192735'
SCREEN = '#080f16'
TEXT = '#e8f0fb'
MUTED = '#a1b7ca'
GREEN = '#68e4bf'
ACCENT = '#ffcf56'
DISABLED = '#708497'
ACTIVE = '#a9f4dc'
FONT = 'Microsoft YaHei UI'

WINDOW_TITLE = 'FoxSight · 狐瞳   /   opentrack 设置说明'

# (screenshot filename, heading, short instructions)
STEPS = (
    ('01-folder.png', '复制配置文件',
     '点“配置文件”→“打开配置目录”。从 FoxSight 程序目录复制 DCS-FoxSight.ini 到这里，不要覆盖同名个人配置。'),
    ('02-profile.png', '选择示例配置',
     '展开“配置文件”右侧的列表，选择 DCS-FoxSight.ini。找不到时，重启 opentrack 再试。'),
    ('03-input.png', '设置 UDP 输入',
     '“输入设备”选 UDP over network，点右边的小锤子。相机只由 FoxSight 打开。'),
    ('04-port.png', '核对端口和旋转',
     '端口与 FoxSight 一致（默认 4242）。偏航、俯仰、滚转均设为 0，点 OK。'),
    ('05-output.png', '设置输出和滤波器',
     '“输出协议”选 freetrack 2.0 Enhanced。“过滤器”留空或选 None，避免二次滤波。'),
    ('06-start.png', '启动接收',
     '确认 FoxSight 已校准并显示“跟踪中”，再点 opentrack 的“开始”。只看本地头瞄测试时不用启动接收。'),
    ('07-check.png', '转头检查两个数据栏',
     '右转看偏航，低头看俯仰。两栏读数都应随动作变化，方向为正。图中零值只标示位置，不代表已连接。'),
)

# Preferred screenshot area, plus fixed rows so the layout never jumps between steps.
IMAGE_WIDTH, IMAGE_HEIGHT = 600, 360
PAD_X = 16
PAD_TOP, PAD_BOTTOM = 8, 8
HEADER_HEIGHT = 28
GAP_HEADER = 6
GAP_IMAGE = 6
TITLE_HEIGHT = 30
GAP_TITLE = 2
DESC_HEIGHT = 76
GAP_FOOTER = 6
FOOTER_HEIGHT = 36
CHROME_HEIGHT = (PAD_TOP + HEADER_HEIGHT + GAP_HEADER + GAP_IMAGE + TITLE_HEIGHT
                 + GAP_TITLE + DESC_HEIGHT + GAP_FOOTER + FOOTER_HEIGHT + PAD_BOTTOM)
SCREEN_MARGIN_X = 24
SCREEN_MARGIN_Y = 80  # Title bar plus a typical taskbar.


def fit_viewport(screen_width, screen_height):
    """Fit the annotated screenshots while reserving room for instructions."""
    width = screen_width if isinstance(screen_width, (int, float)) and screen_width > 0 else 1280
    height = screen_height if isinstance(screen_height, (int, float)) and screen_height > 0 else 720
    available_w = width - 2 * SCREEN_MARGIN_X - 2 * PAD_X
    available_h = height - SCREEN_MARGIN_Y - CHROME_HEIGHT
    scale = min(1.0, max(0.0, available_w / IMAGE_WIDTH),
                max(0.0, available_h / IMAGE_HEIGHT))
    scale = max(scale, 0.1)
    return max(1, round(IMAGE_WIDTH * scale)), max(1, round(IMAGE_HEIGHT * scale))


def fit_image_size(source_width, source_height, box_width, box_height):
    """Fit an image inside a box without distortion or upscaling."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError('image size must be positive')
    box_width, box_height = max(1, int(box_width)), max(1, int(box_height))
    scale = min(1.0, box_width / source_width, box_height / source_height)
    return max(1, round(source_width * scale)), max(1, round(source_height * scale))


def load_photo(path, box_width, box_height):
    """Decode a screenshot and return a crisp, aspect-preserving Tk image."""
    # Imported lazily so importing the guide never pulls in a Tk image hook.
    from PIL import Image, ImageTk

    with Image.open(path) as source:
        source.load()
        source_width, source_height = source.size
        image = source.convert('RGB')
    target = fit_image_size(source_width, source_height, box_width, box_height)
    if target != (source_width, source_height):
        resampling = getattr(Image, 'Resampling', Image)
        image = image.resize(target, resampling.LANCZOS)
    return ImageTk.PhotoImage(image)


class GuideWindow(tk.Toplevel):
    """Non-modal illustrated guide; the main window handles reuse."""

    def __init__(self, master, image_dir, help_path=None):
        super().__init__(master)
        self.image_dir = Path(image_dir)
        self.help_path = Path(help_path) if help_path is not None else None
        self.closed = False
        self.finished = False
        self.step_index = 0
        self._photo = None
        self.screen_width, self.screen_height = self._screen_size()
        self.viewport = fit_viewport(self.screen_width, self.screen_height)
        self._setup_window()
        self._build_ui()
        self.show_step(0)

    # ----- window plumbing ------------------------------------------------
    def _screen_size(self):
        try:
            width = int(self.winfo_screenwidth())
            height = int(self.winfo_screenheight())
        except (tk.TclError, TypeError, ValueError):
            width = height = 0
        if width <= 0 or height <= 0:
            return 1280, 720
        return width, height

    def _position(self, width, height):
        x = y = None
        master = self.master
        if master is not None:
            try:
                if master.winfo_viewable():
                    x = master.winfo_rootx() + (master.winfo_width() - width) // 2
                    y = master.winfo_rooty() + (master.winfo_height() - height) // 2
            except (tk.TclError, AttributeError, TypeError, ValueError):
                x = y = None
        # Keep a bottom reserve for the title bar and taskbar; winfo_screenheight
        # includes both, and the window must not hide its footer underneath them.
        usable_height = max(1, self.screen_height - SCREEN_MARGIN_Y)
        if x is None or y is None:
            x = (self.screen_width - width) // 2
            y = (usable_height - height) // 2
        x = max(0, min(x, max(0, self.screen_width - width)))
        y = max(0, min(y, max(0, usable_height - height)))
        return x, y

    def _setup_window(self):
        self.title(WINDOW_TITLE)
        self.configure(bg=BG)
        self.resizable(False, False)
        self.protocol('WM_DELETE_WINDOW', self.close)
        width = self.viewport[0] + 2 * PAD_X
        height = self.viewport[1] + CHROME_HEIGHT
        x, y = self._position(width, height)
        self.geometry(f'{width}x{height}+{x}+{y}')

    # ----- layout ---------------------------------------------------------
    def _build_ui(self):
        view_w, view_h = self.viewport

        self.header = tk.Frame(self, bg=BG, height=HEADER_HEIGHT)
        self.header.pack(fill='x', padx=PAD_X, pady=(PAD_TOP, 0))
        self.header.pack_propagate(False)
        self.heading = tk.Label(
            self.header, text='opentrack 设置说明', bg=BG, fg=TEXT,
            font=(FONT, -18, 'bold'), anchor='w', bd=0, padx=0, pady=0,
            highlightthickness=0)
        self.heading.pack(side='left', fill='y')
        self.progress_label = tk.Label(
            self.header, text='', bg=BG, fg=ACCENT, font=(FONT, -15, 'bold'),
            anchor='e', bd=0, padx=0, pady=0, highlightthickness=0)
        self.progress_label.pack(side='right', fill='y')

        self.image_canvas = tk.Canvas(
            self, width=view_w, height=view_h, bg=SCREEN,
            highlightthickness=0, bd=0)
        self.image_canvas.pack(padx=PAD_X, pady=(GAP_HEADER, 0))

        self.title_frame = tk.Frame(self, bg=BG, height=TITLE_HEIGHT)
        self.title_frame.pack(fill='x', padx=PAD_X, pady=(GAP_IMAGE, 0))
        self.title_frame.pack_propagate(False)
        self.title_label = tk.Label(
            self.title_frame, text='', bg=BG, fg=TEXT, font=(FONT, -22, 'bold'),
            anchor='w', bd=0, padx=0, pady=0, highlightthickness=0)
        self.title_label.pack(fill='both', expand=True)

        self.body_frame = tk.Frame(self, bg=BG, height=DESC_HEIGHT)
        self.body_frame.pack(fill='x', padx=PAD_X, pady=(GAP_TITLE, 0))
        self.body_frame.pack_propagate(False)
        self.body_label = tk.Label(
            self.body_frame, text='', bg=BG, fg=TEXT, font=(FONT, -17),
            anchor='nw', justify='left', wraplength=view_w, height=3,
            bd=0, padx=0, pady=0, highlightthickness=0)
        self.body_label.pack(fill='both', expand=True)

        self.footer = tk.Frame(self, bg=BG, height=FOOTER_HEIGHT)
        self.footer.pack(fill='x', padx=PAD_X, pady=(GAP_FOOTER, PAD_BOTTOM))
        self.footer.pack_propagate(False)
        self.next_button = self._button(self.footer, '下一步', self.next_step, primary=True)
        self.next_button.pack(side='right')
        self.prev_button = self._button(self.footer, '上一步', self.prev_step)
        self.prev_button.pack(side='right', padx=(0, 8))
        self.help_button = self._button(self.footer, '打开 Flight.txt', self.open_help)
        self.help_button.pack(side='left')
        self.status_label = tk.Label(
            self.footer, text='', bg=BG, fg=MUTED, font=(FONT, -12),
            anchor='w', bd=0, padx=0, pady=0, highlightthickness=0)
        self.status_label.pack(side='left', fill='x', expand=True, padx=(10, 0))

    @staticmethod
    def _button(parent, text, command, primary=False):
        return tk.Button(
            parent, text=text, command=command, relief='flat', bd=0,
            padx=12, pady=4, bg=GREEN if primary else PANEL,
            fg=BG if primary else TEXT, disabledforeground=DISABLED,
            activebackground=ACTIVE, activeforeground=BG, cursor='hand2',
            font=(FONT, -14, 'bold' if primary else 'normal'), highlightthickness=0)

    # ----- steps ----------------------------------------------------------
    def show_step(self, index):
        if self.closed or not 0 <= index < len(STEPS):
            return False
        self.step_index = index
        filename, heading, instructions = STEPS[index]
        last = index == len(STEPS) - 1
        self.progress_label.configure(text=f'第 {index + 1} / {len(STEPS)} 步')
        self.title_label.configure(text=heading)
        self.body_label.configure(text=instructions)
        self.prev_button.configure(state='normal' if index > 0 else 'disabled',
                                   cursor='hand2' if index > 0 else 'arrow')
        self.next_button.configure(text='完成' if last else '下一步')
        self.status_label.configure(text='', fg=MUTED)
        self._show_image(filename)
        return True

    def _show_image(self, filename):
        self.image_canvas.delete('all')
        self._photo = None
        try:
            photo = load_photo(self.image_dir / filename, self.viewport[0], self.viewport[1])
        except Exception:
            # A missing or unreadable screenshot must never close the guide.
            self._show_missing(filename)
            return
        self._photo = photo
        center_x, center_y = self.viewport[0] // 2, self.viewport[1] // 2
        self.image_canvas.create_image(center_x, center_y, image=photo, anchor='center')

    def _show_missing(self, filename):
        center_x, center_y = self.viewport[0] // 2, self.viewport[1] // 2
        self.image_canvas.create_text(
            center_x, center_y,
            text=f'截图暂不可用\n{filename}\n\n请打开 Flight.txt 查看说明',
            fill=MUTED, font=(FONT, -16), justify='center',
            width=max(80, self.viewport[0] - 32))

    def prev_step(self):
        if self.closed or self.step_index == 0:
            return False
        return self.show_step(self.step_index - 1)

    def next_step(self):
        if self.closed:
            return False
        if self.step_index == len(STEPS) - 1:
            return self.finish()
        return self.show_step(self.step_index + 1)

    def finish(self):
        if self.closed:
            return False
        self.finished = True
        self.close()
        return True

    # ----- manual help ----------------------------------------------------
    def open_help(self):
        if self.closed:
            return False
        opener = getattr(os, 'startfile', None)
        if self.help_path is None or not callable(opener):
            self._set_status('无法打开 Flight.txt', error=True)
            return False
        try:
            opener(str(self.help_path))
        except OSError:
            self._set_status('无法打开 Flight.txt', error=True)
            return False
        self._set_status('已打开 Flight.txt')
        return True

    def _set_status(self, text, error=False):
        self.status_label.configure(text=text, fg=ACCENT if error else MUTED)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._photo = None
        try:
            self.destroy()
        except tk.TclError:
            pass

"""Personal-calibration wizard and preset manager for the flight window.

Only the Tk main thread touches widgets. Calibration runs in one dedicated
background thread and reports through a Queue drained by ``after`` callbacks.
Closing during capture cancels, then waits for that thread to exit. The window
is non-modal: opening it does not take input or tracking away from the parent.
"""
from __future__ import annotations

from collections import deque, namedtuple
import inspect
import math
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

import calibration
import presets

BG = '#0e151e'
CARD = '#192735'
TEXT = '#e8f0fb'
MUTED = '#a1b7ca'
GREEN = '#68e4bf'
WARN = '#f5b79d'
DISABLED = '#708497'
FONT = 'Microsoft YaHei UI'
EXPORT_SUFFIX = '.foxsight.json'
CURRENT_EXPORT_NAME = 'FoxSight-个人预设.foxsight.json'
RESULT_EXPORT_NAME = 'FoxSight-校准.foxsight.json'
POLL_MS = 40
WINDOW_WIDTH = 760
WRAP = 690

# Live calibration preview (left: overlaid camera frame, right: angle chart).
PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 240
CHART_WIDTH = 320
CHART_HEIGHT = 240
CHART_BG = '#0b131d'
GRID = '#1e3446'
AXIS = '#476982'
TRAIL = '#53b6d6'
PLOT_LEFT = 54.
PLOT_TOP = 18.
PLOT_SIZE = 186.
PLOT_RIGHT = PLOT_LEFT + PLOT_SIZE
PLOT_BOTTOM = PLOT_TOP + PLOT_SIZE
PLOT_CX = PLOT_LEFT + PLOT_SIZE / 2.
PLOT_CY = PLOT_TOP + PLOT_SIZE / 2.
NORMAL_HALF_RANGE = 20.
ZOOM_FACTOR = 3.
ZOOM_MIN_HALF = 6.  # Leave room for the suggested 3–5° diagonal on each axis.
TRAIL_MAX = 80
PREVIEW_STATUSES = ('idle', 'unavailable', 'zero', 'lost', 'cancelled', 'analysis', 'live')


def presets_path(prefs):
    return Path(prefs).with_name('personal-presets.json')


def tuning_line(profile):
    tuning = profile.tuning
    return (f'最低截止 {tuning.min_cutoff:.2f} · 响应 {tuning.beta:.3f} · '
            f'启动 {tuning.gate:.2f}')


def profile_summary(profile):
    return f'{tuning_line(profile)} · 采样 {profile.fps:.0f} FPS'


def _norm(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _accepts_keyword(func, name):
    """True when ``func`` accepts the keyword argument ``name``."""
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if (parameter.name == name and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)):
            return True
    return False


def _accepts_retry(func):
    """True when calibration.run supports the keyword-only ``retry`` event."""
    return _accepts_keyword(func, 'retry')


def _accepts_preview(func):
    """True when calibration.run supports the keyword-only ``preview`` callback."""
    return _accepts_keyword(func, 'preview')


def invoke_calibration(run, camera_id, cancel, progress, *, retry=None, preview_feed=None):
    """Call an injected calibration runner, passing only keywords it supports."""
    kwargs = {}
    if _accepts_keyword(run, 'retry'):
        kwargs['retry'] = retry
    if preview_feed is not None and _accepts_keyword(run, 'preview'):
        kwargs['preview'] = preview_feed.offer
    return run(camera_id, cancel, progress, **kwargs)


# ----- live preview plumbing ---------------------------------------------
PreviewSample = namedtuple('PreviewSample', 'rgb angles step radius tracked epoch')


def normalize_rgb(rgb):
    """Return a contiguous uint8 HxWx3 RGB array, or None for invalid input."""
    if not isinstance(rgb, np.ndarray):
        return None
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    return np.ascontiguousarray(rgb)


def clean_angles(angles):
    """Return finite ``(right-positive yaw, down-positive pitch)`` degrees or None."""
    if angles is None:
        return None
    try:
        yaw, pitch = float(angles[0]), float(angles[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (math.isfinite(yaw) and math.isfinite(pitch)):
        return None
    return yaw, pitch


def clean_radius(radius):
    """Return a positive finite centre-circle radius in degrees, or None."""
    if radius is None:
        return None
    try:
        value = float(radius)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0. else None


def clean_step(step):
    try:
        value = int(step)
    except (TypeError, ValueError):
        return 0
    return max(0, min(6, value))


class PreviewSlot:
    """Thread-safe mailbox keeping only the newest item (never a queue)."""

    def __init__(self):
        self._lock = Lock()
        self._item = None

    def put(self, item):
        if item is None:
            return False
        with self._lock:
            self._item = item
        return True

    def take(self):
        with self._lock:
            item, self._item = self._item, None
            return item

    def clear(self):
        with self._lock:
            self._item = None


class PreviewFeed:
    """Worker-side callback fed to calibration.run; newest frame overwrites older ones."""

    def __init__(self):
        self._lock = Lock()
        self._slot = PreviewSlot()
        self._active = True
        self._step = None
        self._lost = False
        self._epoch = 0

    def __call__(self, rgb, angles, step, radius, tracked):
        return self.offer(rgb, angles, step, radius, tracked)

    def offer(self, rgb=None, angles=None, step=0, radius=None, tracked=False):
        with self._lock:
            if not self._active:
                return False
            step = clean_step(step)
            tracked = bool(tracked)
            step_changed = self._step is not None and step != self._step
            # A loss/redo break or a step change bumps the epoch once.  The
            # marker rides on the next sample too, so it survives overwrite.
            if step_changed or (not tracked and not self._lost):
                self._epoch += 1
            self._step = step
            self._lost = not tracked
            self._slot.put(PreviewSample(
                normalize_rgb(rgb) if rgb is not None else None,
                clean_angles(angles) if tracked else None,
                step, clean_radius(radius), tracked, self._epoch))
            return True

    def take(self):
        return self._slot.take()

    def close(self):
        with self._lock:
            self._active = False
            self._slot.clear()


class PreviewState:
    """Main-thread view model for the angle chart (bounded trail, no fake points)."""

    def __init__(self, limit=TRAIL_MAX):
        self.limit = max(1, int(limit))
        self.trail = deque(maxlen=self.limit)
        self.status = 'idle'
        self.angles = None
        self.radius = None
        self.step = None
        self.epoch = None

    def reset(self, status='idle', radius=None):
        self.trail.clear()
        self.status = status if status in PREVIEW_STATUSES else 'idle'
        self.angles = None
        self.radius = clean_radius(radius)
        self.step = None
        self.epoch = None

    def clear(self, status):
        self.reset(status)

    def apply(self, sample):
        if sample is None:
            return self.status
        step = clean_step(sample.step)
        radius = clean_radius(sample.radius)
        changed = self.step is not None and step != self.step
        changed = changed or (self.epoch is not None and sample.epoch != self.epoch)
        if changed:
            self.trail.clear()
        self.step = step
        self.epoch = sample.epoch
        self.radius = radius
        if not sample.tracked:
            self.trail.clear()
            self.angles = None
            self.status = 'lost'
            return self.status
        angles = clean_angles(sample.angles)
        if angles is None:
            # Not zeroed yet (e.g. still step): never draw a fake origin dot.
            self.trail.clear()
            self.angles = None
            self.status = 'zero'
            return self.status
        self.angles = angles
        self.status = 'live'
        self.trail.append(angles)
        return self.status

    def redo(self):
        self.trail.clear()


# ----- angle chart geometry / rendering ----------------------------------
def chart_half_range(radius):
    """Half-width of the square plot in degrees; small-angle zoom when radius given."""
    r = clean_radius(radius)
    if r is None:
        return NORMAL_HALF_RANGE
    return min(NORMAL_HALF_RANGE, max(ZOOM_MIN_HALF, r * ZOOM_FACTOR))


def chart_tick_step(half):
    span = 2. * float(half)
    raw = span / 5. if span > 0 else 1.
    exponent = math.floor(math.log10(raw))
    base = raw / (10. ** exponent)
    for multiple in (1., 2., 2.5, 5., 10.):
        if base <= multiple + 1e-9:
            return multiple * (10. ** exponent)
    return 10. ** (exponent + 1)


def chart_ticks(half):
    step = chart_tick_step(half)
    start = math.ceil((-half) / step - 1e-9) * step
    ticks = []
    value = start
    while value <= half + 1e-9:
        rounded = round(value, 9)
        ticks.append(0.0 if abs(rounded) < 1e-9 else rounded)
        value += step
    return ticks


def format_tick(value):
    if abs(value) < 1e-9:
        return '0°'
    if abs(value - round(value)) < 1e-9:
        return f'{int(round(value)):+d}°'
    return f'{value:+.1f}°'


def chart_point(yaw, pitch, half, clamp=True):
    """Map (right-positive yaw, down-positive pitch) degrees to canvas pixels."""
    scale = PLOT_SIZE / (2. * half)
    x = PLOT_CX + yaw * scale
    y = PLOT_CY + pitch * scale
    if clamp:
        x = min(PLOT_RIGHT, max(PLOT_LEFT, x))
        y = min(PLOT_BOTTOM, max(PLOT_TOP, y))
    return x, y


def bounded_trail(trail, limit=TRAIL_MAX):
    points = []
    for item in trail or ():
        try:
            yaw, pitch = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if math.isfinite(yaw) and math.isfinite(pitch):
            points.append((yaw, pitch))
    return points[-max(1, int(limit)):]


CHART_MESSAGES = {
    'idle': ('等待实时画面…', '开始采集后显示角度与轨迹', MUTED),
    'unavailable': ('实时预览不可用', '当前校准流程仅提供文字提示', MUTED),
    'zero': ('尚未确定零点', '请正视屏幕保持静止\n确定零点后再显示角度光点', WARN),
    'lost': ('跟踪中断', '未检测到人脸，请回到画面中央\n轨迹已清除，恢复后重新记录', WARN),
    'cancelled': ('已取消采集', '画面已清除', TEXT),
    'analysis': ('正在分析校准数据…', '画面已清除', TEXT),
}


def draw_chart(canvas, *, status='idle', angles=None, radius=None, trail=()):
    """Draw the yaw/pitch chart on a Tk Canvas (or a test double)."""
    canvas.delete('all')
    if status not in PREVIEW_STATUSES:
        status = 'idle'
    r = clean_radius(radius)
    half = chart_half_range(r)
    scale = PLOT_SIZE / (2. * half)
    clean = clean_angles(angles) if status == 'live' else None
    if status == 'live' and clean is None:
        status = 'zero'
    live = status == 'live' and clean is not None
    ticks = chart_ticks(half)

    canvas.create_rectangle(0, 0, CHART_WIDTH, CHART_HEIGHT, fill=CHART_BG, outline='')
    for value in ticks:
        x = PLOT_CX + value * scale
        y = PLOT_CY + value * scale
        if abs(value) > 1e-9:
            canvas.create_line(x, PLOT_TOP, x, PLOT_BOTTOM, fill=GRID, width=1)
            canvas.create_line(PLOT_LEFT, y, PLOT_RIGHT, y, fill=GRID, width=1)
        canvas.create_text(x, PLOT_BOTTOM + 4, text=format_tick(value), anchor='n',
                           fill=MUTED, font=(FONT, -10))
        canvas.create_text(PLOT_LEFT - 6, y, text=format_tick(value), anchor='e',
                           fill=MUTED, font=(FONT, -10))
    canvas.create_line(PLOT_LEFT, PLOT_CY, PLOT_RIGHT, PLOT_CY, fill=AXIS, width=1)
    canvas.create_line(PLOT_CX, PLOT_TOP, PLOT_CX, PLOT_BOTTOM, fill=AXIS, width=1)
    canvas.create_rectangle(PLOT_LEFT, PLOT_TOP, PLOT_RIGHT, PLOT_BOTTOM,
                            outline='#2c485d', width=1)
    canvas.create_text(PLOT_CX, CHART_HEIGHT - 4, text='偏航（右转 +）→', anchor='s',
                       fill=MUTED, font=(FONT, -10))

    yaw_text = '—' if clean is None else f'{clean[0]:+.1f}°'
    pitch_text = '—' if clean is None else f'{clean[1]:+.1f}°'
    value_color = GREEN if live else MUTED
    canvas.create_text(250, 6, text='偏航', anchor='nw', fill=MUTED, font=(FONT, -10))
    canvas.create_text(250, 20, text=yaw_text, anchor='nw', fill=value_color,
                       font=(FONT, -15, 'bold'))
    canvas.create_text(250, 48, text='俯仰', anchor='nw', fill=MUTED, font=(FONT, -10))
    canvas.create_text(250, 62, text=pitch_text, anchor='nw', fill=value_color,
                       font=(FONT, -15, 'bold'))
    canvas.create_text(250, 96, text='右转 → 正', anchor='nw', fill=MUTED,
                       font=(FONT, -10))
    canvas.create_text(250, 112, text='低头 ↓ 正', anchor='nw', fill=MUTED,
                       font=(FONT, -10))

    circle_px = None
    inside = None
    if r is not None:
        circle_px = min(r * scale, PLOT_SIZE / 2.)
        inside = bool(live and math.hypot(clean[0], clean[1]) <= r + 1e-9)
        if not live:
            circle_color = MUTED
        elif inside:
            circle_color = GREEN
        else:
            circle_color = WARN
        canvas.create_oval(PLOT_CX - circle_px, PLOT_CY - circle_px,
                           PLOT_CX + circle_px, PLOT_CY + circle_px,
                           outline=circle_color, dash=(4, 3), width=2)
        canvas.create_text(250, 136, text='中心圈半径', anchor='nw', fill=MUTED,
                           font=(FONT, -10))
        canvas.create_text(250, 150, text=f'{r:.1f}°', anchor='nw', fill=circle_color,
                           font=(FONT, -12, 'bold'))
        if live:
            canvas.create_text(250, 172, text='圈内' if inside else '圈外',
                               anchor='nw', fill=circle_color, font=(FONT, -11, 'bold'))
        canvas.create_text(250, 194, text='小角度放大', anchor='nw', fill=MUTED,
                           font=(FONT, -9))

    point = None
    trail_points = []
    if live:
        trail_points = bounded_trail(trail)
        coords = []
        for yaw, pitch in trail_points:
            x, y = chart_point(yaw, pitch, half)
            coords.extend((x, y))
        if len(trail_points) >= 2:
            canvas.create_line(*coords, fill=TRAIL, width=2,
                               capstyle='round', joinstyle='round')
        x, y = chart_point(clean[0], clean[1], half)
        point = (x, y)
        dot_color = GREEN
        if r is not None:
            dot_color = GREEN if inside else WARN
        canvas.create_oval(x - 7, y - 7, x + 7, y + 7, outline=dot_color, width=1)
        canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill=dot_color, outline='')

    if not live:
        title, subtitle, color = CHART_MESSAGES.get(status, CHART_MESSAGES['idle'])
        box_w, box_h = 176, 72
        canvas.create_rectangle(PLOT_CX - box_w / 2, PLOT_CY - box_h / 2,
                                PLOT_CX + box_w / 2, PLOT_CY + box_h / 2,
                                fill=CHART_BG, outline='#2c485d')
        canvas.create_text(PLOT_CX, PLOT_CY - 17, text=title, fill=color,
                           font=(FONT, -14, 'bold'))
        canvas.create_text(PLOT_CX, PLOT_CY + 12, text=subtitle, fill=MUTED,
                           justify='center', font=(FONT, -10), width=box_w - 12)

    return {
        'status': status,
        'half': half,
        'ticks': ticks,
        'point': point,
        'circle_radius': circle_px,
        'inside': inside,
        'trail_points': len(trail_points),
    }


def export_target(path, prefs):
    """Validate an export destination and enforce the .foxsight.json suffix."""
    raw = Path(path)
    if (not raw.name or raw.name in ('.', '..') or str(path).endswith(('/', '\\'))
            or raw.is_dir()):
        raise ValueError('请选择有效的保存文件名。')
    internal = {_norm(prefs), _norm(presets_path(prefs))}
    if _norm(raw) in internal:
        raise ValueError('不能覆盖 FoxSight 的内部设置文件，请换一个文件名。')
    if not raw.name.lower().endswith(EXPORT_SUFFIX):
        raw = raw.with_name(raw.name + EXPORT_SUFFIX)
    if raw.is_dir():
        raise ValueError('请选择有效的保存文件名。')
    if _norm(raw) in internal:
        raise ValueError('不能覆盖 FoxSight 的内部设置文件，请换一个文件名。')
    return raw


class PresetWindow(tk.Toplevel):
    """Non-modal window: preset overview, calibration flow, preview."""

    def __init__(self, master, *, camera_id, camera_label, prefs,
                 on_change=None, on_close=None, run_calibration=None):
        super().__init__(master)
        self.camera_id = camera_id
        self.camera_label = camera_label or camera_id
        self.prefs = Path(prefs)
        self.on_change = on_change
        self.on_close = on_close
        self.run_calibration = run_calibration or calibration.run

        self.capturing = False
        self.closed = False
        self.close_requested = False
        self.cancel_event = None
        self.retry_event = None
        self.analysis_event = None
        self.worker = None
        self.events = Queue()
        self.report = None
        self.preview_profile = None
        self.preview_source = ''
        self.page = None
        self.progress_value = 0.
        self._poll_id = None
        self.preview_feed = None
        self.preview_state = PreviewState()
        self.preview_photo = None
        self.camera_canvas = None
        self.camera_photo_id = None
        self.camera_placeholder = None
        self.chart_canvas = None
        self._preview_available = False

        self.title('FoxSight · 狐瞳   /   个性化校准与预设')
        self.configure(bg=BG)
        self.resizable(False, False)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.option_add('*Font', (FONT, -14))
        try:
            self.transient(master)
        except tk.TclError:
            pass

        tk.Frame(self, bg=BG, width=WINDOW_WIDTH, height=1).pack()
        self.body = tk.Frame(self, bg=BG, padx=26, pady=18)
        self.body.pack(fill='both', expand=True)

        self.show_overview()
        self._center()
        self._focus_window()

    # ----- window plumbing ------------------------------------------------
    def _center(self):
        try:
            self.update_idletasks()
            master = self.master
            if not master.winfo_viewable():
                return
            width, height = self.winfo_reqwidth(), self.winfo_reqheight()
            x = master.winfo_rootx() + max(0, (master.winfo_width() - width) // 2)
            y = master.winfo_rooty() + max(0, (master.winfo_height() - height) // 2)
            self.geometry(f'+{x}+{y}')
        except tk.TclError:
            pass

    def _focus_window(self):
        try:
            self.update_idletasks()
            self.focus_set()
        except tk.TclError:
            pass

    def _clear(self):
        self._forget_preview_widgets()
        for child in self.body.winfo_children():
            child.destroy()

    # ----- live preview helpers (main thread only) ------------------------
    def _forget_preview_widgets(self):
        self.preview_photo = None
        self.camera_canvas = None
        self.camera_photo_id = None
        self.camera_placeholder = None
        self.chart_canvas = None

    def _stop_preview(self):
        feed, self.preview_feed = self.preview_feed, None
        if feed is not None:
            feed.close()

    def _clear_camera(self, message='等待实时画面…'):
        self.preview_photo = None
        canvas = self.camera_canvas
        if canvas is None:
            return
        try:
            if not canvas.winfo_exists():
                return
            if self.camera_photo_id is not None:
                canvas.itemconfig(self.camera_photo_id, image='')
            if self.camera_placeholder is not None:
                canvas.itemconfig(self.camera_placeholder, state='normal', text=message)
        except tk.TclError:
            pass

    def _show_preview_frame(self, rgb):
        data = normalize_rgb(rgb)
        if data is None:
            self._clear_camera('画面格式无效')
            return False
        canvas = self.camera_canvas
        if canvas is None:
            return False
        try:
            if not canvas.winfo_exists():
                return False
            image = Image.fromarray(data)
            photo = self.preview_photo
            if photo is None or (photo.width(), photo.height()) != image.size:
                photo = ImageTk.PhotoImage(image)
                self.preview_photo = photo
                canvas.itemconfig(self.camera_photo_id, image=photo)
            else:
                photo.paste(image)
            canvas.itemconfig(self.camera_placeholder, state='hidden')
            return True
        except (tk.TclError, RuntimeError):
            self._clear_camera('无法显示实时画面')
            return False

    def _draw_preview_chart(self):
        canvas = self.chart_canvas
        if canvas is None:
            return
        state = self.preview_state
        try:
            if not canvas.winfo_exists():
                return
            draw_chart(canvas, status=state.status, angles=state.angles,
                       radius=state.radius, trail=state.trail)
        except tk.TclError:
            pass

    def _apply_preview_sample(self, sample):
        status = self.preview_state.apply(sample)
        if sample is not None and sample.rgb is not None:
            self._show_preview_frame(sample.rgb)
        elif status == 'lost':
            self._clear_camera('跟踪中断\n等待画面…')
        elif status == 'zero':
            self._clear_camera('等待画面…')
        else:
            self._clear_camera('等待实时画面…')
        self._draw_preview_chart()
        return status

    def _consume_latest_preview(self):
        feed = self.preview_feed
        if feed is None:
            return False
        if (not self.capturing or self.closed or self.close_requested
                or (self.cancel_event is not None and self.cancel_event.is_set())
                or (self.analysis_event is not None and self.analysis_event.is_set())):
            self._stop_preview()
            return False
        sample = feed.take()
        if sample is None:
            return False
        self._apply_preview_sample(sample)
        return True

    def _notify_change(self):
        if self.on_change is not None:
            self.on_change()

    def _label(self, parent, text='', size=14, fg=TEXT, bold=False, **kwargs):
        return tk.Label(parent, text=text, bg=parent['bg'], fg=fg,
                        font=(FONT, -size, 'bold' if bold else 'normal'), **kwargs)

    def _button(self, parent, text, command, primary=False, danger=False):
        if primary:
            bg, fg, active, active_fg = GREEN, BG, '#a9f4dc', BG
        elif danger:
            bg, fg, active, active_fg = CARD, WARN, '#2b4053', TEXT
        else:
            bg, fg, active, active_fg = CARD, TEXT, '#2b4053', TEXT
        return tk.Button(parent, text=text, command=command, relief='flat', bd=0,
                         padx=14, pady=6, bg=bg, fg=fg, activebackground=active,
                         activeforeground=active_fg, disabledforeground=DISABLED,
                         cursor='hand2', font=(FONT, -14, 'bold' if primary else 'normal'))

    def _card(self, parent):
        return tk.Frame(parent, bg=CARD, padx=16, pady=12)

    def _header(self, title, subtitle=None):
        self._label(self.body, title, 22, TEXT, True).pack(anchor='w')
        if subtitle:
            self._label(self.body, subtitle, 13, MUTED, wraplength=WRAP,
                        justify='left').pack(anchor='w', pady=(2, 0))

    def _set_message(self, label, text, color=GREEN):
        if label is not None:
            try:
                if label.winfo_exists():
                    label.config(text=text, fg=color)
            except tk.TclError:
                pass

    def _device(self):
        try:
            profile, enabled = presets.load_device(presets_path(self.prefs), self.camera_id)
        except (ValueError, OSError):
            return None, False
        return (profile, bool(enabled)) if profile is not None else (None, False)

    # ----- overview / preset manager -------------------------------------
    def show_overview(self, message=None, color=GREEN):
        self._clear()
        self.page = 'overview'
        self._header('个性化校准 · 预设', f'当前摄像头：{self.camera_label}')
        profile, enabled = self._device()

        card = self._card(self.body)
        card.pack(fill='x', pady=(14, 0))
        if profile is None:
            state, state_color = '尚未保存个人预设', MUTED
            detail = '当前使用原版 One Euro。个性化参数只作用于这个摄像头。'
        elif enabled:
            state, state_color = '已启用个人预设', GREEN
            detail = profile_summary(profile)
        else:
            state, state_color = '已保存个人预设，当前未启用', TEXT
            detail = profile_summary(profile) + '\n当前使用原版 One Euro，副本仍保留。'
        self.status_label = self._label(card, state, 17, state_color, True)
        self.status_label.pack(anchor='w')
        self.profile_label = self._label(card, detail, 13, TEXT, wraplength=WRAP - 36,
                                         justify='left')
        self.profile_label.pack(anchor='w', pady=(4, 0))
        self._label(card, '启用后，开启飞行时本摄像头自动使用个性化 One Euro；'
                          '端口、轴方向和其他摄像头不受影响。',
                    12, MUTED, wraplength=WRAP - 36, justify='left').pack(anchor='w', pady=(6, 0))

        self.message_label = self._label(self.body, '', 13, color, wraplength=WRAP,
                                         justify='left')
        self.message_label.pack(anchor='w', pady=(10, 0))
        if message:
            self._set_message(self.message_label, message, color)

        self.start_btn = self._button(self.body, '开始个性化校准',
                                      self.show_prepare, primary=True)
        self.start_btn.pack(fill='x', pady=(8, 0))

        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(8, 0))
        self.load_btn = self._button(row, '从文件加载…', self.choose_load_file)
        self.load_btn.pack(side='left', fill='x', expand=True)
        self.export_btn = self._button(row, '导出当前预设…', self.choose_export_current)
        self.export_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        if profile is None:
            self.export_btn.config(state='disabled', cursor='arrow')

        row2 = tk.Frame(self.body, bg=BG)
        row2.pack(fill='x', pady=(8, 0))
        pad = (0, 0)
        if profile is not None and not enabled:
            self.enable_btn = self._button(row2, '重新启用', self.re_enable, primary=True)
            self.enable_btn.pack(side='left', fill='x', expand=True)
            pad = (8, 0)
        self.restore_btn = self._button(row2, '恢复默认', self.restore_default, danger=True)
        self.restore_btn.pack(side='left', fill='x', expand=True, padx=pad)
        if not (profile is not None and enabled):
            self.restore_btn.config(state='disabled', cursor='arrow')
        self.close_btn = self._button(row2, '关闭', self.close)
        self.close_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))

    def re_enable(self):
        profile, _enabled = self._device()
        if profile is None:
            self.show_overview('没有可重新启用的个人预设。', WARN)
            return False
        try:
            presets.save_device(presets_path(self.prefs), self.camera_id, profile, True)
        except (ValueError, OSError) as exc:
            self.show_overview(f'重新启用失败，当前设置未改变：{exc}', WARN)
            return False
        self._notify_change()
        self.show_overview('已重新启用个人预设（仅当前摄像头）。')
        return True

    def set_message(self, text, color=GREEN):
        self._set_message(getattr(self, 'message_label', None)
                          if self.page == 'overview' else
                          getattr(self, 'result_message', None), text, color)

    # ----- preparation ----------------------------------------------------
    def show_prepare(self, message=None):
        self._clear()
        self.page = 'prepare'
        self._header('开始前确认', f'当前摄像头：{self.camera_label}')

        card = self._card(self.body)
        card.pack(fill='x', pady=(14, 0))
        self._label(card, '将使用摄像头', 12, MUTED).pack(anchor='w')
        self._label(card, self.camera_label, 18, TEXT, True, wraplength=WRAP - 36,
                    justify='left').pack(anchor='w', pady=(2, 0))

        card2 = self._card(self.body)
        card2.pack(fill='x', pady=(10, 0))
        self._label(card2, '按动作逐步进行的向导', 15, GREEN, True).pack(anchor='w')
        steps = (
            '1. 保持平时坐姿，正对屏幕，让整张脸完整入镜。\n'
            '2. 光线均匀，避免逆光和强反光；戴眼镜也可以直接测试。\n'
            '3. 按提示完成：正视静止、缓慢转头、斜向微调、左右快转急停、点头、回正；'
            '动作到位后自动进入下一步。\n'
            '4. 没做好可点击“重做当前动作”，采集时不要移动摄像头；'
            '只在本机内存中分析姿态与质量，不录像、不发送 UDP。'
        )
        self._label(card2, steps, 13, TEXT, wraplength=WRAP - 36, justify='left').pack(
            anchor='w', pady=(4, 0))

        if message:
            self._label(self.body, message, 13, GREEN, wraplength=WRAP,
                        justify='left').pack(anchor='w', pady=(10, 0))
        self._label(self.body, '点击“开始采集”才会打开摄像头。可随时取消；只有主动应用结果才会更改预设。',
                    12, MUTED, wraplength=WRAP, justify='left').pack(anchor='w', pady=(10, 0))

        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(14, 0))
        self.start_capture_btn = self._button(row, '开始采集', self.start_capture, primary=True)
        self.start_capture_btn.pack(side='left', fill='x', expand=True)
        self.back_btn = self._button(row, '返回', self.show_overview)
        self.back_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        self._center()

    # ----- capture / progress --------------------------------------------
    def show_progress(self):
        self._clear()
        self.page = 'progress'
        self._header('正在个性化校准', f'摄像头：{self.camera_label}')

        self.preview_state.reset('idle' if self._preview_available else 'unavailable')
        preview_row = tk.Frame(self.body, bg=BG)
        preview_row.pack(fill='x', pady=(10, 0))
        camera_card = tk.Frame(preview_row, bg=CARD, padx=4, pady=4)
        camera_card.pack(side='left')
        self.camera_canvas = tk.Canvas(camera_card, width=PREVIEW_WIDTH,
                                       height=PREVIEW_HEIGHT, bg=CHART_BG,
                                       highlightthickness=0, bd=0)
        self.camera_canvas.pack()
        self.camera_photo_id = self.camera_canvas.create_image(0, 0, anchor='nw')
        placeholder = ('等待实时画面…' if self._preview_available
                       else '当前校准流程不提供实时预览\n仅显示文字提示')
        self.camera_placeholder = self.camera_canvas.create_text(
            PREVIEW_WIDTH // 2, PREVIEW_HEIGHT // 2, text=placeholder, fill=MUTED,
            font=(FONT, -12), justify='center', width=PREVIEW_WIDTH - 48)
        chart_card = tk.Frame(preview_row, bg=CARD, padx=4, pady=4)
        chart_card.pack(side='left', padx=(8, 0))
        self.chart_canvas = tk.Canvas(chart_card, width=CHART_WIDTH,
                                      height=CHART_HEIGHT, bg=CHART_BG,
                                      highlightthickness=0, bd=0)
        self.chart_canvas.pack()
        self._draw_preview_chart()

        self.action_label = self._label(self.body, '准备打开摄像头…', 18, TEXT, True,
                                        wraplength=WRAP, justify='left', height=1)
        self.action_label.pack(anchor='w', pady=(10, 0))
        self.detail_label = self._label(self.body, '正在预热，请正视屏幕。', 14, GREEN,
                                        wraplength=WRAP, justify='left', height=1)
        self.detail_label.pack(anchor='w', pady=(2, 0))

        bar_row = tk.Frame(self.body, bg=BG)
        bar_row.pack(fill='x', pady=(8, 0))
        try:
            ttk.Style(self).configure(
                'Calibration.Horizontal.TProgressbar', troughcolor=CARD, background=GREEN,
                bordercolor=CARD, lightcolor=GREEN, darkcolor=GREEN, thickness=10)
        except tk.TclError:
            pass
        self.progress_bar = ttk.Progressbar(bar_row, style='Calibration.Horizontal.TProgressbar',
                                            mode='determinate', maximum=100.0, value=0.0)
        self.progress_bar.pack(side='left', fill='x', expand=True)
        self.percent_label = self._label(bar_row, '0%', 13, MUTED)
        self.percent_label.pack(side='right', padx=(10, 0))

        self._label(self.body, '按提示完成动作，动作到位后自动进入下一步；没做好可点击'
                              '“重做当前动作”。\n采集只读取姿态与跟踪质量，不录制视频、'
                              '不发送 UDP。关闭窗口会取消并释放摄像头。',
                    12, MUTED, wraplength=WRAP, justify='left').pack(anchor='w', pady=(8, 0))

        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(10, 0))
        self.cancel_btn = self._button(row, '取消采集', self.cancel_capture, danger=True)
        self.cancel_btn.pack(side='right')
        self.redo_btn = self._button(row, '重做当前动作', self.redo_current)
        self.redo_btn.pack(side='right', padx=(0, 8))
        self._refresh_redo()
        self._center()

    def _apply_progress(self, text, fraction):
        try:
            fraction = max(0., min(1., float(fraction)))
        except (TypeError, ValueError):
            fraction = 0.
        lines = [line.strip() for line in str(text or '').splitlines() if line.strip()]
        if self.page == 'progress':
            try:
                self.action_label.config(text=lines[0] if lines else '准备中…')
                self.detail_label.config(text='\n'.join(lines[1:2]))
                self.progress_bar['value'] = fraction * 100.
                self.percent_label.config(text=f'{round(fraction * 100)}%')
            except tk.TclError:
                return
        self.progress_value = fraction
        if fraction >= .8 and self.analysis_event is not None:
            self.analysis_event.set()
            # Analysis releases the camera: drop the last frame immediately.
            self._stop_preview()
            self.preview_state.clear('analysis')
            self._clear_camera('采集完成，正在分析…\n画面已清除')
            self._draw_preview_chart()
        self._refresh_redo()

    def _can_redo(self):
        return bool(self.capturing and not self.closed and not self.close_requested
                    and self.cancel_event is not None and not self.cancel_event.is_set()
                    and self.retry_event is not None and self.progress_value < .8
                    and (self.analysis_event is None or not self.analysis_event.is_set()))

    def _refresh_redo(self):
        if self.page != 'progress':
            return
        button = getattr(self, 'redo_btn', None)
        if button is None:
            return
        allowed = self._can_redo()
        try:
            if button.winfo_exists():
                button.config(state='normal' if allowed else 'disabled',
                              cursor='hand2' if allowed else 'arrow')
        except tk.TclError:
            pass

    def redo_current(self):
        """Ask the capture thread to repeat the current action."""
        if not self._can_redo():
            return False
        self.retry_event.set()
        self.preview_state.redo()
        self._draw_preview_chart()
        return True

    def start_capture(self):
        if self.capturing or self.closed:
            return
        self.report = None
        self.cancel_event = Event()
        self.retry_event = Event()
        self.analysis_event = Event()
        self.progress_value = 0.
        self.capturing = True
        self.close_requested = False
        while True:
            try:
                self.events.get_nowait()
            except Empty:
                break
        events, run = self.events, self.run_calibration
        pass_preview = _accepts_preview(run)
        preview_feed = PreviewFeed() if pass_preview else None
        self.preview_feed = preview_feed
        self._preview_available = pass_preview
        self.show_progress()
        cancel, retry = self.cancel_event, self.retry_event
        analysis_phase = self.analysis_event

        def progress(text, fraction):
            try:
                if float(fraction) >= .8:
                    analysis_phase.set()
            except (TypeError, ValueError):
                pass
            events.put(('progress', (text, fraction)))

        def work():
            try:
                result = invoke_calibration(run, self.camera_id, cancel, progress,
                                            retry=retry, preview_feed=preview_feed)
            except Exception as exc:
                events.put(('error', exc))
            else:
                events.put(('cancelled' if result is None else 'result', result))

        self.worker = Thread(target=work, name='calibration-wizard', daemon=True)
        self.worker.start()
        self._poll_id = self.after(POLL_MS, self._poll)

    def _poll(self):
        self._poll_id = None
        if self.closed:
            return
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except Empty:
                break
            if kind == 'progress':
                cancelling = self.cancel_event is not None and self.cancel_event.is_set()
                if self.capturing and not self.close_requested and not cancelling:
                    self._apply_progress(*payload)
            elif kind in ('result', 'cancelled', 'error'):
                self._finish_worker(kind, payload)
                if self.closed:
                    return
        if self.capturing:
            # One latest frame per Tk poll; the slot never queues frames.
            self._consume_latest_preview()
            if self.closed:
                return
            self._poll_id = self.after(POLL_MS, self._poll)
        elif self.page == 'progress':
            self.show_overview('校准已中断，当前设置没有改变。', WARN)

    def _finish_worker(self, kind, payload):
        # The terminal event is the worker's last action; wait for real exit.
        if self.worker is not None:
            self.worker.join()
        self._stop_preview()
        self.preview_state.clear('idle')
        self.preview_photo = None
        self.capturing = False
        self.cancel_event = None
        self.retry_event = None
        self.analysis_event = None
        if self.close_requested:
            self._destroy()
            return
        if kind == 'result':
            self.report = payload
            self.show_result()
        elif kind == 'cancelled':
            self.report = None
            self.show_overview('已取消校准，当前设置没有改变。')
        else:
            self.report = None
            self.show_error(payload)

    def cancel_capture(self):
        if not self.capturing:
            return
        if self.cancel_event is not None:
            self.cancel_event.set()
        self._stop_preview()
        self.preview_state.clear('cancelled')
        self._clear_camera('正在取消采集…\n画面已清除')
        self._draw_preview_chart()
        self._refresh_redo()
        try:
            if self.page == 'progress' and self.cancel_btn.winfo_exists():
                self.cancel_btn.config(state='disabled', cursor='arrow')
                self.action_label.config(text='正在取消…')
                self.detail_label.config(
                    text='正在释放摄像头，随后关闭窗口…' if self.close_requested
                    else '正在释放摄像头，请稍候。')
        except tk.TclError:
            pass

    # ----- result ---------------------------------------------------------
    def show_result(self, message=None):
        report = self.report
        profile = getattr(report, 'profile', None) if report is not None else None
        summary = getattr(report, 'summary', '') if report is not None else ''
        self._clear()
        self.page = 'result'
        self._header('校准结果', f'摄像头：{self.camera_label}')

        card = self._card(self.body)
        card.pack(fill='x', pady=(14, 0))
        self._label(card, '与原版 One Euro 对比', 13, MUTED).pack(anchor='w')
        self.summary_label = self._label(card, summary or '没有可显示的比较结果。', 15, TEXT,
                                         wraplength=WRAP - 36, justify='left')
        self.summary_label.pack(anchor='w', pady=(4, 0))

        card2 = self._card(self.body)
        card2.pack(fill='x', pady=(10, 0))
        if profile is not None:
            self._label(card2, '建议：保存并启用个人预设', 16, GREEN, True).pack(anchor='w')
            detail = profile_summary(profile)
        else:
            self._label(card2, '建议：保留原版 One Euro', 16, GREEN, True).pack(anchor='w')
            detail = '本次动作数据下，个性化没有明显收益，默认方案更稳妥。'
        self.params_label = self._label(card2, detail, 13, TEXT, wraplength=WRAP - 36,
                                        justify='left')
        self.params_label.pack(anchor='w', pady=(4, 0))

        self._label(self.body, '结果尚未应用。只有点击“应用个人预设”才会替换当前摄像头的个人预设；'
                              '失败时保留原设置。',
                    12, MUTED, wraplength=WRAP, justify='left').pack(anchor='w', pady=(10, 0))
        self.result_message = self._label(self.body, '', 13, GREEN, wraplength=WRAP,
                                          justify='left')
        self.result_message.pack(anchor='w', pady=(6, 0))
        if message:
            self._set_message(self.result_message, message)

        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(10, 0))
        self.apply_btn = self._button(row, '应用个人预设', self.apply_result, primary=True)
        self.apply_btn.pack(side='left', fill='x', expand=True)
        if profile is None:
            self.apply_btn.config(state='disabled', cursor='arrow')
        self.keep_btn = self._button(row, '保留当前', self.keep_current)
        self.keep_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))

        row2 = tk.Frame(self.body, bg=BG)
        row2.pack(fill='x', pady=(8, 0))
        self.retry_btn = self._button(row2, '重试', self.show_prepare)
        self.retry_btn.pack(side='left', fill='x', expand=True)
        self.export_result_btn = self._button(row2, '导出新结果…', self.choose_export_result)
        self.export_result_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        if profile is None:
            self.export_result_btn.config(state='disabled', cursor='arrow')
        self.restore_result_btn = self._button(row2, '恢复默认', self.restore_default, danger=True)
        self.restore_result_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        self._center()

    def set_result_message(self, text, color=GREEN):
        self._set_message(getattr(self, 'result_message', None), text, color)

    def apply_result(self):
        report = self.report
        profile = getattr(report, 'profile', None) if report is not None else None
        if profile is None:
            self.set_result_message('本次没有可应用的个人预设，请保留原版 One Euro 或重试。', WARN)
            return False
        try:
            presets.save_device(presets_path(self.prefs), self.camera_id, profile, True)
        except (ValueError, OSError) as exc:
            self.set_result_message(f'应用失败，当前设置未改变：{exc}', WARN)
            return False
        self._notify_change()
        self.report = None
        self.show_overview('已应用新结果并启用（仅当前摄像头）。')
        return True

    def keep_current(self):
        self.report = None
        self.show_overview('已保留当前设置，本次校准结果未保存。')

    # ----- restore default ------------------------------------------------
    def restore_default(self):
        profile, _enabled = self._device()
        if profile is not None:
            try:
                presets.save_device(presets_path(self.prefs), self.camera_id, profile, False)
            except (ValueError, OSError) as exc:
                text = f'恢复默认失败，当前设置未改变：{exc}'
                if self.page == 'result':
                    self.set_result_message(text, WARN)
                elif self.page == 'overview':
                    self.show_overview(text, WARN)
                else:
                    messagebox.showerror('恢复默认失败', text, parent=self)
                return False
        self.report = None
        self._notify_change()
        text = ('已恢复默认 One Euro；个人预设副本仍保留，可重新启用或导出。'
                if profile is not None else '当前未启用个人预设，已使用默认 One Euro。')
        self.show_overview(text)
        return True

    # ----- error page -----------------------------------------------------
    def show_error(self, exc):
        self._clear()
        self.page = 'error'
        self._header('校准失败', f'摄像头：{self.camera_label}')
        card = self._card(self.body)
        card.pack(fill='x', pady=(14, 0))
        self.error_label = self._label(card, str(exc) or '未知错误', 15, WARN,
                                       wraplength=WRAP - 36, justify='left')
        self.error_label.pack(anchor='w')
        self._label(self.body, '当前个人预设与飞行设置均未被修改。请检查摄像头连接、光线'
                              '和脸部是否完整入镜，然后重试。',
                    13, MUTED, wraplength=WRAP, justify='left').pack(anchor='w', pady=(10, 0))
        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(14, 0))
        self.retry_btn = self._button(row, '重试', self.show_prepare, primary=True)
        self.retry_btn.pack(side='left', fill='x', expand=True)
        self.error_back_btn = self._button(row, '返回', self.show_overview)
        self.error_back_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        self._center()

    # ----- file load / preview -------------------------------------------
    def choose_load_file(self):
        path = filedialog.askopenfilename(
            parent=self, title='加载校准预设',
            filetypes=[('FoxSight 校准预设', '*' + EXPORT_SUFFIX), ('所有文件', '*.*')])
        return self.preview_file(path) if path else False

    def preview_file(self, path):
        try:
            profile = presets.load_profile(Path(path))
        except (ValueError, OSError) as exc:
            messagebox.showerror('无法加载校准预设', f'文件无效或无法读取：\n{exc}', parent=self)
            if self.page == 'overview':
                self.set_message('加载失败，当前设置没有改变。', WARN)
            return False
        self.preview_profile = profile
        self.preview_source = Path(path).name
        self.show_preview()
        return True

    def show_preview(self, message=None, color=GREEN):
        self._clear()
        self.page = 'preview'
        self._header('预览加载的预设', f'来源文件：{self.preview_source}')
        card = self._card(self.body)
        card.pack(fill='x', pady=(14, 0))
        self._label(card, '个人 One Euro 参数', 13, MUTED).pack(anchor='w')
        self.preview_label = self._label(card, profile_summary(self.preview_profile), 15, TEXT,
                                         wraplength=WRAP - 36, justify='left')
        self.preview_label.pack(anchor='w', pady=(4, 0))
        self._label(self.body, f'尚未应用。点击“应用”后才会写入当前摄像头：{self.camera_label}',
                    12, MUTED, wraplength=WRAP, justify='left').pack(anchor='w', pady=(10, 0))
        self.preview_message = self._label(self.body, '', 13, color, wraplength=WRAP,
                                           justify='left')
        self.preview_message.pack(anchor='w', pady=(6, 0))
        if message:
            self._set_message(self.preview_message, message, color)
        row = tk.Frame(self.body, bg=BG)
        row.pack(fill='x', pady=(12, 0))
        self.preview_apply_btn = self._button(row, '应用到当前摄像头', self.apply_preview,
                                              primary=True)
        self.preview_apply_btn.pack(side='left', fill='x', expand=True)
        self.preview_cancel_btn = self._button(row, '取消', self.cancel_preview)
        self.preview_cancel_btn.pack(side='left', fill='x', expand=True, padx=(8, 0))
        self._center()

    def apply_preview(self):
        if self.preview_profile is None:
            return False
        try:
            presets.save_device(presets_path(self.prefs), self.camera_id, self.preview_profile, True)
        except (ValueError, OSError) as exc:
            self._set_message(self.preview_message, f'应用失败，当前设置未改变：{exc}', WARN)
            return False
        name = self.preview_source or '校准预设'
        self.preview_profile = None
        self.preview_source = ''
        self._notify_change()
        self.show_overview(f'已应用“{name}”并启用（仅当前摄像头）。')
        return True

    def cancel_preview(self):
        self.preview_profile = None
        self.preview_source = ''
        self.show_overview('已取消加载，当前设置没有改变。')

    # ----- export ---------------------------------------------------------
    def _choose_export(self, profile, initialfile):
        path = filedialog.asksaveasfilename(
            parent=self, title='导出校准预设', defaultextension=EXPORT_SUFFIX,
            initialfile=initialfile,
            filetypes=[('FoxSight 校准预设', '*' + EXPORT_SUFFIX), ('所有文件', '*.*')])
        return self.export_profile(path, profile) if path else None

    def choose_export_current(self):
        profile, _enabled = self._device()
        if profile is None:
            self.set_message('当前摄像头没有已保存的个人预设可导出。', WARN)
            return None
        return self._choose_export(profile, CURRENT_EXPORT_NAME)

    def choose_export_result(self):
        profile = getattr(self.report, 'profile', None)
        if profile is None:
            self.set_result_message('本次结果没有个人预设可导出。', WARN)
            return None
        return self._choose_export(profile, RESULT_EXPORT_NAME)

    def export_profile(self, path, profile):
        try:
            target = export_target(path, self.prefs)
        except ValueError as exc:
            messagebox.showerror('无法导出', str(exc), parent=self)
            self.set_message('导出失败，未写入文件。', WARN)
            return None
        if target.exists():
            try:
                ok = messagebox.askyesno(
                    '确认覆盖',
                    f'文件已存在：\n{target}\n\n覆盖后原内容将被替换，是否继续？',
                    parent=self)
            except tk.TclError:
                ok = False
            if not ok:
                self.set_message('已取消覆盖，未写入文件。', WARN)
                return None
        try:
            presets.save_profile(target, profile)
        except (ValueError, OSError) as exc:
            messagebox.showerror('导出失败', f'无法保存校准预设：\n{exc}', parent=self)
            self.set_message('导出失败，未写入文件。', WARN)
            return None
        self.set_message(f'已导出：{target.name}')
        return target

    # ----- close ----------------------------------------------------------
    def close(self):
        if self.closed:
            return
        if self.capturing:
            self.close_requested = True
            self.cancel_capture()
            return
        self._destroy()

    def _destroy(self):
        if self.closed:
            return
        self.closed = True
        self.capturing = False
        self.cancel_event = None
        self.retry_event = None
        self.analysis_event = None
        self._stop_preview()
        self.preview_state.clear('idle')
        self._clear_camera('')
        self._forget_preview_widgets()
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        try:
            self.destroy()
        except tk.TclError:
            pass
        if self.on_close is not None:
            self.on_close()

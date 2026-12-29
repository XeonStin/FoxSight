"""Flight-only control window. Start explicitly; no capture or output at launch."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from bisect import bisect_left
from collections import deque
import ctypes
import json
from pathlib import Path
from queue import Queue, Empty
import sys
from threading import Event, Thread, current_thread
from time import perf_counter
import tkinter as tk
from tkinter import messagebox, ttk

import cv2 as cv
from PIL import Image, ImageTk

from camera_picker import CameraPicker, default_camera_id
from flight import fly, DEFAULT_PORT, DEFAULT_SIGNS, DEFAULT_FILTER, FILTER_LABELS
from hotkeys import Hotkeys
from presets import atomic_json, load_device, save_device
from smoothing import Tuning, DEFAULT_TUNING
from tracking import ROOT
from opentrack_guide import GuideWindow
import headview
import wizard

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def settings_path():
    """Writable settings: LocalAppData when packaged, project folder in source."""
    if getattr(sys, 'frozen', False):
        base = os.environ.get('LOCALAPPDATA') or str(Path.home() / 'AppData' / 'Local')
        return Path(base) / 'FoxSight' / 'flight-settings.json'
    return ROOT / 'flight-settings.json'


def help_path():
    """Flight.txt next to the packaged executable, or in the project folder."""
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).with_name('Flight.txt')
    return ROOT / 'Flight.txt'


def onboarding_path():
    return PREFS.with_name('onboarding.json')


def should_show_onboarding():
    try:
        return not PREFS.exists() and not onboarding_path().exists()
    except OSError:
        return False


def mark_onboarding_seen():
    try:
        atomic_json(onboarding_path(), {'seen': True})
    except (OSError, ValueError):
        pass


PREFS = settings_path()
BG, PANEL, TEXT, MUTED, GREEN = '#0e151e', '#192735', '#e8f0fb', '#a1b7ca', '#68e4bf'
GUIDE = '#ffcf56'
FONT = 'Microsoft YaHei UI'
OUTPUT_WINDOW = 2.0
OUTPUT_STALE = 1.5


class _OutputRate:
    """One timestamp per successful send; measure on the preview thread."""
    def __init__(self):
        self.times = deque(maxlen=256)  # Just over two seconds at 120 Hz.

    def reset(self):
        self.times.clear()

    def record(self, now):
        self.times.append(now)

    def hz(self, now):
        samples = tuple(self.times)
        if not samples or now - samples[-1] > OUTPUT_STALE:
            return 0.0
        first = bisect_left(samples, now - OUTPUT_WINDOW)
        elapsed = samples[-1] - samples[first]
        return (len(samples) - first - 1) / elapsed if elapsed >= .25 else 0.0


def preferences(path=None):
    path = PREFS if path is None else Path(path)
    defaults = dict(port=DEFAULT_PORT, signs=DEFAULT_SIGNS, name=DEFAULT_FILTER, camera_id='ps3eye')
    try:
        cfg = json.loads(path.read_text(encoding='utf8'))
    except FileNotFoundError:
        # New user: prefer the first ordinary camera when one is available.
        defaults['camera_id'] = default_camera_id()
        return defaults
    except (OSError, ValueError, TypeError):
        return dict(defaults)
    try:
        valid = (isinstance(cfg, dict)
                 and isinstance(cfg['port'], int) and 1 <= cfg['port'] <= 65535
                 and cfg['name'] in FILTER_LABELS
                 and len(cfg['signs']) == 3 and all(s in (-1, 1) for s in cfg['signs']))
    except (KeyError, TypeError):
        valid = False
    if not valid:
        return dict(defaults)
    camera_id = cfg.get('camera_id')
    if not isinstance(camera_id, str) or not camera_id.strip():
        # Old flight-settings.json without camera_id keeps the PS3 Eye default.
        cfg['camera_id'] = 'ps3eye'
    return cfg


def save_preferences(cfg):
    atomic_json(PREFS, cfg)


def personal_path():
    return PREFS.with_name('personal-presets.json')


def device_preset(camera_id):
    """Saved (profile, enabled) for a camera; unreadable data counts as disabled."""
    try:
        profile, enabled = load_device(personal_path(), camera_id)
    except (ValueError, OSError):
        return None, False
    return (profile, bool(enabled)) if profile is not None else (None, False)


class Cockpit:
    def __init__(self, root):
        self.root = root
        root.title('FoxSight · 狐瞳   /   飞行模式')
        root.configure(bg=BG, padx=20, pady=16)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', self.quit)
        root.option_add('*Font', (FONT, -15))
        self.running = self.closing = self.paused = False
        self.wizard_active = False
        self.preset_window = None
        self.headview_active = False
        self.headview_window = None
        self.guide_window = None
        self.active_tuning = DEFAULT_TUNING
        self.temporary_disabled = set()
        self.latest, self.latest_pose = None, None
        self.output_rate = _OutputRate()
        self._camera_update = None
        self.keys = None
        self.commands = Queue()
        self.cancel = Event()
        self.events = Queue()
        self.preview = Event()
        self.streams = {}
        self.active_camera = None
        self.active_label = ''
        self.switching_to = None
        self.worker = None
        self.destroyed = False
        self.fps = 0.0
        self.state_text = '待机'
        self.recenter_prompt = False
        self.onboarding_step = 0
        self.onboarding_visible = False
        self.onboarding_targets = ()
        self.camera_ready = self.has_center = False
        self._preset_camera = None
        self._preset_profile = None
        self._preset_enabled = False
        cfg = preferences()
        self.active_filter = cfg['name']
        self.port = tk.StringVar(value=str(cfg['port']))
        self.signs = [tk.BooleanVar(value=s == -1) for s in cfg['signs']]
        self.checked = tk.BooleanVar(value=True)
        self.name = tk.StringVar(value=FILTER_LABELS[cfg['name']])
        header = tk.Frame(root, bg=BG)
        header.pack(fill='x', pady=(0,14))
        self.label(header, 'FoxSight · 狐瞳   /   飞行模式', 22, TEXT, True).pack(side='left')
        self.button(header, '新手引导', self.show_onboarding).pack(side='right', padx=(8,0))
        self.label(header, 'WINDOWS 摄像头     /     2 DOF     /     CPU', 13).pack(side='right')
        toolbar = tk.Frame(root, bg=BG)
        toolbar.pack(fill='x', pady=(0,10))
        self.stream = self.label(toolbar, '', 13, MUTED)
        self.stream.pack(side='right', padx=(12,0))
        self.label(toolbar, '摄像头', 14).pack(side='left')
        picker_frame = tk.Frame(toolbar, bg=BG, padx=3, pady=3)
        picker_frame.pack(side='left', fill='x', expand=True, padx=(8,0))
        self.picker = CameraPicker(
            picker_frame, bg=BG, button_bg=PANEL, fg=TEXT, active_bg='#a9f4dc', active_fg=BG,
            disabled_fg='#708497', font=(FONT,-13), width=40, selected=cfg['camera_id'],
            on_change=self.camera_changed)
        self.picker.pack(fill='x')
        self.show_stream(self.picker.selected or cfg['camera_id'])
        body = tk.Frame(root, bg=BG)
        body.pack()
        left = tk.Frame(body, bg=PANEL)
        left.pack(side='left')
        self.screen = tk.Canvas(left, bg='#080f16', width=480, height=360, highlightthickness=0)
        self.screen.pack()
        self.photo_id = self.screen.create_image(0,0,anchor='nw')
        self.screen.create_oval(178, 67, 302, 242, outline='#2f5063', dash=(5,5), tags='guide')
        self.guide = self.screen.create_text(240, 274, text='摄像头未开启', fill=MUTED, font=(FONT,-16), tags='guide')
        self.angles = self.label(left, '偏航  —       俯仰  —', 16, TEXT)
        self.angles.pack(pady=10)
        right = tk.Frame(body, bg=BG, width=275)
        right.pack(side='left', padx=(18,0))
        tk.Frame(right, bg=BG, width=275, height=1).pack()
        self.state = self.label(right, '待机', 19, GREEN, True)
        self.state.pack(anchor='w')
        self.rate = self.label(right, '— FPS    ·    尚未发送', 14)
        self.rate.pack(anchor='w', pady=(0,8))
        self.start_btn = self._guided_button(right, '开启摄像头', self.start, True)
        self.center_btn = self._guided_button(right, '校准  ·  Ctrl+Alt+F8', lambda: self.commands.put('center'))
        self.pause_btn = self.button(right, '暂停  ·  Ctrl+Alt+F9', lambda: self.commands.put('pause'))
        self.headview_btn = self._guided_button(right, '头瞄测试  ·  独立窗口', self.open_headview)
        preset = tk.Frame(right, bg=BG)
        preset.pack(fill='x', pady=(9,0))
        self.preset_state = self.label(preset, '个人预设：尚未保存', 13, MUTED, True)
        self.preset_state.pack(anchor='w')
        self.preset_detail = self.label(preset, '使用原版 One Euro', 12, MUTED)
        self.preset_detail.pack(anchor='w')
        preset_row = tk.Frame(right, bg=BG)
        preset_row.pack(fill='x', pady=(4,0))
        self.restore_btn = tk.Button(
            preset_row, text='恢复默认', command=self.restore_default, relief='flat', bd=0,
            padx=8, pady=2, bg=PANEL, fg=TEXT, activebackground='#a9f4dc', activeforeground=BG,
            disabledforeground='#708497', cursor='hand2', font=(FONT,-13))
        self.restore_btn.pack(side='right')
        self.calibrate_btn = tk.Button(
            preset_row, text='个性化校准 / 预设…', command=self.open_presets, relief='flat', bd=0,
            padx=8, pady=2, bg=PANEL, fg=TEXT, activebackground='#a9f4dc', activeforeground=BG,
            disabledforeground='#708497', cursor='hand2', font=(FONT,-13))
        self.calibrate_btn.pack(side='left', fill='x', expand=True, padx=(0,6))
        self.combo = ttk.Combobox(right, textvariable=self.name, state='readonly', values=tuple(FILTER_LABELS.values()))
        self.combo.pack(fill='x', pady=(10,6), ipady=3)
        self.combo.bind('<<ComboboxSelected>>', self.change)
        row = tk.Frame(right, bg=BG)
        row.pack(fill='x', pady=4)
        self.label(row, 'UDP   127.0.0.1 :', 14).pack(side='left')
        self.entry = ttk.Entry(row, width=8, textvariable=self.port, justify='center')
        self.entry.pack(side='right')
        row = tk.Frame(right, bg=BG)
        row.pack(fill='x', pady=(3,0))
        self.label(row, '反向', 14).pack(side='left')
        self.checks = []
        for label, var in zip(('偏航', '俯仰'), self.signs):
            check = self.check(row, label, var, self.change)
            check.pack(side='left', padx=(6,0))
            self.checks.append(check)
        self.check(right, '预览画面  ·  最小化自动关闭预览', self.checked, self.visibility).pack(anchor='w', pady=(4,0))
        self.help = self._guided_button(right, '打开 opentrack 设置图解', self.open_opentrack_guide)
        self.onboarding = tk.Frame(root, bg=PANEL, padx=12, pady=8)
        intro = tk.Frame(self.onboarding, bg=PANEL)
        intro.pack(fill='x')
        self.onboarding_progress = self.label(intro, '', 15, GUIDE, True)
        self.onboarding_progress.pack(side='left')
        self.onboarding_title = self.label(intro, '', 20, TEXT, True)
        self.onboarding_title.pack(side='left', padx=(12,0))
        self.onboarding_next_btn = self.button(intro, '下一步', self.onboarding_forward, True)
        self.onboarding_next_btn.pack(side='right', pady=0)
        self.onboarding_next_btn.config(width=6)
        self.onboarding_prev = self.button(intro, '上一步', self.onboarding_previous)
        self.onboarding_prev.pack(side='right', padx=8, pady=0)
        self.onboarding_skip = self.button(intro, '跳过', self.finish_onboarding)
        self.onboarding_skip.pack(side='right', pady=0)
        self.onboarding_body = self.label(self.onboarding, '', 17, TEXT)
        self.onboarding_body.config(height=2, anchor='w', justify='left', wraplength=740)
        self.onboarding_body.pack(fill='x', pady=(4,0))
        self.note = self.label(root, '请先在 opentrack 选择 UDP 输入并关闭二次滤波。首次校准后才会发送姿态。', 14)
        self.note.configure(wraplength=768, height=2, anchor='w', justify='left')
        self.note.pack(fill='x', pady=(10,0))
        root.bind('<Map>', self.visibility)
        root.bind('<Unmap>', self.visibility)
        self.idle()
        self.after_id = None
        self.after_id = root.after(35, self.poll)

    ONBOARDING_STEPS = (
        ('选择相机', '在黄色框内选好相机，点击“开启摄像头”。找不到设备时点“刷新”。\n想自定义滤波？开启前在待机状态点右侧“个性化校准 / 预设…”；完全可选。'),
        ('正视与校准', '按平时的坐姿正视屏幕，点击“校准”或按 Ctrl+Alt+F8，保持静止约 2 秒。\n首次校准成功后自动进入下一步。无需先做“个性化校准”。'),
        ('检查头瞄', '点击“头瞄测试”，左右转头、抬头和低头，检查视角方向。\nCtrl+Alt+F8 回中，Ctrl+Alt+F9 暂停或恢复。关闭测试窗不会停止跟踪。'),
        ('连接游戏（可选）', '点击“打开 opentrack 设置图解”，跟随截图逐项检查配置和数据。\n只想本地预览？不用启动接收，直接点“完成”。'),
    )

    def show_onboarding(self):
        self.onboarding_step = 0
        self.onboarding_visible = True
        self._render_onboarding()
        self.onboarding.pack(fill='x', pady=(10,0), before=self.note)

    def _onboarding_completed(self, step):
        if self.onboarding_visible and self.onboarding_step == step and not self.closing:
            self.onboarding_forward()

    def _render_onboarding(self):
        index = self.onboarding_step
        title, body = self.ONBOARDING_STEPS[index]
        self.onboarding_progress.config(text=f'新手引导  {index + 1} / {len(self.ONBOARDING_STEPS)}')
        self.onboarding_title.config(text=title)
        if index == 0 and self.running:
            if self.camera_ready:
                body = ('相机已开启，无需再次开启。可在黄色框内切换相机，切换后需要重新校准。\n'
                        '如果只是重看引导，点“下一步”即可。')
            else:
                body = '正在等待相机预热，成功后会自动进入校准。\n请保持平时的坐姿，正视屏幕。'
        elif index == 1 and self.has_center:
            body = ('本次跟踪已校准，点“下一步”继续。\n'
                    '如需重新回中，正视屏幕，点击“回中”或按 Ctrl+Alt+F8。')
        self.onboarding_body.config(text=body)
        self.onboarding_prev.config(state='normal' if index else 'disabled')
        self.onboarding_next_btn.config(text='完成' if index == len(self.ONBOARDING_STEPS) - 1 else '下一步')
        self._highlight_onboarding_target(index)

    def _highlight_onboarding_target(self, index):
        self._clear_onboarding_hint()
        self.onboarding_targets = (
            (self.picker,) if self.running else (self.picker, self.start_btn),
            (self.center_btn,),
            (self.headview_btn,),
            (self.help,),
        )[index]
        for target in self.onboarding_targets:
            target.master.configure(bg=GUIDE)

    def _clear_onboarding_hint(self):
        for target in self.onboarding_targets:
            target.master.configure(bg=BG)
        self.onboarding_targets = ()

    def onboarding_previous(self):
        if self.onboarding_step > 0:
            self.onboarding_step -= 1
            self._render_onboarding()

    def onboarding_forward(self):
        if self.onboarding_step + 1 < len(self.ONBOARDING_STEPS):
            self.onboarding_step += 1
            self._render_onboarding()
        else:
            self.finish_onboarding()

    def finish_onboarding(self):
        self.onboarding_visible = False
        self.onboarding.pack_forget()
        self._clear_onboarding_hint()
        mark_onboarding_seen()

    def _guided_button(self, parent, text, command, primary=False):
        # Native Windows buttons may ignore Tk's focus border. Colour the gutter instead.
        frame = tk.Frame(parent, bg=BG, padx=3, pady=3)
        frame.pack(fill='x', pady=(1,0))
        button = self.button(frame, text, command, primary)
        button.pack(pady=0)
        return button

    @staticmethod
    def label(parent, text, size=14, fg=MUTED, bold=False):
        return tk.Label(parent, text=text, background=parent['bg'], foreground=fg,
                        font=(FONT,-size,'bold' if bold else 'normal'))

    @staticmethod
    def button(parent, text, command, primary=False):
        button = tk.Button(parent, text=text, command=command, relief='flat', bd=0, pady=3,
                           bg=GREEN if primary else PANEL, fg=BG if primary else TEXT,
                           disabledforeground='#708497', activebackground='#a9f4dc', cursor='hand2')
        button.pack(fill='x', pady=(5,0))
        return button

    @staticmethod
    def check(parent, text, var, command):
        return tk.Checkbutton(parent, text=text, variable=var, command=command, bg=BG, fg=MUTED,
                              activebackground=BG, activeforeground=TEXT, selectcolor=PANEL, font=(FONT,-14))

    def _set_state(self, text):
        self.state_text = str(text)
        self.state.config(text=text)

    def _reset_output_rate(self):
        self.output_rate.reset()
        self._camera_update = None

    def observe_pose(self, yaw, pitch):
        """Called on the UDP thread: publish and timestamp only, never Tk."""
        self.latest_pose = (float(yaw), float(pitch))
        self.output_rate.record(perf_counter())

    def _label_for(self, camera_id):
        if self.picker.selected == camera_id:
            try:
                value = self.picker.var.get()
            except tk.TclError:
                value = ''
            if value:
                return value
        return self.picker.known.get(camera_id) or str(camera_id)

    def _selected_filter_name(self):
        current = self.name.get()
        for key, label in FILTER_LABELS.items():
            if label == current:
                return key
        return DEFAULT_FILTER

    def _cached_tuning(self, camera_id):
        """Uses the cache filled by update_preset_status: snapshot never reads disk."""
        if (self._preset_camera == camera_id and self._preset_enabled
                and self._preset_profile is not None
                and camera_id not in self.temporary_disabled):
            return self._preset_profile.tuning
        return DEFAULT_TUNING

    @staticmethod
    def _filter_label(name, tuning):
        if name == 'one_euro':
            return ('One Euro · 个人预设' if tuning != DEFAULT_TUNING
                    else 'One Euro · 默认预设')
        return f'{FILTER_LABELS.get(name, name)} · 默认预设'

    def view_snapshot(self):
        """Read-only state for the follow cabin; called on the Tk thread only."""
        running = bool(self.running)
        stopping = self.cancel is not None and self.cancel.is_set()
        now = perf_counter()
        active = running and not stopping
        pose = self.latest_pose if active else None
        camera_live = active and self._camera_update is not None and now - self._camera_update < 1.5
        if pose is not None:
            try:
                pose = (float(pose[0]), float(pose[1]))
            except (TypeError, ValueError, IndexError):
                pose = None
        if running and self.active_camera:
            camera_id = self.active_camera
            label = self.active_label or self._label_for(camera_id)
            filter_name = self.active_filter
            tuning = self.active_tuning
        else:
            camera_id = self.picker.selected or 'ps3eye'
            label = self._label_for(camera_id)
            filter_name = self._selected_filter_name()
            tuning = self._cached_tuning(camera_id)
        return {
            'running': running,
            'pose': pose,
            'state': str(self.state_text),
            'fps': float(self.fps) if camera_live else 0.0,
            'output_hz': self.output_rate.hz(now) if active else 0.0,
            'sent_at': self.output_rate.times[-1] if pose and self.output_rate.times else None,
            'camera_label': str(label),
            'filter_label': self._filter_label(filter_name, tuning),
            'paused': bool(self.paused) if running else False,
        }

    def _switch_prompt(self):
        return f'已切换到 {self.active_label}：请重新正视屏幕，按 Ctrl+Alt+F8 校准回中。'

    def show_stream(self, camera_id, payload=None):
        if payload:
            self.streams[camera_id] = payload
        if camera_id == 'ps3eye':
            text = '640×480 · 60 FPS'
        else:
            text = self.streams.get(camera_id, '原始分辨率与帧率开启后显示')
        self.stream.config(text=text)

    def camera_changed(self, camera_id):
        if self.wizard_active:
            # Keep the picker on the device the preset window was opened for.
            target = getattr(self.preset_window, 'camera_id', None) or self.picker.selected
            if camera_id != target:
                self.picker.set_selected(target, notify=False)
                self.show_stream(target)
            return
        self.show_stream(camera_id)
        if not self.running:
            self.change()
            self.update_preset_status()
            return
        if self.closing:
            return
        if self.cancel is not None and self.cancel.is_set():
            if self.switching_to is None:
                # A user stop is already waiting for done: remember the new
                # selection but never turn it into a restart.
                self.change()
                self.update_preset_status()
                return
            # One pending switch at most; retarget it instead of racing.
            if camera_id == self.switching_to:
                return
            self.switching_to = camera_id
            self.change()
            self.update_preset_status()
            label = self._label_for(camera_id)
            self._set_state('正在切换摄像头…')
            self.note.config(text=f'正在切换到 {label}：等待旧摄像头释放…')
            return
        if camera_id == self.active_camera:
            self.change()
            self.update_preset_status()
            return
        # Stop the only session first; the done handler closes the old hotkeys
        # and starts this explicitly selected device after release.
        self.switching_to = camera_id
        self.latest_pose = None
        self._reset_output_rate()
        self.paused = False
        if self.cancel is not None:
            self.cancel.set()
        self.change()
        self.update_preset_status()
        label = self._label_for(camera_id)
        self._set_state('正在切换摄像头…')
        self.note.config(text=f'正在切换到 {label}：等待旧摄像头释放…')
        self.center_btn.config(state='disabled')
        self.pause_btn.config(state='disabled')
        self.rate.config(text='— FPS    ·    正在切换')
        self.angles.config(text='偏航  —       俯仰  —')

    def visibility(self, event=None):
        if event and event.widget is not self.root:
            return
        if self.running and self.checked.get() and self.root.winfo_ismapped():
            self.preview.set()
        else:
            self.preview.clear()
            self.latest = None
            self.screen.itemconfig(self.photo_id, image='')
            self.screen.itemconfig('guide', state='normal')
            self.screen.itemconfig(self.guide, text='预览已关闭' if self.running else '摄像头未开启')

    def config(self):
        port = int(self.port.get())
        if not 1 <= port <= 65535:
            raise ValueError
        name = next(k for k, v in FILTER_LABELS.items() if v == self.name.get())
        return dict(port=port, signs=[-1 if v.get() else 1 for v in self.signs], name=name,
                    camera_id=self.picker.selected or 'ps3eye')

    def change(self, event=None):
        try:
            cfg = self.config()
        except ValueError:
            self.note.config(text='端口应为 1 至 65535 的整数。')
            return
        if self.running and self.cancel is not None and not self.cancel.is_set():
            self.active_filter = cfg['name']
            self.commands.put(cfg['name'])
        try:
            save_preferences(cfg)
        except (OSError, ValueError) as exc:
            self.note.config(text='本次设置未保存：' + str(exc))
        self.update_preset_status()

    def idle(self):
        self.running = False
        self.switching_to = None
        self.latest_pose = None
        self._reset_output_rate()
        self.paused = False
        self.fps = 0.0
        self.recenter_prompt = False
        self.visibility()
        busy = self.wizard_active
        self.picker.set_enabled(not busy)
        self.start_btn.config(text='开启摄像头', command=self.start,
                              state='disabled' if busy else 'normal', bg=GREEN)
        self.center_btn.config(text='校准  ·  Ctrl+Alt+F8', state='disabled')
        self.pause_btn.config(text='暂停  ·  Ctrl+Alt+F9', state='disabled')
        self.entry.config(state='disabled' if busy else 'normal')
        for check in self.checks:
            check.config(state='disabled' if busy else 'normal')
        self._set_state('待机')
        self.rate.config(text='— FPS    ·    未发送')
        self.angles.config(text='偏航  —       俯仰  —')
        self.headview_btn.config(state='normal', cursor='hand2')
        self.calibrate_btn.config(state='disabled' if busy else 'normal',
                                  cursor='arrow' if busy else 'hand2')
        self.restore_btn.config(state='disabled' if busy else 'normal',
                                cursor='arrow' if busy else 'hand2')
        self.update_preset_status()
        self.camera_ready = self.has_center = False
        if self.onboarding_visible:
            self._render_onboarding()

    def update_preset_status(self):
        camera_id = (self.active_camera if self.running and self.active_camera
                     else (self.picker.selected or 'ps3eye'))
        profile, enabled = device_preset(camera_id)
        self._preset_camera, self._preset_profile, self._preset_enabled = (
            camera_id, profile, bool(enabled))
        on_euro = self.name.get() == FILTER_LABELS['one_euro']
        if camera_id in self.temporary_disabled:
            self.preset_state.config(text='个人预设：已保存 · 本次停用', fg=TEXT)
            self.preset_detail.config(
                text='仅本次有效，重启前不再生效' if on_euro
                else f'当前选择 {self.name.get()}，个人预设仅对 One Euro 生效')
        elif profile is None:
            self.preset_state.config(text='个人预设：尚未保存', fg=MUTED)
            self.preset_detail.config(
                text='使用原版 One Euro' if on_euro
                else f'当前选择 {self.name.get()}，个人预设仅对 One Euro 生效')
        elif enabled:
            if on_euro:
                self.preset_state.config(text='个人预设：已启用', fg=GREEN)
                self.preset_detail.config(text=wizard.tuning_line(profile))
            else:
                self.preset_state.config(text='个人预设：已保存 · 仅 One Euro', fg=TEXT)
                self.preset_detail.config(text=f'当前选择 {self.name.get()}；切到 One Euro 后生效')
        else:
            self.preset_state.config(text='个人预设：已保存 · 未启用', fg=TEXT)
            self.preset_detail.config(
                text='使用原版 One Euro，副本保留' if on_euro
                else f'当前选择 {self.name.get()}，个人预设仅对 One Euro 生效')
        self.restore_btn.config(state='disabled' if self.wizard_active else 'normal')

    def preset_changed(self):
        """The wizard applied, re-enabled or restored a preset: keep One Euro selected."""
        camera_id = (getattr(self.preset_window, 'camera_id', None)
                     or self.picker.selected or 'ps3eye')
        self.temporary_disabled.discard(camera_id)
        if not self.running:
            self.name.set(FILTER_LABELS['one_euro'])
            self.active_filter = 'one_euro'
            try:
                save_preferences(self.config())
            except (OSError, ValueError) as exc:
                self.note.config(text='本次设置未保存：' + str(exc))
        self.update_preset_status()

    def open_presets(self):
        if self.running or self.wizard_active or self.closing:
            return None
        camera_id = self.picker.selected or 'ps3eye'
        label = self.picker.var.get() or camera_id
        self.wizard_active = True
        self.picker.set_enabled(False)
        self.start_btn.config(state='disabled')
        self.calibrate_btn.config(state='disabled', cursor='arrow')
        self.restore_btn.config(state='disabled', cursor='arrow')
        try:
            self.preset_window = wizard.PresetWindow(
                self.root, camera_id=camera_id, camera_label=label, prefs=PREFS,
                on_change=self.preset_changed, on_close=self.preset_window_closed)
        except Exception:
            self.wizard_active = False
            self.preset_window = None
            if not self.running:
                self.picker.set_enabled(True)
                self.start_btn.config(state='normal')
                self.calibrate_btn.config(state='normal', cursor='hand2')
                self.restore_btn.config(state='normal', cursor='hand2')
            raise
        return self.preset_window

    def preset_window_closed(self):
        self.preset_window = None
        self.wizard_active = False
        if self.closing:
            self._maybe_finish_close()
            return
        if not self.running:
            self.picker.set_enabled(True)
            self.start_btn.config(state='normal')
            self.calibrate_btn.config(state='normal', cursor='hand2')
        self.restore_btn.config(state='normal', cursor='hand2')
        self.headview_btn.config(state='normal', cursor='hand2')
        self.update_preset_status()

    def open_opentrack_guide(self):
        """Open or raise the on-demand illustrated setup guide."""
        if self.closing:
            return None
        window = self.guide_window
        if window is not None:
            try:
                if not window.closed and window.winfo_exists():
                    window.lift()
                    return window
            except tk.TclError:
                pass
        try:
            window = GuideWindow(self.root, ROOT / 'assets' / 'opentrack', help_path())
        except Exception as exc:
            self.note.config(text=f'无法打开 opentrack 图解：{exc}')
            return None
        self.guide_window = window
        return window

    def open_headview(self):
        """Open or raise the passive follow cabin; tracking stays in this window."""
        if self.closing:
            return None
        window = self.headview_window
        if window is not None:
            try:
                if window.winfo_exists():
                    window.deiconify()
                    window.lift()
                    try:
                        window.focus_force()
                    except tk.TclError:
                        pass
                    self.headview_active = True
                    self._onboarding_completed(2)
                    return window
            except tk.TclError:
                pass
            self.headview_window = None
            self.headview_active = False
        try:
            window = headview.HeadView(
                self.root, snapshot=self.view_snapshot, on_close=self.headview_closed)
        except Exception as exc:
            self.headview_window = None
            self.headview_active = False
            self.note.config(text=f'无法打开头瞄测试，请确认程序已完整解压。{exc}')
            return None
        self.headview_window = window
        self.headview_active = True
        self.note.config(text='头瞄测试已打开：模拟座舱随动显示，可最大化；关闭窗口不影响飞行。')
        self._onboarding_completed(2)
        return window

    def headview_closed(self):
        self.headview_window = None
        self.headview_active = False
        if self.closing:
            self._maybe_finish_close()
            return
        try:
            self.note.config(text='头瞄测试已关闭。')
        except tk.TclError:
            pass

    def restore_default(self):
        """Switch back to stock One Euro and disable this camera's preset copy."""
        if self.closing:
            return
        if self.wizard_active:
            self.note.config(text='请先关闭个性化校准 / 预设窗口，再恢复默认。')
            return
        camera_id = (self.active_camera if self.running and self.active_camera
                     else (self.picker.selected or 'ps3eye'))
        profile, _enabled = device_preset(camera_id)
        saved = True
        if profile is not None:
            try:
                save_device(personal_path(), camera_id, profile, False)
            except (ValueError, OSError) as exc:
                saved = False
                self.temporary_disabled.add(camera_id)
                self.note.config(text=f'无法保存个人预设开关（{exc}），本次停用仅本次有效。')
        if saved:
            self.temporary_disabled.discard(camera_id)
        target = FILTER_LABELS['one_euro']
        if self.name.get() != target:
            self.name.set(target)
            try:
                cfg = self.config()
            except ValueError:
                cfg = None
            if cfg is not None:
                try:
                    save_preferences(cfg)
                except (OSError, ValueError) as exc:
                    self.note.config(text='本次设置未保存：' + str(exc))
        if self.running:
            if self.cancel is not None and not self.cancel.is_set():
                self.commands.put(DEFAULT_TUNING)
            self.active_tuning = DEFAULT_TUNING
            self.active_filter = 'one_euro'
        self.update_preset_status()
        if saved:
            self.note.config(text=('已恢复默认 One Euro；个人预设副本仍保留。' if profile is not None
                                   else '已切回默认 One Euro。'))
        else:
            self.note.config(text='已恢复默认 One Euro；写入失败，仅本次有效，重启后可能恢复个人预设。')

    def start(self):
        if self.running or self.closing:
            return
        if self.wizard_active:
            self.note.config(text='请先关闭个性化校准 / 预设窗口，再开启飞行跟踪。')
            return
        try:
            cfg = self.config()
        except ValueError:
            messagebox.showerror('端口错误', '端口应为 1 至 65535 的整数。')
            return
        self._begin_session(cfg['camera_id'], cfg=cfg, switch=False)

    def _begin_session(self, camera_id, cfg=None, *, switch=False):
        if cfg is None:
            try:
                cfg = self.config()
            except ValueError:
                self.note.config(text='端口应为 1 至 65535 的整数。')
                return False
        cfg = dict(cfg)
        cfg['camera_id'] = camera_id
        profile, enabled = device_preset(camera_id)
        if camera_id in self.temporary_disabled:
            enabled = False
        tuning = profile.tuning if (profile is not None and enabled) else DEFAULT_TUNING
        commands, cancel = Queue(), Event()
        try:
            keys = Hotkeys(commands)
        except Exception:
            keys = None
        save_note = ''
        try:
            save_preferences(cfg)
        except (OSError, ValueError) as exc:
            save_note = '本次设置未保存：' + str(exc)
        self.active_camera = camera_id
        self.active_label = self._label_for(camera_id)
        self.active_tuning = tuning
        self.active_filter = cfg['name']
        self.commands, self.cancel, self.keys = commands, cancel, keys
        self.switching_to = None
        self.latest_pose = None
        self._reset_output_rate()
        self.paused = False
        self.fps = 0.0
        self.running = True
        self.recenter_prompt = bool(switch)
        self.visibility()
        self.picker.set_enabled(True)  # Selecting another camera stays possible.
        self.entry.config(state='disabled')
        self.combo.config(state='readonly')
        for check in self.checks:
            check.config(state='disabled')
        self.calibrate_btn.config(state='disabled', cursor='arrow')
        self.restore_btn.config(state='normal', cursor='hand2')
        self.headview_btn.config(state='normal', cursor='hand2')
        self.start_btn.config(text='停止并释放相机', command=self.stop, state='normal', bg='#f5b79d')
        self.center_btn.config(text='校准  ·  Ctrl+Alt+F8', state='disabled')
        self.pause_btn.config(text='暂停  ·  Ctrl+Alt+F9', state='disabled')
        self.rate.config(text='— FPS    ·    尚未发送')
        self.angles.config(text='偏航  —       俯仰  —')
        self._set_state('相机预热中…')
        self.camera_ready = self.has_center = False
        if self.onboarding_visible:
            self._render_onboarding()
        self.update_preset_status()
        note = self._switch_prompt() if self.recenter_prompt else '正在加载 OpenSeeFace · CPU。飞行模式不录制视频。'
        self.note.config(text=(save_note + '  ' + note) if save_note else note)

        preview = self.preview

        def worker():
            try:
                fly(self, commands, cancel, preview, tuning=tuning,
                    observer=self.observe_pose, **cfg)
            except Exception as exc:
                self.event('error', str(exc) or exc.__class__.__name__)
            finally:
                self.event('done', None)

        self.worker = Thread(target=worker, name='cockpit-flight', daemon=True)
        self.worker.start()
        return True

    def stop(self):
        if not self.running:
            return
        was_switching = self.switching_to is not None
        self.switching_to = None
        self.latest_pose = None
        self._reset_output_rate()
        self.paused = False
        if self.cancel is not None:
            self.cancel.set()
        for btn in (self.start_btn, self.center_btn, self.pause_btn):
            btn.config(state='disabled')
        self._set_state('停止中…')
        if was_switching:
            self.note.config(text='已取消切换，正在停止并释放相机…')

    def quit(self):
        if self.closing:
            return
        self.closing = True
        self.switching_to = None
        if self.running:
            self.stop()
        window = self.preset_window
        if window is not None:
            try:
                window.close()
            except Exception:
                self.preset_window = None
                self.wizard_active = False
        view = self.headview_window
        if view is not None:
            try:
                view.close()
            except Exception:
                self.headview_window = None
                self.headview_active = False
            else:
                if self.headview_window is view and getattr(view, 'closed', False):
                    self.headview_closed()
        self._maybe_finish_close()

    def _maybe_finish_close(self):
        if not self.closing or self.destroyed:
            return
        if self.running or self.wizard_active:
            return
        view = self.headview_window
        if view is not None:
            try:
                if view.winfo_exists():
                    return
            except tk.TclError:
                pass
            self.headview_window = None
            self.headview_active = False
        self.destroy_root()

    def destroy_root(self):
        if self.destroyed:
            return
        self.destroyed = True
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def event(self, name, payload):
        self.events.put((name,payload))

    def frame(self, image):
        self.latest = image

    def _handle_done(self):
        worker, self.worker = self.worker, None
        if worker is not None and worker is not current_thread():
            worker.join(timeout=2.)
        stalled = worker is not None and worker.is_alive()
        keys, self.keys = self.keys, None
        if keys is not None:
            try:
                keys.close()
            except Exception:
                pass
        self.latest_pose = None
        self._reset_output_rate()
        self.paused = False
        self.fps = 0.0
        target, self.switching_to = self.switching_to, None
        if stalled:
            target = None
        if target is not None and not self.closing:
            if self._begin_session(target, switch=True):
                return
        self.idle()
        if self.closing:
            self._maybe_finish_close()

    def poll(self):
        self.after_id = None
        if self.destroyed:
            return
        try:
            if self.preview.is_set() and self.latest is not None:
                frame, self.latest = self.latest, None
                small = cv.resize(frame, (480,360), interpolation=cv.INTER_AREA)
                self.photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(small, cv.COLOR_BGR2RGB)))
                self.screen.itemconfig(self.photo_id, image=self.photo)
                self.screen.itemconfig('guide', state='hidden')
            while True:
                try:
                    name, payload = self.events.get_nowait()
                except Empty:
                    break
                if name in ('ready', 'stream'):
                    if self.active_camera not in (None, 'ps3eye') and isinstance(payload, str) and payload:
                        self.show_stream(self.active_camera, payload)
                    if name == 'ready':
                        if self.cancel is not None and self.cancel.is_set():
                            continue
                        if not self.camera_ready:
                            self.camera_ready = True
                            self._onboarding_completed(0)
                        if self.recenter_prompt:
                            self.note.config(text=self._switch_prompt())
                        else:
                            self.note.config(text='正视屏幕，按 Ctrl+Alt+F8 校准 2 秒。后续回中只需约半秒。')
                elif name == 'state':
                    if self.cancel is not None and self.cancel.is_set():
                        continue
                    state, (ready, paused, notice), fps, packets, value = payload
                    # Only the first successful calibration is a new action, not every status tick.
                    if ready and not self.has_center and not notice:
                        self.has_center = True
                        self._onboarding_completed(1)
                    self._set_state(state)
                    self.fps = float(fps)
                    self._camera_update = perf_counter()
                    self.paused = bool(paused)
                    self.rate.config(text=f'{fps:.1f} FPS    ·    UDP 已发 {packets:,} 包')
                    self.center_btn.config(state='disabled' if paused or '正视屏幕' in state else 'normal',
                                           text=('回中' if ready else '校准') + '  ·  Ctrl+Alt+F8')
                    self.pause_btn.config(state='normal' if ready else 'disabled', text=('恢复' if paused else '暂停')+'  ·  Ctrl+Alt+F9')
                    if value is not None:
                        self.angles.config(text='偏航  %+.1f°      俯仰  %+.1f°' % tuple(value[:2]))
                    if self.recenter_prompt and ready:
                        self.recenter_prompt = False
                    if ready:
                        text = '已发送不代表已连接。请确认 opentrack 原始数据随头部变化。'
                    elif self.recenter_prompt:
                        text = self._switch_prompt()
                    else:
                        text = '正视屏幕，按 Ctrl+Alt+F8 校准 2 秒。'
                    if self.keys is not None and getattr(self.keys, 'failed', None):
                        text = '快捷键被占用：' + '、'.join(self.keys.failed) + '，请改用窗口按钮。'
                    self.note.config(text=notice or text)
                elif name == 'error':
                    # An abnormal old-camera error cancels any pending switch;
                    # a failed new camera is never retried or replaced silently.
                    self.switching_to = None
                    if not self.closing:
                        self.note.config(text=payload)
                        messagebox.showerror('飞行跟踪已停止', payload)
                elif name == 'done':
                    self._handle_done()
                    if self.destroyed:
                        return
            if self.destroyed:
                return
            self.after_id = self.root.after(40 if self.preview.is_set() else 180, self.poll)
        except tk.TclError:
            self.after_id = None


def main():
    ctypes.windll.user32.SetProcessDPIAware()
    window = tk.Tk()
    ui = Cockpit(window)
    if should_show_onboarding():
        ui.show_onboarding()
    window.mainloop()


if __name__ == '__main__':
    main()

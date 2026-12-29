"""Follow-only cockpit preview window.

The main window owns the camera, tracking thread, hotkeys, recenter and pause.
This Toplevel only reads ``snapshot()`` on the Tk thread and draws the latest
corrected pose. It never opens a camera, registers hotkeys or sends UDP.
"""
from __future__ import annotations

import math
import sys
from time import perf_counter
import tkinter as tk

from PIL import Image, ImageTk

BG = '#0e151e'
PANEL = '#192735'
BUTTON = '#243a4f'
TEXT = '#e8f0fb'
MUTED = '#a1b7ca'
GREEN = '#68e4bf'
WARN = '#f5b79d'
DISABLED = '#708497'
SCREEN = '#080f16'
HUD_BG = '#0d151f'
HUD_LINE = '#2f5063'
FONT = 'Microsoft YaHei UI'

FRAME_PERIOD = 1. / 120
HUD_PERIOD = .1
FPS_WINDOW = .5
IDLE_RATES = '渲染 — FPS  ·  发送 — Hz  ·  相机 — FPS'
FOV_MIN, FOV_MAX, FOV_DEFAULT = 65, 110, 90
YAW_LIMIT, PITCH_LIMIT = 180., 89.
DRAG_YAW, DRAG_PITCH = .35, .30  # degrees per pixel in mouse preview
MAPPING_DCS, MAPPING_UNITY = 'dcs', 'unity'
MAPPING_LABELS = {MAPPING_DCS: 'DCS 示例', MAPPING_UNITY: '1:1'}
HUD_X, HUD_Y, HUD_W, HUD_H = 12, 12, 346, 100
NOTICE_MAX = 66
WINDOW_SIZE = (1120, 700)
SNAPSHOT_KEYS = ('running', 'pose', 'state', 'fps',
                 'camera_label', 'filter_label', 'paused')


def load_scene():
    """Import scene lazily so importing cockpit never requires scene.py."""
    import scene
    return scene


def _clamp(value, limit):
    return max(-limit, min(limit, value))


def _rate(value):
    try:
        rate = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.
    return rate if math.isfinite(rate) and rate > 0. else 0.


class _FrameClock:
    """Keep a single pending Tk callback, never a backlog of old poses."""
    def __init__(self):
        self.deadline = None
        self.fast = False
        self.timer = None

    def set_fast(self, enabled):
        if enabled == self.fast:
            return
        self.fast = enabled
        self.deadline = None
        if self.timer is not None:
            self.timer.timeEndPeriod(1)
            self.timer = None
        if enabled and sys.platform == 'win32':
            # Otherwise even a short Tk wait can cost a full Windows timer tick.
            try:
                import ctypes
                timer = ctypes.windll.winmm
                if timer.timeBeginPeriod(1) == 0:
                    self.timer = timer
            except (AttributeError, OSError):
                pass

    def delay_ms(self, started, now, visible, sent_at=None):
        if not self.fast:
            return 16 if visible else 100
        # Aim just after the next datagram, so independent clocks don't drift
        # across the sample boundary. Never chase an old or missing sender.
        if sent_at and 0 <= now - sent_at < FRAME_PERIOD + .001:
            self.deadline = sent_at + FRAME_PERIOD + .001
        else:
            # Carry Tk's millisecond rounding error into the next frame.
            if self.deadline is None:
                self.deadline = started
            self.deadline += FRAME_PERIOD
        if self.deadline <= now:
            self.deadline = now + .001
        return max(1, round((self.deadline - now) * 1000))


def _empty_snapshot():
    return dict(running=False, pose=None, state='', fps=0.0, output_hz=0.0,
                camera_label='', filter_label='', paused=False)


class HeadView(tk.Toplevel):
    """Read-only cockpit preview; closing never stops the main window."""

    def __init__(self, master, *, snapshot, on_close):
        api = load_scene()
        self._scene = api.Scene()
        self._map_angles = api.map_angles
        super().__init__(master)
        self.snapshot = snapshot
        self._snapshot = snapshot
        self._on_close = on_close
        self.closed = False
        self.running = False
        self.paused = False
        self.fps = 0.0
        self.camera_label = ''
        self.filter_label = ''
        self.mapping = MAPPING_DCS
        self.fov = FOV_DEFAULT
        self.view = (0., 0.)
        self.pose = None
        self.readouts = True
        self.fullscreen = False
        self.state_text = '待机 · 鼠标预览'
        self.notice = ''
        self._manual_view = (0., 0.)
        self._source = _empty_snapshot()
        self._source_error = ''
        self._render_error = ''
        self._render_fps = 0.
        self._fps_start = perf_counter()
        self._fps_frames = 0
        self._clock = _FrameClock()
        self._hud_due = 0.
        self._hud_status = None
        self._poll_id = None
        self._photo = None
        self._surface = self._gpu = None
        self._backend = 'Tk'
        self._drag = None
        self._rendered_key = None
        self._hud_cache = {}
        self._windowed_geometry = f'{WINDOW_SIZE[0]}x{WINDOW_SIZE[1]}'
        self._pre_fullscreen_maximized = False
        self._max_btn_text = '最大化'
        self._filter_shown = None
        self._notice_shown = None
        self._notice_warn = None
        self._build_ui()
        self._refresh_mapping()
        self._apply_snapshot(self._read_snapshot())
        self._refresh_notice()
        self._update_hud()
        self._poll_id = self.after(1, self._tick)

    # ----- layout ---------------------------------------------------------
    def _build_ui(self):
        self.title('FoxSight · 狐瞳   /   头瞄测试')
        self.configure(bg=BG)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.option_add('*Font', (FONT, -13))
        self.minsize(880, 520)
        self._place(*WINDOW_SIZE)

        header = tk.Frame(self, bg=BG)
        header.pack(fill='x', padx=16, pady=(10, 8))
        tk.Label(header, text='FoxSight · 狐瞳   /   头瞄测试', bg=BG, fg=TEXT,
                 font=(FONT, -18, 'bold')).pack(side='left')
        self.filter_widget = tk.Label(header, text='', bg=BG, fg=GREEN,
                                      font=(FONT, -13))
        self.filter_widget.pack(side='left', padx=(16, 0))
        self.source_label = tk.Label(header, text='跟随主窗口 · UDP 同步', bg=BG, fg=MUTED,
                                     font=(FONT, -12))
        self.source_label.pack(side='right')

        self._build_footer()

        self.canvas = tk.Canvas(self, bg=SCREEN, highlightthickness=0, bd=0,
                                width=640, height=360, cursor='fleur')
        self.canvas.pack(fill='both', expand=True)
        self.image_id = self.canvas.create_image(0, 0, anchor='nw')
        self._build_hud()
        self._bind_mouse(self.canvas)
        if sys.platform == 'win32' and hasattr(self._scene, 'render_bounded'):
            self._build_surface()
        self.bind('<F11>', self._key_fullscreen)
        self.bind('<Escape>', self._key_escape)
        self.bind('<Configure>', self._on_configure, add='+')
        self.bind('<Destroy>', self._on_destroy, add='+')

    def _bind_mouse(self, widget):
        widget.bind('<ButtonPress-1>', self._press)
        widget.bind('<B1-Motion>', self._motion)
        widget.bind('<ButtonRelease-1>', self._release)
        widget.bind('<Double-Button-1>', self._double_click)

    def _make_surface(self):
        # Tk would erase a native back buffer on expose. Leave the Frame background
        # unpainted and keep the small readouts in separate sibling windows.
        self._surface = tk.Frame(self.canvas, background='', bd=0, highlightthickness=0)
        self._surface.place(x=0, y=0, relwidth=1, relheight=1)
        self._surface.bind('<Expose>', self._invalidate)
        self._surface.bind('<Map>', self._invalidate)
        self._bind_mouse(self._surface)

    def _build_surface(self):
        self._make_surface()
        self._backend = 'pending'
        self.canvas.itemconfigure('hud', state='hidden')
        self._panel = tk.Frame(self.canvas, bg=HUD_BG, padx=12, pady=6,
                               highlightthickness=1, highlightbackground=HUD_LINE)
        self._labels = {}
        for item, size in ((self.hud_state, 14), (self.hud_pose, 13),
                           (self.hud_view, 13), (self.hud_fps, 12)):
            label = tk.Label(self._panel, bg=HUD_BG, fg=TEXT, font=(FONT, -size), anchor='w')
            label.pack(fill='x')
            self._labels[item] = label
        self._labels[self.hud_hint] = tk.Label(self.canvas, bg=HUD_BG, fg=TEXT,
                                              padx=10, pady=6, justify='right', font=(FONT, -12))
        self._show_readouts()

    def _invalidate(self, event):
        self._rendered_key = None

    def _show_readouts(self):
        if self._surface is None:
            self.canvas.itemconfigure('hud', state='normal' if self.readouts else 'hidden')
        elif self.readouts:
            self._panel.place(x=HUD_X, y=HUD_Y, width=HUD_W)
            self._labels[self.hud_hint].place(relx=1, x=-HUD_X, y=HUD_Y, anchor='ne')
        else:
            self._panel.place_forget()
            self._labels[self.hud_hint].place_forget()
            self._rendered_key = None

    def _place(self, width, height):
        try:
            geometry = f'{width}x{height}'
            master = self.master
            if master is not None and master.winfo_viewable():
                x = master.winfo_rootx() + max(0, (master.winfo_width() - width) // 2)
                y = master.winfo_rooty() + max(0, (master.winfo_height() - height) // 2)
                x = max(0, min(x, self.winfo_screenwidth() - width))
                y = max(0, min(y, self.winfo_screenheight() - height))
                geometry += f'+{x}+{y}'
            self._windowed_geometry = geometry
            self.geometry(geometry)
        except tk.TclError:
            pass

    def _build_footer(self):
        footer = tk.Frame(self, bg=PANEL)
        footer.pack(side='bottom', fill='x')
        row = tk.Frame(footer, bg=PANEL)
        row.pack(fill='x', padx=14, pady=(9, 0))
        self.readout_btn = self._button(row, '隐藏读数', self.toggle_readouts)
        self.readout_btn.pack(side='right', padx=(0, 8))
        self.fullscreen_btn = self._button(row, '全屏 F11', self.toggle_fullscreen)
        self.fullscreen_btn.pack(side='right', padx=(0, 8))
        self.maximize_btn = self._button(row, '最大化', self.toggle_maximize)
        self.maximize_btn.pack(side='right', padx=(0, 8))
        self.minimize_btn = self._button(row, '最小化', self.minimize)
        self.minimize_btn.pack(side='right', padx=(0, 8))

        row = tk.Frame(footer, bg=PANEL)
        row.pack(fill='x', padx=14, pady=(7, 9))
        tk.Label(row, text='映射', bg=PANEL, fg=MUTED,
                 font=(FONT, -12)).pack(side='left')
        self.mapping_buttons = {}
        for key in (MAPPING_DCS, MAPPING_UNITY):
            button = self._button(row, MAPPING_LABELS[key],
                                  lambda name=key: self.set_mapping(name), small=True)
            button.pack(side='left', padx=(6, 0))
            self.mapping_buttons[key] = button
        tk.Label(row, text='视场角', bg=PANEL, fg=MUTED,
                 font=(FONT, -12)).pack(side='left', padx=(16, 0))
        self.fov_scale = tk.Scale(
            row, from_=FOV_MIN, to=FOV_MAX, orient='horizontal', resolution=1,
            showvalue=False, length=132, width=10, sliderlength=18, bd=0,
            highlightthickness=0, sliderrelief='flat', bg=PANEL, fg=TEXT,
            troughcolor='#3a526a', activebackground=GREEN, font=(FONT, -12))
        self.fov_scale.set(FOV_DEFAULT)
        self.fov_scale.pack(side='left', padx=(6, 0))
        self.fov_label = tk.Label(row, text=f'{FOV_DEFAULT}°', bg=PANEL, fg=TEXT,
                                  font=(FONT, -12, 'bold'), width=4, anchor='w')
        self.fov_label.pack(side='left', padx=(2, 0))
        self.fov_scale.configure(command=self._fov_changed)
        self.notice_label = tk.Label(row, text='', bg=PANEL, fg=MUTED,
                                     font=(FONT, -12), anchor='w', width=1)
        self.notice_label.pack(side='left', fill='x', expand=True, padx=(10, 0))

    @staticmethod
    def _button(parent, text, command, small=False):
        return tk.Button(parent, text=text, command=command, relief='flat', bd=0,
                         padx=9 if small else 13, pady=2 if small else 5,
                         bg=BUTTON, fg=TEXT, activebackground='#a9f4dc',
                         activeforeground=BG, disabledforeground=DISABLED,
                         cursor='hand2', font=(FONT, -12 if small else -13))

    def _build_hud(self):
        c = self.canvas
        c.create_rectangle(HUD_X, HUD_Y, HUD_X + HUD_W, HUD_Y + HUD_H,
                           fill=HUD_BG, outline=HUD_LINE, tags='hud')
        x, y = HUD_X + 14, HUD_Y + 9
        self.hud_state = c.create_text(x, y, anchor='nw', text='待机 · 鼠标预览',
                                       fill=MUTED, font=(FONT, -14, 'bold'), tags='hud')
        self.hud_pose = c.create_text(x, y + 25, anchor='nw', text='姿态  —（鼠标预览）',
                                      fill=TEXT, font=(FONT, -13), tags='hud')
        self.hud_view = c.create_text(x, y + 46, anchor='nw',
                                      text='视角  偏航 +0.0°   俯仰 +0.0°',
                                      fill=TEXT, font=(FONT, -13), tags='hud')
        self.hud_fps = c.create_text(x, y + 68, anchor='nw',
                                     text=IDLE_RATES,
                                     fill=MUTED, font=(FONT, -12), tags='hud')
        self.hud_hint_shadow = c.create_text(0, 0, anchor='ne', text='', fill='#050a10',
                                             font=(FONT, -12), justify='right', tags='hud')
        self.hud_hint = c.create_text(0, 0, anchor='ne', text='', fill=TEXT,
                                      font=(FONT, -12), justify='right', tags='hud')

    # ----- snapshot / display settings -----------------------------------
    def _read_snapshot(self):
        try:
            raw = self._snapshot()
            if not isinstance(raw, dict):
                raise TypeError('snapshot() 未返回 dict')
        except Exception as exc:
            self._source_error = f'主窗口状态读取失败：{exc}'
            info = _empty_snapshot()
            info['camera_label'] = self.camera_label
            info['filter_label'] = self.filter_label
            return info
        missing = [key for key in SNAPSHOT_KEYS if key not in raw]
        if missing:
            self._source_error = '主窗口状态缺少字段：' + '、'.join(missing)
        else:
            self._source_error = ''
        pose = None
        raw_pose = raw.get('pose')
        if raw_pose is not None:
            try:
                yaw, pitch = raw_pose
                yaw, pitch = float(yaw), float(pitch)
                if math.isfinite(yaw) and math.isfinite(pitch):
                    pose = (yaw, pitch)
            except (TypeError, ValueError):
                pose = None
        return dict(
            running=bool(raw.get('running')),
            pose=pose,
            state=str(raw.get('state') or ''),
            fps=_rate(raw.get('fps')),
            output_hz=_rate(raw.get('output_hz')),
            sent_at=_rate(raw.get('sent_at')),
            camera_label=str(raw.get('camera_label') or ''),
            filter_label=str(raw.get('filter_label') or ''),
            paused=bool(raw.get('paused')),
        )

    def _apply_snapshot(self, info):
        was_running = self.running
        self._source = info
        self.running = info['running']
        self.paused = info['paused']
        self.fps = info['fps']
        self.camera_label = info['camera_label']
        self.filter_label = info['filter_label']
        if self._source_error:
            self.state_text = '主窗口状态不可用'
        elif not self.running:
            self.state_text = '待机 · 鼠标预览'
        else:
            self.state_text = info['state'] or '跟踪中'
        if self.running != was_running:
            # Manual preview and live pose never mix across a run transition.
            self._manual_view = (0., 0.)
            self.view = (0., 0.)
            self.pose = None
            self._drag = None
            try:
                self.canvas.config(cursor='arrow' if self.running else 'fleur')
            except tk.TclError:
                pass
        if self.filter_label != self._filter_shown:
            self._filter_shown = self.filter_label
            try:
                self.filter_widget.config(text=self.filter_label)
            except tk.TclError:
                pass

    def set_mapping(self, mapping):
        if mapping not in MAPPING_LABELS:
            return
        self.mapping = mapping
        self._refresh_mapping()

    def set_fov(self, value):
        try:
            fov = max(FOV_MIN, min(FOV_MAX, int(round(float(value)))))
            self.fov = fov
            self.fov_label.config(text=f'{fov}°')
            if int(round(float(self.fov_scale.get()))) != fov:
                self.fov_scale.set(fov)
        except (TypeError, ValueError, tk.TclError):
            pass

    def toggle_readouts(self):
        self.set_readouts(not self.readouts)

    def set_readouts(self, visible):
        self.readouts = bool(visible)
        try:
            self._show_readouts()
            self.readout_btn.config(text='隐藏读数' if self.readouts else '显示读数')
            if self.readouts:
                self._update_hud()
        except tk.TclError:
            pass

    def reset_view(self):
        self._manual_view = (0., 0.)
        self.view = (0., 0.)

    # ----- window controls ------------------------------------------------
    def _is_maximized(self):
        try:
            if self.state() == 'zoomed':
                return True
        except tk.TclError:
            pass
        try:
            return bool(int(self.attributes('-zoomed')))
        except (tk.TclError, ValueError):
            return False

    def _remember_geometry(self):
        if self.fullscreen:
            return
        try:
            if self.state() != 'normal' or not self.winfo_viewable():
                return
            self._windowed_geometry = (
                f'{self.winfo_width()}x{self.winfo_height()}'
                f'+{self.winfo_x()}+{self.winfo_y()}')
        except tk.TclError:
            pass

    def maximize(self):
        if self.fullscreen:
            self.set_fullscreen(False)
        self._remember_geometry()
        try:
            self.state('zoomed')
        except tk.TclError:
            try:
                self.attributes('-zoomed', True)
            except tk.TclError:
                return
        self._sync_window_buttons()

    def restore(self):
        if self.fullscreen:
            self.set_fullscreen(False)
        try:
            if self.state() == 'iconic':
                self.deiconify()
            self.state('normal')
            if self._windowed_geometry:
                self.geometry(self._windowed_geometry)
        except tk.TclError:
            try:
                self.attributes('-zoomed', False)
            except tk.TclError:
                pass
        self._sync_window_buttons()

    def toggle_maximize(self):
        if self._is_maximized():
            self.restore()
        else:
            self.maximize()

    def minimize(self):
        try:
            self.iconify()
        except tk.TclError:
            pass

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.fullscreen)

    def set_fullscreen(self, enabled):
        enabled = bool(enabled)
        if enabled == self.fullscreen:
            return
        try:
            if enabled:
                self._remember_geometry()
                self._pre_fullscreen_maximized = self._is_maximized()
                self.attributes('-fullscreen', True)
            else:
                self.attributes('-fullscreen', False)
                if self._pre_fullscreen_maximized:
                    self.state('zoomed')
                else:
                    self.state('normal')
                    if self._windowed_geometry:
                        self.geometry(self._windowed_geometry)
        except tk.TclError:
            return
        self.fullscreen = enabled
        try:
            self.fullscreen_btn.config(text='退出全屏 Esc' if enabled else '全屏 F11')
        except tk.TclError:
            pass
        self._sync_window_buttons()

    def _sync_window_buttons(self):
        try:
            text = '还原' if self._is_maximized() else '最大化'
            if text != self._max_btn_text:
                self._max_btn_text = text
                self.maximize_btn.config(text=text)
        except tk.TclError:
            pass

    def _on_configure(self, event):
        if event.widget is not self:
            return
        if not self.fullscreen and not self._is_maximized():
            self._remember_geometry()
        self._sync_window_buttons()

    def _key_fullscreen(self, event=None):
        self.toggle_fullscreen()
        return 'break'

    def _key_escape(self, event=None):
        if self.fullscreen:
            self.set_fullscreen(False)
            return 'break'
        return None

    # ----- mouse preview --------------------------------------------------
    def _press(self, event):
        if self.running or self.closed:
            return
        try:
            self.focus_set()
        except tk.TclError:
            pass
        self._drag = (event.x, event.y)

    def _motion(self, event):
        if self.running or self.closed or self._drag is None:
            return
        x0, y0 = self._drag
        dx, dy = event.x - x0, event.y - y0
        if not dx and not dy:
            return
        self._drag = (event.x, event.y)
        self._manual_view = (_clamp(self._manual_view[0] + dx * DRAG_YAW, YAW_LIMIT),
                             _clamp(self._manual_view[1] + dy * DRAG_PITCH, PITCH_LIMIT))
        self.view = self._manual_view

    def _release(self, event):
        self._drag = None

    def _double_click(self, event):
        self._drag = None
        if self.running or self.closed:
            return
        self.reset_view()

    def _fov_changed(self, value):
        self.set_fov(value)

    def _refresh_mapping(self):
        try:
            for key, button in self.mapping_buttons.items():
                active = key == self.mapping
                button.config(bg=GREEN if active else BUTTON, fg=BG if active else TEXT,
                              activebackground='#a9f4dc', activeforeground=BG)
        except tk.TclError:
            pass

    def _refresh_notice(self):
        if self.closed:
            return
        warn = False
        if self._render_error:
            text, warn = self._render_error, True
        elif self._source_error:
            text, warn = self._source_error, True
        elif self.paused:
            text = '主窗口已暂停 · 请在主窗口恢复或回中。'
            warn = True
        elif self.running:
            if self.pose is None:
                text = '等待主窗口姿态…'
            else:
                text = '映射与视场角仅影响本窗预览，不改变游戏输出。'
        else:
            text = '拖动鼠标试看 · 双击回正 · 开始/停止与校准请在主窗口操作。'
        self.notice = text
        shown = text if len(text) <= NOTICE_MAX else text[:NOTICE_MAX - 1] + '…'
        if shown == self._notice_shown and warn == self._notice_warn:
            return
        self._notice_shown, self._notice_warn = shown, warn
        try:
            self.notice_label.config(text=shown, fg=WARN if warn else MUTED)
        except tk.TclError:
            pass

    # ----- rendering ------------------------------------------------------
    def _desired(self):
        if self.running:
            pose = self._source['pose']
            if pose is None:
                return None, (0., 0.)
            view = (self._map_angles(*pose) if self.mapping == MAPPING_DCS else pose)
            return pose, (float(view[0]), float(view[1]))
        return None, self._manual_view

    def _render_if_needed(self):
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 64 or height < 64:
            return
        if self._surface is not None and not self._surface.winfo_ismapped():
            return
        try:
            pose, view = self._desired()
        except Exception as exc:
            self._render_failed('角度映射失败：' + str(exc))
            return
        key = (width, height, self.fov, self.mapping, view)
        if key == self._rendered_key:
            self.pose = pose
            return
        try:
            if not self._present(view[0], view[1], float(self.fov), width, height):
                return
        except Exception as exc:
            self._render_failed('场景渲染失败：' + str(exc))
            return
        self._rendered_key = key
        self._render_error = ''
        self.pose = pose
        self.view = view
        self._fps_frames += 1

    def _release_gpu(self):
        if self._gpu is not None:
            self._gpu.close()
            self._gpu = None

    def _present(self, yaw, pitch, fov, width, height):
        if self._backend in ('pending', 'OpenGL'):
            try:
                if self._gpu is None:
                    from winpanorama import Panorama
                    self._gpu = Panorama(self._surface.winfo_id(), self._scene.image)
                    self._backend = 'OpenGL'
                self._gpu.draw(yaw, pitch, fov, width, height)
                return True
            except Exception:
                self._release_gpu()
                self._backend = 'GDI'
                # An HWND with a double-buffered OpenGL pixel format cannot be
                # reused reliably for GDI. Give the fallback a fresh surface.
                self._surface.destroy()
                self._make_surface()
                self._surface.lower()
                self._rendered_key = None
                return False
        if self._backend == 'GDI':
            try:
                from windib import present
                frame = self._scene.render_bounded(yaw, pitch, fov, width, height)
                present(self._surface.winfo_id(), frame, width, height)
                return True
            except Exception:
                self._backend = 'Tk'
                self._surface.destroy()
                self._surface = None
                self._panel.destroy()
                self._labels[self.hud_hint].destroy()
                self._hud_cache.clear()
                self._show_readouts()
        image = Image.fromarray(self._scene.render(yaw, pitch, fov, width, height))
        photo = self._photo
        if photo is None or (photo.width(), photo.height()) != image.size:
            photo = ImageTk.PhotoImage(image)
            self.canvas.itemconfig(self.image_id, image=photo)
            self._photo = photo
        else:
            photo.paste(image)
        return True

    def _render_failed(self, message):
        self._rendered_key = None
        self._render_error = message

    def _update_fps(self, now):
        elapsed = now - self._fps_start
        if elapsed >= FPS_WINDOW:
            self._render_fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_start = now

    def _hud_set(self, item, coords=None, **options):
        cache = self._hud_cache.setdefault(item, {})
        changed = {name: value for name, value in options.items()
                   if cache.get(name) != value}
        if self._surface is not None:
            if changed and item in self._labels:
                cache.update(changed)
                self._labels[item].config(text=options['text'], fg=options.get('fill', TEXT))
            return
        if coords is not None and cache.get('coords') != coords:
            cache['coords'] = coords
            self.canvas.coords(item, *coords)
        if changed:
            cache.update(changed)
            self.canvas.itemconfig(item, **changed)

    def _update_hud(self):
        if not self.readouts or self.closed:
            return
        pose = self.pose
        if self.running:
            pose_text = (f'姿态  偏航 {pose[0]:+.1f}°   俯仰 {pose[1]:+.1f}°'
                         if pose is not None else '姿态  偏航 —   俯仰 —')
        else:
            pose_text = '姿态  —（鼠标预览）'
        yaw, pitch = self.view
        view_text = f'视角  偏航 {yaw:+.1f}°   俯仰 {pitch:+.1f}°'
        if self.running:
            cam = '—' if not self.fps else f'{self.fps:.1f}'
            rate = self._source['output_hz']
            sent = f'{rate:.1f}' if rate else '—'
            render = f'{self._render_fps:.1f} FPS' if self._render_fps else '静帧'
            fps_text = f'渲染 {render}  ·  发送 {sent} Hz  ·  相机 {cam} FPS'
        else:
            fps_text = IDLE_RATES
        if self._render_error or self._source_error or self.paused:
            color = WARN
        elif self.running and pose is not None:
            color = GREEN
        elif self.running:
            color = TEXT
        else:
            color = MUTED
        self._hud_set(self.hud_state, text=self.state_text, fill=color)
        self._hud_set(self.hud_pose, text=pose_text, fill=TEXT)
        self._hud_set(self.hud_view, text=view_text, fill=TEXT)
        self._hud_set(self.hud_fps, text=fps_text, fill=MUTED)
        hint = 'DCS 示例映射' if self.mapping == MAPPING_DCS else '1:1 映射'
        backend = f' · {self._backend}' if self._backend != 'pending' else ''
        hint_text = f'{self.camera_label}\n{hint}{backend}\n偏航右正 · 俯仰下正'
        x = max(0, self.canvas.winfo_width() - 14)
        self._hud_set(self.hud_hint_shadow, text=hint_text, coords=(x + 1, HUD_Y + 3))
        self._hud_set(self.hud_hint, text=hint_text, coords=(x, HUD_Y + 2))

    # ----- lifecycle ------------------------------------------------------
    def _tick(self):
        self._poll_id = None
        if self.closed:
            return
        started = perf_counter()
        try:
            if not self.winfo_exists():
                return
            self._apply_snapshot(self._read_snapshot())
            visible = self.winfo_viewable()
            self._clock.set_fast(visible and self.running and not self.paused)
            self._update_fps(started)
            if visible:
                self._render_if_needed()
            # Keep changing angle labels off the frame path, but never delay
            # state, mode or error feedback. Configure handles window buttons.
            status = (self.state_text, self.running, self.paused, self.pose is None,
                      self.mapping, self._backend, self._render_error, self._source_error)
            if started >= self._hud_due or status != self._hud_status:
                self._update_hud()
                self._refresh_notice()
                self._hud_status = status
                self._hud_due = started + HUD_PERIOD
            if not self.closed:
                delay = self._clock.delay_ms(started, perf_counter(), visible,
                                             self._source.get('sent_at'))
                self._poll_id = self.after(delay, self._tick)
        except tk.TclError:
            self._clock.set_fast(False)

    def _on_destroy(self, event):
        if event.widget is not self:
            return
        self.closed = True
        self._clock.set_fast(False)
        self.running = False
        self._poll_id = None
        self._release_gpu()
        self._photo = None
        self._scene = None
        self._notify_closed()

    def _notify_closed(self):
        callback, self._on_close = self._on_close, None
        if callback is not None:
            callback()

    def close(self):
        """Release only this window; the main window keeps tracking."""
        if self.closed:
            return
        self._destroy()

    def _destroy(self):
        if self.closed:
            return
        self.closed = True
        self._clock.set_fast(False)
        self.running = False
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except tk.TclError:
                pass
            self._poll_id = None
        self._release_gpu()
        self._photo = None
        self._scene = None
        try:
            self.destroy()
        except tk.TclError:
            pass
        self._notify_closed()

"""Simulated UI tests for the follow-only cockpit preview window.

No physical camera, real hotkey registration, user settings or UDP socket is
used. Standalone tests drive ``snapshot()`` directly; linkage tests run a
simulated flight worker through the main window.
"""
import gc
import json
import sys
import threading
import time
import tkinter as tk
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cockpit
import headview


def idle_snapshot(**overrides):
    info = dict(
        running=False,
        pose=None,
        state='待机',
        fps=0.,
        output_hz=0.,
        camera_label='USB Camera · DirectShow #1',
        filter_label='One Euro · 默认预设',
        paused=False,
    )
    info.update(overrides)
    return info


def pump(root, predicate=None, timeout=3.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            root.update()
        except tk.TclError:
            break
        if predicate is not None and predicate():
            return True
        time.sleep(.005)
    return predicate() if predicate is not None else True


class FakeScene:
    """Implements scene.Scene()/render() and module map_angles()."""

    def __init__(self):
        self.calls = []
        self.mapped = []
        self.fail = None

    def Scene(self):
        return self

    def render(self, yaw, pitch, fov, width, height):
        if self.fail is not None:
            raise self.fail
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[..., 0], image[..., 1], image[..., 2] = 24, 56, 88
        self.calls.append((float(yaw), float(pitch), float(fov), width, height))
        return image

    def map_angles(self, yaw, pitch):
        self.mapped.append((float(yaw), float(pitch)))
        # DCS-example-like curve: 45 deg head yaw -> 180 deg view.
        return (max(-180., min(180., float(yaw) * 4.)),
                max(-90., min(90., float(pitch) * 3.)))


@unittest.skipUnless(os.environ.get('FOXSIGHT_GUI_TESTS') == '1', 'requires visible desktop windows')
class TkTestCase(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # pragma: no cover - only without a display
            self.skipTest(f'Tk unavailable: {exc}')

    def dispose_root(self):
        try:
            self.root.update_idletasks()
            after_ids = self.root.tk.call('after', 'info')
            if isinstance(after_ids, str):
                after_ids = (after_ids,)
            for after_id in after_ids:
                if not after_id:
                    continue
                try:
                    self.root.after_cancel(after_id)
                except (tk.TclError, ValueError):
                    try:
                        self.root.tk.call('after', 'cancel', after_id)
                    except tk.TclError:
                        pass
        except tk.TclError:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def tearDown(self):
        self.dispose_root()
        del self.root
        gc.collect()

    def root_exists(self):
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False


class HeadViewCase(TkTestCase):
    def setUp(self):
        super().setUp()
        self.scene = FakeScene()
        self.closed = []
        self.snapshots = []
        self.info = idle_snapshot()
        self.snapshot_error = None
        self.views = []
        patcher = patch.object(headview, 'load_scene', lambda: self.scene)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        for view in reversed(self.views):
            try:
                if not view.closed:
                    view.close()
            except tk.TclError:
                pass
        pump(self.root, lambda: False, .05)
        super().tearDown()

    def snapshot(self):
        self.snapshots.append(threading.get_ident())
        if self.snapshot_error is not None:
            raise self.snapshot_error
        return dict(self.info)

    def make_view(self):
        view = headview.HeadView(
            self.root, snapshot=self.snapshot, on_close=lambda: self.closed.append(1))
        self.views.append(view)
        return view

    def open_view(self):
        view = self.make_view()
        before = len(self.scene.calls)
        self.assertTrue(pump(self.root, lambda: len(self.scene.calls) > before, 2.),
                        'initial scene was not rendered')
        self.assertTrue(pump(
            self.root, lambda: view.canvas.winfo_width() > 64
            and self.scene.calls[-1][3] == view.canvas.winfo_width()
            and self.scene.calls[-1][4] == view.canvas.winfo_height(), 2.),
            f'scene size did not match canvas: {self.scene.calls[-1]} vs '
            f'{view.canvas.winfo_width()}x{view.canvas.winfo_height()}')
        return view

    def wait_for_call(self, predicate, timeout=2.):
        ok = pump(self.root, lambda: bool(self.scene.calls)
                  and bool(predicate(self.scene.calls[-1])), timeout)
        self.assertTrue(ok, f'last scene call: {self.scene.calls[-1:]!r}')
        return self.scene.calls[-1]

    def drag(self, canvas, start, end):
        canvas.event_generate('<ButtonPress-1>', x=start[0], y=start[1])
        canvas.event_generate('<B1-Motion>', x=end[0], y=end[1])
        canvas.event_generate('<ButtonRelease-1>', x=end[0], y=end[1])

    def double_click(self, canvas, at=(50, 50)):
        for _ in range(2):
            canvas.event_generate('<ButtonPress-1>', x=at[0], y=at[1])
            canvas.event_generate('<ButtonRelease-1>', x=at[0], y=at[1])


class HeadViewStandaloneTests(HeadViewCase):
    def test_follow_only_contract_idle_preview_and_native_window(self):
        view = self.open_view()
        canvas = view.canvas
        call = self.scene.calls[-1]
        self.assertEqual(call[:3], (0., 0., 90.))
        self.assertEqual(call[3:], (canvas.winfo_width(), canvas.winfo_height()))
        self.assertEqual((view.winfo_width(), view.winfo_height()), (1120, 700))
        self.assertEqual((view.pose, view.view), (None, (0., 0.)))
        self.assertIs(view._scene, self.scene)
        self.assertIs(view._map_angles.__self__, self.scene)
        self.assertIs(view._map_angles.__func__, FakeScene.map_angles)
        self.assertIsNotNone(view._photo)
        self.assertIn('头瞄测试', view.title())
        # No capture, hotkey, pause or start/stop control lives in this window.
        for name in ('start_btn', 'center_btn', 'pause_btn', 'start', 'stop',
                     'recenter', 'toggle_pause', 'local_sink', 'sink', 'commands',
                     'stop_event', 'worker', '_hotkeys', 'preview'):
            self.assertFalse(hasattr(view, name), name)
        # Independent top-level: native move/minimize, no transient and no grab.
        self.assertTrue(all(view.resizable()))
        self.assertTrue(view.winfo_viewable())
        self.assertEqual(str(view.transient()), '')
        self.assertIsNone(view.grab_current())
        # Idle readouts and the follow-only labels.
        self.assertEqual(view.state_text, '待机 · 鼠标预览')
        self.assertEqual(view.filter_label, 'One Euro · 默认预设')
        self.assertEqual(view.filter_widget['text'], 'One Euro · 默认预设')
        self.assertEqual(view.source_label['text'], '跟随主窗口 · UDP 同步')
        self.assertFalse(hasattr(view, 'role_label'))
        self.assertEqual(canvas.itemcget(view.hud_state, 'text'), '待机 · 鼠标预览')
        self.assertEqual(canvas.itemcget(view.hud_pose, 'text'), '姿态  —（鼠标预览）')
        self.assertEqual(canvas.itemcget(view.hud_view, 'text'),
                         '视角  偏航 +0.0°   俯仰 +0.0°')
        self.assertEqual(canvas.itemcget(view.hud_fps, 'text'),
                         '渲染 — FPS  ·  发送 — Hz  ·  相机 — FPS')
        hint = canvas.itemcget(view.hud_hint, 'text')
        for text in ('USB Camera · DirectShow #1', 'DCS 示例映射', '偏航右正 · 俯仰下正'):
            self.assertIn(text, hint)
        for text in ('UDP', '主窗口', '仅预览'):
            self.assertNotIn(text, hint)
        for text in ('拖动鼠标试看', '主窗口'):
            self.assertIn(text, view.notice)
        for text in ('UDP 同步', '映射仅预览'):
            self.assertNotIn(text, view.notice)
        self.assertIn('拖动鼠标试看', view.notice_label['text'])
        self.assertEqual(str(view.notice_label['fg']), headview.MUTED)
        self.assertTrue(pump(self.root, lambda: canvas.coords(view.hud_hint)[0]
                             == canvas.winfo_width() - 14, 1.))
        # snapshot() is always called on the Tk thread.
        self.assertTrue(all(tid == threading.get_ident() for tid in self.snapshots))

    def test_snapshot_pose_labels_mapping_pause_fov_and_readouts_follow(self):
        self.info = idle_snapshot(
            running=True, pose=(12.5, -4.), state='跟踪中', fps=59.5,
            output_hz=119.8,
            camera_label='USB Camera · DirectShow #2',
            filter_label='One Euro · 个人预设')
        view = self.open_view()
        call = self.wait_for_call(lambda c: abs(c[0] - 50.) < 1e-6
                                  and abs(c[1] + 12.) < 1e-6)
        self.assertEqual(call[2], 90.)
        self.assertEqual(view.pose, (12.5, -4.))
        self.assertEqual(view.view, (50., -12.))
        self.assertEqual(view.state_text, '跟踪中')
        self.assertEqual(view.filter_widget['text'], 'One Euro · 个人预设')
        canvas = view.canvas
        self.assertTrue(pump(self.root, lambda: canvas.itemcget(view.hud_pose, 'text')
                             == '姿态  偏航 +12.5°   俯仰 -4.0°', 1.))
        self.assertEqual(canvas.itemcget(view.hud_view, 'text'),
                         '视角  偏航 +50.0°   俯仰 -12.0°')
        self.assertEqual(canvas.itemcget(view.hud_state, 'fill'), headview.GREEN)
        self.assertTrue(pump(self.root, lambda: '发送 119.8 Hz'
                             in canvas.itemcget(view.hud_fps, 'text')
                             and '相机 59.5 FPS'
                             in canvas.itemcget(view.hud_fps, 'text'), 1.))
        self.assertRegex(canvas.itemcget(view.hud_fps, 'text'),
                         r'^渲染 (?:静帧|\d+\.\d FPS)  ·  '
                         r'发送 119\.8 Hz  ·  相机 59\.5 FPS$')
        hint = canvas.itemcget(view.hud_hint, 'text')
        self.assertIn('USB Camera · DirectShow #2', hint)
        self.assertIn('DCS 示例映射', hint)
        self.assertIn('不改变游戏输出', view.notice)
        self.assertNotIn('UDP 同步', hint)
        # The 1:1 mapping only changes the preview, never the corrected pose.
        before = len(self.scene.mapped)
        view.mapping_buttons['unity'].invoke()
        self.wait_for_call(lambda c: c[0] == 12.5 and c[1] == -4.)
        self.assertEqual(len(self.scene.mapped), before)
        self.assertIn('1:1 映射', canvas.itemcget(view.hud_hint, 'text'))
        # State, fps, camera, filter and pause update without redrawing still pose.
        count = len(self.scene.calls)
        self.info.update(state='暂停 · 视角已固定', paused=True, fps=48.25,
                         output_hz=117.4,
                         camera_label='PS3 Eye · WinUSB',
                         filter_label='One Euro · 默认预设')
        self.assertTrue(pump(self.root, lambda: view.paused
                             and view.filter_label == 'One Euro · 默认预设'
                             and canvas.itemcget(view.hud_state, 'text') == '暂停 · 视角已固定'
                             and '发送 117.4 Hz' in canvas.itemcget(view.hud_fps, 'text'), 1.))
        self.assertEqual(view.filter_widget['text'], 'One Euro · 默认预设')
        self.assertEqual(canvas.itemcget(view.hud_state, 'fill'), headview.WARN)
        self.assertIn('相机 48.2 FPS', canvas.itemcget(view.hud_fps, 'text'))
        self.assertIn('发送 117.4 Hz', canvas.itemcget(view.hud_fps, 'text'))
        self.assertIn('PS3 Eye · WinUSB', canvas.itemcget(view.hud_hint, 'text'))
        self.assertIn('主窗口已暂停', view.notice)
        self.assertEqual(len(self.scene.calls), count)
        self.assertEqual(view.pose, (12.5, -4.))
        # Resume and recenter: every corrected pose change follows in the view.
        self.info.update(state='跟踪中', paused=False, pose=(0.4, -0.2))
        self.wait_for_call(lambda c: abs(c[0] - .4) < 1e-6 and abs(c[1] + .2) < 1e-6)
        self.assertEqual(view.pose, (0.4, -0.2))
        self.assertEqual(canvas.itemcget(view.hud_state, 'fill'), headview.GREEN)
        # Dragging and double-click are standby preview only.
        count = len(self.scene.calls)
        self.drag(canvas, (100, 100), (220, 180))
        self.double_click(canvas)
        pump(self.root, lambda: False, .1)
        self.assertEqual(len(self.scene.calls), count)
        self.assertEqual(view.view, (0.4, -0.2))
        # FOV and readout controls remain local display settings.
        view.fov_scale.set(101)
        self.wait_for_call(lambda c: c[2] == 101.)
        self.assertEqual((view.fov, view.fov_label['text']), (101, '101°'))
        view.set_fov(300)
        self.wait_for_call(lambda c: c[2] == 110.)
        self.assertEqual((view.fov, int(float(view.fov_scale.get()))), (110, 110))
        view.set_fov(1)
        self.wait_for_call(lambda c: c[2] == 65.)
        self.assertEqual((view.fov, view.fov_label['text']), (65, '65°'))
        view.set_fov(90)
        self.wait_for_call(lambda c: c[2] == 90.)
        view.readout_btn.invoke()
        self.root.update()
        self.assertFalse(view.readouts)
        self.assertEqual(view.readout_btn['text'], '显示读数')
        for item in canvas.find_withtag('hud'):
            self.assertEqual(canvas.itemcget(item, 'state'), 'hidden')
        view.readout_btn.invoke()
        self.root.update()
        self.assertTrue(view.readouts)
        for item in (view.hud_state, view.hud_pose, view.hud_view,
                     view.hud_fps, view.hud_hint, view.hud_hint_shadow):
            self.assertEqual(canvas.itemcget(item, 'state'), 'normal')
        # Multiplied DCS example mapping comes back without touching the pose.
        view.mapping_buttons['dcs'].invoke()
        self.wait_for_call(lambda c: abs(c[0] - 1.6) < 1e-6 and abs(c[1] + .6) < 1e-6)
        self.assertEqual(view.pose, (0.4, -0.2))
        # When the main window stops, standby mouse preview returns and resets.
        self.info.update(running=False, pose=None, state='待机', paused=False)
        self.assertTrue(pump(self.root, lambda: not view.running and view.pose is None
                             and view.view == (0., 0.), 1.))
        self.wait_for_call(lambda c: c[0] == 0. and c[1] == 0.)
        self.assertEqual(canvas.itemcget(view.hud_state, 'text'), '待机 · 鼠标预览')
        self.assertEqual(canvas.itemcget(view.hud_pose, 'text'), '姿态  —（鼠标预览）')
        self.assertTrue(pump(self.root, lambda: canvas.itemcget(view.hud_fps, 'text')
                             == '渲染 — FPS  ·  发送 — Hz  ·  相机 — FPS', 1.))
        self.drag(canvas, (100, 100), (200, 150))
        self.wait_for_call(lambda c: abs(c[0] - 35.) < 1e-6 and abs(c[1] - 15.) < 1e-6)
        self.assertEqual(view.view, (35., 15.))
        self.assertTrue(pump(self.root, lambda: canvas.itemcget(view.hud_view, 'text')
                             == '视角  偏航 +35.0°   俯仰 +15.0°', 1.))
        self.double_click(canvas)
        self.wait_for_call(lambda c: c[0] == 0. and c[1] == 0.)
        self.assertEqual(view.view, (0., 0.))
        # Manual drag limits stay clamped.
        self.drag(canvas, (600, 500), (0, 0))
        self.wait_for_call(lambda c: c[0] == -180. and c[1] == -89.)
        self.assertEqual(view.view, (-180., -89.))

    def test_idle_has_no_redraw_and_errors_recover_without_closing(self):
        view = self.open_view()
        canvas = view.canvas
        count = len(self.scene.calls)
        snapshots = len(self.snapshots)
        pump(self.root, lambda: False, .25)
        self.assertEqual(len(self.scene.calls), count)
        self.assertGreater(len(self.snapshots), snapshots)
        # Readout toggling and a click without movement cause no scene redraw.
        view.readout_btn.invoke()
        view.readout_btn.invoke()
        canvas.event_generate('<ButtonPress-1>', x=80, y=80)
        canvas.event_generate('<ButtonRelease-1>', x=80, y=80)
        pump(self.root, lambda: False, .1)
        self.assertEqual(len(self.scene.calls), count)
        # Scene render failure is reported, never closes the window.
        self.scene.fail = RuntimeError('渲染器错误')
        self.drag(canvas, (100, 100), (120, 100))
        self.assertTrue(pump(self.root, lambda: '场景渲染失败' in view.notice
                             and '渲染器错误' in view.notice, 2.))
        self.assertIn('场景渲染失败', view.notice_label['text'])
        self.assertEqual(str(view.notice_label['fg']), headview.WARN)
        self.assertTrue(view.winfo_exists())
        self.scene.fail = None
        self.drag(canvas, (300, 300), (340, 300))
        self.wait_for_call(lambda c: abs(c[0] - 21.) < 1e-6)
        self.assertTrue(pump(self.root, lambda: '场景渲染失败' not in view.notice
                             and '拖动鼠标试看' in view.notice, 1.))
        self.assertEqual(str(view.notice_label['fg']), headview.MUTED)
        # Mapping failure while following the main window is isolated too.
        self.info.update(running=True, pose=(10., 5.), state='跟踪中', fps=60.)
        self.assertTrue(pump(self.root, lambda: view.pose == (10., 5.), 2.))
        mapped = view._map_angles

        def broken_map(yaw, pitch):
            raise ValueError('映射坏了')
        view._map_angles = broken_map
        self.info['pose'] = (11., 5.)
        self.assertTrue(pump(self.root, lambda: '角度映射失败' in view.notice
                             and '映射坏了' in view.notice, 2.))
        self.assertTrue(view.winfo_exists())
        self.assertFalse(view.closed)
        view._map_angles = mapped
        self.info['pose'] = (12., 6.)
        self.wait_for_call(lambda c: abs(c[0] - 48.) < 1e-6 and abs(c[1] - 18.) < 1e-6)
        self.assertTrue(pump(self.root, lambda: '角度映射失败' not in view.notice, 1.))
        # All readout/display controls still work after recovery.
        view.readout_btn.invoke()
        self.assertFalse(view.readouts)

    def test_snapshot_failure_is_reported_and_recovers(self):
        self.snapshot_error = RuntimeError('主窗口忙')
        view = self.open_view()
        self.assertTrue(pump(self.root, lambda: '主窗口状态读取失败' in view.notice
                             and '主窗口忙' in view.notice, 1.))
        self.assertEqual(str(view.notice_label['fg']), headview.WARN)
        self.assertEqual(view.state_text, '主窗口状态不可用')
        self.assertFalse(view.running)
        self.assertTrue(view.winfo_exists())
        self.snapshot_error = None
        self.info = idle_snapshot(running=True, pose=(3., 2.), state='跟踪中', fps=60.)
        self.wait_for_call(lambda c: abs(c[0] - 12.) < 1e-6 and abs(c[1] - 6.) < 1e-6)
        self.assertTrue(pump(self.root, lambda: '主窗口状态读取失败' not in view.notice
                             and view.state_text == '跟踪中', 1.))
        self.assertEqual(view.pose, (3., 2.))

    def test_maximize_restore_minimize_and_fullscreen_switch(self):
        view = self.open_view()
        canvas = view.canvas
        self.assertEqual((view.winfo_width(), view.winfo_height()), (1120, 700))
        self.assertEqual(view.maximize_btn['text'], '最大化')
        # Maximize through the Windows zoomed state.
        view.maximize_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.state() == 'zoomed'
                             and view.maximize_btn['text'] == '还原', 2.))
        self.assertTrue(pump(self.root, lambda: canvas.winfo_width() > 1120, 2.))
        self.wait_for_call(lambda c: (c[3], c[4]) == (canvas.winfo_width(),
                                                      canvas.winfo_height()))
        # Fullscreen from maximized, then Esc returns to maximized.
        view.fullscreen_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.fullscreen
                             and int(view.attributes('-fullscreen')) == 1, 2.))
        self.assertEqual(view.fullscreen_btn['text'], '退出全屏 Esc')
        self.assertTrue(pump(self.root, lambda: canvas.winfo_width() == view.winfo_width(), 2.))
        self.wait_for_call(lambda c: (c[3], c[4]) == (canvas.winfo_width(),
                                                      canvas.winfo_height()))
        view.focus_force()
        self.root.update()
        view.event_generate('<Escape>')
        self.assertTrue(pump(self.root, lambda: not view.fullscreen
                             and view.state() == 'zoomed'
                             and view.maximize_btn['text'] == '还原', 2.))
        self.assertEqual(int(view.attributes('-fullscreen')), 0)
        self.assertEqual(view.fullscreen_btn['text'], '全屏 F11')
        # Restore returns to the original windowed size.
        view.maximize_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.state() == 'normal'
                             and view.maximize_btn['text'] == '最大化'
                             and view.winfo_width() == 1120
                             and view.winfo_height() == 700, 2.))
        self.wait_for_call(lambda c: (c[3], c[4]) == (canvas.winfo_width(),
                                                      canvas.winfo_height()))
        # F11/Esc from a normal window restores normal size as before.
        view.focus_force()
        self.root.update()
        view.event_generate('<F11>')
        self.assertTrue(pump(self.root, lambda: view.fullscreen, 2.))
        self.assertEqual(int(view.attributes('-fullscreen')), 1)
        view.focus_force()
        self.root.update()
        view.event_generate('<Escape>')
        self.assertTrue(pump(self.root, lambda: not view.fullscreen
                             and view.state() == 'normal'
                             and view.winfo_width() == 1120
                             and view.winfo_height() == 700, 2.))
        view.event_generate('<Escape>')
        pump(self.root, lambda: False, .1)
        self.assertFalse(view.fullscreen)
        self.assertTrue(view.winfo_exists())
        # Native Windows zoom/unzoom also updates the button and rendering.
        view.state('zoomed')
        self.assertTrue(pump(self.root, lambda: view.state() == 'zoomed'
                             and view.maximize_btn['text'] == '还原', 2.))
        view.state('normal')
        self.assertTrue(pump(self.root, lambda: view.state() == 'normal'
                             and view.maximize_btn['text'] == '最大化', 2.))
        self.assertTrue(pump(self.root, lambda: view.winfo_width() == 1120
                             and view.winfo_height() == 700, 2.))
        # Independent minimize does not touch the main root and resumes drawing.
        view.minimize_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.state() == 'iconic', 2.))
        self.assertTrue(self.root_exists())
        view.deiconify()
        self.assertTrue(pump(self.root, lambda: view.state() == 'normal', 2.))
        self.assertTrue(pump(self.root, lambda: canvas.winfo_width() > 64
                             and self.scene.calls[-1][3] == canvas.winfo_width()
                             and self.scene.calls[-1][4] == canvas.winfo_height(), 2.))

    def test_close_is_immediate_while_main_runs_and_notifies_once(self):
        self.info = idle_snapshot(running=True, pose=(5., 1.), state='跟踪中', fps=60.)
        view = self.open_view()
        calls, snapshots = len(self.scene.calls), len(self.snapshots)
        self.assertTrue(view.running)
        view.close()
        self.assertTrue(view.closed)
        self.assertEqual(self.closed, [1])
        self.assertFalse(view.winfo_exists())
        self.assertFalse(view.running)
        self.assertIsNone(view._photo)
        self.assertIsNone(view._scene)
        pump(self.root, lambda: False, .15)
        self.assertEqual(len(self.scene.calls), calls)
        self.assertEqual(len(self.snapshots), snapshots)
        view.close()
        self.assertEqual(self.closed, [1])


def make_keys():
    instances = []

    class Keys:
        def __init__(self, commands):
            self.commands = commands
            self.failed = []
            self.closed = False
            instances.append(self)

        def close(self):
            self.closed = True

    return Keys, instances


class FakeFlight:
    """Simulated fly(): publishes state events and an observer, never opens UDP."""

    def __init__(self):
        self.calls = []
        self.started = Event()
        self.stop_seen = Event()
        self.block = Event()
        self.block.set()

    def __call__(self, ui, commands, stop, preview, **kwargs):
        call = SimpleNamespace(ui=ui, commands=commands, stop=stop,
                               preview=preview, kwargs=kwargs)
        self.calls.append(call)
        self.started.set()
        if not stop.wait(5.):
            raise AssertionError('stop was not requested')
        self.stop_seen.set()
        if not self.block.wait(5.):
            raise AssertionError('test did not release flight')
        return None


@unittest.skipUnless(hasattr(cockpit.Cockpit, 'view_snapshot'),
                     'Cockpit 联动接口尚未就绪')
class CockpitFollowIntegrationTests(TkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefs = Path(self.tmp.name) / 'FoxSight' / 'flight-settings.json'
        self.prefs.parent.mkdir(parents=True, exist_ok=True)
        self.prefs.write_text(json.dumps(dict(
            port=4242, signs=[-1, 1, 1], name='one_euro', camera_id='usb:1')),
            encoding='utf8')
        self.scene = FakeScene()
        self.flight = FakeFlight()
        self.keys_cls, self.keys = make_keys()
        self.windows, self.views = [], []
        cameras = SimpleNamespace(
            devices=lambda: [
                SimpleNamespace(id='ps3eye', label='PS3 Eye · WinUSB / opentrack'),
                SimpleNamespace(id='usb:1', label='USB Camera · DirectShow #1'),
                SimpleNamespace(id='usb:2', label='USB Camera · DirectShow #2'),
            ],
            open_camera=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('must not open a real camera')))
        for patcher in (
                patch.dict(sys.modules, {'cameras': cameras}),
                patch.object(cockpit, 'PREFS', self.prefs),
                patch.object(cockpit, 'Hotkeys', self.keys_cls),
                patch.object(cockpit, 'fly', self.flight),
                patch.object(headview, 'load_scene', lambda: self.scene),
                patch('socket.socket', side_effect=AssertionError('socket opened'))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        for view in list(self.views):
            try:
                if not view.closed:
                    view.close()
            except tk.TclError:
                pass
        self.flight.block.set()
        for window in self.windows:
            try:
                if window.running:
                    window.stop()
            except Exception:
                pass
        pump(self.root, lambda: all(not w.running for w in self.windows), 2.)
        pump(self.root, lambda: False, .05)
        super().tearDown()

    def make_cockpit(self):
        window = cockpit.Cockpit(self.root)
        self.windows.append(window)
        self.root.update()
        return window

    def open_view(self, window):
        view = window.open_headview()
        self.assertIsNotNone(view)
        self.assertIs(window.headview_window, view)
        self.views.append(view)
        return view

    def emit_state(self, call, state='跟踪中', *, ready=True, paused=False, fps=50.):
        call.ui.event('state', (state, (ready, paused, ''), float(fps), 0, None))

    def start_tracking(self, window):
        window.start()
        self.assertTrue(self.flight.started.wait(2.), 'fly() was not called')
        self.assertTrue(window.running)
        call = self.flight.calls[-1]
        self.assertTrue(callable(call.kwargs.get('observer')))
        return call

    def wait_scene_size(self, view):
        canvas = view.canvas
        self.assertTrue(pump(
            self.root, lambda: self.scene.calls
            and (self.scene.calls[-1][3], self.scene.calls[-1][4])
            == (canvas.winfo_width(), canvas.winfo_height()), 2.))

    def test_tracking_first_then_open_close_follows_main_and_never_restarts(self):
        window = self.make_cockpit()
        call = self.start_tracking(window)
        observer = call.kwargs['observer']
        self.assertIsNone(window.latest_pose)
        self.emit_state(call, '跟踪中', ready=True, paused=False, fps=50.)
        self.assertTrue(pump(self.root, lambda: window.state_text == '跟踪中'
                             and str(window.pause_btn['state']) == 'normal', 2.))
        observer(12.5, -4.)
        snap = window.view_snapshot()
        self.assertEqual(set(snap), {'running', 'pose', 'state', 'fps', 'output_hz', 'sent_at',
                                     'camera_label', 'filter_label', 'paused'})
        self.assertTrue(snap['running'])
        self.assertEqual(snap['pose'], (12.5, -4.))
        self.assertEqual(snap['state'], '跟踪中')
        self.assertEqual(snap['fps'], 50.)
        self.assertEqual(snap['output_hz'], 0.)
        self.assertIsInstance(snap['output_hz'], float)
        self.assertEqual(snap['filter_label'], 'One Euro · 默认预设')
        self.assertFalse(snap['paused'])
        # Open the follow window after tracking already started.
        worker, cancel, keys = window.worker, window.cancel, window.keys
        view = self.open_view(window)
        self.assertTrue(pump(self.root, lambda: self.scene.calls
                             and self.scene.calls[-1][:2] == (50., -12.), 2.))
        self.assertEqual(view.pose, (12.5, -4.))
        self.assertEqual(len(self.flight.calls), 1)
        self.assertIs(window.worker, worker)
        self.assertIs(window.cancel, cancel)
        self.assertIs(window.keys, keys)
        self.assertFalse(cancel.is_set())
        self.assertFalse(keys.closed)
        # Main filter change follows into the view without restarting capture.
        window.name.set(cockpit.FILTER_LABELS['ema'])
        window.change()
        self.assertEqual(call.commands.get_nowait(), 'ema')
        self.assertTrue(pump(self.root, lambda: view.filter_label
                             == window.view_snapshot()['filter_label']
                             and view.filter_label.startswith('EMA')
                             and view.filter_widget['text'] == view.filter_label, 2.))
        self.assertEqual(len(self.flight.calls), 1)
        # Main recenter and the following pose change are displayed.
        window.center_btn.invoke()
        self.assertEqual(call.commands.get_nowait(), 'center')
        observer(0.2, -0.1)
        self.emit_state(call, '跟踪中', ready=True, paused=False, fps=50.)
        self.assertTrue(pump(self.root, lambda: view.pose == (0.2, -0.1), 2.))
        self.assertAlmostEqual(view.view[0], 0.8)
        self.assertAlmostEqual(view.view[1], -0.3)
        # Main pause/resume state follows; preview stays on the held pose.
        window.pause_btn.invoke()
        self.assertEqual(call.commands.get_nowait(), 'pause')
        self.emit_state(call, '暂停 · 视角已固定', ready=True, paused=True, fps=50.)
        self.assertTrue(pump(self.root, lambda: window.paused and view.paused
                             and view.state_text == '暂停 · 视角已固定', 2.))
        self.assertEqual(view.canvas.itemcget(view.hud_state, 'fill'), headview.WARN)
        self.assertEqual(view.pose, (0.2, -0.1))
        window.pause_btn.invoke()
        self.assertEqual(call.commands.get_nowait(), 'pause')
        self.emit_state(call, '跟踪中', ready=True, paused=False, fps=50.)
        self.assertTrue(pump(self.root, lambda: not window.paused and not view.paused, 2.))
        self.assertEqual(view.canvas.itemcget(view.hud_state, 'fill'), headview.GREEN)
        # Selecting another camera switches the main session; the view follows.
        old_stop = call.stop
        window.picker.set_selected('ps3eye', notify=True)
        self.assertTrue(old_stop.is_set())
        self.assertTrue(pump(self.root, lambda: len(self.flight.calls) == 2, 3.))
        call2 = self.flight.calls[-1]
        observer2 = call2.kwargs['observer']
        self.assertTrue(window.running)
        self.emit_state(call2, '跟踪中', ready=True, paused=False, fps=50.)
        observer2(-6., 2.)
        self.assertTrue(pump(self.root, lambda: 'PS3 Eye' in view.camera_label
                             and view.camera_label
                             == window.view_snapshot()['camera_label']
                             and view.pose == (-6., 2.), 3.))
        self.assertIn('PS3 Eye', view.canvas.itemcget(view.hud_hint, 'text'))
        # Closing the view releases only its window: same worker and stop token.
        worker2, cancel2, keys2 = window.worker, window.cancel, window.keys
        view.close()
        self.assertTrue(pump(self.root, lambda: window.headview_window is None, 1.))
        self.assertFalse(window.headview_active)
        self.assertTrue(window.running)
        self.assertIs(window.worker, worker2)
        self.assertIs(window.cancel, cancel2)
        self.assertIs(window.keys, keys2)
        self.assertFalse(cancel2.is_set())
        self.assertFalse(keys2.closed)
        self.assertEqual(len(self.flight.calls), 2)
        observer2(3., 1.)
        self.assertEqual(window.latest_pose, (3., 1.))
        # Reopening reuses the running session and shows the latest pose at once.
        view2 = self.open_view(window)
        self.assertTrue(pump(self.root, lambda: view2.pose == (3., 1.), 2.))
        self.assertEqual(len(self.flight.calls), 2)
        self.assertIs(window.worker, worker2)
        self.assertFalse(cancel2.is_set())
        view2.close()
        self.assertTrue(pump(self.root, lambda: window.headview_window is None, 1.))
        self.assertTrue(window.running)
        # Only an explicit main-window stop ends capture.
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running, 3.))
        self.assertTrue(keys2.closed)
        self.assertEqual(len(self.flight.calls), 2)

    def test_maximize_and_fullscreen_switch_keep_capture_running(self):
        window = self.make_cockpit()
        call = self.start_tracking(window)
        self.emit_state(call, '跟踪中', ready=True, paused=False, fps=50.)
        call.kwargs['observer'](5., 1.)
        view = self.open_view(window)
        self.assertTrue(pump(self.root, lambda: self.scene.calls
                             and self.scene.calls[-1][:2] == (20., 3.), 2.))
        worker, cancel = window.worker, window.cancel
        view.maximize_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.state() == 'zoomed', 2.))
        self.assertTrue(pump(self.root, lambda: view.canvas.winfo_width() > 1120, 2.))
        self.wait_scene_size(view)
        self.assertTrue(window.running)
        self.assertIs(window.worker, worker)
        self.assertIs(window.cancel, cancel)
        self.assertFalse(cancel.is_set())
        self.assertEqual(len(self.flight.calls), 1)
        view.focus_force()
        self.root.update()
        view.event_generate('<F11>')
        self.assertTrue(pump(self.root, lambda: view.fullscreen, 2.))
        self.assertTrue(window.running)
        self.assertFalse(cancel.is_set())
        view.focus_force()
        self.root.update()
        view.event_generate('<Escape>')
        self.assertTrue(pump(self.root, lambda: not view.fullscreen
                             and view.state() == 'zoomed', 2.))
        view.maximize_btn.invoke()
        self.assertTrue(pump(self.root, lambda: view.state() == 'normal'
                             and view.winfo_width() == 1120
                             and view.winfo_height() == 700, 2.))
        self.wait_scene_size(view)
        call.kwargs['observer'](-2., .5)
        self.assertTrue(pump(self.root, lambda: view.pose == (-2., .5), 2.))
        self.assertTrue(window.running)
        self.assertIs(window.worker, worker)
        self.assertIs(window.cancel, cancel)
        self.assertEqual(len(self.flight.calls), 1)
        view.close()
        self.assertTrue(pump(self.root, lambda: window.headview_window is None, 1.))
        self.assertTrue(window.running)
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running, 3.))

    def test_render_failure_keeps_session_and_pose_updates_alive(self):
        self.scene.fail = RuntimeError('渲染器故障')
        window = self.make_cockpit()
        call = self.start_tracking(window)
        observer = call.kwargs['observer']
        self.emit_state(call, '跟踪中', ready=True, paused=False, fps=50.)
        observer(8., 3.)
        view = self.open_view(window)
        self.assertTrue(pump(self.root, lambda: '场景渲染失败' in view.notice
                             and '渲染器故障' in view.notice, 2.))
        self.assertTrue(window.running)
        self.assertFalse(call.stop.is_set())
        self.assertEqual(len(self.flight.calls), 1)
        self.assertEqual(window.latest_pose, (8., 3.))
        # The tracking thread keeps publishing only a tuple while rendering fails.
        publisher = threading.Thread(target=lambda: observer(9., 4.))
        publisher.start()
        publisher.join(2.)
        self.assertFalse(publisher.is_alive())
        self.assertEqual(window.latest_pose, (9., 4.))
        worker = threading.Thread(target=lambda: call.ui.event(
            'state', ('跟踪中', (True, False, ''), 50., 0, None)))
        worker.start()
        worker.join(2.)
        self.assertTrue(pump(self.root, lambda: window.fps == 50. and view.running, 2.))
        self.assertIsNone(view.pose)
        # Once rendering recovers, the latest pose appears; the session is unchanged.
        self.scene.fail = None
        observer(10., 5.)
        self.assertTrue(pump(self.root, lambda: self.scene.calls
                             and self.scene.calls[-1][:2] == (40., 15.)
                             and view.pose == (10., 5.)
                             and '场景渲染失败' not in view.notice, 2.))
        self.assertTrue(window.running)
        self.assertFalse(call.stop.is_set())
        self.assertEqual(len(self.flight.calls), 1)
        window.center_btn.invoke()
        self.assertEqual(call.commands.get_nowait(), 'center')
        view.close()
        self.assertTrue(pump(self.root, lambda: window.headview_window is None, 1.))
        self.assertTrue(window.running)
        self.assertEqual(len(self.flight.calls), 1)
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running, 3.))


if __name__ == '__main__':
    unittest.main()

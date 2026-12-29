import gc
import json
import sys
import threading
import time
import tkinter as tk
import types
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cockpit
import presets
import wizard
from smoothing import DEFAULT_TUNING, Tuning


def device(device_id, label=None):
    return SimpleNamespace(id=device_id, label=label or device_id)


def pump(root, predicate=None, timeout=3.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            root.update()
        except tk.TclError:
            break
        if predicate is not None and predicate():
            return True
        time.sleep(.01)
    return predicate() if predicate is not None else True


def texts(widget):
    found = []
    for child in widget.winfo_children():
        if 'text' in child.keys():
            try:
                value = child.cget('text')
            except tk.TclError:
                value = ''
            if value:
                found.append(str(value))
        found.extend(texts(child))
    return found


def child_with_text(widget, text):
    for child in widget.winfo_children():
        if child.winfo_class() in ('Button', 'Label') and child.cget('text') == text:
            return child
        found = child_with_text(child, text)
        if found is not None:
            return found
    return None


def profile(min_cutoff=.5, beta=.12, gate=.9, fps=60.):
    return presets.Profile(Tuning(min_cutoff=min_cutoff, beta=beta, gate=gate), fps)


def report(profile=None, summary=None):
    if summary is None:
        summary = ('建议个人预设（默认 → 个人） · 60.0 FPS\n'
                   '静止波动 0.42° → 0.31°   急停波动 0.61° → 0.48°\n'
                   '运动起伏 0.35° → 0.28°   相对滞后 71.00 ms → 63.00 ms\n'
                   '斜向幅度保留 82% → 91%')
    return SimpleNamespace(profile=profile, summary=summary)


class FakeCalibration:
    def __init__(self, mode='report', result=None, error=None):
        self.mode = mode
        self.result = result
        self.error = error or RuntimeError('未检测到人脸，请改善照明。')
        self.calls = []
        self.threads = []
        self.started = Event()
        self.cancelled = Event()
        self.release = Event()
        self.release2 = Event()
        self.retried = Event()
        self.analyzing = Event()
        self.retry = None
        self.redo_count = 0

    def __call__(self, camera_id, cancel, progress, *, retry=None):
        self.calls.append(camera_id)
        self.retry = retry
        self.threads.append((threading.get_ident(), threading.current_thread().name))
        self.started.set()
        progress('正视屏幕，保持静止\n保持不动，准备好后自动进入下一步  ·  跟踪置信度 92%', .2)
        if self.mode in ('cancel', 'close'):
            if not cancel.wait(3.):
                raise AssertionError('cancel was not requested')
            self.cancelled.set()
            if self.mode == 'close':
                self.release.wait(3.)
            return None
        if self.mode == 'redo':
            steps = (
                ('慢慢向左转，再向右转，回到正中\n动作完成后自动进入下一步  ·  跟踪置信度 95%', .45),
                ('斜向微调，沿斜线小幅往返\n动作完成后自动进入下一步  ·  跟踪置信度 96%', .6),
            )
            for cue, fraction in steps:
                deadline = time.monotonic() + 3.
                while not retry.wait(.01):
                    if cancel.is_set():
                        self.cancelled.set()
                        return None
                    if time.monotonic() > deadline:
                        raise AssertionError('redo was not requested')
                retry.clear()
                self.redo_count += 1
                self.retried.set()
                progress(cue, fraction)
            return self.result
        if self.mode == 'analysis':
            if not self.release.wait(3.):
                raise AssertionError('release was not requested')
            progress('采集完成，摄像头已释放\n正在比较预设 1 / 7', .8)
            self.analyzing.set()
            if not self.release2.wait(3.):
                raise AssertionError('analysis was not released')
            return self.result
        if self.mode == 'hold':
            while not self.release.wait(.01):
                if cancel.is_set():
                    self.cancelled.set()
                    return None
            progress('慢慢向左转，再向右转，回到正中\n动作完成后自动进入下一步  ·  跟踪置信度 95%', .5)
            return self.result
        if self.mode == 'error':
            raise self.error
        return self.result


class FakeKeys:
    failed = []

    def __init__(self, commands):
        self.commands = commands

    def close(self):
        pass


class FakeFlight:
    def __init__(self):
        self.calls = []
        self.entered = Event()
        self.hold = False

    def __call__(self, ui, commands, stop, preview, **kwargs):
        self.calls.append(kwargs)
        self.entered.set()
        if self.hold:
            stop.wait(3.)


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


class StorageTests(unittest.TestCase):
    def test_save_preferences_uses_atomic_json_next_to_personal_store(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / 'FoxSight' / 'flight-settings.json'
            cfg = {'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro', 'camera_id': 'usb:1'}
            with patch.object(cockpit, 'PREFS', prefs):
                self.assertEqual(cockpit.personal_path(),
                                 prefs.with_name('personal-presets.json'))
                with patch.object(cockpit, 'atomic_json', wraps=presets.atomic_json) as atomic:
                    cockpit.save_preferences(cfg)
            self.assertEqual(atomic.call_count, 1)
            self.assertEqual(json.loads(prefs.read_text(encoding='utf8')), cfg)
            self.assertNotIn('tuning', cfg)

    def test_export_target_enforces_suffix_and_blocks_internal_files(self):
        with TemporaryDirectory() as folder:
            prefs = Path(folder) / 'flight-settings.json'
            internal = prefs.with_name('personal-presets.json')
            self.assertEqual(wizard.export_target(Path(folder) / '夜间戴眼镜', prefs),
                             Path(folder) / '夜间戴眼镜.foxsight.json')
            self.assertEqual(wizard.export_target(Path(folder) / 'a.FOXSIGHT.JSON', prefs),
                             Path(folder) / 'a.FOXSIGHT.JSON')
            for blocked in (prefs, internal):
                with self.assertRaises(ValueError):
                    wizard.export_target(blocked, prefs)
            with self.assertRaises(ValueError):
                wizard.export_target(Path(folder), prefs)
        self.assertEqual(wizard.CURRENT_EXPORT_NAME, 'FoxSight-个人预设.foxsight.json')
        self.assertEqual(wizard.RESULT_EXPORT_NAME, 'FoxSight-校准.foxsight.json')


class CockpitPresetTests(TkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefs = Path(self.tmp.name) / 'FoxSight' / 'flight-settings.json'
        self.prefs.parent.mkdir(parents=True, exist_ok=True)
        self.write_cfg()
        self.flight = FakeFlight()
        self.windows = []
        fake_cameras = SimpleNamespace(
            devices=lambda: [device('ps3eye', 'PS3 Eye · WinUSB / opentrack'),
                             device('usb:1', 'USB Camera · DirectShow #1')],
            open_camera=lambda *a, **k: (_ for _ in ()).throw(AssertionError('must not open')))
        for patcher in (
                patch.dict(sys.modules, {'cameras': fake_cameras}),
                patch.object(cockpit, 'PREFS', self.prefs),
                patch.object(cockpit, 'Hotkeys', FakeKeys),
                patch.object(cockpit, 'fly', self.flight)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        for window in self.windows:
            if getattr(window, 'running', False) and getattr(window, 'cancel', None) is not None:
                window.cancel.set()
        super().tearDown()

    @property
    def personal(self):
        return self.prefs.with_name('personal-presets.json')

    def write_cfg(self, **overrides):
        cfg = dict(port=4242, signs=[-1, 1, 1], name='one_euro', camera_id='usb:1')
        cfg.update(overrides)
        self.prefs.write_text(json.dumps(cfg), encoding='utf8')
        return cfg

    def cockpit(self):
        window = cockpit.Cockpit(self.root)
        self.windows.append(window)
        return window

    def start_and_wait(self, window):
        self.flight.entered.clear()
        before = len(self.flight.calls)
        window.start()
        self.assertTrue(self.flight.entered.wait(2.))
        if not self.flight.hold:
            self.assertTrue(pump(self.root, lambda: not window.running))
        return self.flight.calls[before]

    def test_status_follows_selected_camera_and_restart(self):
        personal = profile()
        presets.save_device(self.personal, 'usb:1', personal, True)
        presets.save_device(self.personal, 'ps3eye', profile(.6, .11, 1.), False)
        window = self.cockpit()
        self.assertEqual(window.picker.selected, 'usb:1')
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已启用')
        self.assertEqual(window.preset_detail.cget('text'), wizard.tuning_line(personal))
        window.picker.set_selected('ps3eye', notify=True)
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已保存 · 未启用')
        window.picker.set_selected('usb:1', notify=True)
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已启用')
        self.dispose_root()
        self.root = tk.Tk()
        self.root.withdraw()
        restarted = self.cockpit()
        self.assertEqual(restarted.preset_state.cget('text'), '个人预设：已启用')
        self.assertEqual(restarted.preset_detail.cget('text'), wizard.tuning_line(personal))

    def test_status_does_not_claim_one_euro_when_other_filter_selected(self):
        presets.save_device(self.personal, 'usb:1', profile(), True)
        self.write_cfg(name='kalman')
        window = self.cockpit()
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已保存 · 仅 One Euro')
        self.assertIn('卡尔曼', window.preset_detail.cget('text'))
        self.assertIn('切到 One Euro 后生效', window.preset_detail.cget('text'))
        self.assertNotIn('使用原版', window.preset_detail.cget('text'))
        self.assertNotIn('已启用', window.preset_state.cget('text'))

    def test_start_passes_personal_or_default_tuning_without_writing_it_to_cfg(self):
        personal = profile(.65, .13, 1.1)
        presets.save_device(self.personal, 'usb:1', personal, True)
        window = self.cockpit()
        kwargs = self.start_and_wait(window)
        self.assertEqual(kwargs['tuning'], personal.tuning)
        self.assertEqual(kwargs['camera_id'], 'usb:1')
        saved = json.loads(self.prefs.read_text(encoding='utf8'))
        self.assertNotIn('tuning', saved)
        self.assertEqual(saved['camera_id'], 'usb:1')

        presets.save_device(self.personal, 'usb:1', personal, False)
        window2 = self.cockpit()
        kwargs = self.start_and_wait(window2)
        self.assertIs(kwargs['tuning'], DEFAULT_TUNING)

    def test_old_config_without_camera_id_keeps_ps3eye_and_uses_saved_preset(self):
        self.prefs.write_text(json.dumps({'port': 4300, 'signs': [1, -1, 1], 'name': 'one_euro'}),
                              encoding='utf8')
        personal = profile(.48, .1, 1.05)
        presets.save_device(self.personal, 'ps3eye', personal, True)
        window = self.cockpit()
        self.assertEqual(window.picker.selected, 'ps3eye')
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已启用')
        kwargs = self.start_and_wait(window)
        self.assertEqual(kwargs['tuning'], personal.tuning)
        self.assertEqual(kwargs['camera_id'], 'ps3eye')
        self.assertEqual(kwargs['port'], 4300)

    def test_restore_default_while_flying_switches_immediately_and_keeps_copy(self):
        personal = profile()
        presets.save_device(self.personal, 'usb:1', personal, True)
        self.write_cfg(name='kalman')
        window = self.cockpit()
        self.flight.hold = True
        window.start()
        self.assertTrue(self.flight.entered.wait(2.))
        self.assertTrue(window.running)
        window.restore_default()
        self.assertIs(window.commands.get_nowait(), DEFAULT_TUNING)
        self.assertTrue(window.commands.empty())
        self.assertEqual(window.name.get(), cockpit.FILTER_LABELS['one_euro'])
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已保存 · 未启用')
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, personal)
        self.assertFalse(enabled)
        cfg = json.loads(self.prefs.read_text(encoding='utf8'))
        self.assertEqual(cfg, {'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro',
                               'camera_id': 'usb:1'})
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running))
        self.flight.hold = False
        kwargs = self.start_and_wait(window)
        self.assertIs(kwargs['tuning'], DEFAULT_TUNING)

    def test_restore_write_failure_still_switches_for_this_session_only(self):
        personal = profile()
        presets.save_device(self.personal, 'usb:1', personal, True)
        self.write_cfg(name='kalman')
        window = self.cockpit()
        self.flight.hold = True
        window.start()
        self.assertTrue(self.flight.entered.wait(2.))
        with patch.object(cockpit, 'save_device', side_effect=OSError('磁盘只读')):
            window.restore_default()
        self.assertIs(window.commands.get_nowait(), DEFAULT_TUNING)
        self.assertEqual(window.name.get(), cockpit.FILTER_LABELS['one_euro'])
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已保存 · 本次停用')
        self.assertIn('仅本次有效', window.preset_detail.cget('text'))
        self.assertIn('仅本次有效', window.note.cget('text'))
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, personal)
        self.assertTrue(enabled)
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running))
        self.flight.hold = False
        kwargs = self.start_and_wait(window)
        self.assertIs(kwargs['tuning'], DEFAULT_TUNING)
        # A new session reads disk again, as documented in the note.
        self.dispose_root()
        self.root = tk.Tk()
        self.root.withdraw()
        restarted = self.cockpit()
        self.assertEqual(restarted.preset_state.cget('text'), '个人预设：已启用')

    def test_wizard_apply_clears_temporary_disable_marker(self):
        personal = profile()
        presets.save_device(self.personal, 'usb:1', personal, True)
        window = self.cockpit()
        with patch.object(cockpit, 'save_device', side_effect=OSError('磁盘只读')):
            window.restore_default()
        self.assertIn('usb:1', window.temporary_disabled)
        fake = FakeCalibration('report', result=report(profile(.55, .12, .95)))
        with patch.object(wizard.calibration, 'run', fake):
            presets_window = window.open_presets()
            presets_window.show_prepare()
            presets_window.start_capture_btn.invoke()
            self.assertTrue(pump(self.root, lambda: presets_window.page == 'result'))
            presets_window.apply_btn.invoke()
            self.assertEqual(presets_window.page, 'overview')
        self.assertNotIn('usb:1', window.temporary_disabled)
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已启用')
        presets_window.close()

    def test_wizard_re_enable_syncs_one_euro_dropdown(self):
        personal = profile()
        presets.save_device(self.personal, 'usb:1', personal, False)
        self.write_cfg(name='kalman')
        window = self.cockpit()
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已保存 · 未启用')
        fake = FakeCalibration('report', result=report(personal))
        with patch.object(wizard.calibration, 'run', fake):
            presets_window = window.open_presets()
            enable = child_with_text(presets_window, '重新启用')
            self.assertIsInstance(enable, tk.Button)
            enable.invoke()
            self.assertEqual(presets_window.page, 'overview')
            self.assertEqual(presets_window.status_label.cget('text'), '已启用个人预设')
            presets_window.close()
        self.assertEqual(window.name.get(), cockpit.FILTER_LABELS['one_euro'])
        self.assertEqual(window.preset_state.cget('text'), '个人预设：已启用')
        cfg = json.loads(self.prefs.read_text(encoding='utf8'))
        self.assertEqual(cfg, {'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro',
                               'camera_id': 'usb:1'})
        kwargs = self.start_and_wait(window)
        self.assertEqual(kwargs['tuning'], personal.tuning)

    def test_open_wizard_reserves_selected_device_and_blocks_flight(self):
        window = self.cockpit()
        presets_window = window.open_presets()
        self.assertIsInstance(presets_window, wizard.PresetWindow)
        self.assertTrue(window.wizard_active)
        self.assertIs(window.preset_window, presets_window)
        # Unlike the passive cockpit, the wizard owns the selected camera's profile.
        self.assertEqual(str(window.picker.combo['state']), 'disabled')
        self.assertEqual(str(window.start_btn['state']), 'disabled')
        window.start()
        self.assertFalse(window.running)
        self.assertEqual(self.flight.calls, [])
        presets_window.close()
        self.assertFalse(window.wizard_active)
        self.assertIsNone(window.preset_window)
        self.assertEqual(str(window.start_btn['state']), 'normal')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_closing_wizard_during_capture_waits_for_worker_exit(self):
        window = self.cockpit()
        fake = FakeCalibration('close')
        with patch.object(wizard.calibration, 'run', fake):
            presets_window = window.open_presets()
            presets_window.show_prepare()
            presets_window.start_capture_btn.invoke()
            self.assertTrue(fake.started.wait(2.))
            self.assertTrue(pump(self.root, lambda: presets_window.page == 'progress'
                                 and presets_window.action_label.cget('text') == '正视屏幕，保持静止'))
            presets_window.close()
            self.assertTrue(fake.cancelled.wait(2.))
            pump(self.root, lambda: False, timeout=.15)
            self.assertFalse(presets_window.closed)
            self.assertTrue(window.wizard_active)
            self.assertIs(window.preset_window, presets_window)
            self.assertEqual(self.flight.calls, [])
            fake.release.set()
            self.assertTrue(pump(self.root, lambda: presets_window.closed))
            self.assertFalse(presets_window.worker.is_alive())
            self.assertFalse(window.wizard_active)
            self.assertEqual(str(window.start_btn['state']), 'normal')
            self.assertIsNone(window.preset_window)

    def test_camera_can_be_switched_while_flying(self):
        window = self.cockpit()
        self.flight.hold = True
        window.start()
        self.assertTrue(self.flight.entered.wait(2.))
        self.assertTrue(window.running)
        self.assertNotEqual(str(window.picker.combo['state']), 'disabled')
        window.picker.set_selected('ps3eye', notify=True)
        self.assertEqual(window.picker.selected, 'ps3eye')
        self.assertEqual(window.config()['camera_id'], 'ps3eye')
        cfg = json.loads(self.prefs.read_text(encoding='utf8'))
        self.assertEqual(cfg['camera_id'], 'ps3eye')
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running))
        self.flight.hold = False

    def test_main_window_and_right_panel_are_not_clipped(self):
        presets.save_device(self.personal, 'usb:1', profile(.75, .14, 1.25), True)
        self.root.deiconify()
        window = self.cockpit()
        self.root.update_idletasks()
        self.root.update()
        right = window.combo.master
        self.assertEqual(right.winfo_height(), max(c.winfo_y() + c.winfo_height()
                                                   for c in right.winfo_children()))
        left = window.screen.master
        body = left.master
        self.assertGreaterEqual(body.winfo_height(), left.winfo_height())
        for child in self.root.winfo_children():
            if child.winfo_class() != 'Toplevel':
                self.assertLessEqual(child.winfo_x() + child.winfo_width(), self.root.winfo_width())
                self.assertLessEqual(child.winfo_y() + child.winfo_height(), self.root.winfo_height())
        self.root.withdraw()


class WizardTests(TkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefs = Path(self.tmp.name) / 'FoxSight' / 'flight-settings.json'
        self.prefs.parent.mkdir(parents=True, exist_ok=True)
        self.changes = []
        self.closed = []
        self.windows = []
        self.fakes = []

    def tearDown(self):
        for fake in self.fakes:
            fake.release.set()
            fake.release2.set()
        for window in self.windows:
            if not window.closed and window.capturing:
                window.close()
        for window in self.windows:
            if window.worker is not None and window.worker.is_alive():
                window.worker.join(timeout=2.)
            if not window.closed:
                window._destroy()
        super().tearDown()

    @property
    def personal(self):
        return self.prefs.with_name('personal-presets.json')

    def window(self, fake=None, camera_id='usb:1', label='USB Camera · DirectShow #1'):
        fake = fake or FakeCalibration('report', result=report())
        self.fakes.append(fake)
        window = self.make_window(fake, camera_id=camera_id, label=label)
        return window, fake

    def make_window(self, run_calibration, camera_id='usb:1',
                    label='USB Camera · DirectShow #1'):
        window = wizard.PresetWindow(
            self.root, camera_id=camera_id, camera_label=label, prefs=self.prefs,
            on_change=lambda: self.changes.append(1), on_close=lambda: self.closed.append(1),
            run_calibration=run_calibration)
        self.windows.append(window)
        return window

    def open_result(self, result_report, fake=None):
        fake = fake or FakeCalibration('report', result=result_report)
        window, fake = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        return window, fake

    def test_prepare_shows_camera_and_instructions_until_start_clicked(self):
        window, fake = self.window(FakeCalibration('report', result=report()))
        self.assertEqual(window.page, 'overview')
        self.assertEqual(window.status_label.cget('text'), '尚未保存个人预设')
        self.assertEqual(str(window.export_btn['state']), 'disabled')
        self.assertEqual(str(window.restore_btn['state']), 'disabled')
        self.assertNotIn('秒', window.start_btn.cget('text'))
        window.start_btn.invoke()
        self.assertEqual(window.page, 'prepare')
        content = '\n'.join(texts(window))
        self.assertIn('USB Camera · DirectShow #1', content)
        self.assertIn('开始采集', content)
        self.assertIn('正对屏幕', content)
        self.assertIn('不录像', content)
        self.assertIn('自动进入下一步', content)
        self.assertIn('重做当前动作', content)
        self.assertNotIn('秒', content)
        self.assertEqual(fake.calls, [])
        window.start_capture_btn.invoke()
        self.assertTrue(fake.started.wait(2.))
        self.assertEqual(fake.calls, ['usb:1'])
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))

    def test_progress_is_updated_on_main_thread_from_queue(self):
        result = report(profile())
        fake = FakeCalibration('hold', result=result)
        window, _ = self.window(fake)
        window.start_btn.invoke()
        window.start_capture_btn.invoke()
        self.assertTrue(fake.started.wait(2.))
        self.assertEqual(window.action_label.cget('text'), '准备打开摄像头…')
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text') == '正视屏幕，保持静止'))
        self.assertIn('自动进入下一步', window.detail_label.cget('text'))
        self.assertNotIn('秒', window.detail_label.cget('text'))
        self.assertIn('跟踪置信度 92%', window.detail_label.cget('text'))
        self.assertAlmostEqual(float(window.progress_bar['value']), 20.)
        self.assertEqual(window.percent_label.cget('text'), '20%')
        self.assertEqual(str(window.redo_btn['state']), 'normal')
        thread_id, thread_name = fake.threads[0]
        self.assertNotEqual(thread_id, threading.get_ident())
        self.assertEqual(thread_name, 'calibration-wizard')
        self.assertEqual(window.page, 'progress')
        fake.release.set()
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        self.assertNotIn('秒', '\n'.join(texts(window)))
        self.assertIsNone(child_with_text(window, '重做当前动作'))
        self.assertFalse(window.redo_current())

    def test_redo_current_action_sets_retry_event_consumed_by_capture_thread(self):
        target = profile()
        fake = FakeCalibration('redo', result=report(target))
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(fake.started.wait(2.))
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text') == '正视屏幕，保持静止'))
        self.assertIsNotNone(window.retry_event)
        self.assertIs(window.retry_event, fake.retry)
        self.assertFalse(fake.retry.is_set())
        redo = child_with_text(window, '重做当前动作')
        self.assertIsInstance(redo, tk.Button)
        self.assertEqual(str(redo['state']), 'normal')
        redo.invoke()
        self.assertTrue(fake.retried.wait(2.))
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text')
                             == '慢慢向左转，再向右转，回到正中'))
        self.assertFalse(fake.retry.is_set())
        self.assertEqual(fake.redo_count, 1)
        self.assertEqual(window.percent_label.cget('text'), '45%')
        self.assertEqual(str(window.redo_btn['state']), 'normal')
        self.assertTrue(window.redo_current())
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        self.assertEqual(fake.redo_count, 2)
        self.assertIsNone(window.retry_event)

    def test_redo_disabled_during_cancel_and_analysis(self):
        fake = FakeCalibration('analysis', result=report(profile()))
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(fake.started.wait(2.))
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text') == '正视屏幕，保持静止'))
        self.assertEqual(str(window.redo_btn['state']), 'normal')
        fake.release.set()
        self.assertTrue(fake.analyzing.wait(2.))
        self.assertTrue(pump(self.root, lambda: window.redo_btn['state'] == 'disabled'))
        self.assertEqual(window.action_label.cget('text'), '采集完成，摄像头已释放')
        self.assertEqual(window.percent_label.cget('text'), '80%')
        self.assertFalse(window.redo_current())
        self.assertFalse(fake.retry.is_set())
        fake.release2.set()
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        self.assertFalse(window.redo_current())

        fake2 = FakeCalibration('cancel')
        window2, _ = self.window(fake2)
        window2.show_prepare()
        window2.start_capture_btn.invoke()
        self.assertTrue(fake2.started.wait(2.))
        self.assertTrue(pump(self.root, lambda: window2.action_label.cget('text') == '正视屏幕，保持静止'))
        self.assertEqual(str(window2.redo_btn['state']), 'normal')
        window2.cancel_btn.invoke()
        self.assertTrue(fake2.cancelled.wait(2.))
        self.assertEqual(str(window2.redo_btn['state']), 'disabled')
        self.assertFalse(window2.redo_current())
        self.assertFalse(fake2.retry.is_set())
        self.assertTrue(pump(self.root, lambda: window2.page == 'overview'))

    def test_legacy_three_argument_calibration_remains_compatible(self):
        target = profile(.54, .118, .97)
        calls = []

        def legacy(camera_id, cancel, progress):
            calls.append(camera_id)
            progress('正视屏幕，保持静止\n准备好后自动进入下一步', .2)
            return report(target)

        window = self.make_window(legacy)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        self.assertEqual(calls, ['usb:1'])
        self.assertEqual(window.summary_label.cget('text'), report(target).summary)
        window.apply_btn.invoke()
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, target)
        self.assertTrue(enabled)

    def test_apply_saves_copy_only_after_explicit_click(self):
        target = profile(.5, .12, .9)
        window, _ = self.open_result(report(target))
        self.assertEqual(window.summary_label.cget('text'), report(target).summary)
        self.assertIn('建议：保存并启用个人预设', texts(window))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertEqual(self.changes, [])
        window.apply_btn.invoke()
        self.assertEqual(window.page, 'overview')
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, target)
        self.assertIsNot(saved, target)
        self.assertTrue(enabled)
        self.assertEqual(len(self.changes), 1)
        self.assertIn('已应用', window.message_label.cget('text'))
        window.close()
        restarted, _ = self.window(FakeCalibration('report', result=report()))
        self.assertEqual(restarted.status_label.cget('text'), '已启用个人预设')

    def test_keep_current_and_retry_do_not_change_saved_preset(self):
        target = profile()
        window, fake = self.open_result(report(target))
        window.keep_btn.invoke()
        self.assertEqual(window.page, 'overview')
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertEqual(self.changes, [])
        self.assertIn('已保留当前设置', window.message_label.cget('text'))
        self.assertEqual(len(fake.calls), 1)

    def test_retry_requires_explicit_start_again(self):
        target = profile()
        window, fake = self.open_result(report(target))
        window.retry_btn.invoke()
        self.assertEqual(window.page, 'prepare')
        self.assertEqual(len(fake.calls), 1)
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.page == 'result'))
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls, ['usb:1', 'usb:1'])

    def test_restore_default_from_result_keeps_old_copy_and_does_not_apply_new(self):
        old = profile(.6, .11, 1., 30.)
        presets.save_device(self.personal, 'usb:1', old, True)
        window, _ = self.open_result(report(profile()))
        window.restore_result_btn.invoke()
        self.assertEqual(window.page, 'overview')
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, old)
        self.assertFalse(enabled)
        self.assertEqual(len(self.changes), 1)
        self.assertEqual(window.status_label.cget('text'), '已保存个人预设，当前未启用')
        self.assertIsInstance(child_with_text(window, '重新启用'), tk.Button)
        self.assertEqual(str(window.restore_btn['state']), 'disabled')

    def test_re_enable_button_restores_saved_profile_and_reports_errors(self):
        saved = profile(.58, .115, .95)
        presets.save_device(self.personal, 'usb:1', saved, False)
        window, _ = self.window()
        self.assertEqual(window.status_label.cget('text'), '已保存个人预设，当前未启用')
        enable = child_with_text(window, '重新启用')
        self.assertIsInstance(enable, tk.Button)
        self.assertEqual(str(window.restore_btn['state']), 'disabled')
        with patch.object(wizard.presets, 'save_device', side_effect=OSError('磁盘已满')):
            enable.invoke()
        saved_now, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved_now, saved)
        self.assertFalse(enabled)
        self.assertEqual(self.changes, [])
        self.assertIn('重新启用失败', window.message_label.cget('text'))
        child_with_text(window, '重新启用').invoke()
        saved_now, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved_now, saved)
        self.assertTrue(enabled)
        self.assertEqual(len(self.changes), 1)
        self.assertEqual(window.status_label.cget('text'), '已启用个人预设')

    def test_apply_failure_keeps_existing_profile_and_result_page(self):
        old = profile(.6, .11, 1.)
        presets.save_device(self.personal, 'usb:1', old, True)
        window, _ = self.open_result(report(profile()))
        with patch.object(wizard.presets, 'save_device', side_effect=OSError('磁盘已满')):
            window.apply_btn.invoke()
        self.assertEqual(window.page, 'result')
        self.assertIn('应用失败', window.result_message.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (old, True))
        self.assertEqual(self.changes, [])

    def test_default_recommendation_disables_apply_and_export(self):
        window, _ = self.open_result(report(None, '改善不明显，建议保留默认预设 · 60.0 FPS\n'
                                                  '静止波动 0.42°   急停波动 0.61°'))
        self.assertEqual(str(window.apply_btn['state']), 'disabled')
        self.assertEqual(str(window.export_result_btn['state']), 'disabled')
        self.assertEqual(str(window.restore_result_btn['state']), 'normal')
        self.assertIn('建议：保留原版 One Euro', texts(window))
        self.assertIn('改善不明显', window.summary_label.cget('text'))
        self.assertFalse(window.apply_result())
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))

    def test_calibration_error_shows_reason_and_keeps_settings(self):
        old = profile()
        presets.save_device(self.personal, 'usb:1', old, True)
        fake = FakeCalibration('error', error=RuntimeError('未检测到人脸，请改善照明。'))
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.page == 'error'))
        self.assertIn('未检测到人脸', window.error_label.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (old, True))
        self.assertEqual(self.changes, [])
        window.retry_btn.invoke()
        self.assertEqual(window.page, 'prepare')
        self.assertEqual(len(fake.calls), 1)

    def test_quality_failure_keeps_existing_preset_and_restore_default_remains(self):
        old = profile()
        presets.save_device(self.personal, 'usb:1', old, True)
        fake = FakeCalibration('error', error=RuntimeError(
            '慢转幅度不足。请分别向左右转动约 10°，再回正。'))
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.page == 'error'))
        self.assertIn('慢转幅度不足', window.error_label.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (old, True))
        self.assertEqual(self.changes, [])
        window.error_back_btn.invoke()
        self.assertEqual(window.page, 'overview')
        self.assertEqual(window.status_label.cget('text'), '已启用个人预设')
        self.assertEqual(str(window.restore_btn['state']), 'normal')
        window.restore_btn.invoke()
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, old)
        self.assertFalse(enabled)
        self.assertEqual(len(self.changes), 1)
        self.assertIn('已恢复默认', window.message_label.cget('text'))

    def test_cancel_capture_returns_to_overview_without_changes(self):
        fake = FakeCalibration('cancel')
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text') == '正视屏幕，保持静止'))
        window.cancel_btn.invoke()
        self.assertTrue(fake.cancelled.wait(2.))
        self.assertEqual(str(window.redo_btn['state']), 'disabled')
        self.assertFalse(window.redo_current())
        self.assertFalse(fake.retry.is_set())
        self.assertTrue(pump(self.root, lambda: window.page == 'overview'))
        self.assertIn('已取消校准', window.message_label.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertFalse(window.capturing)
        self.assertFalse(window.closed)
        self.assertEqual(self.changes, [])

    def test_close_during_capture_cancels_and_waits_for_worker_exit(self):
        fake = FakeCalibration('close')
        window, _ = self.window(fake)
        window.show_prepare()
        window.start_capture_btn.invoke()
        self.assertTrue(pump(self.root, lambda: window.action_label.cget('text') == '正视屏幕，保持静止'))
        window.close()
        self.assertTrue(fake.cancelled.wait(2.))
        self.assertFalse(window.closed)
        self.assertEqual(self.closed, [])
        self.assertEqual(window.page, 'progress')
        self.assertIn('正在取消', window.action_label.cget('text'))
        self.assertIn('关闭窗口', window.detail_label.cget('text'))
        self.assertEqual(str(window.redo_btn['state']), 'disabled')
        self.assertFalse(window.redo_current())
        self.assertFalse(fake.retry.is_set())
        fake.release.set()
        self.assertTrue(pump(self.root, lambda: window.closed))
        self.assertEqual(self.closed, [1])
        self.assertFalse(window.worker.is_alive())
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))

    def test_loading_previews_before_apply_and_cancel_changes_nothing(self):
        target = profile(.52, .115, .93, 59.94)
        path = Path(self.tmp.name) / '存档 目录' / '夜间戴眼镜.foxsight.json'
        presets.save_profile(path, target)
        window, _ = self.window()
        with patch.object(wizard.filedialog, 'askopenfilename', return_value=str(path)):
            window.load_btn.invoke()
        self.assertEqual(window.page, 'preview')
        content = '\n'.join(texts(window))
        self.assertIn('夜间戴眼镜.foxsight.json', content)
        self.assertIn('最低截止 0.52', content)
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        window.preview_cancel_btn.invoke()
        self.assertEqual(window.page, 'overview')
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertEqual(self.changes, [])
        with patch.object(wizard.filedialog, 'askopenfilename', return_value=str(path)):
            window.load_btn.invoke()
        window.preview_apply_btn.invoke()
        self.assertEqual(window.page, 'overview')
        saved, enabled = presets.load_device(self.personal, 'usb:1')
        self.assertEqual(saved, target)
        self.assertTrue(enabled)
        self.assertEqual(len(self.changes), 1)

    def test_invalid_or_cancelled_load_keeps_current_settings(self):
        bad = Path(self.tmp.name) / '坏文件.foxsight.json'
        bad.write_text('{broken', encoding='utf8')
        window, _ = self.window()
        with patch.object(wizard.filedialog, 'askopenfilename', return_value=str(bad)), \
                patch.object(wizard.messagebox, 'showerror') as error:
            window.load_btn.invoke()
        error.assert_called_once()
        self.assertEqual(window.page, 'overview')
        self.assertIn('加载失败', window.message_label.cget('text'))
        with patch.object(wizard.filedialog, 'askopenfilename', return_value=''):
            window.load_btn.invoke()
        self.assertEqual(window.page, 'overview')
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertEqual(self.changes, [])

    def test_export_current_uses_chinese_path_and_no_device_name(self):
        saved = profile(.56, .112, .96, 30.)
        presets.save_device(self.personal, 'usb:1', saved, False)
        window, _ = self.window()
        target = Path(self.tmp.name) / '导出 目录' / '夜间戴眼镜.foxsight.json'
        with patch.object(wizard.filedialog, 'asksaveasfilename',
                          return_value=str(target)) as dialog:
            window.export_btn.invoke()
        self.assertTrue(target.exists())
        self.assertEqual(presets.load_profile(target), saved)
        self.assertEqual(dialog.call_args.kwargs['initialfile'], 'FoxSight-个人预设.foxsight.json')
        self.assertEqual(dialog.call_args.kwargs['defaultextension'], '.foxsight.json')
        self.assertIn('已导出', window.message_label.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (saved, False))
        self.assertEqual(self.changes, [])

    def test_export_result_writes_new_profile_without_applying(self):
        target = profile(.5, .12, .9)
        window, _ = self.open_result(report(target))
        path = Path(self.tmp.name) / '新结果'
        with patch.object(wizard.filedialog, 'asksaveasfilename',
                          return_value=str(path)) as dialog:
            window.export_result_btn.invoke()
        expected = path.with_name('新结果.foxsight.json')
        self.assertTrue(expected.exists())
        self.assertEqual(presets.load_profile(expected), target)
        self.assertEqual(dialog.call_args.kwargs['initialfile'], 'FoxSight-校准.foxsight.json')
        self.assertEqual(window.page, 'result')
        self.assertIn('已导出', window.result_message.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (None, False))
        self.assertEqual(self.changes, [])

    def test_export_overwrite_needs_confirmation_and_guards_internal_files(self):
        saved = profile(.56, .112, .96)
        presets.save_device(self.personal, 'usb:1', saved, True)
        window, _ = self.window()
        target = Path(self.tmp.name) / '已有.foxsight.json'
        presets.save_profile(target, profile(.6, .11, 1.))
        original = target.read_text(encoding='utf8')
        with patch.object(wizard.filedialog, 'asksaveasfilename', return_value=str(target)), \
                patch.object(wizard.messagebox, 'askyesno', return_value=False) as ask:
            window.export_btn.invoke()
        ask.assert_called_once()
        self.assertEqual(target.read_text(encoding='utf8'), original)
        self.assertIn('已取消覆盖', window.message_label.cget('text'))
        with patch.object(wizard.filedialog, 'asksaveasfilename', return_value=str(target)), \
                patch.object(wizard.messagebox, 'askyesno', return_value=True) as ask:
            window.export_btn.invoke()
        ask.assert_called_once()
        self.assertEqual(presets.load_profile(target), saved)
        internal_before = self.personal.read_text(encoding='utf8')
        with patch.object(wizard.filedialog, 'asksaveasfilename',
                          return_value=str(self.personal)), \
                patch.object(wizard.messagebox, 'showerror') as error, \
                patch.object(wizard.messagebox, 'askyesno') as ask:
            window.export_btn.invoke()
        error.assert_called_once()
        ask.assert_not_called()
        self.assertEqual(self.personal.read_text(encoding='utf8'), internal_before)
        self.assertIn('导出失败', window.message_label.cget('text'))

    def test_export_write_failure_keeps_existing_file(self):
        saved = profile()
        presets.save_device(self.personal, 'usb:1', saved, True)
        window, _ = self.window()
        target = Path(self.tmp.name) / '保留.foxsight.json'
        original = '{"old": true}'
        target.write_text(original, encoding='utf8')
        with patch.object(wizard.filedialog, 'asksaveasfilename', return_value=str(target)), \
                patch.object(wizard.messagebox, 'askyesno', return_value=True), \
                patch.object(wizard.presets, 'save_profile', side_effect=OSError('磁盘已满')), \
                patch.object(wizard.messagebox, 'showerror') as error:
            window.export_btn.invoke()
        error.assert_called_once()
        self.assertEqual(target.read_text(encoding='utf8'), original)
        self.assertIn('导出失败', window.message_label.cget('text'))
        self.assertEqual(presets.load_device(self.personal, 'usb:1'), (saved, True))

    def test_corrupt_preset_store_reads_as_not_enabled(self):
        self.personal.write_text('{not json', encoding='utf8')
        window, _ = self.window()
        self.assertEqual(window.page, 'overview')
        self.assertEqual(window.status_label.cget('text'), '尚未保存个人预设')
        self.assertEqual(str(window.restore_btn['state']), 'disabled')

    def test_wizard_pages_fit_window_when_visible(self):
        self.root.deiconify()
        self.root.update()
        window, _ = self.window()
        pages = [
            ('overview', lambda: None),
            ('prepare', window.show_prepare),
            ('progress', window.show_progress),
            ('result', lambda: (setattr(window, 'report', report(profile())),
                                window.show_result())),
            ('preview', lambda: (setattr(window, 'preview_profile', profile()),
                                 setattr(window, 'preview_source', '夜间戴眼镜.foxsight.json'),
                                 window.show_preview())),
            ('error', lambda: window.show_error(RuntimeError('未检测到人脸'))),
        ]
        for name, build in pages:
            build()
            self.root.update_idletasks()
            self.root.update()
            left, top = window.winfo_rootx(), window.winfo_rooty()
            right, bottom = left + window.winfo_width(), top + window.winfo_height()
            self.assertGreater(window.winfo_width(), 100, name)
            self.assertGreater(window.winfo_height(), 100, name)

            def check(widget):
                for child in widget.winfo_children():
                    if child.winfo_ismapped():
                        self.assertLessEqual(child.winfo_rootx() + child.winfo_width(),
                                             right + 1, (name, child))
                        self.assertLessEqual(child.winfo_rooty() + child.winfo_height(),
                                             bottom + 1, (name, child))
                    check(child)
            check(window)
        window.close()
        self.root.withdraw()


if __name__ == '__main__':
    unittest.main()

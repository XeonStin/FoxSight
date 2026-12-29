import gc
import json
import sys
import time
import tkinter as tk
import types
import os
import unittest
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import camera_picker
import cockpit
import presets
import recording
from smoothing import Tuning


SNAPSHOT_KEYS = {'running', 'pose', 'state', 'fps', 'output_hz', 'sent_at',
                 'camera_label', 'filter_label', 'paused'}


def pump(root, predicate=None, timeout=2.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            root.update()
        except Exception:
            break
        if predicate is not None and predicate():
            return True
        time.sleep(.01)
    return True if predicate is None else bool(predicate())


class FakeDevices:
    def __init__(self, devices, error=None):
        self.items = list(devices)
        self.error = error
        self.listed = 0
        self.opened = 0

    def devices(self):
        self.listed += 1
        if self.error is not None:
            raise self.error
        return list(self.items)

    def open_camera(self, camera_id='ps3eye'):
        self.opened += 1
        raise AssertionError('device listing must not open a camera')

    def module(self):
        return types.SimpleNamespace(devices=self.devices, open_camera=self.open_camera)


def device(device_id, label=None):
    return SimpleNamespace(id=device_id, label=label or device_id)


class FakeKeys:
    failed = []

    def __init__(self, commands):
        self.commands = commands
        self.failed = []
        self.closed = False

    def close(self):
        self.closed = True


class PickerLogicTests(unittest.TestCase):
    def test_default_prefers_first_ordinary_camera(self):
        devices = [device('ps3eye'), device('usb:1'), device('msmf:2')]
        self.assertEqual(camera_picker.default_camera_id(devices), 'usb:1')
        self.assertEqual(camera_picker.default_camera_id([device('ps3eye')]), 'ps3eye')
        self.assertEqual(camera_picker.default_camera_id([]), 'ps3eye')

    def test_options_keep_missing_selection_without_switching(self):
        devices = [device('ps3eye'), device('usb:1')]
        labels, ids = camera_picker.device_options(devices, 'usb:gone')
        self.assertEqual(ids[0], 'ps3eye')
        self.assertIn('usb:gone', ids)
        self.assertIn('（未连接）', labels[ids.index('usb:gone')])
        labels, ids = camera_picker.device_options([], 'usb:1', {'usb:1': 'USB Camera · DirectShow #1'})
        self.assertEqual(ids, ['usb:1'])
        self.assertEqual(labels, ['USB Camera · DirectShow #1（未连接）'])

    def test_stream_summary_prefers_source_resolution_and_measured_fps(self):
        info = {'width': 640, 'height': 480, 'source_width': 1280, 'source_height': 720, 'fps': 30.0}
        self.assertEqual(camera_picker.stream_summary(info), '1280×720 · 30 FPS')
        self.assertEqual(camera_picker.stream_summary({'fps': 29.97}), '29.97 FPS')
        self.assertEqual(camera_picker.stream_summary({'source_width': 0, 'source_height': 0, 'fps': 0.0}), '')
        self.assertEqual(camera_picker.stream_summary({}), '')
        self.assertEqual(camera_picker.stream_summary(None), '')


@unittest.skipUnless(os.environ.get('FOXSIGHT_GUI_TESTS') == '1', 'requires visible desktop windows')
class TkTestCase(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            self.tk = tk
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # pragma: no cover - only without a display
            self.skipTest(f'Tk unavailable: {exc}')

    def tearDown(self):
        self.root.update_idletasks()
        for callback in self.root.tk.call('after', 'info'):
            self.root.after_cancel(callback)
        self.root.destroy()
        del self.root
        # Collect Tk variable cycles here, not on the next capture worker.
        gc.collect()


class PickerWidgetTests(TkTestCase):
    def picker(self, selected=None, devices=None, on_change=None, devices_fn=None):
        fake = FakeDevices(devices or [device('ps3eye'), device('usb:1', 'USB · DirectShow #1')])
        fn = devices_fn or fake.devices
        widget = camera_picker.CameraPicker(
            self.root, selected=selected, on_change=on_change, devices_fn=fn, width=12)
        return widget, fake

    def test_refresh_lists_names_without_opening_camera_and_preserves_selection(self):
        calls = []
        fake = FakeDevices([device('ps3eye'), device('usb:1', 'USB · DirectShow #1')])
        widget = camera_picker.CameraPicker(
            self.root, selected='usb:gone', on_change=calls.append, devices_fn=fake.devices, width=12)
        self.assertEqual(fake.listed, 1)
        self.assertEqual(widget.selected, 'usb:gone')
        self.assertTrue(widget.missing)
        self.assertEqual(widget.var.get(), 'usb:gone（未连接）')
        self.assertIn('USB · DirectShow #1', widget.labels)
        widget.refresh()
        self.assertEqual(fake.listed, 2)
        self.assertEqual(widget.selected, 'usb:gone')
        self.assertEqual(calls, [])

    def test_known_name_is_used_when_saved_device_disappears(self):
        fake = FakeDevices([device('ps3eye'), device('usb:1', 'USB · DirectShow #1')])
        widget = camera_picker.CameraPicker(
            self.root, selected='usb:1', devices_fn=fake.devices, width=12)
        self.assertEqual(widget.var.get(), 'USB · DirectShow #1')
        fake.items = [device('ps3eye')]
        widget.refresh()
        self.assertEqual(widget.selected, 'usb:1')
        self.assertTrue(widget.missing)
        self.assertEqual(widget.var.get(), 'USB · DirectShow #1（未连接）')
        self.assertEqual(fake.opened, 0)

    def test_enable_lock_and_refresh_error_keep_previous_list(self):
        fake = FakeDevices([device('ps3eye'), device('usb:1', 'USB · DirectShow #1')])
        widget = camera_picker.CameraPicker(self.root, selected=None, devices_fn=fake.devices, width=12)
        self.assertEqual(widget.selected, 'usb:1')
        widget.set_enabled(False)
        self.assertEqual(str(widget.combo['state']), 'disabled')
        self.assertEqual(str(widget.refresh_button['state']), 'disabled')
        widget.set_enabled(True)
        self.assertEqual(str(widget.combo['state']), 'readonly')
        fake.error = RuntimeError('enumeration failed')
        widget.refresh()
        self.assertIn('enumeration failed', widget.error)
        self.assertEqual(widget.selected, 'usb:1')
        self.assertIn('USB · DirectShow #1', widget.labels)


class PreferencesTests(unittest.TestCase):
    def test_old_settings_without_camera_id_use_ps3eye(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            path.write_text(json.dumps({'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro'}), encoding='utf8')
            with patch.object(cockpit, 'PREFS', path), \
                    patch.object(camera_picker, 'load_devices', side_effect=AssertionError('must not enumerate')):
                cfg = cockpit.preferences()
            self.assertEqual(cfg['camera_id'], 'ps3eye')
            self.assertEqual(cfg['port'], 4242)

    def test_saved_camera_id_is_kept_even_when_device_is_missing(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            path.write_text(json.dumps({'port': 4300, 'signs': [1, -1, 1], 'name': 'ema',
                                        'camera_id': 'usb:gone'}), encoding='utf8')
            with patch.object(cockpit, 'PREFS', path):
                cfg = cockpit.preferences()
            self.assertEqual(cfg['camera_id'], 'usb:gone')

    def test_new_user_defaults_to_first_ordinary_camera(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'missing' / 'flight-settings.json'
            fake = [device('ps3eye'), device('usb:1')]
            with patch.object(cockpit, 'PREFS', path), \
                    patch.object(camera_picker, 'load_devices', return_value=fake):
                cfg = cockpit.preferences()
            self.assertEqual(cfg['camera_id'], 'usb:1')
            self.assertEqual(cfg['port'], cockpit.DEFAULT_PORT)
            self.assertEqual(cfg['name'], cockpit.DEFAULT_FILTER)

    def test_new_user_without_ordinary_camera_falls_back_to_ps3eye(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            with patch.object(cockpit, 'PREFS', path), \
                    patch.object(camera_picker, 'load_devices', side_effect=OSError('no enumeration')):
                cfg = cockpit.preferences()
            self.assertEqual(cfg['camera_id'], 'ps3eye')

    def test_invalid_config_keeps_old_defaults(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            path.write_text('{broken', encoding='utf8')
            with patch.object(cockpit, 'PREFS', path):
                cfg = cockpit.preferences()
            self.assertEqual(cfg['camera_id'], 'ps3eye')
            self.assertEqual(cfg['port'], cockpit.DEFAULT_PORT)

    def test_save_creates_packaged_directory(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'FoxSight' / 'flight-settings.json'
            cfg = {'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro', 'camera_id': 'usb:1'}
            with patch.object(cockpit, 'PREFS', path):
                cockpit.save_preferences(cfg)
            self.assertEqual(json.loads(path.read_text(encoding='utf8')), cfg)


class PathTests(unittest.TestCase):
    def test_source_paths_use_project_folder(self):
        with patch.object(sys, 'frozen', False, create=True):
            self.assertEqual(cockpit.settings_path(), cockpit.ROOT / 'flight-settings.json')
            self.assertEqual(cockpit.help_path(), cockpit.ROOT / 'Flight.txt')

    def test_packaged_paths_use_localappdata_and_executable_folder(self):
        exe = Path('C:/Apps/FoxSight/FoxSight.exe')
        local = Path('C:/Users/Test/AppData/Local')
        with patch.object(sys, 'frozen', True, create=True), \
                patch.object(sys, 'executable', str(exe)), \
                patch.dict('os.environ', {'LOCALAPPDATA': str(local)}):
            self.assertEqual(cockpit.settings_path(), local / 'FoxSight' / 'flight-settings.json')
            self.assertEqual(cockpit.help_path(), exe.with_name('Flight.txt'))


class RecordingTests(unittest.TestCase):
    def test_recording_uses_info_fps_for_metadata_and_avi(self):
        with TemporaryDirectory() as folder, patch.object(recording, 'DATA', Path(folder)):
            info = {'source_width': 1280, 'source_height': 720, 'fps': 25.0, 'requested_fps': 60}
            rec = recording.Recording(info, {'status': 'ok'}, np.eye(3))
            gray = np.zeros((480, 640), np.uint8)
            for i in range(5):
                rec.append(i / 25.0, gray)
            rec.close(True)
            meta = json.loads((rec.folder / 'session.json').read_text(encoding='utf8'))
            self.assertEqual(meta['fps'], 25.0)
            self.assertEqual(meta['requested_fps'], 60)
            self.assertEqual(meta['camera']['source_width'], 1280)
            cap = cv.VideoCapture(str(rec.folder / 'raw.avi'))
            try:
                self.assertAlmostEqual(cap.get(cv.CAP_PROP_FPS), 25.0, places=1)
                self.assertEqual(int(cap.get(cv.CAP_PROP_FRAME_COUNT)), 5)
            finally:
                cap.release()

    def test_recording_accepts_old_mock_info_without_fps(self):
        with TemporaryDirectory() as folder, patch.object(recording, 'DATA', Path(folder)):
            rec = recording.Recording({}, {}, np.eye(3))
            rec.append(0., np.zeros((480, 640), np.uint8))
            rec.close(False)
            meta = json.loads((rec.folder / 'session.json').read_text(encoding='utf8'))
            self.assertEqual(meta['fps'], 60.0)
            self.assertEqual(meta['requested_fps'], 60.0)

    def test_read_camera_passes_id_updates_info_and_closes(self):
        record = {}

        class FakeCamera:
            def __init__(self):
                self.info = {'source_width': 1280, 'source_height': 720, 'fps': 30.0, 'requested_fps': 60}
                self.lock_calls = []
                self.reads = 0
                self.closed = False
                self.frame_time = None

            def lock(self, warmup_seconds=None):
                self.lock_calls.append(warmup_seconds)
                return {'status': '1280×720 · 30 FPS · 自动曝光'}

            def read(self, timeout=None):
                self.reads += 1
                self.frame_time = 10. + self.reads / 30.
                if self.reads >= 2:
                    stop.set()
                return np.zeros((480, 640), np.uint8)

            def close(self):
                self.closed = True

        fake_cam = FakeCamera()

        def open_camera(camera_id='ps3eye'):
            record['id'] = camera_id
            return fake_cam

        fake_module = types.SimpleNamespace(open_camera=open_camera)
        output, stop, request = Queue(), Event(), Event()
        request.set()
        with patch.dict(sys.modules, {'cameras': fake_module}):
            recording.read_camera(output, stop, request, 'usb:1')
        first = output.get_nowait()
        self.assertEqual(record['id'], 'usb:1')
        self.assertEqual(fake_cam.lock_calls, [0])
        self.assertAlmostEqual(first[0], 10. + 1 / 30.)
        self.assertEqual(first[2]['fps'], 30.0)
        self.assertEqual(first[3]['status'], '1280×720 · 30 FPS · 自动曝光')
        self.assertTrue(fake_cam.closed)

    def test_lab_refreshes_driver_rate_after_warmup(self):
        output, stop, request = Queue(), Event(), Event()
        request.set()

        class Camera:
            info = {'fps': 30.}
            frame_time = 0.

            def lock(self, warmup_seconds):
                return {'status': 'ready'}

            def read(self):
                self.frame_time += .6
                if self.frame_time > 1.:
                    self.info = {'fps': 15.}
                if self.frame_time > 1.7:
                    stop.set()
                return np.zeros((480, 640), np.uint8)

            def close(self):
                pass

        with patch('cameras.open_camera', return_value=Camera()):
            recording.read_camera(output, stop, request, 'usb:1')
        rates = [output.get_nowait()[2]['fps'] for _ in range(3)]
        self.assertEqual(rates, [30., 30., 15.])

    def test_live_passes_selected_camera_and_emits_camera_summary(self):
        calls = {'args': None}
        events = []

        def source(queue, stop, request, camera_id):
            calls['args'] = camera_id
            gray = np.full((480, 640), 120, np.uint8)
            info = {'source_width': 1280, 'source_height': 720, 'fps': 30.0}
            for i in range(30):
                if stop.is_set():
                    break
                queue.put((i / 30., gray, info, {'status': 'ready'} if request.is_set() else None), timeout=1)

        class UI:
            locked = False

            def event(self, kind, value):
                events.append((kind, value))

            def frame(self, image, text, fps, elapsed):
                stop.set()

        commands, stop, draw = Queue(), Event(), Event()
        with patch.object(recording, 'read_camera', source), \
                patch.object(recording, 'Tracker') as tracker, \
                patch.object(recording, 'overlay', lambda g, *a: g):
            recording.live(UI(), commands, stop, draw, camera_id='usb:1')
        self.assertEqual(calls['args'], 'usb:1')
        self.assertIn(('camera', '1280×720 · 30 FPS'), events)


class WindowPickerTests(TkTestCase):
    def setUp(self):
        super().setUp()
        self.fake = FakeDevices([device('ps3eye', 'PS3 Eye · WinUSB / opentrack'),
                                 device('usb:1', 'USB · DirectShow #1')])

    def test_cockpit_old_config_selects_ps3eye_and_idle_restores_picker(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            path.write_text(json.dumps({'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro'}), encoding='utf8')
            with patch.object(cockpit, 'PREFS', path), \
                    patch.dict(sys.modules, {'cameras': self.fake.module()}):
                window = cockpit.Cockpit(self.root)
            self.assertEqual(window.picker.selected, 'ps3eye')
            self.assertEqual(window.picker.var.get(), 'PS3 Eye · WinUSB / opentrack')
            self.assertEqual(str(window.picker.combo['state']), 'readonly')
            self.assertEqual(self.fake.opened, 0)
            window.picker.set_enabled(False)
            self.assertEqual(str(window.picker.combo['state']), 'disabled')
            window.idle()
            self.assertEqual(str(window.picker.combo['state']), 'readonly')
            window.poll = lambda: None  # schedule nothing after destroy

    def test_cockpit_new_user_defaults_to_first_ordinary_camera(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            with patch.object(cockpit, 'PREFS', path), \
                    patch.dict(sys.modules, {'cameras': self.fake.module()}):
                window = cockpit.Cockpit(self.root)
            self.assertEqual(window.picker.selected, 'usb:1')
            self.assertEqual(window.picker.var.get(), 'USB · DirectShow #1')
            self.assertIn('开启后显示', window.stream.cget('text'))

    def test_lab_window_uses_same_picker_and_locks_while_active(self):
        import app
        with patch.dict(sys.modules, {'cameras': self.fake.module()}):
            window = app.Window(self.root)
        self.assertEqual(window.picker.selected, 'usb:1')
        self.assertEqual(window.picker.var.get(), 'USB · DirectShow #1')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        self.assertEqual(self.fake.opened, 0)
        window.enable('stop')
        self.assertEqual(str(window.picker.combo['state']), 'disabled')
        window.idle()
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_cockpit_start_passes_camera_id_and_displays_ready_stream(self):
        class Keys:
            failed = []

            def __init__(self, commands):
                pass

            def close(self):
                pass

        seen, done = [], Event()

        def fake_fly(ui, commands, stop, preview, **kwargs):
            seen.append(kwargs)
            observer = kwargs.get('observer')
            if callable(observer):
                observer(3.5, -2.)
            ui.event('ready', '1280×720 · 30 FPS · 自动曝光')
            done.set()
            stop.wait(3.)

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'flight-settings.json'
            path.write_text(json.dumps({'port': 4242, 'signs': [-1, 1, 1], 'name': 'one_euro',
                                        'camera_id': 'usb:1'}), encoding='utf8')
            with patch.object(cockpit, 'PREFS', path), \
                    patch.dict(sys.modules, {'cameras': self.fake.module()}), \
                    patch.object(cockpit, 'fly', fake_fly), patch.object(cockpit, 'Hotkeys', Keys):
                window = cockpit.Cockpit(self.root)
                window.start()
                self.assertTrue(done.wait(1.))
                self.assertEqual(seen[0]['camera_id'], 'usb:1')
                self.assertTrue(callable(seen[0].get('observer')))
                # New behaviour: camera selection stays available while flying.
                self.assertEqual(str(window.picker.combo['state']), 'readonly')
                self.assertEqual(str(window.picker.refresh_button['state']), 'normal')
                self.assertEqual(window.latest_pose, (3.5, -2.))
                self.assertTrue(pump(self.root, lambda: window.view_snapshot()['state'] != '相机预热中…'
                                     or window.stream.cget('text').startswith('1280×720')))
                window.stop()
                self.assertTrue(pump(self.root, lambda: not window.running))
                self.assertEqual(str(window.picker.combo['state']), 'readonly')
                self.assertEqual(window.stream.cget('text'), '1280×720 · 30 FPS · 自动曝光')
                self.assertIsNone(window.latest_pose)

    def test_lab_open_passes_camera_id_and_updates_stream(self):
        import app
        import time
        seen, done = [], Event()

        def fake_live(ui, commands, stop, draw, camera_id=None):
            seen.append(camera_id)
            ui.event('camera', '1280×720 · 30 FPS')
            ui.event('done', None)
            done.set()

        with patch.dict(sys.modules, {'cameras': self.fake.module()}), \
                patch.object(app, 'live', fake_live):
            window = app.Window(self.root)
            window.open()
            self.assertTrue(done.wait(1.))
            for _ in range(100):
                window.poll()
                if window.mode is None:
                    break
                time.sleep(.01)
            self.assertEqual(seen, ['usb:1'])
            self.assertEqual(window.stream_label.cget('text'), '1280×720 · 30 FPS · 3DOF')
            self.assertEqual(str(window.picker.combo['state']), 'readonly')


class FakeHeadView:
    """Stands in for the follow-only Toplevel without loading scene assets."""

    instances = []
    fail = None

    def __init__(self, master, *, snapshot, on_close):
        if FakeHeadView.fail is not None:
            raise FakeHeadView.fail
        self.master = master
        self.snapshot = snapshot
        self._on_close = on_close
        self.closed = False
        self.state_value = 'normal'
        self.restored = 0
        self.lifted = 0
        self.focused = 0
        FakeHeadView.instances.append(self)

    def winfo_exists(self):
        return not self.closed

    def state(self):
        return self.state_value

    def iconify(self):
        self.state_value = 'iconic'

    def deiconify(self):
        if self.state_value == 'iconic':
            self.restored += 1
        self.state_value = 'normal'

    def lift(self):
        self.lifted += 1

    def focus_force(self):
        self.focused += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._on_close()


class FakePresetWindow:
    def __init__(self, master, *, camera_id, camera_label, prefs, on_change, on_close):
        self.camera_id = camera_id
        self.camera_label = camera_label
        self.on_change = on_change
        self._on_close = on_close
        self.closed = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        self._on_close()


class SwitchFlight:
    """Holds each fake fly() until stop; optional post-stop gate or errors."""

    def __init__(self):
        self.calls = []
        self.order = []
        self.gates = set()
        self.fail_after_stop = {}
        self.fail_camera = {}
        self.release = Event()
        self.release.set()

    def __call__(self, ui, commands, stop, preview, **kwargs):
        camera_id = kwargs.get('camera_id', 'ps3eye')
        call = SimpleNamespace(ui=ui, commands=commands, stop=stop, preview=preview,
                               kwargs=kwargs, camera_id=camera_id,
                               stop_seen=Event(), finished=Event())
        self.calls.append(call)
        self.order.append(('start', camera_id))
        try:
            error = self.fail_camera.get(camera_id)
            if error is not None:
                raise RuntimeError(error)
            if not stop.wait(3.):
                raise AssertionError('stop was not requested')
            call.stop_seen.set()
            error = self.fail_after_stop.get(camera_id)
            if error is not None:
                raise RuntimeError(error)
            if camera_id in self.gates and not self.release.wait(3.):
                raise AssertionError('test did not release the camera')
        finally:
            self.order.append(('release', camera_id))
            call.finished.set()


class CockpitFollowTests(TkTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefs = Path(self.tmp.name) / 'FoxSight' / 'flight-settings.json'
        self.prefs.parent.mkdir(parents=True, exist_ok=True)
        self.write_cfg()
        self.personal = self.prefs.with_name('personal-presets.json')
        self.fake_devices = FakeDevices([
            device('ps3eye', 'PS3 Eye · WinUSB / opentrack'),
            device('usb:1', 'USB · DirectShow #1'),
            device('usb:2', 'USB · DirectShow #2'),
        ])
        self.flight = SwitchFlight()
        self.errors = []
        self.windows = []
        FakeHeadView.instances = []
        FakeHeadView.fail = None
        messages = SimpleNamespace(
            showerror=lambda *a, **k: self.errors.append(a),
            showwarning=lambda *a, **k: self.errors.append(a))
        patchers = [
            patch.dict(sys.modules, {'cameras': self.fake_devices.module()}),
            patch.object(cockpit, 'PREFS', self.prefs),
            patch.object(cockpit, 'Hotkeys', FakeKeys),
            patch.object(cockpit, 'fly', self.flight),
            patch.object(cockpit, 'messagebox', messages),
            patch.object(cockpit.headview, 'HeadView', FakeHeadView),
        ]
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.flight.release.set()
        for call in list(self.flight.calls):
            call.stop.set()
        for view in FakeHeadView.instances:
            if not view.closed:
                try:
                    view.close()
                except Exception:
                    pass
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and any(
                not call.finished.is_set() for call in self.flight.calls):
            try:
                self.root.update()
            except tk.TclError:
                break
            time.sleep(.01)
        self.dispose_root()
        del self.root
        gc.collect()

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

    def write_cfg(self, **overrides):
        cfg = dict(port=4242, signs=[-1, 1, 1], name='one_euro', camera_id='usb:1')
        cfg.update(overrides)
        self.prefs.write_text(json.dumps(cfg), encoding='utf8')
        return cfg

    def make_cockpit(self):
        window = cockpit.Cockpit(self.root)
        self.windows.append(window)
        return window

    def root_exists(self):
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    @staticmethod
    def profile(min_cutoff=.6, beta=.12, gate=1.):
        return presets.Profile(Tuning(min_cutoff, beta, gate), 60.)

    def test_view_snapshot_fields_observer_and_clear_on_stop(self):
        tuned = self.profile()
        presets.save_device(self.personal, 'usb:1', tuned, True)
        window = self.make_cockpit()
        snap = window.view_snapshot()
        self.assertEqual(set(snap), SNAPSHOT_KEYS)
        self.assertFalse(snap['running'])
        self.assertIsNone(snap['pose'])
        self.assertEqual(snap['state'], '待机')
        self.assertEqual(snap['fps'], 0.0)
        self.assertIsInstance(snap['fps'], float)
        self.assertEqual(snap['output_hz'], 0.0)
        self.assertIsInstance(snap['output_hz'], float)
        self.assertEqual(snap['camera_label'], 'USB · DirectShow #1')
        self.assertEqual(snap['filter_label'], 'One Euro · 个人预设')
        self.assertFalse(snap['paused'])

        # Polling the cabin never reads the personal preset file again.
        with patch.object(cockpit, 'device_preset',
                          side_effect=AssertionError('snapshot read preset file')):
            for _ in range(10):
                self.assertEqual(window.view_snapshot(), snap)

        self.flight.gates.add('usb:1')
        self.flight.release.clear()
        window.start()
        starting = window.view_snapshot()
        self.assertTrue(starting['running'])
        self.assertIsNone(starting['pose'])
        self.assertEqual(starting['output_hz'], 0.0)
        self.assertEqual(starting['state'], '相机预热中…')
        self.assertEqual(starting['filter_label'], 'One Euro · 个人预设')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        observer = self.flight.calls[0].kwargs.get('observer')
        self.assertTrue(callable(observer))

        errors = []

        def publish():
            try:
                observer(13., -5.)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        thread = Thread(target=publish, name='test-observer')
        thread.start()
        thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(window.latest_pose, (13.0, -5.0))
        snap = window.view_snapshot()
        self.assertEqual(snap['pose'], (13.0, -5.0))
        self.assertTrue(snap['running'])

        window.event('state', ('跟踪中', (True, True, ''), 59.5, 12, None))
        self.assertTrue(pump(self.root, lambda: window.view_snapshot()['state'] == '跟踪中'))
        snap = window.view_snapshot()
        self.assertEqual(snap['fps'], 59.5)
        self.assertIsInstance(snap['output_hz'], float)
        self.assertGreaterEqual(snap['output_hz'], 0.0)
        self.assertTrue(snap['paused'])
        self.assertEqual(snap['pose'], (13.0, -5.0))

        window.stop()
        self.assertIsNone(window.latest_pose)
        stopping = window.view_snapshot()
        self.assertTrue(stopping['running'])
        self.assertIsNone(stopping['pose'])
        self.assertEqual(stopping['output_hz'], 0.0)
        self.assertFalse(stopping['paused'])
        self.assertEqual(stopping['state'], '停止中…')
        self.flight.release.set()
        self.assertTrue(pump(self.root, lambda: not window.running))
        idle = window.view_snapshot()
        self.assertFalse(idle['running'])
        self.assertIsNone(idle['pose'])
        self.assertEqual(idle['fps'], 0.0)
        self.assertEqual(idle['output_hz'], 0.0)
        self.assertFalse(idle['paused'])
        self.assertEqual(idle['state'], '待机')

    def test_idle_snapshot_follows_filter_preset_and_camera_selection(self):
        window = self.make_cockpit()
        self.assertEqual(window.view_snapshot()['filter_label'], 'One Euro · 默认预设')
        tuned = self.profile(.65, .13, 1.1)
        presets.save_device(self.personal, 'usb:1', tuned, True)
        window.update_preset_status()
        self.assertEqual(window.view_snapshot()['filter_label'], 'One Euro · 个人预设')
        with patch.object(cockpit, 'device_preset',
                          side_effect=AssertionError('snapshot read preset file')):
            for _ in range(5):
                self.assertEqual(window.view_snapshot()['filter_label'], 'One Euro · 个人预设')
            window.temporary_disabled.add('usb:1')
            self.assertEqual(window.view_snapshot()['filter_label'], 'One Euro · 默认预设')
            window.temporary_disabled.clear()
        window.name.set(cockpit.FILTER_LABELS['kalman'])
        window.change()
        snap = window.view_snapshot()
        self.assertIn('卡尔曼', snap['filter_label'])
        self.assertIn('默认', snap['filter_label'])
        window.picker.set_selected('ps3eye', notify=True)
        snap = window.view_snapshot()
        self.assertEqual(snap['camera_label'], 'PS3 Eye · WinUSB / opentrack')
        self.assertEqual(snap['filter_label'], '卡尔曼 · 恒速 · 默认预设')

    def test_open_headview_is_passive_reused_and_does_not_lock_main(self):
        window = self.make_cockpit()
        view = window.open_headview()
        self.assertIsInstance(view, FakeHeadView)
        self.assertIs(window.headview_window, view)
        self.assertTrue(window.headview_active)
        self.assertEqual(len(FakeHeadView.instances), 1)
        self.assertEqual(set(view.snapshot()), SNAPSHOT_KEYS)
        self.assertIn('头瞄测试已打开', window.note.cget('text'))
        self.assertEqual(str(window.start_btn['state']), 'normal')
        self.assertEqual(str(window.calibrate_btn['state']), 'normal')
        self.assertEqual(str(window.restore_btn['state']), 'normal')
        self.assertEqual(str(window.headview_btn['state']), 'normal')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        self.assertEqual(str(window.picker.refresh_button['state']), 'normal')
        self.assertEqual(str(window.entry['state']), 'normal')
        self.assertEqual(str(window.combo['state']), 'readonly')
        for check in window.checks:
            self.assertEqual(str(check['state']), 'normal')

        view.iconify()
        self.assertEqual(view.state(), 'iconic')
        again = window.open_headview()
        self.assertIs(again, view)
        self.assertEqual(len(FakeHeadView.instances), 1)
        self.assertNotEqual(view.state(), 'iconic')
        self.assertGreaterEqual(view.restored, 1)
        self.assertGreaterEqual(view.lifted, 1)
        self.assertGreaterEqual(view.focused, 1)

        view.close()
        self.assertIsNone(window.headview_window)
        self.assertFalse(window.headview_active)
        self.assertEqual(window.note.cget('text'), '头瞄测试已关闭。')

        # A secondary window never blocks opening/closing or main start/stop.
        view = window.open_headview()
        window.start()
        self.assertTrue(window.running)
        self.assertEqual(self.flight.calls[0].camera_id, 'usb:1')
        self.assertIn('停止并释放相机', window.start_btn.cget('text'))
        window.stop()
        self.assertTrue(pump(self.root, lambda: not window.running))
        self.assertTrue(view.winfo_exists())
        view.close()

        FakeHeadView.fail = ImportError('scene missing')
        self.assertIsNone(window.open_headview())
        self.assertFalse(window.headview_active)
        self.assertIsNone(window.headview_window)
        self.assertIn('无法打开头瞄测试', window.note.cget('text'))
        self.assertEqual(str(window.start_btn['state']), 'normal')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_running_cabin_follows_pose_and_quit_waits_for_release(self):
        self.flight.gates.add('usb:1')
        self.flight.release.clear()
        window = self.make_cockpit()
        window.start()
        call = self.flight.calls[0]
        view = window.open_headview()
        self.assertIsNotNone(view)
        self.assertEqual(len(self.flight.calls), 1, 'cabin opened a second session')
        snap = view.snapshot()
        self.assertTrue(snap['running'])
        self.assertIsNone(snap['pose'])
        self.assertEqual(snap['state'], '相机预热中…')
        call.kwargs['observer'](4., -3.)
        self.assertTrue(pump(self.root, lambda: view.snapshot()['pose'] == (4.0, -3.0)))
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        self.assertEqual(str(window.start_btn['state']), 'normal')

        # Closing the cabin never stops the main tracking session.
        view.close()
        self.assertTrue(window.running)
        self.assertTrue(window.view_snapshot()['running'])
        self.assertIsNone(window.headview_window)

        view = window.open_headview()
        self.assertIsNotNone(view)
        window.quit()
        self.assertTrue(window.closing)
        self.assertTrue(view.closed)
        self.assertIsNone(window.headview_window)
        self.assertFalse(window.headview_active)
        self.assertTrue(self.root_exists(), 'root destroyed before camera release')
        self.assertTrue(call.stop.is_set())
        self.assertFalse(call.finished.is_set())
        self.flight.release.set()
        self.assertTrue(pump(self.root, lambda: not self.root_exists()))
        self.assertTrue(call.finished.is_set())
        self.assertFalse(window.running)

    def test_old_camera_error_cancels_pending_switch_without_restart(self):
        self.flight.gates.add('usb:1')
        self.flight.fail_after_stop['usb:1'] = '相机释放超时'
        window = self.make_cockpit()
        window.start()
        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: not window.running))
        pump(self.root, lambda: False, timeout=.2)
        self.assertEqual([call.camera_id for call in self.flight.calls], ['usb:1'])
        self.assertEqual(window.picker.selected, 'usb:2')
        self.assertFalse(window.running)
        self.assertIsNone(window.headview_window)
        shown = ' '.join(str(part) for entry in self.errors for part in entry)
        shown += ' ' + str(window.note.cget('text'))
        self.assertIn('相机释放超时', shown)

    def test_stop_cancels_switch_and_does_not_leave_switching_note(self):
        self.flight.gates.add('usb:1')
        self.flight.release.clear()
        window = self.make_cockpit()
        window.start()
        window.picker.set_selected('usb:2', notify=True)
        self.assertIn('正在切换到', window.note.cget('text'))
        window.stop()
        self.assertNotIn('正在切换到', window.note.cget('text'))
        self.flight.release.set()
        self.assertTrue(pump(self.root, lambda: not window.running))
        pump(self.root, lambda: False, timeout=.15)
        self.assertNotIn('正在切换到', window.note.cget('text'))
        self.assertEqual([call.camera_id for call in self.flight.calls], ['usb:1'])
        self.assertEqual(window.picker.selected, 'usb:2')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_wizard_blocks_flight_but_cabin_stays_open(self):
        window = self.make_cockpit()
        view = window.open_headview()
        self.assertTrue(window.headview_active)
        with patch.object(cockpit.wizard, 'PresetWindow', FakePresetWindow):
            presets_window = window.open_presets()
            self.assertIsInstance(presets_window, FakePresetWindow)
            self.assertTrue(window.wizard_active)
            self.assertIsNone(window.open_presets())
            self.assertTrue(view.winfo_exists())
            self.assertTrue(window.headview_active)
            # The wizard locks its camera and preset/start controls; the passive
            # cockpit window does not add any extra lock.
            self.assertEqual(str(window.start_btn['state']), 'disabled')
            self.assertEqual(str(window.calibrate_btn['state']), 'disabled')
            self.assertEqual(str(window.restore_btn['state']), 'disabled')
            self.assertEqual(str(window.picker.combo['state']), 'disabled')
            self.assertEqual(str(window.picker.refresh_button['state']), 'disabled')
            window.picker.set_selected('ps3eye', notify=True)
            self.assertEqual(window.picker.selected, 'usb:1')
            self.assertEqual(window.config()['camera_id'], 'usb:1')
            saved = json.loads(self.prefs.read_text(encoding='utf8'))
            self.assertEqual(saved['camera_id'], 'usb:1')
            window.start()
            self.assertEqual(self.flight.calls, [])
            self.assertFalse(window.running)
            self.assertIn('先关闭', window.note.cget('text'))
            presets_window.close()
            self.assertFalse(window.wizard_active)
            self.assertEqual(str(window.picker.combo['state']), 'readonly')
            self.assertEqual(str(window.start_btn['state']), 'normal')
            self.assertEqual(str(window.calibrate_btn['state']), 'normal')
            self.assertEqual(str(window.restore_btn['state']), 'normal')
            self.assertTrue(window.headview_active)
            self.assertIs(window.headview_window, view)
            window.start()
            self.assertTrue(window.running)
            self.assertEqual(self.flight.calls[0].camera_id, 'usb:1')
            window.stop()
            self.assertTrue(pump(self.root, lambda: not window.running))
        view.close()


if __name__ == '__main__':
    unittest.main()

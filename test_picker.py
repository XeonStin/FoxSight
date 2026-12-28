import gc
import json
import sys
import types
import unittest
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

import camera_picker
import cockpit
import recording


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

    def test_cockpit_old_config_selects_ps3eye_and_disables_picker_when_running(self):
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
        import time

        class Keys:
            failed = []

            def __init__(self, commands):
                pass

            def close(self):
                pass

        seen, done = [], Event()

        def fake_fly(ui, commands, stop, preview, **kwargs):
            seen.append(kwargs)
            ui.event('ready', '1280×720 · 30 FPS · 自动曝光')
            done.set()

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
                self.assertEqual(str(window.picker.combo['state']), 'disabled')
                for _ in range(100):
                    window.poll()
                    if not window.running:
                        break
                    time.sleep(.01)
                self.assertFalse(window.running)
                self.assertEqual(str(window.picker.combo['state']), 'readonly')
                self.assertEqual(window.stream.cget('text'), '1280×720 · 30 FPS · 自动曝光')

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


if __name__ == '__main__':
    unittest.main()

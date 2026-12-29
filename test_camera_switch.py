"""Main-window camera switching and stop/close boundary tests.

Devices, flight threads and hotkeys are simulated. PREFS points at a temporary
directory, so no personal settings, camera, UDP socket or real hotkey is used.
"""
import gc
import json
import sys
import time
import tkinter as tk
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cockpit
import flight
import headview
import presets
from smoothing import Tuning


def device(device_id, label=None):
    return SimpleNamespace(id=device_id, label=label or device_id)


def profile(min_cutoff, beta, gate, fps=60.):
    return presets.Profile(Tuning(min_cutoff, beta, gate), fps)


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
    if predicate is None:
        return True
    try:
        return bool(predicate())
    except tk.TclError:
        return False


class FakeScene:
    def Scene(self):
        return self

    def render(self, yaw, pitch, fov, width, height):
        return np.zeros((height, width, 3), dtype=np.uint8)

    def map_angles(self, yaw, pitch):
        return float(yaw), float(pitch)


class FakeKeys:
    failed = []

    def __init__(self, commands):
        self.commands = commands
        self.failed = []
        self.closed = False

    def close(self):
        self.closed = True


class FlightCall:
    def __init__(self, camera_id, kwargs, stop, release):
        self.camera_id = camera_id
        self.kwargs = kwargs
        self.stop = stop
        self.release = release
        self.stop_seen = Event()
        self.finished = Event()


class FakeFlight:
    """Interruptible fly() stand-in that records open/release ordering."""

    def __init__(self):
        self.calls = []
        self.order = []
        self.modes = {}
        self.abort = Event()
        self.lock = Lock()

    def __call__(self, ui, commands, stop, preview, **kwargs):
        camera_id = kwargs.get('camera_id', 'ps3eye')
        mode = dict(self.modes.get(camera_id, {}))
        release = Event()
        if not mode.get('gate'):
            release.set()
        call = FlightCall(camera_id, kwargs, stop, release)
        with self.lock:
            self.calls.append(call)
            self.order.append(('start', camera_id))
        try:
            if mode.get('error'):
                raise RuntimeError(mode['error'])
            observer = kwargs.get('observer')
            if callable(observer):
                observer(12., -4.)
            if mode.get('hold', True):
                while not stop.wait(.01):
                    if self.abort.is_set():
                        return
                call.stop_seen.set()
                if not self.abort.is_set():
                    release.wait(5.)
        finally:
            with self.lock:
                self.order.append(('release', camera_id))
            call.finished.set()


@unittest.skipUnless(os.environ.get('FOXSIGHT_GUI_TESTS') == '1', 'requires visible desktop windows')
class CameraSwitchTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # pragma: no cover - only without a display
            self.skipTest(f'Tk unavailable: {exc}')
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.prefs = Path(self.tmp.name) / 'FoxSight' / 'flight-settings.json'
        self.prefs.parent.mkdir(parents=True, exist_ok=True)
        self.write_cfg()
        self.personal = self.prefs.with_name('personal-presets.json')
        self.flight = FakeFlight()
        self.errors = []
        self.windows = []
        self.cameras = SimpleNamespace(
            devices=lambda: [device('ps3eye', 'PS3 Eye · WinUSB / opentrack'),
                             device('usb:1', 'USB Camera · DirectShow #1'),
                             device('usb:2', 'USB Camera · DirectShow #2')],
            open_camera=lambda *a, **k: (_ for _ in ()).throw(
                AssertionError('test must not open a real camera')))
        messages = SimpleNamespace(
            showerror=lambda *a, **k: self.errors.append(a),
            showwarning=lambda *a, **k: self.errors.append(a))
        patches = [
            patch.dict(sys.modules, {'cameras': self.cameras}),
            patch.object(cockpit, 'PREFS', self.prefs),
            patch.object(cockpit, 'messagebox', messages),
            patch.object(cockpit, 'Hotkeys', FakeKeys),
            patch.object(cockpit, 'fly', self.flight),
            patch.object(flight, 'fly', self.flight),
            patch.object(headview, 'load_scene', lambda: FakeScene()),
        ]
        if hasattr(headview, 'Hotkeys'):
            patches.append(patch.object(headview, 'Hotkeys', FakeKeys))
        if hasattr(headview, 'fly'):
            patches.append(patch.object(headview, 'fly', self.flight))
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.flight.abort.set()
        for call in list(self.flight.calls):
            call.stop.set()
            call.release.set()
        for window in self.windows:
            try:
                view = (getattr(window, 'headview_window', None)
                        or getattr(window, 'cabin_window', None))
                if view is not None and not getattr(view, 'closed', False):
                    close = getattr(view, 'close', None)
                    if callable(close):
                        close()
            except tk.TclError:
                pass
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if all(call.finished.is_set() for call in self.flight.calls):
                break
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

    def root_exists(self):
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def write_cfg(self, **overrides):
        cfg = dict(port=4242, signs=[-1, 1, 1], name='one_euro', camera_id='usb:1')
        cfg.update(overrides)
        self.prefs.write_text(json.dumps(cfg), encoding='utf8')
        return cfg

    def make_cockpit(self):
        window = cockpit.Cockpit(self.root)
        self.windows.append(window)
        return window

    def wait_calls(self, count, timeout=2.):
        self.assertTrue(pump(self.root, lambda: len(self.flight.calls) >= count, timeout),
                        f'expected {count} flight calls, got {len(self.flight.calls)}')

    def open_follow(self, window):
        view = None
        for name in ('open_headview', 'open_cabin', 'open_cockpit'):
            method = getattr(window, name, None)
            if callable(method):
                result = method()
                if result is not None and hasattr(result, 'winfo_exists'):
                    view = result
                break
        if view is None:
            for name in ('headview_window', 'cabin_window'):
                candidate = getattr(window, name, None)
                if candidate is not None:
                    view = candidate
                    break
        if view is None:
            for name in ('headview_btn', 'cabin_btn'):
                button = getattr(window, name, None)
                if button is not None:
                    try:
                        button.invoke()
                    except tk.TclError:
                        pass
                    break
            for name in ('headview_window', 'cabin_window'):
                candidate = getattr(window, name, None)
                if candidate is not None:
                    view = candidate
                    break
        if view is None:
            tops = [w for w in self.root.winfo_children() if w.winfo_class() == 'Toplevel']
            view = tops[-1] if tops else None
        self.assertIsNotNone(view, 'main window did not expose the follow cabin')
        self.assertTrue(pump(self.root, lambda: view.winfo_exists(), 1.))
        return view

    def publish(self, observer, yaw, pitch):
        errors = []

        def run():
            try:
                observer(yaw, pitch)
            except Exception as exc:
                errors.append(exc)

        thread = Thread(target=run, name='test-observer')
        thread.start()
        thread.join(2.)
        self.assertFalse(thread.is_alive(), 'observer blocked the tracking thread')
        self.assertEqual(errors, [], 'observer(yaw, pitch) raised')

    def test_switch_stops_old_waits_for_release_and_loads_new_preset(self):
        old_preset = profile(.45, .09, .9)
        new_preset = profile(.65, .13, 1.1)
        presets.save_device(self.personal, 'usb:1', old_preset, True)
        presets.save_device(self.personal, 'usb:2', new_preset, True)
        self.flight.modes['usb:1'] = dict(gate=True)
        window = self.make_cockpit()
        window.start()
        self.wait_calls(1)
        first = self.flight.calls[0]
        self.assertTrue(window.running)
        self.assertEqual(first.camera_id, 'usb:1')
        self.assertEqual(first.kwargs.get('tuning'), old_preset.tuning)
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: first.stop.is_set(), 2.),
                        'old camera was not asked to stop')
        self.assertEqual(window.picker.selected, 'usb:2')
        pump(self.root, lambda: False, .15)
        self.assertEqual(len(self.flight.calls), 1, 'new camera opened before old release')
        self.assertFalse(first.finished.is_set())
        first.release.set()
        self.wait_calls(2)
        second = self.flight.calls[1]
        self.assertEqual(second.camera_id, 'usb:2')
        self.assertEqual(second.kwargs.get('tuning'), new_preset.tuning)
        self.assertTrue(window.running)
        self.assertEqual(window.active_camera, 'usb:2')
        self.assertTrue(first.finished.is_set())
        order = self.flight.order
        self.assertLess(order.index(('release', 'usb:1')), order.index(('start', 'usb:2')))
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

        window.stop()
        self.assertTrue(pump(self.root, lambda: second.stop.is_set() and not window.running, 2.))
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_stop_while_switch_pending_cancels_restart(self):
        self.flight.modes['usb:1'] = dict(gate=True)
        window = self.make_cockpit()
        window.start()
        self.wait_calls(1)
        first = self.flight.calls[0]
        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: first.stop.is_set(), 2.))
        window.stop()
        first.release.set()
        self.assertTrue(pump(self.root, lambda: not window.running, 2.))
        pump(self.root, lambda: False, .15)
        self.assertEqual([c.camera_id for c in self.flight.calls], ['usb:1'])
        self.assertEqual(window.picker.selected, 'usb:2')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')

    def test_quit_while_switch_pending_cancels_restart(self):
        self.flight.modes['usb:1'] = dict(gate=True)
        window = self.make_cockpit()
        window.start()
        self.wait_calls(1)
        first = self.flight.calls[0]
        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: first.stop.is_set(), 2.))
        window.quit()
        first.release.set()
        self.assertTrue(first.finished.wait(2.))
        self.assertTrue(pump(self.root, lambda: not self.root_exists(), 2.),
                        'closing did not finish after the old camera was released')
        time.sleep(.15)
        self.assertEqual([c.camera_id for c in self.flight.calls], ['usb:1'])

    def test_failed_new_camera_stays_selected_without_fallback(self):
        self.flight.modes['usb:2'] = dict(error='新相机无法打开')
        window = self.make_cockpit()
        window.start()
        self.wait_calls(1)
        first = self.flight.calls[0]
        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: first.stop.is_set(), 2.))
        first.release.set()
        self.wait_calls(2)
        self.assertTrue(pump(self.root, lambda: not window.running, 3.),
                        'cockpit kept running after the new camera failed')
        pump(self.root, lambda: False, .2)
        self.assertEqual([c.camera_id for c in self.flight.calls], ['usb:1', 'usb:2'])
        self.assertEqual(window.picker.selected, 'usb:2')
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        self.assertFalse(window.running)
        shown = ' '.join(str(part) for entry in self.errors for part in entry)
        shown += ' ' + str(window.note.cget('text'))
        self.assertIn('新相机无法打开', shown)

    def test_maximized_follow_cabin_does_not_block_switch_stop_or_quit(self):
        self.flight.modes['usb:1'] = dict(gate=True)
        window = self.make_cockpit()
        window.start()
        self.wait_calls(1)
        first = self.flight.calls[0]

        view = self.open_follow(window)
        self.assertTrue(window.running)
        self.assertEqual(len(self.flight.calls), 1, 'opening cabin started a second flight')
        observer = first.kwargs.get('observer')
        self.assertTrue(callable(observer), 'flight did not publish observer(yaw, pitch)')
        self.publish(observer, 13., -5.)
        self.assertTrue(pump(self.root, lambda: view.pose == (13.0, -5.0), 1.),
                        'follow cabin did not display the observer pose')
        pump(self.root, lambda: False, .05)
        view.update_idletasks()
        button = getattr(view, 'maximize_btn', None)
        if button is not None:
            button.invoke()
        elif callable(getattr(view, 'maximize', None)):
            view.maximize()
        else:
            view.state('zoomed')
        self.assertTrue(pump(self.root, lambda: view.state() == 'zoomed', 1.),
                        'cabin does not support standard maximize')

        window.picker.set_selected('usb:2', notify=True)
        self.assertTrue(pump(self.root, lambda: first.stop.is_set(), 2.))
        pump(self.root, lambda: False, .1)
        self.assertEqual(len(self.flight.calls), 1)
        first.release.set()
        self.wait_calls(2)
        second = self.flight.calls[1]
        self.assertEqual(second.camera_id, 'usb:2')
        self.assertTrue(window.running)
        observer = second.kwargs.get('observer')
        self.assertTrue(callable(observer))
        self.publish(observer, -16., 8.)
        self.assertTrue(pump(self.root, lambda: view.pose == (-16.0, 8.0), 1.),
                        'follow cabin stopped following after the switch')
        self.assertTrue(view.winfo_exists())

        window.stop()
        self.assertTrue(pump(self.root, lambda: second.stop.is_set() and not window.running, 2.))
        self.assertEqual(str(window.picker.combo['state']), 'readonly')
        self.assertEqual([c.camera_id for c in self.flight.calls], ['usb:1', 'usb:2'])

        window.quit()
        self.assertTrue(pump(self.root, lambda: not self.root_exists(), 2.),
                        'main window did not close with the maximized cabin open')


if __name__ == '__main__':
    unittest.main()

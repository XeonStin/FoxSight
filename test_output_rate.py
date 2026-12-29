"""Headless synthetic checks for the cockpit output rate readout.

Run with FOXSIGHT_GUI_TESTS=0 (no Tk window, camera, UDP socket or user data):
    python -m unittest test_output_rate -v
"""
import sys
import time
import unittest
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cockpit


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeVar:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeWidget:
    def __init__(self, **options):
        self.options = dict(options)

    def config(self, **options):
        self.options.update(options)

    def cget(self, key):
        return self.options.get(key, '')


class FakePicker:
    def __init__(self, selected='usb:1'):
        self.selected = selected
        self.known = {}
        self.var = FakeVar('USB · DirectShow #1')
        self.enabled = True

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)


class FakeKeys:
    failed = []

    def __init__(self, commands):
        self.closed = False

    def close(self):
        self.closed = True


class FakeFlight:
    def __init__(self):
        self.calls = []

    def __call__(self, ui, commands, stop, preview, **kwargs):
        call = SimpleNamespace(ui=ui, commands=commands, stop=stop, preview=preview,
                               kwargs=kwargs, observer=kwargs.get('observer'),
                               ready=Event(), finished=Event())
        self.calls.append(call)
        call.ready.set()
        try:
            stop.wait(5.)
        finally:
            call.finished.set()


def make_window():
    """A display-less Cockpit carrying only the attributes used by these paths."""
    window = object.__new__(cockpit.Cockpit)
    window.root = SimpleNamespace(after=lambda *a, **k: None)
    window.running = window.closing = window.paused = False
    window.wizard_active = False
    window.preset_window = None
    window.headview_active = False
    window.headview_window = None
    window.active_tuning = cockpit.DEFAULT_TUNING
    window.temporary_disabled = set()
    window.latest = None
    window.latest_pose = None
    window.output_rate = cockpit._OutputRate()
    window._camera_update = None
    window.keys = None
    window.commands = Queue()
    window.cancel = Event()
    window.events = Queue()
    window.preview = Event()
    window.streams = {}
    window.active_camera = None
    window.active_label = ''
    window.switching_to = None
    window.worker = None
    window.destroyed = False
    window.fps = 0.0
    window.state_text = '待机'
    window.recenter_prompt = False
    window.camera_ready = window.has_center = False
    window.onboarding_visible = False
    window._preset_camera = None
    window._preset_profile = None
    window._preset_enabled = False
    window.active_filter = 'one_euro'
    window.port = FakeVar('4242')
    window.signs = [FakeVar(False), FakeVar(False), FakeVar(False)]
    window.checked = FakeVar(True)
    window.name = FakeVar(cockpit.FILTER_LABELS['one_euro'])
    window.picker = FakePicker()
    window.after_id = None
    for name in ('state', 'rate', 'angles', 'note', 'stream', 'preset_state',
                 'preset_detail', 'restore_btn', 'calibrate_btn', 'start_btn',
                 'center_btn', 'pause_btn', 'headview_btn', 'entry', 'combo'):
        setattr(window, name, FakeWidget())
    window.checks = [FakeWidget(), FakeWidget()]
    window.visibility = lambda event=None: None
    window.update_preset_status = lambda: None
    return window


def emit_output(window, clock, times, yaw=3.5, pitch=-2.0):
    for moment in times:
        clock.now = moment
        window.observe_pose(yaw, pitch)
    if times:
        clock.now = times[-1]


def emit_state(window, clock, moment, *, fps=60.0, paused=False, value=(3.5, -2.0)):
    clock.now = moment
    state = '暂停 · 视角已固定' if paused else '跟踪中'
    window.event('state', (state, (True, paused, ''), float(fps), 0, value))
    window.poll()


def pump_poll(window, predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        window.poll()
        if predicate():
            return True
        time.sleep(.01)
    return bool(predicate())


class OutputRateTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        patcher = patch('_tkinter.create', side_effect=AssertionError('No Tk'))
        patcher.start()
        self.addCleanup(patcher.stop)
        for patcher in (
                patch.object(cockpit, 'perf_counter', self.clock),
                patch.object(cockpit, 'save_preferences', lambda cfg: None),
                patch.object(cockpit, 'device_preset', return_value=(None, False)),
                patch.object(cockpit, 'Hotkeys', FakeKeys)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_helper_window_staleness_and_reset(self):
        rate = cockpit._OutputRate()
        for index in range(241):
            rate.record(index / 120.)
        self.assertAlmostEqual(rate.hz(2.0), 120.0, delta=1.0)
        self.assertIsInstance(rate.hz(2.0), float)
        self.assertEqual(rate.hz(2.0 + cockpit.OUTPUT_STALE + .01), 0.0)
        rate.reset()
        self.assertEqual(rate.hz(2.0), 0.0)
        for index in range(16):
            rate.record(10.0 + index / 5.)
        self.assertAlmostEqual(rate.hz(13.0), 5.0, delta=.2)

    def test_sixty_fps_camera_and_120_hz_output_are_separate(self):
        window = make_window()
        window.running = True
        window.cancel = Event()
        emit_output(window, self.clock, [i / 120. for i in range(241)])  # 0..2 s
        emit_state(window, self.clock, 2.0, fps=60.0)
        snap = window.view_snapshot()
        self.assertEqual(snap['fps'], 60.0)
        self.assertIsInstance(snap['fps'], float)
        self.assertIsInstance(snap['output_hz'], float)
        self.assertAlmostEqual(snap['output_hz'], 120.0, delta=1.0)
        self.assertNotAlmostEqual(snap['output_hz'], snap['fps'], delta=10.0)
        self.assertEqual(snap['sent_at'], 2.0)
        self.assertEqual(snap['pose'], (3.5, -2.0))
        self.assertTrue(snap['running'])

        # Camera telemetry expires: camera FPS reads 0, real sends stay counted.
        late = [2.0 + i / 120. for i in range(1, 241)]  # 2.0..4.0 s, no state event
        emit_output(window, self.clock, late)
        snap = window.view_snapshot()
        self.assertEqual(snap['fps'], 0.0)
        self.assertIsInstance(snap['fps'], float)
        self.assertAlmostEqual(snap['output_hz'], 120.0, delta=1.5)

    def test_paused_fixed_pose_still_counts_sends(self):
        window = make_window()
        window.running = True
        window.cancel = Event()
        emit_output(window, self.clock, [i / 120. for i in range(241)], yaw=12.5, pitch=-4.0)
        emit_state(window, self.clock, 2.0, fps=60.0, paused=True, value=(12.5, -4.0))
        snap = window.view_snapshot()
        self.assertTrue(snap['paused'])
        self.assertEqual(snap['pose'], (12.5, -4.0))
        self.assertEqual(snap['fps'], 60.0)
        self.assertAlmostEqual(snap['output_hz'], 120.0, delta=1.0)

    def test_low_output_frequency_is_not_inflated_by_older_high_rate(self):
        window = make_window()
        window.running = True
        window.cancel = Event()
        high = [i / 120. for i in range(181)]  # 0..1.5 s at 120 Hz
        low = [1.6 + i * .2 for i in range(13)]  # 1.6..4.0 s at 5 Hz
        emit_output(window, self.clock, high + low)
        self.assertAlmostEqual(window.view_snapshot()['output_hz'], 5.0, delta=.6)

        fresh = make_window()
        fresh.running = True
        fresh.cancel = Event()
        emit_output(fresh, self.clock, [i / 5. for i in range(16)])  # 3 s at 5 Hz
        self.assertAlmostEqual(fresh.view_snapshot()['output_hz'], 5.0, delta=.5)

    def test_no_sends_or_stale_sender_returns_zero_without_state_events(self):
        window = make_window()
        window.running = True
        window.cancel = Event()
        self.assertEqual(window.view_snapshot()['output_hz'], 0.0)
        emit_output(window, self.clock, [i / 120. for i in range(181)])
        self.assertAlmostEqual(window.view_snapshot()['output_hz'], 120.0, delta=1.0)
        self.clock.now += cockpit.OUTPUT_STALE + .01
        self.assertEqual(window.view_snapshot()['output_hz'], 0.0)
        self.assertIsInstance(window.view_snapshot()['output_hz'], float)

    def test_switch_stop_and_restart_clear_previous_reading(self):
        window = make_window()
        flight = FakeFlight()
        with patch.object(cockpit, 'fly', flight):
            window.start()
            self.assertTrue(pump_poll(window, lambda: len(flight.calls) == 1
                                      and flight.calls[0].ready.is_set()))
            emit_output(window, self.clock, [i / 120. for i in range(241)])
            self.assertAlmostEqual(window.view_snapshot()['output_hz'], 120.0, delta=1.0)

            # Camera switch: stopping session reads zero at once; old callback ignored.
            window.picker.selected = 'ps3eye'
            window.picker.var.set('PS3 Eye · WinUSB')
            window.camera_changed('ps3eye')
            self.assertTrue(window.cancel.is_set())
            self.assertEqual(window.view_snapshot()['output_hz'], 0.0)
            self.clock.now += .01
            flight.calls[0].observer(9., -9.)  # late old observer
            self.assertEqual(window.view_snapshot()['output_hz'], 0.0)

            self.assertTrue(pump_poll(window, lambda: len(flight.calls) == 2
                                      and flight.calls[1].ready.is_set()))
            self.assertTrue(window.running)
            snap = window.view_snapshot()
            self.assertEqual(snap['output_hz'], 0.0)
            self.assertIsNone(snap['pose'])

            # New session reports its own 5 Hz rate, not the old 120 Hz samples.
            base = self.clock.now
            emit_output(window, self.clock, [base + i * .2 for i in range(3)])
            self.assertAlmostEqual(window.view_snapshot()['output_hz'], 5.0, delta=.8)

            # Stop: zero immediately, then idle clears stats and blocks late sends.
            window.stop()
            stopping = window.view_snapshot()
            self.assertTrue(stopping['running'])
            self.assertEqual(stopping['output_hz'], 0.0)
            self.assertIsNone(stopping['pose'])
            self.clock.now += .01
            flight.calls[1].observer(8., 8.)
            self.assertEqual(window.view_snapshot()['output_hz'], 0.0)
            self.assertTrue(pump_poll(window, lambda: not window.running))
            self.assertEqual(window.view_snapshot()['output_hz'], 0.0)

            # Restart starts empty: no carry-over until new sends establish a rate.
            window.start()
            self.assertTrue(pump_poll(window, lambda: len(flight.calls) == 3
                                      and flight.calls[2].ready.is_set()))
            self.assertEqual(window.view_snapshot()['output_hz'], 0.0)
            self.assertIsNone(window.view_snapshot()['pose'])
            base = self.clock.now
            emit_output(window, self.clock, [base + i / 60. for i in range(91)])  # 1.5 s
            snap = window.view_snapshot()
            self.assertAlmostEqual(snap['output_hz'], 60.0, delta=1.0)
            self.assertEqual(snap['pose'], (3.5, -2.0))
            window.stop()
            self.assertTrue(pump_poll(window, lambda: not window.running))


if __name__ == '__main__':
    unittest.main()

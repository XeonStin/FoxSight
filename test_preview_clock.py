"""Headless cadence and readout checks. Never construct a Tk interpreter."""
import unittest
from unittest.mock import Mock, patch

import headview


class PreviewClockTests(unittest.TestCase):
    def test_deadlines_include_work_and_rounding_without_bursts(self):
        clock = headview._FrameClock()
        with patch('headview.sys.platform', 'linux'):
            clock.set_fast(True)
        t = 0.
        for frame in range(1, 241):
            end = t + (.006 if frame % 2 else .0005)
            wait = clock.delay_ms(t, end, True)
            self.assertGreaterEqual(wait, 1)
            t = end + wait / 1000
            self.assertAlmostEqual(t, frame / 120, delta=.00051)
        for stall in (.020, 1.):
            self.assertEqual(clock.delay_ms(t, t + stall, True), 1)
            t += stall + .001
            self.assertEqual(clock.delay_ms(t, t + .0002, True), 8)
            t += .0082
        clock.set_fast(False)
        self.assertGreaterEqual(clock.delay_ms(t, t, False), 100)

    def test_recent_send_aligns_next_frame_but_stale_sends_do_not_spin(self):
        clock = headview._FrameClock()
        with patch('headview.sys.platform', 'linux'):
            clock.set_fast(True)
        self.assertEqual(clock.delay_ms(3.004, 3.006, True, 3.), 3)
        self.assertEqual(clock.delay_ms(3.009, 3.010, True, 3.0083), 8)
        self.assertEqual(clock.delay_ms(3.018, 3.019, True, 3.0083), 7)
        self.assertEqual(clock.delay_ms(3.026, 3.027, True, 3.0083), 7)

    def test_windows_timer_scoped_to_active_preview(self):
        with patch('headview.sys.platform', 'win32'), patch('ctypes.windll', create=True) as dll:
            timer = dll.winmm
            timer.timeBeginPeriod.return_value = 0
            clock = headview._FrameClock()
            for active in (False, True, True, False, False):
                clock.set_fast(active)
            timer.timeBeginPeriod.assert_called_once_with(1)
            timer.timeEndPeriod.assert_called_once_with(1)
            timer.timeBeginPeriod.return_value = 97
            clock.set_fast(True)
            clock.set_fast(False)
            timer.timeEndPeriod.assert_called_once_with(1)

    def test_hud_keeps_camera_render_and_send_separate(self):
        view = headview.HeadView.__new__(headview.HeadView)
        view._snapshot = lambda: dict(headview._empty_snapshot(), running=True, fps=60.,
                                      output_hz=119.75, pose=(2., 3.))
        view._source = view._read_snapshot()
        view.running, view.readouts, view.closed, view.paused = True, True, False, False
        view.pose, view.view = view._source['pose'], (8., 9.)
        view._render_fps, view.fps = 87., view._source['fps']
        view._render_error, view.state_text, view.camera_label = '', '跟踪中', 'Mock'
        view.mapping, view._backend = 'dcs', 'OpenGL'
        view.canvas, view._hud_set = Mock(), Mock()
        view.canvas.winfo_width.return_value = 1120
        view.hud_state, view.hud_pose, view.hud_view = 1, 2, 3
        view.hud_fps, view.hud_hint, view.hud_hint_shadow = 4, 5, 6
        view._update_hud()
        view._hud_set.assert_any_call(4, text='渲染 87.0 FPS  ·  发送 119.8 Hz  ·  相机 60.0 FPS',
                                      fill=headview.MUTED)
        view._render_fps, view.paused = 0., True
        view._update_hud()
        view._hud_set.assert_any_call(4, text='渲染 静帧  ·  发送 119.8 Hz  ·  相机 60.0 FPS',
                                      fill=headview.MUTED)

    def test_hud_throttling_and_hidden_window(self):
        view = headview.HeadView.__new__(headview.HeadView)
        view.closed, view.running, view.paused = False, True, False
        view.mapping, view._backend, view.pose = 'dcs', 'OpenGL', (1., 2.)
        view.state_text, view._render_error, view._source_error = '跟踪中', '', ''
        view._hud_due, view._hud_status = 0., None
        view.winfo_exists, view.winfo_viewable = Mock(return_value=True), Mock(return_value=True)
        view._clock = headview._FrameClock()
        view._source = headview._empty_snapshot()
        for name in ('_apply_snapshot', '_read_snapshot', '_render_if_needed', '_update_fps',
                     '_update_hud', '_refresh_notice', 'after'):
            setattr(view, name, Mock())
        with patch('headview.sys.platform', 'linux'), patch('headview.perf_counter') as now:
            for i in range(120):
                now.return_value = i / 120
                view._tick()
            self.assertEqual(view._render_if_needed.call_count, 120)
            calls = view._update_hud.call_count
            self.assertIn(calls, (10, 11))
            view.paused = True
            view._tick()
            self.assertEqual(view._update_hud.call_count, calls + 1)
            view.winfo_viewable.return_value = False
            view._tick()
            self.assertEqual(view._render_if_needed.call_count, 121)
            self.assertEqual(view.after.call_args.args[0], 100)

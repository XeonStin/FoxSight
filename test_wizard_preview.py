"""Headless tests for the calibration live preview (no Tk window, no camera).

Run with FOXSIGHT_GUI_TESTS=0:
    python -m unittest test_wizard_preview -v
"""
import threading
import unittest

import numpy as np

import wizard


def rgb_frame(value=0):
    return np.full((240, 320, 3), value, dtype=np.uint8)


def make_sample(rgb=None, angles=None, step=0, radius=None, tracked=True, epoch=0):
    return wizard.PreviewSample(rgb, angles, step, radius, tracked, epoch)


class FakeCanvas:
    """Records Tk Canvas primitives so the chart can be checked without a window."""

    def __init__(self):
        self.items = []
        self.deleted = 0

    def delete(self, *tags):
        self.deleted += 1
        self.items.clear()

    def _add(self, kind, args, kwargs):
        self.items.append({'kind': kind, 'args': args, 'kw': kwargs})
        return len(self.items)

    def create_rectangle(self, *args, **kwargs):
        return self._add('rectangle', args, kwargs)

    def create_line(self, *args, **kwargs):
        return self._add('line', args, kwargs)

    def create_oval(self, *args, **kwargs):
        return self._add('oval', args, kwargs)

    def create_text(self, *args, **kwargs):
        return self._add('text', args, kwargs)

    def find(self, kind=None, **kw):
        return [item for item in self.items
                if (kind is None or item['kind'] == kind)
                and all(item['kw'].get(key) == value for key, value in kw.items())]

    def texts(self):
        return [item['kw'].get('text', '') for item in self.items
                if item['kind'] == 'text']


class PreviewSlotTests(unittest.TestCase):
    def test_latest_frame_overwrites_pending_without_queueing(self):
        slot = wizard.PreviewSlot()
        self.assertFalse(slot.put(None))
        self.assertTrue(slot.put(1))
        self.assertTrue(slot.put(2))
        self.assertTrue(slot.put(3))
        self.assertEqual(slot.take(), 3)
        self.assertIsNone(slot.take())
        slot.put('frame')
        slot.clear()
        self.assertIsNone(slot.take())

    def test_concurrent_producers_leave_exactly_one_latest_item(self):
        slot = wizard.PreviewSlot()

        def produce(base):
            for index in range(100):
                slot.put((base, index))

        threads = [threading.Thread(target=produce, args=(base,)) for base in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertIsInstance(slot.take(), tuple)
        self.assertIsNone(slot.take())


class PreviewFeedTests(unittest.TestCase):
    def test_callback_contract_fields_and_contiguous_rgb(self):
        feed = wizard.PreviewFeed()
        frame = rgb_frame(7)
        self.assertTrue(feed(frame, [1.5, -2.5], 2, 1.25, True))
        sample = feed.take()
        self.assertIsInstance(sample, wizard.PreviewSample)
        self.assertEqual(sample.rgb.shape, (240, 320, 3))
        self.assertEqual(sample.rgb.dtype, np.uint8)
        self.assertTrue(sample.rgb.flags.c_contiguous)
        self.assertTrue(np.all(sample.rgb == 7))
        self.assertEqual(sample.angles, (1.5, -2.5))
        self.assertEqual((sample.step, sample.radius, sample.tracked, sample.epoch),
                         (2, 1.25, True, 0))
        self.assertIsNone(feed.take())

    def test_non_contiguous_rgb_is_copied_and_bad_inputs_are_dropped(self):
        feed = wizard.PreviewFeed()
        base = np.arange(240 * 640 * 3, dtype=np.uint8).reshape(240, 640, 3)
        view = base[:, ::2]
        self.assertFalse(view.flags.c_contiguous)
        feed.offer(rgb=view, angles=(0.0, 0.0), step=0, radius=None, tracked=True)
        sample = feed.take()
        self.assertTrue(sample.rgb.flags.c_contiguous)
        self.assertEqual(sample.rgb.shape, (240, 320, 3))
        np.testing.assert_array_equal(sample.rgb, view)

        feed.offer(rgb=np.zeros((4, 4), np.float32), angles=(float('nan'), 1.0),
                   step=99, radius=-2.0, tracked=True)
        sample = feed.take()
        self.assertIsNone(sample.rgb)
        self.assertIsNone(sample.angles)
        self.assertEqual(sample.step, 6)
        self.assertIsNone(sample.radius)

        feed.offer(rgb=[1, 2, 3], angles=('x', 1.0), step='bad',
                   radius=float('inf'), tracked=True)
        sample = feed.take()
        self.assertIsNone(sample.rgb)
        self.assertIsNone(sample.angles)
        self.assertEqual(sample.step, 0)
        self.assertIsNone(sample.radius)

        feed.offer(rgb=None, angles=(1.0, 2.0), step=3, radius=2.0, tracked=False)
        sample = feed.take()
        self.assertIsNone(sample.angles)
        self.assertFalse(sample.tracked)

    def test_twenty_hz_writer_keeps_only_newest_and_close_discards_late_frames(self):
        feed = wizard.PreviewFeed()
        for index in range(25):
            feed.offer(rgb_frame(index), (index * 0.1, 0.0), 1, None, True)
        self.assertEqual(int(feed.take().rgb[0, 0, 0]), 24)
        self.assertIsNone(feed.take())
        feed.offer(rgb_frame(1), (0.0, 0.0), 1, None, True)
        feed.close()
        self.assertIsNone(feed.take())
        self.assertFalse(feed.offer(rgb_frame(2), (0.0, 0.0), 1, None, True))
        self.assertIsNone(feed.take())

    def test_epoch_bumps_on_step_change_and_loss_once_per_episode(self):
        feed = wizard.PreviewFeed()
        frame = rgb_frame(1)
        feed.offer(frame, (0.0, 0.0), 0, None, True)
        first = feed.take()
        feed.offer(frame, (0.1, 0.0), 0, None, True)
        self.assertEqual(feed.take().epoch, first.epoch)
        feed.offer(frame, (1.0, 0.0), 1, None, True)
        third = feed.take()
        self.assertEqual(third.epoch, first.epoch + 1)
        feed.offer(frame, (1.1, 0.0), 1, None, True)
        self.assertEqual(feed.take().epoch, third.epoch)
        feed.offer(frame, (1.2, 0.0), 1, None, False)
        lost = feed.take()
        self.assertEqual(lost.epoch, third.epoch + 1)
        feed.offer(frame, (1.3, 0.0), 1, None, False)
        self.assertEqual(feed.take().epoch, lost.epoch)
        feed.offer(frame, (1.4, 0.0), 1, None, True)
        self.assertEqual(feed.take().epoch, lost.epoch)

    def test_loss_reset_marker_survives_overwrite_by_next_live_frame(self):
        feed = wizard.PreviewFeed()
        frame = rgb_frame(2)
        feed.offer(frame, (0.0, 0.0), 1, None, True)
        seen = feed.take()
        feed.offer(frame, (2.0, 0.0), 1, None, True)
        feed.offer(None, None, 1, None, False)  # redo/break frame
        feed.offer(frame, (0.5, -0.5), 1, None, True)  # overwrites before Tk polls
        latest = feed.take()
        self.assertTrue(latest.tracked)
        self.assertGreater(latest.epoch, seen.epoch)
        state = wizard.PreviewState()
        state.apply(make_sample(angles=(0.0, 0.0), step=1, epoch=seen.epoch))
        state.apply(latest)
        self.assertEqual(list(state.trail), [(0.5, -0.5)])


class PreviewStateTests(unittest.TestCase):
    def test_live_trail_is_bounded_and_step_or_epoch_change_clears_it(self):
        state = wizard.PreviewState()
        for index in range(1, 121):
            status = state.apply(make_sample(angles=(index * 0.1, -index * 0.05),
                                             step=2, epoch=5))
            self.assertEqual(status, 'live')
        self.assertEqual(len(state.trail), wizard.TRAIL_MAX)
        self.assertAlmostEqual(state.angles[0], 12.0)
        self.assertAlmostEqual(state.trail[0][0], (121 - wizard.TRAIL_MAX) * 0.1)

        state.apply(make_sample(angles=(3.0, 3.0), step=3, radius=1.5, epoch=6))
        self.assertEqual(len(state.trail), 1)
        self.assertEqual(state.radius, 1.5)
        state.apply(make_sample(angles=(3.5, 3.0), step=3, radius=None, epoch=7))
        self.assertEqual(state.trail[-1], (3.5, 3.0))
        self.assertIsNone(state.radius)
        self.assertEqual(len(state.trail), 1)
        state.apply(make_sample(angles=(4.0, 0.0), step=3, epoch=7))
        self.assertEqual(len(state.trail), 2)

    def test_loss_clears_trail_and_resume_starts_fresh(self):
        state = wizard.PreviewState()
        state.apply(make_sample(angles=(1.0, 1.0), step=1, epoch=0))
        state.apply(make_sample(angles=(2.0, 1.0), step=1, epoch=0))
        status = state.apply(make_sample(angles=(8.0, 8.0), step=1, epoch=1,
                                         tracked=False))
        self.assertEqual(status, 'lost')
        self.assertIsNone(state.angles)
        self.assertEqual(len(state.trail), 0)
        status = state.apply(make_sample(angles=(0.5, 0.5), step=1, epoch=1))
        self.assertEqual(status, 'live')
        self.assertEqual(list(state.trail), [(0.5, 0.5)])

    def test_not_zero_and_invalid_angles_have_no_fake_point_or_trail(self):
        state = wizard.PreviewState()
        self.assertEqual(state.apply(make_sample(angles=None, step=0, epoch=0)), 'zero')
        self.assertIsNone(state.angles)
        self.assertEqual(len(state.trail), 0)
        state.apply(make_sample(angles=(1.0, 1.0), step=1, epoch=1))
        for bad in (None, (float('nan'), 1.0), (1.0, float('inf')), ('x', 1.0), (1.0,)):
            status = state.apply(make_sample(angles=bad, step=1, epoch=1))
            self.assertEqual(status, 'zero', bad)
            self.assertIsNone(state.angles, bad)
            self.assertEqual(len(state.trail), 0, bad)

    def test_redo_only_clears_trail_and_clear_drops_all_media_state(self):
        state = wizard.PreviewState()
        state.apply(make_sample(angles=(1.0, 0.0), step=2, radius=1.2, epoch=0))
        state.apply(make_sample(angles=(2.0, 0.5), step=2, radius=1.2, epoch=0))
        state.redo()
        self.assertEqual(len(state.trail), 0)
        self.assertEqual(state.status, 'live')
        self.assertEqual(state.angles, (2.0, 0.5))
        for status in ('cancelled', 'analysis', 'idle'):
            state.clear(status)
            self.assertEqual((state.status, state.angles, state.radius,
                              state.step, state.epoch, len(state.trail)),
                             (status, None, None, None, None, 0))


class ChartGeometryTests(unittest.TestCase):
    def test_half_range_normal_and_small_angle_zoom(self):
        self.assertEqual(wizard.chart_half_range(None), 20.0)
        self.assertEqual(wizard.chart_half_range(0.5), 6.0)
        self.assertEqual(wizard.chart_half_range(1.5), 6.0)
        self.assertEqual(wizard.chart_half_range(3.0), 9.0)
        self.assertEqual(wizard.chart_half_range(100.0), 20.0)
        for bad in (0, -1, float('nan'), float('inf'), 'bad'):
            self.assertEqual(wizard.chart_half_range(bad), 20.0)

    def test_ticks_are_nice_ordered_signed_and_include_zero(self):
        self.assertEqual(wizard.chart_ticks(20.0), [-20.0, -10.0, 0.0, 10.0, 20.0])
        self.assertEqual(wizard.chart_ticks(4.5), [-4.0, -2.0, 0.0, 2.0, 4.0])
        self.assertEqual(wizard.chart_ticks(2.0), [-2.0, -1.0, 0.0, 1.0, 2.0])
        self.assertEqual(wizard.format_tick(0.0), '0°')
        self.assertEqual(wizard.format_tick(10.0), '+10°')
        self.assertEqual(wizard.format_tick(-2.5), '-2.5°')
        for half in (2.0, 3.0, 4.5, 9.0, 20.0):
            ticks = wizard.chart_ticks(half)
            self.assertIn(0.0, ticks)
            self.assertEqual(ticks, sorted(set(ticks)))
            self.assertTrue(all(-half - 1e-9 <= value <= half + 1e-9 for value in ticks))

    def test_mapping_has_yaw_right_positive_pitch_down_positive_and_clamps(self):
        half = 20.0
        self.assertEqual(wizard.chart_point(0.0, 0.0, half),
                         (wizard.PLOT_CX, wizard.PLOT_CY))
        right, left = wizard.chart_point(5.0, 0.0, half), wizard.chart_point(-5.0, 0.0, half)
        down, up = wizard.chart_point(0.0, 5.0, half), wizard.chart_point(0.0, -5.0, half)
        self.assertGreater(right[0], wizard.PLOT_CX)
        self.assertLess(left[0], wizard.PLOT_CX)
        self.assertEqual(right[1], wizard.PLOT_CY)
        self.assertGreater(down[1], wizard.PLOT_CY)
        self.assertLess(up[1], wizard.PLOT_CY)
        self.assertEqual(down[0], wizard.PLOT_CX)
        self.assertEqual(wizard.chart_point(500.0, 500.0, half),
                         (wizard.PLOT_RIGHT, wizard.PLOT_BOTTOM))
        self.assertEqual(wizard.chart_point(-500.0, -500.0, half),
                         (wizard.PLOT_LEFT, wizard.PLOT_TOP))

    def test_bounded_trail_keeps_tail_and_skips_invalid_points(self):
        trail = [(float(i), float(-i)) for i in range(150)]
        bounded = wizard.bounded_trail(trail)
        self.assertEqual(len(bounded), wizard.TRAIL_MAX)
        self.assertEqual(bounded[0], (150 - wizard.TRAIL_MAX, -(150 - wizard.TRAIL_MAX)))
        self.assertEqual(bounded[-1], (149.0, -149.0))
        dirty = [(1, 2), (float('nan'), 0), (3,), ('a', 'b'), (4, 5)]
        self.assertEqual(wizard.bounded_trail(dirty), [(1.0, 2.0), (4.0, 5.0)])
        self.assertEqual(len(wizard.bounded_trail(trail, limit=5)), 5)


class ChartDrawingTests(unittest.TestCase):
    def draw(self, **kwargs):
        canvas = FakeCanvas()
        return canvas, wizard.draw_chart(canvas, **kwargs)

    def test_live_chart_draws_axes_ticks_readouts_trail_and_dot(self):
        trail = [(0.0, 0.0), (3.0, 2.0), (6.0, -1.0)]
        canvas, info = self.draw(status='live', angles=(6.0, -1.0), trail=trail)
        self.assertEqual((info['status'], info['half'], info['trail_points']),
                         ('live', 20.0, 3))
        point = wizard.chart_point(6.0, -1.0, 20.0)
        self.assertEqual(info['point'], point)
        self.assertGreater(point[0], wizard.PLOT_CX)
        self.assertLess(point[1], wizard.PLOT_CY)
        texts = canvas.texts()
        for expected in ('偏航', '俯仰', '右转 → 正', '低头 ↓ 正', '偏航（右转 +）→',
                         '0°', '+10°', '-10°', '+6.0°', '-1.0°'):
            self.assertIn(expected, texts)
        self.assertFalse(any('尚未确定零点' in text or '跟踪中断' in text or '秒' in text
                             for text in texts))
        line = canvas.find('line', fill=wizard.TRAIL)[0]['args']
        self.assertEqual(len(line), 6)
        for x, y in zip(line[::2], line[1::2]):
            self.assertTrue(wizard.PLOT_LEFT <= x <= wizard.PLOT_RIGHT)
            self.assertTrue(wizard.PLOT_TOP <= y <= wizard.PLOT_BOTTOM)
        dot = canvas.find('oval', fill=wizard.GREEN)[-1]['args']
        self.assertAlmostEqual((dot[0] + dot[2]) / 2.0, point[0])
        self.assertAlmostEqual((dot[1] + dot[3]) / 2.0, point[1])

    def test_zoom_step_draws_dynamic_round_centre_circle(self):
        canvas, info = self.draw(status='live', angles=(0.5, 0.5), radius=1.5,
                                 trail=[(0.0, 0.0), (0.5, 0.5)])
        self.assertEqual(info['half'], 6.0)
        self.assertAlmostEqual(info['circle_radius'], 23.25)
        self.assertTrue(info['inside'])
        circle = canvas.find('oval', dash=(4, 3))[0]
        left, top, right, bottom = circle['args']
        self.assertEqual(circle['kw']['outline'], wizard.GREEN)
        self.assertAlmostEqual(right - left, bottom - top)
        self.assertAlmostEqual((left + right) / 2.0, wizard.PLOT_CX)
        self.assertAlmostEqual((top + bottom) / 2.0, wizard.PLOT_CY)
        for expected in ('中心圈半径', '1.5°', '圈内', '小角度放大'):
            self.assertIn(expected, canvas.texts())

        canvas2, outside = self.draw(status='live', angles=(3.0, 0.0), radius=1.5,
                                     trail=[(0.0, 0.0), (3.0, 0.0)])
        self.assertFalse(outside['inside'])
        self.assertIn('圈外', canvas2.texts())
        self.assertNotIn('圈内', canvas2.texts())
        self.assertEqual(canvas2.find('oval', dash=(4, 3))[0]['kw']['outline'], wizard.WARN)
        self.assertEqual(canvas2.find('oval', fill=wizard.WARN)[-1]['kw']['fill'],
                         wizard.WARN)

        _, small = self.draw(status='live', angles=(0.0, 0.0), radius=0.5, trail=[])
        self.assertEqual(small['half'], 6.0)
        self.assertNotEqual(small['circle_radius'], info['circle_radius'])

    def test_trail_is_bounded_and_kept_inside_plot(self):
        trail = [(float(index), float(index)) for index in range(150)]
        canvas, info = self.draw(status='live', angles=(149.0, 149.0), trail=trail)
        self.assertEqual(info['trail_points'], wizard.TRAIL_MAX)
        line = canvas.find('line', fill=wizard.TRAIL)[0]['args']
        self.assertEqual(len(line), 2 * wizard.TRAIL_MAX)
        for x, y in zip(line[::2], line[1::2]):
            self.assertTrue(wizard.PLOT_LEFT <= x <= wizard.PLOT_RIGHT)
            self.assertTrue(wizard.PLOT_TOP <= y <= wizard.PLOT_BOTTOM)

    def test_not_zero_and_missing_angles_show_message_without_fake_point(self):
        for status, angles in (('zero', (1.0, 2.0)), ('live', None),
                               ('live', (float('nan'), 0.0))):
            canvas, info = self.draw(status=status, angles=angles,
                                     trail=[(0.0, 0.0), (1.0, 2.0)])
            self.assertEqual(info['status'], 'zero', (status, angles))
            self.assertIsNone(info['point'])
            self.assertEqual(info['trail_points'], 0)
            self.assertEqual(info['ticks'], [-20.0, -10.0, 0.0, 10.0, 20.0])
            texts = canvas.texts()
            self.assertIn('尚未确定零点', texts)
            self.assertIn('请正视屏幕保持静止\n确定零点后再显示角度光点', texts)
            self.assertIn('—', texts)
            self.assertFalse(canvas.find('line', fill=wizard.TRAIL))
            self.assertFalse([item for item in canvas.find('oval')
                              if item['kw'].get('fill') in (wizard.GREEN, wizard.WARN)])

    def test_lost_state_clears_trail_and_shows_clear_message(self):
        canvas, info = self.draw(status='lost', angles=(2.0, 3.0),
                                 trail=[(1.0, 1.0), (2.0, 3.0)], radius=1.5)
        self.assertEqual((info['status'], info['point'], info['trail_points']),
                         ('lost', None, 0))
        self.assertAlmostEqual(info['circle_radius'], 23.25)
        texts = canvas.texts()
        self.assertIn('跟踪中断', texts)
        self.assertTrue(any('未检测到人脸' in text for text in texts))
        self.assertTrue(any('轨迹已清除' in text for text in texts))
        self.assertIn('—', texts)
        self.assertFalse(canvas.find('line', fill=wizard.TRAIL))
        self.assertFalse([item for item in canvas.find('oval')
                          if item['kw'].get('fill') in (wizard.GREEN, wizard.WARN)])
        self.assertEqual(canvas.find('oval', dash=(4, 3))[0]['kw']['outline'], wizard.MUTED)

    def test_cancelled_analysis_idle_unavailable_clear_media_and_replace_items(self):
        cases = (
            ('cancelled', '已取消采集', '画面已清除'),
            ('analysis', '正在分析校准数据…', '画面已清除'),
            ('idle', '等待实时画面…', '开始采集后显示角度与轨迹'),
            ('unavailable', '实时预览不可用', '当前校准流程仅提供文字提示'),
        )
        canvas = FakeCanvas()
        for status, title, subtitle in cases:
            info = wizard.draw_chart(canvas, status=status, angles=(1.0, 2.0),
                                     trail=[(0.0, 0.0), (1.0, 2.0)], radius=2.0)
            self.assertEqual(info['status'], status)
            self.assertIsNone(info['point'])
            self.assertEqual(info['trail_points'], 0)
            self.assertIn(title, canvas.texts())
            self.assertIn(subtitle, canvas.texts())
            self.assertIn('—', canvas.texts())
            self.assertFalse(canvas.find('line', fill=wizard.TRAIL))
            self.assertFalse([item for item in canvas.find('oval')
                              if item['kw'].get('fill') in (wizard.GREEN, wizard.WARN)])
        self.assertEqual(canvas.deleted, len(cases))


class CalibrationDispatchTests(unittest.TestCase):
    def test_signature_detection_for_legacy_retry_preview_and_kwargs(self):
        def legacy(camera_id, cancel, progress):
            pass

        def retry_only(camera_id, cancel, progress, *, retry=None):
            pass

        def preview_only(camera_id, cancel, progress, *, preview=None):
            pass

        def both(camera_id, cancel, progress, *, retry=None, preview=None):
            pass

        def flexible(camera_id, cancel, progress, **kwargs):
            pass

        self.assertFalse(wizard._accepts_retry(legacy))
        self.assertFalse(wizard._accepts_preview(legacy))
        self.assertTrue(wizard._accepts_retry(retry_only))
        self.assertFalse(wizard._accepts_preview(retry_only))
        self.assertFalse(wizard._accepts_retry(preview_only))
        self.assertTrue(wizard._accepts_preview(preview_only))
        self.assertTrue(wizard._accepts_retry(both) and wizard._accepts_preview(both))
        self.assertTrue(wizard._accepts_retry(flexible) and wizard._accepts_preview(flexible))
        self.assertFalse(wizard._accepts_preview(object()))

    def test_invoke_passes_only_supported_keywords(self):
        cancel, retry = threading.Event(), threading.Event()
        feed = wizard.PreviewFeed()
        calls = []

        def legacy(camera_id, cancel_arg, progress):
            calls.append((camera_id, cancel_arg, progress))
            return 'legacy'

        self.assertEqual(wizard.invoke_calibration(legacy, 'usb:1', cancel,
                                                   lambda *a: None, retry=retry,
                                                   preview_feed=feed), 'legacy')
        self.assertEqual(calls[0][0], 'usb:1')
        self.assertIs(calls[0][1], cancel)

        seen = {}

        def both(camera_id, cancel_arg, progress, *, retry=None, preview=None):
            seen.update(retry=retry, preview=preview)
            preview(rgb_frame(9), (1.25, -0.5), 2, 1.5, True)
            return 'both'

        self.assertEqual(wizard.invoke_calibration(both, 'cam', cancel,
                                                   lambda *a: None, retry=retry,
                                                   preview_feed=feed), 'both')
        self.assertIs(seen['retry'], retry)
        self.assertIs(seen['preview'].__self__, feed)
        sample = feed.take()
        self.assertEqual((sample.angles, sample.step, sample.radius, sample.tracked),
                         ((1.25, -0.5), 2, 1.5, True))
        self.assertEqual(int(sample.rgb[0, 0, 0]), 9)

        def flexible(camera_id, cancel_arg, progress, **kwargs):
            seen.clear()
            seen.update(kwargs)
            return 'flex'

        self.assertEqual(wizard.invoke_calibration(flexible, 'cam', cancel,
                                                   lambda *a: None, retry=retry,
                                                   preview_feed=feed), 'flex')
        self.assertIs(seen['retry'], retry)
        self.assertIs(seen['preview'].__self__, feed)

        def preview_only(camera_id, cancel_arg, progress, *, preview=None):
            seen.clear()
            seen['preview'] = preview
            return 'none'

        self.assertEqual(wizard.invoke_calibration(preview_only, 'cam', cancel,
                                                   lambda *a: None, retry=retry,
                                                   preview_feed=feed), 'none')
        self.assertIs(seen['preview'].__self__, feed)
        seen.clear()
        self.assertEqual(wizard.invoke_calibration(preview_only, 'cam', cancel,
                                                   lambda *a: None), 'none')
        self.assertIsNone(seen['preview'])


class WindowPreviewTests(unittest.TestCase):
    """Calls PresetWindow preview methods on a bare (display-less) instance."""

    def bare_window(self):
        window = object.__new__(wizard.PresetWindow)
        window.closed = False
        window.capturing = True
        window.close_requested = False
        window.page = 'overview'
        window.cancel_event = threading.Event()
        window.retry_event = threading.Event()
        window.analysis_event = threading.Event()
        window.progress_value = 0.
        window.preview_feed = wizard.PreviewFeed()
        window.preview_state = wizard.PreviewState()
        window.preview_photo = None
        window.camera_canvas = None
        window.camera_photo_id = None
        window.camera_placeholder = None
        window.chart_canvas = None
        window._poll_id = None
        window.on_close = None
        return window

    def test_poll_takes_latest_frame_and_stops_on_cancel_or_analysis(self):
        window = self.bare_window()
        feed = window.preview_feed
        frame = rgb_frame(1)
        feed.offer(frame, (1.0, 0.0), 1, None, True)
        feed.offer(frame, (2.0, 0.0), 1, None, True)
        self.assertTrue(window._consume_latest_preview())
        self.assertEqual(list(window.preview_state.trail), [(2.0, 0.0)])
        self.assertIsNone(feed.take())
        window.cancel_event.set()
        feed.offer(frame, (3.0, 0.0), 1, None, True)
        self.assertFalse(window._consume_latest_preview())
        self.assertIsNone(feed.take())
        self.assertFalse(feed.offer(frame, (4.0, 0.0), 1, None, True))

    def test_cancel_clears_photo_and_chart_immediately(self):
        window = self.bare_window()
        feed = window.preview_feed
        feed.offer(rgb_frame(1), (1.0, 0.0), 1, None, True)
        window.preview_photo = object()
        window.cancel_capture()
        self.assertTrue(window.cancel_event.is_set())
        self.assertIsNone(window.preview_photo)
        self.assertEqual(window.preview_state.status, 'cancelled')
        self.assertIsNone(window.preview_state.angles)
        self.assertEqual(len(window.preview_state.trail), 0)
        self.assertIsNone(window.preview_feed)
        self.assertIsNone(feed.take())
        self.assertFalse(feed.offer(rgb_frame(2), (0.0, 0.0), 1, None, True))

    def test_analysis_progress_clears_photo_and_closes_feed(self):
        window = self.bare_window()
        feed = window.preview_feed
        feed.offer(rgb_frame(1), (1.0, 0.0), 1, None, True)
        window.preview_photo = object()
        window._apply_progress('采集完成，摄像头已释放\n正在比较预设 1 / 7', .8)
        self.assertTrue(window.analysis_event.is_set())
        self.assertIsNone(window.preview_photo)
        self.assertEqual(window.preview_state.status, 'analysis')
        self.assertIsNone(window.preview_feed)
        self.assertIsNone(feed.take())
        self.assertFalse(feed.offer(rgb_frame(2), (0.0, 0.0), 1, None, True))

    def test_close_clears_during_capture_and_when_idle(self):
        window = self.bare_window()
        feed = window.preview_feed
        feed.offer(rgb_frame(1), (1.0, 0.0), 1, None, True)
        window.preview_photo = object()
        window.close()
        self.assertTrue(window.close_requested)
        self.assertIsNone(window.preview_photo)
        self.assertEqual(window.preview_state.status, 'cancelled')
        self.assertIsNone(window.preview_feed)
        self.assertFalse(feed.offer(rgb_frame(2), (0.0, 0.0), 1, None, True))

        idle = self.bare_window()
        idle.capturing = False
        idle.preview_photo = object()
        idle_feed = idle.preview_feed
        idle_feed.offer(rgb_frame(3), (0.0, 0.0), 0, None, True)
        destroyed, closed = [], []
        idle.destroy = lambda: destroyed.append(1)
        idle.on_close = lambda: closed.append(1)
        idle.close()
        self.assertTrue(idle.closed)
        self.assertEqual(destroyed, [1])
        self.assertEqual(closed, [1])
        self.assertIsNone(idle.preview_photo)
        self.assertIsNone(idle.preview_state.angles)
        self.assertFalse(idle_feed.offer(rgb_frame(4), (0.0, 0.0), 0, None, True))


class PreviewPipelineTests(unittest.TestCase):
    """Simulates worker offer -> single slot -> Tk poll -> chart without Tk."""

    def poll_once(self, feed, state):
        sample = feed.take()
        if sample is not None:
            state.apply(sample)
        return sample

    def render(self, state):
        canvas = FakeCanvas()
        info = wizard.draw_chart(canvas, status=state.status, angles=state.angles,
                                 radius=state.radius, trail=state.trail)
        return canvas, info

    def test_live_pipeline_plots_yaw_right_and_pitch_down(self):
        feed, state = wizard.PreviewFeed(), wizard.PreviewState()
        feed.offer(rgb_frame(3), (4.0, 2.0), 1, None, True)
        sample = self.poll_once(feed, state)
        self.assertEqual(sample.rgb.shape, (240, 320, 3))
        canvas, info = self.render(state)
        self.assertEqual(info['status'], 'live')
        self.assertGreater(info['point'][0], wizard.PLOT_CX)
        self.assertGreater(info['point'][1], wizard.PLOT_CY)
        self.assertIn('+4.0°', canvas.texts())
        self.assertIn('+2.0°', canvas.texts())

    def test_step_change_clears_trail_before_new_point(self):
        feed, state = wizard.PreviewFeed(), wizard.PreviewState()
        frame = rgb_frame(4)
        for angles in ((1.0, 0.0), (2.0, 0.0)):
            feed.offer(frame, angles, 1, None, True)
            self.poll_once(feed, state)
        self.assertEqual(len(state.trail), 2)
        feed.offer(frame, (0.2, 0.2), 2, 1.0, True)
        self.poll_once(feed, state)
        self.assertEqual(list(state.trail), [(0.2, 0.2)])
        canvas, info = self.render(state)
        self.assertEqual((info['half'], info['trail_points']), (6.0, 1))
        self.assertIn('中心圈半径', canvas.texts())

    def test_redo_break_and_overwritten_loss_clear_trail(self):
        feed, state = wizard.PreviewFeed(), wizard.PreviewState()
        frame = rgb_frame(5)
        for angles in ((1.0, 0.0), (2.0, 0.0)):
            feed.offer(frame, angles, 2, None, True)
            self.poll_once(feed, state)
        state.redo()
        self.assertEqual(len(state.trail), 0)
        feed.offer(None, None, 2, None, False)
        sample = self.poll_once(feed, state)
        self.assertFalse(sample.tracked)
        self.assertIsNone(sample.rgb)
        self.assertEqual((state.status, len(state.trail)), ('lost', 0))
        self.assertIn('跟踪中断', self.render(state)[0].texts())
        feed.offer(frame, (0.5, 0.0), 2, None, True)
        self.poll_once(feed, state)
        self.assertEqual(list(state.trail), [(0.5, 0.0)])

        # Loss overwritten before the next poll still clears through the epoch.
        feed.offer(frame, (1.0, 0.0), 2, None, True)
        self.poll_once(feed, state)
        feed.offer(None, None, 2, None, False)
        feed.offer(frame, (0.3, 0.1), 2, None, True)
        self.poll_once(feed, state)
        self.assertEqual(list(state.trail), [(0.3, 0.1)])

    def test_cancel_and_analysis_clear_media_and_ignore_late_frames(self):
        for status, title in (('cancelled', '已取消采集'), ('analysis', '正在分析校准数据…')):
            feed, state = wizard.PreviewFeed(), wizard.PreviewState()
            feed.offer(rgb_frame(6), (1.0, 1.0), 1, None, True)
            self.poll_once(feed, state)
            feed.close()
            state.clear(status)
            self.assertIsNone(feed.take())
            self.assertFalse(feed.offer(rgb_frame(7), (2.0, 2.0), 1, None, True))
            canvas, info = self.render(state)
            self.assertEqual(info['status'], status)
            self.assertIsNone(info['point'])
            self.assertIn(title, canvas.texts())
            self.assertIn('画面已清除', canvas.texts())

    def test_not_zero_then_live_pipeline(self):
        feed, state = wizard.PreviewFeed(), wizard.PreviewState()
        frame = rgb_frame(1)
        feed.offer(frame, None, 0, None, True)
        self.poll_once(feed, state)
        canvas, info = self.render(state)
        self.assertEqual(info['status'], 'zero')
        self.assertIsNone(info['point'])
        self.assertIn('尚未确定零点', canvas.texts())
        feed.offer(frame, (0.4, -0.6), 1, None, True)
        self.poll_once(feed, state)
        canvas2, info2 = self.render(state)
        self.assertEqual(info2['status'], 'live')
        self.assertIsNotNone(info2['point'])
        self.assertEqual(len(state.trail), 1)


if __name__ == '__main__':
    unittest.main()

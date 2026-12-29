"""Exercise the real calibration capture and preview callback with synthetic poses."""
from threading import Event
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import calibration as cal
from test_calibration import make_samples
from tracking import Pose


class CapturePreviewTests(unittest.TestCase):
    def test_capture_reuses_tracker_and_resets_trace(self):
        samples = iter(make_samples(fps=30))
        cancel, retry = Event(), Event()
        gray = np.full((480, 640), 125, np.uint8)
        points = np.array([(320., 240.), (350., 260.)])
        frames, calls = [], []
        with patch.object(cal, 'open_camera') as factory, patch.object(cal, 'Tracker') as tracker, \
                patch('socket.socket', side_effect=AssertionError('No network')):
            cam = factory.return_value.__enter__.return_value
            cam.frame_time = 0.

            def read(timeout):
                cam.frame_time += 1 / 30
                if cam.frame_time < .04:
                    calls.append(Pose())
                else:
                    s = next(samples)
                    if s.t == 1.:
                        retry.set()
                    calls.append(Pose(s.rotation, points, (230, 120, 180, 210), .95,
                                      'flow', motion=s.motion))
                return gray

            def preview(rgb, direction, step, radius, tracked):
                # Save only numbers; don't let the callback mask test failures.
                frames.append((None if rgb is None else (rgb.shape, rgb.dtype, rgb.flags.c_contiguous),
                               direction, step, radius, tracked))

            cam.read.side_effect = read
            tracker.return_value.update.side_effect = lambda *args: calls[-1]
            result = cal.run('mock', cancel, lambda *args: None, retry=retry, preview=preview)
            self.assertIsNotNone(result)
            factory.assert_called_once_with('mock')
            factory.return_value.__exit__.assert_called_once()
            tracker.assert_called_once()
            self.assertEqual(tracker.return_value.update.call_count, cam.read.call_count)
        self.assertLess(len(frames), len(calls) * .7)
        self.assertEqual(frames[0][1:], (None, 0, None, False))
        self.assertIn((None, None, 0, None, False), frames)
        self.assertEqual({f[2] for f in frames}, set(range(7)))
        self.assertEqual({f[0] for f in frames if f[0]}, {((240, 320, 3), np.dtype('uint8'), True)})
        self.assertTrue(all(d is None for _, d, step, _, _ in frames if step == 0))
        diagonal = [(d, r) for _, d, step, r, _ in frames if step == 2]
        self.assertTrue(all(r > 0 for _, r in diagonal))
        self.assertTrue(any(y < -4 and p > 3 for (y, p), _ in diagonal))
        self.assertTrue(np.all(gray == 125))

    def test_preview_relative_to_tilted_camera(self):
        guide = cal.Guide()
        guide.center = cv.Rodrigues(np.radians([18., 0., 0.]))[0]
        pose = Pose(guide.center @ cv.Rodrigues(np.radians([0., 8., 0.]))[0],
                    np.array([[220., 220.]]), (100, 100, 200, 200))
        image = np.zeros((480, 640), np.uint8)
        rgb, direction, *_ = cal._preview_frame(image, pose, guide)
        np.testing.assert_allclose(direction, (8., 0.), atol=1e-6)
        self.assertTrue(rgb[50:].any())
        self.assertIsNone(cal._preview_frame(image, Pose(), guide)[1])

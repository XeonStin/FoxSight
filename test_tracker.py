import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from benchmark import metrics, run_one
from recording import Recording, times, live
from queue import Queue
from tracking import Pose
from smoothing import Filters
from tracking import Tracker, FACE, intrinsics, angles, neutral


class StubModel:
    def __init__(self, *args):
        self.r = np.zeros(3)

    def predict(self, gray, box):
        points = cv.projectPoints(FACE, self.r, np.array([0., 0., 450.]), intrinsics(640, 480), None)[0]
        return points.reshape(-1, 2).astype('f'), .95


class TestTracker(unittest.TestCase):
    def test_angles(self):
        with patch.dict('sys.modules', {'landmarks': type('Module', (), {'Landmarks': StubModel})}):
            tracker = Tracker()
        tracker.detect = lambda gray: np.array([230., 100., 180., 240.])
        gray = np.zeros((480,640), np.uint8)
        for axis, expected in [(0, [0,20,0]), (1, [-20,0,0]), (2, [0,0,20])]:
            tracker.landmarker.r = np.eye(3)[axis] * np.radians(20.)
            pose = tracker.update(gray, axis)
            np.testing.assert_allclose(angles(pose.rotation), expected, atol=.05)
            np.testing.assert_allclose(angles(pose.rotation, pose.rotation), 0, atol=.01)
        tracker.detect = lambda gray: None
        self.assertIsNone(tracker.update(gray, 4.).rotation)
        self.assertIsNone(tracker.pts)

    def test_tilted_camera_does_not_turn_yaw_into_roll(self):
        center = cv.Rodrigues(np.radians([-16., 5., -4.]))[0]
        for yaw, pitch, roll in [(45, 0, 0), (-45, 0, 0), (30, -15, 12), (0, 0, 45)]:
            ry = cv.Rodrigues(np.radians([0., -yaw, 0.]))[0]
            rx = cv.Rodrigues(np.radians([pitch, 0., 0.]))[0]
            rz = cv.Rodrigues(np.radians([0., 0., roll]))[0]
            np.testing.assert_allclose(angles(center @ ry @ rx @ rz, center), [yaw, pitch, roll], atol=1e-6)

    def test_ripple_and_small_motion(self):
        bank = Filters()
        values = [bank.step(i / 60, [.6*np.sin(i*2*np.pi/3), .25 if i > 120 else 0., 0.])[2]
                  for i in range(241)]
        self.assertLess(np.std(np.array(values)[90:,0]), .01)
        self.assertAlmostEqual(values[-1][1], .25, places=3)

    def test_center_rejection(self):
        with self.assertRaises(ValueError):
            neutral([np.eye(3)]*5, 120)
        turn = cv.Rodrigues(np.array([.4, 0., 0.]))[0]
        with self.assertRaises(ValueError):
            neutral([np.eye(3), turn]*60, 120)
        np.testing.assert_allclose(neutral([turn]*120, 120), turn, atol=1e-8)

    def test_filter_noise_lag_and_recovery(self):
        rng = np.random.default_rng(32)
        bank = Filters()
        t = np.arange(3601)/60
        trajectory = np.where((t > 10) & (t < 54), 25*np.sin(2*t), 0)
        output = np.array([bank.step(ts, rng.normal(0, .4, 3) + value) for ts, value in zip(t, trajectory)])
        result = metrics(t, output)
        for name in ('ema', 'one_euro', 'kalman'):
            self.assertLess(max(result[name]['jitter_deg']), .33)
            self.assertTrue(0 <= result[name]['lag_ms'] < 120)
        np.testing.assert_allclose(bank.step(61., [5,5,5]), 5)

    def test_guided_capture(self):
        commands, stop, draw = Queue(), Event(), Event()
        draw.set()
        class UI:
            locked = False
            session = None
            def frame(self, *args):
                pass
            def event(self, kind, value):
                if kind == 'ready':
                    commands.put('center')
                elif kind == 'centered':
                    commands.put('record')
                elif kind == 'session':
                    self.session = value

        def source(queue, stop, request):
            gray = np.full((480,640), 123, np.uint8)
            for i in range(700):
                if stop.is_set():
                    break
                queue.put((i / 10, gray, {}, {} if request.is_set() else None), timeout=1)
        ui = UI()
        with TemporaryDirectory() as folder, patch('recording.DATA', Path(folder)), \
                patch('recording.read_camera', source), patch('recording.Tracker') as tracker, \
                patch('recording.overlay', lambda g, *args: g):
            tracker.return_value.update.return_value = Pose(rotation=np.eye(3))
            live(ui, commands, stop, draw)
            self.assertTrue(json.loads((ui.session / 'session.json').read_text(encoding='utf8'))['complete'])
            self.assertAlmostEqual(times(ui.session)[-1], 60., delta=.11)

    def test_record_export(self):
        with TemporaryDirectory() as folder, patch('recording.DATA', Path(folder)):
            r = Recording({}, {}, np.eye(3))
            gray = np.random.default_rng(5).integers(0, 255, (480, 640), dtype=np.uint8)
            for k in range(48):
                r.append(2 + k / 60, gray)
            r.close(False)
            self.assertFalse(json.loads((r.folder / 'session.json').read_text(encoding='utf8'))['complete'])
            ts = np.array(times(r.folder))
            np.testing.assert_allclose(ts, np.arange(48)/60, atol=1e-8)
            with patch.dict('sys.modules', {'landmarks': type('Module', (), {'Landmarks': StubModel})}), patch.object(Tracker,'detect',return_value=np.array([230.,100.,180.,240.])):
                stats = run_one(r.folder, r.folder, ts, 'osf', 'cpu', lambda s: None, Event())
            self.assertEqual(stats['lost_pct'], 0.)
            self.assertLess(stats['inference_count'], 12)
            with (r.folder / 'angles.csv').open(encoding='utf8') as csv_file:
                rows = np.genfromtxt(csv_file, names=True, delimiter=',', dtype=None, encoding='utf8')
            self.assertGreater(rows['detected'].sum(), 1)
            # Initialization needs both stages; periodic work should be staggered.
            self.assertFalse(np.any((rows['source'][1:] == 'model') & (rows['detected'][1:] == 1)))
            for filename in ('angles.csv', 'angles.png', 'overlay.avi'):
                self.assertGreater((r.folder / filename).stat().st_size, 500)
            cap = cv.VideoCapture(str(r.folder / 'overlay.avi'))
            self.assertEqual(int(cap.get(cv.CAP_PROP_FRAME_COUNT)), len(ts))
            cap.release()


if __name__ == '__main__':
    cv.setNumThreads(1)
    unittest.main()

"""Simulated Windows devices only. No video streams, even on a camera-equipped PC."""
from queue import Queue
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import cameras
import flight
from tracking import Pose


def entry(index, path, name='USB'):
    return SimpleNamespace(index=index, path=path, name=name, vid=None, pid=None)


class Capture:
    def __init__(self):
        self.source = Queue()
        self.calls = []
        self.released = Event()

    def isOpened(self):
        return True

    def set(self, key, value):
        self.calls.append((key, value))
        return False  # Device does not accept driver changes.

    def read(self):
        frame = self.source.get(timeout=2.)
        return frame is not None, frame

    def release(self):
        self.released.set()


class CameraTests(unittest.TestCase):
    def test_enum_stable_across_reorder_and_disconnect(self):
        items = [entry(0, 'path-1'), entry(1, 'path-2')]
        with patch('cv2_enumerate_cameras.enumerate_cameras', side_effect=lambda api: items), \
                patch('cameras.Webcam') as webcam, patch('cv2.VideoCapture') as capture:
            first = cameras.devices()
            self.assertEqual(5, len({d.id for d in first}))
            self.assertNotIn('path-1', first[0].id)
            items[:] = [entry(0, 'path-2'), entry(1, 'path-1')]
            cameras.open_camera(first[0].id)
            selected = webcam.call_args.args[0]
            self.assertEqual((selected.index, selected.backend), (1, cv.CAP_DSHOW))
            items.pop()
            with self.assertRaises(cameras.CameraError):
                cameras.open_camera(first[0].id)
            webcam.assert_called_once()
            capture.assert_not_called()

    def test_ps3_does_not_enumerate_webcams(self):
        with patch('camera.Camera') as old, patch('cameras.devices') as enum:
            self.assertIs(cameras.open_camera(), old.return_value)
            enum.assert_not_called()

    def test_aspect_and_color(self):
        for shape in [(720, 1280, 3), (640, 480, 4), (240, 320), (480, 640)]:
            image = np.zeros(shape, np.uint8)
            if shape[0] == 720:
                image[:, 160:1120, 2] = 255
                expected = 76
            elif shape[0] == 640:
                image[140:500] = 110
                expected = 110
            else:
                expected = 0
            result = cameras.gray_frame(image)
            self.assertEqual(result.shape, (480, 640))
            self.assertTrue(result.flags.c_contiguous)
            self.assertTrue((result == expected).all())
        with self.assertRaises(cameras.CameraError):
            cameras.gray_frame(np.zeros((480, 640, 2), np.uint8))

    def test_latest_timeout_and_unplug(self):
        device = cameras.Device('mock', 'mock', 2, cv.CAP_MSMF)
        cap = Capture()
        with patch('cv2.VideoCapture', return_value=cap) as open_device:
            with cameras.Webcam(device) as webcam:
                with self.assertRaises(cameras.CameraTimeoutError):
                    webcam.read(timeout=.005)
                for i in range(3):
                    cap.source.put(np.full((360,640,3), i, np.uint8))
                with webcam.condition:
                    self.assertTrue(webcam.condition.wait_for(lambda: len(webcam.times) == 3, 1.))
                self.assertTrue((webcam.read() == 2).all())
                self.assertEqual(webcam.info['source_height'], 360)
                self.assertIsNotNone(webcam.frame_time)
                cap.source.put(None)
                with self.assertRaises(cameras.CameraError):
                    webcam.read()
            self.assertTrue(cap.released.is_set())
            self.assertFalse(webcam.worker.is_alive())
            open_device.assert_called_once_with(2, cv.CAP_MSMF)
            self.assertNotIn(cv.CAP_PROP_EXPOSURE, dict(cap.calls))

    def test_cancel_while_loading_does_not_open_camera(self):
        stop = Event()
        with patch('flight.Tracker', side_effect=lambda *args: stop.set()), \
                patch('cameras.open_camera') as factory, patch('flight.socket.socket') as sock:
            flight.fly(None, Queue(), stop, Event(), 4242, (-1, 1, 1), 'one_euro')
            factory.assert_not_called()
            sock.assert_not_called()

    def test_cancel_during_warmup_skips_ready_but_checks_release(self):
        stop = Event()
        with patch('flight.Tracker'), patch('cameras.open_camera') as factory, \
                patch('flight.socket.socket') as sock:
            camera = factory.return_value.__enter__.return_value
            camera.lock.side_effect = stop.set
            flight.fly(None, Queue(), stop, Event(), 4242, (-1, 1, 1), 'one_euro')
            factory.return_value.__exit__.assert_called_once()
            sock.return_value.sendto.assert_not_called()

    def test_handoff_requires_release_on_capture_thread(self):
        device = cameras.Device('mock', 'mock', 0, cv.CAP_DSHOW)
        for blocked in (True, False):
            cap = Capture()
            releasing, finish = Event(), Event()

            def release():
                releasing.set()
                if blocked:
                    finish.wait(3.)
                else:
                    raise OSError('driver release failed')

            cap.source.put(None)
            with patch('cv2.VideoCapture', return_value=cap), patch.object(cap, 'release', release):
                webcam = cameras.Webcam(device)
                try:
                    self.assertTrue(releasing.wait(1.))
                    with self.assertRaisesRegex(cameras.CameraError, '尚未释放' if blocked else '释放失败'):
                        with webcam:
                            pass
                finally:
                    finish.set()
                    webcam.worker.join(1.)
                self.assertFalse(webcam.worker.is_alive())

    def test_frame_rates_and_recenter(self):
        for fps in (15, 24, 30, 60):
            with self.subTest(fps=fps):
                control = flight.FlightPose()
                control.calibrate(0.)
                for i in range(2*fps+1):
                    control.update(i/fps, np.eye(3))
                self.assertIsNotNone(control.center)
                control.calibrate(3.)
                rotation = cv.Rodrigues(np.radians([0., 8., 0.]))[0]
                for i in range(fps+1):
                    control.update(3. + i/fps, rotation)
                    if control.since is None:
                        break
                np.testing.assert_allclose(control.center, rotation, atol=1.e-6)
                self.assertLessEqual(i/fps, .65)
                if fps == 60:
                    self.assertLessEqual(i/fps, .47)
                buf = flight.PoseBuffer()
                buf.set_rate(fps)
                if fps == 60:
                    self.assertEqual(buf.delay, .023)
                frame = 0
                for tick in range(120):
                    now = tick / 120.
                    while frame / fps <= now:
                        buf.add(frame/fps, np.full(3, frame/fps))
                        frame += 1
                    self.assertAlmostEqual(buf.at(now)[0], max(0., now-buf.delay))
                self.assertAlmostEqual(buf.at(5.)[0], (frame-1)/fps)

    def test_exposure_rate_change_never_rewinds(self):
        buf = flight.PoseBuffer()
        buf.set_rate(30.)
        values = []
        for tick in range(360):
            if tick == 120:
                buf.set_rate(15.)
            if tick == 240:
                self.assertAlmostEqual(buf.delay, 1/15. + .007)
                buf.set_rate(60.)
            if tick % (4 if tick < 120 else 8 if tick < 240 else 2) == 0:
                buf.add(tick/120., np.full(3, tick/120.))
            values.append(buf.at(tick/120.)[0])
        self.assertTrue((np.diff(values) >= 0.).all())
        self.assertAlmostEqual(buf.delay, .023)

    def test_webcam_clock_and_cleanup(self):
        stop, commands = Event(), Queue()
        commands.put('center')
        with patch('cameras.open_camera') as factory, patch('flight.PacedOutput') as sender, \
                patch('flight.perf_counter', return_value=0.), patch('flight.Tracker') as tracker:
            webcam = factory.return_value.__enter__.return_value
            webcam.lock.return_value = {'status': 'driver', 'fps': 30.}
            webcam.frame_time = 0.
            def read(timeout):
                webcam.frame_time += 1/30.
                if webcam.frame_time > 2.6:
                    stop.set()
            webcam.read.side_effect = read
            tracker.return_value.update.return_value = Pose(rotation=np.eye(3))
            flight.fly(SimpleNamespace(event=lambda *args: None), commands, stop, Event(), 12345,
                       flight.DEFAULT_SIGNS, 'one_euro', 'selected')
            factory.assert_called_once_with('selected')
            rates = sender.return_value.buffer.set_rate.call_args_list
            self.assertEqual(rates[0].args, (30.,))
            self.assertGreaterEqual(len(rates), 3)
            self.assertAlmostEqual(rates[-1].args[0], 30.)
            self.assertGreater(sender.return_value.submit.call_count, 10)
            sender.return_value.close.assert_called_once()
            factory.return_value.__exit__.assert_called_once()

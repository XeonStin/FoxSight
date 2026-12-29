"""Offline perspective and game-output equivalence checks."""
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

import flight
from opentrack_profile import CURVES
from scene import Scene, map_angles


class SharedOutputTests(unittest.TestCase):
    def test_observer_matches_game_packets_and_final_zero(self):
        for signs in [(-1, 1, 1), (1, -1, -1)]:
            with patch('flight.socket.socket') as socket:
                values = []
                out = flight.Output(4242, signs, observer=lambda *v: values.append(v))
                out.send([17, -9, 0])
                for bad in (np.nan, np.inf, -np.inf):
                    with self.assertRaises(ValueError):
                        out.send([1., bad, 0.])
                out.close()
                socket.assert_called_once()
                packets = [call.args[0] for call in socket.return_value.sendto.call_args_list]
                self.assertEqual(len(packets), 2)
                self.assertEqual(packets[-1], bytes(48))
                self.assertEqual(values, [flight.PACKET.unpack(p)[3:5] for p in packets])
                self.assertEqual(values[0], (17 * signs[0], -9 * signs[1]))

    def test_paced_observer_samples_after_interpolation(self):
        values, ready = [], Event()

        def receive(yaw, pitch):
            values.append((yaw, pitch))
            ready.set()

        with patch('flight.socket.socket') as socket:
            out = flight.PacedOutput(4242, (-1, 1, 1), observer=receive)
            out.buffer.add(10., np.array([2., 4., 0.]))
            with patch('flight.perf_counter', return_value=10.01 + out.buffer.DELAY):
                try:
                    out.submit(10.02, np.array([8., 12., 0.]))
                    self.assertTrue(ready.wait(1.))
                finally:
                    out.close()
            self.assertFalse(out.worker.is_alive())
            self.assertGreaterEqual(len(values), 2)
            self.assertEqual(len(values), socket.return_value.sendto.call_count)
            self.assertEqual(values[-1], (0., 0.))
            for sample in values[:-1]:
                np.testing.assert_allclose(sample, (-5., 8.))

    def test_failed_observer_does_not_interrupt_game(self):
        def fail(*args):
            raise RuntimeError('display unavailable')

        with patch('flight.socket.socket') as socket:
            out = flight.Output(4242, (1, 1, 1), observer=fail)
            out.send([1, 2, 0])
            out.send([3, 4, 0])
            out.close()
            self.assertEqual(socket.return_value.sendto.call_count, 3)
            self.assertEqual(socket.return_value.sendto.call_args.args[0], bytes(48))
            socket.return_value.close.assert_called_once()

    def test_failed_send_does_not_publish_a_fake_pose(self):
        with patch('flight.socket.socket') as socket:
            socket.return_value.sendto.side_effect = OSError('send failed')
            out = flight.Output(4242, (1, 1, 1), observer=self.fail)
            with self.assertRaises(OSError):
                out.send([2, 3, 0])
            self.assertEqual(out.sent, 0)
            self.assertIsNotNone(out.observer)
            out.close()


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()

    @classmethod
    def tearDownClass(cls):
        del cls.scene

    def test_example_linear_gain_symmetry_and_limits(self):
        yaw_in, yaw_out = CURVES['yaw'][-1]
        pitch_in, pitch_out = CURVES['pitch'][-1]
        for fraction in np.linspace(-1., 1., 41):
            view = map_angles(fraction * yaw_in, -fraction * pitch_in)
            np.testing.assert_allclose(view, (fraction * yaw_out, -fraction * pitch_out))
        self.assertEqual(map_angles(-75., 80.), (-180., 90.))
        self.assertEqual(map_angles(75., -80.), (180., -90.))

    def test_real_views_poles_and_meridian(self):
        render = self.scene.render
        front = render(0, 0, 90, 640, 360)
        for yaw, pitch in [(90, 0), (-90, 0), (180, 0), (0, 35), (0, -90), (0, 90)]:
            frame = render(yaw, pitch, 90, 640, 360)
            self.assertEqual(frame.shape, (360, 640, 3))
            self.assertEqual(frame.dtype, np.uint8)
            self.assertGreater(frame.std(), 10)
            self.assertGreater(np.abs(front.astype(float) - frame).mean(), 15)
        for pitch in (-90, -65, 0, 63, 90):
            a = render(-180, pitch, 110, 641, 359)
            np.testing.assert_array_equal(a, render(180, pitch, 110, 641, 359))
            b = render(179.99, pitch, 110, 641, 359)
            self.assertLess(np.abs(a.astype(float) - b).mean(), 2.)
        np.testing.assert_array_equal(front, render(0, 0, 90, 640, 360))

    def test_ray_direction_and_horizontal_fov(self):
        # At a quarter screen from centre the ray is atan(tan(fov / 2) / 2).
        # Inspect the map rather than estimating angles from mountain colours.
        s = self.scene
        h, w = s.image.shape[:2]
        for fov in (65, 90, 110):
            s.render(0., 0., fov, 801, 401)
            offset = np.degrees(np.arctan(np.tan(np.radians(fov / 2)) * 400 / 801))
            self.assertAlmostEqual(s.u[200, 600] * 360 / w, offset, delta=.01)
            self.assertAlmostEqual(s.u[200, 200] * 360 / w, -offset, delta=.01)
            s.render(30., 21., fov, 801, 401)
            self.assertAlmostEqual(s.v[200, 400] * 180 / h - 90, 21., delta=.01)
        frame = s.render(90., 0., 90, 801, 401)
        np.testing.assert_allclose(frame[200, 400], s.image[h//2, w*3//4], atol=1)

    def test_widescreen_bounds_projection_work(self):
        frame = self.scene.render(-62, 33, 80, 2048, 1013)
        self.assertEqual(frame.shape, (1013, 2048, 3))
        self.assertLess(self.scene.u.size, 725_000)

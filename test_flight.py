import os
import sys
import socket
import struct
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from time import perf_counter, process_time, sleep
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import flight
from flight import FlightPose, Output
from tracking import Pose


def rotate(yaw):
    return cv.Rodrigues(np.radians([0., -yaw, 0.]))[0]


def centered(name=flight.DEFAULT_FILTER):
    control = FlightPose(name)
    control.calibrate(0.)
    for i in range(121):
        control.update(i/60, np.eye(3))
    assert control.center is not None
    return control


class FlightTests(unittest.TestCase):
    def test_distributed_profile(self):
        from tempfile import TemporaryDirectory
        import opentrack_profile

        sample = Path(__file__).with_name('DCS-FoxSight.ini').read_text(encoding='ascii')
        self.assertEqual(sample, opentrack_profile.profile())
        for axis in ('x', 'y', 'z', 'roll'):
            self.assertIn(f'{axis}-source-index=6\n', sample)
        self.assertNotIn('[spline-roll]', sample)
        with TemporaryDirectory() as folder:
            dest = opentrack_profile.install(folder)
            self.assertEqual(dest.name, 'DCS-FoxSight.ini')
            with self.assertRaises(FileExistsError):
                opentrack_profile.install(folder)

    def test_local_packet_and_stop(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(('127.0.0.1', 0))
            receiver.settimeout(1.)
            out = Output(receiver.getsockname()[1], (-1, 1, -1))
            out.send([10., 20., 30.])
            with self.assertRaises(ValueError):
                out.send([1., np.nan, 2.])
            out.close()
            packet, sender = receiver.recvfrom(1024)
            self.assertEqual(sender[0], '127.0.0.1')
            self.assertEqual(struct.unpack('<6d', packet), (0, 0, 0, -10, 20, -30))
            self.assertEqual(receiver.recv(1024), bytes(48))

    def test_calibrate_failure_and_retry(self):
        control = FlightPose()
        self.assertIsNone(control.update(0., rotate(20))[0])
        control.calibrate(1.)
        for i in range(125):
            self.assertIsNone(control.update(1. + i/60, None)[0])
        self.assertTrue(control.notice)
        control = centered()
        control.calibrate(2.1)
        for i in range(30):
            control.update(2.1 + i/60, None)
        self.assertTrue(control.notice)
        np.testing.assert_allclose(control.center, np.eye(3))
        control.calibrate(3.)
        for i in range(31):
            control.update(3. + i/60, rotate(12.))
        np.testing.assert_allclose(control.center, rotate(12.), atol=1e-6)

    def test_pause_loss_and_recovery(self):
        control = centered()
        for i in range(60):
            view = control.update(2. + (i+1)/60, rotate(30))[0]
        self.assertGreater(view[0], 29.)
        np.testing.assert_allclose(control.update(3.2, None)[0], view)
        self.assertAlmostEqual(control.update(3.625, None)[0][0], view[0]/2)
        np.testing.assert_allclose(control.update(4., None)[0], 0.)
        np.testing.assert_allclose(control.update(4.1, rotate(-30))[0], 0.)
        for i in range(1, 15):
            view = control.update(4.1 + i/60, rotate(-30))[0]
        self.assertAlmostEqual(view[0], -30., places=3)
        control.toggle()
        np.testing.assert_allclose(control.update(7., None)[0], view)
        control.toggle()
        np.testing.assert_allclose(control.update(7.2, rotate(20))[0], view)
        control.update(7.22, rotate(20))
        self.assertAlmostEqual(control.update(7.36, rotate(20))[0][0], 20., places=3)

    def test_filters_and_stop_without_pullback(self):
        control = FlightPose()
        for name in flight.FILTER_LABELS:
            control.set_filter(name)
            for i in range(120):
                out = control.filter(i/60., np.ones(3) * 15.)
                np.testing.assert_allclose(out, 15.)
        control.set_filter(flight.DEFAULT_FILTER)
        x = np.array([control.filter(i/60., np.full(3, 5. if i >= 60 else 0.)) for i in range(240)])
        self.assertGreater(x[66,0], 4.5)
        self.assertTrue((np.diff(x, axis=0) >= -1e-9).all())
        self.assertLessEqual(x.max(), 5.)

    def test_noisy_turn_stops(self):
        for goal in [0, -15, 15, -25, 25, -35, 35]:
            with self.subTest(goal=goal):
                control = centered()
                start = -25 if goal == 0 else 0
                yaw = np.r_[np.full(30, start), np.linspace(start, goal, 10), np.full(100, goal)]
                travel = np.diff(yaw, prepend=start)
                i = np.arange(len(yaw))
                noise = np.random.default_rng(20).normal(0, .3, len(i))
                noise += .45 * np.sin(2 * np.pi * i / 3) + .85 * ((i // 8) % 2 - .5)
                noise[:40] = 0.
                noise[[43, 55, 72]] = [-4., 6., -5.]
                views = np.array([control.update(2. + (j+1)/60, rotate(x), np.array([1.3*dx, 0., 0.]))[0]
                                  for j, (x, dx) in enumerate(zip(yaw + noise, travel))])
                self.assertLess(np.ptp(views[46:, 0]), .85)
                self.assertLess(abs(views[-1, 0] - goal), .65)
                np.testing.assert_allclose(views[:, 1:], 0.)

    def test_all_filters_hold_off_center_and_reacquire(self):
        for name in flight.FILTER_LABELS:
            with self.subTest(name=name):
                control = centered()
                control.set_filter(name)
                for i in range(30):
                    control.update(2. + (i+1)/60, rotate(-25.), np.zeros(3))
                for i in range(120):
                    noise = 5. if i == 40 else (1.3 if (i // 8) % 2 else -.7)
                    motion = np.full(3, (-1)**i * .045)
                    view = control.update(2.5 + (i+1)/60, rotate(-25. + noise), motion)[0]
                    self.assertAlmostEqual(view[0], -25., places=5)
                control.update(4.52, None)
                for i in range(15):
                    view = control.update(4.54 + i/60, rotate(15.), np.zeros(3))[0]
                self.assertAlmostEqual(view[0], 15., places=5)

    def test_small_correction_and_fast_reversal(self):
        self.check_reversal('flight_lp')

    def test_default_one_euro_response(self):
        self.assertEqual(FlightPose().name, 'one_euro')
        self.check_reversal(flight.DEFAULT_FILTER)

    def check_reversal(self, name):
        for goal in [1., -2.]:
            control = centered(name)
            trace = np.r_[np.zeros(30), np.linspace(0., goal, 12), np.full(30, goal),
                          np.linspace(goal, 30., 12), np.linspace(30., -30., 15), np.full(40, -30.)]
            views = []
            for i, (yaw, dx) in enumerate(zip(trace, np.diff(trace, prepend=0.))):
                motion = np.array([1.3 * dx, 0., 0.])
                views.append(control.update(2. + (i+1)/60, rotate(yaw), motion)[0][0])
            if name == 'flight_lp':
                self.assertLess(abs(views[71] - goal), .3)
            else:
                # One Euro trades small-step amplitude for stronger low-speed smoothing.
                self.assertGreater(views[71] / goal, .5)
                self.assertLessEqual(views[71] / goal, 1.)
                self.assertTrue((np.diff(views[:72]) * goal >= -1e-9).all())
            self.assertGreater(views[83], 27.)
            self.assertLess(views[93], -4.)
            self.assertLess(abs(views[-1] + 30.), .7)

    def test_continuous_turn_with_landmark_corrections(self):
        for direction in (-1, 1):
            control = centered()
            views = []
            for i in range(135):
                noise = .35 * np.sin(2*np.pi*i/3) + .7 * ((i//8) % 2 - .5)
                yaw = direction * (.35 * i + noise)
                dx = 0. if i % 24 in (5, 6, 7) else direction * .455
                view, _ = control.update(2. + (i+1)/60, rotate(yaw), np.array([dx, 0., 0.]))
                views.append(view[0])
            speed = direction * np.diff(views[20:]) * 60
            self.assertGreater(speed.min(), 3.)
            self.assertAlmostEqual(speed.mean(), 21., delta=1.)
            self.assertLess(np.sqrt(np.mean(np.diff(speed)**2)), 8.)
            self.assertLess(np.percentile(abs(np.diff(speed)), 95), 15.)

    def test_motion_limits_ramp_stop_and_reverse(self):
        limits = flight.MotionLimits()
        velocity = accel = np.zeros(2)
        for dt in [.008, .012, .016, .020, .017, .016, .016]:
            step = limits.apply(np.array([30., 30., 0.]), dt)
            speed = step[:2] / dt
            change = (speed - velocity) / dt
            self.assertLessEqual(np.linalg.norm(speed / limits.SPEED), 1.000001)
            self.assertTrue((change <= np.array(limits.ACCEL) + 1.e-6).all())
            self.assertTrue((change - accel <= np.array(limits.JERK) * dt + 1.e-6).all())
            velocity, accel = speed, change
        np.testing.assert_array_equal(limits.apply(np.zeros(3), .016), 0.)
        limits.apply(np.ones(3), .016)
        reverse = limits.apply(np.array([-.1, -.2, 0.]), .016)
        self.assertTrue((reverse[:2] < 0.).all())
        self.assertTrue((reverse[:2] >= [-.1, -.2]).all())

    def test_one_euro_pan_rejects_false_pitch_but_allows_nod(self):
        for sign in (-1., 1.):
            for nod in (False, True):
                with self.subTest(sign=sign, nod=nod):
                    control = centered()
                    control.set_filter('one_euro')
                    views = []
                    for i in range(120):
                        yaw = sign * np.clip(i - 30, 0, 10) * 3.5
                        dx = sign * 4. if 30 < i <= 40 else 0.
                        if nod:
                            pitch = np.clip(i - 40, 0, 10) * 1.5
                            dy = 2. if 40 < i <= 50 else 0.
                        else:
                            # A bad estimate persists beyond the initial guard time.
                            pitch = 14. if 41 <= i < 71 else 0.
                            dy = 0.
                        rotation = rotate(yaw) @ cv.Rodrigues(np.radians([pitch, 0., 0.]))[0]
                        motion = np.array([dx, dy, 0.])
                        views.append(control.update(2. + (i+1)/60, rotation, motion)[0])
                    views = np.array(views)
                    self.assertGreater(sign * views[-1, 0], 34.)
                    if nod:
                        self.assertGreater(views[55, 1], 13.)
                        self.assertGreater(views[-1, 1], 14.)
                    else:
                        self.assertLess(abs(views[:, 1]).max(), 1.5)
                        self.assertLess(abs(views[-1, 1]), .8)

    def test_stationary_relocalisation_after_fast_stop(self):
        for name in flight.FILTER_LABELS:
            with self.subTest(name=name):
                control = centered()
                control.set_filter(name)
                views = []
                for i in range(130):
                    yaw = 3.5 * np.clip(i-30, 0, 10)
                    # Model moves and returns, but the image is stationary.
                    yaw += 6. if 46 <= i < 78 else 0.
                    dx = 4.55 if 30 < i <= 40 else (-1)**i * .035
                    motion = None if i == 55 else np.array([dx, 0., 0.])
                    views.append(control.update(2. + (i+1)/60, rotate(yaw), motion)[0][0])
                self.assertAlmostEqual(views[45], 35., delta=.8)
                self.assertLess(np.ptp(views[45:]), .01)

    def test_stop_then_fine_adjustment_with_persistent_bias(self):
        for bias in (-6., 6.):
            for goal in (-1., 1.):
                with self.subTest(bias=bias, goal=goal):
                    control = centered()
                    control.set_filter('one_euro')
                    views = []
                    for i in range(145):
                        yaw = 3.5 * np.clip(i-30, 0, 10) + goal * np.clip((i-90)/12, 0., 1.)
                        yaw += bias if i >= 46 else 0.
                        dx = 4.55 if 30 < i <= 40 else 1.3*goal/12 if 90 < i <= 102 else 0.
                        views.append(control.update(2. + (i+1)/60, rotate(yaw), np.array([dx, 0., 0.]))[0][0])
                    self.assertLess(np.ptp(views[45:90]), .01)
                    self.assertLess(abs(np.diff(views[89:])).max(), .25)
                    self.assertAlmostEqual(views[-1] - views[89], goal, delta=.45)

    def test_diagonal_fine_control(self):
        self.check_diagonal('flight_lp')

    def test_default_diagonal_cruise(self):
        self.check_diagonal(flight.DEFAULT_FILTER)

    def check_diagonal(self, name):
        for vector in [(1., .25), (1., 1.), (-.4, 1.), (-1., -.5)]:
            with self.subTest(vector=vector):
                control = centered(name)
                heading = np.array(vector) / np.linalg.norm(vector)
                normal = np.array([-heading[1], heading[0]])
                views = []
                for i in range(120):
                    # 3 deg/s, with independent ripple and landmark refreshes.
                    yaw, pitch = heading * i * .05
                    yaw += .45*np.sin(2*np.pi*i/3) + .6*((i//8)%2 - .5)
                    pitch += .4*np.cos(2*np.pi*i/3) + .7*((i//7)%2 - .5)
                    rotation = rotate(yaw) @ cv.Rodrigues(np.radians([pitch, 0., 0.]))[0]
                    motion = np.r_[heading * .05 / [.68, .52], 0.]
                    views.append(control.update(2. + (i+1)/60, rotation, motion)[0][:2])
                path = np.array(views)[30:]
                along = path @ heading
                if name == 'flight_lp':
                    self.assertGreater(along[-1], 5.4)
                else:
                    # Check cruising speed separately from One Euro's start-up lag.
                    self.assertAlmostEqual(along[-1] - along[-61], 3., delta=.25)
                self.assertLess(np.ptp(path @ normal), .25)
                self.assertLess(-np.minimum(np.diff(along), 0.).sum(), .25)

    def test_translation_and_roll_do_not_drive_view(self):
        for name in flight.FILTER_LABELS:
            control = centered()
            control.set_filter(name)
            for i in range(90):
                tilt = cv.Rodrigues(np.radians([0., 0., 25.*np.sin(i/15)]))[0]
                view, _ = control.update(2. + (i+1)/60, tilt, np.array([.5, -.2, .8]))
                np.testing.assert_allclose(view, 0., atol=1.e-9)

    def test_camera_clock_interpolation(self):
        buf = flight.PoseBuffer()
        # Model frames arrive 6 ms late; optical-flow frames take 0.5 ms.
        frame = 0
        for tick in range(1, 150):
            now = tick/120.
            while frame/60. + (.006 if frame % 8 == 0 else .0005) <= now:
                buf.add(frame/60., np.array([frame, -frame, 0.]))
                frame += 1
            expected = max(0., now - buf.DELAY) * 60
            np.testing.assert_allclose(buf.at(now), [expected, -expected, 0.], atol=1.e-10)

    def test_interpolation_stop_reversal_and_reset(self):
        buf = flight.PoseBuffer()
        for t, x in [(0., 0.), (.02, 10.), (.04, 10.), (.06, -5.)]:
            buf.add(t, np.full(3, x))
        for t, expected in [(.01, 5.), (.03, 10.), (.05, 2.5), (.09, -5.)]:
            np.testing.assert_allclose(buf.at(t + buf.DELAY), expected)
        for t, x, reset in [(.5, 10., False), (.51, 7., True), (.49, 4., False)]:
            buf.add(t, np.full(3, x), reset)
            np.testing.assert_allclose(buf.at(t), x)

    def test_paced_stop_and_error(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(('127.0.0.1', 0))
            receiver.settimeout(1.)
            out = flight.PacedOutput(receiver.getsockname()[1], (-1, 1, 1))
            self.assertEqual(out.sent, 0)
            try:
                out.submit(perf_counter(), np.array([4., 5., 6.]))
                for _ in range(3):
                    self.assertEqual(flight.PACKET.unpack(receiver.recv(1024))[3:], (-4., 5., 6.))
            finally:
                out.close()
            self.assertFalse(out.worker.is_alive())
            remaining = [receiver.recv(1024) for _ in range(out.sent - 3)]
            self.assertEqual(remaining[-1], bytes(48))
            self.assertNotIn(bytes(48), remaining[:-1])
        with patch('flight.Output') as sender:
            sender.return_value.send.side_effect = OSError('send failed')
            out = flight.PacedOutput(4242, (1, 1, 1))
            out.submit(perf_counter(), np.ones(3))
            out.worker.join(1.)
            with self.assertRaisesRegex(OSError, 'send failed'):
                out.close()
            sender.return_value.close.assert_called_once()

    def test_background_flight(self):
        commands, stop, preview = Queue(), Event(), Event()
        clock = [0.]
        class Source:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def lock(self): return {'status': 'mock'}
            def read(self, timeout):
                clock[0] += 1/60
                if clock[0] >= 3.:
                    stop.set()
                return None
        class UI:
            def event(self, name, value):
                if name == 'ready': commands.put('center')
            def frame(self, image): raise AssertionError('Preview should be off')
        with patch('camera.Camera', Source), patch('flight.Tracker') as tracker, \
                patch('flight.PacedOutput') as out, patch('flight.perf_counter', side_effect=lambda:clock[0]):
            tracker.return_value.update.return_value = Pose(rotation=np.eye(3))
            flight.fly(UI(), commands, stop, preview, 4242, (1,1,1), 'one_euro')
            submissions = out.return_value.submit.call_args_list
            self.assertTrue(55 <= len(submissions) <= 61)
            self.assertGreaterEqual(submissions[0].args[0], 2.)
            self.assertTrue(submissions[0].kwargs['reset'])
            self.assertFalse(submissions[-1].kwargs['reset'])
            out.return_value.close.assert_called_once()


def check_replay(folder):
    """Run the actual tracking path on recorded frames, sending only to an ephemeral loopback port."""
    import psutil
    from recording import times
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    timestamps = times(folder)
    commands, stop, preview = Queue(), Event(), Event()
    received, arrivals, submitted = [], [], []
    process = psutil.Process()
    rss = []
    class Replay:
        def __enter__(self):
            self.cap = cv.VideoCapture(str(folder/'raw.avi'))
            self.index = 0
            return self
        def __exit__(self, *args): self.cap.release()
        def lock(self):
            self.start = perf_counter() + .02
            return {'status': 'local replay'}
        def read(self, timeout):
            if self.index == len(timestamps):
                stop.set()
                return np.zeros((480, 640), np.uint8)
            ok, image = self.cap.read()
            assert ok, 'Missing video frame'
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            if self.index % 60 == 0:
                rss.append(process.memory_info().rss)
            delay = self.start + timestamps[self.index] - perf_counter()
            self.index += 1
            if delay > 0:
                sleep(delay)
            return gray
    class UI:
        def event(self, name, value):
            if name == 'ready': commands.put('center')
    class MeasuredOutput(flight.PacedOutput):
        def submit(self, t, value, **kwargs):
            submitted.append((t, perf_counter(), value.copy()))
            super().submit(t, value, **kwargs)
    def listen():
        while True:
            try:
                packet = receiver.recv(1024)
            except socket.timeout:
                if done.is_set():
                    return
            else:
                arrivals.append(perf_counter())
                received.append(packet)
    done = Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver, \
            patch('camera.Camera', Replay), patch('flight.PacedOutput', MeasuredOutput):
        receiver.bind(('127.0.0.1', 0))
        receiver.settimeout(.1)
        listener = Thread(target=listen)
        listener.start()
        start, cpu = perf_counter(), process_time()
        try:
            flight.fly(UI(), commands, stop, preview, receiver.getsockname()[1], flight.DEFAULT_SIGNS, flight.DEFAULT_FILTER)
        finally:
            done.set()
            listener.join()
    assert received[-1] == bytes(48)
    data = np.array([flight.PACKET.unpack(packet) for packet in received[:-1]])
    assert np.all(np.isfinite(data)) and np.all(data[:,:3] == 0.)
    assert np.all(data[:, 5] == 0.)
    span = np.ptp(data[:, 3:5], axis=0)
    assert (span > [60, 15]).all()
    assert (span >= .95 * np.ptp([s[2][:2] for s in submitted], axis=0)).all()
    assert abs(len(submitted) - sum(t >= 2. for t in timestamps)) <= 1
    assert 1.9 < len(data) / len(submitted) < 2.1
    print('Recorded frames:', len(timestamps), 'submissions:', len(submitted), 'UDP poses:', len(data),
          'peak-to-peak:', np.ptp(data[:,3:],axis=0))
    print('CPU cores:', (process_time()-cpu)/(perf_counter()-start), 'RSS MiB:', max(rss)/2**20)
    for name, times_s in [('tracking ready', [s[1] for s in submitted]), ('UDP received', arrivals[:-1])]:
        gaps = 1000 * np.diff(times_s)
        print(name, 'Hz', 1000 / gaps.mean(), 'gap ms P1/5/50/95/99/max', np.percentile(gaps, [1,5,50,95,99,100]))
    # Compare the received angles to the actual camera-clock controller samples.
    stamp, _, samples = zip(*submitted)
    for axis in (0, 1):
        errors = [np.mean((np.interp(np.array(arrivals[:-1]) - ms/1000, stamp, np.array(samples)[:,axis])
                           - data[:,axis+3]*flight.DEFAULT_SIGNS[axis])**2) for ms in range(51)]
        print('Controller to UDP axis', axis, 'lag ms:', np.argmin(errors), 'RMSE deg:', np.sqrt(min(errors)))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--replay':
        check_replay(Path(sys.argv[2]))
    else:
        unittest.main()

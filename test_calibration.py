"""Synthetic head motions only; no device, window or flight output is needed."""
from dataclasses import FrozenInstanceError, replace
from functools import lru_cache
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import re
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

import calibration as cal
import flight
import presets
from smoothing import DEFAULT_TUNING, Tuning
from tracking import Pose


YAW_KEYS = ([5, 6.6, 9.5, 10.6, 11.3, 13.6, 15.7, 16.4, 16.6, 19.4, 19.7, 22.4, 23.4],
            [0, 13, -13, 0, 0, 5, 0, 0, 20, 20, -20, -20, 0])
PITCH_KEYS = ([11.3, 13.6, 15.7, 24.4, 26., 27.6], [0, 4, 0, 0, 12, 0])


def make_samples(fps=30, wait=0., noise=0., seed=1234, yaw_keys=None, pitch_keys=None, times=None):
    rng = np.random.default_rng(seed)
    yaw_keys = yaw_keys or YAW_KEYS
    pitch_keys = pitch_keys or PITCH_KEYS
    if times is None:
        times = np.arange((31 + wait) * fps + 1) / fps
    times = np.asarray(times, dtype=float)
    yaw = np.interp(times, np.asarray(yaw_keys[0], float) + wait, yaw_keys[1])
    pitch = np.interp(times, np.asarray(pitch_keys[0], float) + wait, pitch_keys[1])
    flow = np.column_stack((np.diff(yaw, prepend=0.) * 1.4,
                            np.diff(pitch, prepend=0.) * 1.6, np.zeros_like(times)))
    flow[:, :2] += rng.normal(0., noise * .04, (len(times), 2))
    samples = []
    for ts, y, p, motion in zip(times, yaw, pitch, flow):
        y, p = np.array([y, p]) + rng.normal(0., noise, 2)
        rotation = cv.Rodrigues(np.radians([0., -y, 0.]))[0] @ cv.Rodrigues(np.radians([p, 0., 0.]))[0]
        samples.append(cal.Sample(float(ts), rotation, motion))
    return samples


def variable_times(end=31., pattern=(1 / 20, 1 / 45, 1 / 15, 1 / 60, 1 / 24)):
    times, t, i = [], 0., 0
    while t <= end:
        times.append(t)
        t += pattern[i % len(pattern)]
        i += 1
    return np.array(times)


@lru_cache(maxsize=None)
def cached_samples(fps=30, noise=.15):
    return tuple(make_samples(fps=fps, noise=noise))


@lru_cache(maxsize=None)
def cached_recording(fps=30, noise=.15):
    guide = cal.Guide()
    for sample in cached_samples(fps, noise):
        guide.push(sample.t, sample.rotation, sample.motion)
        if guide.done:
            break
    if not guide.done:
        raise AssertionError(guide.hint)
    return guide.recording()


@lru_cache(maxsize=None)
def cached_trial(fps=30, noise=.15):
    return cal.Trial(cached_recording(fps, noise))


@lru_cache(maxsize=None)
def variable_samples(noise=.15):
    return tuple(make_samples(times=variable_times(31.), noise=noise))


def natural_samples(fps=30, direction=(1, 1), amplitude=(4., 3.), residual=(.8, .2),
                    rise=.20, hold=.10, fall=.30, noise=.15, seed=1234):
    """Natural fast-start diagonal with a realistic return residual, then full valid actions."""
    sy, sp = direction
    t0 = 11.0
    t1, t2, t3 = t0 + rise, t0 + rise + hold, t0 + rise + hold + fall
    yaw_keys = (
        [5.0, 6.4, 9.3, 10.4, t0, t1, t2, t3, 12.8, 13.0, 13.25, 15.7, 15.95, 18.8, 19.7, 28.0],
        [0., 13., -13., 0., 0., sy * amplitude[0], sy * amplitude[0], residual[0], residual[0],
         residual[0], 20., 20., -20., -20., residual[0], residual[0]])
    pitch_keys = (
        [5.0, t0, t1, t2, t3, 12.8, 20.4, 20.9, 22.2, 23.7, 28.0],
        [0., 0., sp * amplitude[1], sp * amplitude[1], residual[1], residual[1], residual[1],
         residual[1], 12., residual[1], residual[1]])
    return make_samples(fps=fps, noise=noise, seed=seed, yaw_keys=yaw_keys, pitch_keys=pitch_keys)


def diagonal_retry_samples(wrong='yaw', fps=30, noise=.15):
    """A wrong one-axis attempt followed by a correct diagonal retry, staying on step 3."""
    if wrong == 'yaw':
        wrong_y, wrong_p = (4., 4.), (0., 0.)
    else:
        wrong_y, wrong_p = (.8, .8), (3., 3.)
    yaw_keys = ([5.0, 6.4, 9.3, 10.4, 11.0, 11.2, 11.3, 11.6, 13.5, 13.7, 13.8, 14.1, 16.0],
                [0., 13., -13., 0., 0., wrong_y[0], wrong_y[1], .8, .8, 4.8, 4.8, .8, .8])
    pitch_keys = ([5.0, 11.0, 11.2, 11.3, 11.6, 13.5, 13.7, 13.8, 14.1, 16.0],
                  [0., 0., wrong_p[0], wrong_p[1], .2, .2, 3.2, 3.2, .2, .2])
    return make_samples(fps=fps, noise=noise, yaw_keys=yaw_keys, pitch_keys=pitch_keys)


def diagonal_hint_samples(kind, fps=30, noise=.15):
    """Diagonal attempts that must wait for the return circle or for settling."""
    if kind == 'no_return':
        yaw_keys = ([5.0, 6.4, 9.3, 10.4, 11.0, 11.2, 11.3, 12.5, 12.9, 14.2],
                    [0., 13., -13., 0., 0., 4., 4., 4., .8, .8])
        pitch_keys = ([5.0, 11.0, 11.2, 11.3, 12.5, 12.9, 14.2],
                      [0., 0., 3., 3., 3., .2, .2])
    else:
        yaw_t = [11.7, 11.8, 11.9, 12.0, 12.1, 12.2, 12.3, 12.4, 12.5]
        yaw_keys = ([5.0, 6.4, 9.3, 10.4, 11.0, 11.2, 11.3, 11.6] + yaw_t + [12.6, 13.5, 15.0],
                    [0., 13., -13., 0., 0., 4., 4., .8]
                    + [2.0 if i % 2 == 0 else -.4 for i in range(len(yaw_t))]
                    + [.8, .8, .8])
        pitch_t = [11.7, 11.8, 11.9, 12.0, 12.1, 12.2, 12.3, 12.4, 12.5]
        pitch_keys = ([5.0, 11.0, 11.2, 11.3, 11.6] + pitch_t + [12.6, 13.5, 15.0],
                      [0., 0., 3., 3., .2]
                      + [1.0 if i % 2 == 0 else -.6 for i in range(len(pitch_t))]
                      + [.2, .2, .2])
    return make_samples(fps=fps, noise=noise, yaw_keys=yaw_keys, pitch_keys=pitch_keys)


def piecewise(keys, end):
    times = np.array([k[0] for k in keys], float)
    values = np.array([k[1] for k in keys], float)
    return lambda rel: np.interp(np.clip(rel, 0., end), times, values)


def modified_diagonal(base, yaw_of, pitch_of):
    """Replace only the diagonal action slice of a valid recording with synthetic angles."""
    action = base.actions[2]
    indices = [i for i, s in enumerate(base.samples)
               if action.start - 1e-9 <= s.t <= action.end + 1e-9]
    times = np.array([base.samples[i].t for i in indices])
    yaw = np.asarray(yaw_of(times - times[0]), float)
    pitch = np.asarray(pitch_of(times - times[0]), float)
    flow = np.zeros((len(times), 3))
    flow[1:, 0] = np.diff(yaw) * 1.4
    flow[1:, 1] = np.diff(pitch) * 1.6
    samples = list(base.samples)
    for j, i in enumerate(indices):
        rotation = (cv.Rodrigues(np.radians([0., -yaw[j], 0.]))[0]
                    @ cv.Rodrigues(np.radians([pitch[j], 0., 0.]))[0])
        samples[i] = replace(base.samples[i], rotation=rotation, motion=flow[j])
    return cal.Recording(samples, list(base.actions))


class CalibrationTests(unittest.TestCase):
    def test_rates_actions_and_scoring_quality(self):
        for fps in (15, 24, 30, 60):
            with self.subTest(fps=fps):
                case = cached_trial(fps, .15)
                result = case.replay(DEFAULT_TUNING, Event())
                self.assertAlmostEqual(case.fps, fps, delta=.02)
                self.assertEqual(tuple(a.name for a in case.actions), cal.STEP_NAMES)
                self.assertEqual(len(case.actions), 8)
                self.assertGreater(min(result.retention), .55)
                self.assertTrue(np.isfinite([result.still, result.roughness, result.stop,
                                             result.lag, result.score()]).all())
                # Initial and final still actions must exclude the wait before movement.
                self.assertGreater(case.actions[1].start, case.actions[0].end + .5)
                self.assertGreater(case.actions[5].start, case.actions[4].end + .5)
                zero = case.metrics(np.zeros_like(case.raw))
                self.assertFalse(zero.safe(result))
                self.assertFalse(replace(result, still=result.still + .07).safe(result))
                self.assertFalse(replace(result, roughness=result.roughness + .05).safe(result))
                self.assertFalse(replace(result, stop=result.stop + .13).safe(result))
                self.assertFalse(replace(result, lag=result.lag + 21).safe(result))
                self.assertFalse(replace(result, retention=result.retention * .5).safe(result))
                self.assertFalse(replace(result, stop=result.stop + .4).safe(result))
                self.assertFalse(replace(result, lag=result.lag + 30).safe(result))

    def test_unequal_durations_nonuniform_times_and_interval_exclusion(self):
        case = cal.Trial(variable_samples())
        result = case.replay(DEFAULT_TUNING, Event())
        self.assertEqual(tuple(a.name for a in case.actions), cal.STEP_NAMES)
        self.assertGreater(min(result.retention), .55)
        self.assertGreaterEqual(case.fps, cal.MIN_FPS)
        dt = np.round(np.diff(case.t), 3)
        self.assertGreater(len(set(dt)), 5)
        self.assertGreater(case.actions[1].start, case.actions[0].end + 1.)
        total = sum(a.end - a.start for a in case.actions)
        self.assertLess(total, case.t[-1] - case.t[0] - .5)
        report = cal.analyze(variable_samples(), Event(), lambda *args: None)
        self.assertIn('FPS', report.summary)
        # Waiting samples outside the recorded valid intervals are ignored everywhere.
        base = cal.Trial(cached_recording(30, .15))
        view = base.raw * .9
        expected = base.metrics(view)
        actions = list(base.actions)
        extra = []
        for a, b in zip(actions[:-1], actions[1:]):
            if b.start - a.end > .5:
                mid = (a.end + b.start) / 2
                extra.append(cal.Sample(mid, np.eye(3), np.zeros(3)))
                extra.append(cal.Sample(mid + .02, None, None))
        recording = cal.Recording(list(base.samples) + extra, actions)
        widened = cal.Trial(recording)
        self.assertEqual(len(widened.samples), len(base.samples))
        np.testing.assert_allclose(widened.t, base.t)
        np.testing.assert_allclose(widened.raw, base.raw)
        got = widened.metrics(view)
        for name in ('still', 'roughness', 'stop', 'lag'):
            self.assertAlmostEqual(getattr(got, name), getattr(expected, name))
        np.testing.assert_allclose(got.retention, expected.retention)

    def test_wait_length_between_cues_does_not_change_filter_scores(self):
        original = cached_recording(30, .15)

        def replay_with_gap(seconds):
            frames, actions = [], []
            for action in original.actions:
                offset = actions[-1].end + seconds - action.start if actions else 0.
                actions.append(replace(action, start=action.start + offset, end=action.end + offset,
                                       holds=tuple((a + offset, b + offset) for a, b in action.holds)))
                frames.extend(replace(s, t=s.t + offset) for s in original.samples
                              if action.start <= s.t <= action.end)
            trial = cal.Trial(cal.Recording(frames, actions))
            return trial.replay(DEFAULT_TUNING, Event())

        short, long = replay_with_gap(.10), replay_with_gap(20.)
        for field in ('still', 'roughness', 'stop', 'lag', 'retention'):
            np.testing.assert_allclose(getattr(short, field), getattr(long, field), atol=1e-6)

    def test_replay_uses_real_timestamps_and_waits_as_gaps(self):
        case = cal.Trial(variable_samples())
        seen = []
        original = cal.FlightPose

        class Spy(original):
            def update(self, t, rotation, motion=None):
                seen.append(t)
                return super().update(t, rotation, motion)

        with patch.object(cal, 'FlightPose', Spy):
            result = case.replay(DEFAULT_TUNING, Event())
        self.assertIsNotNone(result)
        self.assertEqual(len(seen), len(case.samples))
        self.assertEqual(seen[0], 0.)
        np.testing.assert_allclose(np.diff(seen), np.diff(case.t), atol=1e-9)
        self.assertGreater(max(np.diff(seen)), 1.)

    def test_retry_in_capture_clears_event_and_restarts_step(self):
        samples = iter(make_samples(fps=30, wait=2., noise=.15))
        retry = Event()
        triggered = []
        now = [0.]
        updates, texts, records = [], [], []

        def read(timeout):
            sample = next(samples)
            now[0] = sample.t
            camera.frame_time = sample.t + 100
            if sample.t >= 2.0 and not triggered:
                triggered.append(1)
                retry.set()
            return sample

        with patch.object(cal, 'open_camera') as factory, patch.object(cal, 'Tracker') as tracker:
            camera = factory.return_value.__enter__.return_value
            camera.read.side_effect = read
            tracker.return_value.update.side_effect = lambda image, t: Pose(
                rotation=image.rotation, motion=image.motion, confidence=.95)

            def progress(text, fraction):
                texts.append(text)
                updates.append(fraction)
                records.append((now[0], text))

            result = cal.run('mock', Event(), progress, retry=retry)
        self.assertFalse(retry.is_set())
        self.assertIsNotNone(result)
        self.assertIn('FPS', result.summary)
        self.assertTrue(any('重置' in text for text in texts))
        self.assertTrue(np.all(np.diff(updates) >= 0))
        self.assertTrue(triggered)
        # Initial still did not advance at 4 s; it was redone from the retry point.
        accepted = [t for t, text in records if '已识别正视静止' in text]
        self.assertEqual(len(accepted), 1)
        self.assertGreater(accepted[0], 5.8)

    def test_guide_redo_rolls_back_internal_fast_action_and_long_wait_is_bounded(self):
        # Long idle wait before the first movement: buffers stay bounded and the wait is excluded.
        long = make_samples(fps=30, wait=20., noise=.15)
        guide = cal.Guide()
        kept = None
        for sample in long:
            guide.push(sample.t, sample.rotation, sample.motion)
            if 4.5 <= sample.t <= 20.0:
                if kept is None:
                    kept = len(guide.samples)
                    self.assertEqual(guide.step, 1)
                self.assertEqual(len(guide.samples), kept)
                self.assertIsNone(guide.active)
                self.assertLessEqual(len(guide.pre), 512)
                self.assertLessEqual(len(guide.ring), cal.MAX_FRAMES)
            if guide.done:
                break
        self.assertTrue(guide.done)
        self.assertEqual(len(guide.actions), 8)
        self.assertGreater(guide.actions[1].start, 20.)
        recording = guide.recording()
        trial = cal.Trial(recording)
        self.assertTrue(np.isfinite(trial.replay(DEFAULT_TUNING, Event()).score()))

        # A redo while the fast step is half-way removes the already accepted first turn.
        partial = cal.Guide()
        for sample in cached_samples(30, .15):
            partial.push(sample.t, sample.rotation, sample.motion)
            fast = [a for a in partial.actions if a.name == 'fast']
            if len(fast) == 1 and partial.step == 3 and partial.active is None:
                break
        before_actions, before_samples = len(partial.actions), len(partial.samples)
        self.assertEqual(before_actions, 4)
        self.assertTrue(partial.redo())
        self.assertEqual(partial.step, 3)
        self.assertEqual(len(partial.actions), 3)
        self.assertLess(len(partial.samples), before_samples)
        self.assertIn('重置', partial.hint)

    def test_direct_centered_return_passes_guide_and_trial(self):
        direct_yaw = ([5, 6.6, 9.5, 10.6, 11.3, 13.6, 15.7, 16.4, 16.6, 19.4, 19.7, 22.4, 23.4],
                      [0, 13, -13, 0, 0, 5, 0, 0, 20, 20, 0, 0, 0])
        for fps, noise in ((15, .15), (30, .15), (15, .45)):
            with self.subTest(fps=fps, noise=noise):
                samples = make_samples(fps=fps, noise=noise, yaw_keys=direct_yaw)
                guide = cal.Guide()
                for sample in samples:
                    guide.push(sample.t, sample.rotation, sample.motion)
                    if guide.done:
                        break
                self.assertTrue(guide.done, guide.hint)
                recording = guide.recording()
                returns = [a for a in recording.actions if a.name == 'return']
                self.assertEqual(len(returns), 1)
                self.assertGreaterEqual(returns[0].end - returns[0].start, .45)
                report = cal.analyze(recording, Event(), lambda *args: None)
                self.assertIsNotNone(report)

    def test_natural_fast_diagonal_all_directions_rates_and_residual(self):
        self.assertIsNone(cal.Guide().diagonal_radius)
        for fps in (15, 30, 60):
            for direction in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                with self.subTest(fps=fps, direction=direction):
                    samples = natural_samples(fps=fps, direction=direction)
                    guide = cal.Guide()
                    for sample in samples:
                        guide.push(sample.t, sample.rotation, sample.motion)
                        expected = cal.DIAG_CENTER_RADIUS if guide.step == 2 else None
                        self.assertEqual(guide.diagonal_radius, expected)
                        if guide.done:
                            break
                    self.assertTrue(guide.done, guide.hint)
                    self.assertEqual(tuple(a.name for a in guide.actions), cal.STEP_NAMES)
                    diagonal = guide.actions[2]
                    self.assertGreaterEqual(diagonal.end - diagonal.start,
                                            cal.MIN_ACTION_DURATION['diagonal'])
                    trial = cal.Trial(guide.recording())
                    self.assertAlmostEqual(trial.fps, fps, delta=.05)
                    result = trial.replay(DEFAULT_TUNING, Event())
                    self.assertTrue(np.isfinite(result.score()))

    def test_diagonal_live_waits_for_trial_min_duration_and_sample_quality(self):
        for fps in (15, 30, 60):
            with self.subTest(fps=fps):
                samples = natural_samples(fps=fps, rise=.12, hold=0., fall=.12)
                limit = next(i for i, s in enumerate(samples) if s.t > 11.6)
                guide = cal.Guide()
                for sample in samples[:limit]:
                    guide.push(sample.t, sample.rotation, sample.motion)
                # The return is over, but the streaming gate must not accept before
                # Trial's minimum duration and sample quality are both satisfied.
                self.assertEqual(guide.step, 2)
                self.assertIn('停稳', guide.hint)
                for sample in samples[limit:]:
                    guide.push(sample.t, sample.rotation, sample.motion)
                    if guide.done:
                        break
                self.assertTrue(guide.done, guide.hint)
                self.assertGreaterEqual(guide.actions[2].end - guide.actions[2].start,
                                        cal.MIN_ACTION_DURATION['diagonal'])
                self.assertIsNotNone(cal.Trial(samples))

    def test_diagonal_failure_reason_retained_until_retry_and_prior_steps_kept(self):
        for wrong, phrase in (('yaw', '缺少低头或抬头'), ('pitch', '缺少左右转头')):
            with self.subTest(wrong=wrong):
                samples = diagonal_retry_samples(wrong)
                guide = cal.Guide()
                retained = []
                for sample in samples:
                    guide.push(sample.t, sample.rotation, sample.motion)
                    if 12.2 <= sample.t <= 13.4:
                        self.assertEqual(guide.step, 2)
                        self.assertEqual([a.name for a in guide.actions], ['still', 'slow'])
                        retained.append(guide.hint)
                    if guide.step >= 3:
                        break
                self.assertEqual(guide.step, 3)
                self.assertGreater(len(retained), 20)
                self.assertTrue(all(phrase in hint for hint in retained), retained[:5])
                self.assertEqual([a.name for a in guide.actions], ['still', 'slow', 'diagonal'])
                self.assertLess(guide.actions[0].end, 4.5)
                self.assertLess(guide.actions[1].end, 11.0)
                self.assertGreaterEqual(guide.actions[2].end - guide.actions[2].start,
                                        cal.MIN_ACTION_DURATION['diagonal'])

    def test_diagonal_requires_actual_return_to_center_circle_and_settle(self):
        samples = diagonal_hint_samples('no_return')
        guide = cal.Guide()
        waiting, accepted_at = [], None
        for sample in samples:
            guide.push(sample.t, sample.rotation, sample.motion)
            if 12.1 <= sample.t <= 12.55:
                self.assertEqual(guide.step, 2)
                waiting.append(guide.hint)
            if guide.step >= 3:
                accepted_at = sample.t
                break
        self.assertIsNotNone(accepted_at)
        self.assertGreater(accepted_at, 12.9)
        self.assertTrue(any('中心圈' in hint for hint in waiting), waiting[:5])
        self.assertEqual(guide.actions[-1].name, 'diagonal')

        samples = diagonal_hint_samples('settle')
        guide = cal.Guide()
        hints, accepted_at = [], None
        for sample in samples:
            guide.push(sample.t, sample.rotation, sample.motion)
            if 12.0 <= sample.t <= 12.55:
                self.assertEqual(guide.step, 2)
                hints.append(guide.hint)
            if guide.step >= 3:
                accepted_at = sample.t
                break
        self.assertIsNotNone(accepted_at)
        self.assertGreater(accepted_at, 12.55)
        self.assertTrue(any('停稳' in hint for hint in hints), hints[:5])

    def test_diagonal_trial_counterexamples_have_specific_reasons(self):
        base = cached_recording(30, .15)
        total = base.actions[2].end - base.actions[2].start
        wobble = np.linspace(.75, total, 61)[1:]
        wobble_yaw = [(0., 0.), (.3, 4.), (.4, 4.), (.7, .8)] + [
            (float(t), .8 + (1.6 if i % 2 else -1.6)) for i, t in enumerate(wobble, 1)]
        wobble_pitch = [(0., 0.), (.3, 3.), (.4, 3.), (.7, .2)] + [
            (float(t), .2 + (1.2 if i % 2 else -1.2)) for i, t in enumerate(wobble, 1)]
        curves = {
            'no return to circle': (
                piecewise([(0., 0.), (.4, 4.), (total, 4.)], total),
                piecewise([(0., 0.), (.4, 3.), (total, 3.)], total), '中心圈'),
            'not settled': (piecewise(wobble_yaw, total), piecewise(wobble_pitch, total), '停稳'),
            'missing up/down': (
                piecewise([(0., 0.), (.4, 4.), (.9, .8), (total, .8)], total),
                lambda rel: np.full_like(rel, .2), '缺少低头或抬头'),
            'missing left/right': (
                lambda rel: np.full_like(rel, .8),
                piecewise([(0., 0.), (.4, 3.), (.9, .2), (total, .2)], total), '缺少左右转头'),
            'starts outside circle': (
                piecewise([(0., 2.2), (.3, 2.2), (.7, 4.5), (1.2, .8), (total, .8)], total),
                piecewise([(0., 1.5), (.3, 1.5), (.7, 3.5), (1.2, .2), (total, .2)], total), '起点'),
            'axes not synchronized': (
                piecewise([(0., 0.), (.4, 4.), (.8, 0.), (total - .9, 0.),
                           (total - .9, .8), (total, .8)], total),
                piecewise([(0., 0.), (1.2, 0.), (1.6, 3.), (2.0, 0.), (total - .9, 0.),
                           (total - .9, .2), (total, .2)], total), '两轴'),
        }
        for name, (yaw_of, pitch_of, phrase) in curves.items():
            with self.subTest(name=name):
                recording = modified_diagonal(base, yaw_of, pitch_of)
                with self.assertRaises(ValueError) as raised:
                    cal.Trial(recording)
                self.assertIn(phrase, str(raised.exception))

    def test_progress_contract_camera_release_and_no_network(self):
        samples = iter(cached_samples(24, .15))
        updates, texts = [], []

        with patch.object(cal, 'open_camera') as factory, patch.object(cal, 'Tracker') as tracker, \
                patch('socket.socket', side_effect=AssertionError('No network in wizard')):
            camera = factory.return_value.__enter__.return_value

            def read(timeout):
                sample = next(samples)
                camera.frame_time = sample.t + 100
                return sample

            camera.read.side_effect = read
            tracker.return_value.update.side_effect = lambda sample, t: Pose(
                rotation=sample.rotation, motion=sample.motion, confidence=.92)

            def progress(text, fraction):
                if fraction >= .8:
                    factory.return_value.__exit__.assert_called_once()
                texts.append(text)
                updates.append(fraction)

            result = cal.run('mock', Event(), progress)
        factory.assert_called_once_with('mock')
        self.assertIn('FPS', result.summary)
        self.assertTrue(np.all(np.diff(updates) >= 0))
        self.assertGreater(len(updates), 100)
        self.assertLessEqual(max(u for u in updates if u < .8), .79)
        self.assertEqual(next(u for u in updates if u >= .8), .8)
        actions = list(cal.STEP_ACTIONS)
        for text in texts:
            lines = text.splitlines()
            self.assertEqual(len(lines), 2, text)
            self.assertTrue(re.search(r'[\u4e00-\u9fff]', text))
            self.assertIn('步骤', lines[0])
            self.assertTrue(any(action in lines[0] for action in actions), lines[0])
            self.assertTrue(lines[1].strip())
            self.assertNotIn('剩余', text)
            self.assertNotIn('倒计时', text)
            self.assertIsNone(re.search(r'\d+(?:\.\d+)?\s*(?:秒|s\b)', text), text)

    def test_cancel_and_disconnect(self):
        with patch.object(cal, 'open_camera') as factory, patch.object(cal, 'Tracker'):
            stop = Event()
            stop.set()
            self.assertIsNone(cal.run('mock', stop, lambda *args: None))
            factory.assert_not_called()
            stop.clear()
            context = factory.return_value
            camera = context.__enter__.return_value
            camera.lock.side_effect = stop.set
            self.assertIsNone(cal.run('mock', stop, lambda *args: None))
            context.__exit__.assert_called_once()
            camera.lock.side_effect = None
            camera.read.side_effect = TimeoutError('disconnect')
            with self.assertRaises(TimeoutError):
                cal.run('mock', Event(), lambda *args: None)
            self.assertEqual(context.__exit__.call_count, 2)

    def test_tracking_loss_missing_and_fake_actions_rejected(self):
        recording = cached_recording(30, .15)
        actions = list(recording.actions)
        base_samples = list(recording.samples)
        for action in actions:
            with self.subTest(action=action.name, start=round(action.start, 2)):
                changed = [replace(s, rotation=None) if action.start <= s.t <= action.end else s
                           for s in base_samples]
                with self.assertRaises(ValueError):
                    cal.Trial(cal.Recording(changed, actions))
        with self.assertRaises(ValueError):
            cal.Trial(cal.Recording([replace(s, motion=None) for s in base_samples], actions))
        with self.assertRaises(ValueError):
            cal.Trial(cal.Recording([replace(s, motion=np.zeros(3)) for s in base_samples], actions))
        # Angles jumping without image flow cannot complete slow, diagonal or fast actions.
        for index in (1, 2, 3):
            action = actions[index]
            with self.subTest(fake=action.name):
                changed = [replace(s, motion=np.zeros(3)) if action.start <= s.t <= action.end else s
                           for s in base_samples]
                with self.assertRaises(ValueError):
                    cal.Trial(cal.Recording(changed, actions))
        with self.assertRaises(ValueError):
            cal.Trial(cal.Recording(base_samples, actions[:-1]))
        with self.assertRaises(ValueError):
            cal.Trial(cal.Recording(base_samples, actions[:3] + [actions[4], actions[3]] + actions[5:]))

    def test_still_needs_continuous_tracking(self):
        guide = cal.Guide()
        times = np.arange(0., 8.2, 1 / 30)
        for t in times:
            if abs(t - 3.0) < 1e-9:
                guide.push(float(t), None, None)
            else:
                guide.push(float(t), np.eye(3), np.zeros(3))
            if t < 6.9:
                if t >= .5:
                    self.assertEqual(guide.step, 0)
            if guide.done:
                break
        self.assertGreater(guide.step, 0)
        self.assertEqual(guide.actions[0].name, 'still')
        self.assertGreater(guide.actions[0].start, 2.9)

    def test_wrong_or_missing_actions_rejected(self):
        single_side = ([5, 6.6, 9.5, 10.6, 11.3, 13.6, 15.7, 16.4, 16.6, 19.4, 19.7, 22.4, 23.4],
                       [0, 13, 13, 0, 0, 5, 0, 0, 20, 20, -20, -20, 0])
        no_nod = ([11.3, 13.6, 15.7, 24.4, 26., 27.6], [0, 4, 0, 0, 0, 0])
        no_diag = ([11.3, 13.6, 15.7, 24.4, 26., 27.6], [0, 0, 0, 0, 12, 0])
        same_fast = ([5, 6.6, 9.5, 10.6, 11.3, 13.6, 15.7, 16.4, 16.6, 19.4, 19.7, 22.4, 23.4],
                     [0, 13, -13, 0, 0, 5, 0, 0, 20, 20, 40, 40, 40])
        cases = {
            'single-side slow': dict(yaw_keys=single_side),
            'missing nod': dict(pitch_keys=no_nod),
            'pure-yaw instead of diagonal': dict(pitch_keys=no_diag),
            'same-direction fast turns': dict(yaw_keys=same_fast),
        }
        for name, kwargs in cases.items():
            with self.subTest(name=name):
                samples = make_samples(fps=30, noise=.15, **kwargs)
                with self.assertRaises(ValueError):
                    cal.Trial(samples)

    def test_calibration_quality_noisy_still_favors_gate(self):
        rng = np.random.default_rng(8)
        samples = [replace(s, motion=s.motion + np.r_[rng.normal(0, .17, 2), 0.])
                   for s in cached_samples(15, .45)]
        report = cal.analyze(samples, Event(), lambda *args: None)
        self.assertIsNotNone(report.profile)
        self.assertGreater(report.profile.tuning.gate, 1.)

    def test_no_gain_or_cancel_does_not_create_profile(self):
        with patch.object(cal, 'CANDIDATES', (DEFAULT_TUNING, DEFAULT_TUNING)):
            report = cal.analyze(cached_recording(15, .15), Event(), lambda *args: None)
            self.assertIsNone(report.profile)
            self.assertIn('默认', report.summary)
        stop = Event()
        self.assertIsNone(cal.analyze(cached_recording(15, .15), stop, lambda *args: stop.set()))

    def test_mirrored_motion_and_personal_result(self):
        reflected = np.diag([-1., 1., 1.])
        samples = [replace(s, rotation=reflected @ s.rotation @ reflected, motion=reflected @ s.motion)
                   for s in make_samples(30, noise=.15)]
        result = cal.analyze(samples, Event(), lambda *args: None)
        self.assertIsNotNone(result.profile)
        self.assertNotEqual(result.profile.tuning, DEFAULT_TUNING)
        self.assertEqual(result.profile.fps, 30.)
        with self.assertRaises(ValueError):
            cal.Trial([replace(s, motion=np.zeros(3)) for s in samples])

    def test_defaults_and_profile_format_unchanged(self):
        self.assertEqual(DEFAULT_TUNING, Tuning(.55, .10, 1.))
        self.assertEqual(cal.CANDIDATES[0], DEFAULT_TUNING)
        self.assertTrue(cal.CANDIDATES)
        with self.assertRaises(FrozenInstanceError):
            DEFAULT_TUNING.gate = 2.
        profile = presets.Profile(Tuning(.65, .115, .9), 30.)
        with TemporaryDirectory() as folder:
            path = Path(folder) / '预设.foxsight.json'
            presets.save_profile(path, profile)
            self.assertEqual(presets.load_profile(path), profile)

    def test_tuning_is_per_instance_and_only_one_euro(self):
        self.assertEqual(DEFAULT_TUNING, Tuning(.55, .10, 1.))
        with self.assertRaises(FrozenInstanceError):
            DEFAULT_TUNING.gate = 2.
        tuning = Tuning(.7, .12, .9)
        control = flight.FlightPose(tuning=tuning)
        control.calibrate(0.)
        for i in range(61):
            control.update(i / 30, np.eye(3))
        control.toggle()
        control.toggle()
        control.update(2.1, np.eye(3))
        control.update(2.2, None)
        control.update(2.6, np.eye(3))
        np.testing.assert_array_equal(control.hold.threshold, np.array([.55, .72]) * tuning.gate)
        for name in flight.FILTER_LABELS:
            if name == 'one_euro':
                continue
            control.set_filter(name)
            other = flight.FlightPose(name)
            np.testing.assert_array_equal(control.hold.threshold, other.hold.threshold)
            for i in range(10):
                x = np.full(3, float(i))
                np.testing.assert_array_equal(control.filter(i / 60, x), other.filter(i / 60, x))
        control.set_filter('one_euro')
        np.testing.assert_array_equal(control.hold.threshold, np.array([.55, .72]) * tuning.gate)
        np.testing.assert_array_equal(flight.FlightPose().hold.threshold, [.55, .72])

    def test_live_restore_keeps_center_and_current_view(self):
        commands, stop = Queue(), Event()
        commands.put('center')
        tuning = Tuning(.7, .12, .9)
        control = flight.FlightPose(tuning=tuning)
        with patch('cameras.open_camera') as factory, patch('flight.Tracker') as tracker, \
                patch('flight.FlightPose', return_value=control), patch('flight.PacedOutput'):
            camera = factory.return_value.__enter__.return_value
            camera.lock.return_value = {'fps': 30., 'status': 'mock'}
            camera.frame_time = 0.
            before = []

            def read(timeout):
                camera.frame_time += 1 / 30
                if camera.frame_time >= 3. and not before:
                    before.append((control.center, control.value.copy()))
                    commands.put(DEFAULT_TUNING)
                elif before:
                    stop.set()

            camera.read.side_effect = read
            tracker.return_value.update.side_effect = lambda image, t: Pose(rotation=cv.Rodrigues(
                np.radians([0., 0. if t < 2.2 else -15., 0.]))[0])
            flight.fly(SimpleNamespace(event=lambda *a: None), commands, stop, Event(), 23456,
                       flight.DEFAULT_SIGNS, 'one_euro', 'mock', tuning)
            self.assertIs(control.center, before[0][0])
            self.assertGreater(before[0][1][0], 10.)
            np.testing.assert_allclose(control.value, before[0][1], atol=.1)
            self.assertIs(control.tuning, DEFAULT_TUNING)
            np.testing.assert_array_equal(control.hold.threshold, [.55, .72])


if __name__ == '__main__':
    unittest.main()

"""Flight mode. Local-only yaw/pitch output, no video or frame queue."""
import math
import socket
import struct
from collections import deque
from queue import Empty
from threading import Event, Lock, Thread
from time import perf_counter, sleep

import numpy as np

from smoothing import DEFAULT_TUNING, Filters, NAMES, Tuning
from tracking import Tracker, angles, neutral, overlay

PACKET = struct.Struct('<6d')
DEFAULT_PORT = 4242
DEFAULT_SIGNS = (-1, 1, 1)  # Camera yaw is positive turning left; opentrack expects right.
DEFAULT_FILTER = 'one_euro'
FILTER_LABELS = {
    'one_euro': 'One Euro · 平衡', 'flight_lp': '双低通门控 · 飞行',
    'ema': 'EMA · 固定低通', 'kalman': '卡尔曼 · 恒速',
    'dual_lp': '自适应双低通', 'adapt_ab': '自适应 α-β', 'band_innov': '带限创新',
}


class Output:
    def __init__(self, port, signs, *, observer=None):
        if not 1 <= port <= 65535 or len(signs) != 3 or any(s not in (-1, 1) for s in signs):
            raise ValueError('无效的 UDP 端口或轴方向')
        self.endpoint = ('127.0.0.1', port)
        self.signs = np.array(signs)
        self.observer = observer
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent = 0

    def send(self, xyz):
        rotation = np.asarray(xyz) * self.signs + 0.0  # canonical +0 even on inverted axes
        if rotation.shape != (3,) or not np.isfinite(rotation).all():
            raise ValueError('拒绝发送无效姿态')
        self.socket.sendto(PACKET.pack(0., 0., 0., *rotation), self.endpoint)
        self.sent += 1
        # A passive display may copy the latest packet angles, never render on this thread.
        if self.observer is not None:
            try:
                self.observer(float(rotation[0]), float(rotation[1]))
            except Exception:
                self.observer = None  # A failed preview must not stop flight output.

    def close(self):
        try:
            if self.sent:
                self.send(np.zeros(3))
        finally:
            self.socket.close()


class PoseBuffer:
    """Interpolate on the camera clock. Never extrapolate past a stop."""
    DELAY = .023  # One 60 Hz frame plus typical landmark inference time.

    def __init__(self):
        self.samples = deque(maxlen=4)
        self.delay = self.wanted_delay = self.DELAY
        self.last_tick = None

    def set_rate(self, fps):
        # Leave room for one real frame plus inference on slower webcams.
        if fps > 0:
            self.wanted_delay = min(.080, max(self.DELAY, 1. / fps + .007)) if fps < 50 else self.DELAY
            if not self.samples:
                self.delay = self.wanted_delay

    def add(self, t, value, reset=False):
        if reset or (self.samples and not 0 < t - self.samples[-1][0] <= .15):
            self.samples.clear()
        self.samples.append((t, value.copy()))

    def at(self, now):
        # Slew slowly so an exposure-driven FPS drop cannot rewind the view.
        if self.last_tick is not None and self.delay != self.wanted_delay:
            limit = .10 * max(0., now - self.last_tick)
            self.delay += max(-limit, min(limit, self.wanted_delay - self.delay))
        self.last_tick = now
        target = now - self.delay
        while len(self.samples) > 1 and self.samples[1][0] <= target:
            self.samples.popleft()
        t, a = self.samples[0]
        if target <= t or len(self.samples) == 1:
            return a
        end, b = self.samples[1]
        return a + (b - a) * ((target - t) / (end - t))


class PacedOutput:
    PERIOD = 1. / 120

    def __init__(self, port, signs, *, observer=None):
        self.output = Output(port, signs, observer=observer)
        self.buffer = PoseBuffer()
        self.lock = Lock()
        self.stop = Event()
        self.worker = self.error = None

    @property
    def sent(self):
        return self.output.sent

    def submit(self, t, value, *, reset=False):
        if self.error is not None:
            raise self.error
        with self.lock:
            self.buffer.add(t, value, reset)
        if self.worker is None:
            worker = Thread(target=self._run, name='flight-udp', daemon=True)
            worker.start()
            self.worker = worker

    def _run(self):
        try:
            deadline = perf_counter()
            while not self.stop.is_set():
                # Python 3.11 sleep uses a high-resolution timer on Windows;
                # Event.wait(timeout) can round a whole tick up to ~16 ms.
                remaining = deadline - perf_counter()
                if remaining > 0:
                    sleep(remaining)
                if self.stop.is_set():
                    return
                with self.lock:
                    value = self.buffer.at(perf_counter())
                self.output.send(value)
                deadline += self.PERIOD
                now = perf_counter()
                if deadline - now < self.PERIOD / 2:
                    # Never burst stale packets after a scheduling stall.
                    deadline = now + self.PERIOD
        except Exception as exc:
            self.error = exc

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join()
        self.output.close()  # Last packet must be zero, with no worker left to race it.
        if self.error is not None:
            raise self.error


class MotionLimits:
    """Limit changes to a measured step, never integrate a free-running camera."""
    SPEED = (420., 180.)       # deg/s, before opentrack mapping
    ACCEL = (8500., 2800.)     # deg/s²
    JERK = (420000., 120000.)  # deg/s³

    def __init__(self):
        self.velocity = [0., 0.]
        self.acceleration = [0., 0.]

    def apply(self, step, dt):
        # Speed is a hard elliptical limit. Acceleration and jerk limit the
        # buildup of motion; braking to a measured stop takes precedence.
        factor = max(1., math.hypot(step[0] / self.SPEED[0], step[1] / self.SPEED[1]) / dt)
        step = step / factor
        for i in range(2):
            wanted = step[i] / dt
            velocity = self.velocity[i]
            accel = self.acceleration[i]
            if wanted * velocity <= 0.:
                velocity = accel = 0.
            change = self.JERK[i] * dt
            limit = self.ACCEL[i]
            request = (wanted - velocity) / dt
            bounded = max(-limit, min(limit, max(accel - change, min(accel + change, request))))
            candidate = velocity + bounded * dt
            # Never cross the target, coast on a locked axis, or move against
            # a reversal just to satisfy the previous acceleration state.
            actual = max(min(0., wanted), min(max(0., wanted), candidate))
            self.acceleration[i] = (actual - velocity) / dt if abs(actual) > abs(velocity) else 0.
            self.velocity[i] = actual
            step[i] = actual * dt
        return step


class PanGuard:
    """Reject pitch excursions unsupported by vertical flow during a yaw sweep."""
    def __init__(self, pitch):
        self.pitch = pitch
        self.until = -np.inf
        self.vertical = 0.

    def step(self, t, dt, pitch, motion):
        self.vertical *= math.exp(-dt / .065)
        if motion is not None:
            x, y = motion[:2]
            if abs(x) > max(120. * dt, 3. * abs(y)):
                self.until = t + .35
            # Sideways turns also move image features vertically. Count only
            # coherent excess travel; a deliberate nod can override the guard.
            self.vertical += math.copysign(max(0., abs(y) - .20 * abs(x)), y)
        if t < self.until:
            error = pitch - self.pitch
            evidence = self.vertical * math.copysign(1., error)
            nod = min(1., max(0., (evidence - .25) / 3.))**2
            # Don't dump an unconfirmed jump into the filter on timeout.
            # Release once estimates agree, or the user actually moves.
            if abs(error) > 1.5 and nod < .15:
                self.until = max(self.until, t + .14)
            fade = min(1., (self.until - t) / .12)
            speed = 3. + 177. * max(nod, 1. - fade)
            pitch = self.pitch + max(-speed * dt, min(speed * dt, error))
        self.pitch = pitch
        return pitch


class MotionHold:
    """One motion gate for the viewing direction, not two independent dead zones."""
    OPEN = (.55, .72)
    FLOW_SCALE = np.array([.65, .60])  # Approximate degrees per normalised pixel.
    RESTART_DISTANCE = 6.  # Normalised pixels before trusting absolute pose again.

    @staticmethod
    def limited(vector, radius):
        length = math.hypot(*vector)
        return vector * (radius / length) if length > radius else vector

    def __init__(self, process, anchor=None, *, settle=False, gate=1.):
        self.threshold = np.array(MotionHold.OPEN) * gate
        self.process = process
        self.settle = settle
        self.anchor = anchor
        self.last = None

    def step(self, t, raw, motion):
        if self.last is None or not 0 < t - self.last <= .15:
            # Do not freeze the noise on the last calibration frame, or
            # jump on a filter change when the face is still.
            if self.last is None and self.anchor is not None:
                if math.hypot(*(raw[:2] - self.anchor[:2])) < 3.:
                    raw = self.anchor
            self.last = t
            self.previous = self.older = self.mean = raw.copy()
            self.travel = np.zeros(2)
            self.drift = np.zeros(2)
            self.moving = False
            self.limits = MotionLimits()
            self.pan = PanGuard(raw[1])
            self.brake_until = -np.inf
            self.direction = np.zeros(2)
            self.quiet = self.no_flow = 0.
            self.stopped = False
            self.restart_origin = None
            self.release = 0.
            self.guided = raw[:2].copy()
            self.angle_trend = raw[:2].copy()
            self.flow_trend = np.zeros(2)
            self.trust = 0.
            self.position = self.process(t, raw).copy()
            return self.position

        dt = t - self.last
        self.last = t
        # Causal median of three: one frame of confirmation for abrupt changes.
        median = np.clip(self.previous, np.minimum(raw, self.older), np.maximum(raw, self.older))
        # Don't alternate between current and one-frame-old positions on
        # noisy ramps. Only limit an abrupt jump beyond recent travel.
        limit = 1.2 + 1.4 * abs(self.previous - self.older)
        sample = np.clip(raw, median - limit, median + limit)
        self.older, self.previous = self.previous, raw.copy()
        sample[1] = self.pan.step(t, dt, sample[1], motion)
        rate = math.hypot(*motion[:2]) / dt if motion is not None else 0.
        self.no_flow = self.no_flow + dt if motion is None else 0.
        if motion is not None and t < self.brake_until and rate < 14.:
            self.quiet += min(dt, .025)
            # Let the filter finish the measured turn, not a new landmark
            # correction that arrived after the image stopped moving.
            sample[:2] = self.guided + self.limited(sample[:2] - self.guided, .08 + rate * dt)
        else:
            self.quiet = 0.
        self.mean = self.mean + (1. - math.exp(-dt / .11)) * (sample - self.mean)
        offset = math.hypot(*(self.mean[:2] - self.position[:2]))
        self.travel *= math.exp(-dt / .085)
        self.drift *= math.exp(-dt / .30)
        if motion is not None:
            flow = motion[:2]
            step = flow / self.threshold
            self.travel = self.limited(self.travel + step, 2.)
            self.drift = self.limited(self.drift + step, 1.6)
            activity = max(math.hypot(*self.travel), math.hypot(*self.drift) / 1.45)
            if self.stopped:
                # Only fresh signed flow can release a confirmed stop. The
                # pose error itself may be a delayed model correction.
                if activity > 1.:
                    self.stopped = False
                    self.brake_until = -np.inf
                    self.restart_origin = self.position[:2].copy()
                    self.restart_flow = self.drift * self.threshold
            elif self.restart_origin is not None:
                self.restart_flow += flow
                if math.hypot(*self.restart_flow) >= self.RESTART_DISTANCE:
                    self.restart_origin = None
            else:
                activity = max(activity, offset / 4.2)
            if rate > 90.:
                self.brake_until = t + .50
                self.direction = flow / (rate * dt)
            # Flow guides only short-term changes. Absolute pose pulls the
            # estimate back, so a translation cannot integrate indefinitely.
            fast = min(1., max(0., (rate - 55.) / 45.))
            # Image translation alone is not rotation. Require a matching
            # smoothed pose trend before using flow as angular travel.
            delta = flow * self.FLOW_SCALE
            self.angle_trend += (1. - math.exp(-dt / .045)) * (sample[:2] - self.angle_trend)
            self.flow_trend = self.flow_trend * math.exp(-dt / .11) + delta
            trend = self.angle_trend - self.mean[:2]
            trust = (trend @ self.flow_trend) / (.015 + self.flow_trend @ self.flow_trend)
            self.trust += (1. - math.exp(-dt / .06)) * (min(1., max(0., 3. * trust)) - self.trust)
            predicted = self.guided + delta * self.trust
            residual = sample[:2] - predicted
            # Correct more slowly across the path than along it. The axis is
            # continuous and follows the face, not the screen's X or Y axis.
            axis = self.travel * self.threshold * self.FLOW_SCALE
            along = axis * ((axis @ residual) / (.0025 + axis @ axis))
            across = residual - along
            lag = along * math.exp(-dt * 9.) + across * math.exp(-dt * .8)
            # Limit drift against a smoothed angle, so a single landmark
            # correction cannot push the boundary through the output.
            guided = sample[:2] - lag
            guided = self.angle_trend + self.limited(guided - self.angle_trend, 1.4)
            fast = max(fast, min(1., max(0., (self.brake_until - t) / .1)))
            self.guided = guided + fast * (sample[:2] - guided)
            sample[:2] = self.guided
        else:
            if self.no_flow > .12:
                # Fall back to the normal pose-only gate on sustained LK loss.
                self.stopped = False
                self.restart_origin = None
            activity = 0. if self.stopped else offset / .8
            self.guided = self.angle_trend = sample[:2].copy()
            self.flow_trend.fill(0.)
            self.trust = 0.
        self.moving = activity > (.58 if self.moving else 1.)
        target = self.process(t, sample)
        if self.settle and self.quiet:
            # Settle slow or predictive filters on the guarded measurement
            # instead of freezing their lag or overshoot into the hold.
            target = target + min(1., self.quiet / .050) * (sample - target)
        if self.stopped:
            self.rest_target = self.mean[:2].copy()
        if self.restart_origin is not None:
            # Start with relative changes, not the bias accumulated while
            # locked. Blend back to absolute pose over real movement only.
            distance = math.hypot(*self.restart_flow)
            blend = min(1., max(0., (distance - 2.) / (self.RESTART_DISTANCE - 2.)))
            delta = self.angle_trend - self.rest_target
            travel = self.restart_flow * self.FLOW_SCALE
            support = (travel @ delta) / (.01 + travel @ travel)
            relative = travel * min(1.25, max(0., support))
            target = target.copy()
            target[:2] = (1. - blend) * (self.restart_origin + relative) + blend * target[:2]
        error = target - self.position
        # Brake recoil along the previous pan, not an unrelated axis.
        gain = 1. - math.exp(-dt * 69.)
        if motion is not None and t < self.brake_until and rate < 45.:
            along = error[:2] @ self.direction
            if along < .5:
                # Only remove motion. Subtracting a projection unconditionally
                # could create pitch from pure yaw when the brake is tilted.
                strength = min(1., (self.brake_until - t) / .16, (45. - rate) / 15.)
                recoil = self.direction * along * strength * (1. - (1. - math.exp(-dt * 8.)) / gain)
                error[:2] -= np.clip(recoil, np.minimum(error[:2], 0.), np.maximum(error[:2], 0.))
        # Use the same release on both axes, including shallow diagonals.
        ramp = self.release + (dt / .10 if self.moving else -dt / .085)
        self.release = min(1., max(0., ramp, activity - 1.))
        self.position = self.position + self.limits.apply(gain * self.release * error, dt)
        if self.quiet >= .060 or (self.restart_origin is not None and self.release == 0.):
            # Discard pre-stop evidence instead of waiting for the long drift
            # accumulator to decay while the output is still unlocked.
            self.stopped = True
            self.rest_target = self.mean[:2].copy()
            self.restart_origin = None
            self.moving = False
            self.release = self.quiet = 0.
            self.travel.fill(0.)
            self.drift.fill(0.)
            self.flow_trend.fill(0.)
            self.trust = 0.
            self.brake_until = -np.inf
            self.limits = MotionLimits()
        return self.position


class FlightPose:
    """Causal control state. Never use the camera's absolute pose as a game angle."""
    def __init__(self, name=DEFAULT_FILTER, *, tuning=DEFAULT_TUNING):
        self.tuning = tuning
        self.center = self.since = self.last_good = None
        self.paused = False
        self.value = np.zeros(3)
        self.notice = ''
        self.set_filter(name)

    def set_filter(self, name, *, anchor=None):
        tuning = self.tuning if name == 'one_euro' else DEFAULT_TUNING
        if name in NAMES:
            bank = Filters(tuning)
            index = NAMES.index(name)
            self.filter = lambda t, x: bank.step(t, x)[index]
        else:
            from alternatives import make_filter
            self.filter = make_filter(name).step
        self.name = name
        self.hold = MotionHold(self.filter, anchor, gate=tuning.gate,
                               settle=name in ('ema', 'kalman', 'adapt_ab', 'band_innov'))
        self.recover = None
        self.resume = True

    def calibrate(self, t):
        if self.paused:
            return
        self.since = t
        self.duration = 2. if self.center is None else .45
        self.samples, self.total = [], 0
        self.notice = ''

    def toggle(self):
        if self.center is None:
            return
        self.since = None
        self.paused = not self.paused
        if not self.paused:
            self.set_filter(self.name)

    def update(self, t, rotation, motion=None):
        if self.paused:
            return self.value, '暂停 · 视角已固定'
        valid = rotation is not None and np.isfinite(rotation).all()
        if self.since is not None:
            self.total += 1
            if valid:
                self.samples.append(rotation)
            elapsed = t - self.since
            left = self.duration - elapsed
            if left <= 0 and self.total < 10 and elapsed < 1.:
                return self.value, '正视屏幕，等待更多画面…'
            if left > 0:
                return (self.value if self.center is not None else None), f'正视屏幕，保持静止   {left:.1f} s'
            self.since = None
            try:
                self.center = neutral(self.samples, self.total)
            except ValueError as exc:
                self.notice = str(exc)
            else:
                self.set_filter(self.name, anchor=np.zeros(3))
                self.notice = ''
        if self.center is None:
            return None, '等待校准' if valid else '未检测到人脸'
        if not valid:
            self.resume = True
            # Hold through brief occlusions, then ease back toward neutral.
            missing = t - self.last_good if self.last_good is not None else 0.
            if missing <= .30:
                self.held = self.value.copy()
                return self.value, '跟踪丢失 · 短暂保持'
            self.value = self.held * max(0., 1. - (missing - .30) / .65)
            return self.value, '跟踪丢失 · 回中保护'
        raw = angles(rotation, self.center)
        raw[2] = 0.  # Keep the six-double wire format, but never drive roll.
        if self.resume or (self.last_good is not None and t - self.last_good > .15):
            if self.hold.last is not None:
                self.set_filter(self.name)
            self.recover, self.origin = t, self.value.copy()
            self.resume = False
        target = self.hold.step(t, raw, motion)
        if self.recover is not None:
            a = min(1., max(0., (t - self.recover) / .15))
            target = self.origin + (target - self.origin) * a
            if a >= 1.:
                self.recover = None
        self.last_good = t
        self.held = self.value = target
        return target, '跟踪中'


def fly(ui, commands, stop, preview, port, signs, name, camera_id='ps3eye', tuning=DEFAULT_TUNING,
        *, observer=None):
    from cameras import CameraTimeoutError, open_camera
    if stop.is_set():
        return
    tracker, control = Tracker('osf', 'cpu'), FlightPose(name, tuning=tuning)
    if stop.is_set():
        return
    out = PacedOutput(port, signs, observer=observer)
    last_mode = None
    try:
        with open_camera(camera_id) as camera:
            if stop.is_set():
                return
            try:
                settings = camera.lock()
            except CameraTimeoutError:
                if stop.is_set():
                    return
                raise
            if stop.is_set():
                return
            if camera_id != 'ps3eye':
                out.buffer.set_rate(settings['fps'])
            ui.event('ready', settings['status'])
            shown = counter = count = 0
            notified = None
            fps = 0.
            timer = perf_counter()
            while not stop.is_set():
                try:
                    gray = camera.read(timeout=1.)
                except CameraTimeoutError:
                    if stop.is_set():
                        break
                    raise
                if stop.is_set():
                    break
                t = camera.frame_time if camera_id != 'ps3eye' else perf_counter()
                while True:
                    try:
                        cmd = commands.get_nowait()
                    except Empty:
                        break
                    if cmd == 'center':
                        control.calibrate(t)
                    elif cmd == 'pause':
                        control.toggle()
                    elif isinstance(cmd, Tuning):
                        control.tuning = cmd
                        control.set_filter('one_euro', anchor=control.value)
                    elif cmd in FILTER_LABELS:
                        control.set_filter(cmd, anchor=control.value)
                pose = None if control.paused else tracker.update(gray, t)
                if pose is None:
                    value, state = control.update(t, None)
                else:
                    value, state = control.update(t, pose.rotation, pose.motion)
                if value is not None and not stop.is_set():
                    # Don't replay the previous trajectory across a pause,
                    # calibration, filter change or loss/reacquisition.
                    mode = (control.paused, control.since, control.hold, control.resume)
                    out.submit(t, value, reset=mode != last_mode)
                    last_mode = mode
                count += 1
                if t - timer >= 1.:
                    fps, timer, count = count / (t - timer), t, 0
                    if camera_id != 'ps3eye':
                        with out.lock:
                            out.buffer.set_rate(fps)
                        ui.event('stream', camera.status())
                if preview.is_set() and pose is not None and t - shown >= 1/20:
                    ui.frame(overlay(gray, pose, None if value is None else value[:2]))
                    shown = t
                # FPS counts camera frames; the sender counts actual datagrams.
                status = (control.center is not None, control.paused, control.notice)
                if status != notified or t - counter >= (.10 if preview.is_set() else .5):
                    ui.event('state', (state, status, fps, out.sent, value))
                    notified, counter = status, t
    finally:
        out.close()

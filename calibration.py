"""Action-guided One Euro calibration. No recorder, flight transmitter or settings writes."""
from collections import deque, namedtuple
from dataclasses import dataclass
from time import perf_counter

import cv2 as cv
import numpy as np

from cameras import open_camera
from flight import FlightPose
from presets import Profile
from smoothing import DEFAULT_TUNING, Tuning
from tracking import Tracker, angles, neutral, overlay


STEP_ACTIONS = ('正视静止', '左右慢转并回正', '斜向往返', '左右相反快转停稳', '回正', '低头抬头', '最终静止')
STEP_NAMES = ('still', 'slow', 'diagonal', 'fast', 'fast', 'return', 'nod', 'final')
LABELS = {'still': '正视静止', 'slow': '左右慢转', 'diagonal': '斜向往返',
          'fast': '快速转头', 'return': '回正', 'nod': '低头抬头', 'final': '最终静止'}
# One shared threshold multiplier preserves the shape of the two-axis gate.
CANDIDATES = (DEFAULT_TUNING, Tuning(.47, .085, 1.15), Tuning(.65, .115, .9),
              Tuning(gate=1.2), Tuning(gate=.85), Tuning(.65, .12), Tuning(.46, .08))

INITIAL_STILL = 4.0
FINAL_STILL = 2.2
SLOW_SETTLE = .30
DIAG_SETTLE = .28
NOD_SETTLE = .30
RETURN_SETTLE = .35
RETURN_CENTER_HOLD = .60
FAST_HOLD = .75
FAST_TRIGGER = 1.0
FAST_MIN_DISP = 8.0
FAST_ANG_SPEED = 35.0
FAST_FLOW_SPEED = 50.0
FAST_FLOW_TRAVEL = 4.0
FAST_MAX_ACTION = 6.0
SLOW_MIN = 7.0
SLOW_END_YAW = 1.2
SLOW_END_PITCH = 2.5
DIAG_MIN = 1.3
DIAG_DETECT = 1.5
DIAG_MAX = 20.0
# Shared by the live guide, the UI return circle and Trial validation.
DIAG_CENTER_RADIUS = 1.2
DIAG_START_ANCHOR = .12
DIAG_START_WINDOW = .12
NOD_MIN = 5.0
NOD_YAW_MAX = 10.0
RETURN_NEAR_YAW = 3.2
RETURN_NEAR_PITCH = 3.5
MIN_FPS = 10.0
MIN_FLOW_COVER = .75
STILL_FLOW_COVER = .85
STILL_MEDIAN_SPEED = 18.0
STILL_P90_SPEED = 45.0
STILL_FLOW_SPAN = 15.0
STILL_P90_ANGLE = 2.8
STILL_ABS_YAW = 35.0
STILL_ABS_PITCH = 30.0
MAX_SLOW = 20.0
MAX_DIAGONAL = 14.0
MAX_RETURN = 10.0
MAX_NOD = 14.0
MAX_FRAMES = 4096
PRE_ROLL = .9
PRE_FAST = 1.2
ONSET_MARGIN = .25
MAX_SAMPLE_GAP = .25
MIN_ACTION_DURATION = {'still': 3.2, 'slow': .8, 'diagonal': .8, 'fast': .5,
                       'return': .45, 'nod': .6, 'final': 1.8}
MAX_ACTION_DURATION = {'still': 12., 'slow': 25., 'diagonal': 20., 'fast': 6.,
                       'return': 15., 'nod': 20., 'final': 12.}

Frame = namedtuple('Frame', 't rotation motion yaw pitch')


@dataclass(frozen=True)
class Sample:
    t: float
    rotation: np.ndarray | None
    motion: np.ndarray | None


@dataclass(frozen=True)
class Action:
    name: str
    start: float
    end: float
    holds: tuple = ()


@dataclass
class Recording:
    samples: list
    actions: list


@dataclass(frozen=True)
class Report:
    profile: Profile | None
    summary: str


@dataclass(frozen=True)
class Metrics:
    still: float
    roughness: float
    stop: float
    lag: float
    retention: np.ndarray

    def score(self):
        # Noise floors stop tiny numerical differences deciding the winner.
        return (max(.05, self.still) / .2 + max(.03, self.roughness) / .12
                + max(.08, self.stop) / .35 + self.lag / 160
                + np.mean(abs(1 - self.retention)) * 3)

    def safe(self, base):
        return (self.still <= base.still + .06 and self.stop <= base.stop + .12
                and self.lag <= base.lag + 20 and self.roughness <= base.roughness + .04
                and np.all(self.retention >= np.maximum(.55, base.retention - .06))
                and np.all(self.retention <= 1.25))


def span(values):
    return np.subtract(*np.percentile(values, (95, 5), axis=0))


def _valid_rotation(rotation):
    return rotation is not None and np.asarray(rotation).shape == (3, 3) and np.isfinite(rotation).all()


def _clean_motion(motion):
    if motion is None:
        return None
    arr = np.asarray(motion)
    if arr.ndim != 1 or arr.size < 2 or not np.isfinite(arr).all():
        return None
    return motion


def _relative_angles(rotations, center):
    rots = np.asarray(rotations, dtype=float)
    m = np.einsum('ij,njk->nik', center.T, rots)
    yaw = np.degrees(np.arctan2(-m[:, 0, 2], m[:, 2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-m[:, 1, 2], -1., 1.)))
    return np.column_stack((yaw, pitch))


def _relative_full(rotations, center):
    rots = np.asarray(rotations, dtype=float)
    m = np.einsum('ij,njk->nik', center.T, rots)
    yaw = np.degrees(np.arctan2(-m[:, 0, 2], m[:, 2, 2]))
    pitch = np.degrees(np.arcsin(np.clip(-m[:, 1, 2], -1., 1.)))
    roll = np.degrees(np.arctan2(m[:, 1, 0], m[:, 1, 1]))
    return np.column_stack((yaw, pitch, roll))


def _frame_arrays(frames):
    n = len(frames)
    t = np.fromiter((f.t for f in frames), float, n)
    yaw = np.fromiter((f.yaw for f in frames), float, n)
    pitch = np.fromiter((f.pitch for f in frames), float, n)
    flow = np.full((n, 2), np.nan)
    for i, f in enumerate(frames):
        if f.motion is not None:
            flow[i, :2] = f.motion[:2]
    valid = np.isfinite(flow).all(axis=1)
    return t, yaw, pitch, flow, valid


def _flow_cum(flow, valid):
    clean = np.where(valid[:, None] & np.isfinite(flow), flow, 0.)
    return np.cumsum(clean, axis=0)


def _flow_stats(frames):
    t, _, _, flow, valid = _frame_arrays(frames)
    n = len(frames)
    cov = float(valid.mean()) if n else 0.
    med = p90 = peak = 0.
    if n > 1:
        dt = np.diff(t)
        ok = valid[1:] & np.isfinite(dt) & (dt > 0)
        if ok.any():
            sp = np.linalg.norm(flow[1:][ok], axis=1) / dt[ok]
            med = float(np.median(sp))
            p90 = float(np.percentile(sp, 90))
            peak = float(sp.max())
    span_xy = np.zeros(2)
    if n and valid.any():
        span_xy = span(_flow_cum(flow, valid))
    return cov, med, p90, peak, span_xy, flow, valid, t


def _coherence(yaw, flow, valid, axis):
    if len(yaw) < 2:
        return 0.
    dy = np.diff(yaw)
    f = flow[1:, axis]
    ok = valid[1:] & np.isfinite(f) & np.isfinite(dy)
    if not ok.any():
        return 0.
    return float(np.sum(dy[ok] * f[ok]))


def _angle_stable(yaw, pitch, limit=STILL_P90_ANGLE):
    if len(yaw) < 3:
        return False
    y = yaw - np.median(yaw)
    p = pitch - np.median(pitch)
    return bool(np.percentile(np.abs(y), 90) <= limit and np.percentile(np.abs(p), 90) <= limit)


def _head_tail(t, seconds_head, seconds_tail):
    n = len(t)
    head = t <= t[0] + seconds_head + 1e-9
    tail = t >= t[-1] - seconds_tail - 1e-9
    if head.sum() < 2:
        head = np.zeros(n, dtype=bool)
        head[:min(n, 2)] = True
    if tail.sum() < 3:
        tail = np.zeros(n, dtype=bool)
        tail[-min(n, 3):] = True
    return head, tail


def _stop_tail(frames, seconds, max_span=3.0):
    if len(frames) < 4:
        return False
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    end = t[-1]
    idx = np.where(t >= end - seconds - 1e-9)[0]
    if len(idx) < 3 or t[-1] - t[idx[0]] < seconds * .75:
        return False
    if not valid[idx].all():
        return False
    if np.ptp(yaw[idx]) > max_span or np.ptp(pitch[idx]) > max_span:
        return False
    if span(yaw[idx]) > 1.8 or span(pitch[idx]) > 1.8:
        return False
    if len(idx) < 2:
        return False
    dt = np.diff(t[idx])
    if np.any(dt <= 0):
        return False
    flow_speed = np.linalg.norm(flow[idx][1:], axis=1) / dt
    ang_speed = np.hypot(np.diff(yaw[idx]), np.diff(pitch[idx])) / dt
    if flow_speed.max() > 30.0 or np.median(flow_speed) > STILL_MEDIAN_SPEED:
        return False
    if ang_speed.max() > 80.0:
        return False
    return True


def _tail_slice(frames, seconds):
    if not frames:
        return []
    cut = frames[-1].t - seconds
    i = len(frames)
    while i > 0 and frames[i - 1].t >= cut - 1e-9:
        i -= 1
    return frames[i:]


def _sample_quality(times, name):
    """One duration/rate rule for the live guide and Trial validation."""
    n = len(times)
    if n < 6:
        return False
    dt = np.diff(times)
    if not np.isfinite(dt).all() or np.any(dt <= 0):
        return False
    if dt.max() > MAX_SAMPLE_GAP:
        return False
    duration = float(times[-1] - times[0])
    if duration < MIN_ACTION_DURATION[name] or duration > MAX_ACTION_DURATION[name]:
        return False
    return n >= max(6, int(duration * 7))


def _tail_stable(frames, seconds, angle_limit=1.8, flow_med=18., flow_cov=.85):
    if len(frames) < 3:
        return False
    tail = _tail_slice(frames, seconds)
    if len(tail) < 3 or tail[-1].t - tail[0].t < max(seconds * .6, .08):
        return False
    t, yaw, pitch, flow, valid = _frame_arrays(tail)
    if span(yaw) > angle_limit or span(pitch) > angle_limit:
        return False
    if float(valid.mean()) < flow_cov:
        return False
    dt = np.diff(t)
    ok = valid[1:] & (dt > 0)
    if not ok.any():
        return False
    sp = np.linalg.norm(flow[1:][ok], axis=1) / dt[ok]
    return bool(np.median(sp) <= flow_med)


def _still_flow_ok(frames):
    cov, med, p90, _, span_xy, _, _, _ = _flow_stats(frames)
    return (cov >= STILL_FLOW_COVER and med <= STILL_MEDIAN_SPEED
            and p90 <= STILL_P90_SPEED and float(np.linalg.norm(span_xy)) <= STILL_FLOW_SPAN)


def _initial_still_base(frames):
    if len(frames) < 10 or not _still_flow_ok(frames):
        return None
    rots = np.array([f.rotation for f in frames], dtype=float)
    ref = rots[0]
    dev = _relative_full(rots, ref)
    if np.any(np.percentile(np.abs(dev), 90, axis=0) > STILL_P90_ANGLE):
        return None
    absolute = angles(ref)
    if abs(absolute[0]) > STILL_ABS_YAW or abs(absolute[1]) > STILL_ABS_PITCH:
        return None
    try:
        base = neutral(list(rots), len(rots))
    except ValueError:
        return None
    dev = _relative_full(rots, base)
    if np.any(np.percentile(np.abs(dev), 90, axis=0) > STILL_P90_ANGLE):
        return None
    return base


def _final_still_ok(frames, max_center=4.0):
    if len(frames) < 6 or not _still_flow_ok(frames):
        return False
    _, yaw, pitch, _, _ = _frame_arrays(frames)
    if not _angle_stable(yaw, pitch, STILL_P90_ANGLE):
        return False
    return bool(np.hypot(float(np.median(yaw)), float(np.median(pitch))) <= max_center)


def _slow_evidence(frames):
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    if len(frames) < 6 or float(valid.mean()) < MIN_FLOW_COVER:
        return False, 'track'
    if not (np.percentile(yaw, 5) <= -4.0 and np.percentile(yaw, 95) >= 4.0):
        return False, 'range'
    if span(pitch) > 10.5 or float(np.max(np.abs(pitch))) > 10.5:
        return False, 'pitch'
    if span(_flow_cum(flow, valid)[:, 0]) < 4.0:
        return False, 'flow'
    if _coherence(yaw, flow, valid, 0) <= 0:
        return False, 'flow'
    if not _tail_stable(frames, SLOW_SETTLE, 1.8, flow_cov=.85):
        return False, 'settle'
    _, tail = _head_tail(t, .3, .5)
    if (abs(float(np.median(yaw[tail]))) > 3.0
            or abs(float(np.median(pitch[tail]))) > 3.5):
        return False, 'return'
    return True, ''


def _diag_evidence(frames):
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    if len(frames) < 6 or float(valid.mean()) < MIN_FLOW_COVER:
        return False, 'track'
    if not _sample_quality(t, 'diagonal'):
        return False, 'short'
    # A completed diagonal attempt must end stably inside the center circle.
    tail = _tail_slice(frames, DIAG_SETTLE)
    if len(tail) < 3 or tail[-1].t - tail[0].t < max(DIAG_SETTLE * .6, .08):
        return False, 'settle'
    tail_yaw = np.fromiter((fr.yaw for fr in tail), float, len(tail))
    tail_pitch = np.fromiter((fr.pitch for fr in tail), float, len(tail))
    if np.hypot(np.median(tail_yaw), np.median(tail_pitch)) > DIAG_CENTER_RADIUS:
        return False, 'circle'
    if not _tail_stable(frames, DIAG_SETTLE, 1.8, flow_cov=.85):
        return False, 'settle'
    # The start is the initial in-circle head window, never a window that
    # already contains the fast onset of the movement.
    head = [fr for fr in frames if fr.t <= frames[0].t + DIAG_START_WINDOW + 1e-9]
    inside = [fr for fr in head if np.hypot(fr.yaw, fr.pitch) <= DIAG_CENTER_RADIUS]
    if not inside:
        return False, 'start'
    head_yaw = np.fromiter((fr.yaw for fr in inside), float, len(inside))
    head_pitch = np.fromiter((fr.pitch for fr in inside), float, len(inside))
    start = float(np.hypot(np.median(head_yaw), np.median(head_pitch)))
    if start > DIAG_CENTER_RADIUS:
        return False, 'start'
    span_y, span_p = float(span(yaw)), float(span(pitch))
    if max(span_y, span_p) > DIAG_MAX:
        return False, 'range'
    if span_y < DIAG_MIN and span_p < DIAG_MIN:
        return False, 'range'
    if span_y < DIAG_MIN:
        return False, 'axis_yaw'
    if span_p < DIAG_MIN:
        return False, 'axis_pitch'
    if np.std(yaw) < 1e-6 or np.std(pitch) < 1e-6:
        return False, 'shape'
    corr = float(np.corrcoef(yaw, pitch)[0, 1])
    if not np.isfinite(corr) or abs(corr) < .45:
        return False, 'shape'
    radius = np.hypot(yaw, pitch)
    peak = int(np.argmax(radius))
    if abs(float(yaw[peak])) < DIAG_MIN or abs(float(pitch[peak])) < DIAG_MIN:
        return False, 'shape'
    if corr * float(yaw[peak]) * float(pitch[peak]) <= 0:
        return False, 'shape'
    cum = _flow_cum(flow, valid)
    if span(cum[:, 0]) < 1.0 or span(cum[:, 1]) < 1.0:
        return False, 'flow'
    if _coherence(yaw, flow, valid, 0) <= 0 or _coherence(pitch, flow, valid, 1) <= 0:
        return False, 'flow'
    return True, ''


def _diag_hint(frames):
    """Live hint naming the missing motion, return circle or settle state."""
    _, yaw, pitch, _, _ = _frame_arrays(frames)
    span_y, span_p = float(span(yaw)), float(span(pitch))
    if span_y >= DIAG_MIN and span_p < DIAG_MIN:
        return '缺少低头或抬头，请与左右转头同时进行'
    if span_p >= DIAG_MIN and span_y < DIAG_MIN:
        return '缺少左右转头，请与低头或抬头同时进行'
    if span_y < DIAG_MIN or span_p < DIAG_MIN:
        return '请同时向一侧转头并低头或抬头，再回到中心圈'
    tail = _tail_slice(frames, DIAG_SETTLE)
    if len(tail) >= 3:
        ty = np.fromiter((fr.yaw for fr in tail), float, len(tail))
        tp = np.fromiter((fr.pitch for fr in tail), float, len(tail))
        if np.hypot(np.median(ty), np.median(tp)) > DIAG_CENTER_RADIUS:
            return '已检测到斜向移动，请沿斜线回到中心圈内并停稳'
    radius = np.hypot(yaw, pitch)
    if int(np.argmax(radius)) >= len(frames) - 1:
        return '请继续斜向转头并低头或抬头，再回到中心圈'
    return '请保持在中心圈内停稳'


def _fast_evidence(frames):
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    if len(frames) < 6 or float(valid.mean()) < MIN_FLOW_COVER:
        return None, 'track'
    head, tail = _head_tail(t, .15, .30)
    start_y = float(np.median(yaw[head]))
    end_y = float(np.median(yaw[tail]))
    turn = end_y - start_y
    if abs(turn) < FAST_MIN_DISP:
        return None, 'range'
    cum = _flow_cum(flow, valid)
    if span(cum[:, 0]) < FAST_FLOW_TRAVEL:
        return None, 'flow'
    if _coherence(yaw, flow, valid, 0) <= 0:
        return None, 'flow'
    total_flow = float(np.sum(np.where(valid, flow[:, 0], 0.)))
    if turn * total_flow <= 0:
        return None, 'flow'
    dt = np.diff(t)
    ok = valid[1:] & (dt > 0)
    if not ok.any():
        return None, 'flow'
    flow_speed = np.linalg.norm(flow[1:][ok], axis=1) / dt[ok]
    ang_speed = np.hypot(np.diff(yaw)[ok], np.diff(pitch)[ok]) / dt[ok]
    if flow_speed.max() < FAST_FLOW_SPEED or ang_speed.max() < FAST_ANG_SPEED:
        return None, 'speed'
    return turn, ''


def _holds_ok(frames, holds, min_duration=.28):
    if not holds:
        return False
    for h0, h1 in holds:
        if not (np.isfinite(h0) and np.isfinite(h1)) or h1 - h0 < min_duration:
            return False
        part = [f for f in frames if h0 - 1e-9 <= f.t <= h1 + 1e-9]
        if len(part) < 3 or part[-1].t - part[0].t < min_duration - .04:
            return False
        cov, med, _, _, _, _, _, _ = _flow_stats(part)
        if cov < .70 or med > STILL_MEDIAN_SPEED:
            return False
        _, yaw, pitch, _, _ = _frame_arrays(part)
        if span(yaw) > 2.5 or span(pitch) > 2.5:
            return False
    return True


def _return_evidence(frames):
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    if len(frames) < 4 or float(valid.mean()) < MIN_FLOW_COVER:
        return False, 'track'
    head, tail = _head_tail(t, .20, .25)
    start_y = float(np.median(yaw[head]))
    start_p = float(np.median(pitch[head]))
    end_y = float(np.median(yaw[tail]))
    end_p = float(np.median(pitch[tail]))
    if np.hypot(end_y, end_p) > 3.5:
        return False, 'center'
    if abs(start_y) > 3.5 or abs(start_p) > 4.0:
        moved = abs(end_y - start_y)
        if moved < 1.0 or abs(end_y) > abs(start_y) + .5:
            return False, 'move'
        if (end_y - start_y) * start_y >= 0:
            return False, 'move'
        cum = _flow_cum(flow, valid)
        if span(cum[:, 0]) < .8:
            return False, 'flow'
        if _coherence(yaw, flow, valid, 0) <= 0:
            return False, 'flow'
        total_flow = float(np.sum(np.where(valid, flow[:, 0], 0.)))
        if (end_y - start_y) * total_flow <= 0:
            return False, 'flow'
    return True, ''


def _nod_evidence(frames):
    t, yaw, pitch, flow, valid = _frame_arrays(frames)
    if len(frames) < 6 or float(valid.mean()) < MIN_FLOW_COVER:
        return False, 'track'
    if span(pitch) < NOD_MIN:
        return False, 'range'
    if span(yaw) > 8.0 or float(np.max(np.abs(yaw))) > NOD_YAW_MAX:
        return False, 'yaw'
    head, tail = _head_tail(t, .30, .40)
    if abs(float(np.median(pitch[head]))) > 3.5 or abs(float(np.median(yaw[head]))) > 4.5:
        return False, 'return'
    if abs(float(np.median(pitch[tail]))) > 3.0 or abs(float(np.median(yaw[tail]))) > 4.5:
        return False, 'return'
    if span(_flow_cum(flow, valid)[:, 1]) < 2.0:
        return False, 'flow'
    if _coherence(pitch, flow, valid, 1) <= 0:
        return False, 'flow'
    return True, ''


def _reason_message(label, reason):
    messages = {
        'track': '跟踪或光流不足，请让脸部保持在画面内并改善照明',
        'flow': '未检测到真实光流配合，请保持脸部完整入镜后重试',
        'range': '动作幅度不足或动作不正确，请按提示重新完成本步',
        'speed': '未检测到快速转头，请加快转头并停稳',
        'pitch': '请保持左右不动，只慢慢向左右转头',
        'shape': '两轴不同步，请沿同一条斜线同时转头和低头或抬头',
        'circle': '未回到中心圈，请沿斜线回到中心圈内并停稳',
        'start': '起点不在中心圈内，请先回到中心圈再开始斜向往返',
        'axis_yaw': '缺少左右转头，请与低头或抬头同时进行',
        'axis_pitch': '缺少低头或抬头，请与左右转头同时进行',
        'short': '动作过快或采样不足，请完整斜向往返并回到中心圈停稳',
        'return': '未回到正中或起点偏离，请回到正中重新完成本步',
        'settle': '动作后未停稳，请停住头部保持不动',
        'yaw': '本步只做低头抬头，头部保持左右不动',
        'center': '未回到正中，请正对屏幕并停稳',
        'move': '请转回正中，不要停在侧面',
    }
    return f'「{label}」{messages.get(reason, "动作不合格，请重新完成本步")}。'


class Guide:
    """Streaming, action-driven state machine. Buffers are bounded by time and size."""

    def __init__(self):
        self.step = 0
        self.done = False
        self.samples = []
        self.actions = []
        self.center = None
        self.step_actions = 0
        self.step_samples = 0
        self.hint = '请正视屏幕，保持静止不动'
        self.partial = 0.
        self._reset_step()

    def _reset_step(self):
        self.ring = deque()
        self.pre = deque()
        self.active = None
        self.phase = 0
        self.origin = None
        self.d1 = 0
        self.direct = False
        self.need_side = False
        self.ready = False
        self.fail_hint = None

    def _trim_pre(self, seconds):
        while self.pre and self.pre[-1].t - self.pre[0].t > seconds:
            self.pre.popleft()
        while len(self.pre) > 512:
            self.pre.popleft()

    def _onset_slice(self, threshold):
        if not self.pre:
            return []
        recent = [f for f in self.pre if f.t >= self.pre[-1].t - ONSET_MARGIN - 1e-9]
        if not recent:
            recent = [self.pre[-1]]
        for i, f in enumerate(recent):
            if threshold(f):
                return recent[i:]
        return recent[:1]

    def _diag_onset(self):
        """Start with a short pre-motion anchor that is still inside the center circle."""
        pre = list(self.pre)
        if not pre:
            return []
        inside = [i for i, fr in enumerate(pre)
                  if np.hypot(fr.yaw, fr.pitch) <= DIAG_CENTER_RADIUS]
        if not inside:
            return self._onset_slice(lambda fr: np.hypot(fr.yaw, fr.pitch) >= .6)
        end = inside[-1]
        earliest = pre[end].t - DIAG_START_ANCHOR
        start = end
        while start > 0 and pre[start - 1].t >= earliest - 1e-9:
            start -= 1
        return pre[start:]

    def _accept(self, name, frames, holds=()):
        start, end = frames[0].t, frames[-1].t
        for f in frames:
            self.samples.append(Sample(f.t, f.rotation, f.motion))
        self.actions.append(Action(name, start, end, tuple(holds)))

    def _advance(self):
        self.step += 1
        if self.step >= len(STEP_ACTIONS):
            self.step = len(STEP_ACTIONS)
            self.done = True
            return
        self.step_actions = len(self.actions)
        self.step_samples = len(self.samples)
        self._reset_step()

    def redo(self):
        if self.done:
            return False
        del self.actions[self.step_actions:]
        del self.samples[self.step_samples:]
        if self.step == 0:
            self.center = None
        self._reset_step()
        self.hint = '已重置本步，请重新完成当前动作'
        self.partial = 0.
        return True

    def fraction(self):
        if self.done:
            return .8
        inner = min(.95, max(0., self.partial))
        return min(.79, .8 * (self.step + inner) / len(STEP_ACTIONS))

    def recording(self):
        return Recording(list(self.samples), list(self.actions))

    @property
    def diagonal_radius(self):
        """Center-circle radius in degrees on the 3rd (diagonal) step, else None."""
        return DIAG_CENTER_RADIUS if self.step == 2 else None

    def push(self, t, rotation, motion):
        if self.done:
            return
        valid_rotation = np.isfinite(t) and _valid_rotation(rotation)
        if valid_rotation:
            center = self.center
            ang = angles(rotation, center) if center is not None else angles(rotation)
            yaw, pitch = float(ang[0]), float(ang[1])
            if not (np.isfinite(yaw) and np.isfinite(pitch)):
                valid_rotation = False
        if not valid_rotation:
            yaw = pitch = 0.
        clean = _clean_motion(motion) if valid_rotation else None
        frame = Frame(float(t), rotation if valid_rotation else None, clean, yaw, pitch)
        name = ('_initial_still', '_slow', '_diagonal', '_fast', '_return', '_nod', '_final_still')
        getattr(self, name[self.step] if self.step < len(name) else '_final_still')(frame)

    # ----- steps ----------------------------------------------------------
    def _initial_still(self, f):
        if f.rotation is None:
            self.ring.clear()
            self.hint = '未检测到人脸，请正视屏幕并保持不动'
            self.partial = 0.
            return
        self.ring.append(f)
        cut = f.t - (INITIAL_STILL + .5)
        while self.ring and self.ring[0].t < cut:
            self.ring.popleft()
        while len(self.ring) > MAX_FRAMES:
            self.ring.popleft()
        span_time = self.ring[-1].t - self.ring[0].t
        self.partial = min(.8, .8 * span_time / INITIAL_STILL)
        if span_time < INITIAL_STILL - 1e-9:
            self.hint = '请正视屏幕，保持静止不动'
            return
        win = [fr for fr in self.ring if fr.t >= f.t - INITIAL_STILL - 1e-9]
        if len(win) < 10 or win[-1].t - win[0].t < INITIAL_STILL - .12:
            return
        base = _initial_still_base(win)
        if base is None:
            self.hint = '请正视屏幕并保持静止，不要晃动'
            self.partial = min(self.partial, .4)
            return
        self.center = base
        self._accept('still', win)
        self._advance()
        self.hint = '已识别正视静止，请慢慢向左、右转头并回正'

    def _slow(self, f):
        if f.rotation is None:
            self.pre.clear()
            self.active = None
            self.ready = False
            self.hint = '跟踪中断，请回到正中重新做左右慢转'
            self.partial = 0.
            return
        if not self.ready:
            self.pre.clear()
            if abs(f.yaw) <= 3.0 and abs(f.pitch) <= 5.0:
                self.ready = True
            else:
                self.hint = '请先回到正中，再慢慢向左、右转头'
                return
        if self.active is None:
            self.pre.append(f)
            self._trim_pre(PRE_ROLL)
            if abs(f.yaw) >= 2.4:
                self.active = self._onset_slice(lambda fr: abs(fr.yaw) >= .8)
                self.pre.clear()
            else:
                self.hint = '慢慢向左转，再向右转，回到正中'
                self.partial = .05
                return
        else:
            self.active.append(f)
        buf = self.active
        dur = buf[-1].t - buf[0].t
        if dur > MAX_SLOW or len(buf) > MAX_FRAMES:
            self.active = None
            self.pre.clear()
            self.ready = False
            self.hint = '本步动作超时，请回到正中重新做左右慢转'
            self.partial = 0.
            return
        _, yaw, _, _, _ = _frame_arrays(buf)
        hi, lo = float(yaw.max()) >= SLOW_MIN, float(yaw.min()) <= -SLOW_MIN
        self.partial = .2 + (.25 if hi else 0.) + (.25 if lo else 0.)
        stable = _tail_stable(buf, SLOW_SETTLE, 1.8)
        at_center = abs(f.yaw) <= SLOW_END_YAW and abs(f.pitch) <= SLOW_END_PITCH
        if hi and lo and at_center and dur >= SLOW_SETTLE and stable:
            ok, _ = _slow_evidence(buf)
            if ok:
                self._accept('slow', buf)
                self._advance()
                self.hint = '已识别左右慢转，请小幅斜向往返，再回到正中'
                return
            self.active = None
            self.pre.clear()
            self.ready = True
            self.hint = '未检测到真实慢转光流，请回到正中重新慢慢转头'
            self.partial = 0.
            return
        if not hi and not lo:
            self.hint = '请慢慢向一侧转头'
        elif not (hi and lo):
            self.hint = '已检测到一侧慢转，请慢慢转向另一侧'
        elif not at_center:
            self.hint = '已检测到左右慢转，请慢慢回到正中'
        else:
            self.hint = '请保持在正中停稳'

    def _diagonal(self, f):
        if f.rotation is None:
            self.pre.clear()
            self.active = None
            self.ready = False
            self.fail_hint = None
            self.hint = '跟踪中断，请回到中心圈重新做斜向往返'
            self.partial = 0.
            return
        if not self.ready:
            self.pre.clear()
            if np.hypot(f.yaw, f.pitch) <= DIAG_CENTER_RADIUS:
                self.ready = True
            else:
                self.hint = '请先回到中心圈内，再小幅斜向往返'
                return
        if self.active is None:
            self.pre.append(f)
            self._trim_pre(PRE_ROLL)
            if np.hypot(f.yaw, f.pitch) >= DIAG_DETECT:
                self.fail_hint = None
                self.active = self._diag_onset()
                self.pre.clear()
            elif self.fail_hint is not None:
                self.hint = self.fail_hint
                self.partial = .05
                return
            else:
                self.hint = '请向左上、右上、左下或右下小幅斜向移动，再回到中心圈'
                self.partial = .05
                return
        else:
            self.active.append(f)
        buf = self.active
        dur = buf[-1].t - buf[0].t
        if dur > MAX_DIAGONAL or len(buf) > MAX_FRAMES:
            self.active = None
            self.pre.clear()
            self.ready = False
            self.fail_hint = None
            self.hint = '本步动作超时，请回到中心圈重新斜向往返'
            self.partial = 0.
            return
        t_buf, yaw, pitch, _, _ = _frame_arrays(buf)
        span_y, span_p = float(span(yaw)), float(span(pitch))
        both = span_y >= DIAG_MIN and span_p >= DIAG_MIN
        self.partial = .35 + (.25 if both else 0.)
        tail = _tail_slice(buf, DIAG_SETTLE)
        if both and len(tail) >= 3:
            ty = np.fromiter((fr.yaw for fr in tail), float, len(tail))
            tp = np.fromiter((fr.pitch for fr in tail), float, len(tail))
            if (np.hypot(np.median(ty), np.median(tp)) <= DIAG_CENTER_RADIUS
                    and _tail_stable(buf, DIAG_SETTLE, 1.8)):
                self.partial = .75
        if not _sample_quality(t_buf, 'diagonal'):
            self.hint = _diag_hint(buf)
            return
        ok, why = _diag_evidence(buf)
        if ok:
            self._accept('diagonal', buf)
            self._advance()
            self.hint = '已识别斜向往返，请快速向左或向右转头并停稳'
            return
        if why in ('circle', 'settle', 'short'):
            self.hint = _diag_hint(buf)
            return
        # A completed but wrong attempt fails in place, ready to retry from the circle.
        self.active = None
        self.pre.clear()
        self.ready = True
        self.partial = 0.
        self.fail_hint = _reason_message(LABELS['diagonal'], why)
        self.hint = self.fail_hint

    def _fast(self, f):
        if f.rotation is None:
            if self.active is not None:
                self.active = None
                self.origin = None
            self.pre.clear()
            self.hint = '跟踪中断，请重新快速转头并停稳'
            self.partial = .1 if self.phase == 0 else .55
            return
        if self.origin is None:
            self.origin = f.yaw
            self.pre.clear()
        if self.active is None:
            self.pre.append(f)
            self._trim_pre(PRE_FAST)
            if len(self.pre) >= 2:
                prev, curr = self.pre[-2], self.pre[-1]
                dt = curr.t - prev.t
                if dt > 0 and curr.motion is not None and prev.motion is not None:
                    ang_speed = np.hypot(curr.yaw - prev.yaw, curr.pitch - prev.pitch) / dt
                    flow_speed = float(np.hypot(curr.motion[0], curr.motion[1])) / dt
                    dy = curr.yaw - prev.yaw
                    disp = curr.yaw - self.origin
                    allowed = self.phase == 0 or disp * self.d1 < 0
                    if (allowed and abs(disp) >= FAST_TRIGGER and ang_speed >= FAST_ANG_SPEED
                            and flow_speed >= FAST_FLOW_SPEED and dy * disp > 0):
                        onset = 0
                        for j in range(len(self.pre) - 1, -1, -1):
                            if abs(self.pre[j].yaw - self.origin) <= .8:
                                onset = j
                                break
                        self.active = list(self.pre)[onset:]
                        self.pre.clear()
            if self.active is None:
                if self.phase == 0:
                    self.hint = '请快速向左或向右转头，然后停稳'
                    self.partial = .1
                else:
                    self.hint = '已停稳，请向另一侧快速转头并停稳'
                    self.partial = .5
                return
        else:
            self.active.append(f)
        buf = self.active
        dur = buf[-1].t - buf[0].t
        if dur > FAST_MAX_ACTION or len(buf) > MAX_FRAMES:
            self.active = None
            self.pre.clear()
            self.origin = f.yaw
            self.hint = '未检测到快速转头，请快速转头后停稳'
            self.partial = .1 if self.phase == 0 else .5
            return
        if dur < FAST_HOLD:
            self.partial = .25 if self.phase == 0 else .65
            self.hint = '快速转头中，转完请停住不动' if self.phase == 0 else '请向另一侧快速转头并停稳'
            return
        if not _stop_tail(buf, FAST_HOLD):
            self.partial = .35 if self.phase == 0 else .7
            self.hint = '转完后请停稳不动' if self.phase == 0 else '请向另一侧快速转头并停稳'
            return
        turn, why = _fast_evidence(buf)
        if turn is not None and self.phase == 1 and turn * self.d1 >= 0:
            turn, why = None, 'direction'
        if turn is not None:
            t_buf, yaw, _, _, _ = _frame_arrays(buf)
            _, tail_mask = _head_tail(t_buf, .1, .25)
            settled = float(np.median(yaw[tail_mask]))
            hold = (buf[-1].t - FAST_HOLD, buf[-1].t)
            if self.phase == 0:
                self._accept('fast', buf, (hold,))
                self.d1 = 1 if turn > 0 else -1
                self.phase = 1
                self.origin = settled
                self.active = None
                self.pre.clear()
                self.partial = .55
                self.hint = '已停稳，请向另一侧快速转头并停稳'
                return
            self._accept('fast', buf, (hold,))
            self._advance()
            self.hint = '已识别左右相反快转，请转回正中'
            return
        # A settled movement that lacks fast/opposite/flow evidence: redo from here.
        t_buf, yaw, _, _, _ = _frame_arrays(buf)
        _, tail_mask = _head_tail(t_buf, .1, .25)
        settled = float(np.median(yaw[tail_mask]))
        self.active = None
        self.pre.clear()
        self.origin = settled
        self.hint = {
            'track': '光流不足，请保持脸部在画面内重新快速转头',
            'flow': '未检测到真实转头，请重新快速转头并停稳',
            'range': '转头幅度不足，请再快一些并停稳',
            'speed': '请加快转头速度并停稳',
            'direction': '请向另一侧快速转头并停稳',
        }.get(why, '请重新快速转头并停稳')
        self.partial = .15 if self.phase == 0 else .55

    def _return(self, f):
        if f.rotation is None:
            had_active = self.active is not None
            self.active = None
            self.pre.clear()
            if self.direct:
                self.hint = '跟踪中断，请正视屏幕并保持正中'
            else:
                if had_active or self.origin is not None:
                    self.need_side = True
                self.hint = '跟踪中断，请回到转头停住的一侧重新回正'
            self.partial = .1
            return
        if self.origin is None:
            self.origin = f.yaw
            self.direct = abs(f.yaw) <= RETURN_NEAR_YAW and abs(f.pitch) <= RETURN_NEAR_PITCH
            self.pre.clear()
            self.active = None
            self.need_side = False
        if self.need_side:
            self.pre.clear()
            self.active = None
            if f.yaw * self.origin > 0 and abs(f.yaw) >= max(4.0, .55 * abs(self.origin)):
                self.origin = f.yaw
                self.need_side = False
                self.hint = '已回到起始一侧，请转回正中并停稳'
            else:
                self.hint = '请回到刚才转头停住的一侧，再转回正中'
            self.partial = .05
            return
        if self.direct:
            if abs(f.yaw) > 4.5 or abs(f.pitch) > 4.5:
                self.origin = f.yaw
                self.direct = False
                self.active = None
                self.pre.clear()
                self.hint = '请转回正中并停稳'
                self.partial = .1
                return
            if self.active is None:
                self.active = [f]
            else:
                self.active.append(f)
            if self.active[-1].t - self.active[0].t > RETURN_CENTER_HOLD + .4:
                self.active = [fr for fr in self.active
                               if fr.t >= f.t - (RETURN_CENTER_HOLD + .4) - 1e-9]
            if f.t - self.active[0].t >= RETURN_CENTER_HOLD - 1e-9:
                win = [fr for fr in self.active if fr.t >= f.t - RETURN_CENTER_HOLD - 1e-9]
                if (len(win) >= 4 and _tail_stable(win, RETURN_CENTER_HOLD, 2.0, flow_cov=.85)
                        and _tail_stable(win, RETURN_SETTLE, 1.8, flow_cov=.85)):
                    ok, _ = _return_evidence(win)
                    if ok:
                        self._accept('return', win)
                        self._advance()
                        self.hint = '已识别回正，请慢慢低头看仪表，再抬头回正'
                        return
            self.hint = '请正视屏幕，保持在正中停稳'
            self.partial = .3
            return
        if self.active is None:
            self.pre.append(f)
            self._trim_pre(PRE_FAST)
            sign = np.sign(self.origin)
            toward = (self.origin - f.yaw) * sign if abs(self.origin) > 1e-6 else 0.
            if toward >= 1.0:
                self.active = list(self.pre)[-2:] if len(self.pre) >= 2 else list(self.pre)
                self.pre.clear()
            else:
                self.hint = '请转回正中并停稳'
                self.partial = .1
                return
        else:
            self.active.append(f)
        buf = self.active
        dur = buf[-1].t - buf[0].t
        if dur > MAX_RETURN or len(buf) > MAX_FRAMES:
            self.active = None
            self.pre.clear()
            self.origin = None
            self.direct = False
            self.need_side = False
            self.hint = '回正超时，请重新转回正中并停稳'
            self.partial = .05
            return
        if (abs(f.yaw) <= 1.2 and abs(f.pitch) <= 2.5
                and dur >= max(RETURN_SETTLE, MIN_ACTION_DURATION['return'])
                and _tail_stable(buf, RETURN_SETTLE, 1.8)):
            ok, _ = _return_evidence(buf)
            if ok:
                self._accept('return', buf)
                self._advance()
                self.hint = '已识别回正，请慢慢低头看仪表，再抬头回正'
                return
            self.active = None
            self.pre.clear()
            self.need_side = True
            self.hint = '未检测到真实回正动作，请回到转头停住的一侧重新回正'
            self.partial = .05
            return
        self.hint = '请转回正中并停稳'
        self.partial = .4

    def _nod(self, f):
        if f.rotation is None:
            self.pre.clear()
            self.active = None
            self.ready = False
            self.hint = '跟踪中断，请回到正中重新低头抬头'
            self.partial = 0.
            return
        if not self.ready:
            self.pre.clear()
            if abs(f.yaw) <= 3.5 and abs(f.pitch) <= 3.0:
                self.ready = True
            else:
                self.hint = '请先回到正中，再低头抬头'
                return
        if abs(f.yaw) > 9.0:
            self.pre.clear()
            self.active = None
            self.ready = False
            self.hint = '本步只做低头抬头，头部保持左右不动'
            self.partial = 0.
            return
        if self.active is None:
            self.pre.append(f)
            self._trim_pre(PRE_ROLL)
            if abs(f.pitch) >= 1.6:
                self.active = self._onset_slice(lambda fr: abs(fr.pitch) >= .6)
                self.pre.clear()
            else:
                self.hint = '请慢慢低头看仪表，再抬头回正'
                self.partial = .05
                return
        else:
            self.active.append(f)
        buf = self.active
        dur = buf[-1].t - buf[0].t
        if dur > MAX_NOD or len(buf) > MAX_FRAMES:
            self.active = None
            self.pre.clear()
            self.ready = False
            self.hint = '本步动作超时，请回到正中重新低头抬头'
            self.partial = 0.
            return
        _, yaw, pitch, _, _ = _frame_arrays(buf)
        peak = float(np.max(np.abs(pitch)))
        self.partial = .4 if peak >= 3.0 else .15
        returned = abs(f.pitch) <= .6 and abs(f.yaw) <= 3.0
        if returned and dur >= NOD_SETTLE and _tail_stable(buf, NOD_SETTLE, 1.8):
            if peak >= NOD_MIN:
                ok, _ = _nod_evidence(buf)
                if ok:
                    self._accept('nod', buf)
                    self._advance()
                    self.hint = '已识别低头抬头，请正视屏幕并保持静止'
                    return
            if peak >= 2.5:
                self.active = None
                self.pre.clear()
                self.ready = True
                self.hint = '低头幅度不足或光流不足，请低头看仪表再抬头回正'
                self.partial = 0.
                return
        self.hint = '请抬头回正' if peak >= NOD_MIN else '请慢慢低头看仪表，再抬头回正'

    def _final_still(self, f):
        if f.rotation is None:
            self.ring.clear()
            self.hint = '未检测到人脸，请正视屏幕并保持静止'
            self.partial = .1
            return
        self.ring.append(f)
        cut = f.t - (FINAL_STILL + .5)
        while self.ring and self.ring[0].t < cut:
            self.ring.popleft()
        while len(self.ring) > MAX_FRAMES:
            self.ring.popleft()
        span_time = self.ring[-1].t - self.ring[0].t
        self.partial = min(.85, .85 * span_time / FINAL_STILL)
        if span_time < FINAL_STILL - 1e-9:
            self.hint = '请正视屏幕，保持在正中静止'
            return
        win = [fr for fr in self.ring if fr.t >= f.t - FINAL_STILL - 1e-9]
        if len(win) < 6 or win[-1].t - win[0].t < FINAL_STILL - .12:
            return
        if _final_still_ok(win):
            self._accept('final', win)
            self._advance()
            self.hint = '动作已完成，正在准备分析'
            self.partial = 1.
            return
        self.hint = '请正视屏幕，保持在正中静止'


def _preview_frame(image, pose, guide):
    tracked = _valid_rotation(pose.rotation)
    direction = None
    if tracked and guide.center is not None:
        yaw, pitch, _ = angles(pose.rotation, guide.center)
        # Camera yaw is left-positive; the plot uses the default flying convention.
        direction = (-float(yaw), float(pitch))
    small = cv.resize(overlay(image, pose), (320, 240), interpolation=cv.INTER_AREA)
    radius = guide.diagonal_radius if guide.step == 2 else None
    return cv.cvtColor(small, cv.COLOR_BGR2RGB), direction, guide.step, radius, bool(tracked)


def capture(camera_id, cancel, progress, *, retry=None, preview=None):
    progress(f'步骤 1/7 · {STEP_ACTIONS[0]}\n正在加载跟踪模型…', 0.)
    if cancel.is_set():
        return None
    tracker = Tracker('osf', 'cpu')
    if cancel.is_set():
        return None
    guide = Guide()
    last_preview = -1e9

    def publish(stamp, image, pose, reset):
        nonlocal preview, last_preview
        if preview is None or cancel.is_set():
            return
        try:
            if reset:
                preview(None, None, guide.step, None, False)
            if reset or stamp - last_preview >= .05 - 1e-6:
                last_preview = stamp
                preview(*_preview_frame(image, pose, guide))
        except Exception:
            # The optional display must not interrupt sampling or device release.
            preview = None

    best = 0.
    last_ui = -1e9
    last_step = None
    last_hint = None

    def emit(message, fraction, clock, force=False):
        nonlocal best, last_ui, last_step, last_hint
        if not force and clock - last_ui < .09:
            return
        fraction = min(.79, max(best, fraction))
        best = fraction
        progress(message, fraction)
        last_ui = clock
        last_step = guide.step
        last_hint = guide.hint

    def current_message(pose):
        hint = guide.hint.strip().replace('\n', ' ') or '请按提示完成动作'
        if pose.rotation is not None:
            if pose.motion is None or not np.isfinite(pose.motion).all():
                hint += ' · 光流不足'
            else:
                conf = getattr(pose, 'confidence', None)
                if conf is not None:
                    hint += f' · 跟踪 {conf:.0%}'
        step = min(guide.step, len(STEP_ACTIONS) - 1)
        return f'步骤 {step + 1}/7 · {STEP_ACTIONS[step]}\n{hint}'

    with open_camera(camera_id) as camera:
        progress(f'步骤 1/7 · {STEP_ACTIONS[0]}\n正在预热摄像头，请正视屏幕…', 0.)
        camera.lock()
        start = None
        last_t = None
        while not cancel.is_set():
            image = camera.read(timeout=1.)
            stamp = perf_counter() if camera_id == 'ps3eye' else camera.frame_time
            pose = tracker.update(image, stamp)
            retried = False
            if retry is not None and retry.is_set():
                retry.clear()
                guide.redo()
                retried = True
            if start is None:
                if retried:
                    emit(current_message(pose), guide.fraction(), stamp, force=True)
                if pose.rotation is None or not _valid_rotation(pose.rotation):
                    publish(stamp, image, pose, retried)
                    if stamp - last_ui >= .25:
                        message = (f'步骤 1/7 · {STEP_ACTIONS[0]}\n'
                                   '未检测到人脸，请正视屏幕并保持脸部在画面中间')
                        progress(message, 0.)
                        last_ui = stamp
                    continue
                start = stamp
                last_t = None
                last_ui = -1e9
            t = stamp - start
            if (not np.isfinite(t) or t < 0
                    or (last_t is not None and t <= last_t)):
                raise ValueError('采集时间异常，请检查摄像头后重试。')
            last_t = t
            if retried:
                emit(current_message(pose), guide.fraction(), t, force=True)
            guide.push(t, pose.rotation, pose.motion)
            if guide.done:
                emit(f'步骤 7/7 · {STEP_ACTIONS[6]}\n动作已识别完成，正在准备分析',
                     .79, t, force=True)
                break
            publish(stamp, image, pose, retried)
            changed = guide.step != last_step or guide.hint != last_hint
            emit(current_message(pose), guide.fraction(), t, force=changed)
    if retry is not None:
        retry.clear()
    if cancel.is_set() or not guide.done:
        return None
    return guide.recording()


class Trial:
    """Validate the recorded actions and score filters only over their dynamic intervals."""

    def __init__(self, recording):
        if isinstance(recording, Recording):
            rec = recording
        elif hasattr(recording, 'samples') and hasattr(recording, 'actions'):
            rec = Recording(list(recording.samples), list(recording.actions))
        else:
            samples = list(recording)
            if not samples:
                raise ValueError('采样不足或动作未完成，请按提示重试。')
            times = np.array([s.t for s in samples], dtype=float)
            if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError('采样时间异常，请检查摄像头后重试。')
            guide = Guide()
            for sample in samples:
                if guide.done:
                    break
                guide.push(sample.t, sample.rotation, sample.motion)
            if not guide.done:
                raise ValueError(guide.hint or '动作未完成或不符合要求，请按提示重试。')
            rec = guide.recording()
        self._build(rec)

    def _build(self, rec):
        actions = list(rec.actions)
        names = tuple(a.name for a in actions)
        if names != STEP_NAMES:
            raise ValueError('动作顺序不完整，请按向导完成全部动作。')
        for i, action in enumerate(actions):
            if (not np.isfinite(action.start) or not np.isfinite(action.end)
                    or action.end <= action.start):
                raise ValueError('动作有效区间无效，请重新完成校准。')
            if i and action.start <= actions[i - 1].end:
                raise ValueError('动作有效区间重叠，请重新完成校准。')
        buckets = [[] for _ in actions]
        for sample in rec.samples:
            matches = [i for i, a in enumerate(actions)
                       if a.start - 1e-9 <= sample.t <= a.end + 1e-9]
            if not matches:
                continue
            if len(matches) > 1:
                raise ValueError('动作有效区间重叠，请重新完成校准。')
            i = matches[0]
            if not _valid_rotation(sample.rotation):
                label = LABELS[actions[i].name]
                raise ValueError(f'「{label}」跟踪中断或丢失人脸，请保持脸部在画面内重试。')
            buckets[i].append(sample)
        for i, action in enumerate(actions):
            if not buckets[i]:
                raise ValueError(f'「{LABELS[action.name]}」缺少数据，请重新完成该动作。')
        self.actions = actions
        self.samples = []
        self._slices = []
        for bucket in buckets:
            start = len(self.samples)
            self.samples.extend(bucket)
            self._slices.append((start, len(self.samples)))
        self.t = np.array([s.t for s in self.samples], dtype=float)
        if (len(self.t) < 20 or not np.isfinite(self.t).all()
                or np.any(np.diff(self.t) <= 0)):
            raise ValueError('采样时间异常，请检查摄像头后重试。')
        dts = []
        for i, (s0, s1) in enumerate(self._slices):
            action = actions[i]
            label = LABELS[action.name]
            segment = self.t[s0:s1]
            dt = np.diff(segment)
            if np.any(dt <= 0):
                raise ValueError('采样时间异常，请检查摄像头后重试。')
            dts.append(dt)
            if not _sample_quality(segment, action.name):
                raise ValueError(f'「{label}」采样不足、频率过低或动作超时，请改善照明后重试。')
        all_dt = np.concatenate(dts)
        self.fps = 1. / float(np.median(all_dt))
        if not np.isfinite(self.fps) or self.fps < MIN_FPS:
            raise ValueError('采样不足或帧率过低。请改善照明，完成所有动作后重试。')
        first_frames = [Frame(s.t, s.rotation, s.motion, 0., 0.)
                        for s in buckets[0]]
        center = _initial_still_base(first_frames)
        if center is None:
            raise ValueError('开始时的正视静止不足。请正视屏幕并保持不动后重试。')
        self.center = center
        rotations = np.array([s.rotation for s in self.samples], dtype=float)
        self.raw = _relative_angles(rotations, center)
        if not np.isfinite(self.raw).all():
            raise ValueError('姿态角度异常，请检查摄像头后重试。')
        frames = []
        offset = 0
        for bucket in buckets:
            frames.append([Frame(s.t, s.rotation, s.motion,
                                 float(self.raw[offset + j, 0]),
                                 float(self.raw[offset + j, 1]))
                           for j, s in enumerate(bucket)])
            offset += len(bucket)
        self._masks = []
        n = len(self.t)
        for s0, s1 in self._slices:
            mask = np.zeros(n, dtype=bool)
            mask[s0:s1] = True
            self._masks.append(mask)
        self.stops = []
        for action in actions:
            for h0, h1 in action.holds:
                self.stops.append((self.t >= h0 - 1e-9) & (self.t <= h1 + 1e-9))
        self._validate(frames)

    def _validate(self, frames):
        masks = self._masks
        # Initial and final still windows.
        if not _still_flow_ok(frames[0]):
            raise ValueError(_reason_message(LABELS['still'], 'flow'))
        if not _final_still_ok(frames[7], max_center=4.5):
            raise ValueError(_reason_message(LABELS['final'], 'range'))
        if not _angle_stable(self.raw[masks[0], 0], self.raw[masks[0], 1], STILL_P90_ANGLE):
            raise ValueError(_reason_message(LABELS['still'], 'range'))
        if not _angle_stable(self.raw[masks[7], 0], self.raw[masks[7], 1], STILL_P90_ANGLE):
            raise ValueError(_reason_message(LABELS['final'], 'range'))
        ok, why = _slow_evidence(frames[1])
        if not ok:
            raise ValueError(_reason_message(LABELS['slow'], why))
        ok, why = _diag_evidence(frames[2])
        if not ok:
            raise ValueError(_reason_message(LABELS['diagonal'], why))
        turns = []
        for idx in (3, 4):
            turn, why = _fast_evidence(frames[idx])
            if turn is None:
                raise ValueError(_reason_message(LABELS['fast'], why))
            if not _holds_ok(frames[idx], self.actions[idx].holds):
                raise ValueError(_reason_message(LABELS['fast'], 'settle'))
            turns.append(turn)
        if turns[0] * turns[1] >= 0:
            raise ValueError('「快速转头」请向左右相反方向各快速转头一次并停稳。')
        if not _tail_stable(frames[5], RETURN_SETTLE, 1.8):
            raise ValueError(_reason_message(LABELS['return'], 'settle'))
        ok, why = _return_evidence(frames[5])
        if not ok:
            raise ValueError(_reason_message(LABELS['return'], why))
        ok, why = _nod_evidence(frames[6])
        if not ok:
            raise ValueError(_reason_message(LABELS['nod'], why))
        if not _tail_stable(frames[6], NOD_SETTLE, 1.8):
            raise ValueError(_reason_message(LABELS['nod'], 'settle'))
        if len(self.stops) != 2 or any(mask.sum() < 3 for mask in self.stops):
            raise ValueError('「快速转头」缺少每次转完后的停稳区间，请重新完成。')

    def metrics(self, view):
        t = self.t
        masks = self._masks
        still_values = []
        initial = masks[0] & ((t - t[0]) >= 2.2 - 1e-9)
        if initial.sum() >= 2:
            still_values.append(float(np.linalg.norm(span(view[initial]))))
        # Exclude the controller's short reacquisition blend, as in the initial hold.
        final = masks[-1] & (t >= self.actions[-1].start + .25)
        if final.sum() >= 2:
            still_values.append(float(np.linalg.norm(span(view[final]))))
        still = max(still_values) if still_values else 0.
        stop_values = [float(np.linalg.norm(span(view[m]))) for m in self.stops if m.sum() >= 2]
        stop = max(stop_values) if stop_values else 0.
        rough = []
        for action, mask in ((self.actions[1], masks[1]), (self.actions[2], masks[2])):
            times = np.arange(action.start, action.end, .08)
            if len(times) < 3:
                continue
            xy = np.column_stack([np.interp(times, t, view[:, axis]) for axis in (0, 1)])
            rough.append(float(np.mean(np.linalg.norm(np.diff(xy, n=2, axis=0), axis=1))))
        roughness = float(np.mean(rough)) if rough else 0.
        keep, delays = [], []
        segments = (
            ([masks[1]], 0),
            ([masks[2]], 0),
            ([masks[2]], 1),
            ([masks[3], masks[4]], 0),
            ([masks[6]], 1),
        )
        for segment_masks, axis in segments:
            raw_cat = np.concatenate([self.raw[m, axis] for m in segment_masks])
            out_cat = np.concatenate([view[m, axis] for m in segment_masks])
            keep.append(float(span(out_cat)) / max(.1, float(span(raw_cat))))
            errors = []
            for ms in range(0, 401, 10):
                err = []
                for m in segment_masks:
                    shifted = np.interp(t[m] - ms / 1000., t[m], self.raw[m, axis])
                    err.append((shifted - view[m, axis]) ** 2)
                errors.append(float(np.mean(np.concatenate(err))))
            delays.append(10 * int(np.argmin(errors)))
        return Metrics(still, roughness, stop, float(np.mean(delays)), np.array(keep))

    def replay(self, tuning, cancel):
        control = FlightPose(tuning=tuning)
        control.calibrate(0.)
        output = np.zeros_like(self.raw)
        base = self.t[0]
        starts = {np.flatnonzero(mask)[0] for mask in self._masks[1:]}
        for i, sample in enumerate(self.samples):
            if cancel.is_set():
                return None
            # Gaps between cues are not tracking losses. Reacquire consistently
            # at every new action rather than only when the user waited >150 ms.
            if i in starts:
                control.resume = True
            local = sample.t - base
            value, _ = control.update(local, sample.rotation, sample.motion)
            if value is not None:
                output[i] = value[:2]
            elif local >= 2.05:
                raise ValueError(control.notice or '正面校准失败，请正视屏幕并保持静止。')
        return self.metrics(output)


def analyze(recording, cancel, progress):
    def message(detail):
        return f'步骤 7/7 · {STEP_ACTIONS[6]}\n{detail}'
    if cancel.is_set():
        return None
    progress(message('采集完成，正在校验动作与跟踪质量'), .8)
    trial = Trial(recording)
    base = None
    for i, tuning in enumerate(CANDIDATES):
        progress(message(f'采集完成，正在比较预设 {i+1} / {len(CANDIDATES)}'),
                 .8 + .2 * i / len(CANDIDATES))
        result = trial.replay(tuning, cancel)
        if result is None or cancel.is_set():
            return None
        if base is None:
            base = best = result
            choice = DEFAULT_TUNING
        elif result.safe(base) and result.score() < best.score():
            best, choice = result, tuning
    profile = None
    if best.score() < base.score() * .96:
        profile = Profile(choice, round(trial.fps, 2))
        title = '建议个人预设（默认 → 个人）'
    else:
        title = '改善不明显，建议保留默认预设'
        best = base
    def comparison(a, b, unit):
        return f'{a:.2f} → {b:.2f}{unit}' if profile else f'{a:.2f}{unit}'
    summary = (f'{title} · {trial.fps:.1f} FPS\n'
               f'静止波动 {comparison(base.still, best.still, "°")}   急停波动 {comparison(base.stop, best.stop, "°")}\n'
               f'运动起伏 {comparison(base.roughness, best.roughness, "°")}   相对滞后 {comparison(base.lag, best.lag, " ms")}\n'
               f'斜向幅度保留 {comparison(100*min(base.retention[1:3]), 100*min(best.retention[1:3]), "%")}')
    return Report(profile, summary)


def run(camera_id, cancel, progress, *, retry=None, preview=None):
    if cancel.is_set():
        return None
    recording = capture(camera_id, cancel, progress, retry=retry, preview=preview)
    if cancel.is_set() or recording is None:
        return None
    return analyze(recording, cancel, progress)

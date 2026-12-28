"""Single-face tracking. Timestamps are monotonic seconds, angles are degrees."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
# Approximate rigid face, x right, y down, nose towards the camera. Not a metric scan.
FACE = np.array([(0, 0, 0), (0, 66, 34), (-45, -34, 28), (45, -34, 28),
                 (-29, 27, 23), (29, 27, 23), (-17, -32, 22), (17, -32, 22),
                 (0, -34, 16)], np.float64)


def intrinsics(w, h):
    f = .96 * w  # approximate PS Eye wide setting; no measured intrinsics
    return np.array([[f, 0., w / 2], [0., f, h / 2], [0., 0., 1.]])


def angles(rotation, center=None):
    # Express the motion in the neutral head frame, not the tilted camera frame.
    # Y-X-Z: look direction first, then roll about the current viewing axis.
    r = rotation if center is None else center.T @ rotation
    return np.degrees([np.arctan2(-r[0, 2], r[2, 2]),
                       np.arcsin(np.clip(-r[1, 2], -1., 1.)), np.arctan2(r[1, 0], r[1, 1])])


def neutral(samples, expected):
    if len(samples) < max(10, expected * .8):
        raise ValueError('有效人脸不足 80%，请靠近镜头、检查光照')
    u, _, vt = np.linalg.svd(np.median(samples, axis=0))
    base = u @ vt
    deviation = np.array([angles(r, base) for r in samples])
    if np.linalg.det(base) < 0 or np.percentile(abs(deviation), 90) > 3 or np.max(abs(angles(base))) > 48:
        raise ValueError('头位变化过大或偏离正面，请正视屏幕并保持静止')
    return base


@dataclass
class Pose:
    rotation: np.ndarray | None = None
    points: np.ndarray | None = None
    box: tuple | None = None
    confidence: float = 0.
    source: str = 'lost'
    inference_ms: float | None = None
    detected: bool = False
    motion: np.ndarray | None = None  # image motion before landmark re-localisation


class Tracker:
    def __init__(self, model='osf', device='cpu'):
        from landmarks import Landmarks
        self.landmarker = Landmarks(model, device)
        # OpenCV's Windows filename overload cannot read some Unicode ZIP paths.
        weights = np.fromfile(ROOT / 'detector/yunet/face.onnx', np.uint8)
        self.detector = cv.FaceDetectorYN.create('onnx', weights, np.empty(0, np.uint8), (320, 240), .68)
        self.last_detect = self.last_model = self.last_frame = -np.inf
        self.prev = self.pts = self.box = self.guess = None
        self.quality = 0.
        self.retry_after = -np.inf

    def detect(self, gray):
        h, w = gray.shape
        small = cv.resize(gray, (320, 240), interpolation=cv.INTER_AREA)
        _, faces = self.detector.detect(cv.cvtColor(small, cv.COLOR_GRAY2BGR))
        if faces is None:
            return None
        boxes = faces[:, :4] * [w / 320, h / 240, w / 320, h / 240]
        target = np.array([w/2, h/2]) if self.box is None else self.box[:2] + self.box[2:] / 2
        distances = np.linalg.norm(boxes[:, :2] + boxes[:, 2:] / 2 - target, axis=1)
        return boxes[np.argmin(distances / boxes[:, 2])]

    def flow(self, gray, result):
        params = dict(winSize=(21, 21), maxLevel=2,
                      criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, .03))
        # Only build image pyramids around the last tracked face, with motion margin.
        x, y, w, h = cv.boundingRect(self.pts)
        margin = max(48, max(w, h) // 3)
        left, top = max(0, x - margin), max(0, y - margin)
        roi = np.s_[top:y+h+margin, left:x+w+margin]
        origin = np.array([left, top], np.float32)
        local = self.pts - origin
        p, ok, err = cv.calcOpticalFlowPyrLK(self.prev[roi], gray[roi], local, None, **params)
        back, good, _ = cv.calcOpticalFlowPyrLK(gray[roi], self.prev[roi], p, None, **params)
        valid = (ok.ravel() & good.ravel()).astype(bool) & (err.ravel() < 28)
        valid &= np.linalg.norm(local - back, axis=1) < 1.6
        # A failed chin/eye track need not discard motion evidence from the
        # other points. Never mix the model's coordinate corrections into it.
        if valid.sum() < 6:
            return None
        p += origin
        delta = p - self.pts
        shift = np.median(delta[valid], axis=0)
        # Signed differential vertical travel across the two sides detects roll
        # even when the face centre is stationary. Normalise to a 150 px face.
        sides = np.sign(self.pts[:, 0] - self.pts[0, 0])
        twist = np.median(((delta[:, 1] - shift[1]) * sides)[valid])
        # Eyelids can move all four eye tracks vertically during a blink.
        central = valid & np.array([True, True, False, False, True, True, False, False, True])
        vertical = np.median(delta[central, 1]) if central.sum() >= 3 else shift[1]
        result.motion = np.array([shift[0], vertical, twist]) * (150. / max(60., self.box[2]))
        if not valid.all():
            return None
        self.box[:2] += shift
        return p

    def update(self, gray, t):
        h, w = gray.shape
        result = Pose()
        if self.pts is None and t < self.retry_after:
            return result
        self.retry_after = t + .075
        p = None
        if self.pts is not None and 0 < t - self.last_frame < .10:
            p = self.flow(gray, result)
        # Stagger periodic detection and landmark inference across separate frames.
        # If flow fails for just one frame, try the known box before a full re-scan.
        reacquire = self.box is None or t - self.last_frame >= .10
        refresh = p is None or t - self.last_model >= .12
        if reacquire or (not refresh and t - self.last_detect >= .65):
            box = self.detect(gray)
            result.detected = True
            self.last_detect = t
            if box is not None:
                self.box = box
            elif reacquire:
                return self.lost(result)
        if refresh:
            start = perf_counter()
            new, score = self.landmarker.predict(gray, tuple(self.box))
            result.inference_ms = (perf_counter() - start) * 1000
            if new is None or not np.isfinite(score) or score < .45:
                return self.lost(result)
            new = np.ascontiguousarray(new, dtype=np.float32)
            if p is not None and np.max(np.linalg.norm(new - p, axis=1)) < .12 * self.box[2]:
                new = .55 * new + .45 * p
            p = new
            self.quality = float(score)
            self.last_model = t
            result.source = 'model'
        else:
            result.source = 'flow'
        span = np.linalg.norm(p[2] - p[3])
        if not np.isfinite(p).all() or span < 20 or (p < 0).any() or (p >= [w, h]).any():
            return self.lost(result)
        k = intrinsics(w, h)
        img = p.astype(np.float64)
        if self.guess is None:
            ok, rv, tv = cv.solvePnP(FACE, img, k, None, flags=cv.SOLVEPNP_SQPNP)
        else:
            ok, rv, tv = cv.solvePnP(FACE, img, k, None, *self.guess, True)
        if not ok or tv[2, 0] <= 0:
            return self.lost(result)
        reproj = cv.projectPoints(FACE, rv, tv, k, None)[0].reshape(-1, 2)
        error = np.sqrt(np.mean(np.sum((reproj - img)**2, axis=1))) / span
        r = cv.Rodrigues(rv)[0]
        if not np.isfinite(error) or error > .17 or r[2, 2] < .18:
            return self.lost(result)
        self.guess = rv, tv
        self.last_frame, self.pts, self.prev = t, p, gray
        result.rotation, result.points, result.box = r, p, tuple(self.box)
        result.confidence = self.quality * max(0., 1 - error / .20)
        return result

    def lost(self, result):
        self.guess = self.box = self.pts = self.prev = None
        result.source = 'lost'
        return result


def overlay(gray, pose, xyz=None):
    image = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    if pose.rotation is not None:
        x, y, w, h = map(int, pose.box)
        cv.rectangle(image, (x, y), (x+w, y+h), (130, 200, 110), 1)
        for point in pose.points:
            cv.circle(image, tuple(point.astype(int)), 2, (40, 225, 255), -1, cv.LINE_AA)
        tip = pose.points[0].astype(int)
        for vec, color in zip(pose.rotation.T * [[1], [1], [-1]], [(50, 65, 245), (85, 245, 60), (255, 135, 50)]):
            cv.line(image, tuple(tip), tuple((tip + vec[:2] * 48).astype(int)), color, 2, cv.LINE_AA)
    text = 'LOST' if pose.rotation is None else f'{pose.source}  Q {pose.confidence:.2f}'
    if xyz is not None:
        text += '    Y %+5.1f    P %+5.1f' % tuple(xyz[:2])
        if len(xyz) == 3:
            text += '    R %+5.1f' % xyz[2]
    cv.rectangle(image, (0, 0), (image.shape[1], 30), (28, 23, 16), -1)
    cv.putText(image, text, (10, 21), cv.FONT_HERSHEY_SIMPLEX, .53, (235, 240, 240), 1, cv.LINE_AA)
    return image

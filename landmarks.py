"""Nine-point facial landmark inference for an already located grayscale face ROI.

Backends
--------
``model='osf'``
    OpenSeeFace ``lm_model1_opt.onnx`` (66-point heatmap model, 224x224 RGB input).
``model='mp'``
    MediaPipe Face Landmarker mesh (478-point model, 256x256 RGB input), using an
    ONNX conversion of Google's official ``face_landmarks_detector.tflite``.

The module performs landmark regression inside a caller-supplied face box only.
It does not detect faces, estimate pose, track faces, access cameras, or use the
network.  The session is configured for single-threaded, sequential execution.

Returned point order (image coordinates, +x right, +y down)
-----------------------------------------------------------
0  nose tip
1  chin
2  image-left eye outer corner   (smaller x; viewer's left, not the subject's left)
3  image-right eye outer corner  (larger x)
4  image-left mouth corner
5  image-right mouth corner
6  image-left eye inner corner
7  image-right eye inner corner
8  upper nasal bridge (between the eyes)

``predict(gray, box)`` returns ``(points, confidence)`` where ``points`` is a
``numpy.float32`` array of shape ``(9, 2)`` in original-image pixel coordinates
and ``confidence`` is a Python ``float`` in ``[0, 1]``.

Suggested acceptance thresholds
-------------------------------
``osf``: 0.60 (OpenSeeFace's own default; mean of the 66 clipped peak scores)
``mp`` : 0.50 (sigmoid of the model's face-presence logit)
"""

from __future__ import annotations

import hashlib
import math
import threading
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort

__all__ = [
    "Landmarks",
    "POINT_NAMES",
    "OSF_INDICES",
    "MP_INDICES",
    "INDEX_TABLE",
    "OSF_CONFIDENCE_THRESHOLD",
    "MP_CONFIDENCE_THRESHOLD",
]

#: Fixed, public point order returned by :meth:`Landmarks.predict`.
POINT_NAMES = (
    "nose_tip",
    "chin",
    "image_left_eye_outer",
    "image_right_eye_outer",
    "image_left_mouth_corner",
    "image_right_mouth_corner",
    "image_left_eye_inner",
    "image_right_eye_inner",
    "upper_nasal_bridge",
)

#: Raw landmark indices in the 66-point OpenSeeFace lm_model0/lm_model1 layout.
OSF_INDICES = (30, 8, 36, 45, 58, 62, 39, 42, 28)

#: Raw landmark indices in the 478-point MediaPipe Face Landmarker layout.
MP_INDICES = (1, 152, 33, 263, 61, 291, 133, 362, 6)

#: Raw-index table for both models, keyed by output point index (same order as POINT_NAMES).
INDEX_TABLE = {
    "osf": OSF_INDICES,
    "mp": MP_INDICES,
}

#: Suggested confidence cut-offs.  Scores below these can still be returned by predict().
OSF_CONFIDENCE_THRESHOLD = 0.6
MP_CONFIDENCE_THRESHOLD = 0.5

_MODEL_DIR = Path(__file__).resolve().parent / "models"
_MODEL_FILES = {
    "osf": _MODEL_DIR / "osf_lm_model1" / "lm_model1_opt.onnx",
    "mp": _MODEL_DIR / "mp_facemesh" / "mediapipe_face_mesh_478.onnx",
}
_MODEL_SHA256 = {
    "osf": "5bec42b298a24142cdb249a7256d65bc3fc0fbc673fa1752a64f4d7164719c9f",
    "mp": "c2f4f3c1c7c267b8c231ad526aad88ea2d9da1f80933f928fbcc27a14903c028",
}

# OpenSeeFace normalisation (RGB, 0..255 input scaled to 0..1, ImageNet statistics).
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# MediaPipe FaceMesh input and square ROI size relative to the longer box side.
_MP_INPUT_SIZE = 256
_MP_ROI_SCALE = 1.5
_MP_LANDMARK_OUTPUT = "Identity"
_MP_SCORE_OUTPUT = "Identity_1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


class Landmarks:
    """Single-threaded nine-point landmark predictor.

    Parameters
    ----------
    model : {'osf', 'mp'}
        ``'osf'`` selects OpenSeeFace lm_model1, ``'mp'`` selects the MediaPipe
        Face Landmarker 478-point mesh.
    device : {'cpu', 'gpu'}
        ``'cpu'`` uses ONNX Runtime's CPU execution provider.  ``'gpu'`` requires
        the DirectML execution provider (``DmlExecutionProvider``).  A GPU request
        that cannot be satisfied raises an error; it never silently falls back to
        the CPU provider.
    """

    def __init__(self, model: str, device: str):
        if not isinstance(model, str):
            raise TypeError(f"model must be 'osf' or 'mp', got {type(model).__name__}")
        if not isinstance(device, str):
            raise TypeError(f"device must be 'cpu' or 'gpu', got {type(device).__name__}")

        model = model.strip().lower()
        device = device.strip().lower()
        if model not in _MODEL_FILES:
            raise ValueError(f"model must be 'osf' or 'mp', got {model!r}")
        if device not in ("cpu", "gpu"):
            raise ValueError(f"device must be 'cpu' or 'gpu', got {device!r}")

        self.model = model
        self.device = device
        self._path = _MODEL_FILES[model]
        self._lock = threading.Lock()

        self._check_model_file(self._path, _MODEL_SHA256[model])
        self._session = self._create_session(self._path)
        self.providers = tuple(self._session.get_providers())
        self._input_name = self._session.get_inputs()[0].name

        if model == "osf":
            self._validate_osf_io()
        else:
            self._validate_mp_io()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _check_model_file(path: Path, expected_sha256: str) -> None:
        if not path.is_file():
            script = _MODEL_DIR / "scripts" / "download_models.py"
            raise FileNotFoundError(
                f"Model file not found: {path}. "
                f"Download the verified models with: python \"{script}\""
            )
        actual = _sha256(path)
        if actual != expected_sha256:
            raise RuntimeError(
                f"Model checksum mismatch for {path}: expected {expected_sha256}, got {actual}. "
                "Refusing to load a modified or corrupted model; re-download it with "
                f"python \"{_MODEL_DIR / 'scripts' / 'download_models.py'}\"."
            )

    def _create_session(self, path: Path) -> ort.InferenceSession:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3

        if self.device == "gpu":
            available = ort.get_available_providers()
            if "DmlExecutionProvider" not in available:
                raise RuntimeError(
                    "device='gpu' was requested, but this onnxruntime build has no "
                    f"DmlExecutionProvider (available: {available}). Refusing to fall back to CPU. "
                    "Install onnxruntime-directml or request device='cpu' explicitly."
                )
            # The DirectML EP does not use the memory pattern planner.
            options.enable_mem_pattern = False
            try:
                session = ort.InferenceSession(
                    str(path),
                    sess_options=options,
                    providers=[("DmlExecutionProvider", {"device_id": 0})],
                )
            except Exception as exc:
                raise RuntimeError(
                    "device='gpu' was requested, but the DirectML session could not be created. "
                    "No CPU fallback is performed. Check that a DirectML-capable GPU and driver "
                    f"are available (device_id=0). Underlying error: {exc}"
                ) from exc
            active = list(session.get_providers())
            # ORT appends the CPU EP internally for shape/unsupported nodes; the requested
            # provider must still be the primary (first) provider in the session.
            if not active or active[0] != "DmlExecutionProvider":
                raise RuntimeError(
                    "device='gpu' was requested, but DmlExecutionProvider is not the primary "
                    f"execution provider (active providers: {active}). Refusing CPU fallback."
                )
            return session

        try:
            session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError(
                f"device='cpu' was requested, but the CPU session could not be created: {exc}"
            ) from exc
        active = list(session.get_providers())
        if active != ["CPUExecutionProvider"]:
            raise RuntimeError(
                f"device='cpu' was requested, but unexpected execution providers are active: {active}"
            )
        return session

    def _validate_osf_io(self) -> None:
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("Unexpected OpenSeeFace model signature (expected one input, one output).")
        in_shape = list(inputs[0].shape)
        out_shape = list(outputs[0].shape)
        if len(in_shape) != 4 or list(in_shape[1:]) != [3, 224, 224]:
            raise RuntimeError(f"Unexpected OpenSeeFace input shape: {in_shape}")
        if len(out_shape) != 4 or list(out_shape[1:]) != [198, 28, 28]:
            raise RuntimeError(f"Unexpected OpenSeeFace output shape: {out_shape}")
        self._osf_input = inputs[0].name
        self._osf_output = outputs[0].name

    def _validate_mp_io(self) -> None:
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if len(inputs) != 1:
            raise RuntimeError("Unexpected MediaPipe model signature (expected one input).")
        in_shape = list(inputs[0].shape)
        if len(in_shape) != 4 or list(in_shape[1:]) != [_MP_INPUT_SIZE, _MP_INPUT_SIZE, 3]:
            raise RuntimeError(f"Unexpected MediaPipe input shape: {in_shape}")
        by_name = {output.name: output for output in outputs}
        if _MP_LANDMARK_OUTPUT not in by_name or _MP_SCORE_OUTPUT not in by_name:
            raise RuntimeError(
                f"Unexpected MediaPipe output names: {[output.name for output in outputs]}"
            )
        lm_shape = list(by_name[_MP_LANDMARK_OUTPUT].shape)
        score_shape = list(by_name[_MP_SCORE_OUTPUT].shape)
        if len(lm_shape) != 4 or list(lm_shape[1:]) != [1, 1, 478 * 3]:
            raise RuntimeError(f"Unexpected MediaPipe landmark output shape: {lm_shape}")
        if len(score_shape) != 4 or list(score_shape[1:]) != [1, 1, 1]:
            raise RuntimeError(f"Unexpected MediaPipe score output shape: {score_shape}")
        self._mp_input = inputs[0].name

    # --------------------------------------------------------------- validation
    @staticmethod
    def _check_gray(gray) -> np.ndarray:
        if not isinstance(gray, np.ndarray):
            raise TypeError(f"gray must be a numpy.ndarray, got {type(gray).__name__}")
        if gray.ndim != 2:
            raise ValueError(
                f"gray must be a 2D grayscale image (H, W); got shape {gray.shape}. "
                "Convert colour frames to grayscale before calling predict()."
            )
        if gray.dtype != np.uint8:
            raise TypeError(f"gray must have dtype uint8, got {gray.dtype}")
        height, width = gray.shape
        if height < 1 or width < 1:
            raise ValueError(f"gray must not be empty; got shape {gray.shape}")
        return gray

    @staticmethod
    def _check_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
        try:
            values = np.asarray(box, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError("box must be a four-element sequence (x, y, w, h)") from exc
        if values.shape != (4,):
            raise ValueError(f"box must contain exactly four values (x, y, w, h), got shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"box values must be finite, got {values.tolist()}")
        x, y, w, h = (float(value) for value in values)
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"box width and height must be positive, got {(x, y, w, h)}")

        xi, yi = int(round(x)), int(round(y))
        wi, hi = int(round(w)), int(round(h))
        if wi < 1 or hi < 1:
            raise ValueError(f"box is smaller than one pixel after rounding: {(x, y, w, h)}")

        left, top = max(0, xi), max(0, yi)
        right, bottom = min(width, xi + wi), min(height, yi + hi)
        if right <= left or bottom <= top:
            raise ValueError(
                f"box {(x, y, w, h)} does not overlap the {width}x{height} image"
            )
        return xi, yi, wi, hi

    # ------------------------------------------------------------------ predict
    def predict(self, gray: np.ndarray, box: Sequence[float]):
        """Predict nine landmarks for the face inside ``box``.

        Parameters
        ----------
        gray : numpy.ndarray
            Full grayscale source image, shape ``(H, W)``, dtype ``uint8``.
        box : sequence of 4 numbers
            Face box ``(x, y, w, h)`` in ``gray`` pixels (same convention as Haar
            or YuNet face boxes).  Boxes may extend slightly beyond the image.

        Returns
        -------
        points : numpy.ndarray
            ``float32`` array of shape ``(9, 2)`` in original-image pixel
            coordinates, ordered as documented in the module docstring.  Points
            are clipped to the valid image extent.  The model's raw output may be
            outside the box when the box is a poor fit.
        confidence : float
            Model confidence in ``[0, 1]``.  It is returned even when below the
            suggested threshold; the caller decides whether to accept the result.
        """
        gray = self._check_gray(gray)
        height, width = gray.shape
        x, y, w, h = self._check_box(box, width, height)

        if self.model == "osf":
            points, confidence = self._predict_osf(gray, x, y, w, h)
        else:
            points, confidence = self._predict_mp(gray, x, y, w, h)

        points = np.asarray(points, dtype=np.float32)
        confidence = float(confidence)
        if points.shape != (len(POINT_NAMES), 2):
            raise RuntimeError(f"Internal error: expected 9 landmark points, got {points.shape}")
        if not np.isfinite(points).all():
            raise RuntimeError("Landmark model produced non-finite coordinates.")
        if not math.isfinite(confidence):
            raise RuntimeError("Landmark model produced a non-finite confidence score.")

        points[:, 0] = np.clip(points[:, 0], 0.0, float(width - 1))
        points[:, 1] = np.clip(points[:, 1], 0.0, float(height - 1))
        confidence = float(min(max(confidence, 0.0), 1.0))
        return points, confidence

    def _predict_osf(
        self, gray: np.ndarray, x: int, y: int, w: int, h: int
    ) -> tuple[np.ndarray, float]:
        height, width = gray.shape
        margin_x = int(w * 0.1)
        margin_y = int(h * 0.125)
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(width, x + w + margin_x)
        y2 = min(height, y + h + margin_y)
        if x2 - x1 < 4 or y2 - y1 < 4:
            raise ValueError(
                "OpenSeeFace face ROI is too small or outside the image after crop margins: "
                f"{(x1, y1, x2, y2)}"
            )

        roi = gray[y1:y2, x1:x2]
        rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        normalised = resized.astype(np.float32) / np.float32(255.0)
        normalised = (normalised - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = np.ascontiguousarray(normalised.transpose(2, 0, 1)[None], dtype=np.float32)

        with self._lock:
            outputs = self._session.run([self._osf_output], {self._osf_input: tensor})
        out = np.asarray(outputs[0][0], dtype=np.float32)
        if out.shape != (198, 28, 28):
            raise RuntimeError(f"Unexpected OpenSeeFace output tensor shape: {out.shape}")

        num_points = 66
        grid = 28 * 28
        main = out[0:num_points].reshape(num_points, grid)
        peak_indices = main.argmax(axis=1)
        peak_scores = np.take_along_axis(main, peak_indices[:, None], axis=1).reshape(num_points)
        off_x = np.take_along_axis(
            out[66:132].reshape(num_points, grid), peak_indices[:, None], axis=1
        ).reshape(num_points)
        off_y = np.take_along_axis(
            out[132:198].reshape(num_points, grid), peak_indices[:, None], axis=1
        ).reshape(num_points)

        # OpenSeeFace calls the row offset t_off_x and the column offset t_off_y.
        # Convert its (row, column) convention to image (x, y) below.
        col = (peak_indices % 28).astype(np.float32)
        row = (peak_indices // 28).astype(np.float32)

        def _offset(values: np.ndarray) -> np.ndarray:
            clipped = np.clip(values, 1.0e-7, 1.0 - 1.0e-7).astype(np.float64)
            return (np.log(clipped / (1.0 - clipped)) / 16.0).astype(np.float32)

        res = 223.0
        x_rel = res * (col / 27.0) + res * _offset(off_y)
        y_rel = res * (row / 27.0) + res * _offset(off_x)
        scale_x = float(x2 - x1) / 224.0
        scale_y = float(y2 - y1) / 224.0

        all_points = np.empty((num_points, 2), dtype=np.float32)
        all_points[:, 0] = x1 + scale_x * x_rel
        all_points[:, 1] = y1 + scale_y * y_rel

        points = all_points[list(OSF_INDICES)]
        confidence = float(np.clip(peak_scores, 0.0, 1.0).mean())
        return points, confidence

    def _predict_mp(
        self, gray: np.ndarray, x: int, y: int, w: int, h: int
    ) -> tuple[np.ndarray, float]:
        height, width = gray.shape

        # Work with the part of the box that intersects the image, so boxes that
        # slightly cross an image edge still yield a well-defined in-image square.
        left = max(0, x)
        top = max(0, y)
        right = min(width, x + w)
        bottom = min(height, y + h)
        box_w = right - left
        box_h = bottom - top
        if box_w <= 0 or box_h <= 0:
            raise ValueError(f"MediaPipe face ROI does not overlap the image: {(left, top, right, bottom)}")

        side = int(round(max(box_w, box_h) * _MP_ROI_SCALE))
        side = min(max(side, 1), min(width, height))
        if side < 2:
            raise ValueError(f"Image is too small for MediaPipe FaceMesh ROI: {width}x{height}")

        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        x1 = int(round(center_x - side / 2.0))
        y1 = int(round(center_y - side / 2.0))
        x1 = min(max(x1, 0), width - side)
        y1 = min(max(y1, 0), height - side)
        x2 = x1 + side
        y2 = y1 + side

        roi = gray[y1:y2, x1:x2]
        rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        resized = cv2.resize(
            rgb, (_MP_INPUT_SIZE, _MP_INPUT_SIZE), interpolation=cv2.INTER_LINEAR
        )
        tensor = np.ascontiguousarray(
            (resized.astype(np.float32) / np.float32(255.0))[None], dtype=np.float32
        )

        with self._lock:
            outputs = self._session.run(
                [_MP_LANDMARK_OUTPUT, _MP_SCORE_OUTPUT], {self._mp_input: tensor}
            )
        mesh = np.asarray(outputs[0], dtype=np.float32).reshape(-1, 3)
        if mesh.shape != (478, 3):
            raise RuntimeError(f"Unexpected MediaPipe landmark output size: {mesh.shape}")

        logit = float(np.asarray(outputs[1]).reshape(-1)[0])
        if not math.isfinite(logit):
            raise RuntimeError(f"MediaPipe face-presence logit is non-finite: {logit}")
        confidence = _sigmoid(logit)

        scale = float(side) / float(_MP_INPUT_SIZE)
        all_points = np.empty((478, 2), dtype=np.float32)
        all_points[:, 0] = x1 + mesh[:, 0] * scale
        all_points[:, 1] = y1 + mesh[:, 1] * scale
        points = all_points[list(MP_INDICES)]
        return points, confidence

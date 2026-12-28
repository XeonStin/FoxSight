#!/usr/bin/env python3
"""Download and verify the pinned landmark models, licences, and test photo.

This script uses only the Python standard library.  Every asset is pinned to a
commit/tag and checked by exact byte size and SHA-256; a mismatching file is
never written to its final path.  Downloads go to new, separate directories
under ``models/``; this script lives in ``models/scripts/`` so code and
downloaded data are kept apart.

Usage (from any working directory):
    python models/scripts/download_models.py           # download missing files
    python models/scripts/download_models.py --check   # offline verification only
    python models/scripts/download_models.py --force   # re-download everything

The script only downloads from the pinned URLs listed below.  It does not run
any downloaded file and does not need onnxruntime.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1]

# Pinned upstream revisions (never use a moving branch in download URLs).
OSF_COMMIT = "50c09741897010faad721a218b2bbe14ecad6251"
MP_CONVERT_COMMIT = "42b7c495602ff24df2b9d1f1f669cb62a36480fb"
MP_LICENSE_TAG = "v0.10.14"
TEST_PHOTO_TAG = "v0.19.3"


def _jsdelivr(repo: str, revision: str, path: str) -> str:
    return f"https://cdn.jsdelivr.net/gh/{repo}@{revision}/{path}"


def _github_raw(repo: str, revision: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{path}"


@dataclass(frozen=True)
class Asset:
    key: str
    relative_path: str
    size: int
    sha256: str
    urls: tuple[str, ...]
    description: str


ASSETS: tuple[Asset, ...] = (
    Asset(
        key="osf_model",
        relative_path="osf_lm_model1/lm_model1_opt.onnx",
        size=4_842_329,
        sha256="5bec42b298a24142cdb249a7256d65bc3fc0fbc673fa1752a64f4d7164719c9f",
        urls=(
            _jsdelivr("emilianavt/OpenSeeFace", OSF_COMMIT, "models/lm_model1_opt.onnx"),
            _github_raw("emilianavt/OpenSeeFace", OSF_COMMIT, "models/lm_model1_opt.onnx"),
        ),
        description="OpenSeeFace lm_model1 ONNX (66 landmarks), BSD-2-Clause",
    ),
    Asset(
        key="osf_license",
        relative_path="licenses/OpenSeeFace-LICENSE.txt",
        size=1_364,
        sha256="28612834d7ca038a9009550e3869a67e6be3a87c238d997f58c0907e08744146",
        urls=(
            _jsdelivr("emilianavt/OpenSeeFace", OSF_COMMIT, "LICENSE"),
            _github_raw("emilianavt/OpenSeeFace", OSF_COMMIT, "LICENSE"),
        ),
        description="OpenSeeFace BSD 2-Clause licence",
    ),
    Asset(
        key="mp_model",
        relative_path="mp_facemesh/mediapipe_face_mesh_478.onnx",
        size=4_921_002,
        sha256="c2f4f3c1c7c267b8c231ad526aad88ea2d9da1f80933f928fbcc27a14903c028",
        urls=(
            _jsdelivr("masad-afk/face-models", MP_CONVERT_COMMIT, "mediapipe_face_mesh_478.onnx"),
            _github_raw("masad-afk/face-models", MP_CONVERT_COMMIT, "mediapipe_face_mesh_478.onnx"),
        ),
        description="MediaPipe face_landmarks_detector.tflite (Face Landmarker float16 bundle v1) -> ONNX, Apache-2.0",
    ),
    Asset(
        key="mp_license",
        relative_path="licenses/MediaPipe-LICENSE.txt",
        size=12_331,
        sha256="8707eef0533987efc5b155d64761eeb6e20793f50b9bd1a68dad1cf4719d0ed8",
        urls=(
            _jsdelivr("google-ai-edge/mediapipe", MP_LICENSE_TAG, "LICENSE"),
            _github_raw("google-ai-edge/mediapipe", MP_LICENSE_TAG, "LICENSE"),
        ),
        description="MediaPipe Apache License 2.0 (from the official google-ai-edge/mediapipe repository)",
    ),
    Asset(
        key="test_photo",
        relative_path="testdata/astronaut.png",
        size=791_555,
        sha256="88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
        urls=(
            _jsdelivr("scikit-image/scikit-image", TEST_PHOTO_TAG, "skimage/data/astronaut.png"),
            _github_raw("scikit-image/scikit-image", TEST_PHOTO_TAG, "skimage/data/astronaut.png"),
        ),
        description="Static public-domain NASA portrait (Eileen Collins) used only for tests",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_asset(asset: Asset, path: Path) -> tuple[bool, str]:
    """Return (ok, detail) without modifying anything."""
    if not path.is_file():
        return False, "missing"
    actual_size = path.stat().st_size
    if actual_size != asset.size:
        return False, f"size mismatch: expected {asset.size}, got {actual_size}"
    actual_hash = sha256_file(path)
    if actual_hash != asset.sha256:
        return False, f"sha256 mismatch: expected {asset.sha256}, got {actual_hash}"
    return True, "ok"


def _download_to_temp(asset: Asset, url: str, dest_dir: Path, timeout: float) -> Path:
    fd, temp_name = tempfile.mkstemp(prefix=f".{asset.key}.", suffix=".part", dir=str(dest_dir))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "FoxSight-model-downloader/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response, temp_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        return temp_path
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def fetch_asset(asset: Asset, force: bool = False, retries: int = 3, timeout: float = 60.0) -> bool:
    """Ensure one asset exists and matches its pinned size and SHA-256."""
    dest = MODELS_DIR / asset.relative_path
    if not force:
        ok, detail = verify_asset(asset, dest)
        if ok:
            print(f"[ok]       {asset.relative_path} (already verified, {asset.size} bytes)")
            return True
        if dest.exists():
            print(f"[mismatch] {asset.relative_path}: {detail}; re-downloading")

    dest.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in asset.urls:
        for attempt in range(1, retries + 1):
            temp_path: Path | None = None
            try:
                print(f"[download] {asset.relative_path} <- {url} (attempt {attempt}/{retries})")
                temp_path = _download_to_temp(asset, url, dest.parent, timeout)
                actual_size = temp_path.stat().st_size
                actual_hash = sha256_file(temp_path)
                if actual_size != asset.size or actual_hash != asset.sha256:
                    raise ValueError(
                        f"verification failed: expected {asset.size} bytes/{asset.sha256}, "
                        f"got {actual_size} bytes/{actual_hash}"
                    )
                os.replace(temp_path, dest)
                print(f"[saved]    {asset.relative_path} ({actual_size} bytes, sha256 verified)")
                return True
            except Exception as exc:
                errors.append(f"{url} (attempt {attempt}): {exc}")
                print(f"[retry]    {asset.relative_path}: {exc}", file=sys.stderr)
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
                if attempt < retries:
                    time.sleep(min(2.0 * attempt, 6.0))
    detail = "\n  ".join(errors[-len(asset.urls) * retries :])
    raise RuntimeError(
        f"Could not download and verify {asset.relative_path} ({asset.description}).\n"
        f"Attempts:\n  {detail}\n"
        "Check network access to cdn.jsdelivr.net / raw.githubusercontent.com and retry."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify pinned landmark model assets.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify local files offline; do not download anything",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download every asset even if a verified copy already exists",
    )
    args = parser.parse_args(argv)

    if args.check:
        failed = False
        for asset in ASSETS:
            path = MODELS_DIR / asset.relative_path
            ok, detail = verify_asset(asset, path)
            status = "ok" if ok else "FAIL"
            print(f"[{status:4s}] {asset.relative_path} ({asset.size} bytes, sha256 {asset.sha256[:12]}...): {detail}")
            failed |= not ok
        if failed:
            print("Verification failed: run this script without --check to download missing/corrupt assets.", file=sys.stderr)
            return 1
        print(f"All {len(ASSETS)} assets verified.")
        return 0

    for asset in ASSETS:
        fetch_asset(asset, force=args.force)
    print(f"All {len(ASSETS)} assets downloaded and verified in {MODELS_DIR}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

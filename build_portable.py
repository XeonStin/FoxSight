"""Build the FoxSight Windows x64 flight portable package.

Rebuild command (from the project root, Python 3.11 x64 with Tcl/Tk)::

    py -3.11 build_portable.py

The script creates/uses an isolated build virtual environment in ``build/venv``,
installs ``requirements-build.txt``, runs PyInstaller in one-folder mode into
a fresh ``build/dist-<version>*/FoxSight``, prunes development/lab-only payload, adds the runtime
documents and third-party licenses, verifies the frozen package with
``FoxSight.exe --self-test`` (no camera stream, no UDP socket), and writes::

    dist/FoxSight-v0.3.1-Windows-x64.zip

All intermediate files stay under ``build/``. The project ``.venv``, ``sessions``
and user settings are never touched.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zipfile

PROJECT = Path(__file__).resolve().parent
BUILD = PROJECT / "build"
VENV = BUILD / "venv"
VPY = VENV / "Scripts" / "python.exe"
REQUIREMENTS = PROJECT / "requirements-build.txt"
SPEC = BUILD / "FoxSight.spec"
VERSION = "0.3.1"
# A previous unpacked build may be in use. Never clean a runnable directory.
DIST_ROOT = BUILD / f"dist-{VERSION}"
for attempt in range(2, 10000):
    if not DIST_ROOT.exists():
        break
    DIST_ROOT = BUILD / f"dist-{VERSION}-{attempt}"
APP_DIR = DIST_ROOT / "FoxSight"
INTERNAL = APP_DIR / "_internal"
WORK_DIR = BUILD / "pyinstaller"
LICENSE_STAGE = BUILD / "licenses"
ZIP_PATH = PROJECT / "dist" / f"FoxSight-v{VERSION}-Windows-x64.zip"

MODEL_FILES = (
    ("detector/yunet/face.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("models/osf_lm_model1/lm_model1_opt.onnx", "5bec42b298a24142cdb249a7256d65bc3fc0fbc673fa1752a64f4d7164719c9f"),
)
OPENTRACK_GUIDE_IMAGES = (
    "01-folder.png",
    "02-profile.png",
    "03-input.png",
    "04-port.png",
    "05-output.png",
    "06-start.png",
    "07-check.png",
)

SPEC_TEXT = r'''# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_delvewheel_libs_directory, collect_submodules

PROJECT = Path(os.environ["FOXSIGHT_PROJECT_ROOT"]).resolve()

datas = [
    (str(PROJECT / "assets" / "valley.jpg"), "assets"),
    (str(PROJECT / "assets" / "opentrack" / "01-folder.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "02-profile.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "03-input.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "04-port.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "05-output.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "06-start.png"), "assets/opentrack"),
    (str(PROJECT / "assets" / "opentrack" / "07-check.png"), "assets/opentrack"),
    (str(PROJECT / "detector" / "yunet" / "face.onnx"), "detector/yunet"),
    (str(PROJECT / "models" / "osf_lm_model1" / "lm_model1_opt.onnx"), "models/osf_lm_model1"),
]
binaries = []
hiddenimports = [
    "cameras",
    "camera_picker",
    "cockpit",
    "flight",
    "tracking",
    "landmarks",
    "camera",
    "hotkeys",
    "smoothing",
    "alternatives",
    "cv2_enumerate_cameras",
    "cv2_enumerate_cameras.camera_info",
    "cv2_enumerate_cameras.windows_backend",
    "cv2_enumerate_cameras._windows_backend",
    "PIL.Image",
    "PIL.ImageTk",
    "PIL._imaging",
    "PIL._imagingtk",
    "tkinter",
    "tkinter.ttk",
    "tkinter.messagebox",
]

# cv2-enumerate-cameras is a delvewheel wheel: its native extension needs
# cv2_enumerate_cameras.libs/msvcp140-<hash>.dll located next to the package.
enum_datas, enum_binaries = collect_delvewheel_libs_directory("cv2_enumerate_cameras")
datas += enum_datas
binaries += enum_binaries
hiddenimports += [
    name for name in collect_submodules("cv2_enumerate_cameras")
    if not name.endswith((".linux_backend", ".macos_backend", ".opencv_backend"))
]

excludes = [
    # Lab, recording and test modules are shipped as source only, not in the flight package.
    "app", "recording", "benchmark", "filter_compare", "stability_compare",
    "smoke", "test_flight", "test_tracker", "test_cameras", "test_picker",
    "test_scene", "test_headview",
    # Unused packages from the build environment and onnxruntime's optional API layers.
    "psutil", "pynvml", "nvidia_ml_py",
    "sympy", "mpmath", "coloredlogs", "humanfriendly", "pyreadline3",
    "flatbuffers", "google", "protobuf", "packaging",
    "onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools",
    "onnxruntime.datasets", "onnxruntime.backend", "onnxruntime.experimental",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "matplotlib", "scipy", "pytest",
]

a = Analysis(
    [str(PROJECT / "portable.py")],
    pathex=[str(PROJECT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FoxSight",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="FoxSight",
)
'''

VC_NOTICE = """Microsoft Visual C++ Runtime Notice
===================================

This package redistributes Microsoft Visual C++ runtime library files
(VCRUNTIME140.dll, VCRUNTIME140_1.dll, MSVCP140.dll, MSVCP140_1.dll and the
hashed MSVCP140 runtime under cv2_enumerate_cameras.libs) because the bundled
Python, OpenCV, ONNX Runtime and cv2-enumerate-cameras binaries depend on them.

These runtime files are Microsoft redistributable components and are governed
by the Microsoft Visual Studio / Microsoft Visual C++ Redistributable license
terms. See https://visualstudio.microsoft.com/license-terms/ for the current
terms. No Microsoft product is modified by this package.
"""

NOTICE_INDEX = """FoxSight v{version} - Windows x64 flight portable package
================================================================

Bundled third-party components and their license texts in this directory:

  FoxSight-LICENSE.txt                  FoxSight original code and procedural cockpit panorama (MIT)
  YuNet-LICENSE.txt                     YuNet face detector model (MIT)
  OpenSeeFace-LICENSE.txt               OpenSeeFace lm_model1 model (BSD-2-Clause)
  opencv-python-LICENSE.txt             opencv-python wrapper/loader (MIT)
  OpenCV-LICENSE-3RD-PARTY.txt          OpenCV binary (Apache-2.0) and built-in third-party notices
  ONNX-Runtime-LICENSE.txt              ONNX Runtime CPU (MIT)
  ONNX-Runtime-ThirdPartyNotices.txt    Third-party code built into ONNX Runtime
  NumPy-LICENSE.txt                     NumPy and bundled numerical libraries (BSD-3-Clause et al.)
  Pillow-LICENSE.txt                    Pillow (MIT-CMU)
  cv2-enumerate-cameras-LICENSE.txt     cv2-enumerate-cameras (MIT)
  OpenSSL-LICENSE.txt                   OpenSSL 3 runtime bundled with Python (Apache-2.0)
  Python-LICENSE.txt                    Python 3.11 (PSF License)
  PyInstaller-COPYING.txt               PyInstaller bootloader (GPL-2.0-or-later with Bootloader Exception)
  Tcl-Tk-license.terms                  Tcl/Tk runtime (BSD-style)
  VC-Runtime-NOTICE.txt                 Microsoft Visual C++ runtime notice

Runtime components included in the package:
  Python 3.11.9 x64 (OpenSSL 3), Tcl/Tk 8.6, NumPy 1.26.4, OpenCV 4.11.0.86,
  Pillow 11.3.0, ONNX Runtime 1.22.0 (CPU only), cv2-enumerate-cameras 1.4.0,
  YuNet face detector and OpenSeeFace lm_model1 ONNX models.
  PyInstaller 6.22.3 bootloader and runtime modules (build tool, not a runtime API).

This package does not bundle MediaPipe FaceMesh, test data, lab/recording code,
FFmpeg libraries, or the DirectML ONNX Runtime provider.
"""


def run(args: list[str], *, env: dict | None = None, timeout: float | None = None) -> None:
    print("+", " ".join(str(a) for a in args), flush=True)
    result = subprocess.run(args, cwd=str(PROJECT), env=env, timeout=timeout)
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit code {result.returncode}: {args[0]}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_python311() -> list[str]:
    if sys.version_info[:2] == (3, 11) and struct.calcsize("P") == 8:
        return [sys.executable]
    py = shutil.which("py")
    if py:
        return [py, "-3.11"]
    raise SystemExit("Python 3.11 x64 is required (py launcher or 64-bit python.exe).")


def ensure_venv() -> None:
    base = find_python311()
    check = (
        "import struct, sys, tkinter; "
        "assert sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8"
    )
    run(base + ["-I", "-c", check])
    if not VPY.is_file():
        print(f"Creating isolated build environment: {VENV}", flush=True)
        run(base + ["-m", "venv", str(VENV)])
    check_venv = (
        "import struct, sys; "
        "assert sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 "
        "and sys.prefix != sys.base_prefix"
    )
    run([str(VPY), "-I", "-c", check_venv])
    run([str(VPY), "-I", "-m", "pip", "install", "--disable-pip-version-check", "-r", str(REQUIREMENTS)])
    run([str(VPY), "-I", "-m", "pip", "check"])


def check_environment() -> None:
    check = (
        "import onnxruntime as ort, cv2, numpy, PIL, cv2_enumerate_cameras; "
        "providers = ort.get_available_providers(); "
        "assert 'CPUExecutionProvider' in providers and 'DmlExecutionProvider' not in providers, providers; "
        "assert cv2.__version__ == '4.11.0', cv2.__version__; "
        "assert numpy.__version__ == '1.26.4', numpy.__version__; "
        "assert PIL.__version__ == '11.3.0', PIL.__version__; "
        "assert ort.__version__.startswith('1.22.'), ort.__version__; "
        "assert cv2_enumerate_cameras.__version__ == '1.4.0', cv2_enumerate_cameras.__version__; "
        "print('runtime deps:', ort.__version__, providers, cv2.__version__, numpy.__version__, PIL.__version__)"
    )
    run([str(VPY), "-I", "-c", check])


def check_inputs() -> None:
    for relative, expected in MODEL_FILES:
        path = PROJECT / relative
        if not path.is_file():
            raise SystemExit(f"missing model file: {path}")
        actual = sha256(path)
        if actual != expected:
            raise SystemExit(f"model checksum mismatch for {path}: {actual} != {expected}")
    for name in OPENTRACK_GUIDE_IMAGES:
        if not (PROJECT / "assets" / "opentrack" / name).is_file():
            raise SystemExit(f"missing opentrack guide image: assets/opentrack/{name}")
    for name in ("assets/valley.jpg", "headview.py", "scene.py", "opentrack_profile.py",
                 "winpanorama.py", "windib.py", "wizard.py", "calibration.py", "presets.py",
                 "portable.py", "cockpit.py", "cameras.py", "flight.py", "tracking.py",
                 "landmarks.py", "camera.py", "camera_picker.py", "Flight.txt", "DCS-FoxSight.ini"):
        if not (PROJECT / name).is_file():
            raise SystemExit(f"missing project input: {name}")
    if not REQUIREMENTS.is_file():
        raise SystemExit(f"missing {REQUIREMENTS}")


def write_spec() -> None:
    SPEC.write_text(SPEC_TEXT, encoding="utf-8")


def prune_dist() -> None:
    removed: list[tuple[str, int]] = []

    def drop(path: Path) -> None:
        if not path.exists():
            return
        if path.is_dir():
            size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            shutil.rmtree(path)
        else:
            size = path.stat().st_size
            path.unlink()
        removed.append((str(path.relative_to(INTERNAL)), size))

    # OpenCV's FFmpeg video-file backend is only used by the lab/recording code.
    for path in (INTERNAL / "cv2").glob("opencv_videoio_ffmpeg*.dll"):
        drop(path)
    # Haar cascades are not used by the YuNet detector.
    drop(INTERNAL / "cv2" / "data")

    # Image codecs/formats and font support are not used by the flight preview.
    for pattern in ("_avif*.pyd", "_webp*.pyd", "_imagingcms*.pyd", "_imagingft*.pyd",
                    "_imagingmath*.pyd", "_imagingmorph*.pyd"):
        for path in (INTERNAL / "PIL").glob(pattern):
            drop(path)

    # ONNX Runtime's optional high-level tools, if collected by a hook.
    for name in ("transformers", "quantization", "tools", "datasets", "backend"):
        drop(INTERNAL / "onnxruntime" / name)

    # Never ship Python caches or type stubs.
    for path in list(INTERNAL.rglob("__pycache__")):
        if path.exists():
            drop(path)
    for path in list(INTERNAL.rglob("*.pyi")):
        if path.exists():
            drop(path)

    total = sum(size for _, size in removed)
    print(f"Pruned {len(removed)} entries, {total / 1e6:.1f} MB:", flush=True)
    for name, size in sorted(removed, key=lambda item: -item[1])[:20]:
        print(f"  - {name} ({size / 1e6:.2f} MB)")


def copy_licenses() -> None:
    site = VENV / "Lib" / "site-packages"
    if LICENSE_STAGE.exists():
        shutil.rmtree(LICENSE_STAGE)
    LICENSE_STAGE.mkdir(parents=True)

    def first(pattern: str) -> Path:
        matches = sorted(site.glob(pattern))
        if not matches:
            raise SystemExit(f"license source not found: {pattern}")
        return matches[0]

    base_prefix = None
    for line in (VENV / "pyvenv.cfg").read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("home"):
            base_prefix = Path(line.split("=", 1)[1].strip())
            break
    if base_prefix is None or not base_prefix.is_dir():
        raise SystemExit("cannot determine base Python directory for licenses")

    sources = {
        "FoxSight-LICENSE.txt": PROJECT / "LICENSE",
        "YuNet-LICENSE.txt": PROJECT / "detector" / "license" / "LICENSE",
        "OpenSeeFace-LICENSE.txt": PROJECT / "models" / "licenses" / "OpenSeeFace-LICENSE.txt",
        "opencv-python-LICENSE.txt": site / "cv2" / "LICENSE.txt",
        "OpenCV-LICENSE-3RD-PARTY.txt": site / "cv2" / "LICENSE-3RD-PARTY.txt",
        "ONNX-Runtime-LICENSE.txt": site / "onnxruntime" / "LICENSE",
        "ONNX-Runtime-ThirdPartyNotices.txt": site / "onnxruntime" / "ThirdPartyNotices.txt",
        "NumPy-LICENSE.txt": first("numpy-*.dist-info/LICENSE.txt"),
        "Pillow-LICENSE.txt": first("pillow-*.dist-info/licenses/LICENSE"),
        "cv2-enumerate-cameras-LICENSE.txt": first("cv2_enumerate_cameras-*.dist-info/licenses/LICENSE"),
        "Python-LICENSE.txt": base_prefix / "LICENSE.txt",
        "PyInstaller-COPYING.txt": first("pyinstaller-*.dist-info/licenses/COPYING.txt"),
        "Tcl-Tk-license.terms": base_prefix / "tcl" / "tk8.6" / "license.terms",
    }
    for target_name, source in sources.items():
        if not source.is_file():
            raise SystemExit(f"missing license file: {source}")
        shutil.copy2(source, LICENSE_STAGE / target_name)
    apache = (PROJECT / "models" / "licenses" / "MediaPipe-LICENSE.txt").read_text(encoding="utf-8")
    (LICENSE_STAGE / "OpenSSL-LICENSE.txt").write_text(
        "OpenSSL 3.x\nCopyright (c) 1998-2023 The OpenSSL Project. All rights reserved.\n\n"
        "The OpenSSL runtime DLLs bundled with Python (libcrypto-3.dll, libssl-3.dll)\n"
        "are licensed under the Apache License, Version 2.0.\n\n" + apache,
        encoding="utf-8",
    )
    (LICENSE_STAGE / "VC-Runtime-NOTICE.txt").write_text(VC_NOTICE, encoding="utf-8")
    (LICENSE_STAGE / "THIRD-PARTY-NOTICES.txt").write_text(NOTICE_INDEX.format(version=VERSION), encoding="utf-8")

    for name in ("Flight.txt", "DCS-FoxSight.ini"):
        shutil.copy2(PROJECT / name, APP_DIR / name)
    shutil.copytree(LICENSE_STAGE, APP_DIR / "licenses")


def audit_dist() -> None:
    required = [
        APP_DIR / "FoxSight.exe",
        APP_DIR / "Flight.txt",
        APP_DIR / "DCS-FoxSight.ini",
        APP_DIR / "licenses" / "THIRD-PARTY-NOTICES.txt",
        APP_DIR / "licenses" / "OpenSeeFace-LICENSE.txt",
        APP_DIR / "licenses" / "YuNet-LICENSE.txt",
        APP_DIR / "licenses" / "OpenSSL-LICENSE.txt",
        APP_DIR / "licenses" / "VC-Runtime-NOTICE.txt",
        INTERNAL / "detector" / "yunet" / "face.onnx",
        INTERNAL / "models" / "osf_lm_model1" / "lm_model1_opt.onnx",
        INTERNAL / "cv2_enumerate_cameras" / "_windows_backend.pyd",
        INTERNAL / "cv2_enumerate_cameras.libs",
    ]
    for path in required:
        if not path.exists():
            raise SystemExit(f"missing required bundled item: {path}")
    if sha256(INTERNAL / "assets/valley.jpg") != sha256(PROJECT / "assets/valley.jpg"):
        raise SystemExit("bundled panorama checksum mismatch")
    guide_dir = INTERNAL / "assets" / "opentrack"
    for name in OPENTRACK_GUIDE_IMAGES:
        bundled = guide_dir / name
        source = PROJECT / "assets" / "opentrack" / name
        if not bundled.is_file():
            raise SystemExit(f"missing bundled opentrack guide image: {name}")
        if sha256(bundled) != sha256(source):
            raise SystemExit(f"bundled opentrack guide image checksum mismatch: {name}")
    if sorted(path.name for path in guide_dir.iterdir()) != sorted(OPENTRACK_GUIDE_IMAGES):
        raise SystemExit("unexpected files in bundled assets/opentrack")
    for relative, expected in MODEL_FILES:
        if sha256(INTERNAL / relative) != expected:
            raise SystemExit(f"bundled model checksum mismatch: {relative}")
    if not list((INTERNAL / "cv2_enumerate_cameras.libs").glob("msvcp140-*.dll")):
        raise SystemExit("cv2_enumerate_cameras.libs/msvcp140-<hash>.dll was not collected")
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "MSVCP140_1.dll"):
        if not (INTERNAL / name).is_file():
            raise SystemExit(f"required VC runtime DLL is missing from _internal: {name}")
    for path in INTERNAL.rglob("*"):
        name = path.name.lower()
        if "dml" in name and name.endswith(".dll"):
            raise SystemExit(f"unexpected DirectML library in package: {path}")
    if (INTERNAL / "cv2" / "opencv_videoio_ffmpeg4110_64.dll").exists():
        raise SystemExit("OpenCV FFmpeg DLL was not removed")
    if any((INTERNAL / "onnxruntime" / name).exists() for name in ("transformers", "quantization", "tools", "datasets")):
        raise SystemExit("unused onnxruntime tools were not removed")


def run_self_test() -> None:
    print("Running packaged FoxSight.exe --self-test (no windows, camera stream or UDP)...", flush=True)
    result = subprocess.run([str(APP_DIR / "FoxSight.exe"), "--self-test"], cwd=str(APP_DIR), timeout=180)
    if result.returncode != 0:
        raise SystemExit(f"FoxSight.exe --self-test failed with exit code {result.returncode}")
    print("FoxSight.exe --self-test passed.", flush=True)


def make_zip() -> None:
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    files = sorted((p for p in APP_DIR.rglob("*") if p.is_file()), key=lambda p: p.relative_to(APP_DIR).as_posix())
    print(f"Creating {ZIP_PATH} with {len(files)} files...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            arcname = (Path("FoxSight") / path.relative_to(APP_DIR)).as_posix()
            archive.write(path, arcname)
    digest = sha256(ZIP_PATH)
    size = ZIP_PATH.stat().st_size
    app_size = sum(p.stat().st_size for p in APP_DIR.rglob("*") if p.is_file())
    ZIP_PATH.with_suffix('.sha256').write_text(f"{digest}  {ZIP_PATH.name}\n", encoding="utf-8", newline='\n')
    print(f"Package: {ZIP_PATH}", flush=True)
    print(f"Unpacked size: {app_size / 1e6:.1f} MB; ZIP size: {size / 1e6:.1f} MB", flush=True)
    print(f"SHA-256: {digest}", flush=True)


def main() -> None:
    print(f"FoxSight portable build v{VERSION}", flush=True)
    check_inputs()
    ensure_venv()
    check_environment()
    write_spec()
    DIST_ROOT.mkdir(exist_ok=False)
    print(f"Unpacked flight app: {APP_DIR}", flush=True)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    env = os.environ.copy()
    env["FOXSIGHT_PROJECT_ROOT"] = str(PROJECT)
    run(
        [str(VPY), "-I", "-m", "PyInstaller", "--noconfirm", "--clean",
         "--distpath", str(DIST_ROOT), "--workpath", str(WORK_DIR), str(SPEC)],
        env=env,
    )
    if not APP_DIR.is_dir():
        raise SystemExit(f"PyInstaller did not produce {APP_DIR}")
    prune_dist()
    copy_licenses()
    audit_dist()
    run_self_test()
    make_zip()
    print("Done. Rebuild with: py -3.11 build_portable.py", flush=True)


if __name__ == "__main__":
    main()

@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto verify
if exist .venv goto badenv
py -3.11 -I -c "import struct, tkinter; assert struct.calcsize('P') == 8" || goto needpython
py -3.11 -I -m venv .venv || goto fail
:verify
"%PY%" -I -c "import struct, sys, tkinter; assert sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 and sys.prefix != sys.base_prefix" || goto badenv
"%PY%" -I models\scripts\download_models.py --check || goto fail
"%PY%" -I -c "from hashlib import sha256; from pathlib import Path; assert sha256(Path('detector/yunet/face.onnx').read_bytes()).hexdigest() == '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4', 'YuNet mismatch: extract a fresh FoxSight archive'" || goto fail
"%PY%" -I -m pip install -r requirements.txt || goto fail
"%PY%" -I -m pip check || goto fail
"%PY%" -I -c "import cv2, numpy, onnxruntime, PIL.ImageTk, psutil; assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()" || goto fail
echo FoxSight is ready. Open Flight.cmd to start.
pause
exit /b 0
:needpython
echo Install Python 3.11 x64 with Tcl/Tk and the py launcher from python.org.
goto fail
:badenv
echo Existing .venv is incomplete or incompatible. Try a fresh FoxSight folder.
:fail
echo Setup failed. See the error above and README.md.
pause
exit /b 1

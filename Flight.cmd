@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\pythonw.exe" (
    echo Run Setup.cmd first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -I -X utf8 -c "import os,sys,runpy; sys.path.insert(0,os.getcwd()); runpy.run_module('cockpit',run_name='__main__')"

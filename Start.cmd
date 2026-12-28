@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Run Setup.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -I -X utf8 -c "import os,sys,runpy; sys.path.insert(0,os.getcwd()); runpy.run_module('app',run_name='__main__')"
if errorlevel 1 pause

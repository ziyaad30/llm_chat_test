@echo off
setlocal
cd /d "%~dp0"
python web_train_app.py
if errorlevel 1 pause

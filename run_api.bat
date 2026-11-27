@echo off
title AI Image Detector REST API
cd /d "%~dp0"
echo ==========================================================
echo   AI-Generated Image Detector REST API Service
echo   Starting Uvicorn ASGI Server on http://127.0.0.1:8000 ...
echo ==========================================================
call .venv\Scripts\activate.bat
python src\api.py
pause

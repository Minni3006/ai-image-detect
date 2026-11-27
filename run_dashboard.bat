@echo off
title AI Image Detector Dashboard
cd /d "%~dp0"
echo ==========================================================
echo   AI-Generated Image Detector Framework
echo   Starting Streamlit Dashboard...
echo ==========================================================
call .venv\Scripts\activate.bat
python -m streamlit run app.py
pause

@echo off
chcp 65001 >nul
title Gunes Paneli Streamlit Arayuzu
cd /d "%~dp0"

set "PY_CMD="
if exist "%USERPROFILE%\anaconda3\envs\gunes_paneli\python.exe" (
    set "PY_CMD=%USERPROFILE%\anaconda3\envs\gunes_paneli\python.exe"
) else if exist "%USERPROFILE%\anaconda3\envs\my_env_1\python.exe" (
    set "PY_CMD=%USERPROFILE%\anaconda3\envs\my_env_1\python.exe"
)

if defined PY_CMD (
    "%PY_CMD%" -m streamlit run app.py --server.port 8501
) else (
    python -m streamlit run app.py --server.port 8501
)

pause

@echo off
chcp 65001 >nul
title Gunes Paneli Streamlit Arayuzu
cd /d "%~dp0"

set "ENV_PY=C:\Users\Arda\anaconda3\envs\my_env_1\python.exe"

if exist "%ENV_PY%" (
    "%ENV_PY%" -m streamlit run app.py --server.port 8501
) else (
    python -m streamlit run app.py --server.port 8501
)

pause

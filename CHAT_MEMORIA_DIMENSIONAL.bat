@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Qwen3 - Memoria Dimensional
rem Prioriza o ambiente virtual instalado junto com o projeto.
set "PATH=%~dp0.venv\Scripts;%PATH%"
python chat_memoria_dimensional.py
pause

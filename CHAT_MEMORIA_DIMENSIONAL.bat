@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Qwen3 - Memoria Dimensional
python chat_memoria_dimensional.py
pause

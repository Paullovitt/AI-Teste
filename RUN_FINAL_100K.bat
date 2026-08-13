@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
rem Prioriza o ambiente virtual instalado junto com o projeto.
set "PATH=%~dp0.venv\Scripts;%PATH%"
echo === Benchmark memoria final - 100 mil ===
python benchmark_v3fast_100k.py
echo.
echo === Teste Qwen + 100 mil ===
python teste_final_ultracompact_llm.py
pause

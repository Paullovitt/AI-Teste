@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo === Benchmark memoria final - 100 mil ===
python benchmark_v3fast_100k.py
echo.
echo === Teste Qwen + 100 mil ===
python teste_final_ultracompact_llm.py
pause

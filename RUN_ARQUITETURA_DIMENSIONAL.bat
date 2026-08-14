@echo off
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
%PY% -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
%PY% benchmark_dimensional_oracle.py
%PY% benchmark_kv_router_dimensions.py
%PY% train_ffn_dimensional_router.py
%PY% benchmark_ffn_learned_router.py
%PY% train_ffn_token_router.py
%PY% benchmark_ffn_token_router.py
%PY% benchmark_moe_learned_router.py
pause

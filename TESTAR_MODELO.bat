@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if defined LLM_MODEL (
  set "MODEL=%LLM_MODEL%"
) else (
  set "MODEL=%~dp0Qwen3-1.7B-Q4_K_M.gguf"
)

if not exist "%MODEL%" (
  echo Modelo nao encontrado: %MODEL%
  echo Coloque Qwen3-1.7B-Q4_K_M.gguf na raiz ou defina LLM_MODEL.
  pause
  exit /b 1
)

for /f "usebackq delims=" %%L in (`python -c "from benchmark_llm import LLAMA; print(LLAMA)"`) do set "LLAMA=%%L"
if not defined LLAMA (
  echo llama-cli nao encontrado. Instale llama.cpp ou defina LLAMA_CLI.
  pause
  exit /b 1
)

"%LLAMA%" -m "%MODEL%" -ngl 99 -c 4096 --conversation --simple-io
pause

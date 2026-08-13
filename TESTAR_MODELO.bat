@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem Prioriza o ambiente virtual instalado junto com o projeto.
set "PATH=%~dp0.venv\Scripts;%PATH%"

if defined LLM_MODEL (
  set "MODEL=%LLM_MODEL%"
) else (
  set "MODEL=%~dp0models\Qwen3-8B-Q4_K_M.gguf"
)

if not exist "%MODEL%" (
  echo Modelo nao encontrado: %MODEL%
  echo Coloque Qwen3-8B-Q4_K_M.gguf em models ou defina LLM_MODEL.
  pause
  exit /b 1
)

for /f "usebackq delims=" %%L in (`python -c "from benchmark_llm import LLAMA; print(LLAMA)"`) do set "LLAMA=%%L"
if not defined LLAMA (
  echo llama-cli nao encontrado. Instale llama.cpp ou defina LLAMA_CLI.
  pause
  exit /b 1
)

if not defined LLM_GPU_LAYERS set "LLM_GPU_LAYERS=24"
"%LLAMA%" -m "%MODEL%" -ngl %LLM_GPU_LAYERS% -t 6 -c 4096 --conversation --simple-io
pause

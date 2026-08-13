import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE / "models" / "Qwen3-8B-Q4_K_M.gguf"
LOCAL_LLAMA = BASE / "tools" / "llama.cpp" / "llama-cli.exe"
MODEL = Path(os.environ.get("LLM_MODEL", str(DEFAULT_MODEL))).expanduser().resolve()


def _env_int(name, default, minimum=0):
    """Lê inteiros de configuração e rejeita valores inválidos cedo."""
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} deve ser um número inteiro; recebido: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} deve ser maior ou igual a {minimum}; recebido: {value}")
    return value


# O padrão de 24 camadas foi escolhido para a RTX 3050 6 GB desta instalação.
# Ele deixa folga para o Windows, o KV cache e os buffers de computação.
GPU_LAYERS = _env_int("LLM_GPU_LAYERS", 24)
CPU_THREADS = _env_int("LLM_CPU_THREADS", 6, minimum=1)


def configure_utf8_console():
    """Evita falhas ao imprimir respostas Unicode em consoles Windows legados."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


# Todos os scripts com LLM importam este módulo, portanto a configuração vale
# também para o chat e para os benchmarks integrados.
configure_utf8_console()


def find_llama():
    override = os.environ.get("LLAMA_CLI")
    if override:
        p = Path(override).expanduser().resolve()
        if p.exists():
            return str(p)
        raise FileNotFoundError(f"LLAMA_CLI não existe: {p}")

    # A instalação autocontida do projeto tem prioridade sobre instalações globais.
    if LOCAL_LLAMA.exists():
        return str(LOCAL_LLAMA)

    p = shutil.which("llama-cli") or shutil.which("llama-cli.exe")
    if p:
        return p

    root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    matches = list(root.glob("ggml.llamacpp_*/llama-cli.exe"))
    if matches:
        return str(matches[0])
    raise FileNotFoundError(
        "llama-cli não encontrado. Instale llama.cpp ou defina a variável LLAMA_CLI."
    )


LLAMA = find_llama()


def extract_generated_answer(raw_output, response_marker):
    """Extrai somente a geração posterior a um marcador no fim do prompt.

    O `llama-cli` pode ecoar prompts longos de forma truncada. Separar pelo
    marcador evita que valores presentes no contexto sejam contados como se
    tivessem sido realmente gerados pelo modelo.
    """
    output = (raw_output or "").replace("\r", "")
    marker_position = output.find(response_marker)
    if marker_position >= 0:
        answer = output[marker_position + len(response_marker) :]
    elif "... (truncated)\n" in output:
        # Versões recentes do llama-cli abreviam o eco de prompts com mais de
        # ~500 caracteres e omitem o marcador final. A geração começa logo após
        # o aviso literal de truncamento.
        answer = output.rsplit("... (truncated)\n", 1)[1]
    else:
        return ""
    answer = re.sub(r"\n\[ Prompt:.*?\]\s*$", "", answer, flags=re.S)
    if "Exiting..." in answer:
        answer = answer.split("Exiting...", 1)[0]
    return answer.strip()


def gpu_sample():
    """Retorna métricas NVIDIA quando nvidia-smi está disponível."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip().splitlines()[0]
        values = [x.strip() for x in out.split(",")]
        return {
            "vram_mb": float(values[0]),
            "gpu_util": float(values[1]),
            "power_w": float(values[2]),
            "temp_c": float(values[3]),
        }
    except Exception:
        return None


def run(prompt, n_predict=220, ctx=4096, seed=1234, temperature=0.65):
    if not MODEL.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado: {MODEL}. Coloque Qwen3-8B-Q4_K_M.gguf em models/ "
            "do projeto ou defina LLM_MODEL apontando para o arquivo GGUF."
        )

    samples = []
    stop = False

    def monitor():
        while not stop:
            sample = gpu_sample()
            if sample:
                samples.append(sample)
            time.sleep(0.10)

    cmd = [
        LLAMA,
        "-m",
        str(MODEL),
        "-ngl",
        str(GPU_LAYERS),
        "-t",
        str(CPU_THREADS),
        "-c",
        str(ctx),
        "-n",
        str(n_predict),
        "--seed",
        str(seed),
        "--temp",
        str(temperature),
        "--top-p",
        "0.9",
        "--single-turn",
        "--no-display-prompt",
        "--simple-io",
        "--color",
        "off",
    ]

    prompt_file = None
    if len(prompt) > 7000:
        fd, prompt_file = tempfile.mkstemp(prefix="llm_prompt_", suffix=".txt", dir=BASE)
        os.close(fd)
        Path(prompt_file).write_text(prompt, encoding="utf-8")
        cmd += ["-f", prompt_file]
    else:
        cmd += ["-p", prompt]

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    started = time.perf_counter()
    try:
        process = subprocess.run(
            cmd,
            cwd=BASE,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        if prompt_file:
            try:
                os.remove(prompt_file)
            except OSError:
                pass

    elapsed = time.perf_counter() - started
    stop = True
    monitor_thread.join(timeout=1)

    combined = process.stdout + "\n" + process.stderr
    generation_tps = None
    prompt_tps = None
    matches = re.findall(
        r"Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s",
        combined,
        re.I,
    )
    if matches:
        prompt_tps, generation_tps = map(float, matches[-1])
    else:
        fallback = re.findall(
            r"eval time\s*=.*?\((?:\s*)?([0-9.]+)\s+tokens per second\)",
            combined,
            re.I,
        )
        if fallback:
            generation_tps = float(fallback[-1])

    output = process.stdout.strip()
    if "Exiting..." in output:
        output = output.split("Exiting...")[0].strip()

    vrams = [x["vram_mb"] for x in samples]
    utils = [x["gpu_util"] for x in samples]
    powers = [x["power_w"] for x in samples]
    temps = [x["temp_c"] for x in samples]

    return {
        "returncode": process.returncode,
        "model": MODEL.name,
        "gpu_layers": GPU_LAYERS,
        "cpu_threads": CPU_THREADS,
        "elapsed_s": round(elapsed, 3),
        "generation_tps": generation_tps,
        "prompt_tps": prompt_tps,
        "vram_peak_mb": max(vrams) if vrams else None,
        "vram_avg_mb": round(sum(vrams) / len(vrams), 1) if vrams else None,
        "gpu_util_peak_pct": max(utils) if utils else None,
        "gpu_util_avg_pct": round(sum(utils) / len(utils), 1) if utils else None,
        "power_peak_w": max(powers) if powers else None,
        "temp_peak_c": max(temps) if temps else None,
        "samples": len(samples),
        "output": output,
        "stderr_tail": process.stderr[-2000:],
    }


if __name__ == "__main__":
    prompt = (
        "/no_think Escreva em português do Brasil um texto técnico de 180 a 220 palavras "
        "sobre manutenção preventiva de máquinas CNC. Explique objetivo, inspeções mecânicas, "
        "lubrificação, limpeza, verificação elétrica, registro de ocorrências e benefícios. "
        "Termine o texto completamente."
    )
    # O 8B precisa de uma margem maior para concluir as 180–220 palavras.
    result = run(prompt, 420)
    out_dir = BASE / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "benchmark_baseline_latest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("output", "stderr_tail")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print("\n--- TEXTO GERADO ---\n")
    print(result["output"])

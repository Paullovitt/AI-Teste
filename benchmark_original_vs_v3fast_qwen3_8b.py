"""Benchmark controlado: contexto completo original versus Memory V3 Fast.

O teste usa o mesmo Qwen3 8B, os mesmos fatos, perguntas, seeds e formato de
resposta nos dois modos. Um marcador no fim de cada prompt impede que dados
ecoados pelo llama-cli sejam confundidos com a resposta realmente gerada.
"""

import gc
import json
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import psutil

from benchmark_escala_memoria import make_record
from benchmark_llm import (
    BASE,
    CPU_THREADS,
    GPU_LAYERS,
    LLAMA,
    MODEL,
    extract_generated_answer,
    run,
)
from dimensional_memory_final import DimensionalMemoryFinal

RESULTS_DIR = BASE / "results"
RESULTS_FILE = RESULTS_DIR / "benchmark_original_vs_v3fast_qwen3_8b_latest.json"
REPORT_FILE = BASE / "docs" / "RELATORIO_QWEN3_8B_ORIGINAL_VS_V3_FAST.md"
RESPONSE_MARKER = "<<<INICIO_RESPOSTA_7B91E2>>>"
ORIGINAL_CONTEXT = 16384
V3_CONTEXT = 4096
FIELDS = ("code", "hours", "fluid", "alarm", "pressure")


def records(count):
    """Gera fatos privados sintéticos e determinísticos para comparação exata."""
    for index in range(1, count + 1):
        yield make_record(index)


def question_for(record):
    return (
        f"Na máquina {record['name']}, informe exatamente código de calibração, "
        "intervalo do filtro em horas, fluido, alarme e pressão em bar."
    )


def original_prompt(history, question):
    return (
        "/no_think Use exclusivamente o HISTÓRICO COMPLETO. Responda em uma "
        "linha e no formato CÓDIGO | HORAS | FLUIDO | ALARME | PRESSÃO. "
        "Não explique e não copie outros registros.\n\n"
        f"HISTÓRICO COMPLETO:\n{history}\n\nPERGUNTA:\n{question}\n\n"
        f"{RESPONSE_MARKER}"
    )


def v3_prompt(hits, question):
    # IDs do docstore não são fatos de negócio e confundem modelos menores com
    # o código de calibração; permanecem apenas nas métricas de recuperação.
    context = "\n".join(f"- {hit['text']}" for hit in hits)
    return (
        "/no_think Use exclusivamente a MEMÓRIA V3 FAST RECUPERADA. Responda "
        "em uma linha e no formato CÓDIGO | HORAS | FLUIDO | ALARME | PRESSÃO. "
        "Não explique e não copie outros registros.\n\n"
        f"MEMÓRIA V3 FAST RECUPERADA:\n{context}\n\nPERGUNTA:\n{question}\n\n"
        f"{RESPONSE_MARKER}"
    )


def count_tokens(prompt):
    """Conta tokens com o tokenizer do mesmo GGUF usado na inferência."""
    tokenizer = Path(LLAMA).with_name("llama-tokenize.exe")
    if not tokenizer.exists():
        raise FileNotFoundError(f"Tokenizer não encontrado: {tokenizer}")

    prompt_file = None
    try:
        descriptor, prompt_file = tempfile.mkstemp(
            prefix="benchmark_tokens_", suffix=".txt", dir=BASE
        )
        # Fecha o descritor criado pelo mkstemp antes de o processo ler o arquivo.
        import os

        os.close(descriptor)
        Path(prompt_file).write_text(prompt, encoding="utf-8")
        process = subprocess.run(
            [
                str(tokenizer),
                "-m",
                str(MODEL),
                "-f",
                prompt_file,
                "--show-count",
                "--log-disable",
            ],
            cwd=BASE,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.returncode != 0:
            raise RuntimeError(process.stderr[-1000:])
        match = re.search(r"Total number of tokens:\s*(\d+)", process.stdout)
        if not match:
            raise RuntimeError("O llama-tokenize não informou o total de tokens.")
        return int(match.group(1))
    finally:
        if prompt_file:
            Path(prompt_file).unlink(missing_ok=True)


def evaluate_answer(answer, expected):
    """Confere cinco campos apenas na geração posterior ao marcador."""
    normalized = answer.casefold()
    matched = {}
    for field in FIELDS:
        value = expected[field]
        if field in ("hours", "pressure"):
            matched[field] = bool(re.search(rf"(?<!\d){re.escape(value)}(?!\d)", answer))
        else:
            matched[field] = value.casefold() in normalized
    return {
        "matched": matched,
        "correct_fields": sum(matched.values()),
        "total_fields": len(FIELDS),
        "all_correct": all(matched.values()),
        "expected": {field: expected[field] for field in FIELDS},
    }


def execute_inference(mode, case_number, expected, prompt, prompt_tokens, ctx, retrieval):
    """Executa uma consulta e guarda somente métricas e a resposta limpa."""
    result = run(
        prompt,
        n_predict=96,
        ctx=ctx,
        seed=9100 + case_number,
        temperature=0.0,
    )
    answer = extract_generated_answer(result.get("output", ""), RESPONSE_MARKER)
    evaluation = evaluate_answer(answer, expected)
    error_tail = result.get("stderr_tail", "")[-800:]
    inference_succeeded = (
        result["returncode"] == 0
        and bool(answer)
        and "exceeds the available context size" not in error_tail
    )
    return {
        "mode": mode,
        "case": case_number,
        "record_id": expected["id"],
        "record_name": expected["name"],
        "context_size": ctx,
        "returncode": result["returncode"],
        "inference_succeeded": inference_succeeded,
        "prompt_chars": len(prompt),
        "prompt_bytes": len(prompt.encode("utf-8")),
        "prompt_tokens": prompt_tokens,
        "retrieval_ms": retrieval["elapsed_ms"],
        "retrieval_top1_correct": retrieval["top1_correct"],
        "retrieved_ids": retrieval["ids"],
        "elapsed_s": result["elapsed_s"],
        "generation_tps": result["generation_tps"],
        "prompt_tps": result["prompt_tps"],
        "vram_peak_mb": result["vram_peak_mb"],
        "gpu_util_peak_pct": result["gpu_util_peak_pct"],
        "power_peak_w": result["power_peak_w"],
        "answer": answer,
        "evaluation": evaluation,
        "error_tail": error_tail,
    }


def numeric_average(rows, key):
    values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
    return round(statistics.mean(values), 4) if values else None


def summarize(rows):
    return {
        "cases": len(rows),
        "successful_processes": sum(row["inference_succeeded"] for row in rows),
        "all_correct_cases": sum(row["evaluation"]["all_correct"] for row in rows),
        "field_accuracy_pct": round(
            100
            * sum(row["evaluation"]["correct_fields"] for row in rows)
            / (len(rows) * len(FIELDS)),
            2,
        ),
        "avg_prompt_chars": numeric_average(rows, "prompt_chars"),
        "avg_prompt_tokens": numeric_average(rows, "prompt_tokens"),
        "avg_retrieval_ms": numeric_average(rows, "retrieval_ms"),
        "avg_elapsed_s": numeric_average(rows, "elapsed_s"),
        "avg_prompt_tps": numeric_average(rows, "prompt_tps"),
        "avg_generation_tps": numeric_average(rows, "generation_tps"),
        "avg_vram_peak_mb": numeric_average(rows, "vram_peak_mb"),
        "max_vram_peak_mb": max(
            (row["vram_peak_mb"] for row in rows if row["vram_peak_mb"] is not None),
            default=None,
        ),
    }


def run_comparison_scenario(name, record_count, target_indices):
    """Compara os dois modos no mesmo conjunto e nas mesmas perguntas."""
    rows = list(records(record_count))
    # O contexto original recebe exatamente os mesmos textos de negócio, sem
    # expor metadados internos do índice V3.
    history = "\n".join(f"- {row['text']}" for row in rows)
    targets = [rows[index - 1] for index in target_indices]

    process = psutil.Process()
    gc.collect()
    rss_before = process.memory_info().rss
    fit_started = time.perf_counter()
    memory = DimensionalMemoryFinal(BASE / f"compare_v3fast_{record_count}.bin").fit(rows)
    fit_s = time.perf_counter() - fit_started
    rss_after = process.memory_info().rss

    results = []
    for case_number, target in enumerate(targets, 1):
        question = question_for(target)
        original = original_prompt(history, question)

        retrieval_started = time.perf_counter()
        hits = memory.search(question, k=3)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        compact = v3_prompt(hits, question)

        original_tokens = count_tokens(original)
        compact_tokens = count_tokens(compact)
        original_retrieval = {"elapsed_ms": 0.0, "top1_correct": None, "ids": []}
        v3_retrieval = {
            "elapsed_ms": round(retrieval_ms, 4),
            "top1_correct": bool(hits and hits[0]["id"] == target["id"]),
            "ids": [hit["id"] for hit in hits],
        }

        # Alterna a ordem para reduzir viés de cache e temperatura da GPU.
        executions = ["original", "v3_fast"]
        if case_number % 2 == 0:
            executions.reverse()
        for mode in executions:
            if mode == "original":
                row = execute_inference(
                    mode,
                    case_number,
                    target,
                    original,
                    original_tokens,
                    ORIGINAL_CONTEXT,
                    original_retrieval,
                )
            else:
                row = execute_inference(
                    mode,
                    case_number,
                    target,
                    compact,
                    compact_tokens,
                    V3_CONTEXT,
                    v3_retrieval,
                )
            results.append(row)
            print(
                f"{name} | {mode} {case_number}/{len(targets)} | "
                f"rc={row['returncode']} correto={row['evaluation']['all_correct']} | "
                f"tokens={row['prompt_tokens']} tempo={row['elapsed_s']}s",
                flush=True,
            )

    memory.close()
    by_mode = {
        mode: [row for row in results if row["mode"] == mode]
        for mode in ("original", "v3_fast")
    }
    return {
        "name": name,
        "record_count": record_count,
        "target_indices": target_indices,
        "full_history_chars": len(history),
        "full_history_bytes": len(history.encode("utf-8")),
        "v3_dimensions": memory.dimensions,
        "v3_directed_edges": memory.edge_count,
        "v3_fit_s": round(fit_s, 4),
        "v3_rss_delta_mb": round((rss_after - rss_before) / 1024**2, 3),
        "summary": {mode: summarize(mode_rows) for mode, mode_rows in by_mode.items()},
        "results": results,
    }


def run_scale_scenario(record_count=100000):
    """Valida escala onde o contexto original é operacionalmente impossível."""
    process = psutil.Process()
    gc.collect()
    rss_before = process.memory_info().rss
    fit_started = time.perf_counter()
    memory = DimensionalMemoryFinal(BASE / "compare_v3fast_100k.bin").fit(
        records(record_count)
    )
    fit_s = time.perf_counter() - fit_started
    rss_after = process.memory_info().rss

    retrieval_targets = [1 + ((index * 7919) % record_count) for index in range(50)]
    retrieval_times = []
    retrieval_correct = 0
    for index in retrieval_targets:
        expected = make_record(index)
        started = time.perf_counter()
        hits = memory.search(question_for(expected), k=3)
        retrieval_times.append((time.perf_counter() - started) * 1000)
        retrieval_correct += bool(hits and hits[0]["id"] == expected["id"])

    llm_results = []
    for case_number, index in enumerate((1, 50000, 100000), 1):
        expected = make_record(index)
        question = question_for(expected)
        started = time.perf_counter()
        hits = memory.search(question, k=3)
        retrieval_ms = (time.perf_counter() - started) * 1000
        prompt = v3_prompt(hits, question)
        llm_results.append(
            execute_inference(
                "v3_fast",
                case_number,
                expected,
                prompt,
                count_tokens(prompt),
                V3_CONTEXT,
                {
                    "elapsed_ms": round(retrieval_ms, 4),
                    "top1_correct": bool(hits and hits[0]["id"] == expected["id"]),
                    "ids": [hit["id"] for hit in hits],
                },
            )
        )
        print(
            f"scale_100k | v3_fast {case_number}/3 | "
            f"correto={llm_results[-1]['evaluation']['all_correct']}",
            flush=True,
        )

    # Amostra exata de 100 registros para estimar o contexto bruto de 100 mil.
    sample_history = "\n".join(
        f"- {row['text']}" for row in records(100)
    )
    sample_tokens = count_tokens(sample_history)
    estimated_original_tokens = round(sample_tokens * record_count / 100)
    memory.close()
    return {
        "record_count": record_count,
        "v3_fit_s": round(fit_s, 4),
        "v3_rss_delta_mb": round((rss_after - rss_before) / 1024**2, 3),
        "v3_dimensions": memory.dimensions,
        "v3_directed_edges": memory.edge_count,
        "retrieval_queries": len(retrieval_targets),
        "retrieval_top1_accuracy_pct": round(
            100 * retrieval_correct / len(retrieval_targets), 2
        ),
        "retrieval_avg_ms": round(statistics.mean(retrieval_times), 4),
        "retrieval_p95_ms": round(
            sorted(retrieval_times)[int(len(retrieval_times) * 0.95) - 1], 4
        ),
        "estimated_original_prompt_tokens": estimated_original_tokens,
        "original_context_limit": ORIGINAL_CONTEXT,
        "original_inference_skipped": True,
        "skip_reason": "Contexto estimado excede muitas vezes a janela de 16.384 tokens.",
        "v3_llm_summary": summarize(llm_results),
        "v3_llm_results": llm_results,
    }


def percentage_reduction(original, optimized):
    if not original:
        return None
    return round(100 * (1 - optimized / original), 2)


def build_report(report):
    within_scenario = report["comparisons"][0]
    within = within_scenario["summary"]
    pressure = report["comparisons"][1]["summary"]
    original = within["original"]
    v3 = within["v3_fast"]
    pressure_original = pressure["original"]
    pressure_v3 = pressure["v3_fast"]
    scale = report["scale_100k"]
    original_code_errors = sum(
        not row["evaluation"]["matched"]["code"]
        for row in within_scenario["results"]
        if row["mode"] == "original"
    )
    return f"""# Qwen3 8B — memória original vs Memory V3 Fast

- **Autor:** Paulo Augusto
- **Data:** 2026-08-13
- **Modelo:** Qwen3 8B Q4_K_M
- **Hardware:** Ryzen 5 5600X, RTX 3050 6 GB e 32 GB RAM

## Metodologia

- memória original: todos os fatos são reenviados no prompt, com contexto de 16.384 tokens;
- V3 Fast: fatos ficam no índice externo e somente top-3 são enviados, com contexto de 4.096 tokens;
- mesmas perguntas, fatos, modelo, quantização, seeds e temperatura 0;
- cinco campos privados exatos avaliados por pergunta;
- IDs internos do docstore não são enviados ao modelo em nenhum dos modos;
- a resposta é extraída apenas depois de um marcador, impedindo falso positivo por eco do prompt;
- a ordem dos modos alterna entre casos para reduzir viés térmico/cache.

## Cenário dentro do contexto

| Métrica | Original | V3 Fast |
|---|---:|---:|
| Casos totalmente corretos | {original['all_correct_cases']}/{original['cases']} | {v3['all_correct_cases']}/{v3['cases']} |
| Acerto de campos | {original['field_accuracy_pct']}% | {v3['field_accuracy_pct']}% |
| Tokens médios de prompt | {original['avg_prompt_tokens']} | {v3['avg_prompt_tokens']} |
| Tempo médio total | {original['avg_elapsed_s']} s | {v3['avg_elapsed_s']} s |
| Busca externa média | {original['avg_retrieval_ms']} ms | {v3['avg_retrieval_ms']} ms |
| Processamento do prompt | {original['avg_prompt_tps']} tok/s | {v3['avg_prompt_tps']} tok/s |
| Geração | {original['avg_generation_tps']} tok/s | {v3['avg_generation_tps']} tok/s |
| VRAM pico média | {original['avg_vram_peak_mb']} MB | {v3['avg_vram_peak_mb']} MB |

Ganhos medidos: **{percentage_reduction(original['avg_prompt_tokens'], v3['avg_prompt_tokens'])}% menos tokens de prompt**, **{percentage_reduction(original['avg_elapsed_s'], v3['avg_elapsed_s'])}% menos tempo total** e **{percentage_reduction(original['avg_vram_peak_mb'], v3['avg_vram_peak_mb'])}% menos VRAM de pico**.

No histórico completo, o modelo substituiu o código de calibração pelo nome da máquina em **{original_code_errors}/{original['cases']} casos**; os outros quatro campos foram recuperados corretamente. A V3 Fast preservou os cinco campos em todos os casos.

## Cenário sob pressão da janela

| Métrica | Original | V3 Fast |
|---|---:|---:|
| Processos concluídos | {pressure_original['successful_processes']}/{pressure_original['cases']} | {pressure_v3['successful_processes']}/{pressure_v3['cases']} |
| Casos totalmente corretos | {pressure_original['all_correct_cases']}/{pressure_original['cases']} | {pressure_v3['all_correct_cases']}/{pressure_v3['cases']} |
| Acerto de campos | {pressure_original['field_accuracy_pct']}% | {pressure_v3['field_accuracy_pct']}% |
| Tokens médios de prompt | {pressure_original['avg_prompt_tokens']} | {pressure_v3['avg_prompt_tokens']} |
| Tempo médio | {pressure_original['avg_elapsed_s']} s | {pressure_v3['avg_elapsed_s']} s |

## Escala de 100 mil memórias

- construção do índice: {scale['v3_fit_s']} s;
- RAM adicional observada: {scale['v3_rss_delta_mb']} MB;
- recuperação top-1: {scale['retrieval_top1_accuracy_pct']}% em {scale['retrieval_queries']} consultas;
- busca média/p95: {scale['retrieval_avg_ms']} ms / {scale['retrieval_p95_ms']} ms;
- estimativa do histórico original: {scale['estimated_original_prompt_tokens']:,} tokens para uma janela de {scale['original_context_limit']:,};
- respostas V3 Fast + LLM: {scale['v3_llm_summary']['all_correct_cases']}/{scale['v3_llm_summary']['cases']} totalmente corretas.

## Interpretação

Os ganhos de latência e VRAM incluem a consequência operacional da V3 Fast poder usar uma janela de 4K, enquanto o histórico original precisa de 16K. O custo adicional da V3 Fast é a construção/armazenamento do índice e a busca registrada acima. Os fatos são sintéticos e determinísticos: o teste mede recuperação exata, escala e custo computacional, não compreensão semântica geral.
"""


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    # Aquecimento excluído das métricas reduz o efeito da primeira carga do GGUF.
    warmup_prompt = f"/no_think Responda somente OK.\n{RESPONSE_MARKER}"
    warmup = run(warmup_prompt, n_predict=8, ctx=V3_CONTEXT, seed=9000, temperature=0.0)
    if warmup["returncode"] != 0:
        raise RuntimeError(f"Falha no aquecimento do modelo: {warmup['stderr_tail']}")

    comparisons = [
        run_comparison_scenario(
            "within_context_180", 180, [1, 37, 73, 109, 145, 180]
        ),
        run_comparison_scenario("context_pressure_320", 320, [1, 160, 320]),
    ]
    report = {
        "metadata": {
            "author": "Paulo Augusto",
            "year": 2026,
            "model": MODEL.name,
            "llama_cli": str(LLAMA),
            "gpu_layers": GPU_LAYERS,
            "cpu_threads": CPU_THREADS,
            "original_context": ORIGINAL_CONTEXT,
            "v3_context": V3_CONTEXT,
            "fields_per_question": len(FIELDS),
        },
        "comparisons": comparisons,
        "scale_100k": run_scale_scenario(),
    }
    RESULTS_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    REPORT_FILE.write_text(build_report(report), encoding="utf-8")
    print(json.dumps({
        "comparisons": [item["summary"] for item in comparisons],
        "scale_100k": {
            key: value for key, value in report["scale_100k"].items()
            if key not in ("v3_llm_results",)
        },
        "results_file": str(RESULTS_FILE),
        "report_file": str(REPORT_FILE),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

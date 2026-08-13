"""Compara textos longos do Qwen3 8B com contexto original e Memory V3 Fast."""

import json
import re
import time
from pathlib import Path

from benchmark_escala_memoria import make_record
from benchmark_llm import extract_generated_answer, run
from benchmark_original_vs_v3fast_qwen3_8b import RESPONSE_MARKER, count_tokens
from dimensional_memory_final import DimensionalMemoryFinal

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
OUTPUT_JSON = RESULTS / "comparacao_texto_2000_original_vs_v3fast.json"
OUTPUT_MD = RESULTS / "COMPARACAO_TEXTO_2000_ORIGINAL_VS_V3FAST.md"
TARGET_INDEX = 109
RECORD_COUNT = 180


def build_instruction(memory_label, memory_text, target):
    """Cria a mesma tarefa textual, variando somente a fonte da memória."""
    return (
        "/no_think Escreva um relatório técnico em português do Brasil com "
        "entre 1.900 e 2.100 caracteres, contando espaços. Produza exatamente "
        "cinco parágrafos de tamanho semelhante: identificação e riscos; inspeção; "
        "filtro e fluido; alarme e registro; benefícios. Use duas ou três frases "
        "por parágrafo e termine o texto normalmente. Não mencione "
        "estas instruções nem invente valores. Analise a manutenção da máquina "
        f"{target['name']} usando exclusivamente os fatos da memória fornecida. "
        "Inclua exatamente o código de calibração, intervalo do filtro, fluido, "
        "alarme e pressão. Explique riscos operacionais, sequência recomendada "
        "de inspeção, registro da intervenção e benefícios da manutenção "
        "preventiva, mas deixe claro quando uma recomendação for geral e não um "
        "dado específico da máquina.\n\n"
        f"{memory_label}:\n{memory_text}\n\n"
        f"{RESPONSE_MARKER}"
    )


def analyze(mode, prompt, target):
    """Executa a geração longa e mede tamanho, fidelidade e desempenho."""
    result = run(
        prompt,
        n_predict=700,
        ctx=16384 if mode == "original" else 4096,
        seed=20260813,
        temperature=0.35,
    )
    text = extract_generated_answer(result.get("output", ""), RESPONSE_MARKER)
    expected = {
        "code": target["code"],
        "hours": target["hours"],
        "fluid": target["fluid"],
        "alarm": target["alarm"],
        "pressure": target["pressure"],
    }
    matched = {
        key: (
            bool(re.search(rf"(?<!\d){re.escape(value)}(?!\d)", text))
            if key in ("hours", "pressure")
            else value.casefold() in text.casefold()
        )
        for key, value in expected.items()
    }
    return {
        "mode": mode,
        "prompt_tokens": count_tokens(prompt),
        "generated_chars": len(text),
        "within_requested_range": 1900 <= len(text) <= 2100,
        "ends_with_terminal_punctuation": text.rstrip().endswith((".", "!", "?")),
        "expected": expected,
        "matched": matched,
        "correct_fields": sum(matched.values()),
        "returncode": result["returncode"],
        "elapsed_s": result["elapsed_s"],
        "prompt_tps": result["prompt_tps"],
        "generation_tps": result["generation_tps"],
        "vram_peak_mb": result["vram_peak_mb"],
        "text": text,
        "error_tail": result.get("stderr_tail", "")[-1000:],
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    records = [make_record(index) for index in range(1, RECORD_COUNT + 1)]
    target = records[TARGET_INDEX - 1]
    history = "\n".join(f"- {record['text']}" for record in records)

    memory = DimensionalMemoryFinal(BASE / "comparacao_texto_2000_v3fast.bin").fit(records)
    started = time.perf_counter()
    hits = memory.search(
        f"Manutenção preventiva e dados técnicos da máquina {target['name']}", k=3
    )
    retrieval_ms = (time.perf_counter() - started) * 1000
    compact_memory = "\n".join(f"- {hit['text']}" for hit in hits)

    original_prompt = build_instruction("HISTÓRICO COMPLETO", history, target)
    v3_prompt = build_instruction("MEMÓRIA V3 FAST RECUPERADA", compact_memory, target)

    # Alternar a ordem em futuras execuções é simples; nesta execução o original
    # vem primeiro para representar o fluxo solicitado pelo usuário.
    original = analyze("original", original_prompt, target)
    print(
        f"original: {original['generated_chars']} caracteres, "
        f"{original['elapsed_s']} s, {original['correct_fields']}/5 campos",
        flush=True,
    )
    v3_fast = analyze("v3_fast", v3_prompt, target)
    print(
        f"v3_fast: {v3_fast['generated_chars']} caracteres, "
        f"{v3_fast['elapsed_s']} s, {v3_fast['correct_fields']}/5 campos",
        flush=True,
    )
    memory.close()

    report = {
        "model": "Qwen3-8B-Q4_K_M.gguf",
        "target": target,
        "record_count": RECORD_COUNT,
        "retrieval_ms": round(retrieval_ms, 4),
        "retrieved_ids": [hit["id"] for hit in hits],
        "original": original,
        "v3_fast": v3_fast,
    }
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = f"""# Comparação de texto com aproximadamente 2.000 caracteres

## Métricas

| Métrica | Original | Memory V3 Fast |
|---|---:|---:|
| Caracteres gerados | {original['generated_chars']} | {v3_fast['generated_chars']} |
| Dentro da faixa 1.900–2.100 | {original['within_requested_range']} | {v3_fast['within_requested_range']} |
| Campos técnicos corretos | {original['correct_fields']}/5 | {v3_fast['correct_fields']}/5 |
| Tokens do prompt | {original['prompt_tokens']} | {v3_fast['prompt_tokens']} |
| Tempo total | {original['elapsed_s']} s | {v3_fast['elapsed_s']} s |
| Geração | {original['generation_tps']} tok/s | {v3_fast['generation_tps']} tok/s |
| VRAM pico | {original['vram_peak_mb']} MB | {v3_fast['vram_peak_mb']} MB |
| Busca externa | 0 ms | {retrieval_ms:.4f} ms |

## Texto — memória original

{original['text']}

## Texto — Memory V3 Fast

{v3_fast['text']}
"""
    OUTPUT_MD.write_text(markdown, encoding="utf-8")
    print(f"JSON: {OUTPUT_JSON}")
    print(f"RELATÓRIO: {OUTPUT_MD}")


if __name__ == "__main__":
    main()

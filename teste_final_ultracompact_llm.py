import json
import time
from pathlib import Path

from benchmark_escala_memoria import clean_output, make_record
from benchmark_llm import run
from dimensional_memory_final import DimensionalMemoryFinal

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
N = 100000


def records():
    for i in range(1, N + 1):
        row = make_record(i)
        yield {"id": row["id"], "text": row["text"], "recurrence": row["recurrence"]}


mem = DimensionalMemoryFinal(BASE / "final_ultra_docstore_100k.bin").fit(records())
rows = []
for i in (1, 50000, 100000):
    expected = make_record(i)
    query = (
        f"Na máquina {expected['name']}, informe exatamente o código de calibração, "
        "o intervalo de troca do filtro em horas e o fluido especificado."
    )
    started = time.perf_counter()
    hits = mem.search(query, k=3)
    retrieval_ms = (time.perf_counter() - started) * 1000
    context = "\n".join("- " + hit["text"] for hit in hits)
    prompt = (
        "/no_think Responda em português do Brasil em uma frase curta. "
        "Use somente a MEMÓRIA RECUPERADA. Copie exatamente código, horas e fluido."
        "\n\nMEMÓRIA RECUPERADA:\n"
        + context
        + "\n\nPERGUNTA:\n"
        + query
    )
    result = run(prompt, n_predict=80, ctx=4096, seed=2026 + i)
    answer = clean_output(result.get("output", ""))
    fields = [expected["code"], expected["hours"], expected["fluid"]]
    correct = all(value.casefold() in answer.casefold() for value in fields)
    row = {
        "record": i,
        "retrieval_ms": round(retrieval_ms, 4),
        "correct": correct,
        "generation_tps": result.get("generation_tps"),
        "elapsed_s": result.get("elapsed_s"),
        "vram_peak_mb": result.get("vram_peak_mb"),
        "expected": fields,
        "answer": answer,
    }
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)

(RESULTS / "teste_final_ultracompact_llm_latest.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
)

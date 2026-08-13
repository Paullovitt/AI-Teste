import gc
import json
import os
import random
import statistics
import time
from pathlib import Path

import psutil

from benchmark_escala_memoria import make_record
from dimensional_memory_final import DimensionalMemoryFinal

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
N = 100000
proc = psutil.Process(os.getpid())


def rss_mb():
    return proc.memory_info().rss / (1024 * 1024)


def records():
    for i in range(1, N + 1):
        row = make_record(i)
        yield {"id": row["id"], "text": row["text"], "recurrence": row["recurrence"]}


before = rss_mb()
started = time.perf_counter()
mem = DimensionalMemoryFinal(BASE / "ultra_v3fast_docstore_100k.bin").fit(records())
fit_s = time.perf_counter() - started
gc.collect()
after = rss_mb()

# Busca exata por identificador específico.
expected = make_record(50000)
query = (
    f"Na máquina {expected['name']}, qual é o código de calibração, "
    "o intervalo de troca do filtro e o fluido especificado?"
)
exact_times = []
exact_ok = True
for _ in range(100):
    started = time.perf_counter()
    hits = mem.search(query, k=3)
    exact_times.append((time.perf_counter() - started) * 1000)
    exact_ok = exact_ok and bool(hits and hits[0]["id"] == expected["id"])

# Busca associativa sem fornecer o identificador da máquina.
rng = random.Random(3)
assoc_times = []
assoc_ok = 0
for _ in range(100):
    i = rng.randint(1, N)
    row = make_record(i)
    query = f"Qual registro usa o fluido {row['fluid']} e troca o filtro a cada {row['hours']} horas?"
    started = time.perf_counter()
    hits = mem.search(query, k=5)
    assoc_times.append((time.perf_counter() - started) * 1000)
    assoc_ok += bool(hits and hits[0]["id"] == row["id"])

# Nó propositalmente muito conectado.
graph_times = []
for _ in range(20):
    started = time.perf_counter()
    mem.word_info("nebula", 10)
    graph_times.append((time.perf_counter() - started) * 1000)

result = {
    "dataset_records": N,
    "dimensions": mem.dimensions,
    "directed_edges": mem.edge_count,
    "fit_s": round(fit_s, 3),
    "rss_delta_mb": round(after - before, 1),
    "exact_accuracy_pct": 100.0 if exact_ok else 0.0,
    "exact_ms_avg": round(statistics.mean(exact_times), 4),
    "assoc_top1_pct": round(assoc_ok * 100 / 100, 1),
    "assoc_ms_avg": round(statistics.mean(assoc_times), 4),
    "word_info_ms_avg": round(statistics.mean(graph_times), 4),
    "word_info_ms_min": round(min(graph_times), 4),
}

(RESULTS / "benchmark_v3fast_100k_latest.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))

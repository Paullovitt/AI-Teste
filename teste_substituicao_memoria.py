import json
from pathlib import Path
from chat_memoria_dimensional import DimensionalChat

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)
TEST_MEM = BASE / "memoria_chat_TESTE.json"
RESULT = RESULTS / "resultado_substituicao_memoria_latest.json"

for path in (TEST_MEM, TEST_MEM.with_suffix(".index.bin"), TEST_MEM.with_suffix(".index.terms.bin")):
    if path.exists():
        path.unlink()

chat = DimensionalChat(TEST_MEM)
seed_memories = [
    "Quero que lembre: o nome da minha máquina de teste é Boreal-7 e o código de calibração é ZX-4819.",
    "Quero que lembre também: na Boreal-7, a troca do filtro é feita a cada 275 horas e o fluido utilizado é NexoCut R4.",
    "Estou fazendo um teste de memória persistente local neste computador.",
]
for item in seed_memories:
    chat.memory.remember(item, role="user")

stats_before = chat.memory.stats()
del chat
chat = DimensionalChat(TEST_MEM)
stats_after_restart = chat.memory.stats()

queries = [
    "Qual é o código de calibração da minha máquina de teste?",
    "Na Boreal-7, qual é o intervalo de troca do filtro e qual fluido eu uso?",
]
rows = []
for query in queries:
    baseline = chat.ask(query, use_memory=False, remember=False, n_predict=110, seed=2026)
    with_memory = chat.ask(query, use_memory=True, remember=False, n_predict=110, seed=2026)
    rows.append({"query": query, "without_memory": baseline, "with_dimensional_memory": with_memory})

report = {
    "architecture": {
        "llm_history": "single-turn; sem histórico persistente do llama.cpp",
        "persistent_memory": "UltraCompactDimensionalMemoryV3Fast",
    },
    "stats_before_restart": stats_before,
    "stats_after_restart": stats_after_restart,
    "tests": rows,
}
RESULT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

summary = {
    "memory_records": stats_after_restart["records"],
    "dimensions": stats_after_restart["dimensions"],
    "directed_edges": stats_after_restart["directed_edges"],
    "memory_file_bytes": stats_after_restart["memory_file_bytes"],
    "tests": [
        {
            "query": row["query"],
            "without_memory": row["without_memory"]["answer"],
            "with_memory": row["with_dimensional_memory"]["answer"],
            "retrieved": [(hit["id"], hit["score"]) for hit in row["with_dimensional_memory"]["retrieved"]],
            "retrieval_ms": row["with_dimensional_memory"]["retrieval_ms"],
            "tps_without": row["without_memory"]["generation_tps"],
            "tps_with": row["with_dimensional_memory"]["generation_tps"],
            "vram_without": row["without_memory"]["vram_peak_mb"],
            "vram_with": row["with_dimensional_memory"]["vram_peak_mb"],
        }
        for row in rows
    ],
}
print(json.dumps(summary, ensure_ascii=False, indent=2))

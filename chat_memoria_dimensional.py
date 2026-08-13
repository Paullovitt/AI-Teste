import json
import re
import time
from pathlib import Path

from benchmark_llm import run
from dimensional_memory_final import DimensionalMemoryFinal

BASE = Path(__file__).resolve().parent
MEMORY_FILE = BASE / "memoria_chat_dimensional.json"


def clean_output(raw):
    s = (raw or "").replace("\r", "")
    if "\n> " in s:
        s = s.split("\n> ")[-1]
        if "\n" in s:
            s = s.split("\n", 1)[1]
    s = re.sub(r"\n\[ Prompt:.*?\]\s*$", "", s, flags=re.S)
    if "available commands:" in s and "> " in s:
        s = s.split("> ", 1)[-1]
        if "\n" in s:
            s = s.split("\n", 1)[1]
    return s.strip()


class DimensionalChatMemory:
    """Memória persistente externa do chat.

    O histórico bruto não é reenviado ao LLM. Os turnos persistidos são
    indexados pela memória dimensional final e somente os registros relevantes
    são recuperados para cada pergunta.

    Observação: esta versão experimental reconstrói o índice ao adicionar um
    novo registro. Isso é adequado para testes de chat pequenos; para ingestão
    contínua em grande escala, use construção em lotes.
    """

    def __init__(self, path=MEMORY_FILE):
        self.path = Path(path)
        self.docstore_path = self.path.with_suffix(".index.bin")
        self.records = self._load_records()
        self.mem = None
        self._rebuild()

    def _load_records(self):
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data.get("records", [])
        except Exception:
            return []

    def _rebuild(self):
        if self.mem is not None:
            try:
                self.mem.close()
            except Exception:
                pass
            self.mem = None
        if self.records:
            self.mem = DimensionalMemoryFinal(self.docstore_path).fit(self.records)

    def _save(self):
        payload = {
            "type": "dimensional_external_memory",
            "implementation": "UltraCompactDimensionalMemoryV3Fast",
            "description": (
                "Memória persistente do chat; o LLM roda em single-turn e recebe "
                "somente os registros recuperados pela memória dimensional."
            ),
            "records": self.records,
        }
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def remember(self, text, role="user"):
        text = (text or "").strip()
        if not text:
            return

        for record in self.records:
            if (
                record.get("role") == role
                and record.get("text", "").casefold() == text.casefold()
            ):
                record["recurrence"] = min(255, int(record.get("recurrence", 1)) + 1)
                record["last_seen"] = time.time()
                self._save()
                self._rebuild()
                return

        record = {
            "id": f"M{len(self.records) + 1:06d}",
            "role": role,
            "text": text,
            "recurrence": 1,
            "created_at": time.time(),
            "last_seen": time.time(),
        }
        self.records.append(record)
        self._save()
        self._rebuild()

    def retrieve(self, query, k=5, min_score=0.0):
        if not self.records or self.mem is None:
            return []
        hits = self.mem.search(query, k=max(k * 2, 8))
        by_id = {r["id"]: r for r in self.records}
        out = []
        for hit in hits:
            if hit["score"] < min_score:
                continue
            source = by_id.get(hit["id"], {})
            # Para reduzir auto-reforço de alucinações, fatos do usuário são a
            # fonte persistente padrão. Respostas do modelo não são memorizadas.
            if source.get("role") != "user":
                continue
            row = dict(hit)
            row["role"] = source.get("role", "user")
            out.append(row)
            if len(out) >= k:
                break
        return out

    def stats(self):
        return {
            "records": len(self.records),
            "user_records": sum(r.get("role") == "user" for r in self.records),
            "dimensions": self.mem.dimensions if self.mem else 0,
            "directed_edges": self.mem.edge_count if self.mem else 0,
            "memory_file": str(self.path),
            "memory_file_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "implementation": "UltraCompactDimensionalMemoryV3Fast",
        }


class DimensionalChat:
    def __init__(self, memory_path=MEMORY_FILE):
        self.memory = DimensionalChatMemory(memory_path)

    def ask(self, user_text, use_memory=True, remember=True, n_predict=180, seed=2026):
        started = time.perf_counter()
        hits = self.memory.retrieve(user_text, k=4) if use_memory else []
        retrieval_ms = (time.perf_counter() - started) * 1000

        if hits:
            memory_text = "\n".join(
                f"- [{h['id']}] {h['text']} "
                f"(recorrência: {h['recurrence']}; score: {h['score']})"
                for h in hits
            )
        else:
            memory_text = "(nenhuma memória relevante recuperada)"

        prompt = (
            "/no_think Responda em português do Brasil de forma objetiva. "
            "Sua única memória persistente de conversas anteriores é a seção "
            "MEMÓRIA DIMENSIONAL RECUPERADA abaixo. Não suponha outro histórico. "
            "Quando a pergunta depender de algo pessoal, privado ou dito anteriormente, "
            "use somente fatos presentes nessa memória. Se não estiver nela, diga que não "
            "encontrou essa informação. Preserve exatamente códigos, nomes, números e unidades."
            "\n\nMEMÓRIA DIMENSIONAL RECUPERADA:\n"
            + memory_text
            + "\n\nPERGUNTA ATUAL:\n"
            + user_text
        )
        result = run(prompt, n_predict=n_predict, ctx=4096, seed=seed)
        answer = clean_output(result["output"])

        # A pergunta entra depois da resposta para não recuperar a si mesma.
        if remember:
            self.memory.remember(user_text, role="user")

        return {
            "answer": answer,
            "retrieved": hits,
            "retrieval_ms": round(retrieval_ms, 4),
            "generation_tps": result.get("generation_tps"),
            "prompt_tps": result.get("prompt_tps"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "elapsed_s": result.get("elapsed_s"),
            "memory": self.memory.stats(),
        }


def main():
    chat = DimensionalChat()
    print("CHAT COM MEMÓRIA DIMENSIONAL")
    print("Arquivo persistente:", chat.memory.path)
    print("Comandos: /stats, /sair")
    print("O llama.cpp roda cada resposta em single-turn.\n")

    while True:
        try:
            query = input("Você> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in ("/sair", "/exit", "exit"):
            break
        if query.lower() == "/stats":
            print(json.dumps(chat.memory.stats(), ensure_ascii=False, indent=2))
            continue

        result = chat.ask(query)
        print("\nModelo>", result["answer"])
        if result["retrieved"]:
            print(
                "\n[memória usada]",
                ", ".join(
                    f"{h['id']}:{h['score']:.3f}" for h in result["retrieved"]
                ),
            )
        print(
            f"[busca {result['retrieval_ms']:.2f} ms | "
            f"geração {result['generation_tps']} t/s | "
            f"VRAM pico {result['vram_peak_mb']} MB]\n"
        )


if __name__ == "__main__":
    main()

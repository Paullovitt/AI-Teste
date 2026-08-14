"""Baixa uma amostra PT e prepara pares causais com memória V3 sem vazamento."""

import argparse
import hashlib
import json
import re
import statistics
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from dimensional_memory_final import DimensionalMemoryFinal

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "portuguese_memory_training"
RAW_FILE = DATA_DIR / "wikipedia_pt_sample.jsonl"
METADATA_FILE = DATA_DIR / "metadata.json"
DATASET_ID = "TucanoBR/wikipedia-PT"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def normalize_text(text):
    """Normaliza Unicode e espaços sem reescrever o conteúdo linguístico."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\x00", " ")
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def split_name(text):
    """Separa artigos por hash para impedir sobreposição entre os conjuntos."""
    bucket = int.from_bytes(hashlib.sha256(text[:2048].encode("utf-8")).digest()[:4], "big") % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "validation"
    return "train"


def download_sample(target_bytes, force=False):
    """Usa a API paginada para evitar baixar o corpus completo de 2,6 GB."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists() and RAW_FILE.stat().st_size >= target_bytes and not force:
        return

    offset = 0
    text_bytes = 0
    rows_written = 0
    with RAW_FILE.open("w", encoding="utf-8", newline="\n") as output:
        while text_bytes < target_bytes:
            query = urllib.parse.urlencode(
                {
                    "dataset": DATASET_ID,
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": 100,
                }
            )
            request = urllib.request.Request(
                f"{ROWS_API}?{query}", headers={"User-Agent": "AI-Teste/1.0"}
            )
            last_error = None
            for retry in range(5):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    last_error = None
                    break
                except Exception as exc:  # pragma: no cover - depende da rede.
                    last_error = exc
                    time.sleep(2**retry)
            if last_error:
                raise RuntimeError(f"Falha ao baixar linhas em offset={offset}") from last_error

            rows = payload.get("rows", [])
            if not rows:
                raise RuntimeError("A API encerrou antes de atingir o tamanho solicitado")
            for row in rows:
                text = normalize_text(row.get("row", {}).get("text", ""))
                if len(text) < 300:
                    continue
                record = {
                    "source_row": int(row["row_idx"]),
                    "split": split_name(text),
                    "text": text,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                rows_written += 1
                text_bytes += len(text.encode("utf-8"))
                if text_bytes >= target_bytes:
                    break
            offset += len(rows)
            print(
                f"download: {rows_written} artigos, {text_bytes / 1024**2:.2f} MiB de texto",
                flush=True,
            )


def byte_tokens(text, size):
    """Converte UTF-8 em IDs 1–256; zero permanece reservado para padding."""
    encoded = text.encode("utf-8")[:size]
    result = np.zeros(size, dtype=np.uint16)
    if encoded:
        result[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8).astype(np.uint16) + 1
    return result


def record_parts(record_id):
    match = re.fullmatch(r"d(\d+)-c(\d+)", record_id)
    if not match:
        raise ValueError(f"ID de memória inválido: {record_id}")
    return int(match.group(1)), int(match.group(2))


def prepare_global_split(name, articles, sequence_length, memory_length, query_length, top_k):
    """Indexa blocos pares e usa os ímpares como alvos causais independentes."""
    chunk_size = sequence_length + 1
    memory_records = []
    targets = []
    for document_id, article in enumerate(articles):
        raw = article.encode("utf-8")
        chunks = [raw[start : start + chunk_size] for start in range(0, len(raw), chunk_size)]
        chunks = [chunk for chunk in chunks if len(chunk) == chunk_size]
        for chunk_index, chunk in enumerate(chunks):
            row = {
                "document_id": document_id,
                "chunk_index": chunk_index,
                "raw": chunk,
            }
            if chunk_index % 2 == 0:
                memory_records.append(
                    {
                        "id": f"d{document_id}-c{chunk_index}",
                        "text": chunk.decode("utf-8", "ignore"),
                        "recurrence": 1,
                    }
                )
            else:
                targets.append(row)

    if not memory_records or not targets:
        raise RuntimeError(f"Split {name} não produziu memória/alvos suficientes")

    docstore = DATA_DIR / f"{name}_v3_docstore.bin"
    memory = DimensionalMemoryFinal(docstore).fit(memory_records)
    target_array = np.zeros((len(targets), chunk_size), dtype=np.uint16)
    memory_array = np.zeros((len(targets), memory_length), dtype=np.uint16)
    document_array = np.zeros(len(targets), dtype=np.uint32)
    chunk_array = np.zeros(len(targets), dtype=np.uint32)
    retrieval_times = []
    same_document_past_hits = 0

    for target_index, target in enumerate(targets):
        raw = target["raw"]
        target_array[target_index] = np.frombuffer(raw, dtype=np.uint8).astype(np.uint16) + 1
        document_array[target_index] = target["document_id"]
        chunk_array[target_index] = target["chunk_index"]
        query = raw[:query_length].decode("utf-8", "ignore")
        started = time.perf_counter()
        candidates = memory.search(query, k=max(32, top_k * 8))
        retrieval_times.append((time.perf_counter() - started) * 1000)

        valid_hits = []
        for hit in candidates:
            hit_document, hit_chunk = record_parts(hit["id"])
            # Do mesmo artigo, somente contexto estritamente anterior é válido.
            if hit_document == target["document_id"] and hit_chunk >= target["chunk_index"]:
                continue
            valid_hits.append(hit)
            if len(valid_hits) >= top_k:
                break

        if any(
            record_parts(hit["id"])[0] == target["document_id"]
            and record_parts(hit["id"])[1] < target["chunk_index"]
            for hit in valid_hits
        ):
            same_document_past_hits += 1
        retrieved_text = "\n".join(hit["text"] for hit in valid_hits)
        memory_array[target_index] = byte_tokens(retrieved_text, memory_length)

        if (target_index + 1) % 1000 == 0:
            print(f"{name}: {target_index + 1}/{len(targets)} recuperações", flush=True)

    dimensions = memory.dimensions
    edges = memory.edge_count
    memory.close()
    output_path = DATA_DIR / f"{name}.npz"
    np.savez_compressed(
        output_path,
        targets=target_array,
        memories=memory_array,
        document_ids=document_array,
        chunk_ids=chunk_array,
    )
    ordered_times = sorted(retrieval_times)
    return {
        "retrieval_scope": "global_split",
        "articles": len(articles),
        "memory_records": len(memory_records),
        "target_samples": len(targets),
        "dimensions": dimensions,
        "directed_edges": edges,
        "same_document_past_hit_pct": round(100 * same_document_past_hits / len(targets), 2),
        "retrieval_avg_ms": round(statistics.mean(retrieval_times), 4),
        "retrieval_p95_ms": round(ordered_times[max(0, int(0.95 * len(ordered_times)) - 1)], 4),
        "file": output_path.relative_to(BASE).as_posix(),
        "file_bytes": output_path.stat().st_size,
    }


def prepare_document_scoped_split(
    name, articles, sequence_length, memory_length, query_length, top_k
):
    """Consulta toda a memória passada do artigo em um índice V3 isolado.

    O escopo por documento representa conversas/documentos longos: o modelo
    pode consultar o contexto anterior completo sem misturar artigos e sem
    permitir acesso a blocos futuros.
    """
    chunk_size = sequence_length + 1
    documents = []
    target_count = 0
    memory_record_count = 0
    for document_id, article in enumerate(articles):
        raw = article.encode("utf-8")
        chunks = [raw[start : start + chunk_size] for start in range(0, len(raw), chunk_size)]
        chunks = [chunk for chunk in chunks if len(chunk) == chunk_size]
        memories = [
            {
                "id": f"d{document_id}-c{index}",
                "text": chunk.decode("utf-8", "ignore"),
                "recurrence": 1,
            }
            for index, chunk in enumerate(chunks)
            if index % 2 == 0
        ]
        targets = [
            {"document_id": document_id, "chunk_index": index, "raw": chunk}
            for index, chunk in enumerate(chunks)
            if index % 2 == 1
        ]
        if memories and targets:
            documents.append((document_id, memories, targets))
            memory_record_count += len(memories)
            target_count += len(targets)

    if not documents or not target_count:
        raise RuntimeError(f"Split {name} não produziu documentos suficientes")

    target_array = np.zeros((target_count, chunk_size), dtype=np.uint16)
    memory_array = np.zeros((target_count, memory_length), dtype=np.uint16)
    document_array = np.zeros(target_count, dtype=np.uint32)
    chunk_array = np.zeros(target_count, dtype=np.uint32)
    retrieval_times = []
    index_build_seconds = 0.0
    dimensions = 0
    edges = 0
    past_hits = 0
    output_index = 0

    with tempfile.TemporaryDirectory(prefix=f"v3_{name}_", dir=DATA_DIR) as temp_dir:
        for processed_documents, (document_id, memory_records, targets) in enumerate(
            documents, 1
        ):
            fit_started = time.perf_counter()
            memory = DimensionalMemoryFinal(
                Path(temp_dir) / f"document_{document_id}.bin"
            ).fit(memory_records)
            index_build_seconds += time.perf_counter() - fit_started
            dimensions += memory.dimensions
            edges += memory.edge_count

            for target in targets:
                raw = target["raw"]
                target_array[output_index] = (
                    np.frombuffer(raw, dtype=np.uint8).astype(np.uint16) + 1
                )
                document_array[output_index] = document_id
                chunk_array[output_index] = target["chunk_index"]
                query = raw[:query_length].decode("utf-8", "ignore")
                started = time.perf_counter()
                # Solicitar todos os blocos do documento permite filtrar futuro
                # sem perder candidatos passados relevantes.
                candidates = memory.search(query, k=len(memory_records))
                retrieval_times.append((time.perf_counter() - started) * 1000)
                valid_hits = []
                for hit in candidates:
                    _, hit_chunk = record_parts(hit["id"])
                    if hit_chunk >= target["chunk_index"]:
                        continue
                    valid_hits.append(hit)
                    if len(valid_hits) >= top_k:
                        break
                if valid_hits:
                    past_hits += 1
                memory_array[output_index] = byte_tokens(
                    "\n".join(hit["text"] for hit in valid_hits), memory_length
                )
                output_index += 1
            memory.close()

            if processed_documents % 100 == 0:
                print(
                    f"{name}: {processed_documents}/{len(documents)} artigos indexados",
                    flush=True,
                )

    output_path = DATA_DIR / f"{name}.npz"
    np.savez_compressed(
        output_path,
        targets=target_array,
        memories=memory_array,
        document_ids=document_array,
        chunk_ids=chunk_array,
    )
    ordered_times = sorted(retrieval_times)
    return {
        "retrieval_scope": "document_past_only",
        "articles": len(articles),
        "indexed_articles": len(documents),
        "memory_records": memory_record_count,
        "target_samples": target_count,
        "dimensions_sum": dimensions,
        "directed_edges_sum": edges,
        "index_build_s": round(index_build_seconds, 4),
        "same_document_past_hit_pct": round(100 * past_hits / target_count, 2),
        "retrieval_avg_ms": round(statistics.mean(retrieval_times), 4),
        "retrieval_p95_ms": round(
            ordered_times[max(0, int(0.95 * len(ordered_times)) - 1)], 4
        ),
        "file": output_path.relative_to(BASE).as_posix(),
        "file_bytes": output_path.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-mb", type=float, default=8.0)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--memory-length", type=int, default=128)
    parser.add_argument("--query-length", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--retrieval-scope", choices=("document", "global"), default="document"
    )
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    download_sample(int(args.target_mb * 1024**2), force=args.force_download)
    by_split = {"train": [], "validation": [], "test": []}
    raw_hash = hashlib.sha256()
    with RAW_FILE.open("rb") as source:
        for line in source:
            raw_hash.update(line)
            record = json.loads(line.decode("utf-8"))
            by_split[record["split"]].append(record["text"])

    split_metadata = {}
    for name, articles in by_split.items():
        prepare = (
            prepare_document_scoped_split
            if args.retrieval_scope == "document"
            else prepare_global_split
        )
        split_metadata[name] = prepare(
            name, articles, args.sequence_length, args.memory_length, args.query_length, args.top_k
        )
        print(json.dumps({name: split_metadata[name]}, ensure_ascii=False), flush=True)

    metadata = {
        "source": DATASET_ID,
        "source_url": DATASET_URL,
        "license": "CC-BY-SA-3.0",
        "raw_sha256": raw_hash.hexdigest(),
        "raw_file_bytes": RAW_FILE.stat().st_size,
        "tokenizer": "UTF-8 byte-level; padding=0; bytes shifted by +1",
        "sequence_length": args.sequence_length,
        "memory_length": args.memory_length,
        "query_length": args.query_length,
        "retrieved_records": args.top_k,
        "retrieval_scope": args.retrieval_scope,
        "leakage_control": (
            "article split by SHA-256; target chunks are odd; memory chunks are even; "
            "same-document future chunks are rejected"
        ),
        "splits": split_metadata,
    }
    METADATA_FILE.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

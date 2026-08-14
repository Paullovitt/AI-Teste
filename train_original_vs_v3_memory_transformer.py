"""Treina um Transformer original e a variante integrada à Memory V3 Fast."""

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from memory_transformer import ByteTransformer, TransformerConfig

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data" / "portuguese_memory_training"
CHECKPOINT_DIR = BASE / "checkpoints" / "portuguese_memory_transformer"
RESULTS_DIR = BASE / "results"
RESULTS_FILE = RESULTS_DIR / "treino_transformer_original_vs_v3_latest.json"
REPORT_FILE = BASE / "docs" / "RELATORIO_TREINO_TRANSFORMER_ORIGINAL_VS_V3.md"


class NvidiaMonitor:
    """Amostra VRAM/utilização sem bloquear o laço de treinamento."""

    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                ).strip().splitlines()[0]
                memory, utilization, power, temperature = (
                    float(value.strip()) for value in output.split(",")
                )
                self.samples.append(
                    {
                        "vram_mb": memory,
                        "utilization_pct": utilization,
                        "power_w": power,
                        "temperature_c": temperature,
                    }
                )
            except Exception:
                pass
            self.stop_event.wait(0.5)

    def __enter__(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def summary(self):
        def values(key):
            return [sample[key] for sample in self.samples]

        return {
            "samples": len(self.samples),
            "nvidia_vram_peak_mb": max(values("vram_mb"), default=None),
            "gpu_utilization_avg_pct": round(
                statistics.mean(values("utilization_pct")), 2
            )
            if self.samples
            else None,
            "gpu_utilization_peak_pct": max(values("utilization_pct"), default=None),
            "power_peak_w": max(values("power_w"), default=None),
            "temperature_peak_c": max(values("temperature_c"), default=None),
        }


def set_seed(seed):
    """Controla fontes de aleatoriedade compartilhadas pelos dois treinos."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(name):
    path = DATA_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset preparado não encontrado: {path}. Execute prepare_portuguese_memory_dataset.py."
        )
    archive = np.load(path)
    return {
        "targets": torch.from_numpy(archive["targets"].astype(np.int64)),
        "memories": torch.from_numpy(archive["memories"].astype(np.int64)),
    }


def make_batch(split, indices, query_length, device, memory_mode):
    """Monta lotes iguais e mascara o prefixo usado como consulta V3."""
    sequences = split["targets"][indices]
    tokens = sequences[:, :-1].to(device, non_blocking=True)
    labels = sequences[:, 1:].clone()
    labels[:, : max(0, query_length - 1)] = -100
    labels = labels.to(device, non_blocking=True)
    memories = None
    if memory_mode != "none":
        memories = split["memories"][indices]
        if memory_mode == "shuffled" and len(memories) > 1:
            memories = memories.roll(1, dims=0)
        memories = memories.to(device, non_blocking=True)
    return tokens, labels, memories


def loss_for_batch(model, tokens, labels, memories, autocast_context):
    with autocast_context:
        logits = model(tokens, memories)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100
        )


@torch.inference_mode()
def evaluate(
    model,
    split,
    batch_size,
    query_length,
    device,
    memory_mode,
    batches=20,
    include_sample_losses=False,
):
    """Calcula loss/PPL nos mesmos tokens-alvo para todas as variantes."""
    model.eval()
    available = len(split["targets"])
    if batches is None or batches <= 0:
        selected = list(range(0, available, batch_size))
    else:
        total_batches = max(1, min(batches, math.ceil(available / batch_size)))
        selected = np.linspace(
            0, max(0, available - batch_size), total_batches, dtype=np.int64
        ).tolist()
    sample_losses = []
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    for start in selected:
        indices = torch.arange(start, min(start + batch_size, available))
        tokens, labels, memories = make_batch(
            split, indices, query_length, device, memory_mode
        )
        with autocast:
            logits = model(tokens, memories)
            token_losses = F.cross_entropy(
                logits.transpose(1, 2), labels, ignore_index=-100, reduction="none"
            )
        valid = labels.ne(-100)
        batch_losses = token_losses.sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        sample_losses.extend(float(value) for value in batch_losses)
    mean_loss = statistics.mean(sample_losses)
    result = {
        "loss": round(mean_loss, 6),
        "perplexity_per_byte": round(math.exp(min(20.0, mean_loss)), 6),
        "bits_per_byte": round(mean_loss / math.log(2), 6),
        "batches": len(selected),
        "examples": len(sample_losses),
        "memory_mode": memory_mode,
    }
    if include_sample_losses:
        result["_sample_losses"] = sample_losses
    return result


def paired_loss_analysis(reference_losses, candidate_losses):
    """Quantifica a diferença por exemplo; valor negativo favorece candidato."""
    reference = np.asarray(reference_losses, dtype=np.float64)
    candidate = np.asarray(candidate_losses, dtype=np.float64)
    if reference.shape != candidate.shape or not len(reference):
        raise ValueError("Avaliações pareadas precisam ter o mesmo tamanho não vazio")
    differences = candidate - reference
    mean_delta = float(differences.mean())
    standard_error = float(differences.std(ddof=1) / math.sqrt(len(differences)))
    lower = mean_delta - 1.96 * standard_error
    upper = mean_delta + 1.96 * standard_error
    return {
        "examples": len(differences),
        "mean_loss_delta": round(mean_delta, 8),
        "loss_delta_ci95_normal": [round(lower, 8), round(upper, 8)],
        "estimated_ppl_change_pct": round(100 * (math.exp(mean_delta) - 1), 4),
        "estimated_ppl_change_ci95_pct": [
            round(100 * (math.exp(lower) - 1), 4),
            round(100 * (math.exp(upper) - 1), 4),
        ],
        "candidate_better_examples_pct": round(100 * float((differences < 0).mean()), 2),
    }


def learning_rate(step, total_steps, warmup_steps, peak_lr):
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak_lr * 0.1 + peak_lr * 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def train_model(
    name,
    model,
    train_split,
    validation_split,
    batch_plan,
    args,
    device,
    memory_mode,
):
    """Executa o orçamento fixo e registra custo e curva de aprendizado."""
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=device.type == "cuda",
    )
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    valid_tokens_per_sample = args.sequence_length - max(0, args.query_length - 1)
    processed_target_tokens = 0
    training_seconds = 0.0
    curve = []
    process = psutil.Process(os.getpid())
    rss_before = process.memory_info().rss
    model.train()

    with NvidiaMonitor() as monitor:
        wall_started = time.perf_counter()
        for step in range(args.steps):
            indices = torch.from_numpy(batch_plan[step])
            tokens, labels, memories = make_batch(
                train_split, indices, args.query_length, device, memory_mode
            )
            lr = learning_rate(step, args.steps, args.warmup_steps, args.learning_rate)
            for group in optimizer.param_groups:
                group["lr"] = lr

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_batch(model, tokens, labels, memories, autocast)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_seconds = time.perf_counter() - step_started
            training_seconds += step_seconds
            processed_target_tokens += len(indices) * valid_tokens_per_sample

            should_evaluate = (step + 1) % args.eval_interval == 0 or step == 0
            if should_evaluate:
                validation = evaluate(
                    model,
                    validation_split,
                    args.eval_batch_size,
                    args.query_length,
                    device,
                    memory_mode,
                    batches=args.eval_batches,
                )
                curve.append(
                    {
                        "step": step + 1,
                        "train_loss": round(float(loss.detach()), 6),
                        "validation_loss": validation["loss"],
                        "validation_ppl": validation["perplexity_per_byte"],
                        "learning_rate": lr,
                        "gradient_norm": round(float(gradient_norm), 6),
                        "training_seconds": round(training_seconds, 3),
                    }
                )
                print(
                    f"{name} step {step + 1}/{args.steps}: "
                    f"train={float(loss.detach()):.4f} val={validation['loss']:.4f} "
                    f"ppl={validation['perplexity_per_byte']:.3f}",
                    flush=True,
                )
                model.train()
        wall_seconds = time.perf_counter() - wall_started

    rss_after = process.memory_info().rss
    gpu_metrics = monitor.summary()
    checkpoint_path = CHECKPOINT_DIR / f"{name}_final.pt"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "use_memory": model.use_memory,
            "steps": args.steps,
        },
        checkpoint_path,
    )
    metrics = {
        "name": name,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "target_tokens_processed": processed_target_tokens,
        "training_seconds": round(training_seconds, 3),
        "wall_seconds_including_eval": round(wall_seconds, 3),
        "target_tokens_per_second": round(processed_target_tokens / training_seconds, 2),
        "steps_per_second": round(args.steps / training_seconds, 4),
        "rss_delta_mb": round((rss_after - rss_before) / 1024**2, 3),
        "torch_peak_allocated_mb": round(
            torch.cuda.max_memory_allocated() / 1024**2, 3
        )
        if device.type == "cuda"
        else None,
        "torch_peak_reserved_mb": round(
            torch.cuda.max_memory_reserved() / 1024**2, 3
        )
        if device.type == "cuda"
        else None,
        "parameters": model.parameter_counts(),
        "curve": curve,
        "checkpoint": checkpoint_path.relative_to(BASE).as_posix(),
        **gpu_metrics,
    }
    return metrics


def shared_initial_state(config, seed):
    """Cria a inicialização comum que torna a comparação reprodutível."""
    set_seed(seed)
    base = ByteTransformer(config, use_memory=False)
    return {name: tensor.detach().cpu().clone() for name, tensor in base.state_dict().items()}


def load_shared_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Parâmetros inesperados ao carregar base: {unexpected}")
    invalid_missing = [name for name in missing if not name.startswith("memory_")]
    if invalid_missing:
        raise RuntimeError(f"Parâmetros base ausentes: {invalid_missing}")


def percent_change(baseline, memory):
    return round(100 * (memory / baseline - 1), 2) if baseline else None


def write_report(report):
    base = report["training"]["original"]
    memory = report["training"]["v3_memory"]
    evaluations = report["evaluation"]
    paired_all = report.get("paired_analysis", {})
    paired = paired_all.get("v3_correct_vs_original")
    paired_section = ""
    if paired:
        lower, upper = paired["loss_delta_ci95_normal"]
        if upper < 0:
            conclusion = "ganho consistente neste conjunto de teste"
        elif lower > 0:
            conclusion = "perda consistente neste conjunto de teste"
        else:
            conclusion = "diferença inconclusiva, pois o intervalo cruza zero"
        paired_section = f"""
## Análise pareada completa

| Comparação do candidato | Mudança estimada de PPL | IC 95% |
|---|---:|---:|
| V3 correta vs Original | {paired['estimated_ppl_change_pct']}% | {paired['estimated_ppl_change_ci95_pct']} |
| V3 correta vs V3 desligada | {paired_all['v3_correct_vs_disabled']['estimated_ppl_change_pct']}% | {paired_all['v3_correct_vs_disabled']['estimated_ppl_change_ci95_pct']} |
| V3 correta vs V3 embaralhada | {paired_all['v3_correct_vs_shuffled']['estimated_ppl_change_pct']}% | {paired_all['v3_correct_vs_shuffled']['estimated_ppl_change_ci95_pct']} |

Foram avaliados {paired['examples']} exemplos. A comparação principal indica **{conclusion}**. Memória correta contra embaralhada permanece inconclusiva quando o intervalo cruza zero.
"""
    text = f"""# Treino de Transformer original vs Memory V3 Fast integrada

- **Autor:** Paulo Augusto
- **Ano:** 2026
- **Dataset:** TucanoBR/wikipedia-PT (amostra, CC-BY-SA-3.0)
- **GPU:** {report['environment']['gpu']}
- **PyTorch:** {report['environment']['torch']}

## Configuração controlada

- mesma inicialização dos parâmetros base, seed e ordem de batches;
- {report['config']['steps']} steps por modelo e {report['config']['batch_size']} amostras por step;
- contexto causal de {report['model']['sequence_length']} bytes;
- loss somente após o prefixo de consulta de {report['config']['query_length']} bytes;
- V3 recupera memória de blocos anteriores; blocos futuros do mesmo artigo são rejeitados.

## Treinamento

| Métrica | Original | V3 integrada | Diferença V3 |
|---|---:|---:|---:|
| Parâmetros | {base['parameters']['total']:,} | {memory['parameters']['total']:,} | {memory['parameters']['total'] - base['parameters']['total']:+,} |
| Tempo de treino | {base['training_seconds']} s | {memory['training_seconds']} s | {percent_change(base['training_seconds'], memory['training_seconds'])}% |
| Tokens-alvo/s | {base['target_tokens_per_second']} | {memory['target_tokens_per_second']} | {percent_change(base['target_tokens_per_second'], memory['target_tokens_per_second'])}% |
| VRAM PyTorch pico | {base['torch_peak_allocated_mb']} MB | {memory['torch_peak_allocated_mb']} MB | {percent_change(base['torch_peak_allocated_mb'], memory['torch_peak_allocated_mb'])}% |
| VRAM NVIDIA pico | {base['nvidia_vram_peak_mb']} MB | {memory['nvidia_vram_peak_mb']} MB | {percent_change(base['nvidia_vram_peak_mb'], memory['nvidia_vram_peak_mb'])}% |

## Avaliação no conjunto de teste

| Variante | Loss | PPL por byte | Bits por byte |
|---|---:|---:|---:|
| Original | {evaluations['original']['loss']} | {evaluations['original']['perplexity_per_byte']} | {evaluations['original']['bits_per_byte']} |
| V3 com memória correta | {evaluations['v3_correct']['loss']} | {evaluations['v3_correct']['perplexity_per_byte']} | {evaluations['v3_correct']['bits_per_byte']} |
| V3 sem memória | {evaluations['v3_disabled']['loss']} | {evaluations['v3_disabled']['perplexity_per_byte']} | {evaluations['v3_disabled']['bits_per_byte']} |
| V3 com memória embaralhada | {evaluations['v3_shuffled']['loss']} | {evaluations['v3_shuffled']['perplexity_per_byte']} | {evaluations['v3_shuffled']['bits_per_byte']} |

{paired_section}

## Interpretação

A PPL é calculada por byte UTF-8 e serve para comparar apenas estas execuções. A diferença entre memória correta, desligada e embaralhada mede se o modelo aprendeu a usar informação recuperada, enquanto o custo em VRAM e tokens/s mostra o preço real da adaptação. Um resultado isolado não demonstra generalização para modelos maiores ou outros datasets.
"""
    REPORT_FILE.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--query-length", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--memory-length", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível; o experimento requer a GPU configurada")
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    train_split = load_split("train")
    validation_split = load_split("validation")
    test_split = load_split("test")
    if len(train_split["targets"]) < args.batch_size:
        raise RuntimeError("Dataset de treino menor que o batch")

    config = TransformerConfig(
        sequence_length=args.sequence_length, memory_length=args.memory_length
    )
    state = shared_initial_state(config, args.seed)
    generator = np.random.default_rng(args.seed)
    batch_plan = generator.integers(
        0, len(train_split["targets"]), size=(args.steps, args.batch_size), dtype=np.int64
    )

    original_model = ByteTransformer(config, use_memory=False)
    load_shared_state(original_model, state)
    original_metrics = train_model(
        "original",
        original_model,
        train_split,
        validation_split,
        batch_plan,
        args,
        device,
        "none",
    )
    original_evaluation = evaluate(
        original_model,
        test_split,
        args.eval_batch_size,
        args.query_length,
        device,
        "none",
        batches=args.eval_batches * 2,
    )
    original_model.to("cpu")
    del original_model
    torch.cuda.empty_cache()

    set_seed(args.seed)
    memory_model = ByteTransformer(config, use_memory=True)
    load_shared_state(memory_model, state)
    memory_metrics = train_model(
        "v3_memory",
        memory_model,
        train_split,
        validation_split,
        batch_plan,
        args,
        device,
        "correct",
    )
    memory_correct = evaluate(
        memory_model,
        test_split,
        args.eval_batch_size,
        args.query_length,
        device,
        "correct",
        batches=args.eval_batches * 2,
    )
    memory_disabled = evaluate(
        memory_model,
        test_split,
        args.eval_batch_size,
        args.query_length,
        device,
        "none",
        batches=args.eval_batches * 2,
    )
    memory_shuffled = evaluate(
        memory_model,
        test_split,
        args.eval_batch_size,
        args.query_length,
        device,
        "shuffled",
        batches=args.eval_batches * 2,
    )
    gates = {
        name: round(float(torch.sigmoid(module.gate_logit).detach()), 6)
        for name, module in memory_model.memory_adapters.items()
    }

    metadata = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    report = {
        "metadata": {"author": "Paulo Augusto", "year": 2026},
        "environment": {
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "bf16": torch.cuda.is_bf16_supported(),
        },
        "config": vars(args),
        "model": config.to_dict(),
        "dataset": metadata,
        "training": {"original": original_metrics, "v3_memory": memory_metrics},
        "evaluation": {
            "original": original_evaluation,
            "v3_correct": memory_correct,
            "v3_disabled": memory_disabled,
            "v3_shuffled": memory_shuffled,
        },
        "learned_memory_gates": gates,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(report)
    print(json.dumps(report["evaluation"], ensure_ascii=False, indent=2))
    print(f"Resultados: {RESULTS_FILE}")
    print(f"Relatório: {REPORT_FILE}")


if __name__ == "__main__":
    main()

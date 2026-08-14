"""Reavalia checkpoints Original/V3 em todo o conjunto de teste pareado."""

import json
from pathlib import Path

import torch

from memory_transformer import ByteTransformer, TransformerConfig
from train_original_vs_v3_memory_transformer import (
    DATA_DIR,
    RESULTS_FILE,
    evaluate,
    load_split,
    paired_loss_analysis,
    write_report,
)

BASE = Path(__file__).resolve().parent


def load_model(checkpoint_path, config, use_memory, device):
    """Restaura exatamente os pesos salvos pelo ensaio de treinamento."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = BASE / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ByteTransformer(config, use_memory=use_memory)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def evaluate_with_samples(model, test_split, batch_size, query_length, device, mode):
    """Executa o teste completo e conserva NLL por amostra para o pareamento."""
    return evaluate(
        model,
        test_split,
        batch_size,
        query_length,
        device,
        mode,
        batches=0,
        include_sample_losses=True,
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA não está disponível para avaliar os checkpoints")
    report = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    report["dataset"] = json.loads(
        (DATA_DIR / "metadata.json").read_text(encoding="utf-8")
    )
    model_values = dict(report["model"])
    model_values["memory_adapter_layers"] = tuple(model_values["memory_adapter_layers"])
    config = TransformerConfig(**model_values)
    device = torch.device("cuda")
    test_split = load_split("test")
    batch_size = report["config"]["eval_batch_size"]
    query_length = report["config"]["query_length"]

    original = load_model(
        report["training"]["original"]["checkpoint"], config, False, device
    )
    original_eval = evaluate_with_samples(
        original, test_split, batch_size, query_length, device, "none"
    )
    original.to("cpu")
    del original
    torch.cuda.empty_cache()

    memory = load_model(
        report["training"]["v3_memory"]["checkpoint"], config, True, device
    )
    correct_eval = evaluate_with_samples(
        memory, test_split, batch_size, query_length, device, "correct"
    )
    disabled_eval = evaluate_with_samples(
        memory, test_split, batch_size, query_length, device, "none"
    )
    shuffled_eval = evaluate_with_samples(
        memory, test_split, batch_size, query_length, device, "shuffled"
    )

    # Resultados versionados usam caminhos relativos e continuam portáveis.
    for metrics in report["training"].values():
        checkpoint_path = Path(metrics["checkpoint"])
        if checkpoint_path.is_absolute():
            metrics["checkpoint"] = checkpoint_path.relative_to(BASE).as_posix()

    original_losses = original_eval.pop("_sample_losses")
    correct_losses = correct_eval.pop("_sample_losses")
    disabled_losses = disabled_eval.pop("_sample_losses")
    shuffled_losses = shuffled_eval.pop("_sample_losses")
    report["evaluation"] = {
        "original": original_eval,
        "v3_correct": correct_eval,
        "v3_disabled": disabled_eval,
        "v3_shuffled": shuffled_eval,
    }
    report["paired_analysis"] = {
        "v3_correct_vs_original": paired_loss_analysis(original_losses, correct_losses),
        "v3_correct_vs_disabled": paired_loss_analysis(disabled_losses, correct_losses),
        "v3_correct_vs_shuffled": paired_loss_analysis(shuffled_losses, correct_losses),
        "interpretation": "Deltas negativos favorecem a V3 correta; IC que cruza zero não comprova ganho consistente.",
    }
    RESULTS_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(report)
    print(json.dumps(report["evaluation"], ensure_ascii=False, indent=2))
    print(json.dumps(report["paired_analysis"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

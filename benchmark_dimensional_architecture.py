"""Benchmark de KV, atenção híbrida, FFN block-sparse e pseudo-MoE dimensional."""

import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dimensional_routing_transformer import RoutingConfig, RoutedByteTransformer
from memory_transformer import TransformerConfig

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "portuguese_memory_training" / "test.npz"
CHECKPOINT = BASE / "checkpoints" / "portuguese_memory_transformer" / "original_final.pt"
RESULT = BASE / "results" / "benchmark_dimensional_architecture_latest.json"
REPORT = BASE / "docs" / "RELATORIO_ARQUITETURA_DIMENSIONAL_BASELINE.md"
QUERY_LENGTH = 64


def load_inputs(limit):
    import numpy as np
    archive = np.load(DATA)
    sequences = torch.from_numpy(archive["targets"][:limit].astype("int64"))
    tokens = sequences[:, :-1]
    labels = sequences[:, 1:].clone()
    labels[:, : QUERY_LENGTH - 1] = -100
    return tokens, labels


def load_config_and_state():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    values = dict(checkpoint["config"])
    values["memory_adapter_layers"] = tuple(values.get("memory_adapter_layers", (1, 3, 5)))
    return TransformerConfig(**values), checkpoint["model"]


def build_model(config, state, routing, device):
    model = RoutedByteTransformer(config, routing).eval()
    model.load_base_state_dict(state)
    return model.to(device)


def valid_token_count(labels):
    return int(labels.ne(-100).sum())


def collect_dense_reference(config, state, tokens, labels, batch_size, device):
    routing = RoutingConfig(ffn_block_size=128, moe_experts=5, moe_active_experts=5)
    model = build_model(config, state, routing, device)
    refs = []
    losses = []
    times = []
    target_tokens = 0
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    for start in range(0, len(tokens), batch_size):
        x = tokens[start:start+batch_size].to(device)
        y = labels[start:start+batch_size].to(device)
        with torch.inference_mode(), autocast:
            torch.cuda.synchronize(); t0=time.perf_counter()
            logits = model(x)
            torch.cuda.synchronize(); times.append(time.perf_counter()-t0)
            loss = F.cross_entropy(logits.transpose(1,2), y, ignore_index=-100, reduction="sum")
        losses.append(float(loss))
        target_tokens += valid_token_count(y)
        refs.append(logits.detach().to("cpu", dtype=torch.float16))
    total_loss=sum(losses)/target_tokens
    result={
        "name":"dense",
        "loss":total_loss,
        "ppl":math.exp(total_loss),
        "forward_s":sum(times),
        "target_tokens_s":target_tokens/sum(times),
        "torch_peak_mb":torch.cuda.max_memory_allocated()/1024**2,
        "top1_agreement_pct":100.0,
        "mean_abs_logit_delta":0.0,
        "attention_selected_pct":100.0,
        "ffn_active_pct":100.0,
    }
    model.to("cpu"); del model; torch.cuda.empty_cache()
    return refs,result


def evaluate_variant(name, config, state, routing, tokens, labels, refs, batch_size, device):
    model=build_model(config,state,routing,device)
    losses=[]; times=[]; target_tokens=0; agreements=[]; deltas=[]; attn=[]; ffn=[]; router_dims=[]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    autocast=torch.autocast("cuda",dtype=torch.bfloat16)
    for batch_index,start in enumerate(range(0,len(tokens),batch_size)):
        x=tokens[start:start+batch_size].to(device); y=labels[start:start+batch_size].to(device)
        with torch.inference_mode(),autocast:
            torch.cuda.synchronize(); t0=time.perf_counter(); logits=model(x); torch.cuda.synchronize(); times.append(time.perf_counter()-t0)
            loss=F.cross_entropy(logits.transpose(1,2),y,ignore_index=-100,reduction="sum")
        valid=y.ne(-100); ref=refs[batch_index].to(device,dtype=logits.dtype)
        agreements.append(float((logits.argmax(-1)[valid]==ref.argmax(-1)[valid]).float().mean()))
        deltas.append(float((logits[valid]-ref[valid]).abs().mean()))
        losses.append(float(loss)); target_tokens+=valid_token_count(y)
        stats=model.last_routing_stats; attn.append(stats.get("selected_vs_dense_causal_pct",100.0)); ffn.append(100*stats.get("ffn_active_fraction_mean",1.0)); router_dims.append(stats.get("router_dimension_pct",100.0))
    total_loss=sum(losses)/target_tokens
    row={
        "name":name,"routing":routing.__dict__,"loss":total_loss,"ppl":math.exp(total_loss),
        "forward_s":sum(times),"target_tokens_s":target_tokens/sum(times),
        "torch_peak_mb":torch.cuda.max_memory_allocated()/1024**2,
        "top1_agreement_pct":100*statistics.mean(agreements),
        "mean_abs_logit_delta":statistics.mean(deltas),
        "attention_selected_pct":statistics.mean(attn),"router_dimension_pct":statistics.mean(router_dims),"ffn_active_pct":statistics.mean(ffn),
    }
    model.to("cpu"); del model; torch.cuda.empty_cache(); return row


def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA requerida")
    device=torch.device("cuda"); torch.set_float32_matmul_precision("high")
    examples=96; batch_size=4
    tokens,labels=load_inputs(examples); config,state=load_config_and_state()
    refs,dense=collect_dense_reference(config,state,tokens,labels,batch_size,device)
    variants=[
        ("kv_dimensional_k32", RoutingConfig(attention_mode="dimensional",local_window=1,global_k=32,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ("hybrid_local32_k32", RoutingConfig(attention_mode="hybrid",local_window=32,global_k=32,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ("hybrid_local64_k32", RoutingConfig(attention_mode="hybrid",local_window=64,global_k=32,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ("hybrid_local128_k32", RoutingConfig(attention_mode="hybrid",local_window=128,global_k=32,ffn_block_size=128,moe_experts=5,moe_active_experts=5)),
        ("ffn_block_75", RoutingConfig(ffn_mode="block_sparse",ffn_block_size=128,ffn_active_fraction=.75,moe_experts=5,moe_active_experts=5)),
        ("ffn_block_50", RoutingConfig(ffn_mode="block_sparse",ffn_block_size=128,ffn_active_fraction=.50,moe_experts=5,moe_active_experts=5)),
        ("ffn_block_25", RoutingConfig(ffn_mode="block_sparse",ffn_block_size=128,ffn_active_fraction=.25,moe_experts=5,moe_active_experts=5)),
        ("moe_4_of_5", RoutingConfig(ffn_mode="moe",ffn_block_size=128,moe_experts=5,moe_active_experts=4)),
        ("moe_3_of_5", RoutingConfig(ffn_mode="moe",ffn_block_size=128,moe_experts=5,moe_active_experts=3)),
        ("moe_2_of_5", RoutingConfig(ffn_mode="moe",ffn_block_size=128,moe_experts=5,moe_active_experts=2)),
        ("combined_hybrid64_ffn75", RoutingConfig(attention_mode="hybrid",local_window=64,global_k=32,ffn_mode="block_sparse",ffn_block_size=128,ffn_active_fraction=.75,moe_experts=5,moe_active_experts=5)),
    ]
    rows=[dense]
    print(f"dense ppl={dense['ppl']:.4f} tok/s={dense['target_tokens_s']:.0f}",flush=True)
    for name,routing in variants:
        row=evaluate_variant(name,config,state,routing,tokens,labels,refs,batch_size,device); rows.append(row)
        print(f"{name}: ppl={row['ppl']:.4f} agree={row['top1_agreement_pct']:.2f}% attn={row['attention_selected_pct']:.1f}% ffn={row['ffn_active_pct']:.1f}% tok/s={row['target_tokens_s']:.0f}",flush=True)
    for row in rows:
        row["ppl_change_pct"]=100*(row["ppl"]/dense["ppl"]-1)
        row["throughput_change_pct"]=100*(row["target_tokens_s"]/dense["target_tokens_s"]-1)
    out={"checkpoint":str(CHECKPOINT.relative_to(BASE)),"examples":examples,"batch_size":batch_size,"config":config.to_dict(),"results":rows,
         "note":"Sparse attention prototype uses Python/advanced indexing; throughput is prototype runtime, not an optimized CUDA kernel estimate."}
    RESULT.parent.mkdir(exist_ok=True); RESULT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# Experimentos de arquitetura dimensional","",f"Checkpoint: `{CHECKPOINT.relative_to(BASE)}`; exemplos: {examples}.","","| Variante | PPL | Δ PPL | Top-1 vs denso | Atenção usada | FFN ativo | tok/s | Δ throughput |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['ppl']:.4f} | {r['ppl_change_pct']:+.2f}% | {r['top1_agreement_pct']:.2f}% | {r['attention_selected_pct']:.1f}% | {r['ffn_active_pct']:.1f}% | {r['target_tokens_s']:.0f} | {r['throughput_change_pct']:+.1f}% |")
    lines += ["","## Nota","","A seleção de atenção já reduz o número de K/V multiplicados, mas o protótipo usa seleção Python e `advanced indexing`; portanto o tempo medido não representa um kernel CUDA block-sparse otimizado. A fidelidade/PPL é a métrica principal para decidir se vale portar para `llama.cpp`."]
    REPORT.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"RESULT={RESULT}")

if __name__=="__main__": main()

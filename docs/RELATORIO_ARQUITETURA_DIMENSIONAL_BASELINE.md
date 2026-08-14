# Experimentos de arquitetura dimensional

Checkpoint: `checkpoints\portuguese_memory_transformer\original_final.pt`; exemplos: 96.

| Variante | PPL | Δ PPL | Top-1 vs denso | Atenção usada | FFN ativo | tok/s | Δ throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 4.7578 | +0.00% | 100.00% | 100.0% | 100.0% | 70794 | +0.0% |
| kv_dimensional_k32 | 53.2365 | +1018.92% | 5.34% | 6.9% | 100.0% | 16647 | -76.5% |
| hybrid_local32_k32 | 13.7486 | +188.97% | 37.34% | 28.2% | 100.0% | 13300 | -81.2% |
| hybrid_local64_k32 | 10.6643 | +124.14% | 46.91% | 47.2% | 100.0% | 10674 | -84.9% |
| hybrid_local128_k32 | 7.2306 | +51.97% | 68.32% | 76.5% | 100.0% | 7749 | -89.1% |
| ffn_block_75 | 5.8085 | +22.08% | 74.47% | 100.0% | 80.0% | 96934 | +36.9% |
| ffn_block_50 | 17.7649 | +273.38% | 30.53% | 100.0% | 50.0% | 124254 | +75.5% |
| ffn_block_25 | 50.9317 | +970.48% | 10.15% | 100.0% | 30.0% | 120988 | +70.9% |
| moe_4_of_5 | 5.6889 | +19.57% | 74.99% | 100.0% | 80.0% | 112322 | +58.7% |
| moe_3_of_5 | 9.5260 | +100.22% | 50.81% | 100.0% | 60.0% | 121556 | +71.7% |
| moe_2_of_5 | 24.8541 | +422.38% | 23.09% | 100.0% | 40.0% | 114085 | +61.2% |
| combined_hybrid64_ffn75 | 13.8530 | +191.16% | 36.97% | 47.2% | 80.0% | 10569 | -85.1% |

## Nota

A seleção de atenção já reduz o número de K/V multiplicados, mas o protótipo usa seleção Python e `advanced indexing`; portanto o tempo medido não representa um kernel CUDA block-sparse otimizado. A fidelidade/PPL é a métrica principal para decidir se vale portar para `llama.cpp`.

# Qwen3 8B — memória original vs Memory V3 Fast

- **Autor:** Paulo Augusto
- **Data:** 2026-08-13
- **Modelo:** Qwen3 8B Q4_K_M
- **Hardware:** Ryzen 5 5600X, RTX 3050 6 GB e 32 GB RAM

## Metodologia

- memória original: todos os fatos são reenviados no prompt, com contexto de 16.384 tokens;
- V3 Fast: fatos ficam no índice externo e somente top-3 são enviados, com contexto de 4.096 tokens;
- mesmas perguntas, fatos, modelo, quantização, seeds e temperatura 0;
- cinco campos privados exatos avaliados por pergunta;
- IDs internos do docstore não são enviados ao modelo em nenhum dos modos;
- a resposta é extraída apenas depois de um marcador, impedindo falso positivo por eco do prompt;
- a ordem dos modos alterna entre casos para reduzir viés térmico/cache.

## Cenário dentro do contexto

| Métrica | Original | V3 Fast |
|---|---:|---:|
| Casos totalmente corretos | 0/6 | 6/6 |
| Acerto de campos | 80.0% | 100.0% |
| Tokens médios de prompt | 14518 | 208 |
| Tempo médio total | 35.012 s | 5.846 s |
| Busca externa média | 0.0 ms | 0.2177 ms |
| Processamento do prompt | 625.6167 tok/s | 578.2333 tok/s |
| Geração | 4.1667 tok/s | 14.95 tok/s |
| VRAM pico média | 5817.0 MB | 4709.0 MB |

Ganhos medidos: **98.57% menos tokens de prompt**, **83.3% menos tempo total** e **19.05% menos VRAM de pico**.

No histórico completo, o modelo substituiu o código de calibração pelo nome da máquina em **6/6 casos**; os outros quatro campos foram recuperados corretamente. A V3 Fast preservou os cinco campos em todos os casos.

## Cenário sob pressão da janela

| Métrica | Original | V3 Fast |
|---|---:|---:|
| Processos concluídos | 0/3 | 3/3 |
| Casos totalmente corretos | 0/3 | 3/3 |
| Acerto de campos | 0.0% | 100.0% |
| Tokens médios de prompt | 25712 | 208 |
| Tempo médio | 3.5033 s | 5.77 s |

## Escala de 100 mil memórias

- construção do índice: 7.5002 s;
- RAM adicional observada: 38.797 MB;
- recuperação top-1: 100.0% em 50 consultas;
- busca média/p95: 0.2465 ms / 0.3649 ms;
- estimativa do histórico original: 7,996,000 tokens para uma janela de 16,384;
- respostas V3 Fast + LLM: 3/3 totalmente corretas.

## Interpretação

Os ganhos de latência e VRAM incluem a consequência operacional da V3 Fast poder usar uma janela de 4K, enquanto o histórico original precisa de 16K. O custo adicional da V3 Fast é a construção/armazenamento do índice e a busca registrada acima. Os fatos são sintéticos e determinísticos: o teste mede recuperação exata, escala e custo computacional, não compreensão semântica geral.

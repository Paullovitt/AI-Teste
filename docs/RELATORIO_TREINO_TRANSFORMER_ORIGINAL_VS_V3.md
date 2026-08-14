# Treino de Transformer original vs Memory V3 Fast integrada

- **Autor:** Paulo Augusto
- **Ano:** 2026
- **Dataset:** TucanoBR/wikipedia-PT (amostra, CC-BY-SA-3.0)
- **GPU:** NVIDIA GeForce RTX 3050
- **PyTorch:** 2.13.0+cu130

## Configuração controlada

- mesma inicialização dos parâmetros base, seed e ordem de batches;
- 3000 steps por modelo e 12 amostras por step;
- contexto causal de 256 bytes;
- loss somente após o prefixo de consulta de 64 bytes;
- V3 recupera memória de blocos anteriores; blocos futuros do mesmo artigo são rejeitados.

## Treinamento

| Métrica | Original | V3 integrada | Diferença V3 |
|---|---:|---:|---:|
| Parâmetros | 9,998,720 | 12,909,443 | +2,910,723 |
| Tempo de treino | 117.665 s | 158.41 s | 34.63% |
| Tokens-alvo/s | 59049.17 | 43861.0 | -25.72% |
| VRAM PyTorch pico | 468.313 MB | 590.615 MB | 26.12% |
| VRAM NVIDIA pico | 1600.0 MB | 1732.0 MB | 8.25% |

## Avaliação no conjunto de teste

| Variante | Loss | PPL por byte | Bits por byte |
|---|---:|---:|---:|
| Original | 1.499021 | 4.477302 | 2.16263 |
| V3 com memória correta | 1.496057 | 4.464054 | 2.158354 |
| V3 sem memória | 1.496839 | 4.467545 | 2.159482 |
| V3 com memória embaralhada | 1.496515 | 4.466097 | 2.159014 |


## Análise pareada completa

| Comparação do candidato | Mudança estimada de PPL | IC 95% |
|---|---:|---:|
| V3 correta vs Original | -0.2959% | [-0.5047, -0.0866] |
| V3 correta vs V3 desligada | -0.0782% | [-0.1234, -0.0329] |
| V3 correta vs V3 embaralhada | -0.0457% | [-0.0997, 0.0083] |

Foram avaliados 1360 exemplos. A comparação principal indica **ganho consistente neste conjunto de teste**. Memória correta contra embaralhada permanece inconclusiva quando o intervalo cruza zero.


## Interpretação

A PPL é calculada por byte UTF-8 e serve para comparar apenas estas execuções. A diferença entre memória correta, desligada e embaralhada mede se o modelo aprendeu a usar informação recuperada, enquanto o custo em VRAM e tokens/s mostra o preço real da adaptação. Um resultado isolado não demonstra generalização para modelos maiores ou outros datasets.

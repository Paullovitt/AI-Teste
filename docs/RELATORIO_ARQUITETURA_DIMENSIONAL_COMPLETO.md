# Experimentos de arquitetura dimensional no Transformer e no Qwen3 8B

Data: 2026-08-13

## Objetivo

Testar se a ideia de dimensões esparsas, postings e roteamento pode ser aplicada
não apenas como memória externa, mas também como mecanismo de seleção dentro do
Transformer. Os pesos do checkpoint base foram mantidos congelados em todos os
testes de arquitetura. O Qwen3 8B GGUF também não foi modificado.

## Segurança / Git

Os experimentos foram iniciados a partir do checkpoint Git `7e7a5de` na branch
`agent/dimensional-routing-experiments`. O clone do fonte do llama.cpp usado
para inspeção está fora do versionamento do projeto.

## 1. KV/atenção dimensional simples

A primeira versão mapeou n-gramas de bytes para postings de posições do KV.
Ela reduziu fortemente as chaves consultadas, mas perdeu qualidade demais:

- ~47% das chaves: PPL 10,66 contra 4,76 denso;
- ~76% das chaves: PPL 7,23;
- conclusão: dimensões lexicais por byte são fracas para substituir diretamente
  a geometria Q/K aprendida pelo Transformer.

## 2. Limite superior (oracle) da atenção esparsa

O oracle calcula QK denso apenas para descobrir quais chaves seriam ideais e,
portanto, não acelera. Ele mede quanto de sparsidade existe no modelo treinado.

| Chaves mantidas | Fração do QK causal | Mudança de PPL | Top-1 vs denso |
|---:|---:|---:|---:|
| top-64 | 43,7% | +7,09% | 85,89% |
| top-96 | 60,8% | +2,66% | 91,74% |
| top-128 | 74,9% | +1,12% | 94,95% |

Há sparsidade explorável, mas este pequeno modelo denso não tolera cortes
extremos de atenção sem perda.

## 3. Atenção híbrida local + blocos dimensionais

Foi implementado um roteador hierárquico que mantém uma janela local densa e
resume o KV antigo em blocos. A query escolhe blocos antigos por produto com o
centroide K e só então executa a atenção fina nos tokens selecionados.

A granularidade de 4 tokens por bloco foi a melhor entre as testadas.

| Configuração | Chaves finas | Dimensões usadas no roteador | Mudança de PPL | Top-1 |
|---|---:|---:|---:|---:|
| bloco 4, local 32, 16 blocos globais | 60,55% | 8/64 (12,5%) | +5,17% | 88,34% |
| bloco 4, local 64, 16 blocos globais | 74,61% | 8/64 (12,5%) | +2,40% | 92,04% |
| bloco 8, local 64, 8 blocos globais | 74,22% | 8/64 (12,5%) | +3,35% | 90,11% |

Usar apenas as 8 dimensões de maior magnitude de cada query não piorou o
roteamento; em alguns pontos ficou ligeiramente melhor que usar as 64 dimensões.
Isso reduz em aproximadamente 8x o custo do estágio de roteamento dimensional.

Estimativa de trabalho QK para o ponto bloco-4/local-32/d8:

- atenção fina: ~60,55% do QK causal;
- roteamento por centroides: ~3,13% equivalentes
  (`1 / 4 blocos * 8 / 64 dimensões`);
- total aproximado: ~63,7% do trabalho de scores QK denso;
- redução teórica de scores QK: ~36,3%.

Essa conta não inclui projeções QKV/out, normalizações ou overhead de gather.
O protótipo PyTorch é mais lento que o denso porque usa advanced indexing e
`einsum`; um ganho real exige kernel CUDA/ggml dedicado.

## 4. FFN block-sparse

O FFN 1280 foi dividido em blocos contíguos. Um roteador dimensional escolhe os
blocos a partir das dimensões ocultas ativas.

### Oracle FFN

| FFN mantida | Mudança de PPL | Top-1 vs denso |
|---:|---:|---:|
| 75% | +7,83% | 83,09% |
| 90% | +1,67% | 91,63% |
| 95% | +0,55% | 94,42% |

### Roteador aprendido por sequência

Um mapa linear hidden-dimensão -> bloco foi ajustado com o Transformer congelado.

- 90% ativa: +4,06% de PPL;
- 95% ativa: +1,44% de PPL.

### Roteador aprendido por token

O mapa por-token se aproximou mais do oracle:

- 90% ativa: +2,92% de PPL, 89,39% top-1;
- 95% ativa: +1,25% de PPL, 92,94% top-1.

O benchmark `predicted_mask` calcula o gate/up denso antes de aplicar a máscara,
logo mede fidelidade do roteador, não velocidade. Para economizar FLOPs de fato,
é necessário executar somente os blocos selecionados no kernel.

## 5. Pseudo-MoE dimensional

Os mesmos blocos FFN foram agrupados em 5 experts contíguos e roteados pelas
dimensões ocultas. O resultado foi negativo:

- 4/5 experts ativos (80% da FFN): +15,57% de PPL;
- 3/5 experts ativos (60%): +92,11% de PPL.

Conclusão: converter uma FFN densa já treinada em experts contíguos sem
fine-tuning específico é grosseiro demais. Essa linha não é recomendada agora.

## 6. Proxy no Qwen3 8B

O GGUF grande foi mantido intacto. Como o binário local do llama.cpp não expõe
uma API para selecionar linhas internas do KV, foi testado o equivalente de
roteamento de contexto antes da geração em 180 registros.

Dois alvos foram consultados.

| Modo | Campos corretos | Tokens médios do prompt | Tempo médio | VRAM pico média |
|---|---:|---:|---:|---:|
| histórico completo | 8/10 | 14.507 | 32,42 s | 5.522 MB |
| janela local 8 | 0/10 | 749 | 5,14 s | 4.345 MB |
| dimensional top-3 | **10/10** | **191** | **5,18 s** | **4.339,5 MB** |
| híbrido local 8 + top-3 | **10/10** | 835 | 6,05 s | 4.338 MB |

Dimensional top-3 contra histórico completo:

- -98,68% tokens de prompt;
- -84,04% tempo total;
- -21,41% VRAM pico média;
- 100% dos campos contra 80% do histórico completo.

A janela local isolada demonstra por que o mecanismo deve ser híbrido/seletivo:
recência não substitui recuperação de dependências antigas.

## 7. Pontos exatos para porte no llama.cpp 10416

Fonte inspecionado no commit `981184e49`, correspondente ao runtime local.

- `src/models/qwen3.cpp`: grafo Qwen3, chamadas `build_attn()` e `build_ffn()`;
- `src/llama-graph.cpp::build_attn_mha()`: QK, softmax e KQV / flash attention;
- `src/llama-graph.cpp::build_attn(llm_graph_input_attn_kv *)`: leitura do KV cache;
- `src/llama-graph.cpp::build_ffn()`: projeções up/gate/down SwiGLU.

Um simples mask no `kq_mask` preserva semântica mas não elimina o `ggml_mul_mat`
QK. Para ganho real, o porte precisa de gather de K/V selecionado antes de
`build_attn_mha()` ou de um op CUDA/ggml sparse próprio. Para a FFN, o ganho real
exige GEMM por blocos/experts sem materializar as linhas descartadas.

## Conclusão

A linha mais promissora neste momento é:

1. janela local densa;
2. KV antigo agrupado em blocos;
3. roteamento usando poucas dimensões fortes da query;
4. atenção fina somente nos blocos escolhidos;
5. opcionalmente, FFN block-sparse leve (90-95%) com roteador aprendido.

Não há evidência para cortar 50-80% da FFN de um modelo denso pronto sem
fine-tuning. Já no KV, o roteamento dimensional de baixa dimensão mostrou uma
relação fidelidade/custo mais interessante e combina diretamente com a Memory
V3 existente.

# AI-Teste — memória dimensional externa para LLM local

- **Autor:** Paulo Augusto
- **Licença:** MIT (2026)

Projeto experimental para testar uma memória persistente externa, estatística e esparsa, usada junto a um LLM pequeno executado localmente com `llama.cpp`.

A proposta principal é não manter todo o histórico dentro da janela de contexto do Transformer. Em vez disso, os fatos ficam fora do LLM e são recuperados antes de cada geração.

## Modelos e configuração

### Configuração local preparada

- Qwen3 8B (8,2 bilhões de parâmetros)
- quantização: Q4_K_M / GGUF oficial
- arquivo: `models/Qwen3-8B-Q4_K_M.gguf` (~5,03 GB)
- executor: `llama.cpp` b10416 com CUDA 12.4
- offload padrão: 24 camadas na GPU, configurável por `LLM_GPU_LAYERS`
- CPU: 6 threads, configurável por `LLM_CPU_THREADS`
- hardware validado: NVIDIA RTX 3050 6 GB, Ryzen 5 5600X e 32 GB de RAM

Essa configuração compara a mesma família Qwen em uma escala maior e mantém
folga de VRAM para o Windows, o KV cache e os buffers do `llama.cpp`.

### Modelo dos resultados históricos versionados

- Qwen3 1.7B
- quantização: Q4_K_M / GGUF
- executor: `llama.cpp`
- GPU usada nos testes: NVIDIA GTX 1660 SUPER 6 GB
- CPU: Intel Core i7-10700F
- RAM física: aproximadamente 15 GB

Os arquivos dos modelos **não são versionados no Git**. Nesta instalação, o
código procura `models/Qwen3-8B-Q4_K_M.gguf` ou usa o caminho definido em
`LLM_MODEL`.

## Ideia da memória

Cada memória é representada por termos/dimensões e relações direcionadas entre palavras.

```text
memória textual
   │
   ├─ termos → dimensões
   ├─ postings → quais memórias contêm cada termo
   ├─ frequência/recorrência
   └─ arestas A → B → contagem de ocorrência
```

Na versão final, os textos completos não ficam duplicados em objetos Python. Eles são colocados em um docstore binário, enquanto a busca usa arrays compactos de inteiros.

Fluxo de inferência:

```text
pergunta
   ↓
busca dimensional
   ↓
memórias mais relevantes
   ↓
prompt pequeno
   ↓
Qwen3 8B nesta instalação
   ↓
resposta
```

## Implementação recomendada

A interface estável é:

```python
from dimensional_memory_final import DimensionalMemoryFinal
```

Ela aponta atualmente para `UltraCompactDimensionalMemoryV3Fast`.

Exemplo mínimo:

```python
from dimensional_memory_final import DimensionalMemoryFinal

records = [
    {"id": "A1", "text": "A máquina Atlas usa fluido V7.", "recurrence": 3},
    {"id": "A2", "text": "A máquina Orion usa fluido A2.", "recurrence": 2},
]

memory = DimensionalMemoryFinal("memory.bin").fit(records)
print(memory.search("Qual fluido a máquina Atlas usa?", k=3))
print(memory.word_info("atlas", top=10))
```

## Principais resultados

### LLM puro

No teste inicial de geração de texto:

- geração: ~128 tokens/s
- processamento do prompt: ~308 tokens/s
- VRAM total observada no pico: ~2,86 GB

Os valores variam conforme processos já usando a GPU.

### Histórico completo vs memória dimensional — 150 memórias

| Métrica | Histórico completo | Memória dimensional |
|---|---:|---:|
| acerto de campos | 86,7% | **100%** |
| prompt médio | 34.376 caracteres | **1.068 caracteres** |
| tempo por consulta | 32,41 s | **2,77 s** |
| geração | 64,3 tok/s | **112,96 tok/s** |
| VRAM pico média | 4.344 MB | **2.983 MB** |
| busca externa | — | **27,37 ms** |

No histórico completo, uma consulta misturou informações de registros diferentes.

### Estresse — 250 memórias

O histórico completo gerou aproximadamente **20.529 tokens** e excedeu a janela configurada de **16.384 tokens**.

A memória dimensional continuou respondendo normalmente, recuperando somente os fatos relevantes.

### Escala

| Memórias | Implementação | Busca média | Acerto |
|---:|---|---:|---:|
| 10.000 | busca linear | ~1.355 ms | 100% |
| 100.000 | busca linear | ~14.992 ms | 100% |
| 100.000 | índice esparso inicial | ~12,13 ms | 100% |
| 100.000 | ultracompacta final, busca exata | **~0,19 ms** | **100%** |
| 100.000 | ultracompacta final, busca associativa | **~1,18 ms** | **100% top-1** |

A consulta de um nó propositalmente muito conectado no grafo (`nebula`) ficou em aproximadamente **23 ms**.

### RAM — 100 mil memórias

| Estágio | RAM adicional observada |
|---|---:|
| indexada inicial | ~668 MB |
| compacta | ~112 MB |
| ultracompacta V2 | ~85 MB |
| ultracompacta V3/Fast | **~38–42 MB** |

A redução foi obtida removendo strings, listas, vetores e arestas como objetos Python do caminho crítico e substituindo-os por arrays contínuos, IDs inteiros, blobs UTF-8 e `mmap`.

### Teste final com Qwen + 100 mil memórias

Foram consultados registros no início, meio e fim do conjunto de 100 mil memórias. Resultado observado:

- 3/3 respostas corretas
- busca externa antes do LLM: aproximadamente 0,38–0,46 ms
- geração: aproximadamente 117–130 tok/s
- geração completa: aproximadamente 2,4 s

## Estrutura do projeto

- `dimensional_memory.py` — primeira versão, simples e legível.
- `dimensional_memory_indexed.py` — primeiro índice invertido.
- `dimensional_memory_compact.py` — redução inicial de objetos Python.
- `dimensional_memory_ultracompact*.py` — evolução da compactação.
- `dimensional_memory_final.py` — interface recomendada.
- `chat_memoria_dimensional.py` — demonstração de chat single-turn com memória persistente externa.
- `benchmark_llm.py` — runner do `llama.cpp` e coleta opcional de métricas via `nvidia-smi`.
- `benchmark_*.py` / `teste_*.py` — benchmarks e experimentos reproduzíveis.
- `results/` — snapshots JSON dos testes executados.
- `docs/` — metodologia, arquitetura e relatórios históricos.
- `tests/` — testes unitários da memória e do runner local.
- `models/` — modelos GGUF locais ignorados pelo Git.
- `tools/llama.cpp/` — runtime CUDA local ignorado pelo Git.

### Arquivos do experimento neural

- `memory_transformer.py` — Transformer causal e adaptadores de cross-attention para a V3 Fast.
- `prepare_portuguese_memory_dataset.py` — prepara Wikipedia-PT sem vazamento entre os splits.
- `train_original_vs_v3_memory_transformer.py` — treina os dois modelos sob o mesmo controle.
- `evaluate_memory_checkpoints.py` — avalia todo o teste e calcula o intervalo pareado.

## Principais classes e funções

- `DimensionalMemoryFinal.fit(records)` — constrói o índice lexical, grafo de
  relações e docstore binário.
- `DimensionalMemoryFinal.search(query, k)` — recupera os registros mais
  relevantes sem enviar o histórico completo ao LLM.
- `DimensionalMemoryFinal.word_info(word, top)` — inspeciona frequência e
  relações direcionadas de uma dimensão.
- `benchmark_llm.run(prompt, ...)` — executa o GGUF pelo `llama-cli` e coleta
  latência, throughput e métricas NVIDIA.
- `DimensionalChat.ask(...)` — combina recuperação externa e geração single-turn.
- `ByteTransformer.forward(tokens, memory_tokens)` — executa o decoder causal com memória V3 opcional.
- `paired_loss_analysis(reference, candidate)` — compara NLL/PPL por exemplo e calcula o IC 95%.

## Instalação

Requisitos:

- Windows 10/11 x64;
- Python 3.10 ou superior;
- driver NVIDIA compatível com CUDA 12.4 para aceleração por GPU;
- cerca de 7 GB livres para runtime e modelo.

Crie o ambiente e instale a dependência Python:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

O runner procura o `llama.cpp` nesta ordem: `LLAMA_CLI`,
`tools\llama.cpp\llama-cli.exe`, `PATH` e instalação WinGet. Para uma instalação
global alternativa:

```powershell
winget install llama.cpp
```

O Qwen3 8B Q4_K_M oficial pode ser baixado diretamente:

```powershell
New-Item -ItemType Directory -Force models
curl.exe -L -o models\Qwen3-8B-Q4_K_M.gguf "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf?download=true"
```

Checksum esperado do GGUF:

```text
SHA256 d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785
```

Configurações opcionais:

| Variável | Padrão | Função |
|---|---:|---|
| `LLM_MODEL` | `models\Qwen3-8B-Q4_K_M.gguf` | caminho para outro GGUF |
| `LLAMA_CLI` | runtime local | caminho para outro `llama-cli.exe` |
| `LLM_GPU_LAYERS` | `24` | camadas descarregadas na GPU; use menos se faltar VRAM |
| `LLM_CPU_THREADS` | `6` | threads usadas na inferência |

Exemplo de sobrescrita temporária:

```text
set LLM_GPU_LAYERS=20
set LLM_MODEL=D:\modelos\outro-modelo.gguf
```

## Como reproduzir

Teste da memória final sem LLM:

```powershell
.\.venv\Scripts\python.exe benchmark_v3fast_100k.py
```

Teste final com 100 mil memórias + LLM:

```powershell
.\.venv\Scripts\python.exe teste_final_ultracompact_llm.py
```

Chat persistente:

```powershell
.\.venv\Scripts\python.exe chat_memoria_dimensional.py
```

No Windows também é possível abrir `TESTAR_MODELO.bat`,
`CHAT_MEMORIA_DIMENSIONAL.bat` ou `RUN_FINAL_100K.bat`.

## Testes automatizados

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Os testes cobrem recuperação exata, consulta sem resultado, relações entre
dimensões, limite de recorrência, validação de configuração e montagem do
comando do `llama.cpp`. O benchmark com o modelo real é executado separadamente
porque mede também GPU, VRAM e throughput.

## Comparativo pesado — memória original vs V3 Fast

```powershell
.\.venv\Scripts\python.exe benchmark_original_vs_v3fast_qwen3_8b.py
```

O benchmark usa o mesmo Qwen3 8B e os mesmos fatos/perguntas em dois modos:
histórico completo no prompt e recuperação top-3 pela `DimensionalMemoryFinal`.
Na execução validada nesta máquina, o cenário de 180 memórias apresentou:

| Métrica | Histórico original | Memory V3 Fast |
|---|---:|---:|
| Casos totalmente corretos | 0/6 | **6/6** |
| Acerto dos cinco campos | 80% | **100%** |
| Tokens médios do prompt | 14.518 | **208** |
| Tempo médio total | 35,01 s | **5,85 s** |
| VRAM pico média | 5.817 MB | **4.709 MB** |

A redução medida foi de 98,57% nos tokens, 83,30% no tempo e 19,05% na
VRAM. Com 320 memórias, o histórico de 25.712 tokens excedeu a janela 16K em
3/3 casos; a V3 Fast respondeu corretamente nos 3/3. Em 100 mil memórias, a
busca top-1 acertou 50/50 consultas em média de 0,2465 ms e o LLM acertou 3/3.

O relatório completo está em
[`docs/RELATORIO_QWEN3_8B_ORIGINAL_VS_V3_FAST.md`](docs/RELATORIO_QWEN3_8B_ORIGINAL_VS_V3_FAST.md),
e os dados brutos em
[`results/benchmark_original_vs_v3fast_qwen3_8b_latest.json`](results/benchmark_original_vs_v3fast_qwen3_8b_latest.json).

Mais detalhes em [`docs/REPRODUCAO.md`](docs/REPRODUCAO.md).

## Treino do Transformer — original vs V3 Fast integrada

Este experimento treina do zero dois Transformers byte-level sobre uma amostra real em português do [`TucanoBR/wikipedia-PT`](https://huggingface.co/datasets/TucanoBR/wikipedia-PT), licenciada em CC-BY-SA-3.0. O modelo original e a variante V3 usam a mesma inicialização-base, seed, ordem de lotes, targets e 3.000 passos. A V3 indexa todo o passado de cada artigo, rejeita blocos futuros e injeta os dois trechos recuperados por cross-attention em três camadas.

O original tem 9.998.720 parâmetros e a variante integrada tem 12.909.443. Essa escala permite treino real na RTX 3050 de 6 GB. O Qwen3 8B instalado continua destinado à inferência, pois o treinamento integral de 8B não cabe nessa GPU.

Resultado final nos 1.360 exemplos de teste:

| Métrica | Original | V3 integrada | Diferença V3 |
|---|---:|---:|---:|
| PPL por byte | 4,477302 | **4,464054** | **-0,2959%** |
| Tempo de treino | 117,665 s | 158,410 s | +34,63% |
| Tokens-alvo/s | 59.049 | 43.861 | -25,72% |
| VRAM PyTorch pico | 468,313 MB | 590,615 MB | +26,12% |
| VRAM NVIDIA pico | 1.600 MB | 1.732 MB | +8,25% |

O IC 95% pareado da mudança total de PPL foi de -0,5047% a -0,0866%. Dentro do próprio modelo adaptado, memória correta melhorou a PPL em apenas 0,0782% contra memória desligada. Contra memória embaralhada, o intervalo cruzou zero. Portanto, houve ganho pequeno neste ensaio, mas ainda não há evidência forte de que a relevância da recuperação seja a causa principal; o custo de velocidade e VRAM é claro.

Instalação e reprodução:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe prepare_portuguese_memory_dataset.py --target-mb 8 --retrieval-scope document
.\.venv\Scripts\python.exe train_original_vs_v3_memory_transformer.py --steps 3000 --batch-size 12 --eval-batch-size 16 --eval-batches 30 --eval-interval 500 --warmup-steps 200
.\.venv\Scripts\python.exe evaluate_memory_checkpoints.py
```

O relatório está em [`docs/RELATORIO_TREINO_TRANSFORMER_ORIGINAL_VS_V3.md`](docs/RELATORIO_TREINO_TRANSFORMER_ORIGINAL_VS_V3.md) e os dados brutos em [`results/treino_transformer_original_vs_v3_latest.json`](results/treino_transformer_original_vs_v3_latest.json).

## Arquitetura dimensional dentro do Transformer

Foi adicionada uma bancada experimental que aplica a ideia dimensional também
à computação interna do Transformer, mantendo os pesos base congelados:

- KV/atenção por postings de dimensões;
- atenção híbrida local + blocos antigos selecionados;
- roteador KV usando apenas as dimensões mais fortes da query;
- FFN block-sparse com roteador heurístico e aprendido;
- pseudo-MoE dimensional;
- seletores oracle para medir o limite superior de sparsidade.

Melhor ponto de KV no checkpoint instrumentável: ~74,6% das chaves finas e
apenas 8/64 dimensões no roteador, com +2,40% de PPL. Um ponto mais agressivo
usa ~60,6% das chaves e apresenta +5,17% de PPL. O roteador por-token da FFN
ficou em +2,92% de PPL com 90% dos blocos e +1,25% com 95%.

No proxy com o Qwen3 8B e 180 registros, o dimensional top-3 acertou 10/10
campos, contra 8/10 do histórico completo, reduzindo o prompt de 14.507 para
191 tokens e o tempo médio de 32,42 s para 5,18 s. Esse teste valida a seleção
de contexto no modelo grande; o kernel KV interno do GGUF ainda não foi
substituído.

Reprodução rápida:

```powershell
.\RUN_ARQUITETURA_DIMENSIONAL.bat
.\RUN_QWEN8B_ROUTING.bat
```

Relatório completo:
[`docs/RELATORIO_ARQUITETURA_DIMENSIONAL_COMPLETO.md`](docs/RELATORIO_ARQUITETURA_DIMENSIONAL_COMPLETO.md).

## Limitações importantes

Os benchmarks de 10 mil e 100 mil memórias usam **dados sintéticos determinísticos**, com códigos e identificadores controlados. Isso é útil para medir escala, RAM, latência e capacidade de recuperar fatos sem ambiguidade, mas não deve ser interpretado como prova de desempenho semântico geral em conversas humanas.

A memória atual é lexical/estatística; ela não usa embeddings neurais. Consultas semanticamente equivalentes que não compartilham termos suficientes ainda podem exigir outras formas de indexação ou normalização.

A implementação de chat reconstrói o índice quando uma nova memória é persistida. Para ingestão contínua em milhões de registros, a próxima etapa é persistir o índice completo e suportar atualizações incrementais.

O treino Wikipedia-PT usa somente uma amostra de 8,1 MiB, tokenizer por bytes e uma seed. O pequeno ganho deve ser repetido com mais seeds, datasets e tarefas de dependência longa antes de qualquer conclusão geral.

## Arquivos grandes

Modelos GGUF, docstores `.bin`, blobs de termos e datasets JSONL regeneráveis são ignorados pelo Git. Eles são produzidos localmente pelos próprios benchmarks.

## Estado atual

A versão recomendada para os experimentos é `DimensionalMemoryFinal`, baseada
na implementação V3 Fast ultracompacta. Esta instalação está configurada para
o Qwen3 8B Q4_K_M, enquanto os relatórios históricos permanecem identificados
como resultados do Qwen3 1.7B.

## Licença

MIT. Consulte [`LICENSE`](LICENSE). Copyright © 2026 Paulo Augusto.

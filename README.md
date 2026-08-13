# AI-Teste — memória dimensional externa para LLM local

Projeto experimental para testar uma memória persistente externa, estatística e esparsa, usada junto a um LLM pequeno executado localmente com `llama.cpp`.

A proposta principal é não manter todo o histórico dentro da janela de contexto do Transformer. Em vez disso, os fatos ficam fora do LLM e são recuperados antes de cada geração.

## Modelo usado nos testes

- Qwen3 1.7B
- quantização: Q4_K_M / GGUF
- executor: `llama.cpp`
- GPU usada nos testes: NVIDIA GTX 1660 SUPER 6 GB
- CPU: Intel Core i7-10700F
- RAM física: aproximadamente 15 GB

O arquivo do modelo **não está neste repositório**. O código procura por `Qwen3-1.7B-Q4_K_M.gguf` na raiz do projeto ou pelo caminho definido em `LLM_MODEL`.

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
Qwen3 1.7B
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

## Instalação

Python 3.10+:

```bash
pip install -r requirements.txt
```

Também é necessário instalar `llama.cpp` e disponibilizar `llama-cli` no `PATH`, ou definir:

```text
LLAMA_CLI=C:\caminho\para\llama-cli.exe
```

Para o modelo:

```text
LLM_MODEL=C:\caminho\para\Qwen3-1.7B-Q4_K_M.gguf
```

Se `LLM_MODEL` não for definido, `benchmark_llm.py` procura `Qwen3-1.7B-Q4_K_M.gguf` na raiz do projeto.

## Como reproduzir

Teste da memória final sem LLM:

```bash
python benchmark_v3fast_100k.py
```

Teste final com 100 mil memórias + LLM:

```bash
python teste_final_ultracompact_llm.py
```

Chat persistente:

```bash
python chat_memoria_dimensional.py
```

Mais detalhes em [`docs/REPRODUCAO.md`](docs/REPRODUCAO.md).

## Limitações importantes

Os benchmarks de 10 mil e 100 mil memórias usam **dados sintéticos determinísticos**, com códigos e identificadores controlados. Isso é útil para medir escala, RAM, latência e capacidade de recuperar fatos sem ambiguidade, mas não deve ser interpretado como prova de desempenho semântico geral em conversas humanas.

A memória atual é lexical/estatística; ela não usa embeddings neurais. Consultas semanticamente equivalentes que não compartilham termos suficientes ainda podem exigir outras formas de indexação ou normalização.

A implementação de chat reconstrói o índice quando uma nova memória é persistida. Para ingestão contínua em milhões de registros, a próxima etapa é persistir o índice completo e suportar atualizações incrementais.

## Arquivos grandes

Modelos GGUF, docstores `.bin`, blobs de termos e datasets JSONL regeneráveis são ignorados pelo Git. Eles são produzidos localmente pelos próprios benchmarks.

## Estado atual

A versão recomendada para os experimentos é `DimensionalMemoryFinal`, baseada na implementação V3 Fast ultracompacta.

# AI-Teste — memória dimensional externa para LLM local

> **Status: protótipo experimental.** Este projeto ainda não é uma implementação de produção. Os benchmarks servem para validar arquitetura, consumo de recursos, latência e recuperação controlada. Os resultados atuais usam principalmente dados sintéticos determinísticos e não devem ser interpretados como prova de desempenho semântico geral em conversas reais.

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

Na versão atual, os textos completos não ficam duplicados em objetos Python. Eles são colocados em um docstore binário, enquanto a busca usa arrays compactos de inteiros.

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

A interface experimental usada nos benchmarks mais recentes é:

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

## Escala medida

### 100 mil memórias — V3 Fast

Benchmark mais recente:

- memórias: **100.000**
- dimensões: **203.773**
- relações direcionadas: **407.517**
- construção do índice: **9,078 s**
- RAM adicional observada: **39,6 MB**
- busca exata média: **0,1954 ms**
- busca associativa média: **1,3474 ms**
- acerto exato: **100%**
- acerto associativo top-1: **100%**
- consulta ao nó muito conectado `nebula`: **24,44 ms** em média

### 1 milhão de memórias — V3 Fast

O protótipo também foi testado com **1.000.000 de memórias** na mesma máquina.

| Métrica | Resultado medido |
|---|---:|
| memórias | **1.000.000** |
| dimensões | **1.003.773** |
| relações direcionadas | **3.807.517** |
| construção do índice | **94,049 s** |
| RAM adicional | **297 MB** |
| armazenamento do docstore + termos | **219,3 MB** |
| busca exata média | **0,2774 ms** |
| busca exata p95 | **0,3405 ms** |
| busca associativa média | **91,72 ms** |
| busca associativa p95 | **94,64 ms** |
| acerto exato | **100%** |
| acerto associativo top-1 | **100%** |
| consulta ao nó `nebula` | **237,11 ms** em média |

O resultado mostra duas características diferentes:

1. A busca por identificadores/termos muito discriminativos continuou sub-milisegundo mesmo com 1 milhão de memórias.
2. A busca associativa e nós muito conectados ficaram significativamente mais caros. Esse é o principal gargalo identificado antes de tentar escalas muito maiores.

### Teste completo: 1 milhão de memórias + Qwen3 1.7B

Também foi executado o fluxo completo:

```text
1.000.000 memórias
        ↓
busca dimensional
        ↓
memória recuperada
        ↓
Qwen3 1.7B
        ↓
resposta
```

A consulta foi feita sobre um registro no final do conjunto (`R1000000`).

Resultado:

- recuperação externa: **0,4812 ms**
- registro correto recuperado em top-1
- código esperado: `ZX-104729`
- intervalo esperado: `495 horas`
- fluido esperado: `FluxPro-O60`
- resposta do Qwen: **3/3 campos corretos**
- geração: **110,4 tok/s**
- processamento do prompt: **431,1 tok/s**
- tempo total da geração: **2,644 s**

O valor bruto de VRAM nesse teste foi influenciado por outros processos que já estavam usando a GPU, portanto não é usado como comparação direta com os benchmarks anteriores.

## Equivalência aproximada em tokens

Os 1 milhão de registros sintéticos usados nesse teste somam aproximadamente **212 milhões de caracteres**.

Usando uma aproximação de 3 a 4 caracteres por token para esse tipo de texto, isso representa aproximadamente:

- **53 milhões de tokens** usando 4 caracteres/token;
- **71 milhões de tokens** usando 3 caracteres/token.

Essa conversão é apenas uma estimativa de volume textual, não uma tokenização exata pelo tokenizer do Qwen.

## Projeção experimental para 1 bilhão de tokens

**1 bilhão de tokens ainda não foi testado.** Os números abaixo são apenas uma extrapolação linear do benchmark de 1 milhão de memórias e devem ser tratados como hipótese para orientar o próximo experimento.

Para esse mesmo formato de registros, 1 bilhão de tokens corresponderia aproximadamente a **14,2 a 18,9 milhões de memórias**.

Se armazenamento, RAM e tempo de construção crescessem de forma aproximadamente linear, a ordem de grandeza projetada seria:

| Recurso | Projeção aproximada |
|---|---:|
| memórias | 14,2–18,9 milhões |
| armazenamento | ~3,1–4,1 GB |
| RAM adicional | ~4,2–5,6 GB |
| construção inicial | ~22–30 minutos |

Essa projeção **não significa que a implementação atual já suporta 1 bilhão de tokens com a mesma latência**. O benchmark de 1 milhão revelou que a busca associativa cresce muito mais rápido que a busca exata.

Antes de testar a escala de 1 bilhão, as próximas otimizações previstas são:

- particionamento/sharding do índice;
- redução antecipada do conjunto de candidatos;
- tratamento especial para termos/nós extremamente frequentes;
- persistência incremental do índice;
- benchmark intermediário em 10 milhões de memórias;
- medição de p50/p95/p99 em consultas reais e sintéticas.

## Evolução de RAM — 100 mil memórias

| Estágio | RAM adicional observada |
|---|---:|
| indexada inicial | ~668 MB |
| compacta | ~112 MB |
| ultracompacta V2 | ~85 MB |
| ultracompacta V3/Fast | **~38–42 MB** |

A redução foi obtida removendo strings, listas, vetores e arestas como objetos Python do caminho crítico e substituindo-os por arrays contínuos, IDs inteiros, blobs UTF-8 e `mmap`.

## Estrutura do projeto

- `dimensional_memory.py` — primeira versão, simples e legível.
- `dimensional_memory_indexed.py` — primeiro índice invertido.
- `dimensional_memory_compact.py` — redução inicial de objetos Python.
- `dimensional_memory_ultracompact*.py` — evolução da compactação.
- `dimensional_memory_final.py` — interface experimental recomendada.
- `chat_memoria_dimensional.py` — demonstração de chat single-turn com memória persistente externa.
- `benchmark_llm.py` — runner do `llama.cpp` e coleta opcional de métricas via `nvidia-smi`.
- `benchmark_v3fast_100k.py` — benchmark de 100 mil memórias.
- `benchmark_v3fast_scale.py` — benchmark parametrizável usado no teste de 1 milhão.
- `teste_1m_llm.py` — teste completo com 1 milhão de memórias + Qwen.
- `benchmark_*.py` / `teste_*.py` — demais benchmarks e experimentos reproduzíveis.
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

Teste de 100 mil memórias:

```bash
python benchmark_v3fast_100k.py
```

Teste de 1 milhão de memórias:

```bash
python benchmark_v3fast_scale.py 1000000
```

Teste completo de 1 milhão de memórias + Qwen:

```bash
python teste_1m_llm.py
```

Teste final anterior com 100 mil memórias + LLM:

```bash
python teste_final_ultracompact_llm.py
```

Chat persistente:

```bash
python chat_memoria_dimensional.py
```

Mais detalhes em [`docs/REPRODUCAO.md`](docs/REPRODUCAO.md).

## Limitações importantes

Este projeto é um **protótipo de pesquisa/engenharia**. Ainda não há garantias de estabilidade, compatibilidade, persistência segura, recuperação semântica geral ou desempenho em escala de produção.

Os benchmarks usam **dados sintéticos determinísticos**, com códigos e identificadores controlados. Isso é útil para medir escala, RAM, latência e capacidade de recuperar fatos sem ambiguidade, mas não deve ser interpretado como prova de desempenho semântico geral em conversas humanas.

A memória atual é majoritariamente lexical/estatística; ela não usa embeddings neurais como mecanismo principal. Consultas semanticamente equivalentes que não compartilham termos suficientes ainda podem exigir outras formas de indexação ou normalização.

A implementação de chat ainda pode reconstruir estruturas quando novas memórias são persistidas. Para ingestão contínua em milhões de registros, persistência incremental e atualização eficiente do índice continuam sendo etapas importantes.

Os resultados de 1 milhão de memórias são **medidos**. Os números relativos a 1 bilhão de tokens são **projeções**, não resultados experimentais.

## Arquivos grandes

Modelos GGUF, docstores `.bin`, blobs de termos e datasets JSONL regeneráveis são ignorados pelo Git. Eles são produzidos localmente pelos próprios benchmarks.

## Estado atual

A versão utilizada nos experimentos recentes é `DimensionalMemoryFinal`, baseada na implementação V3 Fast ultracompacta.

O foco atual do protótipo é aumentar a escala sem transformar toda a memória externa em contexto do Transformer e, ao mesmo tempo, reduzir o custo da busca associativa em conjuntos muito grandes.

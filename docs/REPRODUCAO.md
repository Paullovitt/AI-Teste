# Reprodução dos testes

## Requisitos

- Python 3.10 ou superior;
- ambiente `.venv` criado e dependências de `requirements.txt` instaladas;
- `llama.cpp` em `tools\llama.cpp` ou `llama-cli` disponível globalmente;
- Qwen3 8B Q4_K_M em `models\` ou outro modelo definido em `LLM_MODEL`.

O projeto foi desenvolvido no Windows, mas os módulos de memória usam apenas Python padrão, exceto `psutil` nos benchmarks de RAM.

## Configuração do llama.cpp

Opção 1: use a instalação autocontida em
`tools\llama.cpp\llama-cli.exe` (prioridade padrão).

Opção 2: coloque `llama-cli` no `PATH`.

Opção 3: defina a variável de ambiente:

```text
LLAMA_CLI=C:\caminho\para\llama-cli.exe
```

## Configuração do modelo

O modelo não é versionado no Git.

Coloque o arquivo oficial na pasta `models` como:

```text
models\Qwen3-8B-Q4_K_M.gguf
```

ou defina:

```text
LLM_MODEL=C:\caminho\para\modelo.gguf
```

O padrão local descarrega 24 camadas na RTX 3050 6 GB e usa 6 threads de CPU.
Esses valores podem ser alterados com `LLM_GPU_LAYERS` e `LLM_CPU_THREADS`.

## Teste de geração do LLM

```powershell
.\.venv\Scripts\python.exe benchmark_llm.py
```

O script coleta métricas de GPU via `nvidia-smi` quando disponível.

## Comparativo pequeno de memória

```bash
python test_memoria.py
```

Este teste usa a implementação inicial para mostrar o conceito de recuperação vetorial/relacional.

## Substituição da memória persistente do chat

```bash
python teste_substituicao_memoria.py
```

Este teste cria fatos fictícios, destrói/recria o objeto de chat e compara o mesmo modelo com e sem a memória persistente externa.

## Histórico completo vs dimensional

Cenário de 150 memórias, ainda dentro de uma janela maior:

```bash
python benchmark_memoria_pesado_150.py
```

Cenário de estresse de 250 memórias com contexto 16K:

```bash
python benchmark_memoria_pesado_16k.py
```

## Escala 10 mil

```bash
python benchmark_escala_memoria.py 10000
```

## Escala 100 mil — implementações antigas

Busca linear:

```bash
python benchmark_escala_100k.py
```

Primeiro índice:

```bash
python benchmark_indexado_100k.py
```

Comparativo de RAM da implementação indexada:

```bash
python benchmark_ram_current_100k.py
```

## Versão final — 100 mil

Benchmark principal da V3 Fast:

```bash
python benchmark_v3fast_100k.py
```

Esse benchmark gera localmente os 100 mil registros sintéticos e um docstore binário, ambos regeneráveis. Os arquivos `.bin` são ignorados pelo Git.

## Teste final com o Qwen

```powershell
.\.venv\Scripts\python.exe teste_final_ultracompact_llm.py
```

Ele constrói a memória de 100 mil registros e consulta três posições diferentes usando o LLM.

## Comparativo pesado — original vs V3 Fast

```powershell
.\.venv\Scripts\python.exe benchmark_original_vs_v3fast_qwen3_8b.py
```

O teste executa 180 memórias dentro da janela, 320 memórias sob pressão do
contexto e uma validação de recuperação/LLM em 100 mil memórias. A execução
leva vários minutos porque o modo original recarrega e reprocessa todo o
histórico para cada pergunta. Resultados detalhados são gravados em
`results/benchmark_original_vs_v3fast_qwen3_8b_latest.json` e
`docs/RELATORIO_QWEN3_8B_ORIGINAL_VS_V3_FAST.md`.

## Chat interativo

```powershell
.\.venv\Scripts\python.exe chat_memoria_dimensional.py
```

A memória persistente fica em `memoria_chat_dimensional.json`. O índice binário correspondente é reconstruído localmente e não é versionado.

## Resultados

Snapshots das execuções feitas durante o desenvolvimento estão em `results/`. Os relatórios textuais históricos estão em `docs/historico/`.

## Observação sobre tempos

Benchmarks de GPU, VRAM e throughput variam com temperatura, drivers, versão do `llama.cpp`, processos em segundo plano e estado da GPU. Para comparações sérias, execute várias repetições no mesmo ambiente e reporte distribuição, não apenas um único valor.

# Treino controlado do Transformer com Memory V3 Fast

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe prepare_portuguese_memory_dataset.py --target-mb 8 --retrieval-scope document
.\.venv\Scripts\python.exe train_original_vs_v3_memory_transformer.py --steps 3000 --batch-size 12 --eval-batch-size 16 --eval-batches 30 --eval-interval 500 --warmup-steps 200
.\.venv\Scripts\python.exe evaluate_memory_checkpoints.py
```

A preparação separa artigos por hash e permite recuperar somente blocos passados do mesmo documento. O dataset bruto e os checkpoints ficam em diretórios ignorados pelo Git; JSON e relatório conservam configuração, hash, curvas e medições.

## Experimentos de arquitetura dimensional

```powershell
.\.venv\Scripts\python.exe benchmark_dimensional_oracle.py
.\.venv\Scripts\python.exe benchmark_kv_router_dimensions.py
.\.venv\Scripts\python.exe train_ffn_dimensional_router.py
.\.venv\Scripts\python.exe benchmark_ffn_learned_router.py
.\.venv\Scripts\python.exe train_ffn_token_router.py
.\.venv\Scripts\python.exe benchmark_ffn_token_router.py
.\.venv\Scripts\python.exe benchmark_moe_learned_router.py
```

O teste no Qwen3 8B é mais demorado:

```powershell
.\.venv\Scripts\python.exe benchmark_qwen8b_context_routing.py
```

Os checkpoints dos pequenos roteadores são regeneráveis e permanecem ignorados pelo Git.

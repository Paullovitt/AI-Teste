# Reprodução dos testes

## Requisitos

- Python 3.10 ou superior;
- `pip install -r requirements.txt`;
- `llama.cpp` com `llama-cli` disponível;
- modelo GGUF compatível para os testes que usam LLM.

O projeto foi desenvolvido no Windows, mas os módulos de memória usam apenas Python padrão, exceto `psutil` nos benchmarks de RAM.

## Configuração do llama.cpp

Opção 1: coloque `llama-cli` no `PATH`.

Opção 2: defina a variável de ambiente:

```text
LLAMA_CLI=C:\caminho\para\llama-cli.exe
```

## Configuração do modelo

O modelo não é versionado no Git.

Coloque o arquivo na raiz como:

```text
Qwen3-1.7B-Q4_K_M.gguf
```

ou defina:

```text
LLM_MODEL=C:\caminho\para\modelo.gguf
```

## Teste de geração do LLM

```bash
python benchmark_llm.py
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

```bash
python teste_final_ultracompact_llm.py
```

Ele constrói a memória de 100 mil registros e consulta três posições diferentes usando o LLM.

## Chat interativo

```bash
python chat_memoria_dimensional.py
```

A memória persistente fica em `memoria_chat_dimensional.json`. O índice binário correspondente é reconstruído localmente e não é versionado.

## Resultados

Snapshots das execuções feitas durante o desenvolvimento estão em `results/`. Os relatórios textuais históricos estão em `docs/historico/`.

## Observação sobre tempos

Benchmarks de GPU, VRAM e throughput variam com temperatura, drivers, versão do `llama.cpp`, processos em segundo plano e estado da GPU. Para comparações sérias, execute várias repetições no mesmo ambiente e reporte distribuição, não apenas um único valor.

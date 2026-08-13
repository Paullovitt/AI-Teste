# Changelog experimental

## Configuração Qwen3 8B — 2026-08-13

- modelo padrão alterado para Qwen3 8B Q4_K_M em `models/`;
- runtime local `llama.cpp` CUDA detectado automaticamente em `tools/`;
- offload de GPU e threads de CPU tornados configuráveis;
- scripts Windows atualizados para priorizar o ambiente `.venv`;
- testes unitários adicionados para memória e configuração do runner;
- documentação de instalação, execução e licença MIT adicionada.

## V3 Fast / publicação atual

- vocabulário textual movido para blob UTF-8 mapeado com `mmap`;
- postings armazenados em arrays contínuos de IDs;
- docstore binário para textos completos;
- arestas direcionadas compactadas em chaves de 64 bits;
- seleção de vizinhos do grafo antes da decodificação das strings;
- interface estável `DimensionalMemoryFinal`;
- chat atualizado para usar a implementação final;
- runner do `llama.cpp` tornado portátil via `LLAMA_CLI` e `LLM_MODEL`;
- documentação consolidada e dados grandes removidos do versionamento.

## V2 / ultracompacta

- redução de cópias lógicas dos textos e vetores;
- arrays compactos para frequências, recorrências e postings;
- RAM de 100 mil memórias reduzida para a faixa de ~85 MB.

## Compacta

- textos movidos para docstore;
- remoção de vetores TF-IDF completos por documento no caminho crítico;
- RAM de 100 mil memórias reduzida para ~112 MB.

## Indexada

- índice invertido termo → documentos;
- busca de 100 mil memórias reduzida de ~15 s para ~12 ms.

## Baseline

- representação simples em Python com TF-IDF esparso;
- relações direcionadas A → B com recorrência;
- busca linear;
- primeira integração com Qwen3 1.7B via `llama.cpp`.

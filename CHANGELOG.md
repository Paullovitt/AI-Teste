# Changelog experimental

## Roteamento dimensional interno — 2026-08-13

- branch experimental isolada com checkpoint Git anterior às mudanças;
- KV dimensional e atenção híbrida local + blocos antigos;
- roteador KV reduzido para 8/64 dimensões por head;
- seletores oracle para medir o limite de sparsidade;
- FFN block-sparse e roteadores aprendidos por sequência e por token;
- pseudo-MoE testado e registrado como resultado negativo nesta configuração;
- proxy Qwen3 8B comparando histórico, recência, dimensional e híbrido;
- pontos de integração no llama.cpp build 10416 documentados;
- 25 testes automatizados passando.


## Transformer original vs V3 integrada — 2026-08-13

- pipeline reproduzível sobre uma amostra real do Wikipedia-PT;
- controle de vazamento por artigo e rejeição de memórias futuras;
- Transformer causal byte-level e adaptadores V3 por cross-attention;
- comparação de 3.000 passos com PPL, tempo, VRAM e throughput;
- avaliação pareada nos 1.360 exemplos e ablações de memória;
- correção para buscas sem resultado não injetarem embeddings artificiais;
- requisitos CUDA, testes e relatório experimental adicionados.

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

# Benchmarks

## Ambiente medido

Os números abaixo foram coletados no mesmo computador usado durante o desenvolvimento:

- NVIDIA GTX 1660 SUPER 6 GB;
- Intel Core i7-10700F;
- aproximadamente 15 GB de RAM;
- Windows;
- Python 3.10;
- `llama.cpp` com backend Vulkan;
- Qwen3 1.7B Q4_K_M.

Os processos em segundo plano podem alterar VRAM, potência e throughput entre execuções.

## 1. Geração do modelo

Teste de geração técnica em português:

- geração: aproximadamente 128 tok/s;
- processamento do prompt: aproximadamente 308 tok/s;
- VRAM total observada no pico: aproximadamente 2,86 GB.

## 2. Histórico completo vs memória externa

### 150 registros

Foram criados fatos sintéticos com identificadores, códigos, intervalos e fluidos. As mesmas perguntas foram feitas em duas condições:

1. todo o histórico incluído no prompt;
2. histórico fora do LLM e recuperação dimensional antes da geração.

| Métrica | Histórico completo | Dimensional |
|---|---:|---:|
| casos totalmente corretos | 4/5 | 5/5 |
| campos corretos | 86,7% | 100% |
| prompt médio | 34.376 chars | 1.068 chars |
| tempo médio | 32,412 s | 2,765 s |
| geração | 64,3 tok/s | 112,96 tok/s |
| VRAM pico média | 4.344 MB | 2.983 MB |
| recuperação | — | 27,37 ms |

O histórico completo misturou dados em um dos casos.

### 250 registros / janela 16K

O prompt completo chegou a aproximadamente 20.529 tokens e foi rejeitado por exceder a janela de 16.384 tokens.

A versão dimensional continuou funcionando porque não enviou as 250 memórias ao LLM.

## 3. Escala da busca

### Busca linear

10 mil memórias:

- 100% top-1 nos pontos testados;
- ~1,355 s por busca;
- ~72 MB adicionais de RAM na implementação inicial de 10k.

100 mil memórias:

- 100% nos pontos testados;
- ~14,99 s por busca;
- ~701 MB adicionais de RAM em uma execução da implementação linear.

### Primeiro índice invertido

100 mil memórias:

- 100% de acerto;
- ~12,13 ms por busca em processo isolado;
- ~668 MB adicionais de RAM em comparação justa.

### Compactação

100 mil memórias:

| Implementação | RAM adicional | Busca exata |
|---|---:|---:|
| indexada | ~668 MB | ~12,13 ms |
| compacta | ~112,5 MB | ~0,089 ms |
| ultracompacta V2 | ~85,3 MB | ~0,13 ms |
| V3/Fast final | ~38–42 MB | ~0,19 ms |

A V3 troca um pequeno aumento de latência por uma redução forte da RAM ao mover strings do vocabulário para um blob mapeado.

## 4. Busca associativa final

Foram feitas 100 consultas que não forneciam o identificador da máquina; a consulta usava uma combinação de `fluido + horas`.

Resultado observado na V3 Fast:

- 100/100 top-1 corretas;
- ~1,18 ms por consulta.

Esse teste ainda é sintético: os valores consultados são discriminativos dentro do conjunto gerado.

## 5. Grafo antes/depois

O termo `nebula` foi escolhido propositalmente como nó muito conectado.

A consulta de vizinhos mais recorrentes ficou em aproximadamente 23 ms após a otimização que seleciona IDs vencedores antes de decodificar strings.

## 6. Qwen + 100 mil memórias

Foram consultados os registros 1, 50.000 e 100.000.

- 3/3 respostas corretas;
- recuperação antes da geração: ~0,38–0,46 ms;
- throughput observado: ~117–130 tok/s;
- tempo de geração: ~2,4 s por resposta.

## O que estes números demonstram

Os experimentos suportam as seguintes conclusões para este protótipo:

- não é necessário colocar todo o histórico no contexto do LLM para recuperar fatos específicos;
- um índice invertido esparso elimina o custo da varredura linear;
- o overhead de objetos Python domina a RAM em grandes coleções;
- arrays contínuos, IDs inteiros, blobs e `mmap` reduzem fortemente a memória;
- a recuperação pode se tornar pequena frente ao custo da própria geração do LLM.

## O que estes números não demonstram

Eles não estabelecem, por si só:

- qualidade semântica geral em linguagem natural;
- desempenho em milhões de memórias reais heterogêneas;
- resistência a contradições, mudanças temporais ou fatos quase duplicados;
- equivalência com embeddings semânticos ou memória treinada dentro dos pesos do LLM.

Os conjuntos grandes deste repositório são sintéticos e foram desenhados principalmente para medir engenharia de armazenamento, ranking e escala.

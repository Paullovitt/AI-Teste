# Arquitetura da memória dimensional

## Objetivo

A memória dimensional é uma camada externa ao LLM. Ela guarda fatos, recorrências e relações de contexto sem inserir todo o histórico na janela do Transformer.

O LLM continua responsável pela geração; a memória decide quais registros são relevantes para a pergunta atual.

## Representação conceitual

Considere um vocabulário com `V` termos. Cada registro pode ser visto como um vetor esparso de `V` dimensões, no qual somente os termos presentes ocupam posições não nulas.

Além disso, o sistema guarda relações direcionadas de adjacência:

```text
A → B = número de vezes em que B apareceu imediatamente depois de A
```

A mesma aresta permite consultar os dois sentidos:

- sucessores de A: arestas cujo `src = A`;
- predecessores de B: arestas cujo `dst = B`.

Isso evita duplicar a informação lógica.

## Evolução

### 1. Baseline

`dimensional_memory.py`

- `dict` de vocabulário;
- tokens completos por registro;
- vetores TF-IDF por registro;
- `Counter` de arestas com strings;
- busca linear sobre todos os registros.

É a versão mais fácil de entender, mas não é adequada para escala grande.

### 2. Índice invertido

`dimensional_memory_indexed.py`

Foi adicionado um índice termo → documentos. A consulta usa primeiro o termo mais raro para reduzir candidatos.

Em 100 mil memórias, a busca caiu de cerca de 15 s para cerca de 12 ms.

### 3. Compactação

`dimensional_memory_compact.py` e variantes ultracompactas.

As estruturas Python foram substituídas progressivamente por:

- `array('I')` para IDs de documentos;
- `array('Q')` para chaves/contadores maiores;
- `bytearray` para recorrência limitada a 255;
- docstore binário para textos;
- IDs inteiros para termos e arestas.

### 4. Vocabulário fora da RAM

`dimensional_memory_ultracompact_v3.py`

As strings do vocabulário são gravadas em um blob UTF-8. Em runtime ficam na RAM apenas offsets, tamanhos e um índice lexical de IDs. O blob é acessado via `mmap`.

### 5. V3 Fast

`dimensional_memory_ultracompact_v3_fast.py`

A consulta de vizinhos do grafo seleciona os maiores contadores usando IDs inteiros antes de decodificar palavras. Isso reduz o custo de nós muito conectados.

`dimensional_memory_final.py` é a interface pública recomendada.

## Estruturas da versão final

### Docstore

Cada registro é gravado como:

```text
<ID UTF-8> \0 <texto UTF-8>
```

Dois arrays guardam `offset` e `length` para acesso direto.

### Vocabulário

Cada termo recebe um `term_id` inteiro.

O texto dos termos fica em arquivo externo; em RAM ficam:

- offset;
- tamanho;
- IDs em ordem lexical para busca binária.

### Postings

Para cada termo existe um intervalo dentro de um único array contínuo de IDs de documentos.

```text
post_flat = [doc, doc, doc, ...]
post_off[term] = início
post_len[term] = quantidade
```

### Grafo direcionado

A chave de uma aresta é compactada em 64 bits:

```text
(src_id << 32) | dst_id
```

Há uma versão ordenada para arestas de saída e outra para entrada, permitindo busca binária rápida por palavra.

### Recorrência

A recorrência por registro é guardada em `bytearray` na versão experimental final. O limite atual é 255 por registro.

## Busca

1. Tokeniza e normaliza a consulta.
2. Localiza os IDs de termos existentes.
3. Ordena os termos pelo tamanho dos postings.
4. Usa o termo mais raro como âncora quando ele já é seletivo.
5. Caso contrário, expande candidatos progressivamente.
6. Recalcula um score apenas nos candidatos.
7. Lê do docstore somente os registros vencedores.

Essa estratégia explica a grande diferença entre a varredura linear e a versão final.

## Memória do chat

`chat_memoria_dimensional.py` executa o LLM em modo single-turn. O histórico bruto não é reenviado a cada geração.

Fluxo:

```text
pergunta atual
  → recuperar memórias
  → montar contexto pequeno
  → executar LLM
  → persistir a pergunta do usuário
```

Por padrão, respostas do próprio modelo não são gravadas como fatos persistentes para reduzir auto-reforço de alucinações.

## Próximas otimizações possíveis

- persistir todos os arrays do índice e reabrir por `mmap`, sem reconstrução;
- atualização incremental em lote;
- postings comprimidos por delta/varint;
- contadores com largura variável;
- particionamento/sharding para milhões de registros;
- ranking híbrido lexical + grafo + outros sinais estatísticos;
- redução dimensional opcional para busca por contexto mais abstrato.

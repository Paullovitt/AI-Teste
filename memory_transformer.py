"""Transformer causal pequeno com adaptação treinável para a Memory V3 Fast."""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TransformerConfig:
    """Configuração serializável usada igualmente nos dois experimentos."""

    vocab_size: int = 257  # padding=0 e bytes UTF-8 deslocados em +1.
    sequence_length: int = 256
    memory_length: int = 128
    d_model: int = 320
    n_heads: int = 5
    n_layers: int = 6
    d_ff: int = 1280
    dropout: float = 0.0
    memory_adapter_layers: tuple[int, ...] = (1, 3, 5)

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Self-attention causal baseada no kernel SDPA otimizado do PyTorch."""

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, hidden):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.output(attended.transpose(1, 2).contiguous().view(batch, length, width))


class FeedForward(nn.Module):
    """MLP SwiGLU usado tanto no decoder quanto no encoder de memória."""

    def __init__(self, config):
        super().__init__()
        self.gate_up = nn.Linear(config.d_model, 2 * config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, hidden):
        gate, value = self.gate_up(hidden).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class DecoderBlock(nn.Module):
    """Bloco Transformer pré-normalizado para modelagem causal."""

    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = nn.RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, hidden):
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.ffn(self.ffn_norm(hidden))


class MemoryEncoder(nn.Module):
    """Contextualiza os bytes recuperados antes da cross-attention."""

    def __init__(self, config):
        super().__init__()
        self.norm = nn.RMSNorm(config.d_model)
        self.attention = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
            bias=False,
        )
        self.ffn_norm = nn.RMSNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, memory, memory_mask):
        normalized = self.norm(memory)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        memory = memory + attended
        return memory + self.ffn(self.ffn_norm(memory))


class GatedMemoryAdapter(nn.Module):
    """Cross-attention treinável que injeta a saída da V3 no fluxo residual."""

    def __init__(self, config):
        super().__init__()
        self.norm = nn.RMSNorm(config.d_model)
        self.memory_norm = nn.RMSNorm(config.d_model)
        self.cross_attention = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
            bias=False,
        )
        # O gate baixo no início preserva o comportamento do Transformer base e
        # permite que o treino aumente a contribuição da memória gradualmente.
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, hidden, memory, memory_mask, memory_present):
        attended, _ = self.cross_attention(
            self.norm(hidden),
            self.memory_norm(memory),
            self.memory_norm(memory),
            key_padding_mask=~memory_mask,
            need_weights=False,
        )
        # Um miss da V3 não deve injetar o embedding posicional artificial
        # usado apenas para manter a cross-attention numericamente estável.
        attended = attended * memory_present[:, None, None]
        return hidden + torch.sigmoid(self.gate_logit) * attended


class ByteTransformer(nn.Module):
    """Decoder causal com suporte opcional à memória V3 via adapters."""

    def __init__(self, config, use_memory=False):
        super().__init__()
        if config.d_model % config.n_heads:
            raise ValueError("d_model deve ser divisível por n_heads")
        self.config = config
        self.use_memory = use_memory
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(config.sequence_length, config.d_model)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.RMSNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Compartilhar embeddings reduz parâmetros e mantém o modelo adequado à GPU.
        self.output.weight = self.token_embedding.weight

        if use_memory:
            self.memory_position_embedding = nn.Embedding(config.memory_length, config.d_model)
            self.memory_encoder = MemoryEncoder(config)
            self.memory_adapters = nn.ModuleDict(
                {
                    str(layer): GatedMemoryAdapter(config)
                    for layer in config.memory_adapter_layers
                }
            )

        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, tokens, memory_tokens=None):
        batch, length = tokens.shape
        if length > self.config.sequence_length:
            raise ValueError("Sequência maior que o limite configurado")
        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)

        memory = None
        memory_mask = None
        memory_present = None
        if self.use_memory and memory_tokens is not None:
            memory_mask = memory_tokens.ne(0)
            memory_present = memory_mask.any(dim=1).to(self.token_embedding.weight.dtype)
            # Toda linha precisa de ao menos uma chave válida para evitar NaN.
            if not memory_mask.any(dim=1).all():
                memory_mask = memory_mask.clone()
                memory_mask[:, 0] = True
            memory_positions = torch.arange(memory_tokens.size(1), device=tokens.device)
            memory = self.token_embedding(memory_tokens) + self.memory_position_embedding(
                memory_positions
            )
            memory = self.memory_encoder(memory, memory_mask)

        for layer_index, block in enumerate(self.blocks):
            hidden = block(hidden)
            adapter_key = str(layer_index)
            if memory is not None and adapter_key in self.memory_adapters:
                hidden = self.memory_adapters[adapter_key](
                    hidden, memory, memory_mask, memory_present
                )

        return self.output(self.final_norm(hidden))

    def parameter_counts(self):
        """Separa base e adaptação para tornar o custo adicional explícito."""
        total = sum(parameter.numel() for parameter in self.parameters())
        memory = sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if name.startswith(("memory_",))
        )
        return {"total": total, "base": total - memory, "memory_adapter": memory}

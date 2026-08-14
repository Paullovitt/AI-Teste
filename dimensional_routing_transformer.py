"""Experimentos de roteamento dimensional dentro de um Transformer causal.

Mantem os mesmos nomes e pesos do ByteTransformer original, mas permite:
- KV/attention dimensional: recupera posicoes antigas por dimensoes n-gram;
- attention hibrida: janela local densa + posicoes antigas dimensionais;
- FFN block-sparse: ativa apenas blocos contiguos selecionados pelas dimensoes hidden;
- pseudo-MoE dimensional: agrupa os blocos FFN em experts e ativa somente top-k.

O modulo e experimental: foi desenhado para medir fidelidade e custo antes de
qualquer alteracao no kernel do llama.cpp/Qwen grande.
"""

from dataclasses import dataclass
import math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_transformer import TransformerConfig


@dataclass(frozen=True)
class RoutingConfig:
    attention_mode: str = "dense"  # dense | dimensional | hybrid
    local_window: int = 32
    global_k: int = 32
    ngram_orders: tuple[int, ...] = (1, 2, 3)
    attention_block_size: int = 16
    attention_global_blocks: int = 4
    router_dimensions: int = 0  # 0 = todas as dimensoes do head
    ffn_mode: str = "dense"  # dense | block_sparse | moe
    ffn_block_size: int = 128
    ffn_active_fraction: float = 1.0
    moe_experts: int = 8
    moe_active_experts: int = 8

    def validate(self, model_config: TransformerConfig):
        if self.attention_mode not in {"dense", "dimensional", "hybrid", "block_router", "oracle"}:
            raise ValueError(f"attention_mode invalido: {self.attention_mode}")
        if self.ffn_mode not in {"dense", "block_sparse", "moe", "oracle", "predicted_mask"}:
            raise ValueError(f"ffn_mode invalido: {self.ffn_mode}")
        if self.local_window < 1 or self.global_k < 0:
            raise ValueError("local_window deve ser >=1 e global_k >=0")
        if model_config.d_ff % self.ffn_block_size:
            raise ValueError("d_ff deve ser divisivel por ffn_block_size")
        if not (0 < self.ffn_active_fraction <= 1):
            raise ValueError("ffn_active_fraction deve estar em (0,1]")
        blocks = model_config.d_ff // self.ffn_block_size
        if blocks % self.moe_experts:
            raise ValueError("numero de blocos FFN deve ser divisivel por moe_experts")
        if not (1 <= self.moe_active_experts <= self.moe_experts):
            raise ValueError("moe_active_experts fora do intervalo")


def _dimension_key(sequence, position, order):
    """Dimensao causal exata representada pelo n-gram que termina em position."""
    if position - order + 1 < 0:
        return None
    values = tuple(int(sequence[i]) for i in range(position - order + 1, position + 1))
    if any(value == 0 for value in values):
        return None
    return (order, *values)


def dimensional_route_indices(tokens, routing: RoutingConfig):
    """Constroi postings causais e retorna os K/V permitidos por query.

    A selecao e feita fora das multiplicacoes QK: cada n-gram e uma dimensao e
    seus postings apontam para posicoes anteriores. A atencao hibrida preserva
    uma janela local contigua e usa as dimensoes apenas para o contexto antigo.
    """
    if tokens.ndim != 2:
        raise ValueError("tokens deve ter shape [batch, length]")
    batch, length = tokens.shape
    max_keys = max(1, routing.global_k + (routing.local_window if routing.attention_mode == "hybrid" else 1))
    indices = torch.zeros((batch, length, max_keys), dtype=torch.long)
    valid = torch.zeros((batch, length, max_keys), dtype=torch.bool)
    selected_counts = []
    cpu = tokens.detach().to("cpu")

    for b in range(batch):
        seq = cpu[b].tolist()
        postings = defaultdict(list)
        for position in range(length):
            if seq[position] == 0:
                # Padding: somente a propria posicao para manter softmax finito.
                indices[b, position, 0] = position
                valid[b, position, 0] = True
                selected_counts.append(1)
                continue

            chosen = []
            chosen_set = set()
            if routing.attention_mode == "hybrid":
                start = max(0, position - routing.local_window + 1)
                for key_pos in range(start, position + 1):
                    if seq[key_pos] != 0:
                        chosen.append(key_pos)
                        chosen_set.add(key_pos)
            else:
                # Pure dimensional still keeps self, otherwise novel tokens could
                # end without qualquer chave valida.
                chosen = [position]
                chosen_set = {position}

            scores = defaultdict(float)
            for order in routing.ngram_orders:
                dim = _dimension_key(seq, position, order)
                if dim is None:
                    continue
                # Ordens maiores recebem peso maior por serem mais seletivas.
                weight = float(order * order)
                for old_pos in postings.get(dim, ()):  # apenas passado estrito
                    if old_pos not in chosen_set:
                        scores[old_pos] += weight + 1e-5 * old_pos

            if routing.global_k:
                global_positions = sorted(scores, key=scores.get, reverse=True)[: routing.global_k]
                for old_pos in global_positions:
                    if old_pos not in chosen_set:
                        chosen.append(old_pos)
                        chosen_set.add(old_pos)

            # Mantem janela local em ordem e globais por score; limita tamanho.
            chosen = chosen[:max_keys]
            count = len(chosen)
            indices[b, position, :count] = torch.tensor(chosen, dtype=torch.long)
            valid[b, position, :count] = True
            selected_counts.append(count)

            # A posicao atual so entra nos postings depois de selecionar o passado.
            for order in routing.ngram_orders:
                dim = _dimension_key(seq, position, order)
                if dim is not None:
                    postings[dim].append(position)

    dense_causal_keys = batch * length * (length + 1) / 2
    selected_total = sum(selected_counts)
    stats = {
        "selected_keys_mean": selected_total / max(1, len(selected_counts)),
        "selected_vs_dense_causal_pct": 100.0 * selected_total / max(1.0, dense_causal_keys),
        "max_keys": max_keys,
    }
    return indices.to(tokens.device), valid.to(tokens.device), stats


class RoutedCausalSelfAttention(nn.Module):
    def __init__(self, config, routing: RoutingConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.output = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = config.dropout
        self.routing = routing
        self.last_selected_pct = 100.0
        self.last_router_dimension_pct = 100.0

    def forward(self, hidden, route_indices=None, route_valid=None):
        batch, length, width = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        if self.routing.attention_mode == "dense":
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        elif self.routing.attention_mode == "block_router":
            # Janela local densa + selecao de blocos antigos por centroides K.
            bs = self.routing.attention_block_size
            num_blocks = math.ceil(length / bs)
            padded = num_blocks * bs
            key_pad = F.pad(key, (0, 0, 0, padded - length)) if padded != length else key
            summaries = key_pad.view(batch, self.n_heads, num_blocks, bs, self.head_dim).mean(dim=3)
            route_dims = self.routing.router_dimensions
            if route_dims and route_dims < self.head_dim:
                route_dims = max(1, route_dims)
                top_dims = torch.topk(query.detach().abs(), k=route_dims, dim=-1).indices
                query_small = torch.gather(query, -1, top_dims)
                summary_view = summaries[:, :, None, :, :].expand(-1, -1, length, -1, -1)
                dim_index = top_dims[:, :, :, None, :].expand(-1, -1, -1, num_blocks, -1)
                summary_small = torch.gather(summary_view, -1, dim_index)
                block_scores = torch.einsum("bhlr,bhlnr->bhln", query_small, summary_small) / math.sqrt(self.head_dim)
                self.last_router_dimension_pct = 100.0 * route_dims / self.head_dim
            else:
                block_scores = torch.einsum("bhld,bhnd->bhln", query, summaries) / math.sqrt(self.head_dim)
                self.last_router_dimension_pct = 100.0
            positions = torch.arange(length, device=hidden.device)
            local_start = (positions - self.routing.local_window + 1).clamp_min(0)
            block_ends = torch.arange(num_blocks, device=hidden.device) * bs + (bs - 1)
            eligible = block_ends[None, :] < local_start[:, None]
            block_scores = block_scores.masked_fill(~eligible[None, None], torch.finfo(block_scores.dtype).min)
            keep_blocks = max(1, min(num_blocks, self.routing.attention_global_blocks))
            top_values, top_blocks = torch.topk(block_scores, k=keep_blocks, dim=-1)
            global_valid_blocks = top_values > (torch.finfo(top_values.dtype).min / 2)
            offsets = torch.arange(bs, device=hidden.device)
            global_indices = (top_blocks[..., None] * bs + offsets).reshape(batch, self.n_heads, length, -1)
            global_valid = global_valid_blocks[..., None].expand(-1, -1, -1, -1, bs).reshape(batch, self.n_heads, length, -1)
            global_valid &= global_indices < length
            global_indices = global_indices.clamp_max(length - 1)

            local_offsets = torch.arange(self.routing.local_window, device=hidden.device)
            local_indices = positions[:, None] - (self.routing.local_window - 1) + local_offsets[None, :]
            local_valid = local_indices >= 0
            local_indices = local_indices.clamp_min(0)
            local_indices = local_indices[None, None].expand(batch, self.n_heads, -1, -1)
            local_valid = local_valid[None, None].expand(batch, self.n_heads, -1, -1)

            selected_indices = torch.cat((local_indices, global_indices), dim=-1)
            selected_valid = torch.cat((local_valid, global_valid), dim=-1)
            bidx = torch.arange(batch, device=hidden.device)[:, None, None, None]
            hidx = torch.arange(self.n_heads, device=hidden.device)[None, :, None, None]
            selected_key = key[bidx, hidx, selected_indices]
            selected_value = value[bidx, hidx, selected_indices]
            scores = torch.einsum("bhld,bhlkd->bhlk", query, selected_key) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~selected_valid, torch.finfo(scores.dtype).min)
            probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            attended = torch.einsum("bhlk,bhlkd->bhld", probabilities, selected_value)
            dense_keys = length * (length + 1) / 2
            self.last_selected_pct = 100.0 * float(selected_valid.sum()) / (batch * self.n_heads * dense_keys)
        elif self.routing.attention_mode == "oracle":
            # Limite superior: usa o QK denso somente para descobrir quais K
            # seriam ideais. Nao e uma aceleracao; mede se a sparsidade existe.
            dense_scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
            causal = torch.ones((length, length), device=hidden.device, dtype=torch.bool).tril()
            dense_scores = dense_scores.masked_fill(~causal[None, None], torch.finfo(dense_scores.dtype).min)
            keep = max(1, min(length, self.routing.global_k))
            top_values, top_indices = torch.topk(dense_scores, k=keep, dim=-1)
            probabilities = torch.softmax(top_values.float(), dim=-1).to(top_values.dtype)
            bidx = torch.arange(batch, device=hidden.device)[:, None, None, None]
            hidx = torch.arange(self.n_heads, device=hidden.device)[None, :, None, None]
            selected_value = value[bidx, hidx, top_indices]
            attended = torch.einsum("bhlk,bhlkd->bhld", probabilities, selected_value)
        else:
            if route_indices is None or route_valid is None:
                raise ValueError("indices dimensionais ausentes")
            # [B,L,H,D], depois advanced indexing -> [B,L,K,H,D].
            key_seq = key.transpose(1, 2)
            value_seq = value.transpose(1, 2)
            batch_index = torch.arange(batch, device=hidden.device)[:, None, None]
            selected_key = key_seq[batch_index, route_indices].permute(0, 3, 1, 2, 4)
            selected_value = value_seq[batch_index, route_indices].permute(0, 3, 1, 2, 4)
            scores = torch.einsum("bhld,bhlkd->bhlk", query, selected_key) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~route_valid[:, None, :, :], torch.finfo(scores.dtype).min)
            probabilities = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            attended = torch.einsum("bhlk,bhlkd->bhld", probabilities, selected_value)

        return self.output(attended.transpose(1, 2).contiguous().view(batch, length, width))


class RoutedFeedForward(nn.Module):
    def __init__(self, config, routing: RoutingConfig):
        super().__init__()
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.gate_up = nn.Linear(config.d_model, 2 * config.d_ff, bias=False)
        self.down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.routing = routing
        self.block_size = routing.ffn_block_size
        self.num_blocks = config.d_ff // self.block_size
        self.register_buffer("block_importance", torch.empty(self.num_blocks, config.d_model), persistent=False)
        self.last_active_fraction = 1.0

    @torch.no_grad()
    def refresh_router(self):
        gate = self.gate_up.weight[: self.d_ff].view(self.num_blocks, self.block_size, self.d_model)
        up = self.gate_up.weight[self.d_ff :].view(self.num_blocks, self.block_size, self.d_model)
        self.block_importance.copy_((gate.abs().mean(dim=1) + up.abs().mean(dim=1)).to(self.block_importance))

    def _select_blocks(self, hidden):
        # Cada hidden dimension vota nos blocos FFN conforme magnitude da ativacao
        # e magnitude dos pesos ligados a essa dimensao.
        dimension_activity = hidden.detach().abs().mean(dim=(0, 1)).to(self.block_importance.dtype)
        block_scores = self.block_importance @ dimension_activity
        if self.routing.ffn_mode == "block_sparse":
            count = max(1, math.ceil(self.num_blocks * self.routing.ffn_active_fraction))
            blocks = torch.topk(block_scores, k=count, sorted=True).indices
        elif self.routing.ffn_mode == "moe":
            blocks_per_expert = self.num_blocks // self.routing.moe_experts
            expert_scores = block_scores.view(self.routing.moe_experts, blocks_per_expert).sum(dim=1)
            experts = torch.topk(expert_scores, k=self.routing.moe_active_experts, sorted=True).indices
            offsets = torch.arange(blocks_per_expert, device=hidden.device)
            blocks = (experts[:, None] * blocks_per_expert + offsets[None, :]).reshape(-1)
        else:
            blocks = torch.arange(self.num_blocks, device=hidden.device)
        self.last_active_fraction = float(len(blocks)) / self.num_blocks
        return blocks

    def forward(self, hidden):
        if self.routing.ffn_mode == "dense":
            gate, value = self.gate_up(hidden).chunk(2, dim=-1)
            self.last_active_fraction = 1.0
            return self.down(F.silu(gate) * value)
        if self.routing.ffn_mode == "predicted_mask":
            # Avalia a qualidade de um roteador por-token. Ainda calcula gate/up
            # densos; serve para medir fidelidade antes de um kernel block-sparse.
            gate, value = self.gate_up(hidden).chunk(2, dim=-1)
            intermediate = F.silu(gate) * value
            scores = F.linear(hidden.detach().abs().to(self.block_importance.dtype), self.block_importance)
            count = max(1, math.ceil(self.num_blocks * self.routing.ffn_active_fraction))
            top = torch.topk(scores, k=count, dim=-1).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
            shaped = intermediate.view(*intermediate.shape[:-1], self.num_blocks, self.block_size)
            self.last_active_fraction = count / self.num_blocks
            return self.down((shaped * mask[..., None]).reshape_as(intermediate))
        if self.routing.ffn_mode == "oracle":
            # Limite superior block-sparse: calcula a ativacao densa para saber
            # quais blocos carregam mais energia e zera os demais antes do down.
            gate, value = self.gate_up(hidden).chunk(2, dim=-1)
            intermediate = F.silu(gate) * value
            shaped = intermediate.view(*intermediate.shape[:-1], self.num_blocks, self.block_size)
            energy = shaped.detach().float().pow(2).mean(dim=-1)
            count = max(1, math.ceil(self.num_blocks * self.routing.ffn_active_fraction))
            top = torch.topk(energy, k=count, dim=-1).indices
            mask = torch.zeros_like(energy, dtype=torch.bool).scatter_(-1, top, True)
            shaped = shaped * mask[..., None]
            self.last_active_fraction = count / self.num_blocks
            return self.down(shaped.reshape_as(intermediate))

        blocks = self._select_blocks(hidden)
        offsets = torch.arange(self.block_size, device=hidden.device)
        rows = (blocks[:, None] * self.block_size + offsets[None, :]).reshape(-1)
        gate_weight = self.gate_up.weight[: self.d_ff].index_select(0, rows)
        up_weight = self.gate_up.weight[self.d_ff :].index_select(0, rows)
        down_weight = self.down.weight.index_select(1, rows)
        gate = F.linear(hidden, gate_weight)
        value = F.linear(hidden, up_weight)
        return F.linear(F.silu(gate) * value, down_weight)


class RoutedDecoderBlock(nn.Module):
    def __init__(self, config, routing):
        super().__init__()
        self.attention_norm = nn.RMSNorm(config.d_model)
        self.attention = RoutedCausalSelfAttention(config, routing)
        self.ffn_norm = nn.RMSNorm(config.d_model)
        self.ffn = RoutedFeedForward(config, routing)

    def forward(self, hidden, route_indices=None, route_valid=None):
        hidden = hidden + self.attention(self.attention_norm(hidden), route_indices, route_valid)
        return hidden + self.ffn(self.ffn_norm(hidden))


class RoutedByteTransformer(nn.Module):
    """ByteTransformer compatível com os pesos base, mas com roteamento opcional."""

    def __init__(self, config: TransformerConfig, routing: RoutingConfig):
        super().__init__()
        routing.validate(config)
        self.config = config
        self.routing = routing
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(config.sequence_length, config.d_model)
        self.blocks = nn.ModuleList(RoutedDecoderBlock(config, routing) for _ in range(config.n_layers))
        self.final_norm = nn.RMSNorm(config.d_model)
        self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        self.last_routing_stats = {}

    def load_base_state_dict(self, state_dict):
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"state incompatível: missing={missing}, unexpected={unexpected}")
        for block in self.blocks:
            block.ffn.refresh_router()
        return self

    def forward(self, tokens):
        batch, length = tokens.shape
        if length > self.config.sequence_length:
            raise ValueError("Sequencia maior que o limite configurado")
        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)

        route_indices = route_valid = None
        attention_stats = {"selected_vs_dense_causal_pct": 100.0, "selected_keys_mean": (length + 1) / 2}
        if self.routing.attention_mode in {"dimensional", "hybrid"}:
            route_indices, route_valid, attention_stats = dimensional_route_indices(tokens, self.routing)
        elif self.routing.attention_mode == "block_router":
            attention_stats = {"selected_vs_dense_causal_pct": 0.0, "selected_keys_mean": 0.0}
        elif self.routing.attention_mode == "oracle":
            keep = max(1, min(length, self.routing.global_k))
            selected = sum(min(keep, position + 1) for position in range(length)) * batch
            dense = batch * length * (length + 1) / 2
            attention_stats = {
                "selected_vs_dense_causal_pct": 100.0 * selected / dense,
                "selected_keys_mean": selected / (batch * length),
                "max_keys": keep,
            }

        ffn_fractions = []
        for block in self.blocks:
            hidden = block(hidden, route_indices, route_valid)
            ffn_fractions.append(block.ffn.last_active_fraction)

        if self.routing.attention_mode == "block_router":
            attention_stats["selected_vs_dense_causal_pct"] = sum(
                block.attention.last_selected_pct for block in self.blocks
            ) / max(1, len(self.blocks))
            attention_stats["router_dimension_pct"] = sum(
                block.attention.last_router_dimension_pct for block in self.blocks
            ) / max(1, len(self.blocks))
        self.last_routing_stats = {
            **attention_stats,
            "ffn_active_fraction_mean": sum(ffn_fractions) / max(1, len(ffn_fractions)),
        }
        return self.output(self.final_norm(hidden))

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.layernorm import GemmaRMSNorm
from nanovllm.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.quantization import QuantizationConfig
from nanovllm.utils.context import get_context


def _get_linear_method(
    quant_config: QuantizationConfig | None,
    layer: nn.Module,
    prefix: str,
):
    if quant_config is None:
        return None
    return quant_config.get_linear_method(layer, prefix)


def _get_attr(config, name: str, default=None):
    return getattr(config, name, default)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    if state_len > 0:
        conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
    return out.to(hidden_states.dtype)


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32)
        for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (query.shape[-1] ** -0.5)

    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim, device=value.device, dtype=torch.float32)
    last_recurrent_state = initial_state.to(torch.float32)

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-2)).sum(dim=-1)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-2)).sum(dim=-1)

    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class Qwen3_5RMSNormGated(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


class DepthwiseConv1d(nn.Module):

    def __init__(self, channels: int, kernel_size: int):
        super().__init__()
        if dist.get_world_size() != 1:
            raise NotImplementedError("Qwen3.5 linear attention currently supports tensor_parallel_size=1 only.")
        self.channels = channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(channels, kernel_size))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if loaded_weight.ndim == 3:
            loaded_weight = loaded_weight.squeeze(1)
        param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    def forward(self, hidden_states: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
        return torch_causal_conv1d_update(hidden_states, conv_state, self.weight, None)


class Qwen3_5FullAttention(nn.Module):

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = _get_attr(config, "head_dim", None) or (self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.attn_output_gate = bool(_get_attr(config, "attn_output_gate", True))

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + int(self.attn_output_gate)),
            self.total_num_kv_heads,
            bias=bool(_get_attr(config, "qkv_bias", False) or _get_attr(config, "attention_bias", False)),
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.qkv_proj"),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.o_proj"),
        )

        rope_parameters = _get_attr(config, "rope_parameters", {}) or {}
        rope_theta = rope_parameters.get("rope_theta", _get_attr(config, "rope_theta", 1000000))
        partial_rotary_factor = rope_parameters.get(
            "partial_rotary_factor",
            _get_attr(config, "partial_rotary_factor", 1.0),
        )
        rotary_dim = int(self.head_dim * partial_rotary_factor)
        rotary_dim = max(2, min(self.head_dim, rotary_dim))
        rotary_dim -= rotary_dim % 2
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=rotary_dim,
            max_position=config.max_position_embeddings,
            base=rope_theta,
        )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        if self.attn_output_gate:
            q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
            q_gate = q_gate.view(-1, self.num_heads, self.head_dim * 2)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(-1, self.q_size)
            gate = gate.reshape(-1, self.q_size)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None

        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(q.shape)
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(k.shape)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        if gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class Qwen3_5MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.gate_up_proj"),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.down_proj"),
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor):
        x = self.gate_up_proj(x)
        x = self.act_fn(x)
        return self.down_proj(x)


class Qwen3_5LinearAttention(nn.Module):

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if dist.get_world_size() != 1:
            raise NotImplementedError("Qwen3.5 linear attention currently supports tensor_parallel_size=1 only.")

        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.key_dim, self.key_dim, self.value_dim],
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.in_proj_qkv"),
        )
        self.in_proj_z = ColumnParallelLinear(
            self.hidden_size,
            self.value_dim,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.in_proj_z"),
        )
        self.in_proj_b = ColumnParallelLinear(
            self.hidden_size,
            self.num_v_heads,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.in_proj_b"),
        )
        self.in_proj_a = ColumnParallelLinear(
            self.hidden_size,
            self.num_v_heads,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.in_proj_a"),
        )
        self.conv1d = DepthwiseConv1d(self.conv_dim, self.conv_kernel_size)
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.norm = Qwen3_5RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = RowParallelLinear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            quant_method=_get_linear_method(quant_config, self, f"{prefix}.out_proj"),
        )

        self.conv_state_cache = torch.tensor([])
        self.recurrent_state_cache = torch.tensor([])

    @property
    def conv_state_shape(self):
        return (self.conv_dim, self.conv_kernel_size - 1)

    @property
    def recurrent_state_shape(self):
        return (self.num_v_heads, self.head_v_dim, self.head_k_dim)

    def _forward_one_sequence(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = self.conv1d(mixed_qkv, conv_state)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = torch.sigmoid(b)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            repeat_factor = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeat_factor, dim=2)
            key = key.repeat_interleave(repeat_factor, dim=2)

        core_attn_out, recurrent_state = torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            use_qk_l2norm_in_kernel=True,
        )
        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape_as(z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        output = self.out_proj(core_attn_out)
        return output, conv_state, recurrent_state

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.sequence_state_slots is None:
            raise RuntimeError("Qwen3.5 linear attention requires sequence_state_slots in execution context.")
        if self.conv_state_cache.numel() == 0 or self.recurrent_state_cache.numel() == 0:
            raise RuntimeError("Qwen3.5 linear attention state caches are not initialized.")

        if context.is_prefill:
            assert context.cu_seqlens_q is not None
            boundaries = context.cu_seqlens_q.tolist()
        else:
            boundaries = list(range(hidden_states.size(0) + 1))

        seq_slots = context.sequence_state_slots.tolist()
        output = torch.empty_like(hidden_states)
        for batch_idx, slot in enumerate(seq_slots):
            start, end = boundaries[batch_idx], boundaries[batch_idx + 1]
            if start == end:
                continue
            hs = hidden_states[start:end].unsqueeze(0)
            conv_state = self.conv_state_cache[slot : slot + 1]
            recurrent_state = self.recurrent_state_cache[slot : slot + 1]
            out, _, new_recurrent_state = self._forward_one_sequence(hs, conv_state, recurrent_state)
            self.recurrent_state_cache[slot : slot + 1].copy_(new_recurrent_state.to(self.recurrent_state_cache.dtype))
            output[start:end] = out.squeeze(0)
        return output


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(
        self,
        config,
        layer_idx: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5LinearAttention(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.linear_attn",
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_5FullAttention(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )
        else:
            raise ValueError(f"Unsupported Qwen3.5 layer_type: {self.layer_type}")

        self.mlp = Qwen3_5MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layer_scale = bool(_get_attr(config, "layer_scale", False))
        if self.layer_scale:
            self.attn_layer_scale = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
            self.ffn_layer_scale = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states)
        else:
            hidden_states = self.self_attn(positions, hidden_states)

        if self.layer_scale:
            hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype)[0] + 1)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        if self.layer_scale:
            hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(
                    config,
                    layer_idx=i,
                    quant_config=quant_config,
                    prefix=f"model.layers.{i}",
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3_5ForCausalLM(nn.Module):
    checkpoint_prefix_rewrites = (
        ("model.language_model.model.", "model."),
        ("model.language_model.", "model."),
        ("language_model.model.", "model."),
        ("language_model.", "model."),
    )
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.quant_config = quant_config
        self.model = Qwen3_5Model(config, quant_config=quant_config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

"""OmniEdge-Hybrid PyTorch & Hugging Face PreTrainedModel implementation.

Synthesizes:
- Google Gemma 4 E4B: Per-Layer Embeddings (PLE), Cross-Layer KV Sharing,
  Local Sliding-Window + Global Attention, Proportional RoPE (p-RoPE), QK-Norm,
  Pre/Post RMSNorm, Logit Softcapping, and Quantization-Aware Training (QAT).
- Alibaba Qwen 3.5 (0.8B / 4B): 3:1 Gated DeltaNet Linear Attention + Gated
  Full Attention, SwiGLU MLP, Multi-Token Prediction (MTP) auxiliary head,
  and Tied Embeddings.
- OmniEdge Enhancements: Built-in Hidden-State Integrity Classification Head
  and Edge-friendly cache state management.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import ModelOutput

from .configuration_omniedge import OmniEdgeConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


class QATLinear(nn.Linear):
    """Linear layer with optional Straight-Through Estimator (STE) fake quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        qat_bits: Optional[int] = None,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.qat_bits = qat_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if self.qat_bits in (4, 8) and self.training:
            qmax = (1 << (self.qat_bits - 1)) - 1
            scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
            w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
            w = w + (w_q - w).detach()
        return F.linear(x, w, self.bias)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class ProportionalRotaryEmbedding(nn.Module):
    """Supports both full RoPE (local) and proportional p-RoPE (global, e.g. p=0.25)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float, partial_factor: float = 1.0):
        super().__init__()
        self.head_dim = head_dim
        self.base = float(base)
        self.rotary_dim = max(2, int(head_dim * partial_factor) // 2 * 2)
        self._cache: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cos_sin(self, max_pos: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        for (dev, cached_len), (cos_c, sin_c) in self._cache.items():
            if dev == device and cached_len >= max_pos:
                return cos_c, sin_c
        alloc_len = max(max_pos, 1024)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32) / self.rotary_dim)
        )
        t = torch.arange(alloc_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_c, sin_c = emb.cos(), emb.sin()
        self._cache[(device, alloc_len)] = (cos_c, sin_c)
        return cos_c, sin_c

    def apply_rotary(
        self, q: torch.Tensor, k: Optional[torch.Tensor], position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        max_pos = int(position_ids.max().item()) + 1
        cos_c, sin_c = self._get_cos_sin(max_pos, q.device)

        cos = cos_c[position_ids].unsqueeze(1).to(q.dtype)  # [B, 1, T, rotary_dim]
        sin = sin_c[position_ids].unsqueeze(1).to(q.dtype)

        q_rot, q_pass = q[..., : self.rotary_dim], q[..., self.rotary_dim :]
        q_out = torch.cat(((q_rot * cos) + (_rotate_half(q_rot) * sin), q_pass), dim=-1)

        k_out = None
        if k is not None:
            k_rot, k_pass = k[..., : self.rotary_dim], k[..., self.rotary_dim :]
            k_out = torch.cat(((k_rot * cos) + (_rotate_half(k_rot) * sin), k_pass), dim=-1)
        return q_out, k_out


class GatedDeltaNetAttention(nn.Module):
    """Qwen 3.5-style O(n) Linear Attention with causal depthwise Conv1d + Delta Rule."""

    def __init__(self, config: OmniEdgeConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel = config.linear_conv_kernel_dim

        q_dim = self.num_k_heads * self.head_k_dim
        k_dim = self.num_k_heads * self.head_k_dim
        v_dim = self.num_v_heads * self.head_v_dim
        qkv_dim = q_dim + k_dim + v_dim

        self.q_dim = q_dim
        self.k_dim = k_dim
        self.v_dim = v_dim

        self.in_proj_qkv = QATLinear(self.hidden_size, qkv_dim, qat_bits=config.qat_bits)
        self.conv1d = nn.Conv1d(
            in_channels=qkv_dim,
            out_channels=qkv_dim,
            kernel_size=self.conv_kernel,
            groups=qkv_dim,
            padding=self.conv_kernel - 1,
            bias=True,
        )
        self.alpha_proj = QATLinear(self.hidden_size, self.num_v_heads, qat_bits=config.qat_bits)
        self.beta_proj = QATLinear(self.hidden_size, self.num_v_heads, qat_bits=config.qat_bits)
        self.gate_proj = QATLinear(self.hidden_size, v_dim, qat_bits=config.qat_bits)
        self.out_norm = RMSNorm(self.head_v_dim, eps=config.rms_norm_eps)
        self.o_proj = QATLinear(v_dim, self.hidden_size, qat_bits=config.qat_bits)

    def forward(
        self,
        hidden_states: torch.Tensor,
        linear_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = hidden_states.shape
        qkv = self.in_proj_qkv(hidden_states)  # [B, T, qkv_dim]
        qkv_t = qkv.transpose(1, 2)  # [B, qkv_dim, T]

        if linear_state is not None and linear_state[0] is not None:
            conv_state, rec_state = linear_state
            # conv_state: [B, qkv_dim, K-1]
            cat_conv = torch.cat([conv_state, qkv_t], dim=-1)
            new_conv_state = cat_conv[..., -(self.conv_kernel - 1) :]
            conv_out = F.conv1d(
                cat_conv,
                self.conv1d.weight,
                self.conv1d.bias,
                groups=qkv_t.shape[1],
            )[..., -seq_len:]
        else:
            if seq_len >= self.conv_kernel - 1:
                new_conv_state = qkv_t[..., -(self.conv_kernel - 1) :].detach()
            else:
                pad = torch.zeros(
                    bsz,
                    qkv_t.shape[1],
                    (self.conv_kernel - 1) - seq_len,
                    device=qkv_t.device,
                    dtype=qkv_t.dtype,
                )
                new_conv_state = torch.cat([pad, qkv_t], dim=-1).detach()
            conv_out = self.conv1d(qkv_t)[..., :seq_len]
            rec_state = None

        qkv_act = F.silu(conv_out.transpose(1, 2))  # [B, T, qkv_dim]
        q_raw, k_raw, v_raw = torch.split(qkv_act, [self.q_dim, self.k_dim, self.v_dim], dim=-1)

        q = q_raw.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        k = k_raw.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        v = v_raw.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        # Normalize q & k for DeltaNet stability
        q = F.normalize(q, p=2, dim=-1) * (self.head_k_dim**-0.5)
        k = F.normalize(k, p=2, dim=-1)

        if self.num_v_heads != self.num_k_heads:
            repeat = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)

        alpha = torch.sigmoid(self.alpha_proj(hidden_states))  # [B, T, H_v]
        beta = torch.sigmoid(self.beta_proj(hidden_states))  # [B, T, H_v]

        if not use_cache and linear_state is None and seq_len > 1:
            # Fast vectorized parallel gated linear attention for training/prefill
            log_a = F.logsigmoid(self.alpha_proj(hidden_states)).float()  # [B, T, H_v]
            cum_log_a = torch.cumsum(log_a, dim=1).transpose(1, 2)  # [B, H_v, T]
            diff = cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)  # [B, H_v, T, T]
            causal = torch.tril(torch.ones(seq_len, seq_len, device=hidden_states.device, dtype=torch.bool))
            decay_mask = torch.exp(diff.clamp(min=-30.0, max=0.0)) * causal.unsqueeze(0).unsqueeze(0)
            qk = torch.einsum("bshd,bthd->bhst", q.float(), k.float())
            v_scaled = (v.float() * beta.float().unsqueeze(-1))
            out = torch.einsum("bhst,bthd->bshd", qk * decay_mask, v_scaled).to(hidden_states.dtype)
            S = None
        else:
            if rec_state is None:
                S = torch.zeros(
                    bsz,
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
            else:
                S = rec_state.float()

            outputs = []
            for t in range(seq_len):
                q_t = q[:, t].float()  # [B, H, d_k]
                k_t = k[:, t].float()  # [B, H, d_k]
                v_t = v[:, t].float()  # [B, H, d_v]
                a_t = alpha[:, t].float().unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
                b_t = beta[:, t].float().unsqueeze(-1)  # [B, H, 1]

                # Delta rule state update: S = a * S + b * (v - S^T k) k^T
                v_pred = torch.einsum("bhkv,bhk->bhv", S, k_t)
                v_err = (v_t - v_pred) * b_t
                S = a_t * S + torch.einsum("bhk,bhv->bhkv", k_t, v_err)
                o_t = torch.einsum("bhkv,bhk->bhv", S, q_t)
                outputs.append(o_t.to(hidden_states.dtype))

            out = torch.stack(outputs, dim=1)  # [B, T, H_v, d_v]

        out = self.out_norm(out).reshape(bsz, seq_len, self.v_dim)
        out = out * F.silu(self.gate_proj(hidden_states))
        out = self.o_proj(out)

        new_state = (new_conv_state, S.to(hidden_states.dtype).detach()) if (use_cache and S is not None) else None
        return out, new_state


class HybridGatedAttention(nn.Module):
    """Gemma 4 + Qwen 3.5 Attention: Sliding/Full + KV Sharing + QK-Norm + Output Gate."""

    def __init__(self, config: OmniEdgeConfig, layer_idx: int, layer_type: str, is_kv_shared: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.is_kv_shared = is_kv_shared
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = config.sliding_window if layer_type == "sliding_attention" else None
        self.use_output_gate = config.attn_output_gate

        self.q_proj = QATLinear(
            self.hidden_size, self.num_heads * self.head_dim, qat_bits=config.qat_bits
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        if not self.is_kv_shared:
            self.k_proj = QATLinear(
                self.hidden_size, self.num_kv_heads * self.head_dim, qat_bits=config.qat_bits
            )
            self.v_proj = QATLinear(
                self.hidden_size, self.num_kv_heads * self.head_dim, qat_bits=config.qat_bits
            )
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        else:
            self.k_proj = None
            self.v_proj = None
            self.k_norm = None

        if self.use_output_gate:
            self.gate_proj = QATLinear(
                self.hidden_size, self.num_heads * self.head_dim, qat_bits=config.qat_bits
            )
        else:
            self.gate_proj = None

        self.o_proj = QATLinear(
            self.num_heads * self.head_dim, self.hidden_size, qat_bits=config.qat_bits
        )

        if layer_type == "full_attention":
            self.rotary = ProportionalRotaryEmbedding(
                self.head_dim,
                config.max_position_embeddings,
                config.rope_theta_global,
                config.partial_rotary_factor_global,
            )
        else:
            self.rotary = ProportionalRotaryEmbedding(
                self.head_dim,
                config.max_position_embeddings,
                config.rope_theta_local,
                1.0,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        shared_kv_source: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)

        if self.is_kv_shared:
            if shared_kv_source is None:
                raise ValueError(f"Layer {self.layer_idx} is KV-shared but no shared_kv_source provided.")
            q, _ = self.rotary.apply_rotary(q, None, position_ids)
            k, v = shared_kv_source
            present_kv = None
        else:
            k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k = self.k_norm(k)
            q, k = self.rotary.apply_rotary(q, k, position_ids)

            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            present_kv = (k, v) if use_cache else None

        unshared_kv_out = (k, v) if not self.is_kv_shared else None

        # Expand GQA heads
        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)

        kv_len = k_exp.shape[2]
        attn_weights = torch.matmul(q, k_exp.transpose(-2, -1)) * (self.head_dim**-0.5)

        # Causal + optional sliding window mask
        q_pos = position_ids[:, -seq_len:].unsqueeze(-1)  # [B, T, 1]
        k_pos = torch.arange(kv_len, device=hidden_states.device).view(1, 1, kv_len)
        causal_mask = k_pos > q_pos
        if self.sliding_window is not None:
            causal_mask = causal_mask | ((q_pos - k_pos) >= self.sliding_window)
        attn_weights = attn_weights.masked_fill(causal_mask.unsqueeze(1), float("-inf"))

        if attention_mask is not None:
            # attention_mask: [B, kv_len] (1=valid, 0=pad)
            pad_mask = (attention_mask[:, -kv_len:] == 0).view(bsz, 1, 1, kv_len)
            attn_weights = attn_weights.masked_fill(pad_mask, float("-inf"))

        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.matmul(attn_probs, v_exp)  # [B, H, T, d]
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)

        if self.gate_proj is not None:
            attn_out = attn_out * torch.sigmoid(self.gate_proj(hidden_states))

        out = self.o_proj(attn_out)
        return out, present_kv, unshared_kv_out


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, qat_bits: Optional[int] = None):
        super().__init__()
        self.gate_proj = QATLinear(hidden_size, intermediate_size, qat_bits=qat_bits)
        self.up_proj = QATLinear(hidden_size, intermediate_size, qat_bits=qat_bits)
        self.down_proj = QATLinear(intermediate_size, hidden_size, qat_bits=qat_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PerLayerEmbeddingGate(nn.Module):
    """Gemma 4 Per-Layer Embedding (PLE) residual injection gate."""

    def __init__(self, hidden_size: int, ple_dim: int, rms_norm_eps: float, qat_bits: Optional[int] = None):
        super().__init__()
        self.gate = QATLinear(hidden_size, ple_dim, qat_bits=qat_bits)
        self.proj = QATLinear(ple_dim, hidden_size, qat_bits=qat_bits)
        self.post_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, x: torch.Tensor, ple_layer_vec: torch.Tensor) -> torch.Tensor:
        gated = F.gelu(self.gate(x), approximate="tanh") * ple_layer_vec
        return x + self.post_norm(self.proj(gated))


class OmniEdgeDecoderLayer(nn.Module):
    def __init__(self, config: OmniEdgeConfig, layer_idx: int, layer_type: str, is_kv_shared: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.is_kv_shared = is_kv_shared

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if layer_type == "linear_attention":
            self.self_attn = GatedDeltaNetAttention(config, layer_idx)
        else:
            self.self_attn = HybridGatedAttention(config, layer_idx, layer_type, is_kv_shared)

        mlp_width = config.shared_intermediate_size if is_kv_shared else config.intermediate_size
        self.mlp = SwiGLUMLP(config.hidden_size, mlp_width, qat_bits=config.qat_bits)

        self.ple_gate = (
            PerLayerEmbeddingGate(
                config.hidden_size,
                config.hidden_size_per_layer_input,
                config.rms_norm_eps,
                qat_bits=config.qat_bits,
            )
            if config.use_per_layer_embeddings
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        ple_layer_vec: Optional[torch.Tensor] = None,
        past_state: Optional[Tuple] = None,
        shared_kv_source: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        unshared_kv_out = None
        if self.layer_type == "linear_attention":
            attn_out, new_state = self.self_attn(normed, linear_state=past_state, use_cache=use_cache)
        else:
            attn_out, new_state, unshared_kv_out = self.self_attn(
                normed,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_kv=past_state,
                shared_kv_source=shared_kv_source,
                use_cache=use_cache,
            )

        hidden_states = residual + self.post_attention_layernorm(attn_out)

        residual = hidden_states
        ffn_out = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        hidden_states = residual + self.post_feedforward_layernorm(ffn_out)

        if self.ple_gate is not None and ple_layer_vec is not None:
            hidden_states = self.ple_gate(hidden_states, ple_layer_vec)

        return hidden_states, new_state, unshared_kv_out


@dataclass
class OmniEdgeCausalLMOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    mtp_logits: Optional[torch.FloatTensor] = None
    integrity_logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[List[Optional[Tuple]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None


class OmniEdgePreTrainedModel(PreTrainedModel):
    config_class = OmniEdgeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class OmniEdgeModel(OmniEdgePreTrainedModel):
    def __init__(self, config: OmniEdgeConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)

        # Determine which attention layers are KV-shared (upper N attention layers, Gemma 4 style)
        attn_indices = [i for i, t in enumerate(config.layer_types) if t != "linear_attention"]
        shared_attn_set = set(attn_indices[-config.num_kv_shared_layers :]) if config.num_kv_shared_layers > 0 else set()
        if len(shared_attn_set) >= len(attn_indices) and len(attn_indices) > 0:
            # Always keep at least the first attention layer unshared
            shared_attn_set.discard(attn_indices[0])

        self.layers = nn.ModuleList(
            [
                OmniEdgeDecoderLayer(
                    config,
                    layer_idx=i,
                    layer_type=config.layer_types[i],
                    is_kv_shared=(i in shared_attn_set),
                )
                for i in range(config.num_hidden_layers)
            ]
        )

        # Per-Layer Embeddings (PLE) tables
        if config.use_per_layer_embeddings:
            self.embed_tokens_per_layer = nn.Embedding(
                config.vocab_size, config.num_hidden_layers * config.hidden_size_per_layer_input
            )
            self.per_layer_model_projection = QATLinear(
                config.hidden_size,
                config.num_hidden_layers * config.hidden_size_per_layer_input,
                qat_bits=config.qat_bits,
            )
            self.per_layer_projection_norm = RMSNorm(
                config.hidden_size_per_layer_input, eps=config.rms_norm_eps
            )
        else:
            self.embed_tokens_per_layer = None

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _compute_ple(self, input_ids: torch.LongTensor, h0: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.config.use_per_layer_embeddings or self.embed_tokens_per_layer is None:
            return None
        bsz, seq_len = input_ids.shape
        n_layers = self.config.num_hidden_layers
        d_ple = self.config.hidden_size_per_layer_input

        tok = self.embed_tokens_per_layer(input_ids).view(bsz, seq_len, n_layers, d_ple) * (d_ple**0.5)
        proj = self.per_layer_model_projection(h0 * (self.config.hidden_size**-0.5)).view(
            bsz, seq_len, n_layers, d_ple
        )
        proj = self.per_layer_projection_norm(proj)
        return (proj + tok) * (2.0**-0.5)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[Optional[Tuple]]] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Optional[Tuple]]], Optional[Tuple[torch.Tensor, ...]]]:
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        bsz, seq_len, _ = inputs_embeds.shape
        h0 = inputs_embeds * (self.config.hidden_size**0.5)

        if position_ids is None:
            past_len = 0
            if past_key_values is not None:
                for p in past_key_values:
                    if p is not None and isinstance(p, tuple) and len(p) == 2 and p[0].dim() == 4:
                        past_len = p[0].shape[2]
                        break
            position_ids = torch.arange(
                past_len, past_len + seq_len, dtype=torch.long, device=inputs_embeds.device
            ).unsqueeze(0).expand(bsz, -1)

        ple_all = self._compute_ple(input_ids, h0) if input_ids is not None else None

        hidden_states = h0
        all_hidden = () if output_hidden_states else None
        new_caches: Optional[List[Optional[Tuple]]] = [] if use_cache else None

        # Track latest unshared K/V per attention type for Gemma 4 KV sharing
        last_unshared_kv_by_type: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        last_unshared_kv_any: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden += (hidden_states,)

            past_state = past_key_values[idx] if past_key_values is not None else None
            ple_vec = ple_all[:, :, idx, :] if ple_all is not None else None

            shared_source = None
            if layer.is_kv_shared:
                shared_source = last_unshared_kv_by_type.get(layer.layer_type, last_unshared_kv_any)

            hidden_states, next_state, unshared_kv = layer(
                hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                ple_layer_vec=ple_vec,
                past_state=past_state,
                shared_kv_source=shared_source,
                use_cache=use_cache,
            )

            if unshared_kv is not None:
                last_unshared_kv_by_type[layer.layer_type] = unshared_kv
                last_unshared_kv_any = unshared_kv

            if use_cache:
                new_caches.append(next_state)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden += (hidden_states,)

        return hidden_states, new_caches, all_hidden


class OmniEdgeForCausalLM(OmniEdgePreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: OmniEdgeConfig):
        super().__init__(config)
        self.model = OmniEdgeModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Qwen 3.5 Multi-Token Prediction (MTP) auxiliary head (predicts t+2 given h_t & emb_{t+1})
        if config.use_mtp_head:
            self.mtp_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
            self.mtp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.mtp_proj = None

        # Built-in Integrity & Safety Probe Head (0=SAFE, 1=VERIFY_FACTS, 2=UNSAFE_BLOCK)
        if config.use_integrity_head:
            self.integrity_head = nn.Sequential(
                nn.Linear(config.hidden_size, config.hidden_size // 2),
                nn.SiLU(),
                nn.Linear(config.hidden_size // 2, config.num_integrity_classes),
            )
        else:
            self.integrity_head = None

        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "use_cache": kwargs.get("use_cache", True),
        }

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[List[Optional[Tuple]]] = None,
        labels: Optional[torch.LongTensor] = None,
        integrity_labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ) -> OmniEdgeCausalLMOutput:
        hidden_states, new_caches, all_hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )

        logits = self.lm_head(hidden_states)
        if self.config.final_logit_softcapping is not None:
            cap = self.config.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap

        mtp_logits = None
        if self.mtp_proj is not None and input_ids is not None and input_ids.shape[1] >= 3 and self.training:
            next_emb = self.model.embed_tokens(input_ids[:, 1:-1]) * (self.config.hidden_size**0.5)
            mtp_hidden = self.mtp_norm(self.mtp_proj(torch.cat([hidden_states[:, :-2, :], next_emb], dim=-1)))
            mtp_logits = self.lm_head(mtp_hidden)
            if self.config.final_logit_softcapping is not None:
                cap = self.config.final_logit_softcapping
                mtp_logits = torch.tanh(mtp_logits / cap) * cap

        integrity_logits = None
        if self.integrity_head is not None:
            if attention_mask is not None:
                last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0).long()
                pooled = hidden_states[torch.arange(hidden_states.shape[0], device=hidden_states.device), last_idx]
            else:
                pooled = hidden_states[:, -1, :]
            integrity_logits = self.integrity_head(pooled)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

            if mtp_logits is not None:
                mtp_labels = labels[..., 2:].contiguous()
                mtp_loss = F.cross_entropy(
                    mtp_logits.view(-1, self.config.vocab_size),
                    mtp_labels.view(-1),
                    ignore_index=-100,
                )
                loss = loss + self.config.mtp_loss_weight * mtp_loss

        if integrity_labels is not None and integrity_logits is not None:
            int_loss = F.cross_entropy(integrity_logits, integrity_labels)
            loss = int_loss if loss is None else (loss + self.config.integrity_loss_weight * int_loss)

        return OmniEdgeCausalLMOutput(
            loss=loss,
            logits=logits,
            mtp_logits=mtp_logits,
            integrity_logits=integrity_logits,
            past_key_values=new_caches,
            hidden_states=all_hidden,
        )

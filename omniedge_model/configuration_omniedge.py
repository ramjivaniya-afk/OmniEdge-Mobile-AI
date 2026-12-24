"""Configuration class for OmniEdge-Hybrid (Gemma 4 E4B + Qwen 3.5 unified architecture)."""

from typing import List, Optional
from transformers import PretrainedConfig


class OmniEdgeConfig(PretrainedConfig):
    model_type = "omniedge"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 512,
        intermediate_size: int = 1536,
        shared_intermediate_size: Optional[int] = None,
        num_hidden_layers: int = 8,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 2,
        head_dim: int = 64,
        # Hybrid attention pattern: "linear_attention" (Gated DeltaNet) vs "sliding_attention" vs "full_attention"
        layer_types: Optional[List[str]] = None,
        full_attention_interval: int = 4,
        sliding_window: int = 512,
        # Qwen 3.5 Gated DeltaNet linear attention params
        linear_conv_kernel_dim: int = 4,
        linear_num_key_heads: int = 4,
        linear_num_value_heads: int = 8,
        linear_key_head_dim: int = 64,
        linear_value_head_dim: int = 64,
        attn_output_gate: bool = True,
        # Gemma 4 KV cache sharing + Per-Layer Embeddings (PLE)
        num_kv_shared_layers: int = 2,
        hidden_size_per_layer_input: int = 64,
        use_per_layer_embeddings: bool = True,
        use_double_wide_mlp_shared: bool = True,
        # Positional embeddings (Proportional RoPE on global layers, full RoPE on local)
        max_position_embeddings: int = 32768,
        rope_theta_local: float = 10000.0,
        rope_theta_global: float = 1000000.0,
        partial_rotary_factor_global: float = 0.25,
        # Norms, activations, softcapping
        rms_norm_eps: float = 1e-6,
        hidden_act: str = "silu",
        final_logit_softcapping: Optional[float] = 30.0,
        tie_word_embeddings: bool = True,
        # Multi-Token Prediction (MTP from Qwen 3.5) & Built-in Integrity Head
        use_mtp_head: bool = True,
        mtp_loss_weight: float = 0.2,
        use_integrity_head: bool = True,
        num_integrity_classes: int = 3,  # 0=SAFE, 1=VERIFY_FACTS, 2=UNSAFE_BLOCK
        integrity_loss_weight: float = 0.15,
        # Quantization-Aware Training (Gemma 4 QAT)
        qat_bits: Optional[int] = None,
        # Special tokens
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = (
            shared_intermediate_size
            if shared_intermediate_size is not None
            else (intermediate_size * 2 if use_double_wide_mlp_shared else intermediate_size)
        )
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim

        if layer_types is None:
            # 3:1 Hybrid (3x Gated DeltaNet linear attention -> 1x Gated Full/Sliding Attention)
            # Final layer is always full_attention (like Gemma 4)
            layer_types = []
            for i in range(num_hidden_layers):
                if i == num_hidden_layers - 1:
                    layer_types.append("full_attention")
                elif (i + 1) % full_attention_interval == 0:
                    # Alternate sliding_attention and full_attention at attention checkpoints
                    attn_idx = (i + 1) // full_attention_interval
                    layer_types.append("full_attention" if attn_idx % 2 == 0 else "sliding_attention")
                else:
                    layer_types.append("linear_attention")
        self.layer_types = layer_types
        self.full_attention_interval = full_attention_interval
        self.sliding_window = sliding_window

        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_num_key_heads = linear_num_key_heads
        self.linear_num_value_heads = linear_num_value_heads
        self.linear_key_head_dim = linear_key_head_dim
        self.linear_value_head_dim = linear_value_head_dim
        self.attn_output_gate = attn_output_gate

        self.num_kv_shared_layers = num_kv_shared_layers
        self.hidden_size_per_layer_input = hidden_size_per_layer_input
        self.use_per_layer_embeddings = use_per_layer_embeddings
        self.use_double_wide_mlp_shared = use_double_wide_mlp_shared

        self.max_position_embeddings = max_position_embeddings
        self.rope_theta_local = rope_theta_local
        self.rope_theta_global = rope_theta_global
        self.partial_rotary_factor_global = partial_rotary_factor_global

        self.rms_norm_eps = rms_norm_eps
        self.hidden_act = hidden_act
        self.final_logit_softcapping = final_logit_softcapping

        self.use_mtp_head = use_mtp_head
        self.mtp_loss_weight = mtp_loss_weight
        self.use_integrity_head = use_integrity_head
        self.num_integrity_classes = num_integrity_classes
        self.integrity_loss_weight = integrity_loss_weight
        self.qat_bits = qat_bits
        self.initializer_range = initializer_range
        self.use_cache = use_cache

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @classmethod
    def from_preset(cls, preset: str = "micro", vocab_size: Optional[int] = None) -> "OmniEdgeConfig":
        """Factory presets ranging from CPU-trainable micro to 4B mobile-pro."""
        presets = {
            # CPU-trainable & instant APK-bundled edge model (~6M-12M params depending on vocab)
            "micro": dict(
                vocab_size=vocab_size or 4096,
                hidden_size=256,
                intermediate_size=640,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=64,
                linear_num_key_heads=4,
                linear_num_value_heads=4,
                linear_key_head_dim=64,
                linear_value_head_dim=64,
                num_kv_shared_layers=1,
                hidden_size_per_layer_input=32,
                max_position_embeddings=4096,
                use_double_wide_mlp_shared=False,
            ),
            # Qwen3.5-0.8B class (~0.9B active, ultra-fast on 4GB RAM Android phones)
            "nano": dict(
                vocab_size=vocab_size or 128000,
                hidden_size=1024,
                intermediate_size=3584,
                num_hidden_layers=24,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=128,
                linear_num_key_heads=8,
                linear_num_value_heads=16,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                num_kv_shared_layers=2,
                hidden_size_per_layer_input=128,
                max_position_embeddings=131072,
            ),
            # Gemma 4 E2B / Qwen3.5-2B class (~2.1B active, best balance for 6GB RAM phones)
            "mobile": dict(
                vocab_size=vocab_size or 248320,
                hidden_size=1792,
                intermediate_size=6144,
                num_hidden_layers=28,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=224,
                linear_num_key_heads=16,
                linear_num_value_heads=16,
                linear_key_head_dim=112,
                linear_value_head_dim=112,
                num_kv_shared_layers=3,
                hidden_size_per_layer_input=256,
                max_position_embeddings=131072,
            ),
            # Gemma 4 E4B / Qwen3.5-4B class (~4.2B active, flagship 8GB+ RAM phones)
            "pro": dict(
                vocab_size=vocab_size or 262144,
                hidden_size=2560,
                intermediate_size=9216,
                num_hidden_layers=36,
                num_attention_heads=16,
                num_key_value_heads=4,
                head_dim=256,
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                num_kv_shared_layers=4,
                hidden_size_per_layer_input=256,
                max_position_embeddings=262144,
            ),
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(presets.keys())}")
        return cls(**presets[preset])

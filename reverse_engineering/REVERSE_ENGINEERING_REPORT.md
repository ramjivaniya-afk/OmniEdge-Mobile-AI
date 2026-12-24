# Reverse Engineering Report: Google Gemma 4 E4B vs Qwen 3.5 (0.8B / 4B) -> OmniEdge-Hybrid AI

## 1. Exact Architectural Dissection (Verified from Official `config.json` & `chat_template.jinja`)

| Feature / Dimension | Google Gemma 4 E4B (`gemma-4-E4B-it`) | Alibaba Qwen 3.5 (`0.8B` / `4B`) | **OmniEdge-Hybrid (Our Combined Design)** |
| :--- | :--- | :--- | :--- |
| **Core Paradigm** | Decoder Transformer + PLE + KV Sharing | 3:1 Gated DeltaNet (Linear) + Gated Attention | **Hybrid 3:1 (Gated DeltaNet + Sliding/Global Gated Attn) + PLE + KV Sharing** |
| **Layers & Width** | 42 layers, `hidden=2560`, `mlp=10240` | 24L (`1024`/`3584`) or 32L (`2560`/`9216`) | Configurable Tiers: `nano` (0.8B-class), `mobile` (2B-class), `pro` (4B-class), plus `micro` (CPU-trainable demo) |
| **Attention Mechanism** | 5:1 `sliding_attention` (512) + `full_attention`, `head_dim=256/512`, QK-Norm | 3:1 `linear_attention` (Gated DeltaNet, `conv=4`) + `full_attention` (`attn_output_gate=true`) | **3:1 Hybrid**: 3× Gated DeltaNet ($O(n)$ memory) → 1× Gated Attention (Sliding or Full Global with QK-Norm + Output Gate) |
| **KV Cache Optimization** | **Cross-layer KV sharing** (`18/42` layers share K/V) + `p-RoPE (0.25)` | Linear attention constant-size recurrent state + GQA (`16Q:4KV`) | **Both**: DeltaNet constant state in 75% layers + **Cross-layer KV sharing** in upper attention layers + `p-RoPE (0.25)` |
| **Knowledge Capacity Trick** | **Per-Layer Embeddings (PLE)** (`256`-dim per layer, `mmap`-able) | Dense SwiGLU + 248K vocab | **Optional PLE Module** (`hidden_size_per_layer_input`) + **SwiGLU MLP** + **Tied Word Embeddings** |
| **Training Speedup / Decoding** | QAT + Softcapping (`30.0`) | **Multi-Token Prediction (MTP, 1 aux head)** | **MTP Head** (2-token lookahead training/speculative decode) + **Logit Softcapping (`30.0`)** + **QAT support** |
| **Multimodal & Special Modes** | ViT (150M) + USM Conformer Audio (305M) + `<|channel>thought` + Tool calls | ViT (`depth=12/24`, spatial merge 2) + `<think>` + XML Tool calls | Unified Chat Template supporting `<think>`, Tool Calling, Vision/Audio hooks + **Built-in Integrity Head** |
| **Safety & Integrity** | System prompt role | System prompt + reasoning guard | **Hardware/Model SHA-256 Integrity Manifest + Hidden-State Safety/Hallucination Probe + DPO Integrity Alignment** |

---

## 2. How "Copying & Merging Both Models' Data" Works Technically

Because `Gemma 4 E4B` (`vocab=262,144`, `gelu_pytorch_tanh`, `PLE`, `GQA`) and `Qwen 3.5` (`vocab=248,320`, `silu` SwiGLU, `Gated DeltaNet`, `MRoPE`) have **incompatible weight tensor shapes and tokenizers**, raw weights cannot be pasted together directly. Instead, our pipeline combines both models in three real, trainable ways:

1. **Architectural Synthesis (`omniedge_model/`)**:
   A clean Hugging Face `PreTrainedModel` (`OmniEdgeForCausalLM`) combining Gemma 4's PLE, Cross-Layer KV Sharing, Sliding/Global Attention, QK-Norm, and Softcapping with Qwen 3.5's Gated DeltaNet, Output-Gated Attention, SwiGLU, and Multi-Token Prediction (MTP).
2. **Dual-Teacher Knowledge Distillation (`training/distill_teachers.py`)**:
   Extracts & merges knowledge from **both** `google/gemma-4-E4B-it` and `Qwen/Qwen3.5-0.8B` / `Qwen/Qwen3.5-4B` into a single unified dataset:
   - Teacher-A (**Gemma 4 E4B**): Tool-use precision, concise mobile answers, multimodal/audio grounding, safe refusal behavior.
   - Teacher-B (**Qwen 3.5 0.8B / 4B**): Deep step-by-step `<think>` reasoning, coding/math accuracy, and Hindi/Hinglish/multilingual fluency.
   - Supports **Response Distillation (SFT)**, **Soft-Logit KL Distillation**, and **DPO Integrity Preference Pairs**.
3. **Continuous Training & Edge Export (`training/train_omniedge.py` & `training/export_mobile.py`)**:
   - Supports **From-Scratch Pretraining**, **LoRA / QLoRA (`peft`)**, **DPO Integrity Alignment**, and **QAT (Quantization-Aware Training)**.
   - Exports directly to **`.omni` (INT8/INT4 quantized mobile binary with SHA-256 Integrity Manifest)** for our Android APK, plus **Hugging Face `safetensors`** for continued training.

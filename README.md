# OmniEdge-Hybrid AI Studio (Gemma 4 E4B + Qwen 3.5 Fusion + Android APK)

## Project Structure
- `reverse_engineering/` — Official `config.json`, `tokenizer_config.json`, `chat_template.jinja` from `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, and `REVERSE_ENGINEERING_REPORT.md`.
- `omniedge_model/` — Unified trainable Hugging Face `PreTrainedModel` (`OmniEdgeConfig`, `OmniEdgeForCausalLM`) combining:
  - **Gemma 4 E4B**: Per-Layer Embeddings (PLE), Cross-Layer KV Cache Sharing, Alternating Sliding-Window + Global Attention, Proportional RoPE (`p-RoPE`), QK-Norm, Final Logit Softcapping, QAT.
  - **Qwen 3.5**: 3:1 Gated DeltaNet Linear Attention + Gated Full Attention, SwiGLU MLP, Multi-Token Prediction (MTP), Dual `<think>` / Non-Thinking template.
  - **OmniEdge Integrity**: Built-in Hidden-State Integrity Head (`SAFE` / `VERIFY_FACTS` / `UNSAFE_BLOCK`).
- `training/` — Continuous training & distillation suite:
  - `distill_teachers.py` (`--mode hf` for full GPU distillation from Gemma 4 E4B + Qwen 3.5, or `--mode seed` for CPU bootstrap).
  - `train_omniedge.py` (`--train_mode pretrain` or `--train_mode lora` with PEFT + QAT).
  - `export_mobile.py` (INT8 `.omni` binary + `integrity_manifest.json` SHA-256 + `mobile_vocab.json`).
- `android-app/` — Native Android Material 3 APK running `OmniEdgeEngine` (INT8 `.omni`) + MediaPipe GenAI (`.task`) + `IntegrityGuard` + LoRA Feedback Collector.

## Quick Commands to Keep Training & Improving Your Model
```bash
# 1. Distill real knowledge from Gemma 4 E4B + Qwen 3.5-4B on GPU:
.venv/bin/python training/distill_teachers.py --mode hf --prompts data/my_prompts.jsonl --output data/distilled_gpu.jsonl

# 2. Train a bigger preset (nano ~0.9B, mobile ~2.1B, pro ~4.2B) or LoRA fine-tune on APK feedback:
.venv/bin/python training/train_omniedge.py --train_mode lora --base_checkpoint checkpoints/omniedge-micro --data data/omniedge_feedback_train.jsonl --output_dir checkpoints/omniedge-v2

# 3. Export new INT8 mobile bundle with fresh SHA-256 Integrity Manifest:
.venv/bin/python training/export_mobile.py --checkpoint checkpoints/omniedge-v2 --export_dir exports/mobile_bundle
```

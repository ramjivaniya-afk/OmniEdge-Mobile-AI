"""Unified Training & Continuous Fine-Tuning Script for OmniEdge-Hybrid.

Supports:
1. Pre-training / Scratch Distillation (`--train_mode pretrain`)
2. LoRA / PEFT Continuous Fine-Tuning (`--train_mode lora`) so the user can
   keep training and improving the model with their own data or APK feedback!
3. Quantization-Aware Training (`--qat_bits 4` or `8`)
4. Multi-Token Prediction (MTP) + Integrity Head joint optimization
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omniedge_model import OmniEdgeConfig, OmniEdgeForCausalLM
from omniedge_model.tokenizer_utils import UNIFIED_CHAT_TEMPLATE, train_omniedge_tokenizer


class DistilledChatDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_length: int = 384):
        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        for r in rows:
            messages = []
            if r.get("system"):
                messages.append({"role": "system", "content": r["system"]})
            messages.append({"role": "user", "content": r["user"]})
            messages.append(
                {
                    "role": "assistant",
                    "thinking": r.get("thinking", ""),
                    "content": r["assistant"],
                }
            )
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "integrity_label": torch.tensor(int(r.get("integrity_label", 0)), dtype=torch.long),
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def main():
    parser = argparse.ArgumentParser(description="Train / Fine-Tune OmniEdge-Hybrid")
    parser.add_argument("--data", default="data/distilled_train.jsonl")
    parser.add_argument("--output_dir", default="checkpoints/omniedge-micro")
    parser.add_argument("--preset", choices=["micro", "nano", "mobile", "pro"], default="micro")
    parser.add_argument("--train_mode", choices=["pretrain", "lora"], default="pretrain")
    parser.add_argument("--base_checkpoint", default=None, help="Existing checkpoint to resume/LoRA-tune")
    parser.add_argument("--vocab_size", type=int, default=2048)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--qat_bits", type=int, default=8, help="Set 4 or 8 for QAT, 0 to disable")
    parser.add_argument("--lora_r", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load or train unified tokenizer
    if args.base_checkpoint and Path(args.base_checkpoint, "tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)
    else:
        with open(args.data, "r", encoding="utf-8") as f:
            corpus = []
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    corpus.extend([r.get("system", ""), r.get("user", ""), r.get("thinking", ""), r.get("assistant", "")])
        tokenizer = train_omniedge_tokenizer(corpus, args.output_dir, vocab_size=args.vocab_size)

    # 2. Load or initialize OmniEdge-Hybrid model
    if args.base_checkpoint:
        print(f"[Train] Loading base checkpoint from {args.base_checkpoint}...")
        model = OmniEdgeForCausalLM.from_pretrained(args.base_checkpoint)
    else:
        cfg = OmniEdgeConfig.from_preset(args.preset, vocab_size=len(tokenizer))
        cfg.bos_token_id = tokenizer.bos_token_id
        cfg.eos_token_id = tokenizer.eos_token_id
        cfg.pad_token_id = tokenizer.pad_token_id
        cfg.qat_bits = args.qat_bits if args.qat_bits in (4, 8) else None
        model = OmniEdgeForCausalLM(cfg)
        tokenizer.save_pretrained(args.output_dir)

    if args.train_mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Device={device} | Total params={total_params:,} | Trainable={trainable_params:,}")

    model.to(device)
    model.train()

    dataset = DistilledChatDataset(args.data, tokenizer, max_length=args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for batch in loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
                integrity_labels=batch["integrity_label"].to(device),
                use_cache=False,
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(out.loss.item())
            steps += 1
        avg_loss = total_loss / max(1, steps)
        print(f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} ppl={math.exp(min(avg_loss, 12)):.2f}")

    if args.train_mode == "lora":
        # Merge LoRA adapters cleanly back into base checkpoint for mobile export
        merged = model.merge_and_unload()
        merged.save_pretrained(args.output_dir)
    else:
        model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    if args.base_checkpoint:
        src_vocab = Path(args.base_checkpoint) / "mobile_vocab.json"
        if src_vocab.exists():
            (Path(args.output_dir) / "mobile_vocab.json").write_bytes(src_vocab.read_bytes())
    print(f"[Train] Saved trainable HuggingFace checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()

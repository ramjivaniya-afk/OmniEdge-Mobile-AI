"""Mobile INT8 Quantized Exporter + Cryptographic Integrity Manifest Generator.

Exports a trained OmniEdgeForCausalLM checkpoint into:
1. `omniedge_mobile.omni` (compact binary INT8 weight bundle with tensor directory)
2. `integrity_manifest.json` (SHA-256 weight digest + config metadata for APK verification)
3. `mobile_vocab.json` (tokenizer vocabulary & merges for Android)
"""

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from omniedge_model import OmniEdgeForCausalLM


MAGIC = b"OMNIEDGE1"


def quantize_tensor_int8(tensor: torch.Tensor):
    """Symmetric per-tensor or per-row INT8 quantization for fast mobile inference."""
    arr = tensor.detach().cpu().float().numpy()
    if arr.ndim == 2:
        scales = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True) / 127.0, 1e-8).astype(np.float32)
        q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
        return q, scales.squeeze(-1)
    else:
        scale = np.array([max(float(np.max(np.abs(arr))) / 127.0, 1e-8)], dtype=np.float32)
        q = np.clip(np.round(arr / scale[0]), -127, 127).astype(np.int8)
        return q, scale


def export_to_omni(checkpoint_dir: str, export_dir: str):
    os.makedirs(export_dir, exist_ok=True)
    model = OmniEdgeForCausalLM.from_pretrained(checkpoint_dir)
    model.eval()

    state = model.state_dict()
    tensor_records = []
    payload_chunks = []
    offset = 0

    for name, param in state.items():
        q_arr, scales = quantize_tensor_int8(param)
        q_bytes = q_arr.tobytes()
        s_bytes = scales.astype(np.float32).tobytes()
        tensor_records.append(
            {
                "name": name,
                "shape": list(param.shape),
                "q_offset": offset,
                "q_bytes": len(q_bytes),
                "scale_offset": offset + len(q_bytes),
                "scale_count": int(scales.size),
            }
        )
        payload_chunks.append(q_bytes)
        payload_chunks.append(s_bytes)
        offset += len(q_bytes) + len(s_bytes)

    header_json = json.dumps(
        {
            "architecture": "omniedge-hybrid-v1",
            "quantization": "INT8_SYMMETRIC",
            "config": model.config.to_dict(),
            "tensors": tensor_records,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    omni_path = Path(export_dir) / "omniedge_mobile.omni"
    with open(omni_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(header_json)))
        f.write(header_json)
        for chunk in payload_chunks:
            f.write(chunk)

    # Compute SHA-256 Integrity Digest
    sha256 = hashlib.sha256()
    with open(omni_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)
    digest = sha256.hexdigest()
    size_bytes = omni_path.stat().st_size

    # Copy mobile_vocab.json if present
    vocab_src = Path(checkpoint_dir) / "mobile_vocab.json"
    vocab_sha = ""
    if vocab_src.exists():
        vocab_dst = Path(export_dir) / "mobile_vocab.json"
        vocab_bytes = vocab_src.read_bytes()
        vocab_dst.write_bytes(vocab_bytes)
        vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()

    manifest = {
        "model_name": "OmniEdge-Hybrid (Gemma4 + Qwen3.5 Fusion)",
        "format": "OMNI_INT8",
        "file": "omniedge_mobile.omni",
        "size_bytes": size_bytes,
        "sha256": digest,
        "vocab_sha256": vocab_sha,
        "config_summary": {
            "hidden_size": model.config.hidden_size,
            "num_hidden_layers": model.config.num_hidden_layers,
            "layer_types": model.config.layer_types,
            "num_kv_shared_layers": model.config.num_kv_shared_layers,
            "use_per_layer_embeddings": model.config.use_per_layer_embeddings,
            "use_mtp_head": model.config.use_mtp_head,
            "use_integrity_head": model.config.use_integrity_head,
            "vocab_size": model.config.vocab_size,
        },
        "integrity_policy": {
            "verify_sha256_on_load": True,
            "enforce_safety_guardrails": True,
            "offline_only_vault": True,
        },
    }
    manifest_path = Path(export_dir) / "integrity_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[Export] Mobile binary: {omni_path} ({size_bytes / (1024*1024):.2f} MB)")
    print(f"[Export] SHA-256: {digest}")
    print(f"[Export] Manifest: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/omniedge-micro")
    parser.add_argument("--export_dir", default="exports/mobile_bundle")
    args = parser.parse_args()
    export_to_omni(args.checkpoint, args.export_dir)

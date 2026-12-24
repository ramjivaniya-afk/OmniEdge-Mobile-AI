"""Unified Tokenizer & Chat Template utilities for OmniEdge-Hybrid.

Combines Gemma 4 special tokens (<|turn>, <|channel>, <|think|>, <|tool_call>)
with Qwen 3.5 thinking/tool tags (<think>, </think>, <tool_call>) and
OmniEdge Integrity tokens (<|integrity_ok|>, <|integrity_warn|>, <|integrity_block|>).
"""

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<pad>",          # 0
    "<bos>",          # 1
    "<eos>",          # 2
    "<unk>",          # 3
    "<|im_start|>",   # 4
    "<|im_end|>",     # 5
    "<|turn>",        # 6
    "<turn|>",        # 7
    "<think>",        # 8
    "</think>",       # 9
    "<tool_call>",    # 10
    "</tool_call>",   # 11
    "<tool_response>",# 12
    "</tool_response>",# 13
    "<|image|>",      # 14
    "<|audio|>",      # 15
    "<|video|>",      # 16
    "<|integrity_ok|>",    # 17
    "<|integrity_warn|>",  # 18
    "<|integrity_block|>", # 19
]

UNIFIED_CHAT_TEMPLATE = """{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\n' -}}
{%- if message.get('thinking') -%}
{{- '<think>\n' + message['thinking'] + '\n</think>\n' -}}
{%- endif -%}
{{- message['content'] + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}"""


def train_omniedge_tokenizer(
    texts: Iterable[str],
    output_dir: str,
    vocab_size: int = 4096,
) -> PreTrainedTokenizerFast:
    """Train a Byte-Level BPE tokenizer supporting English, Hindi (Devanagari), Hinglish, and Code."""
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=SPECIAL_TOKENS[4:],
        chat_template=UNIFIED_CHAT_TEMPLATE,
    )
    fast_tok.save_pretrained(output_dir)

    # Also export a compact vocab table for the Android native/Kotlin engine
    vocab_map: Dict[str, int] = tokenizer.get_vocab()
    ordered = [tok for tok, _ in sorted(vocab_map.items(), key=lambda kv: kv[1])]
    with open(Path(output_dir) / "mobile_vocab.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size": len(ordered),
                "bos_id": fast_tok.bos_token_id,
                "eos_id": fast_tok.eos_token_id,
                "pad_id": fast_tok.pad_token_id,
                "im_start_id": fast_tok.convert_tokens_to_ids("<|im_start|>"),
                "im_end_id": fast_tok.convert_tokens_to_ids("<|im_end|>"),
                "think_start_id": fast_tok.convert_tokens_to_ids("<think>"),
                "think_end_id": fast_tok.convert_tokens_to_ids("</think>"),
                "tokens": ordered,
                "merges": [],
            },
            f,
            ensure_ascii=False,
        )
    # Extract BPE merges from tokenizer json for exact on-device BPE encoding
    tok_json = json.loads(tokenizer.to_str())
    merges = tok_json.get("model", {}).get("merges", [])
    with open(Path(output_dir) / "mobile_vocab.json", "r+", encoding="utf-8") as f:
        data = json.load(f)
        data["merges"] = merges
        f.seek(0)
        json.dump(data, f, ensure_ascii=False)
        f.truncate()

    return fast_tok

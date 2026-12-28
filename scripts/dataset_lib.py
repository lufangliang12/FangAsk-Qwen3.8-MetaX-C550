# -*- coding: utf-8 -*-
"""SFT数据tokenize：只对assistant段算loss。改写自实施包附录B。
单独运行自检: BASE_MODEL=<基座路径> python scripts/dataset_lib.py"""
import json, os
from datasets import Dataset

def read_chat_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            msgs = json.loads(line).get("messages")
            if not msgs or len(msgs) < 3:
                raise ValueError(f"第{ln}行messages不完整")
            rows.append(msgs)
    return rows

def encode_one(msgs, tokenizer, max_len):
    full = tokenizer.apply_chat_template(msgs, tokenize=False,
                                         add_generation_prompt=False, enable_thinking=False)
    prefix = tokenizer.apply_chat_template(msgs[:-1], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    full_ids_all = tokenizer(full, add_special_tokens=False)["input_ids"]
    full_ids = full_ids_all[:max_len]
    n_prefix = min(len(tokenizer(prefix, add_special_tokens=False)["input_ids"]), len(full_ids))
    labels = [-100] * n_prefix + list(full_ids[n_prefix:])
    return {"input_ids": full_ids, "labels": labels,
            "has_supervision": any(x != -100 for x in labels),
            "truncated": len(full_ids_all) > max_len}

def build_dataset(path, tokenizer, max_len=1024):
    rows = read_chat_jsonl(path)
    encoded, dropped, trunc = [], 0, 0
    for msgs in rows:
        item = encode_one(msgs, tokenizer, max_len)
        if not item["has_supervision"]:
            dropped += 1; continue
        trunc += int(item["truncated"]); encoded.append(item)
    print(f"[data] 读取{len(rows)} 保留{len(encoded)} 丢弃{dropped} 截断{trunc}")
    if trunc:
        print(f"[warn] {trunc}条超max_len={max_len}被截断，方问样本短，出现截断先查system prompt")
    ds = Dataset.from_list(encoded)
    return ds.remove_columns([c for c in ("has_supervision", "truncated") if c in ds.column_names])

class ResponseOnlyCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id
    def __call__(self, features):
        import torch
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append([1] * len(f["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(input_ids),
                "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

if __name__ == "__main__":
    from transformers import AutoTokenizer
    base = os.environ.get("BASE_MODEL", "Qwen/Qwen3.8-27B")
    tok = AutoTokenizer.from_pretrained(base)  # 不用trust_remote_code，Qwen3官方权重不需要
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    here = os.path.dirname(os.path.abspath(__file__))
    ds = build_dataset(os.path.join(here, "..", "data", "sft_chat.jsonl"), tok, 1024)
    s = ds[0]; ids, labs = s["input_ids"], s["labels"]
    n = sum(1 for x in labs if x != -100)
    print(f"[check] 样本{len(ds)} 首条总token {len(ids)} 监督token {n} ({n/len(ids):.1%})")
    print(tok.decode([i for i, l in zip(ids, labs) if l != -100])[:200])
    print("[ok] mask正常" if n / len(ids) >= 0.05 else "[warn] 监督比例过低，查chat template")

# -*- coding: utf-8 -*-
"""方问SFT（DoRA）：冒烟 python scripts/train_sft.py --max-steps 10
全量 python scripts/train_sft.py
578条/batch1/累积16/3epoch ≈ 111步。改写自实施包附录C，r16 alpha32。"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import TrainingArguments, Trainer, set_seed
from common import DATA_DIR, OUT_SFT, pick_dtype, load_tokenizer, load_base, attach_dora, vram_report
from dataset_lib import build_dataset, ResponseOnlyCollator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--no-dora", action="store_true", help="peft不支持DoRA时降级普通LoRA")
    ap.add_argument("--no-eval", action="store_true", help="关训练中途eval省时间")
    args = ap.parse_args()
    set_seed(42); os.makedirs(OUT_SFT, exist_ok=True)
    dtype = pick_dtype(torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} dtype={dtype} dora={not args.no_dora}")
    vram_report(torch, "start")
    tok = load_tokenizer()
    model = load_base(torch, dtype)
    model.to(device)  # 先上GPU再挂DoRA，CPU上算magnitude范数太慢
    model.gradient_checkpointing_enable()  # 27B/64GB必开
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()  # 检查点+LoRA必需，否则梯度断
    vram_report(torch, "after_load")
    model = attach_dora(model, r=args.r, alpha=args.r * 2, use_dora=not args.no_dora)
    model.to(device); vram_report(torch, "after_lora")
    ds = build_dataset(os.path.join(DATA_DIR, "sft_chat.jsonl"), tok, args.max_len)
    split = ds.train_test_split(test_size=max(1, int(len(ds) * 0.1)), seed=42)
    train_ds, eval_ds = split["train"], split["test"]
    print(f"[data] train={len(train_ds)} eval={len(eval_ds)}")
    common = dict(output_dir=OUT_SFT, per_device_train_batch_size=1,
                  gradient_accumulation_steps=16, learning_rate=args.lr,
                  num_train_epochs=args.epochs, lr_scheduler_type="cosine",
                  warmup_steps=2, logging_steps=1, save_steps=30,
                  save_total_limit=3, max_grad_norm=1.0, report_to="none", seed=42,
                  dataloader_num_workers=0, dataloader_pin_memory=False,
                  remove_unused_columns=False,
                  bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
                  optim="adamw_torch", gradient_checkpointing=True,
                  max_steps=args.max_steps)
    if args.no_eval:
        targs = TrainingArguments(eval_strategy="no", **common)
    else:
        targs = TrainingArguments(eval_strategy="steps", eval_steps=30, **common)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=eval_ds, data_collator=ResponseOnlyCollator(tok.pad_token_id))
    trainer.train(); vram_report(torch, "after_train")
    if args.max_steps > 0:
        print("[smoke] 冒烟完成，不覆盖正式adapter目录语义，确认loss下降+显存峰值后跑全量")
    model.save_pretrained(OUT_SFT, safe_serialization=True)
    tok.save_pretrained(OUT_SFT)
    print(f"[done] SFT adapter -> {OUT_SFT}")

if __name__ == "__main__":
    main()

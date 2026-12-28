# -*- coding: utf-8 -*-
"""方问ORPO对齐：从SFT adapter继续训。python scripts/train_orpo.py [--max-steps 10]
225对/batch1/累积16/2epoch ≈ 30步。lr低于SFT一档(5e-5)，beta=0.1。
trl版本差异大：先check_env确认ORPO可用；报错先看README回滚点。"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from datasets import load_dataset
from transformers import set_seed
from peft import PeftModel
from common import DATA_DIR, OUT_SFT, OUT_ORPO, pick_dtype, load_tokenizer, load_base, vram_report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--adapter", default=OUT_SFT, help="起始adapter，默认SFT产物")
    args = ap.parse_args()
    set_seed(42); os.makedirs(OUT_ORPO, exist_ok=True)
    if not os.path.isdir(args.adapter):
        raise SystemExit(f"找不到SFT adapter: {args.adapter}，先跑train_sft.py全量")
    from trl import ORPOTrainer, ORPOConfig
    dtype = pick_dtype(torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} dtype={dtype}")
    tok = load_tokenizer()
    base = load_base(torch, dtype)
    base.gradient_checkpointing_enable()
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    model.print_trainable_parameters(); model.to(device)
    vram_report(torch, "after_load")
    ds = load_dataset("json", data_files=os.path.join(DATA_DIR, "orpo.jsonl"), split="train")
    print(f"[data] orpo pairs={len(ds)}")
    cfg_kwargs = dict(output_dir=OUT_ORPO, per_device_train_batch_size=1,
                      gradient_accumulation_steps=16, learning_rate=args.lr,
                      num_train_epochs=args.epochs, lr_scheduler_type="cosine",
                      warmup_ratio=0.03, logging_steps=1, save_steps=30,
                      save_total_limit=2, max_grad_norm=1.0, report_to="none", seed=42,
                      dataloader_num_workers=0, dataloader_pin_memory=False,
                      bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
                      optim="adamw_torch", gradient_checkpointing=True,
                      beta=args.beta, max_length=1024, max_prompt_length=768,
                      max_steps=args.max_steps)
    try:
        cfg = ORPOConfig(**cfg_kwargs)
    except TypeError as e:
        # 旧版trl参数名差异：去掉不支持的键重试一次
        print("[warn] ORPOConfig参数不兼容，降级重试:", e)
        for k in ("max_prompt_length", "dataloader_pin_memory"):
            cfg_kwargs.pop(k, None)
        cfg = ORPOConfig(**cfg_kwargs)
    try:
        trainer = ORPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    except TypeError:
        trainer = ORPOTrainer(model=model, args=cfg, train_dataset=ds, tokenizer=tok)
    trainer.train(); vram_report(torch, "after_train")
    model.save_pretrained(OUT_ORPO, safe_serialization=True)
    tok.save_pretrained(OUT_ORPO)
    print(f"[done] ORPO adapter -> {OUT_ORPO}")

if __name__ == "__main__":
    main()

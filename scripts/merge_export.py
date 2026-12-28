# -*- coding: utf-8 -*-
"""合并adapter回基座（可选）：python scripts/merge_export.py [--adapter DIR] [--on-gpu]
内存<80GB拒绝CPU合并。默认不合并也能用：推理现挂adapter。改写自实施包附录D。"""
import argparse, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from common import BASE, OUT_ORPO

def mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except Exception:
        pass
    return -1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=OUT_ORPO)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(OUT_ORPO), "fangask-merged"))
    ap.add_argument("--on-gpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not os.path.isdir(args.adapter):
        raise SystemExit(f"找不到adapter: {args.adapter}")
    avail = mem_available_gb()
    print(f"[mem] 可用内存 {avail:.1f} GB")
    if 0 < avail < 80 and not args.on_gpu and not args.force:
        raise SystemExit("内存<80GB，CPU合并会被OOM kill。改--on-gpu或跳过合并现挂adapter")
    if args.on_gpu:
        free, total = torch.cuda.mem_get_info(0)
        print(f"[vram] 空闲{free/1024**3:.1f}GB 总{total/1024**3:.1f}GB")
        if free / 1024**3 < 58 and not args.force:
            raise SystemExit("显存不够54GB权重+中间副本，改CPU方式")
        base = AutoModelForCausalLM.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda")
    else:
        base = AutoModelForCausalLM.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu")
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="10GB")
    AutoTokenizer.from_pretrained(BASE).save_pretrained(args.out)
    bak = os.path.join(args.out, "_adapter_backup")
    if not os.path.isdir(bak):
        shutil.copytree(args.adapter, bak)
    print(f"[done] 合并模型 -> {args.out}（adapter备份在{bak}）")

if __name__ == "__main__":
    main()

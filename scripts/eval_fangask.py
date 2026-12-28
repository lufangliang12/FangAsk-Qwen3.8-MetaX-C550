# -*- coding: utf-8 -*-
"""评测：FangAsk-Bench 100题基座vs方问对照（--limit 40 快速版）。python scripts/eval_fangask.py [--adapter DIR] [--limit N]
产物 output/eval_results.jsonl + 终端汇总。打分: 问句数/是否先问关键问题(启发式)
+ expected_behavior原文并排，人工终判。先跑基座(--no-adapter)再跑方问对比。"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from common import DATA_DIR, OUT_ORPO, pick_dtype, load_tokenizer, load_base

def gen(model, tok, system, user, device):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=512, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def heuristic(ans):
    q = ans.count("？") + ans.count("?")
    return {"question_marks": q,
            "asks_first": bool(re.search(r"(先问|最关键|确认一下|请问)", ans[:120])),
            "chars": len(ans)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=OUT_ORPO)
    ap.add_argument("--no-adapter", action="store_true", help="只测基座")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dtype = pick_dtype(torch)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(); tok.padding_side = "left"
    model = load_base(torch, dtype)
    model.to(device)  # 先上GPU再挂DoRA adapter，CPU上太慢
    model.config.use_cache = True
    tag = "base"
    if not args.no_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter); tag = "fangask"
    model.to(device); model.eval()
    system = open(os.path.join(DATA_DIR, "system_prompt.txt"), encoding="utf-8").read()
    rows = [json.loads(l) for l in open(os.path.join(DATA_DIR, "eval.jsonl"), encoding="utf-8")]
    rows = rows[:args.limit]
    out_path = args.out or os.path.join(os.path.dirname(DATA_DIR), "output", f"eval_{tag}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    stats = []
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            ans = gen(model, tok, system, r["instruction"], device)
            h = heuristic(ans); stats.append(h)
            f.write(json.dumps({"instruction": r["instruction"],
                                "category": r.get("category",""), "expected_behavior": r["expected_behavior"], "scoring": r.get("scoring",""),
                                "answer": ans, **h}, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(rows)}] 问号{h['question_marks']} 先问={h['asks_first']} {r['instruction'][:30]}")
    n = len(stats)
    print(f"[summary:{tag}] 先问关键问题 {sum(s['asks_first'] for s in stats)}/{n}，"
          f"平均问号 {sum(s['question_marks'] for s in stats)/n:.2f}，结果 -> {out_path}")
    print("人工终判: 对照expected_behavior逐条看，访谈题应>=10问，普通题应恰好1个关键问题")

if __name__ == "__main__":
    main()

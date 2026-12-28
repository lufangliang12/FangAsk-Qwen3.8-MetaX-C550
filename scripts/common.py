# -*- coding: utf-8 -*-
"""共享加载逻辑：基座+DoRA adapter。参数按578条/r32/alpha64/max_len1024。"""
import os
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen3.8-27B")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
OUT_SFT = os.path.join(HERE, "..", "output", "fangask-sft")
OUT_ORPO = os.path.join(HERE, "..", "output", "fangask-orpo")
TARGET = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

def pick_dtype(torch):
    if torch.cuda.is_available():
        try:
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            return torch.float16
    return torch.float32

def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)  # 官方权重无需trust_remote_code
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok

def load_base(torch, dtype):
    from transformers import AutoModelForCausalLM
    model = None
    for attn in os.environ.get("ATTN_IMPL", "eager,sdpa").split(","):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                BASE, attn_implementation=attn, torch_dtype=dtype, low_cpu_mem_usage=True)
            print(f"[model] attn={attn}"); break
        except Exception as e:
            print(f"[model] {attn}不可用: {type(e).__name__}")
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.config.use_cache = False
    return model

def attach_dora(model, r=16, alpha=32, use_dora=True):
    from peft import LoraConfig, get_peft_model, TaskType
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha,
                     lora_dropout=0.05, target_modules=TARGET, bias="none",
                     use_dora=use_dora)
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model

def vram_report(torch, tag):
    if not torch.cuda.is_available():
        return
    try:
        free, total = torch.cuda.mem_get_info(0)
        print(f"[vram:{tag}] 已用{(total-free)/1024**3:.1f}GB 总{total/1024**3:.1f}GB 余{free/1024**3:.1f}GB")
    except Exception:
        pass

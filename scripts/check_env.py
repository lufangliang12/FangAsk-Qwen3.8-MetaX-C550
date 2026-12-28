# -*- coding: utf-8 -*-
"""方问训练前环境自检：python scripts/check_env.py
改写自实施包附录A。27B bf16 权重约54GB，64GB卡余量4-7GB。"""
import os, sys
NEED_WEIGHT_GB, NEED_FRAMEWORK_GB, NEED_LORA_GB = 54.0, 1.5, 2.4
print("python:", sys.version.split()[0])
try:
    import torch; print("torch:", torch.__version__)
except Exception as e:
    print("torch导入失败:", e, "\n→ 装MACA版PyTorch，不要pip默认CUDA版"); sys.exit(1)
for pkg in ("transformers", "peft", "trl", "datasets", "accelerate"):
    try:
        m = __import__(pkg); print(f"{pkg}: {getattr(m,'__version__','unknown')}")
    except Exception:
        print(f"{pkg}: 未安装")
# peft DoRA / trl ORPO 能力探测
try:
    from peft import LoraConfig
    import inspect
    print("peft use_dora 支持:", "use_dora" in inspect.signature(LoraConfig.__init__).parameters)
except Exception as e:
    print("peft探测失败:", e)
try:
    from trl import ORPOTrainer, ORPOConfig  # noqa
    print("trl ORPO 支持: True")
except Exception as e:
    print("trl ORPO 支持: False ->", type(e).__name__, "（ORPO阶段需升级trl或改DPO）")
avail = torch.cuda.is_available()
print("torch.cuda.is_available():", avail)
total_gb = 0.0
if avail:
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem = getattr(props, "total_memory", 0) / 1024**3
        print(f"[{i}] {torch.cuda.get_device_name(i)} 显存 {mem:.1f} GB")
        if i == 0: total_gb = mem
    head = total_gb - (NEED_WEIGHT_GB + NEED_FRAMEWORK_GB + NEED_LORA_GB)
    print(f"打底开销 {NEED_WEIGHT_GB+NEED_FRAMEWORK_GB+NEED_LORA_GB:.1f} GB，激活余量 {head:.1f} GB")
    print("判读:", "max_len可2048+" if head >= 12 else
          "max_len 1024-1536，梯度检查点必开" if head >= 4 else
          "max_len降768" if head > 0 else "装不下，降级模型或两卡")
    for dt, label in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        try:
            x = torch.randn(8, 8, device="cuda", dtype=dt); (x @ x).to("cpu")
            print(label, "可用")
        except Exception as e:
            print(label, "不可用", type(e).__name__)
    try:
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        lin = torch.nn.Linear(256, 256).to("cuda", dtype=dt)
        x = torch.randn(4, 256, device="cuda", dtype=dt)
        loss = lin(x).float().pow(2).mean(); loss.backward()
        print(f"前向+反向 OK loss={loss.item():.4f} grad={lin.weight.grad is not None}")
    except Exception as e:
        print("前向/反向失败:", type(e).__name__, e, "\n→ 先找厂商要能跑通的torch")
for k in ("MACA_PATH", "CUDA_VISIBLE_DEVICES", "MX_VISIBLE_DEVICES", "BASE_MODEL"):
    print(k, "=", os.environ.get(k, "(未设置)"))
print("结论: 识别到卡+余量>=4GB+前反向OK → 跑冒烟 train_sft.py --max-steps 10")

# 方问 FangAsk · Qwen3.8-27B on MetaX C550

**把一个人的工作方法蒸馏进 27B 模型，国产卡单卡训完。**

> 本文及训练用了 AI 辅助。

## 重点速览

- **模型**：方问 FangAsk，DoRA adapter 620MB（可训练参数 1.62 亿，占基座 0.6%）
- **基座**：[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)，Apache-2.0
- **硬件**：沐曦曦云 C550 64GB 单卡，MACA 3.10.2（算力来自沐曦开发者活动 AI4S 方向）
- **数据**：SFT 578 条，本地脱敏清洗；自建评测集 FangAsk-Bench 100 题
- **训练**：DoRA r32，1 epoch 33 步，33.8 分钟，loss 3.654 → 1.7–2.3
- **结果**：40 题对照人工分 **47/80 vs 基座 42/80**，先问命中 22/40 vs 7/40
- **下载**：[ModelScope 模型仓](https://modelscope.cn/models/llff3498/FangAsk-Qwen3.8-MetaX-C550)
- **联系**：3498603282@qq.com

目标三件：缺信息先问一个最关键问题；按职业与日历排目标、主动询问；短指令守规矩。

![流程图](assets/flowchart.svg)

## 2026-12-28 当天时间线

**数据清洗（训练前）**：对话日志、规矩文件与自备数据包全部本地脱敏清洗，正则自查无敏感命中。产出 SFT 578 条、偏好对 225 对、FangAsk-Bench 评测 100 题（主动提问/日历权重/主动询问/按规矩/风格五类）。

**17:09 租沐曦 C550**：券内 C500 主机售罄，改租曦云 C550 64GB 单卡。基座权重实例上现成，不用下载 56GB。

**Jupyter 打不开，改 SSH**：实例显示运行中，Jupyter 却一直空白/拒绝连接，核实为服务未真正就绪、端口未监听。放弃网页入口，改走 SSH 连通。教训：平台显示运行中，不等于服务可用。

**冒烟崩溃与修复**：装 peft/trl 后冒烟，权重加载完成、显存账算好，第一步崩在 Triton 沐曦后端找不到 MACA 路径。补 `MACA_PATH`、手动拼 `LD_LIBRARY_PATH` 后修复。CUDA 生态开箱即用的东西，国产卡要自己组装。

**提速对比**：eager / sdpa / flash_attention_2 三种注意力步时完全一样，约 62–65 秒/步，瓶颈不在注意力。2 epoch 需约 68 分钟超预算，按预案降为 1 epoch，关训练中途评测，max_len 1024（数据零截断）。

**18:20–18:55 正式训练**：DoRA r=32、alpha=64、batch 1 × 梯度累积 16、lr 1e-4 cosine、梯度检查点、bf16。33 步，步时约 62 秒，显存峰值 63.0/63.6GB，只剩 0.6GB。loss 3.654 → 后段 1.7–2.3，平均 2.387。

![Loss 曲线](assets/loss_curve.svg)

**评测两组 40 题**：方问组与基座组同题、同 system prompt、同生成参数。生成约 66–90 秒/题，评测比训练还耗时。ORPO 偏好对齐因 trl 版本导入问题未跑，本版纯 SFT。

**adapter 上魔搭**：训练完 adapter 下载本地校验，再上传 ModelScope 托管（GitHub 单文件 100MB 上限放不下 620MB）。

**结论**：行为可以被蒸馏，智力没有提升证据。方问不是更聪明的 Qwen3.8，是更守规矩、更先提问的版本。

![时间分布](assets/time_distribution.svg)

正式训练 33.8 分钟为实测；其余阶段按日志时间估算。

## 实测效果

口径：基座组 = 基座 + 同一 system prompt，非裸基座。前 40 题覆盖主动提问 14 题、按规矩办事 26 题；日历权重/主动询问未覆盖，未验证。人工逐题 0–2 分，单人判读非盲评。

![实测效果](assets/eval_compare.svg)

| 指标 | 方问 | 基座 |
|---|---|---|
| 人工分 | **47/80** | 42/80 |
| 先问命中 | 22/40 | 7/40 |
| 恰好 1 个问号 | 21 | 12 |
| 平均回答 | 76 字 | 637 字 |

典型对照一例，题「给我做个预算表」：方问先问「这笔钱是固定月支出还是项目制？」再标假设给四栏方案；基座列出 3 项待补充数据并展开示例表。完整 40 题两组记录见 [eval/](eval/)，评测集见 [bench/](bench/)。

## 训练参数

| 项 | 值 |
|---|---|
| 方法 | DoRA r=32，alpha=64，dropout 0.05，target q/k/v/o/gate/up/down_proj |
| 数据 | train 521 / eval 57，只对 assistant 段算 loss |
| 参数 | max_len 1024，epoch 1，33 步，lr 1e-4，warmup 2 步，adamw_torch |
| 框架 | PyTorch（MACA 版）+ transformers + peft 手写脚本 |
| 显存 | 基座上卡 51.6GB，训练峰值 63.0/63.6GB |

注：Qwen3.8 为线性注意力与全注意力 3:1 混合架构，LoRA 实际命中全注意力层与各层 MLP。沐曦踩坑详见 [docs/metax-notes.md](docs/metax-notes.md)。

## 使用

从 [ModelScope](https://modelscope.cn/models/llff3498/FangAsk-Qwen3.8-MetaX-C550) 下载 adapter 后：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.8-27B", dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, "./fangask-sft")  # 先上 GPU 再挂 adapter
tok = AutoTokenizer.from_pretrained("./fangask-sft")
```

显存需 ≥64GB（bf16 全量）。system prompt 见 [data/system_prompt_fangask.md](data/system_prompt_fangask.md)，脚本见 [scripts/](scripts/)。

## 局限

- 采访题只问 1 问，未达至少十问；多题复用模板句，贴合度不足。
- 个别规矩答反或误解；部分题仍有越界倾向。
- 1 epoch、578 条、ORPO 未跑、日历维度未评测。

## 联系方式

- 邮箱：3498603282@qq.com
- GitHub：[@lufangliang12](https://github.com/lufangliang12)
- ModelScope：[llff3498](https://modelscope.cn/profile/llff3498)

## License

基座与本 adapter、脚本均为 Apache-2.0，保留基座版权与许可声明。见 [LICENSE](LICENSE)。

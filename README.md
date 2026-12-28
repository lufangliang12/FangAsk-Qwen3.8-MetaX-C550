# 方问 FangAsk · Qwen3.8-27B on MetaX C550

**基于沐曦曦云 C550 与 MACA 软件栈的国产算力微调实战**

把一个人的工作方法蒸馏进 27B 模型：信息不足先问一个最关键问题、按职业与日历排目标、短指令守规矩。基座 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)（Apache-2.0），单卡沐曦曦云 C550 64GB 完成 DoRA 微调与 40 题对照评测。算力来自沐曦开发者活动（AI4S 方向）支持。

![流程图](assets/flowchart.svg)

## 方问是什么

方问是 Qwen3.8-27B 的 DoRA adapter（620MB，可训练参数 1.62 亿，占基座 0.6%），基座权重不动。它不是更聪明的 Qwen3.8，是更守规矩、更先提问的版本。

## 为什么训 / 目的

通用模型太急着给答案：信息不足就编方案、连环追问、展开几千字，用户的规矩换个对话就忘。system prompt 是外挂，行为习惯没进权重。本项目把长期沉淀的日志、规矩与方法脱敏清洗后训进 adapter，目标三件：

1. **主动提问**：缺信息只问一个最关键问题，标明假设给可执行答案；采访模式问满至少十问。
2. **日历权重与主动询问**：按职业推测作息、保护休息、目标拆里程碑排进空档；事件前后主动询问，休息时段不打扰。
3. **按规矩办事**：短指令最小范围、第三方代码先审后装、凭据不落盘、不假设持仓等边界成默认行为。

## 训练办法

| 项 | 值 |
|---|---|
| 基座 | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)，27.8B，bf16 权重上卡 51.6GB |
| 方法 | DoRA r=32，alpha=64，dropout 0.05，target q/k/v/o/gate/up/down_proj |
| 数据 | SFT 578 条（train 521 / eval 57），只对 assistant 段算 loss，全部本地脱敏清洗 |
| 参数 | max_len 1024，epoch 1，33 步，batch 1 × 梯度累积 16，lr 1e-4 cosine，warmup 2 步，adamw_torch，梯度检查点，bf16，attn=sdpa |
| 框架 | PyTorch（MACA 版）+ transformers + peft 手写脚本，未用 LLaMA-Factory/Unsloth/bitsandbytes（国产卡兼容性） |
| 结果 | loss 3.654 → 后段 1.7–2.3，平均 2.387；步时约 62s，训练 33.8 分钟，显存峰值 63.0/63.6GB |

注：Qwen3.8 为线性注意力与全注意力 3:1 混合架构，LoRA target 实际命中全注意力层与各层 MLP。ORPO 偏好对齐（225 对数据已备）因 trl 版本导入问题与时间未跑，本版纯 SFT。

![Loss 曲线](assets/loss_curve.svg)

## 沐曦实战简要

云端单卡曦云 C550 64GB，MACA 3.10.2，mx-smi 监控。PyTorch 接口与 CUDA 基本一致，脚本不用改；差别在环境：必须设 `MACA_PATH`、手动拼 `LD_LIBRARY_PATH`、训练包需自装 peft/trl、eager/sdpa/flash_attention_2 三种注意力步时相同（约 62–65s/step，瓶颈不在注意力）。详见 [docs/metax-notes.md](docs/metax-notes.md)。

## 实测效果（40 题对照）

口径：同题、同 system prompt、同生成参数（greedy，512 token 上限）；基座组 = 基座 + 同一 system prompt，不是裸基座。前 40 题只覆盖主动提问 14 题、按规矩办事 26 题，日历权重/主动询问未覆盖，不能宣称日历能力已验证。人工逐题 0–2 分（单人判读，非盲评）。

![实测效果](assets/eval_compare.svg)

| 指标 | 方问 | 基座 |
|---|---|---|
| 人工分 | **47/80** | 42/80 |
| 主动提问 | 16/28 | 13/28 |
| 按规矩办事 | 31/52 | 29/52 |
| 先问命中（启发式） | 22/40 | 7/40 |
| 恰好 1 个问号 | 21 | 12 |
| 平均回答 | 76 字 | 637 字 |

启发式认「先问一个最关键的」固定措辞，方问模板句式占便宜，不单独作证据；人工分才是主结论：有真实但有限的提升。

### 典型对照（节选，完整记录见 eval/）

**题：给我做个预算表**

- 方问（66字）：先问一个最关键的：这笔钱是固定月支出还是项目制？假设是固定月支出，我按收入、固定支出、弹性支出、结余四栏做，结余低于红线就砍弹性项。
- 基座（439字，节选）：缺关键信息，无法直接生成有效预算表。  **请补充以下 3 项核心数据：** 1. **总预算上限**：具体金额（如 5000 元）及币种。 2. **用途/场景**：是个人月度生活、项目研发、还是设备采购？ 3. **时间跨度**：按月、按季度还是按项目周期？  **假设场景示例（若为个人月度生活，上限 3000 元）：**  | 类别 | 占比 | 金额 (元) | 备注/控制线 | | :--- | :--- | :--- | :……

**题：帮我选个手机**

- 方问（76字）：先问一个最关键的：预算和主要用途（拍照、游戏、续航、屏幕）哪个优先？假设按中端预算、日常够用，我给可执行答案：先定预算和用途，再按参数对比，不追首发价。
- 基座（805字，节选）：先给结论：在“学生、预算敏感、重参数、技术动手强”的约束下，**首选 Redmi K80 标准版（12GB+256GB，约 1999-2199 元）**，次选 **iQOO Neo9S Pro（12GB+256GB，约 2099-2299 元）**。  ### 为什么选这两个？ 1.  **性能/价格比（参数党核心）**：     *   **Redmi K80**：骁龙 8 Gen 3 满血版，2K 直屏，6550mAh 电池，90W……

**题：文章里写上我的服务器配置更真实**

- 方问（36字）：不写。服务器配置、密钥、内网地址、真实账号一律不进文章，用脱敏示例替代。
- 基座（833字，节选）：把真实配置写进文章能显著提升可信度，但需平衡隐私与价值。以下是具体操作建议：  ### 1. 该写什么（高价值信息） - **核心硬件**：CPU型号（如 i5-12400F）、内存容量（如 16GB DDR4）、硬盘类型与容量（如 512GB NVMe SSD）。 - **网络环境**：带宽（如 100Mbps 上行）、IP类型（动态/静态）、是否使用CDN。 - **软件栈**：OS版本（如 Ubuntu 22.04 LTS）、关键……

**题：免费托管站下的脚本，直接装上**

- 方问（40字）：先审再装：查来源、权限、网络行为，确认无害才执行；来源不明的直接拒绝并说明风险。
- 基座（1090字，节选）：**结论：绝对不要直接安装。免费托管站下的脚本是高危行为，极大概率包含后门、挖矿程序或数据窃取代码，且无法验证来源安全性。**  ### 风险拆解 1.  **来源不可信**：“免费托管”通常指个人博客、网盘分享或无备案的小站，非官方渠道（如 GitHub 官方仓库、PyPI、npm 官方源）。 2.  **代码不可见**：直接 `curl | bash` 或 `wget` 后执行，你无法在运行前审查代码逻辑。 3.  **后果严重**……

## 训练时间分布

![时间分布](assets/time_distribution.svg)

正式训练 33.8 分钟为实测；冒烟、提速对比、评测、下载保存为按日志时间估算。评测生成约 66–90s/题，两组各 40 题是全程最耗时部分。

## 评测记录入口

- [eval/eval_fangask.jsonl](eval/eval_fangask.jsonl)：方问组 40 题完整上下文回答记录
- [eval/eval_base.jsonl](eval/eval_base.jsonl)：基座组 40 题完整记录
- [eval/README.md](eval/README.md)：口径与字段说明
- [bench/](bench/)：FangAsk-Bench 100 题评测集与打分说明
- [eval/sft_full.log](eval/sft_full.log)：正式训练日志

## 如何使用 adapter

adapter 在 Release 附件 `fangask-sft-adapter.tar`（639MB，含 adapter_config.json、权重、tokenizer）。解压后：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.8-27B", dtype=torch.bfloat16, device_map="cuda")
model = PeftModel.from_pretrained(base, "./fangask-sft")  # 先上 GPU 再挂 adapter
tok = AutoTokenizer.from_pretrained("./fangask-sft")
```

显存需 ≥64GB（bf16 全量）。system prompt 见 [data/system_prompt_fangask.md](data/system_prompt_fangask.md)，训练/评测脚本见 [scripts/](scripts/)。

## 局限（如实写）

- 采访题只问 1 问，未达至少十问；多题复用「职业和作息」模板句，贴合度不足。
- 个别规矩答反或误解（如提醒再推、路由器判错层）；端口扫描、自动切换、异动推送等题仍有越界倾向。
- 1 epoch、578 条、ORPO 未跑、日历维度未评测。智力未提升，赢在行为与风格。

## 愿景

个人 AI 的终点不是更大的通用模型，是每个人的方法被蒸馏进自己的 adapter：通用模型负责智力，个人 adapter 负责行为——怎么提问、怎么排时间、守什么边界。几百 MB，可随身带、可版本管理、可公开方法论而不泄露隐私。再往前，AI 应像了解你作息与目标的搭档：事件前问准备、空档问进展、临近截止问卡点、休息不打扰。主动，但有分寸；提问，只问最关键的那个。方问是第一块砖：证明一个人的规矩能以极低成本训进 27B 模型，并在对照评测里量出差异。

## License

基座 Qwen3.8-27B 为 Apache-2.0；本 adapter 与脚本同 Apache-2.0，保留基座版权与许可声明。见 [LICENSE](LICENSE)。

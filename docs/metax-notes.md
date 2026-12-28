# 沐曦 C550 / MACA 实战简要

云端单卡曦云 C550 64GB，MACA 3.10.2.6，驱动 3.100.1，PyTorch 2.10.0+metax，transformers 5.24.1，peft 0.22.0，Python 3.12。算力来自沐曦开发者活动（AI4S 方向）。

## 与 CUDA 的异同
- 相同：PyTorch 接口一致，`torch.cuda.is_available()` 返回 True，训练脚本不用改；mx-smi 对应 nvidia-smi。
- 不同：环境要自己拼，优化手段少，报错不如 CUDA 生态好查。

## 踩坑清单
1. **MACA_PATH 必设**：`export MACA_PATH=/opt/maca-3.10.2`，缺了 Triton metax 后端第一步崩（maca_path 为 None）。
2. **LD_LIBRARY_PATH 手动拼**：需含 maca lib、ompi lib、torch lib 等，否则 `libmpi.so` 缺失。示例：
   `LD_LIBRARY_PATH=/opt/maca-3.10.2/lib:/opt/maca-3.10.2/ompi/lib:.../torch/lib:$LD_LIBRARY_PATH`
3. **训练包自装**：实例未预装 peft/trl/accelerate/datasets，pip 自装（注意 numpy 可能被顺带升级，本次 1.26→2.5.5，torch 未受影响）。
4. **三种注意力步时相同**：eager / sdpa / flash_attention_2 均约 62–65s/step，瓶颈不在注意力，疑线性注意力内核与梯度检查点重算；最终用 sdpa。
5. **DoRA 先上 GPU 再挂**：CPU 上初始化极慢（>6 分钟无进展），先把基座搬上 GPU 再挂 LoRA/adapter，评测加载同理。
6. **显存账**：基座 bf16 上卡 51.6GB，挂 adapter 52.9GB，训练峰值 63.0/63.6GB，只剩约 0.6GB；梯度检查点必开，batch 1。
7. **transformers 5.x 参数名**：warmup_ratio 已移除改 warmup_steps；evaluation_strategy 改 eval_strategy（版本间有差异，报错时查 TrainingArguments 签名）。
8. **ORPO 未跑**：trl 1.20 的 ORPOTrainer 导入失败，加时间预算，只交付 SFT adapter；偏好对数据已备，留待下一版。

## 速度账
batch 1 × 累积 16，约 62s/step，33 步训练 33.8 分钟；评测生成约 66–90s/题。无同模型同参数 CUDA 实测对照，不宣称倍数；从有效算力看卡未跑满，差距主要在软件栈成熟度。

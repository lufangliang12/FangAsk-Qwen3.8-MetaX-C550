# 评测记录说明

- `eval_fangask.jsonl`：方问组（基座+adapter）40 题完整回答记录
- `eval_base.jsonl`：基座组（基座+同一 system prompt，非裸基座）40 题完整记录
- `sft_full.log`：正式 SFT 训练日志（33 步 loss）

字段：instruction 题面、category 类别、expected_behavior 期望行为、scoring 打分点、answer 模型回答、question_marks 问号数、asks_first 启发式先问、chars 回答字数。

口径：同题、同 system prompt、greedy 生成、512 token 上限。前 40 题覆盖主动提问 14 题、按规矩办事 26 题；日历权重/主动询问/风格题未覆盖。人工分方问 47/80 vs 基座 42/80（单人判读，非盲评）；启发式先问 22/40 vs 7/40，模板句式占便宜，不单独作证据。

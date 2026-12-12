# Day 37 — DAPO: An Open-Source LLM Reinforcement Learning System at Scale

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-37-2025-dapo/

- 子脉络：RL 补充系列
- 出处：Yu et al.，2025，arXiv:2503.14476
- 链接：[https://arxiv.org/abs/2503.14476](https://arxiv.org/abs/2503.14476)

## 为什么读

o1/R1 证明大规模 RL 能 elicits 复杂推理，但关键训练细节被藏起、社区复现不了。DAPO 把算法、verl 训练代码和整理好的数据集全开源，是 R1 级长 CoT RL 可复现的完整数据+工程 recipe。

## 大纲

- 问题：Vanilla GRPO 只到 30%——R1 级结果不是大力出奇迹，是数据+工程细节堆出来的；四个关键技术里两个是纯数据工程（dynamic sampling = 数据过滤、overlong shaping = 奖励/数据处理），一个是数据集本身。
- 数据集 DAPO-Math-17K：web 爬取 + 竞赛官网 + 人工标注，17K prompts 每个配一个整数答案。
- 答案整数化：数学答案格式太杂（表达式/公式/数字），规则解析器容易误判；借鉴 AIME 答案必为整数，用 LLM 把原题改写成答案为整数的形式（如原答案 $\frac{a+\sqrt{b}}{c}$ 改成求 $a+b+c$ ），用一次改写换整个训练期 rule-based reward 零噪声。
- Clip-Higher：把 PPO/GRPO 的对称 clip 解耦， $\varepsilon_{\text{low}}$ 保持 0.2 、 $\varepsilon_{\text{high}}$ 放到 0.28 ，给低概率探索 token 留上涨空间，防熵崩塌；放宽后策略熵上升、采样更多样。
- Dynamic Sampling：每题采样 $G$ 个回复，只保留对错混杂的组进 buffer（条件 $0<|\{o_i:\text{is\_equivalent}(a,o_i)\}|<G$ ），buffer 攒满才做梯度更新；全对/全错组 advantage 恒为零，纯浪费算力。
- Dynamic Sampling 的算力账：过滤意味着要多采样，但实测总训练时间没明显增加、收敛反而更快——采样贵、训练更贵，过滤划算。
- Token-Level Policy Gradient Loss：按全部 token 数归一化（ $1/\sum|o_i|$ ）而非按样本数平均；样本级平均会让短回复的每个 token 拿到更大权重、系统性高估短回复。涨点小但长度增长更健康、训练更稳定。
- Overlong 两步走：先 Overlong Filtering（截断样本直接 mask 掉 loss）已显著稳定训练；再上 Soft Overlong Punishment，16384 预期长度 + 4096 惩罚缓冲 = 20480 上限，区间内越长罚越重（线性软惩罚），超限 -1。KV cache 和显存规划按 20480 算。
- 训练配置：prompt batch 512、每题采样 16 个回复；mini-batch 512（每 rollout 步 16 次梯度更新）；lr $1\times 10^{-6}$ 、warmup 20 步；评测 AIME 重复 32 次取 avg@32（temp 1.0、top-p 0.7）。
- 主结果：Qwen2.5-32B 从近 0% 训到 AIME24 avg@32 50 分，超过 DeepSeek-R1-Zero-Qwen-32B 的 47 分，且只用了 50% 训练步数。
- 消融链（Table 1，AIME24 avg@32）：Naive GRPO 30 → +Overlong Filtering 36 → +Clip-Higher 38 → +Soft Overlong Punishment 41 → +Token-level Loss 42 → +Dynamic Sampling（DAPO）50，每加一项都涨，dynamic sampling 单项贡献最大（42→50，+8）。
- 局限：答案整数化改写会不会悄悄改变题目难度/分布，论文没给改写前后的难度对比；4096 缓冲的定法未说明，不同任务的最优预期长度/缓冲比例未知。

## 流程图

```mermaid
flowchart TD
    A[web 爬取与人工标注] --> B[LLM 改写答案为整数]
    B --> C[DAPO-Math-17K 数据集]
    C --> D[每题采样 16 个回复]
    D --> E[规则奖励判对错]
    E --> F[过滤全对全错组]
    F --> G[overlong 软惩罚]
    G --> H[token 级 loss 训练]
    H --> I[AIME24 avg@32 得 50 分]
```

## 思考题

1. DAPO 把数学答案统一转成整数换取 rule-based reward 的零噪声，代价是"题目被改写、答案空间变窄"：coding 里哪些任务有天然可验答案（编译通过/单测），哪些没有？不可验的任务，Day35 的 PRM 式人工 step 标签和 Day36 的 AI 标注哪条路更划算？
2. Dynamic Sampling 把全对/全错 prompt（零梯度）挡在训练之外；Day33 STaR 却专门收集"答对的题目"做 rationalization 扩 SFT 数据：两者矛盾吗？RL 和 SFT 对"已学会样本"的价值判断为什么不同？

相关讨论（Gemini网页版，2026-09-29）：https://gemini.google.com/app/bc2d5b789b742779

## 与其他篇的接口

- 与 Day 33 STaR 对照：dynamic sampling 滤掉全对 prompt，STaR 却收集答对题目做 rationalization——RL 与 SFT 对已学会样本的价值判断不同。
- 与 Day 35 PRM、Day 36 RLAIF 对照：不可验任务走人工 step 标签还是 AI 标注；可验任务则像答案转整数一样在数据源头掐死奖励噪声。
- coding 迁移一：代码天然有编译通过/单测通过的可验信号，code RL 数据管线可照抄整套 recipe（dynamic sampling 滤零梯度组 + overlong 软惩罚 + token 级 loss），verifier 就是整数答案的角色。
- coding 迁移二：RL 前先批量跑一遍当前策略标出全对/全错 prompt，零梯度的不进 RL，难的全错样本回流给 SFT/蒸馏做课程学习，比采样时动态过滤更省 rollout 算力。
- Infra 视角：512×16=8192 条 rollout per step + verl 框架；dynamic sampling 让每步实际采样量波动，调度器要能处理动态 batch；20480 token 生成上限意味着 KV cache 按最长序列规划，overlong shaping 也是成本控制。

<!-- viz:stats: AIME24 avg@32 50分 | 训练步数仅50% | DeepSeek-R1-Zero-Qwen-32B 47分 -->
<!-- viz:flow: web爬取+人工标注 → 答案转整数 → 17K prompts → dynamic sampling → RL训练 -->
<!-- viz:bars: Naive GRPO 30 | +Overlong过滤 36 | +Clip-Higher 38 | +软惩罚 41 | +Token级loss 42 | DAPO 50 -->

# Day 39 — Kimi k1.5: Scaling Reinforcement Learning with LLMs

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-39-2025-kimi-k1-5/

- 子脉络：RL 补充系列
- 出处：Kimi Team，2025，arXiv:2501.12599
- 链接：[https://arxiv.org/abs/2501.12599](https://arxiv.org/abs/2501.12599)

## 为什么读

Long-CoT 的 RL 数据实战：next-token 预训练的扩展受可用高质量数据量封顶，RL 开新轴让模型靠奖励自己探索、自己产数据。k1.5 的核心论断在数据侧——RL 成败取决于 prompt 池的质量与多样性及训练喂数据的方式，长上下文则是 RL 持续扩展的关键维度（context length 约等于搜索步数，替代显式 MCTS）。

## 大纲

- RL prompt 池三原则：多样性覆盖（STEM / 代码 / 通用推理，文本 + 图文）、难度均衡、可准确验证；自动过滤选需丰富推理且易评测的题，tagging 系统按领域/学科分类保均衡。
- 难度标定：每题用 SFT 模型高温采样 10 次，pass 率做难度代理（越低越难），顺手预过滤 trivial 题；难度标签靠模型 intrinsic 能力而非人工分级，一份过滤同时服务课程采样和优先采样。
- 防 hack 过滤：选择题 / 判断题 / 证明题整类剔除（答案易猜导致答对但推理错的假阳性）；通用问答题让模型无 CoT 纯猜， $N=8$ 次内猜中即判可 hack 删除。reward hacking 防范前移到数据清洗，不试图写更聪明的 verifier。
- 长链暖机：prompt 工程 + 类拒绝采样造小而高质量长链 warmup 集，内含规划 / 评估 / 反思 / 探索四个认知过程，文本 + 图像都有验证过的推理路径，轻量 SFT 暖机让模型先内化推理策略再进 RL。
- 课程采样：数据自带年级/难度标签，先易后难，避免早期算力浪费在零正确样本的难题上；训练集先全量 warm-up 再只训难题，Figure 9 显示显著优于均匀采样。
- 优先采样：跟踪每题成功率 $s_i$ ，按 $1-s_i$ 采样，算力往模型最弱的题倾斜。
- 长度惩罚：RL 中出现 overthinking（长度暴涨）；同题 $k$ 个采样中正确且短的加奖、长的扣分，答错的长回复显式惩罚（ $\lambda = 0.5 - (\mathrm{len} - \mathrm{min\_len}) / (\mathrm{max\_len} - \mathrm{min\_len})$ ）；warm-up 策略前期不加、后期常数惩罚，避免拖慢初期训练。
- 数学奖励建模：两种 RM 各约 800k 训练数据——经典 value-head RM（题 + 参考答案 + 回复 → 标量，人工抽查 84.4）vs CoT RM（先逐步推理再输出 JSON 判分，98.5）；RL 阶段用 CoT RM。奖励模型从标量打分变成推理后判分，数据工作重心从标注量变成判分器质量。
- 代码测试样例生成：网爬题多数无测试样例，用 CYaRon 库 + Kimi k1.5 base 按题面生成；每题先产 50 个测试样例、随机抽 10 个 ground truth 提交跑，≥7/10 一致判样例有效，整套样例被 ≥9/10 提交全过则题+样例入库。1000 道在线竞赛题中 614 道无需 special judge，做出 463 个生成器（每题 ≥40 个有效样例），323 题入库。
- Vision RL 数据三类：真实世界数据（看图的科学题、看图定位、图表分析）、合成视觉推理数据（程序化生成的空间/几何/交互场景，无限量）、文本渲染数据（文档/代码/结构化数据转图片，保证图文输入一致性）。
- 简化 RL 框架：online mirror descent 直接优化终值奖励，砍掉 MCTS / value 网络 / PRM（论证：长链训练里探索错路本身有价值，传统 credit assignment 反而有害）；上下文 32k→128k（预训练 long-context 激活 131,072 tokens）；partial rollout 复用前序轨迹大块提采样效率。
- long2short 四法：最短拒绝采样（ $n=8$ 采最短正确解做 SFT）、长短模型权重平均合并（零训练提 token 效率）、DPO（最短正确为正、1.5 倍长以上含正确长回复为负）、long2short RL 第二阶段（压最大 rollout 长度 + 长度惩罚）。
- 结果长链：AIME 77.5、MATH-500 96.2、Codeforces 94 百分位、MathVista 74.9，打平 o1。
- 结果短链：long2short 后 AIME 60.8、MATH-500 94.6、LiveCodeBench 47.3，超 GPT-4o / Claude Sonnet 3.5，最高达 +550%。
- 规模参考：Vanilla SFT 文本约 1M（50 万通用问答 / 20 万代码 / 20 万数学科学 / 5k 创意写作 / 2 万长上下文）+ 图文 1M；先 32k 训 1 epoch 再 128k 训 1 epoch。
- 局限：长链 warmup 集具体规模未给，prompt 工程长链与后续 RL 探索各自贡献多少无消融（只给了课程采样）；优先采样与课程采样是先后用还是加权混用未说明；短链超 GPT-4o 达 +550% 的相对提升基线本身很低，相对数容易夸张。

## 流程图

```mermaid
flowchart TD
    A[网爬数学代码题] --> B[十次采样定难度]
    B --> C[删可 hack 题型]
    C --> D[长链暖机 SFT]
    D --> E[课程采样与优先采样]
    E --> F[镜下降 RL 训练]
    F --> G[CoT 判分器给奖励]
    G --> F
    F --> H[长度惩罚压短]
    H --> I[long2short 四法蒸馏]
    I --> J[短链模型]
```

## 思考题

1. k1.5 的防 hack 数据设计是"整类剔除可 hack 题型"（选择题/判断题/证明题删，无 CoT 猜中 8 次内即删），而 Day35 PRM 走的是"逐步骤监督"的重武器路线：coding data 里哪些题型是天然可 hack 的？能不能照抄这套"猜中即删"自动过滤，而不是堆更重的 verifier？
2. CoT RM（98.5）对经典 RM（84.4）：800k 对 800k，奖励模型从"标量打分"变成"推理后判分"，数据工作重心从标注量移到判分器质量。判分器本身由长链模型微调而来——它的可靠性会不会成为 RL 数据质量的新天花板？这和 Day36 RLAIF "AI 反馈做偏好数据"的可信度问题是不是同一个坑？

相关讨论（Gemini网页版，2026-10-01）：https://gemini.google.com/app/bbf1e710b296f36e

## 与其他篇的接口

- 与 Day 35 PRM 对照：整类剔除可 hack 题型 vs 逐步骤监督的重武器路线，防 hack 前移到数据清洗。
- 与 Day 36 RLAIF 同坑：CoT 判分器的可靠性与 AI 反馈做偏好数据的可信度问题同源，判分器质量决定 RL 数据质量上限。
- 与 Day 37 DAPO 同构：长度惩罚 warm-up 与 overlong shaping 都是先学对、再压短。
- 与 Day 38 Tülu 3 同源：CoT RM 与写 verifier 代替标注都是把数据工作从标注对错变成造可靠判分器；测试样例生成是无单测网爬代码题唯一可扩展的 verifier 来源。
- coding 迁移：蒙对型题（选择题、单断言简单题）照抄无 CoT 猜 $N=8$ 次内即删，难度用自己模型 10 次采样 pass 率标定喂课程采样；CYaRon 式生成器 + 10 个 ground truth 提交交叉验证（≥7/10 一致判有效、≥9/10 全过入库）比人工写单测便宜一个量级。
- Infra 视角：partial rollout 复用前序轨迹大块，rollout / trainer 解耦 + replay buffer 是 agentic RL infra 核心件；CoT RM 把评测自动化成本从标注移到判分模型推理，token 预算要进 infra 规划。

<!-- viz:stats: 上下文 32k→128k | CoT判分器准确率 98.5 | 测试样例生成 323题 -->
<!-- viz:flow: 网爬题 → 难度过滤 → 长链暖机 → RL训练 → long2short -->
<!-- viz:bars: CoT判分器 98.5 | 经典判分器 84.4 -->

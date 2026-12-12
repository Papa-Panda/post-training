# Day 35 — Let's Verify Step by Step

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-35-2023-lets-verify-step-by-step/

- 子脉络：RL 补充系列（verifier / 过程监督数据）
- 出处：Lightman et al.，2023，arXiv:2305.20050
- 链接：[https://arxiv.org/abs/2305.20050](https://arxiv.org/abs/2305.20050)

## 为什么读

PRM 训练数据的开山之作：800K 条 step-level 人工标签训出的 process-supervised reward model，在 best-of-N 搜索下以 78.2% 打赢 outcome supervision 的 72.4%。核心数据洞见是"首错截断标注 + 诱人错解主动学习"，把昂贵的人工标注预算换成 2.6× 的数据效率，还顺带拿了个"负对齐税"。

## 大纲

- 问题：复杂多步推理里一个逻辑错就足以让整道题报废，而 SOTA 模型恰好经常犯这种错；训练可靠 reward model 有两条路——outcome supervision（只看最终答案对错）与 process supervision（每一步都给反馈）。
- 前作未决：Uesato et al. 2022 在小学数学上对比两者打平，但基模型弱、人工反馈少、题太简单；本篇用更强的 GPT-4 基座、800K step-level 人工标签、在更难的 MATH 上重做头对头对比。
- 对齐动机：process 监督奖励"人类认可的推理链本身"，而不是把"结果对"当对齐的代理指标。
- 生成器：GPT-4 基座在 MATH 上做 1 epoch 微调，目的只有一个——学会"换行分隔的 step-by-step 输出格式"（few-shot 生成解法 → 只保留最终答案正确的 → 微调），不教新能力。
- 人工标注：labeler 对每一步打 positive / negative / neutral；只监督到第一个错步就停（first-error-stop），之后的步不再标——outcome 与 process 的信息差恰好等于"错步的位置"，人工成本也可比（判整解对错 ≈ 找出第一个错步）。
- neutral 标签：给"说不清"的出口，把模糊的裁决从标注时推迟到使用时，测试时可灵活当正或负。
- PRM800K 规模：800K step-level 标签，覆盖 75K 条解法、12K 道题（含 4.5K 道 MATH 测试题混入训练集防过拟合；评测只用剩下的 500 道代表性子集），数据集完整开源。
- 主动学习选样（最关键的数据工程）：不均匀送标，用 "convincing wrong-answer" 策略——把当前最优 PRM 打高分、但最终答案错的解法优先送人工标注；采集中途多次用新数据重训 PRM 再选样。
- 主动学习配比：小规模复刻实验用 80% 最"诱人"错解 + 20% 最"诱人"其余解，估计出 2.6× 数据效率（拟合斜率对比均匀送标）；80%/20% 防止数据集过度偏向错解（作者试过把 ORM 训在这种偏置数据上，性能反而更差）。
- PRM 训练与打分：在每步末 token 后预测该步正确性，标准 LM 训练流程；推理时解法分数 = 各步正确概率的乘积（"每一步都对"的联合概率），一次前向得到全部 step 分数；N 越大 PRM 相对 ORM 的优势越拉开——搜索越深，信用分配越重要。
- ORM 对照：每题 100 条均匀采样、训整解对错分类器（最终答案自动判分，混有"推理错但答案对"的误判噪声）；训练集比 PRM800K 大一个量级且无交集，是"各自形态的最强版本"对比。
- 混杂因素剥离（小规模实验）：用 PRM_large 当标注 oracle 训小模型，三组对照 process / outcome（PRM_large 整解监督）/ outcome（最终答案判分），process 在所有数据规模下都赢，排除了"数据集不可比"与"答案判分误判"两种解释。
- 结果 Best-of-1860（500 道 MATH 代表性子集）：PRM 78.2% vs ORM 72.4% vs majority voting 69.6%。
- 结果 OOD 泛化（234 道最新 AP/AMC STEM 真题，预训练后发布、防污染）：PRM aggregate 72.9% vs ORM 63.8%。
- 局限：首错截断主动丢掉错步之后的"错误连锁"信息（后续自动标注补全正是从这里切入）；800K 标签纯人工，成本高；PRM 只做了 best-of-N rerank，明确没进 RL 训练 generator——接进 PPO/GRPO 会发生什么，Day 37 DAPO / Day 39 Kimi k1.5 会部分回答。
- 遗产：金句"Process supervision makes credit assignment easier"与"process supervision in fact incurs a negative alignment tax"——更安全的监督方式反而性能更高，降低了采用对齐方法的阻力。

## 流程图

```mermaid
flowchart TD
    A[GPT-4 基座微调学会 step-by-step 格式] --> B[生成候选解法]
    B --> C[当前 PRM 打分挑诱人错解]
    C --> D[人工逐步标注到第一个错步为止]
    D --> E[训练 PRM 预测每步正确概率]
    E -->|采集中途迭代重训再选样| C
    E --> F[best-of-N 生成多条解法]
    F --> G[各步概率乘积给解法打分]
    G --> H[选最高分解法]
```

## 思考题

1. Day33 的 STaR 只用"答案对错"做数据阀——PRM 的 step-level 标签是不是它缺的那块拼图？coding 里"单测通过但推理胡扯"的样本，用 convincing wrong-answer 选样 + 首错截断标注能筛出来吗？
2. PRM800K 花 800K 人工 step 标签换 2.6× 数据效率 + 负对齐税：这笔账在 coding data 上划算吗？哪些 step-level 负标签可以用"单测失败定位"自动造，哪些必须人工？

相关讨论（Gemini 网页版，2026-09-27）：https://gemini.google.com/app/704a41c5ba8668b0

## 与其他篇的接口

- 与 Day 33 STaR 互补：STaR 的答案阀筛不掉"单测通过但推理胡扯"的错解，正是 ORM 的盲区与 PRM step-level 信号的用武之地。
- 与 Day 34 CAI 对比监督来源：CAI 用原则 + AI 标注替代人工，PRM 用主动学习把人工预算花在模型最被骗的样本上——两条降标注成本的路线。
- coding data 可迁移：coding 天然有 step 结构（行/hunk），单测/CI 只是 outcome 信号；PRM 式 recipe 是模型高置信但单测失败的 patch 优先送审、对"第一个引入 bug 的 hunk"做首错截断标注、rerank 时取各 hunk 正确概率乘积；neutral 标签对应 code review 里"这行可疑但不确定"的后置处理。
- Infra 可迁移与坑：主动学习把最贵的人工预算定向花在"模型最被骗"的样本上（2.6× 效率）；但论文 4.2 末尾实证采集中途迭代重训 selector 出现不稳定、没有涨点——数据飞轮里别盲目加"在线重训选样"，先离线验证稳定性。

<!-- viz:stats: 800K step-level标签 | 75K 解法 | 12K 题目 | 2.6× 数据效率 -->
<!-- viz:flow: 生成器微调 → 人工逐步标注 → PRM训练 → best-of-N评测 -->
<!-- viz:flow: 当前PRM打分 → 挑诱人错解 → 人工标注 → 重训PRM -->
<!-- viz:vs: Process监督 | 每一步都给反馈; 信用分配更容易 || Outcome监督 | 只看最终答案; 有误判噪声 -->
<!-- viz:bars: PRM 78.2% | ORM 72.4% | 多数投票 69.6% -->

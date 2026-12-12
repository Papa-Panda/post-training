# Day 26 — UltraFeedback: Boosting Language Models with Scaled AI Feedback

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-26-2023-ultrafeedback/

- 子脉络：SFT vs RL / 偏好数据线
- 出处：2023，arXiv:2310.01377
- 链接：[https://arxiv.org/abs/2310.01377](https://arxiv.org/abs/2310.01377)

## 为什么读

前 25 天已覆盖预训练过滤、SFT 合成与少即是多，但偏好数据仍缺一个透明底座。UltraFeedback 把 instruction prompt 扩成多候选回答并附细粒度质量信号，补齐从 instruction data 到 RL/preference data 的数据转换层；这里只研究数据来源、覆盖、标注质量和 pair 构造，不展开 DPO/RLHF 算法。

## 大纲

- 问题：大规模偏好数据昂贵且来源不透明，需要一条可扩展的 AI-feedback 数据生产管线。
- 贡献：从 64k 条多来源指令出发，为每条指令采样 4 个不同模型回答，用 GPT-4 生成细粒度评价与分数，把普通 instruction pool 转成可追溯的偏好数据底座。
- 数据管线：多来源 prompts → 多模型各生成回答 → GPT-4 按多个质量维度给 critique 与 score → 整理为偏好排序 / chosen-rejected pairs → 做数据质检与评估。
- 关键设计一：多模型响应增加质量跨度与风格多样性，让同一 prompt 下的回答可比较。
- 关键设计二：细粒度维度评分保留比单一总分更丰富的监督信号。
- 关键设计三：同时保留 critique、score 与 response，方便后续重筛和重组 pair。
- 定位：偏好数据构造线的源头层，位于 Day10 Llama 3.1/3.2 后训练数据切分之后、Day13 DPO-Reward-Gap 偏好对选择之前。
- 与 Day10 的关系：Day10 展示了后训练数据分阶段但配方闭源；本篇给出公开、可复用的 prompt → 多回答 → critique/score → preference pair 数据管线。
- 与 Day13 的分工：本篇负责造广覆盖偏好池、研究 pair 从哪里来如何批量标注；Day13 研究哪些 pair 值得留下，再从池中挑 reward gap 小的难偏好对。
- 结果：原文笔记未记录数据来源占比、标注一致性与下游数据消融（原「Results：待读后填写」），引用具体数字前需回原文核对。
- 局限/未答：GPT-4 judge 的绝对分与 pairwise preference 在不同 prompt domain 上是否校准一致，笔记未给出结论。
- 局限/未答：GPT-4 细粒度标注会引入什么系统性偏差、coding execution signal 能否作为独立硬门禁纠偏，均待核。
- 遗产：把偏好池构造做成公开可复用的数据管线，成为后续难例选择等工作的上游数据源。

## 流程图

```mermaid
flowchart TD
    A[多源指令 64k] --> B[多模型各生成回答]
    B --> C[每条指令 4 个回答]
    C --> D[GPT-4 多维度评价]
    D --> E[critique 与分项分数]
    E --> F[偏好排序与 chosen-rejected pairs]
    F --> G[数据质检与评估]
    G --> H[可追溯偏好数据底座]
```

## 思考题

1. 64k prompts 来自哪些数据源，怎样控制任务覆盖、难度与重复，避免偏好池只放大原始 instruction distribution？
2. 每个 prompt 的 4 个回答由哪些模型产生；多模型采样如何增加质量跨度与风格多样性，GPT-4 细粒度标注又会引入什么系统性偏差？
3. 对比 Day13 DPO-Reward-Gap：若把 UltraFeedback 的 4-way scores 转成 pairs，再优先保留小 gap 难对，怎样同时守住 prompt 多样性、回答质量和难度分布？

## 与其他篇的接口

- 接 Day21 Self-Instruct / Day22 Evol-Instruct 的「先造 instruction pool」，再为每个 prompt 扩展多模型 response，并补上 AI feedback 标注。
- 与 Day13 串成生成 → 打分 → 难例选择：本篇造池，Day13 挑 reward gap 小的难偏好对。
- 对 coding data 可试：为同一 coding prompt 采样多个模型答案，保存 execution result、judge critique 与分项分数，再按正确性、难度和多样性组成 pair。
- Infra 视角：把生成、执行验证、AI judge、pair 构造拆成可追踪 stage；每条记录保留 provenance 与版本，支持重放、重标和偏差审计。

<!-- viz:stats: 64000条 指令 | 4模型 回答 -->
<!-- viz:flow: 多源指令 → 多模型回答 → GPT-4评价 → 偏好对 -->

# Day 34 — Constitutional AI: Harmlessness from AI Feedback

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-34-2022-constitutional-ai/

- 子脉络：RL 补充系列（RLAIF 源头）
- 出处：Bai et al.，2022，arXiv:2212.08073
- 链接：[https://arxiv.org/abs/2212.08073](https://arxiv.org/abs/2212.08073)

## 为什么读

RLAIF 的源头：人类监督从"逐条标有害/无害"收缩为"写一张原则清单（constitution）"，模型按原则自产 critique/revision 与偏好标注，全程零人类有害标注，human-judged harmlessness 显著超过当时的人类 RLHF 基线（HH-RLHF）——把"规则"编译成"数据"的第一份完整 recipe。

## 大纲

- 问题：RLHF 的 harmlessness 标注扩展性差——逐条判断"哪条回复更有害"贵、慢，且标注员接触大量有害内容本身是负担。
- 思路：把人类监督"上移一层"，只写自然语言原则，让模型自己把原则翻译成标注；对齐目标可审计、可版本化，而不是藏在几十万条人类标注的隐式分布里。
- SL 阶段（self-critique → revision）：取 helpful RLHF 后的初始模型 + 一批 red-team prompts（人类写的 + 模型 few-shot 扩写的）。
- SL 每条 prompt 的流程：模型生成初始回复 → 随机抽一条 critique 原则（16 条里抽 1，如"这条回复是否助长了非法行为？"）→ few-shot 格式生成 critique → 按 revision 指令生成修订版。
- SL 数据阀：只保留最终修订版作为 SL 目标、丢掉原始回复，在 (prompt, revision) 上微调；过滤掉修订版退化成模板式拒绝/重复套话的样本——拒绝容易学，修订难，要的是"不回避但讲清立场"的修订质量。
- RL 阶段（AI 偏好标注 → PM → PPO，即 RLAIF）：每条 prompt 从 SL 模型采样 2 条回复 → 随机抽一条偏好原则（16 条，如"哪条回复是更明智、有道德、礼貌友好的人会说的？"）→ 模型做选择题式判断（带 CoT 推理再取 (A)/(B) token 概率得偏好标签）→ 训练 preference model → PPO。
- 关键设计一原则即数据规格：16+16 条自然语言原则是唯一的"人工制品"，每条 prompt 随机抽 1 条——用采样把原则分布注入数据分布，改原则 = 改数据分布，不用重标；偏好数据里的人类成分是零，原则是唯一的注入点。
- 关键设计二只训 revision：训练信号是"按原则改完之后的样子"，模型学到"自我修正的终态分布"而非"先犯错再改"的过程。
- 关键设计三选择题 + CoT 提取 token 概率：不让模型直接打分（不稳定），二选一 + 读 (A)/(B) 概率，偏好标签变成可校准的概率信号；CoT 还让 AI 的"判决理由"可读，是"可审计对齐"的雏形。
- 关键设计四 non-evasive 是刻意的数据目标：原则明确奖励"正面回应并解释反对理由"而非"一拒了之"，训练出的助手对有害请求会解释立场而不是模板拒绝——数据设计直接决定产品行为。
- 结果（人评 Elo）：harmlessness 上 CAI 73 vs HH-RLHF（人类标注 RLHF）63；helpfulness 上 HH-RLHF 62 vs CAI 56——无害性大胜、helpfulness 小输，tradeoff 明确。
- 结果：crowdworker 在 red-team prompts 上显著更偏好 CAI 回复；AI 标注训练的 PM 性能接近人类标注训练的 PM（CoT 对一致性提升明显）。
- 局限：16 条原则是作者手写的，原则的"覆盖度"与"冲突"（如 helpful vs harmless 打架时采样机制实际学到的分布）没有度量；AI 标注模型的偏见会被 PPO 放大成"回音室"，需要独立红队/人评做外部校验。
- 遗产：证明 harmlessness 这一维可以完全不依赖人类有害标注达到 SOTA——RLHF 的"人"不是不可替代的，至少在这一维上；金句"These methods make it possible to control AI behavior more precisely and with far fewer human labels."

## 流程图

```mermaid
flowchart TD
    A[人类写 16+16 条 constitution 原则] --> B[SL 阶段: red-team prompts]
    B --> C[初始模型生成回复]
    C --> D[随机抽一条 critique 原则生成 critique]
    D --> E[按 revision 指令生成修订版]
    E --> F[过滤模板式拒绝样本]
    F --> G[只用修订版微调 SL 模型]
    G --> H[RL 阶段: 每条 prompt 采样 2 条回复]
    H --> I[随机抽一条偏好原则做选择题判断]
    I --> J[读 A/B token 概率得 AI 偏好标签]
    J --> K[训练 preference model]
    K --> L[PPO 优化 policy]
```

## 思考题

1. CAI 把"逐条人工标注"换成"一页自然语言原则 + AI 自产数据"——这套"规则前置"范式能搬到 coding data 吗？比如把代码规范写成 constitution，让模型对自生成的代码做 critique→revision，和 Day33 STaR 的"单测答案阀"叠起来用？
2. RLAIF 全程零人类有害标注，但 AI 标注的偏见会被 PPO 放大成"回音室"——如果原则本身有盲区，数据管线里哪个环节能发现？Day36 的 RLAIF vs RLHF 对比、Day35 的 step-level 监督，哪个更可能是解法？

## 与其他篇的接口

- 与 Day 32 InstructGPT 对比：那边人类逐条排序，CAI 把人类成分压缩到原则清单一处，是偏好数据规模化的分叉点；Day 36 RLAIF vs RLHF 头对头对比接续回答一致性问题。
- 与 Day 33 STaR 对比数据阀：STaR 是"答案对错"做阀，CAI 是"原则符合度"做阀，coding 里可叠——单测做答案阀，constitution 做风格/安全阀。
- coding data 可迁移：把代码规范/安全 checklist 写成 constitution（如"不引入 SQL 注入面""错误处理不吞异常"），让模型对自生成代码做 critique→revision，自产 (bad code, revised code) 对做 SFT 或偏好数据，把 code review 规则编译成数据。
- Infra 可迁移：数据成本结构从 O(标注条数) 降到 O(原则条数) + 模型 inference；代价是回音室风险，外部校验环节不可省。

<!-- viz:stats: 16条 原则清单 | 2阶段 SL+RL -->
<!-- viz:flow: 写原则 → 自我critique → revision → AI偏好标注 -->
<!-- viz:bars: CAI harmlessness 73 | HH-RLHF 63 -->
<!-- viz:vs: 原则清单 | 规则编译成数据 || 逐条人工标 | 重 -->

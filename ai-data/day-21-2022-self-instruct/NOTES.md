# Day 21 — Self-Instruct: Aligning Language Model with Self Generated Instructions

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-21-2022-self-instruct/

- 子脉络：预训练/合成线（合成指令源头）
- 出处：Wang et al.，2022，arXiv:2212.10560
- 链接：[https://arxiv.org/abs/2212.10560](https://arxiv.org/abs/2212.10560)

## 为什么读

此前各篇都在「选」数据（influence、IFD、LIMO/s1、DEITA），前提是已有候选池；Self-Instruct 是「造」侧的起点，解决冷启动无池问题。它证明最依赖人工的指令数据环节可以被模型自举取代，后面 Evol-Instruct、OSS-Instruct、Phi-1 教科书、Magpie 都抄它的 bootstrap 循环。

## 大纲

- 问题：2022 年 instruction tuning 依赖 FLAN 式人工标注（15M 级），成本高、任务分布偏向流行 NLP 任务、多样性与创造力受限。
- 关键洞察：种子只是「格式触发器」——模型预训练里已编码任务模式的分布，175 条种子定义的是输出格式和任务形状，而非知识本身；自举不是无中生有，是把隐式知识显式化。
- 种子：175 条人工指令（分类 / 非分类两类），是全流程唯一的人工投入。
- 步骤一指令生成：8-shot prompt 生成新指令，每次采样 6 条人工种子 + 2 条历史自生成指令（后者促进多样性），分类 / 非分类分开采样避免混淆。
- 步骤二分类识别：用 12 分类 + 19 非分类 few-shot 判定新指令是否为分类任务（输出空间有限者）。
- 步骤三实例生成：分类任务用 output-first（先定类别标签、再按标签条件生成输入，防 input-first 的标签偏置，如语法纠错只生成正确语法输入）；非分类任务用 input-first。
- 步骤四过滤：ROUGE-L < 0.7 去重、关键词黑名单（image/picture/graph）、精确重复与同输入异输出实例丢弃、长度启发式。
- 产出：52,445 条指令（11,584 分类 / 40,861 非分类）+ 82,439 个实例，平均指令长 15.9 词，覆盖 100+ 任务类型；约 80% 有效（人工 200 条抽样）。
- 结果：GPT-3 在 SuperNI 上相对 vanilla GPT-3 提升 +33.1%，与 InstructGPT-001 相当（论文口径为相对提升，无 ROUGE-L 绝对值出处）。
- 结果：252 条专家手写新指令的人工评测（四级打分、盲评）超过所有公开指令数据集，仅落后 InstructGPT-001 5 个百分点（绝对）。
- 成本：175 种子 + 单个 175B 模型 API 调用，2022 年约 \$100 量级，可复现的轻量流水线。
- 局限一能力天花板：模型只能生成它能理解的任务，自举数据的复杂度被生成器封顶（平均 15.9 词、简单任务为主）——这是 Day22 Evol-Instruct 存在的理由。
- 局限二词法去重：ROUGE-L 是词法代理，同义改写漏过（假多样性），措辞相似但任务不同可能被误杀；Day24 SemDeDup 是语义版答案。
- 局限三输出无验证：实例 output 由同一模型生成，无 exec / 人工校验，分类任务的「正确标签」可能是错的，是合成数据最危险的静默错误源。
- 局限四只做一轮自举：多轮在自己输出上迭代会走向 model collapse，迭代自举的稳定性未被证明；175 是否最优种子数、换更强生成器提升是否线性，论文都没回答。
- 遗产：奠定合成指令范式；事后 DEITA 证明其 52K 里约 20% 是真金、约 80% 可丢弃，「造」必须接「选」。

## 流程图

```mermaid
flowchart TD
    A[175 条人工种子指令] --> B[8-shot 采样 6 人工加 2 自生成]
    B --> C[生成新指令]
    C --> D[分类或非分类识别]
    D -->|分类任务| E[output-first 生成标签与输入]
    D -->|非分类任务| F[input-first 生成输入与输出]
    E --> G[ROUGE-L 小于 0.7 去重与黑名单过滤]
    F --> G
    G -->|通过| H[加入 52K 指令池]
    H --> B
    H --> I[SFT 训练]
    I --> J[SuperNI 与人工新任务评测]
```

## 思考题

- **(a) 生成器能力 vs 进化补偿**：固定 175 种子，三臂：A = 原生 Self-Instruct 52K；B = A 经一轮 Evol-Instruct 式 in-depth 进化；C = 换更强生成器（32B vs 7B）直接自举。评：Evol-Complexity scorer 分布 + SuperNI/MT-Bench。判据：若 B≈C → 复杂度瓶颈可用进化补偿，与生成器解耦；若 C≫B → 进化补不上能力天花板，种子 / 生成器才是第一变量。
- **(b) 词法去重 vs 语义去重**：同一 52K 自举池，A = ROUGE-L<0.7 去重；B = SemDeDup 语义去重（cos>0.9）；C = 双重。看有效样本数、Vendi 多样性、下游分数。判据：若 B 下游显著更好 → 词法去重误杀语义新样本；若持平 → 指令域内词法≈语义，0.7 阈值是工程最优点。
- **(c)（初读疑问）**：Self-Instruct 175 种子是否对 coding 复杂度天花板过低？若换成 80k 开源 code snippet 当种子 (OSS-Instruct 路线)，ROUGE-L 0.7 去重是否仍适用还是需 AST 去重？决定 coding 6k 集用哪种种子源

相关讨论（Gemini 网页版，2026-09-21）：https://gemini.google.com/app/7fb9bc28b9820578

## 与其他篇的接口

- 合成线源头：Self-Instruct（175→52K bootstrap）→ Day22 Evol-Instruct（复杂度演化）→ Day27 OSS-Instruct（code 版，种子换 80K 开源代码片段）→ Phi-1 教科书合成；种子来源（人工 vs 真实代码）决定合成数据的「真实性天花板」与真实分布的 KL 距离。
- vs Day20 DEITA（造与选互补）：链条 175→52K（造）→ DEITA 三因子→6K（选）→ LIMO/s1 1K（精选），即「造-选-精」三级漏斗；Day12 SuperFiltering 的池正是 Alpaca 52K 这一产物。
- vs Day23 LIMA：同一条「种子哲学」——LIMA 的 1K 人工精选 ≈ 175 种子的放大版；LIMA 是人工策展的极致，Self-Instruct 是自动自举的极致，同属 less-is-more 上游。
- vs Day15 R1：<10K 冷启动合成是 Self-Instruct 的现代极简版——更强模型、更少种子、verifiable reward 替代人工质检。
- 迁移到 coding：175 条手写 code 种子（50 条 StackOverflow 高赞改写 + 125 条 text-to-code 模板，分类 / 非分类分池）→ 8-shot 自举 10K code 指令 → Day16 parser+exec 三级瀑布洗掉约 40% 不可编译样本 → DEITA 式 $s = c \times q$ 二次选 1K（ $c$ = CF rating / 圈复杂度， $q$ = 测试通过率），验证 LIMA 式「1K 打赢全量」在 code 上是否成立；真实代码种子可用时直接走 OSS-Instruct 路线。

<!-- viz:stats: 175 人工种子 | 52000条 自举 | 33% SuperNI提升 -->
<!-- viz:flow: 175种子 → 自举生成 → ROUGE去重 → 52k指令 -->

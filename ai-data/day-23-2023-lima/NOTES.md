# Day 23 — LIMA: Less Is More for Alignment

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-23-2023-lima/

- 子脉络：SFT vs RL / 偏好数据线（少即是多原点）
- 出处：Zhou et al.，2023，arXiv:2305.11206
- 链接：[https://arxiv.org/abs/2305.11206](https://arxiv.org/abs/2305.11206)

## 为什么读

Day21→22 学了「合成更多、更复杂」，LIMA 补相反的一半：什么时候不该加量。它是「少即是多」在通用对齐域的原点（LIMO/s1 的前身），给出极少量数据需要满足的质量与覆盖条件——来源策展、回答风格、任务多样性、近重复控制。

## 大纲

- 问题：2023 年默认答案是「对齐 = 百万级指令 + RLHF」；给定强预训练基座，对齐阶段到底在学什么？
- Superficial Alignment Hypothesis：模型的知识与能力几乎全在预训练习得，对齐只是教「与用户交互时该用哪个格式子分布」——「Superficial」修饰的是对齐，不是能力；推论是小样本即可，问题从堆量变成多样性 × 质量两轴各要多少。
- 数据构成（Table 1）：训练集 1,000 条 ≈ 750,000 tokens —— StackExchange(STEM) 200 + StackExchange(Other) 200 + wikiHow 200 + r/WritingPrompts 150 + Natural Instructions 50 + 作者组 Group A 手写 200；dev 50（Group A 手写）；test 300（r/AskReddit 70 + Group B 手写 230）。即社区 750 + 手写 250，不是笼统的「1k 人工精选」。
- 风格过滤器：回答限 1200–4096 字符窗口；去第一人称、去自引用、去链接 / 图片 / HTML，只保留代码块与列表；StackExchange 按 $\tau=3$ 温度跨 75 个 STEM + 99 个其他社区均匀采样，问题要求顶分 ≥10 且标题自包含。
- 手写回答格式：统一「先承认问题、再给答案」（acknowledgment + answer）结构，论文假设这能帮模型形成 chain of thought——风格统一是生成过程的脚手架，不只是审美。
- 多样性的操作化： $\tau=3$ 温度采样是「均匀覆盖」的可执行定义；wikiHow 先分 19 类再抽文章是分层采样；SE 先分 STEM/Other——LIMA 把「多样性」从形容词变成采样协议，是后来配额式多样性（LIMO 战略采样、s1 的 MSC 50 域配额）的鼻祖。
- 质量过滤的双层语义：长度窗是「信息量下限 + 注意力上限」的工程近似，去第一人称 / 自引用是「助手身份一致性」约束；它筛的是角色，不是难度，与 DEITA 复杂度、DPO-Gap 难度正交。
- safety 补丁：13 条毒性 prompt 配拒答式回答，safety 行为用少量 SFT 示范直接装进去，是后来所有 safety SFT 的雏形。
- 训练：LLaMA-65B 纯 SFT，15 epochs，AdamW，lr $1\times10^{-5}$ 线性衰减到 $1\times10^{-6}$ ，batch 32，EOT 说话人分隔；perplexity 与生成质量不相关，checkpoint 在 50 条 dev 上人工选 5–10 epoch——便宜代理在小数据对齐上不可靠的原文证据。
- 结果（人工偏好）：LIMA vs GPT-4 有 43% 等同或更优（等同占大头，不是「打赢 GPT-4」）、vs Bard 58%、vs DaVinci003 65%；打赢 52K 训的 Alpaca-65B；绝对打分 88% 满足需求、50% 评为 excellent；GPT-4 当裁判复现结论。
- 消融（7B + ChatGPT 1–6 Likert）：多样性有效（过滤后 SE 2k 显著 > 同质 wikiHow 2k）；质量有效（filtered vs unfiltered SE 差 0.5 分）；数量无效（2K→32K，16 倍数据量打分 plateau，doubling 无增益）。
- 对齐 scaling 形状： $Q \approx f(\text{diversity}, \text{quality})$ ， $\partial Q / \partial N \approx 0$ （ $N \ge 2\text{K}$ 后）——边际信息在多样性维度，重复采样只是在同一格式子分布里加密度。
- 多轮对话：零对话样本也能多轮（但 6/10 在 3 轮内崩）；+30 条手工对话链 → excellent 率 45.2%→76.1%、失败 15/42→1/46；能力在预训练，对齐只做子分布选择，这是假说最干净的行为证据。
- 局限一容量前提未测：主结果 65B，脚注 5 承认 7B 上 1,000 不稳定、至少 2,000 才稳——「1k 足够」绑定强基座，剂量下限与容量相关。
- 局限二去污染只有声明没有方法：组间有接触、存在 shared priors，test 300 里 230 来自 Group B 手写，「泛化到未见任务」声明打折扣。
- 局限三评测域与风格代价：评的是通用助手问答，不是 coding / 数学等可验证任务，结论不能直接搬到 coding SFT；风格统一 = 分布收窄，且论文没消融过风格统一本身；30 条链是 10 次 live 对话的小样本，剂量曲线未测。

## 流程图

```mermaid
flowchart TD
    A[StackExchange 高分问答] --> D[风格过滤与温度采样]
    B[wikiHow 分 19 类抽文章] --> D
    C[r/WritingPrompts 人工精选] --> D
    D --> E[社区 750 条]
    F[作者手写 200 加 Natural Instructions 50] --> G[手写与补充 250 条]
    E --> H[1K 定版约 750K tokens]
    G --> H
    H --> I[65B 纯 SFT 训练]
    I --> J[dev 人工选 checkpoint]
    J --> K[人工偏好评测]
```

## 思考题

1. LIMA 的 1,000 条数据具体由哪些来源和策展标准组成？质量、任务覆盖、回答风格与去重各自如何定义，哪些标准最可能贡献主要增益？
2. 对比 Day21 Self-Instruct / Day22 Evol-Instruct 的“合成扩量与复杂度演化”，LIMA 的 quality-first 路线在哪些任务上更强，在哪些长尾覆盖上会吃亏？能否组合成“先扩池、再精选”的数据流水线？
3. 对比 Day20 DEITA 的自动三因子选数，哪些 LIMA 人工标准能自动化为 coding data 的门禁（可执行性、边界条件覆盖、答案简洁度、近重复），并作为 SFT / RL data 的小型 gold set？
- **(a) 风格统一 vs 过程质量的归因**：LIMA 说"回答风格统一"是关键（表面），LIMO/s1 说"过程完备/自我修正"是关键（行为）。设计 2×2：同一题池，{风格统一，风格杂} × {过程好（含检查/回溯/修正），过程灌水}，四组各 250 条，同基座 SFT，比下游 delta。可证伪判据：若"风格杂 + 过程好" ≈ "双好" >> "风格统一 + 过程差" → s1/LIMO 赢，LIMA 的风格统一只是"过程脚手架"的廉价代理；若"风格统一"主效应显著 → 对齐阶段格式信号独立有效，LIMA 的假说在过程质量之外还有残差解释力。追问：论文 §2.2 声称 acknowledgment+answer 结构"helps form chain of thought"，但从没消融过它 —— 把这一结构单独拿掉看 delta，是补上论文自己欠的实验。
- **(b) 对齐数据的最小剂量 × 容量**：LIMA 脚注 5（7B 上 1k 不稳定、至少 2k）× LIMR §3.3（7B 上 s1/LIMO 1k 模板 AIME 15.8 失效）× 主结果都在 32B/65B。实验：基座 {7B, 32B, 65B} × 数据量 {1k, 2k, 4k, 8k} × {LIMA 式策展，随机}，画对齐质量（人工偏好 / ChatGPT Likert）曲线。判据：若"最小稳定剂量"随容量单调下降 → "少即是多"必须写成容量函数 $N_{min}(C)$ ，1k 不是常数；若某容量下策展 8k 仍不敌随机 8k → 策展标准与该容量错配（呼应 LIMR 的"选择标准与阶段对齐"，这里是与容量对齐）。这是把三篇的容量 caveat 合成一个可测函数的实验。

相关讨论（Gemini 网页版，2026-09-23）：https://gemini.google.com/app/d5cc4082a2de4320

## 与其他篇的接口

- vs Day21 Self-Instruct（论文自己的 head-to-head）：1k 人工策展打赢 52K 自举的 Alpaca-65B，是 quantity 路线第一次被正式记败绩；分叉点是赌「生成器够强」还是赌「人的品味够准」，可组合为先扩池、再精选。
- vs Day17 LIMO / Day18 s1（三姐妹）：同 1k 尺度同纯 SFT，教的东西不同——LIMA 教助手口吻（信人的品味）、LIMO 教认知模板（信模型失败率）、s1 教思考行为（信过程分布）；共享软肋是结论都绑定强基座、完备性前提未度量。
- vs Day20 DEITA（人工原型 → 自动化）：LIMA 三旋钮（多样性 $\tau=3$ 分层采样、质量字符窗 + 风格滤、数量 plateau）是 DEITA $d/c/q$ 三因子的人工原型；但人工品味在复杂度轴上没有显式定义，LIMA 选的是「好回答」不是「难问题」。
- vs Day11 LIMR 与偏好线：LIMA 选输入质量（信人），LIMR 选对学习过程的贡献（信 rollout 轨迹）——「少即是多」成立的条件是选择标准与学习阶段对齐；LIMA 还证明偏好建模不是必需的，纯 SFT 打赢 RLHF 的 DaVinci003（对照 Day26 UltraFeedback / Day13 DPO-Gap）。
- 迁移到 coding：LIMA 式 1k coding gold set——三门禁转译为回答结构三段式（problem-restatement → solution → explanation）、语言 × 题型分层 $\tau$ 采样、parser + 编译 + 隐藏测试质量门（code 的质量必须可执行定义）；验收同基座 1k 精选 vs 52K 全量 head-to-head，打不赢即测出 Superficial Alignment Hypothesis 在 code 域的边界；30 条工具对话链移植测多轮失败率（对标 15/42→1/46）。

<!-- viz:stats: 1000条 策展 | 750 社区 | 250 手写 | 43% 平/胜GPT-4 -->
<!-- viz:flow: 社区挖掘 → 手写200 → 风格过滤 → 1k定版 -->
<!-- viz:bars: LIMA vs GPT-4 43% | LIMA vs Bard 58% | LIMA vs DaVinci003 65% -->
<!-- viz:vs: LIMA人工策展 | 1k打赢52K Alpaca || Self-Instruct自举 | 52K; 被打赢 -->

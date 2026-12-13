# Day 09 — Qwen2.5 Technical Report

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-09-2024-qwen2.5/

- 子脉络：预训练/合成线（预训练到 SFT/RL 的数据飞轮）
- 出处：2024，arXiv:2412.15115
- 链接：[https://arxiv.org/abs/2412.15115](https://arxiv.org/abs/2412.15115)

## 为什么读

三大 2024 开源 frontier 配方三角（Llama 3 / DeepSeek-V3 / Qwen2.5）的第三极，也是 pretrain 向 SFT/RL 跨线的桥梁：预训练做完之后数据故事怎么继续——每个阶段的数据产出变成下一阶段的数据输入。

## 大纲

- 核心命题：把数据工作从一次性预训练配方拉长为贯穿全生命周期的 data flywheel——数据的消费者同时是数据的生产者（Instruct 模型过滤预训练语料、生成合成数据、训练 RM 筛 SFT）；效率来源与结构性风险同源。
- 预训练层：7T 拉到 18T，分阶段切换 mixture；四个杠杆——① Qwen2-Instruct 当多维质量过滤器给 18T 打分（上一代模型当下一代的筛子，代际递归）；② 并入 Qwen2.5-Math / Qwen2.5-Coder 专用数据（专家数据反哺通用模型）；③ 合成数据由 Qwen2-72B-Instruct + Qwen2-Math-72B-Instruct 生成，再用 general RM + Qwen2-Math-RM-72B 过滤（RM 即质量门）；④ Qwen2-Instruct 做域分类定配比，降采样 e-commerce / social media / entertainment，升采样 technology / science / academic。
- 复核修正一：5.5T 语料（最终训练集 5.2T，70% Code / 20% Text / 10% Math）是 Qwen2.5-Coder 自身的预训练规模，主报告只说 18T 并入了 Math/Coder 专用数据，未披露 code 占比——「18T 中 code 约 5.5T」收回。
- SFT 层：1M+ examples、九轴能力数据、2 epochs、seq 32,768、LR 从 $7\times 10^{-6}$ 到 $7\times 10^{-7}$ 、weight decay 0.1、grad clip 1.0；九轴按可验证性排成谱——纯合成（long-gen back-translation 把输出从 <2K 拉到 8K）→ RM 过滤（math rejection sampling）→ 执行验证（coder 多语言 sandbox 静态检查与单元测试、instruction-following 的 code-based validation）。
- SFT 细节：coding 约 40 种语言、多智能体协作生成；instruction-following 由 LLM 同时生成 instruction + verification code + unit tests，execution feedback 做 rejection sampling，把主观能力客观化；logical reasoning 70k 新 query；structured、cross-lingual（高资源→低资源翻译 + 语义对齐检查）、system prompts 数百个；response filtering 用 critic + 多智能体打分，全票通过才留。
- RL 层 offline（§4.2）：DPO 约 150K pairs，专攻 RM 难评的能力（reasoning / factuality / instruction-following），复用执行反馈 + 答案匹配的白盒管线——SFT 模型对新 query 重采样，pass 为正例、fail 为负例，人工+自动双审，训 1 epoch、LR $7\times 10^{-7}$ ；设计哲学是按评估器可靠性分诊：白盒信号能评的走 offline DPO，黑盒偏好才走 online GRPO。
- RL 层 online（§4.3）：GRPO 的 RM 训在多阶段 checkpoint（SFT/DPO/RL 各阶段）× 多温度采样的响应上（DPO 数据也并入，防 RM 过拟合单一策略分布）；query 按 RM 打分方差降序排列、高方差优先（uncertainty sampling 的 RL 版）；每 query 采样 8 个响应，global batch 2048。
- Math 线递归版飞轮（归因修正）：RM → 迭代进化 SFT 数据 → 更强 SFT 模型 → 迭代更新 RM → 下一轮 SFT → 最终 RM 做 RL，是 Qwen2.5-Math 报告的 self-improvement 设计，不是主报告 §4；主报告链条是 SFT → offline DPO → online GRPO。Math 预训练侧同样递归：合成数学数据使 Math Corpus 从 v1 700B 到 v2 超 1T。
- 去污染（§5，写在评测章节而非数据章节）：训练序列与任一测试序列的 token 级 LCS 至少 13 且至少为两者较短长度的 0.6 倍则删除；双条件防短串误杀与长文档局部重合，但对改写式污染无效，13 这个阈值无消融。
- 结果（复核修正二）：72B 与约 5 倍大的 Llama-3-405B-Instruct 是 competitive（论文原文用词），初读的「超」是夸大已收回；参效比故事成立，动词要用对。另有 MoE Turbo/Plus 用相同 data 做成本/性能权衡。
- 局限一：零数据消融——18T 四杠杆、SFT 九轴、DPO→GRPO 两阶段无一处消融，不能引用 Qwen2.5 证明「RM 迭代 SFT 有效」「合成数据有用」「两阶段 RL 优于单阶段」；飞轮每个环节边际贡献不可归因，且没有任何可复现对照组，比 DeepSeek 更难抄。
- 局限二：RM 三重角色（合成过滤 + SFT 数据迭代 + online RL 奖励）等于三重偏见放大，论文未做 RM 偏见审计；R1 的纯 RL + 可验证奖励恰是对它的反例，代价是只适用于可验证任务。
- 局限三：Coder 配比实验（70:20:10 优于 85:15:5 优于 100:0:0，纯 code 最差）证伪「code 越多越好」，但只是 Coder 小规模、code 域、Coder 架构上的实验，70/20/10 是否对 dense 72B 或 18T 通用语料最优无依据——配比是预算 × 架构 × tokenizer 的函数。
- 局限四：多语跨语言迁移是把低资源语言 SFT 数据变成高资源语言的投影，本土表达与文化特定指令被系统性抹平，论文未评估本土性损失；版图更大不等于每种语言都好。
- 遗产：数据飞轮的工业化存在性证明；「按评估器可靠性切分管线」与「评估器的数据也要多样性」是两条可直接抄的数据架构思想。

## 流程图

```mermaid
flowchart TD
    A[上一代 Instruct 模型] --> B[过滤与域分类定配比]
    B --> C[18T 预训练并入 Math 与 Coder 数据]
    A --> D[生成合成数据]
    D --> E[RM 过滤合成数据]
    E --> C
    C --> F[1M SFT 九轴能力数据]
    F --> G[offline DPO 白盒信号造对]
    G --> H[online GRPO 方差优先采样]
    H --> I[72B 与 MoE 模型]
    I --> A
```

## 思考题

1. Qwen2.5 把 pre-training 从 7T 拉到 18T，具体怎么做弱模型（Qwen2-Instruct）多维质量过滤、域分类定配比和合成数据 RM 过滤？（file-level + repo-level 两级预训练是 Day16 Qwen2.5-Coder 的，不是本篇主报告的）与 Llama 3 的 5 级瀑布 + DeepSeek 的"去冗余保多样"比，去重/质量栅栏有何不同，哪个更省算力？（2026-09-09 注：本题前提中的"DeepSeek MinHash 0.90"已在 Day08 第二轮复习中收回，非论文事实；比较时以"存在性"而非"阈值数字"为准）
2. 它的 1M+ SFT + 多阶段 RL 是怎么组织的（主报告链条是 SFT → offline DPO → online GRPO；RM → SFT → 新 RM → 下轮 SFT → 最终 RM 做 RL 的迭代进化是 Qwen2.5-Math 的 self-improvement，不是主报告的）？拿这条 RM-based 路线和 Day 4 LESS 用 Adam 感知的 low-rank 梯度相似度选 5% 相比，Trade-off 在哪？为什么 Qwen 选 RM-based 而非 gradient influence？对你 50 万合成池，哪个更可落地？
3. 对比 Day 7 Llama 3 405B(15.6T) 和 Day 8 DeepSeek-V3 671B MoE(14.8T code 30%+ FIM 10%)，Qwen2.5 72B 用 18T 与约 5 倍大的 Llama-3-405B-Instruct competitive（论文原文用词，不是"超"），三家的 code 占比 / 合成策略 / 多语配比 / 评测差异如何解释参效比差异？若你把 50 万合成池按 Qwen 配方做长上下文合成（repo 级 packing 是 Day16 Coder 的做法），会比 Llama 3 annealing 更省还是更贵？Infra 视角：Bloom + MinHash vs 弱模型 scorer，哪个是 18T 瓶颈？

综合 **Day09 Qwen2.5、Day07 Llama 3、Day04 LESS、Day15 R1**（答案不在任何一篇原文里）：

**(a) 三种"便宜评估器"的哲学对决。** Llama 3 用 annealing（8B proxy + 40B tokens + 30% 新数据权重，看 GSM8k/MATH delta）评估数据源价值——评估器是**下游分数**（外部锚点）；Qwen2.5-Math 用 RM 迭代进化 SFT 数据（Qwen2.5 主报告则是 RM 过滤合成/SFT 响应 + offline DPO → online GRPO）——评估器是**模型自己的偏好**（自我参照）；LESS 用梯度相似度选目标任务数据——评估器是**目标梯度**（任务参照）。三者都是"用便宜信号指导昂贵的数据决策"，但便宜信号的参照系完全不同。问题：在你的 500k coding 池、固定预算下，你要决定"下一批 50k 合成预算花在哪类数据上"——设计一个三臂实验，每臂用一种评估器做决策：明确每臂的输入信号、决策规则、proxy 验证方式（不许用"训完看 HumanEval"当验证，那是作弊）；并论证：在什么条件下"自我参照"的 RM 会系统性跑偏（提示：§4.5 的三重偏见放大 + R1 用白盒奖励替代 RM 的反例），以及你怎么用 Llama 3 式的外部锚点给 RM"上刹车"（给出刹车的具体触发条件，不能只说"人工抽检"四个字）。

**(b) SFT-vs-RL 的数据量之争。** Qwen2.5 路线：1M+ SFT + 多阶段 RL（DPO ~150K pairs + GRPO）；R1 路线：<10k 冷启动 + 纯 RL（可验证奖励）。两篇合在一起，恰好构成"后训练到底需要多少 SFT 数据"的对照实验——但注意两个不对齐点：① 两者优化的目标能力不同（Qwen 是通用 instruct 能力：长文本/结构化/指令跟随/多语；R1 是数学/代码推理）；② R1 的纯 RL 依赖"可验证奖励"这一白盒信号。从数据视角回答：(1) 画出"能力类型 × 评估器可靠性"二维图，把 Qwen 的九轴 SFT 能力和 R1 的推理能力放进去，标出哪类能力适合"大 SFT + RM"，哪类适合"小冷启动 + 纯 RL"，并说明 Qwen §4.2 的 offline/online 切分正好落在这张图的哪条分界线上；(2) 对你自己的 coding 数据工作：如果目标是"仓库级 agent 能力"（SWE-bench 类），你会选 Qwen 式还是 R1 式？给出数据管线设计（冷启动数据从哪来、可验证奖励怎么做、SFT 占多少 token 预算），并论证为什么"中间路线"（比如 100k SFT + RL）可能两头不靠（提示：想想 R1 冷启动数据的"格式"作用 vs Qwen SFT 数据的"能力覆盖"作用，两者缺一不可时中间量意味着什么）。

## 问答补充（2026-09-09）

**问题**：Llama 3：评估器=下游分数（外部锚点）；Qwen2.5：评估器=模型自己的偏好（自我参照）；LESS：评估器=目标梯度（任务参照）。这个实验很好设计啊——用评估器筛选数据然后跑训练、看 eval 提升多少。在什么条件下"自我参照"的 RM 会系统性跑偏？validation eval dataset 完全正交、评估器太弱、gradient 用的模型太弱，都有可能系统性跑偏。

**答**：三臂共享同一个候选池、同一个 50k 预算，各自用评估器做分配决策，然后在同一个小 proxy 上训、同一套 held-out 评测上看 delta。但"好设计"的魔鬼在：**ground truth 的定义会不会让某条臂不战而胜**。裁判用 proxy 训完看 HumanEval 涨多少 → Llama 3 那条臂（annealing 本来就是直接测 HumanEval delta）带答案进考场；裁判用人工偏好 → RM 臂天然占优。公平设计必须声明：裁判和三条臂的参照系都不重合——比如裁判是"全新任务簇上的 few-shot 泛化"，三臂只在旧任务上做决策；比的是"便宜信号的外推能力"而非"谁离裁判更近"。另有关键约束：验证用的训练必须是 **proxy 级**（小模型、少 token），否则为验证"便宜评估器"付了"昂贵训练"的全款，实验本身失去意义。

跑偏情形（记真实目标为 $R^*$ ，不可直接观测；RM 为 $R_\theta$ ；RM 训练数据为 $D_{RM}$ ）：

1. **eval 与训练目标正交**： $R_\theta$ 只在 $D_{RM}$ 的支撑集 $\mathrm{supp}(D_{RM})$ 上被训练去逼近 $R^*$ ；正交的 eval 维度落在支撑集之外，RM 打分是纯外推——跑偏是数学上**预期内**的。纠正方向不是"换更强的 RM"，而是把正交维度的数据补进 $D_{RM}$ ，扩大支撑集。
2. **评估器太弱**：逼近误差里的 bias 项，不是 variance。弱 RM 表达能力不够，学不会真正的 $R^*$ （比如 1B 的 RM 验证不了数学推理链），于是锁死在**伪相关特征**上：长度、格式、语气的自信程度。这就是 Goodhart 在这里的形态——"当一个有偏的度量变成目标，偏差会被系统性放大"。与情形一的区别：情形一是"没见过"，情形二是"见过但学不会，只好学歪的"。
3. **梯度来自太弱的模型（LESS 那条臂的版本）**：LESS 的 score 本质是 $\cos(\Gamma(z), \bar{\Gamma}_{tgt})$ ，其中 $\Gamma$ 是 Adam 感知的投影梯度特征。influence 理论的一阶近似只在 $\theta$ 的局部成立——弱模型的梯度是在**错误的切空间**里算的影响力：弱模型还没学会的特征方向，在它的梯度里根本不存在，所以它选出的数据是对"弱模型有用"的数据，不是对最终强模型有用的数据。形式化地说： $\nabla_\theta \ell$ 在 $\theta_{weak}$ 和 $\theta_{strong}$ 处指向不同的函数空间方向，cosine 相似度量的参照系整个错了。
4. **闭环迭代放大**（Qwen 飞轮里最危险的）：RM 选数据 → 新模型在 RM 高分区里采样 → 下一轮 RM 的训练数据分布向高分区收缩 → RM 的支撑集越来越窄 → 打分越来越自信、越来越偏。这和 model collapse 是同一数学结构（在自己输出上迭代训练），只是发生在"偏好"维度而非"文本"维度。

**刹车条件（可执行，不用"人工抽检"糊弄）**：每轮记录 $\Delta R_\theta$ （RM 自评分数变化）和 $\Delta A$ （Llama 3 式外部锚点指标变化，RM 永远见不到、也永远不参与选择）。触发条件：**连续两轮 $\mathrm{sign}(\Delta R_\theta) \neq \mathrm{sign}(\Delta A)$ ** ，或在 fresh 样本上 $\mathrm{corr}(R_\theta, A)$ 跌破阈值（比如 0.3）。触发后不停训，而是取"RM 打分高但锚点指标差"的分歧 slice——这是信息量最大的 slice，主动学习里最值得标注的部分——重新人工标注，刷新 $D_{RM}$ ，再开下一轮。这正是 Qwen §4.2 把"白盒信号能评的"切去 offline 的深层原因：**白盒信号就是给自举飞轮配的外部锚点**。

**关联**：Day 07 Llama 3（annealing 下游分数评估）、Day 09 Qwen2.5（§4.2 白盒/黑盒分诊、多轮 RS+DPO 飞轮）、Day 04 LESS（目标梯度选择）。

## 与其他篇的接口

- 直接对比 Day08 DeepSeek-V3：DeepSeek 讲预训练之中（表示层重写），Qwen 讲预训练之后（飞轮门禁），正交可叠加；共同点是都不给消融不给阈值。
- 前驱 Day07 Llama 3（两种便宜评估器的分野）：Llama 3 评估器是下游分数（外部锚点，风险是跨规模迁移 gap），Qwen 评估器是模型自己的偏好（自我参照，风险是自举偏差）；配比分类与 knowledge classification 同构，Qwen 写明了哪几类 over/underrepresented。
- 选择线 Day04 LESS：LESS 梯度相似度选 5% 是贵而准、目标导向，Qwen RM 打分是便宜而自举、偏好导向；有明确目标任务时 LESS 对症，通用 SFT 配比时 RM 可落地但要配外部锚点防跑偏。
- 同门 Day16 Qwen2.5-Coder 是 code 域实例化（5.2T 最终训练集、file-level 8K 到 repo-level 32K 两级预训练、fastText 4 级过滤使 HumanEval+MBPP 41.6%→46.8%、合成 executor 验证）；Day09 是飞轮总论。
- 后继/对立 Day15 R1（飞轮 vs 冷启动）：1M SFT + 多阶段 RL 对 <10k 冷启动 + 纯 RL，构成「后训练需要多少 SFT 数据」的两极；R1 依赖的白盒可验证奖励正是 Qwen offline RL 管线生产的东西，R1 是飞轮白盒腿的极端化。
- 偏好线 Day26 UltraFeedback 与防漏线 Day30：Qwen 把响应多样性做进采样设计（多阶段 checkpoint × 多温度），UltraFeedback 把多样性做进模型来源；Qwen 去污染只防原文复制，Day30 补 semantic-level 匹配。
- 可迁移实验：500k 池按有没有白盒验证器分诊（有测试/可执行走执行反馈造 DPO pairs，不许 RM 当唯一门禁；无白盒走 RM + 人工抽检）；RM 训练数据改多阶段 checkpoint × 多温度；instruction-following 子集做 code-based validation。

<!-- viz:stats: 18T 预训练 | 1M SFT | 72B 模型 -->
<!-- viz:flow: 18T预训练 → 1M SFT → offline DPO → online GRPO -->

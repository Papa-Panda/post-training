# Day 31 — DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-31-2023-doremi/

- 子脉络：数据配比层
- 出处：Xie et al.，2023，arXiv:2305.10429
- 链接：[https://arxiv.org/abs/2305.10429](https://arxiv.org/abs/2305.10429)

## 为什么读

主干已闭环"数据从哪里来、怎么合成、过滤、去重、选择、验证和防漏"，还少一个旋钮：不同来源各喂多少。DoReMi 用小代理模型的跨域 excess loss 自动学出预训练 domain mixture，把大模型报告里的经验配比改造成可由小模型学习的数据配方。

## 大纲

- 问题：预训练各数据域的采样比例显著影响效果，却常靠 token 量或人工经验设置；即使每个域都很干净，错误配比仍会浪费 token budget 或压低长尾域表现。
- 目标：一个不依赖下游任务标签、可由小模型估计并迁移到大模型的数据配方。
- 步骤一分域：将语料划分为多个 domain（如 Wikipedia、GitHub、books、web）。
- 步骤二训 reference：按 reference mixture 训练小 reference model。
- 步骤三估 excess loss：用同规模 proxy model 估计各域相对 reference 的 excess loss，近似该域的"可学习余量"而非原始 loss——避免把纯噪声或天然高熵域误当高价值数据。
- 关键设计一截断：把负 excess loss 截为 0，降低噪声域与极易域的误导。
- 关键设计二平滑：保留小的 uniform smoothing 权重，避免某个 domain 被彻底饿死。
- 关键设计三时间平均：对 domain 权重沿训练轨迹求平均，提高稳定性。
- 步骤四重采样：按学到的新权重重采样语料，再训练 full-size model。
- 结果：用 280M reference/proxy 为 8B 主模型定配比，在 The Pile 上平均 few-shot 准确率提升 6.5 个百分点。
- 结果：以 2.6× 更少训练步数达到 baseline 准确率，且各域 perplexity 都改善。
- 局限：coding domains 常重叠且层级化（同一条样本同时属于 Python、GitHub、可执行、repo-level），domain taxonomy 若设计不当，权重不可辨识、mixture 的工程可解释性差；各域权重、消融与跨规模稳定性待读后核对。
- 遗产：确立 domain-level allocation 这一层——位于样本级过滤/选择之间，"先把数据分域，再决定各域采样概率"的宏观重加权。

## 流程图

```mermaid
flowchart TD
    A[语料划分为多个 domain] --> B[按 reference mixture 训小 reference model]
    B --> C[同规模 proxy model 估计各域 excess loss]
    C --> D[负 excess loss 截为 0 并加 uniform 平滑]
    D --> E[沿训练轨迹时间平均 domain 权重]
    E --> F[按新权重重采样语料]
    F --> G[训练 full-size model]
```

## 思考题

1. DoReMi 为什么用 proxy 相对 reference 的 non-negative excess loss，而不是直接用高 loss 给 domain 加权；它如何避免把纯噪声或天然高熵域误当成高价值数据？
2. 对 coding data，domain 应按来源（GitHub/文档/问答）、语言、难度还是可执行性切分；怎样保留 provenance，才能让学到的 mixture 可审计、可重采样？
3. 对比 Day 04 LESS 与 Day 25 FineWeb：什么时候应做样本级 target-aware selection，什么时候应做规则过滤，什么时候应做 DoReMi 式 domain-level allocation；三层怎样串成一条数据管线？

## 问答补充（2026-09-08）

> 来自 `ai data` side chat 用户主动问答（2026-09-08 09:46 PDT），归档时精简整理；答案保留原符号定义与结论。

**问题（用户）**：a) 过滤和配比谁的边际贡献更大？DoReMi 是先切开学权重的，所以猜配比影响更大？ b) "先过滤再配比"是合理的工程决策吗？毕竟过滤的效果可以单独测出来。

**核心答案**：

(a) "谁更大"有个更锋利的切法。先定义：域划分 $D = \{d_1, \dots, d_K\}$ ，域内分布 $P(x|d)$ ，域间权重 $w_d = P(d)$ 。**过滤是域内操作**（改 $P(x|d)$ ，把域内的烂样本拿掉），**配比是域间操作**（改 $w_d$ ，域之间怎么分 token）——配比永远修不好域内的噪声，过滤也永远修不好域间失衡。谁的边际贡献大，取决于池子里哪个是 binding constraint。对合成题池（典型问题是域内噪声而非某域 token 太多），押过滤的边际更大。2×2 预测：(开，DoReMi) ≥ (开，均匀) > (关，DoReMi) > (关，均匀)；关键的一对是中间两个——(开，均匀) vs (关，DoReMi)，这是"样本级过滤"和"域级重加权"作为**去噪替代品**的正面对决。

但这个 2×2 设计本身有个漏洞：**DoReMi 会吃掉过滤的功劳**。DoReMi 的 excess loss 是 $e_d = \ell(\mathrm{proxy 在\ } d) - \ell(\mathrm{专训\ } d \mathrm{的\ ref\ 在\ } d)$ ；烂域里连 ref 都学不好， $e_d$ 小，权重自然被压低——所以 (关，DoReMi) 这一格里，"配比"的贡献已经包含了一部分去噪，测出来的"配比边际"会被系统性高估。修正办法：DoReMi 的 domain 必须切得和过滤正交（按来源×可执行性切，而不是按"质量"切），或者把总增益拆成：过滤主效应 + 配比主效应 + 交互项。交互项为负（替代关系）时，"谁更大"本身就是顺序依赖的伪问题。

(b) "先过滤"的工程直觉是对的，而且可以比"能单独测出来"说得更硬：① 噪声污染一切下游估计——DoReMi 的 proxy 在池子上训出来，池子越脏，excess loss 估计越不准，学出的权重越不可信，先过滤 = 先给估计器降噪；② 成本不对称——过滤大多局部、便宜、可并行（dedup、heuristic），配比学习全局、贵（要训 proxy），便宜的先做；③ 可单独测量。但 caveat：**过滤不是配比中性的**——line-dedup 会系统性砍掉 code 域的高频样板（license、import），过滤完 $P(d)$ 已经变了，code 域可能凭空缩水。正确流程不是"过滤→配比→收工"，而是：过滤 → 重测域直方图 → 在过滤后的池子上学权重 →（可选）再一轮轻过滤；一轮就够，因为过滤对 excess loss 的影响是二阶的。

**修正说明（2026-09-08，同轮对话内）**：昨日思考题题干中"过滤后该域 excess loss 下降、权重被系统性低估"的断言过强，现收回一半——过滤后 proxy 和 ref 的 loss 都下降，gap 的符号不确定；"过滤与配比不交换"成立，但偏差方向不定。原文其余部分不做改动。

**关联**：Day 31 DoReMi（domain-level allocation）。
**图谱关系**：接 Day 24 D4（域内去重）、Day 25 FineWeb（网页过滤）、Day 04 LESS（样本级目标感知选择）——DoReMi 位于"过滤"和"选择"之间的配比层；与 Day 07 / Day 08 / Day 09 报告中的经验配比是一脉，"把人工经验配比改造成可由小模型学习的数据配方"。

## 与其他篇的接口

- 知识图谱位置：预训练数据线新增的"配比层"——Day 24 D4 决定域内哪些文档去重/保留，Day 25 FineWeb 决定网页数据如何过滤，Day 31 DoReMi 决定清洗后的各数据域各占多少。
- 接 Day 07 Llama 3、Day 08 DeepSeek-V3、Day 09 Qwen2.5 的"多域预训练 mixture"线，把经验配比改造成可学习配方。
- 与 Day 04 LESS 对比：LESS 用目标任务梯度在样本级选少量 SFT 数据；DoReMi 不依赖下游标签，用 excess loss 给整个预训练池配比；也不替代 Day 25 的过滤，位于两者之间。
- coding data 可迁移：把 GitHub、StackExchange、技术文档、合成题、执行轨迹看成不同 domain，先定义稳定、互斥且有 provenance 的 source × language × verifiability domains，用小模型估计 learnable headroom 再分配 SFT / continued-pretrain 预算。
- Infra 可迁移：周期性用小 proxy 重估 mixture，materialize 可复现的 weighted sampler；每域记录 token 量、excess loss、采样权重与下游增益，形成可版本化 mixture recipe；监控 domain starvation、重复采样与跨规模 transfer drift。

<!-- viz:stats: 280M 小模型定配比 | 6.5百分点 准确率提升 | 2.6× 步数节省 -->
<!-- viz:flow: 划分domain → 训reference → 算excess loss → 重采样 -->
<!-- viz:vs: DoReMi配比 | 自动学; 省2.6倍步数 || reference配比 | baseline -->

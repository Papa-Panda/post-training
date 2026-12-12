# Day 24 — D4: Improving LLM Pretraining via Document De-Duplication and Diversification

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-24-2023-semdedup-d4/

- 子脉络：预训练/合成线（语义去重与多样化剪枝）
- 出处：Tirumala et al.，2023，arXiv:2308.12284
- 链接：[https://arxiv.org/abs/2308.12284](https://arxiv.org/abs/2308.12284)

## 为什么读

合成扩量、复杂度演化、少量策展之后，这是数据池进训练前的第一道规模化门禁：先删重复信息，又不能把长尾覆盖一起删掉。D4 把 Day19 Vendi「会量多样性但不会规模化选数」落成可执行的删样本流程，也是 Llama3 等闭源管线里语义去重一笔带过的方法学注脚。

## 大纲

- 核心洞察：不是「去重 + 多样化」字面拼接，而是重复会劫持聚类——原始数据的 k-means 质心被重复模板钉死，任何按簇剪枝剪的都是重复的形状而非主题分布；必须先把重复逐出、重新聚类，再剪密集区。
- 组件出处：SemDeDup 来自 Abbas et al. 2023，SSL Prototypes 的 prototypicality 概念来自 Sorscher et al. 2022 的数据剪枝工作；D4 的贡献是「先去重再重聚类」的串联顺序。
- 表示：文档 embedding 用 OPT-125M 最后一层（现成模型表示可跨数据集直接用，换 CLIP 也几乎不掉点）；球面 k-means（Faiss，单 GPU 可跑），簇数 5 万量级。
- Step 1 SemDeDup：簇内两两余弦相似度 $> 1 - \epsilon$ 判为重复组，每组只留 1 个，默认留离质心最远者（与质心余弦相似度最低）；留远 / 随机 / 留近三策略下游差异可忽略（附录 E.3）。 $\epsilon$ 不手调，由目标保留率 $R_{dedup} = 0.75$ 反推。
- Step 2 re-cluster：在去重后的数据集 $D^{\prime}$ 上重做 k-means 让质心回到主题中心；跳过这步直接在旧簇上剪枝效果显著变差（原文 Figure 7），因为旧质心仍被残余重复牵引。
- Step 3 SSL Prototypes：prototypicality 定义为到新质心的距离 $d(x) = \|e_x - c_k\|$ ，按 $d(x)$ 从小到大剪掉 $1 - R_{proto}$ 的密集区；质心近邻多为语义冗余模板（如固定格式 SEO 文本），剪近邻即剪模板。注意方向与 Sorscher「保留原型最优」相反——D4 要覆盖，不是拟合。
- 总保留率 $R = R_{dedup} \times R_{proto}$ ；实验固定 $R_{dedup} = 0.75$ ，只扫 $R_{proto}$ ；基线数据 CCdedup，消融用 1.3B OPT / 40B tokens，规模验证到 6.7B。
- 对比协议（最值得抄）：固定 token 预算， $R$ 每降一档源数据等比放大（选 1/4 就用 4 倍源数据），比的纯粹是选择质量而非数据量，钉死了数据论文常见的量混杂。
- 结果：6.7B 模型、16 个任务上约 20% 训练效率增益、最高 +2% 下游平均精度；但任务间方差大，某些任务零增益甚至为负。
- 反直觉结果：精选子集多 epoch 重复训练稳定打赢基线，随机子集重复则打输——重复的边际价值 = 分布质量 × 重复次数，「不要重复数据」只在重复的是随机 web sludge 时成立。
- 局限一 embedding 即偏见：语义相似度完全继承 OPT-125M 表示偏见；阈值全局一刀切，不同学科 / 代码域密度不同，误删方向正是高价值长尾变体。
- 局限二「模板 ≠ 低质」无消融：被剪的质心近邻里混有多少高质量规范样本（标准库文档、canonical 解法模板）没有量化，只有定性「多为冗余模板」，是证据链最大的暗角。
- 局限三 Vendi 欠账：全程从不显式优化任何多样性标量，「diversification」只是剪质心近邻的密度启发式，没有精选前后 Vendi 分数对比——借用了多样性修辞，却没用 Day19 的尺子量过自己。
- 局限四先付费后精选：embedding + 两次全量 k-means 是离线一次性成本；池子小于目标选择量约 4 倍时降档协议玩不起来。

## 流程图

```mermaid
flowchart TD
    A[原始语料文档] --> B[OPT-125M 文档 embedding]
    B --> C[球面 k-means 聚类]
    C --> D[簇内余弦相似度判重复组]
    D --> E[每组只留离质心最远者]
    E --> F[去重后重新聚类]
    F --> G[按到新质心距离剪密集区]
    G --> H[精选子集]
    H --> I[固定 token 预算预训练]
    I --> J[16 任务下游评测]
```

## 思考题

1. D4 如何定义并串联 lexical dedup、SemDeDup 和 prototype-based diversification？每一步删除哪类冗余，簇内代表样本按什么数据标准保留？
2. 对比 Day19 Vendi Score 与 Day20 DEITA：D4 的“多样化剪枝”是在优化一个可量化的 diversity 指标，还是依赖表示空间启发式？三者如何组合成“质量门禁 → 去重 → 覆盖审计”的流水线？
3. 迁移到 coding / SFT / RL data 时，embedding 选型、相似度阈值和簇粒度如何避免误删“表面相似但边界条件不同”的样本？该用哪些覆盖与下游评测验证去重没有伤到长尾？

相关讨论（Gemini网页版，2026-11-04）：https://gemini.google.com/app/f5745187d86d47c8

- **(a) 综合 Day24 + Day19**：D4 声称 diversification 却从未报告 Vendi。设计一个 200 GPU-hour 内可跑的验证：固定 $R = 0.25$ ，比较 D4 精选子集 vs 同比例随机子集——用同一 kernel 算双方的 Vendi Score，再各训一个 1B 模型（10B tokens）看下游 delta。若出现"Vendi 更高但下游不涨"，说明了多样性度量与下游之间的什么关系？进一步：你能构造一个 Vendi 极高但训练有害的子集吗？（提示：往池子里掺与任务正交的噪声域。）
- **(b) 综合 Day24 + Day30**：同一套"embedding 近邻"机器，D4 用来删训练集内重复，Day30 用来检 train–eval 泄漏。假设你的语义去重阈值 $\epsilon_{dedup}$ 设得比防污染阈值 $\epsilon_{decon}$ 更激进，会观测到什么后果？——与 HumanEval 语义相近但合法的训练样本被成片删掉，表现为"去污染分数虚高"：防漏指标变好不是因为模型更干净，而是训练分布被掏空了一块。请设计一个对照实验，区分"真干净"与"分布被掏空"。（提示：固定评测集，比较激进/保守两档 $\epsilon_{dedup}$ 下，被删样本中"与 benchmark 近邻" vs "与 benchmark 远但高质量"的比例，以及两档的下游 delta。）

相关讨论（Gemini 网页版，2026-09-24）：https://gemini.google.com/app/b10432c02e770db5

## 问答补充（2026-11-03）

> 来自 `ai data` side chat 用户主动问答（2026-11-02 17:07 PST），归档时精简整理。

**问题（用户）**：看一看 Day 24 D4。

**核心答案**：本篇 **Day24 D4（Document De-Duplication and Diversification，Tirumala et al. / Meta AI，arXiv 2308.12284）**。核心洞察不是「去重 + 多样化」字面拼接，而是**重复会劫持聚类**：原始数据的 k-means 质心被重复模板钉死，所以必须先把重复逐出、重新聚类让质心回到主题中心，再剪新质心周围的密集区。三步走：

1. **SemDeDup**：文档 embedding（OPT-125M 最后一层）→ 球面 k-means → 簇内余弦相似度超过阈值的判为重复组，每组只留 1 个（默认留离质心最远者），保留率 $R_{dedup} = 0.75$ ；
2. **re-cluster**：在去重后的数据上重做 k-means——跳过这步效果显著变差，因为旧质心仍被残余重复牵引；
3. **SSL Prototypes**：按到新质心的距离从小到大剪掉密集区，总保留率 $R = R_{dedup} \times R_{proto}$ 。

结果：6.7B 模型、16 个任务上约 20% 训练效率增益、最高 +2% 下游平均精度。方法论上最值得抄的是对比协议：固定 token 预算， $R$ 每降一档就等比放大源数据，这样比的纯粹是选择质量而不是数据量。

**欠账**：D4 全程从不显式优化任何多样性标量，「diversification」只是剪质心近邻的密度启发式——它借用了 Day19 Vendi Score 的修辞，却没有用那把尺子量过自己。笔记里留的可执行 coding 迁移：把表示换成 code embedding、簇内保留规则改成「留测试覆盖最全者」，并补上 D4 欠的 Vendi 前后对比消融。

**关联**：Day24 D4；对照 Day19 Vendi Score（度量）与 Day30 防污染（同一套 embedding 近邻机器，D4 删训练集内重复，Day30 检 train–eval 泄漏）。

**图谱关系**：Day19（度量）→ Day24（工程流程）→ Day25（端到端瀑布）；回接 Day07 / Day14 的预训练去重管线。

## 问答补充（2026-11-07）

> 来自 `ai data` side chat 用户主动问答（2026-11-07 13:19 PST），归档时精简整理。

**问题（用户）**：semdedup 的主要思路。

**核心答案**：SemDeDup 是 D4 第一步，解决**词面去重抓不住的语义近重复**——比如换个措辞的模板文本、SEO 垃圾、改写过的重复段落。思路很干净：先把文档嵌成向量（D4 用 OPT-125M 最后一层表示；Abbas 等人验证过换 CLIP 也几乎不掉点），做球面 k-means 聚成 5 万量级的大簇；然后在簇内算两两余弦相似度，相似度超过 $1 - \epsilon$ 的就判为一个重复组，每组只留 1 个。

两个关键细节：

- **留谁**：默认留离簇质心余弦相似度最低的那个（离质心最远者）。附录 E.3 的消融说留远 / 随机 / 留近三种策略下游差异可忽略。
- **阈值不手调**： $\epsilon$ 由目标保留率 $R_{dedup}$ 反推（D4 里固定 $R_{dedup} = 0.75$ ），而不是凭感觉定一个数。

**它在 D4 里为什么必须放第一步**：重复会劫持聚类——原始数据的 k-means 质心被重复模板钉死，后面任何「按簇剪枝」剪的都是重复的形状而不是主题的分布。所以要先用 SemDeDup 把重复逐出，再重聚类、再做原型剪枝。

**出处**：SemDeDup 本身是 Abbas et al. 2023 的工作；D4 的贡献是「先去重再重聚类」这个串联顺序。

**关联**：Day24 D4；对照 Day19 Vendi Score（度量）与 Day30 防污染（同一套 embedding 近邻机器）。

## 问答补充（2026-11-07）

**trajectory embedding：repo 里有没有、找哪 4 篇、Prismatic Synthesis / G-Vendi（跨 Day03 / Day04 / Day17–19 / Day24 / Day28–29）**

**问题（用户，13:20 PST）**：我的这个 repo 中有没有对 trajectory or trace 做 embedding 的？

**核心答案**：查过了——没有。trajectory / trace 出现的地方不少，但都不是 embedding：

- **Day 29 SWE-Gym**：trajectory 是数据本身，schema 是 `{issue, repo_snapshot, environment, tests, trajectory, outcome}`，靠单元测试结果筛轨迹，不做向量化。
- **Day 03 TracIn**：这里的 trajectory 是训练轨迹（优化路径），影响力是沿 checkpoint 的梯度点积记账，不是把轨迹嵌成向量。
- **Day 04 LESS**：最接近的一处——它用 execution trace 当梯度靶子，算的是 $\nabla_\theta L(\text{trace})$ 的低维投影（LoRA 梯度特征），嵌的是**梯度**，不是 trace 本身。
- **Day 17 LIMO / Day 18 s1**：trace 指推理链（solution trace），只做质量 / 难度 / 多样性筛选，没向量化。
- **Day 24 D4 SemDeDup**：嵌的是**文档**（OPT-125M 表示）做语义去重，不是轨迹。

结论：如果要找的是「trajectory embedding」这个技术（比如把 agent rollout 嵌成向量做聚类、去重、检索），这 30 篇里没有现成的。

**问题（用户，15:36 PST）**：可以，先找找（trajectory embedding 方向的论文）。

**核心答案**：最对口的 4 篇，按和这条线的贴合度排：

1. **Divergent Paths: Learning an Outcome-Predictive Representation of LLM Agent Trajectories**（Gill et al., 2026-10）：最直接的一篇——把 agent 的 action–observation 序列嵌进共享空间，成功和失败的 rollout 在里面是分得开的（held-out outcome 预测最高 0.95 AUROC）。基于此做了 Precog-RM，一个 few-shot 元学习判别器，接到 GRPO 控制器上能省 47.3% 训练 FLOPs。直接接 Day 28/29 那条 agent 轨迹数据线。https://arxiv.org/abs/2610.19614
2. **RL Squeezes, SFT Expands: A Comparative Study of Reasoning LLMs**（Matsutani & Kojima, 2025-09）：轨迹级聚类——把整条推理轨迹聚类去重后发现，RL 压缩错误轨迹、SFT 扩张正确轨迹；步级再把句子嵌成向量建推理图。接 Day 17/18（LIMO / s1 的推理链筛选）那条线。https://arxiv.org/abs/2509.21128
3. **BREW: Bootstrapping expeRientially-learned Environmental knoWledge**（COLM 2026）：把 agent 轨迹蒸馏成可检索的 recipe 知识库；里面的概念先用 LLM 生成 contextual embedding 再语义聚类去重——轨迹 → 概念 embedding → 去重这条链，和 Day 24 D4 的去重思路是同类操作，只是对象从文档换成了轨迹里提炼的概念。https://arxiv.org/abs/2511.20297
4. **SkillSynth: Toward Scalable Terminal Task Synthesis via Skill Graphs**（2026-04）：终端 agent 的轨迹多样性分析——用 embedding 模型把轨迹里抽出的 scenario/skill 嵌成向量，聚类去重后算 unique 覆盖，直接是「轨迹 embedding + 聚类去重 + 多样性度量」三件套。https://arxiv.org/abs/2604.25727

**后续（未定）**：助手问先精读哪一篇（第 1 篇和 Day 29 SWE-Gym 的轨迹数据最咬合，第 2 篇和 Day 17/18 的推理链最咬合）；用户尚未回复。

**问题（用户，15:37 PST）**：https://proceedings.neurips.cc/paper_files/paper/2025/hash/82a34882f560db982d1257b5af461605-Abstract-Conference.html 这个呢？

**核心答案**：这篇不是 trajectory embedding，但和这条线咬合得比上面 4 篇还深，值得认真看。

**Prismatic Synthesis: Gradient-based Data Diversification Boosts Generalization in LLM Reasoning**（NeurIPS 2025）。核心是两件东西：

- **G-Vendi**：把 Day 19 Vendi Score 的多样性度量从 embedding / 特征空间搬到了**梯度空间**——用模型诱导的 loss 梯度的熵来量多样性。在 300+ 次受控训练 run 上，G-Vendi 和 OOD 泛化性能的 Spearman 相关约 0.9，比 n-gram / embedding 那些启发式多样性指标都强，还能扩展到百万级样本。
- **Prismatic Synthesis**：基于这个度量做合成数据——专门往梯度空间里代表性不足的区域生成新数据。结果是 PrismMath-7B（从 32B 蒸馏、无人工验证）在 7 个难数学基准里 6 个打赢 R1-Distill-Qwen-7B。

为什么和已有线咬合：

- **Day 19 Vendi**：G-Vendi 就是它的直接后继，同一套熵度量、换了个空间。
- **Day 04 LESS**：LESS 用梯度选数据，G-Vendi 用梯度量多样性——「梯度即表示」这个家族的两面。
- **Day 24 D4**：D4 笔记里留的欠账——D4 的 diversification 从没用任何多样性标量量过自己。G-Vendi 正好是补这块的尺子。
- **合成数据线（Day 21–23、27）**：Prismatic Synthesis 是「往梯度空间的空洞里生成」的合成策略，和 Evol-Instruct 那种改指令的思路正交。

一句话结论：要找 trajectory embedding 的话这篇不算；但要补「多样性度量」这条主线的话，这篇是目前最该读的。**后续（未定）**：助手问要不要给它做一篇精读笔记；用户尚未回复。

**关联**：Day 03 TracIn、Day 04 LESS、Day 17 LIMO、Day 18 s1、Day 19 Vendi Score、Day 24 D4 / SemDeDup、Day 28 Open-Reasoner-Zero、Day 29 SWE-Gym；候选精读：Divergent Paths、RL Squeezes / SFT Expands、BREW、SkillSynth、Prismatic Synthesis / G-Vendi。

## 与其他篇的接口

- 接线：Day19 Vendi（度量）→ Day24 D4（工程流程）→ Day25 FineWeb（端到端瀑布）；回接 Day07 Llama3 / Day14 StarCoder2 / Day16 Qwen2.5-Coder 的预训练与 code 清洗线。
- vs Day19 Vendi Score：Vendi 是标尺（kernel 特征值熵 $VS_k(D) = \exp(H(\bar{\lambda}))$ ，有有效样本数 / 重复敏感 / 可分解三公理），D4 是流程；两者组合成「质量门禁 → 去重 → 覆盖审计」，验收时应补 D4 欠的 Vendi 前后对比。
- vs Day25 FineWeb：FineWeb 去重在词面层（MinHash / exact / URL + 启发式瀑布），D4 在嵌入语义层，正交可串联——词面瀑布在前，语义去重 + 覆盖审计在后。
- vs Day20 DEITA（机制同构）：DEITA 的 Repr Filter 在 SFT 池做近邻去重，D4 的 SSL Prototypes 在预训练池剪质心近邻，同一几何直觉、两个规模级。
- 防污染质量门线：与 Day30 防污染是同一套 embedding 近邻机器——D4 删训练集内重复，Day30 检 train–eval 泄漏；两道门的阈值必须联动设计，去重阈值比防污染更激进会把合法近邻样本成片删掉、造成去污染分数虚高（见思考题 b）。
- 迁移到 coding：表示换 code embedding（UnixCoder / CodeSage 类，或 AST 归一化 token embedding），簇内余弦 $> 0.95$ 判同模板组，保留规则改「留测试覆盖最全者」而非留离质心最远； $\epsilon$ 按域分档，被剪样本落盘留档、每月抽 50 条人工复核误伤率；固定 token 预算精选 vs 随机训 1B 小模型验收并报告 Vendi。

<!-- viz:flow: 语义去重 → 原型剪枝 → 预训练 -->
<!-- viz:vs: D4工程化 | 规模化选数 || Vendi Score | 只会量多样性 -->

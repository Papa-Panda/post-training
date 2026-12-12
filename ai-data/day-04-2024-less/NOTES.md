# Day 04 — LESS: Selecting Influential Data for Targeted Instruction Tuning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-04-2024-less/

- 子脉络：选择线
- 出处：Xia et al.，2024，arXiv:2402.04333
- 链接：[https://arxiv.org/abs/2402.04333](https://arxiv.org/abs/2402.04333)

## 为什么读

指令池是能力异构混合物时，如何为定向能力选数据：用几条 few-shot 锚点定义目标，按梯度对齐从 27 万条指令里只选 top 5% 训练，经常比训全量还好，且 7B 选的数据能迁移给 13B / Mistral。它把 TracIn 的记账思想变成主动 selection policy。

## 大纲

- 核心命题：不回答「哪条质量高」「哪条难」「哪条文本像目标」，而回答「哪条数据被训练之后能把模型推向目标 loss 的下降方向」；数据价值是关系属性，由 target 梯度与优化器几何共同定义。5% 打赢全量的本质是把更新预算集中到目标对齐方向、稀释 95% 正交或反向的梯度噪声，是 target-scoped 结论，不是「少即是多」信条。
- 方法总览：随机抽 5% 数据 warmup base 模型；只取 LoRA adapter 梯度并随机投影到 8192 维建 gradient datastore；候选分数是其 Adam 表示与 target 均值表示的 cosine；取 top 5%（约 13k）做 instruction tuning。
- Warmup 是信号存在的前提：base 模型上指令 loss 主要由学 chat 格式与长度主导，所有候选梯度共享巨大的格式方向、cosine 坍缩排不出序；随机 5% warmup 把参数推入「格式已学会、推理成分可分」的 basin，同时产出 Adam 的 m、v 状态。
- Adam-aware 表示：实际训练走 Adam 而非 SGD，候选的诱导更新方向记为 $\Gamma(z)$ ，即一阶矩除以二阶矩平方根；score 衡量优化器真正会走的那一步与目标均值方向的对齐。注意 cosine 是独立的工程取舍，不由 Adam-aware 严格推出（见问答补充 Q4–Q5）。
- 为什么 cosine 不用 dot：梯度 norm 被 token 数与惊讶度主导、与有用性弱相关，dot 会被长序列与高 loss 异常值劫持；cosine 丢 magnitude 换排名鲁棒性，代价是同方向下推多推少无法区分，论文 ablation 证实 cosine 优于 dot。
- LoRA + JL 投影的代价：7B 全参梯度乘 27 万条存不下，LoRA 降到数百万维再投影到 8192 维保内积；藏两个假设——推理能力的「有用方向」能被低秩更新表达，JL 保固定向量对内积而选择用的是均值目标与候选的 cosine，单个候选排名噪声会被投影放大。
- Target 锚点是单均值向量的单簇检索：约 10 条 few-shot 例子的梯度均值只有一个方向，目标需多种异构技能时均值只指向主导技能，次要技能数据得分系统性偏低；LESS 没有 diversity 项，是相对 Vendi、D4、DEITA 的结构性缺口。
- 结果：5% LESS 选的数据训 Llama-2-7B，在 MMLU / BBH / TyDiQA 上常打赢 27 万全量，随机 5%、BM25、RDS 都输；7B 选的数据给 13B / Mistral-7B 用同样赢，选中数据跨模型可迁移。BM25、DSIR、RDS 是论文实验内部的文本相似度对照 baseline，不是阅读路线成员。
- 边界一锚点误设：few-shot 例子须代表目标技能而非格式，锚点全是特定措辞选择题选出来的是同格式不是同技能；coding 只用最终答案做锚点会漏 execution trace 推理（已在问答补充 Q6 回答：trace 做增广 + rejection sampling 做等价类降噪）。
- 边界二单均值坍缩加无去重：top 5% 可能全是与均值最像的近重复模板，论文没有度量选中集合内部冗余度；池中有 10k 条同一模板改写时 LESS 会整块选入，Vendi / D4 则惩罚这种冗余。
- 边界三静态一次性选择：score 在 warmup checkpoint 算一次，训练后某条当时有用的数据可能已被其他选中样本覆盖，diminishing returns 未建模，没有迭代重选机制。
- 边界四 transfer 未探边界：7B 到 13B / Mistral 验证了，弱 proxy 选给大模型用的临界点没测（已在问答补充 Q7 回答：临界点是靶子是否落在 proxy 的 ZPD 内，即 pass@k 大于 0）；难度排名可跨尺度迁移不等于目标条件梯度方向可迁移。
- 证据没证明什么：5% 胜全量只在目标 benchmark 上成立，没测通用能力的定向税，没对比 top-5% 加随机 5% 混合；严格说证明的是「去掉 95% 不伤害目标」，不是「选出的 5% 是最优的 5%」。influence 只在 LoRA 空间度量，迁移到全参 SFT 需重新验证。

## 流程图

```mermaid
flowchart TD
    A[27 万指令池] --> B[随机 5% warmup]
    B --> C[LoRA 梯度加随机投影建 datastore]
    D[few-shot 目标锚点] --> E[target 均值 Adam 表示]
    C --> F[与目标表示算 cosine 分数]
    E --> F
    F --> G[取 top 5%]
    G --> H[定向 instruction tuning]
```

## 思考题

综合 **Day 04 LESS、Day 19 Vendi、Day 24 D4 / SemDeDup、Day 20 DEITA**：LESS 用单一均值目标梯度做 cosine 检索选 top 5%，完全没有多样性项；Vendi 给出多样性的公理化度量（kernel 特征值熵），D4 用"原型式剪枝"在 embedding 空间保证覆盖，DEITA 把选择分解为 complexity × quality × diversity 三因子。

请设计一个"影响力 + 多样性"的联合选择目标：

- 写出数学形式（例如次模目标 $$\max_{|S|=k}\sum_{z\in S}s(z)-\lambda R(S)$$，或 DEITA 式的乘法三因子）。
- 明确 influence 得分与冗余项的记号：前者记为 $$s(z)$$
- 后者记为 $$R(S)$$
- diversity 项应取什么**可计算**形式（覆盖 Vendi 的 kernel 熵与 D4 的原型距离两种思路，说明各自计算代价）。
- 论证 $$\lambda$$ 的选择依据：下式两种极限分别退化成哪种已知的选择策略：

$$\lambda\to 0,\qquad \lambda\to\infty$$

- 构造一个具体反例说明纯 LESS 会选出 13k 条近重复模板而你的目标不会——用"模板簇"的梯度几何解释：为什么同一模板的 $$\Gamma(z)$$ 彼此 cosine 接近（提示：共享的模板 token 主导梯度方向）。
- 最后用 DEITA 三因子回答：LESS 的 influence score 对应 c / q / diversity 中的哪一个？缺的两个在 coding SFT 里分别对应什么可计算的 proxy（各举一个，并说明为什么 IFD 只能算其中之一）？

答案不许只复述 LESS 原文；必须实质用到至少两篇对比论文的机制。

## 问答补充（2026-09-04）

本节收录 2026-09-04 晚侧聊中的用户问答（已按"先问题、再推导、最后几何含义"整理为结构化条目），不改动上方既有内容。

### Q1：BM25 是什么

BM25 是经典的信息检索相关度公式：给定查询 $q$ 与文档池，按相关度排序文档。核心三项——词频（边际递减）、逆文档频率（罕见词权重高）、长度归一化（惩罚堆词长文档）：

$$\text{BM25}(d,q)=\sum_{t\in q}\underbrace{\text{IDF}(t)}_{\text{词重要性}}\cdot\underbrace{\frac{f(t,d)(k_1+1)}{f(t,d)+k_1(1-b+b\frac{|d|}{\text{avgdl}})}}_{\text{词频 + 长度惩罚}}$$

与 LESS 的关系：BM25 看的是**词有没有出现**（纯词面匹配），LESS 看的是**梯度方向是否对齐**（模型驱动）。在 LESS 的实验里，BM25 代表"只看文本相似度"的便宜对照做法。

### Q2：BM25 并不是 30 篇论文家族的一篇（纠错）

用户指出："BM25在我们的论文家族里没有出现啊"。经核对，正确的说法是：**BM25 是 LESS 论文自己实验部分的一个对照 baseline**（与 random、DSIR、RDS 并列），代表"只用词频/文本相似度"的选数方法。论文结论：这种词频选法几乎没比随机好多少，LESS 的梯度对齐方法 consistently 强于它。

修正说明：本轮问答开始时的回答曾把 BM25 表述为"LESS 里经常出现的 baseline"，容易被误读为论文路线中的一篇；现修正为——BM25 是 LESS 论文**实验内部**的对照基线，不是我们 30 篇阅读路线的一篇。

### Q3：LESS 的数学怎么做的

记号：$$z=(x,y),\qquad \mathcal{V}=\text{few-shot 目标样本}$$

设 $$g_z=\nabla_\theta L(z,\theta)$$ 为候选数据 $z$ 的训练梯度，$$g_{\mathcal{V}}=\nabla_\theta L(\mathcal{V},\theta)$$ 为目标验证集的梯度，$$\Delta\theta_z$$ 为模型在 $z$ 上实际走的 optimizer update。

LESS 的问题：**让模型用 $z$ 做一次真实更新之后，目标 loss 下降多少？**

$$L_*(\theta+\Delta\theta_z)-L_*(\theta)\approx g_*^\top\Delta\theta_z$$

关键改动在 $\Delta\theta_z$ 的写法：TracIn / Influence 用 SGD 更新 $\eta g_z$ ，但实际训练用 Adam：

$$\Delta\theta_z=-\eta\,\frac{\hat m_z}{\sqrt{\hat v_z}+\epsilon}$$

其中 $\hat m_z$ 是梯度一阶矩（起平滑作用）， $\hat v_z$ 是二阶矩（按方向缩放）。LESS 定义 **Adam-aware 表示**：

$$\Gamma(z)=\frac{\hat m_z}{\sqrt{\hat v_z}+\epsilon}$$

score 是候选表示与目标均值表示的 cosine：

$$\mathrm{score}(z)=\cos\left(\bar\Gamma_{\mathcal{V}},\ \Gamma(z)\right)$$

其中 $\bar\Gamma_{\mathcal{V}}$ 是 few-shot 目标样本的平均 Adam 表示。

为什么用 cosine 而不是点积：TracIn 的点积 $g_*^\top g_z$ 同时包含方向和大小；LESS 故意丢掉大小只留方向——优点是排名对高梯度噪声样本不敏感，代价是同方向下"推得多 vs 推得少"无法区分。这是**有意的取舍**，不是随意改的。

工程上两层压缩：只取 **LoRA 梯度**（假设推理能力的"有用方向"能被低秩空间表达）；随机投影到 8192 维（Johnson–Lindenstrauss 保证内积大体保住）。注意：JL 保的是**内积**，而 LESS 用的是 **cosine**，投影后必须重归一化——这是"便宜但有噪声"的来源。

为什么必须 warmup：base 模型上所有指令的梯度共享一个巨大的"学 chat 格式"方向，cosine 会坍缩成几乎一样。随机 5% 数据 warmup 把参数推入"格式已学会、推理成分可分"的 basin；同时 warmup 产出 Adam 的 $m/v$ 状态，否则 $\Gamma(z)$ 算不出来。

图谱位置：前驱是 TracIn 的梯度点积思想；改动是把 $\eta g_*^\top g_z$ 换成 $\cos(\bar\Gamma_{\mathcal{V}},\Gamma(z))$ ；缺口是目标只是一个均值向量——异构多技能目标下均值只指向主导技能，且完全没有 diversity 项（呼应上方"第二轮复习"第 2 点：单均值坍缩 + 无去重）。

一句话：**LESS = 用 Adam 视角回答 TracIn 的问题，但丢了 magnitude 和 diversity。**

### Q4："LESS 中实际训练用的是 Adam 从而导出 cosine，没看懂"（追问）

关键澄清："从 Adam 导出 cosine"其实是**两个独立的决定**。

TracIn 用 $\eta\,g_*^\top g_z$ ，等于在假设"模型走的是 SGD 更新"；实际走的是 Adam 更新，正确的即时作用应该是：

$$g_*^\top\Delta\theta_z^{\text{Adam}}=-\eta\,g_*^\top\frac{\hat m_z}{\sqrt{\hat v_z}+\epsilon}$$

1. **用 Adam 表示代替原始梯度**——这是从优化器真实性来的，是 LESS 的核心改进；
2. **用 cosine 代替点积**——这是工程取舍，丢掉梯度大小换排名鲁棒性。

一句话：**Adam 解释了为什么用 $\Gamma(z)$ ，工程鲁棒性解释了为什么用 cosine。**

### Q5："所以并非严格数学，只是一种类比"（确认 + 精确化）

用户总结得到确认。严格说法分两层：

第一层数学上**成立**：把真实训练的 Adam 更新代入 Taylor 展开：

$$L_*(\theta+\Delta\theta_z)-L_*(\theta)\approx -\eta\,g_*^\top\frac{\hat m_z}{\sqrt{\hat v_z}+\epsilon}$$

只要 $\hat m_z,\hat v_z$ 是当时真实的 Adam 状态。

第二层就不严格了。LESS 没有直接用这个点积，而是用 $\cos(\bar\Gamma_{\text{target}},\Gamma(z))$ ；这个改动做了三件事，每件都有代价：

- **丢掉学习率 $\eta$ **：所有样本都乘同一个 $\eta$ ，不影响排名；
- **目标梯度 $g_*$ 换成 $\bar\Gamma_{\text{target}}$ **：目标也套了 Adam 预处理，但真实的 loss 下降用的是原始 $g_*$ ，不是预处理后的；
- **点积换 cosine**：丢掉梯度大小，只留方向。

即：$$g_*^\top\Delta\theta_z\quad\Longrightarrow\quad\cos(\bar\Gamma_{\text{target}},\Gamma(z))$$

中间是一个"去掉大小、只看对齐"的类比跳跃，**不是等价变换**。LESS 的价值在于把 TracIn 的 SGD 近似换成了更接近训练现实的 Adam 视角；但若把它当成严格的反事实数学，就走远了。

**知识图谱关系**：Q3–Q5 共同构成了"LESS 计分规则的完整推导链条"，上接本 NOTES"核心 §2 Data Pipeline（Adam 修正后的 influence）"与"第二轮复习 §1 核心命题"，下接 Day 19 Vendi / Day 24 D4 的"单均值 + 无 diversity"缺口讨论。Q1–Q2 澄清了 BM25 的准确位置：LESS 实验的文本相似度对照基线（与 random、DSIR、RDS 并列），非 30 篇阅读路线成员。

## 问答补充（2026-09-11）

本节收录 2026-09-11 晚侧聊中的用户问答，问题来自上方"疑问 / 下一步"的两个开放问题。不改动上方既有内容。

### Q6：code generation 的 target 靶子怎么写（execution trace + rejection sampling）

用户在初读疑问的基础上进一步提出：code generation 搜索空间更大，few-shot 靶子应该用 rejection sampling。

**（a）execution trace：不是"代替"最终答案，是"增广"——原因在 token 级。**

自回归 LM 的 loss 按 token 分解： $L(z) = -\sum_t \log p_\theta(y_t \mid x, y_{<t})$ ，梯度是各 token 项之和。若靶子只有 (problem → 最终代码)，token 大头是 surface（变量名、缩进、样板代码），于是 $g_{\mathcal{V}} \approx$ surface 方向 + 微弱的 skill 分量；cosine 检索选回"长得像"而非"思路像"（呼应 §4.1 "同格式不是同技能"）。code 的 surface 自由度远大于数学推理，伪相关更严重。

加上 execution trace（推理过程、循环不变量、中间状态，序列化为 token），等于在梯度求和中加入大量"推理 token"项，抬高 skill 分量的占比。记 $g_{\mathcal{V}} = s + n$ ，trace 增大 $\|s\| / \|n\|$ ，cosine 才能量到技能方向。关键不是 trace 的梯度"更对"，而是 trace 改变了梯度中 skill 成分的占比。

两个 caveat：① trace 本身有 surface（英文措辞），且应是因果的推理（导出代码的思考），不是事后解释；② 严格意义的 execution trace（程序状态随时间变化）必须序列化成 token 才能进入 LM loss（如 scratchpad 式"第 3 次循环后 x=5"）。

**（b）rejection sampling："搜索空间更大"的数学形式是等价类上的方差缩减。**

固定一道题 $p$ ，正确程序构成等价类 $\mathcal{C}_p$ 。手写靶子是从中抽一个样本 $c$ ，其梯度混入大量任意选择分量（变量名、for vs while），对技能是纯噪声。Rejection sampling（每题采样 $M$ 个，留 $K$ 个通过 hidden tests 的）再平均：

$$\bar{\Gamma}_p = \frac{1}{K}\sum_{k=1}^K \Gamma(c_k)$$

任意选择分量在样本间近似独立→平均后衰减；被问题强制的结构分量（必须用哈希表计数、必须处理空输入）在所有样本中同向→保留。"搜索空间更大" ⟺ $|\mathcal{C}_p|$ 巨大 ⟺ 单样本是类方向的极噪估计 ⟺ 必须多采样平均。数学题 $|\mathcal{C}_p| \approx 1$ ，few-shot 够用；code 不行——这正是用户直觉的形式化。

三个坑：① 别从 warmup 模型自己采样——自采样+拒绝等于模型的舒适区，靶子指向"已会的东西"，选回"更多已会的数据"，与最近发展区反向；应从更强模型采样（或高温多样化），让靶子指在 frontier 稍外侧（同构于 Day11 LIMO/s1 的蒸馏逻辑）。② 测试只验正确性、不验推理质量——留下的可能是碰巧通过的 brute-force，梯度指向"暴力方向"（同构于 LIMR §4.3 的 outcome-only 盲区）；需加质量过滤（强模型做 judge，或偏好短/地道的实现）。③ 与（a）合流：让 sampler 直接输出 (trace, code) 对，按"code 通过 tests"拒绝采样，得到验证过的 (trace → code) 靶子。

实操配方：每道靶题 → 强模型高温采样 $M$ 个 (trace, code) → 留 $K$ 个通过 tests 的 → 可选质量过滤 → 全部取 $\Gamma$ 平均；技能异构时先聚类、每簇一个均值（单均值坍缩在 code 上更致命，呼应 §6 思考题）。

一句话：trace 解决"梯度里 skill 占比太低"（加信号），rejection sampling 解决"单样本是等价类的噪声估计"（降噪）；二者正交，合用最好。

### Q7：小 proxy transfer 失效的临界点——"够得着"，不是"稳定答对"

用户判断"小 proxy 得足够强，得到正解"；精确化后：准确的线不是"稳定答对"，而是"够得着"，即 $\text{pass@k} > 0$ 。

**失效机制**： $\Gamma(v)$ 的方向取决于正确解 $y$ 与 proxy 分布 $\pi(\cdot \mid x)$ 的相对位置。若 $y$ 在可达分布之外（ $\text{pass@k} \approx 0$ ）， $\nabla \log \pi(y \mid x)$ 指向"变成一个完全不同的模型"，方向被最大尺度的缺陷主导（泛泛的"先学会语法"），而非目标技能；且所有候选的"鸿沟方向"彼此相似 → cosine 在候选间坍缩 → 排名近似噪声。这与 no-warmup 坍缩同构，但 warmup 修不好：那是位置问题（参数还在格式 basin），这是容量问题（弱 proxy 没有"推理 basin"可进）。

**反直觉的一半**：proxy 太强也坏。若在靶子上 $\text{pass@1} \approx 1$ 、loss $\approx 0$ ，梯度趋于 0，Adam 归一化 $\hat{m}/\sqrt{\hat{v}}$ 退化为小量比值，方向被残余的个别难 token 主导 → 噪声。因此 sweet spot 是 $0 < \text{pass@k} < 1$ ：靶子落在 proxy 自己的最近发展区（ZPD）内——ZPD 概念在 Day11 用于数据选择，这里平移到 proxy 选择。

**临界点不是模型大小，是 (proxy, target) 的关系**：靶集 $\mathcal{V}$ 是否落在 proxy 的 ZPD 内。可操作的 pilot test（跑完整 LESS 前先做）：① 可达性门槛：proxy 在靶难度上测 $\text{pass@k}$ （ $k=10$ 或 $k=50$ ）； $\approx 0$ 直接判死刑， $\approx 1$ 则信号太弱。② 排名相关性：在 1–2k 候选子集上分别用小 proxy 与 7B 参考算 LESS 分数，看 Spearman 相关性；显著低则梯度几何对不上，transfer 不可信。

**对 coding 1B 的判断**：取决于靶难度。HumanEval-easy 级（基础函数合成），1B code 模型通常 $\text{pass@k} > 0$ ，错误是技能相关的 → 可能够，应用上述测试验证而非直接否定；LiveCodeBench-hard / 竞赛级 $\text{pass@k} \approx 0$ ，正确解在其可达分布外 → 不够。经验法则（待验证的 heuristic，非定理）：proxy 在靶难度上最好有 20%+ 的 $\text{pass@k}$ ；选 proxy 不是越大越好，是选"刚好够得着靶子"的那个。

**知识图谱关系**：Q6 承接 §4.1"target 锚点误设"与 §6 思考题（单均值 + 无 diversity 缺口），并把 Day11 的 outcome-only 盲区与"蒸馏 frontier 数据"逻辑复用到 target 构造；Q7 把 Day11 的 ZPD 从数据选择平移到 proxy 选择，并给出 transfer 可信度的可操作检验。

## 与其他篇的接口

- 直接前驱 Day 03 TracIn：继承梯度点积记账，做三处改动——SGD 一步点积换 Adam 感知 update representation，全参梯度换 LoRA 加 JL 投影，多 checkpoint 累加换单个 warmup checkpoint 加 few-shot 锚点。TracIn 回答「真实路径上是否推过目标」，LESS 回答「若训一步是否沿 Adam 真实方向推目标」。
- 谱系源头 Day 02 Influence：放弃 endpoint 反事实的曲率重优化，保留一步更新的即时作用，用 Adam 预条件替换 Hessian 曲率修正。
- 平行互补 Day 05 DataInf：同一 LoRA 梯度 substrate 走相反方向——DataInf 的 Fisher 逆扮演曲率角色、是 per-sample 精确归因工具适合扫脏，LESS 的 Adam 预条件扮演优化器角色、是 target-conditioned 批量选择器适合定向选；分工为 DataInf 扫脏、LESS 定向选。
- 便宜替代 Day 12 SuperFiltering：125M 弱模型 IFD 做 target-free 难度筛选，两篇共同验证选择信号跨尺度迁移；工程组合是 cascade，SuperFiltering 粗筛到 20% 再 LESS 精选到 5%。Day 11 LIMR 是 LESS 思想在 RL 轨迹上的版本，Day 17/18 LIMO / s1 走人工策展的另一条少即是多路线，Day 20 DEITA 三因子里 LESS 只贡献 influence 轴。
- 迁移到 coding data：双锚点对冲单均值坍缩（LiveCodeBench 难例含 execution trace 加 repo 级 API 任务，各取 top 2.5% 合并），1B code proxy warmup 建库，选出的 5% 内再跑 SemDeDup 语义去重杀模板冗余；对照 LESS 双锚点 5%、随机 5%、IFD 10%，并记录 MMLU 看定向税。预算不足时先 IFD 粗筛到 20% 再 LESS 精选。
- Infra 视角：gradient datastore 建一次多任务复用，之后每次选择是线性 cosine，适合 flywheel；可扩展到 RLHF 数据筛选。

<!-- viz:stats: 27万 指令池 | 5% 精选训练 -->
<!-- viz:flow: 5%热身 → 梯度相似度 → 取top5% → 定向微调 -->
<!-- viz:vs: LESS梯度选 | 按目标影响选; 5%常胜全量 || BM25/embedding选 | 表面相似; 训了没用 -->

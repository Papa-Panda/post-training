# Day 05 — DataInf: Efficiently Estimating Data Influence in LoRA-tuned LLMs and Diffusion Models

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-05-2024-datainf/

- 子脉络：选择线
- 出处：Kwon et al.，2023，arXiv:2310.00902
- 链接：[https://arxiv.org/abs/2310.00902](https://arxiv.org/abs/2310.00902)

## 为什么读

Influence 是最有原则的数据归因单位，但在 LLM 设定下算不动；DataInf 指出在 LoRA 这个最常见的微调设定下它可以闭式算，把归因从研究仪器变成数据管线的常规步骤。Day 02 定义影响，Day 03 让影响可算，Day 04 让影响可定向选，Day 05 让影响可常规化、可校准。

## 大纲

- 核心命题：LoRA 参数只有几万维，且收敛 adapter 上经验 Fisher 良态可逆、是 Hessian 的合法近似，于是每条训练样本对测试点的影响可闭式算；输出是校准过的有符号分数，扫脏时不仅知道哪条有害，还知道有害多少、删掉值不值。
- 公式：影响近似为 $-g_{test}^\top (S + \lambda I)^{-1} g_j$ ，其中 $S$ 是梯度外积平均的经验 Fisher， $g_j$ 是训练点 LoRA 梯度；只在低秩 LoRA 维度求逆，不用二阶反传，对 diffusion 的 UNet LoRA 梯度同样适用。
- 近似一 Fisher 替代 Hessian：合法性来自收敛点附近负对数似然的信息矩阵等式（期望 Hessian 等于梯度外积期望）；LoRA 不只是省内存技巧，而是让数学成立的前提——全参空间 Hessian 奇异、维度灾难，adapter 空间 Fisher 才满秩良态。
- 近似二重排摊销（工程洞察）：不逐点求逆，先算一次 $v = (S + \lambda I)^{-1} g_{test}$ （一次 Cholesky），之后每条训练点只是一次点积，整个池子就是一次矩阵乘；LiSSA 每 test 点要几百次全量 HVP，DataInf 把迭代变成了摊销，这是快 2–3 个数量级的来源。
- $\lambda$ 的双重身份：既是 Tikhonov 正则（没探索过的方向先验曲率为 $\lambda$ ），也是插值旋钮—— $\lambda$ 趋于 0 是精确但噪声大的 influence， $\lambda$ 趋于无穷退化为 TracIn 式一阶点积，即 TracIn 是 DataInf 在「完全不信任曲率估计」时的特例。选小了分数是噪声，选大了曲率修正被洗掉；自适应选 $\lambda$ 至今没有理论处方，只能在误标检测 AUC 等下游代理指标上调。
- 只看到 adapter 空间：作用在冻结 base 方向上的样本效应不可见，同一份数据换 rank、target module、warmup 分数都会变；influence 是（数据、模型、配方）的三元关系属性，不是数据内在属性。
- Test-point 依赖：每个锚点要重算 $v$ ，实用模式是取 50–100 个验证样本（尤其当前做错的）做锚点平均 influence，与 LESS 的 few-shot 锚点独立收敛到同一设计；区别是 LESS 对锚点取均值再 cosine 保方向，DataInf 逐锚点算校准分数再平均保量级。
- 结果：RoBERTa-large、Llama-2-13B-chat、Stable Diffusion 上，在可算真值的设定下近似误差小于 10%，速度提升 2–3 数量级（约 1 秒一条是摊销口径），mislabel detection AUC 明显高于 TracIn、Representer；论文 ICLR 2024。
- 边界一 Fisher 近似只在收敛点成立：warmup 中途或 early checkpoint 上 Fisher 与 Hessian 差距大，SFT 第 1 个 epoch 扫脏会把高 loss 难例标成有害，而难例恰是困难尾部挖掘要保留的。
- 边界二证据外推：mislabel AUC 是在人工翻转标签的合成脏数据上测的，真实脏数据（错的单元测试、过时 API、能跑但逻辑错的代码、prompt 与解法错位）不是标签翻转分布；「误差小于 10%」是在能算 LiSSA 真值的小设定下量的，13B 上真值算不出来、误差上界未知，引用须加限定。
- 边界三范畴错误：按边际减少验证 loss 排序天然偏向简单、高频、易拟合样本，拿 DataInf 选 top-k 会选出一池简单题；它是扫脏工具不是选择工具，LESS 的难例锚点设计才部分对冲这一点。
- 边界四计算与子空间：大 rank 或 target 模块多时 LoRA 维度可达几十万，闭式优势缩小，小池子反而可能比 TracIn 慢；最终做全参 SFT 时 LoRA 空间排名可能错位，需小规模 ablation 验证。
- 开放问题：LoRA 的 Fisher 近似在 RLHF / GRPO 的 policy gradient 上是否成立、需何种修正，原文未答，留作思考。

## 流程图

```mermaid
flowchart TD
    A[收敛的 LoRA checkpoint] --> B[算每条训练点 LoRA 梯度]
    B --> C[经验 Fisher 加正则]
    D[验证锚点梯度] --> E[一次 Cholesky 求逆得 v]
    C --> E
    E --> F[全池点积得影响分数]
    F --> G[排序扫脏与高影响挖掘]
    G --> H[抽查确认后删除并重训验证]
```

## 思考题

综合 **Day 05 DataInf、Day 04 LESS、Day 03 TracIn**：

DataInf 的分数为 $$I(z_j, z_{test}) = -g_{test}^\top (S + \lambda I)^{-1} g_j$$，在 $$\lambda \to \infty$$ 时退化为 $$-(1/\lambda)\, g_{test}^\top g_j$$（一阶点积，即 TracIn 单 checkpoint 步的形式）；LESS 的分数为 $$\cos(\bar\Gamma_{target}, \Gamma(z))$$，**主动丢掉了 magnitude**。

(a) 从数学上解释：为什么 DataInf **必须保留 magnitude**——即"扫脏"任务为什么不能只用方向？（提示：删一条样本的决策是"值不值"的二值决策，需要把"有害程度"与"重训成本 / 误删好数据的风险"比较；方向只能给序，序不能回答"前 1% 和前 10% 的危害差几个数量级"。再想想：两条同样"方向有害"的样本，一条让验证 loss 涨 0.5，一条涨 0.001，cosine 会怎么排？排出来对"删不删"有指导意义吗？）

(b) 为什么 LESS **必须丢掉 magnitude**——即"定向选 5%"为什么不能用 dot？（提示：梯度 norm 被 token 数和"惊讶度"主导；Day 04 复习第 3 节 (c) 已证实 dot 会被长序列/高 loss 异常值劫持。用 (a) 的框架反过来想：定向选择要回答的是"推哪个方向"，magnitude 在这里是噪声还是信号？）

(c) 构造具体例子，分两个 framing：
- **扫脏 framing**（有害 = 与失败锚点梯度夹角为钝角）：样本 A：800 token 长代码，高 loss，梯度 norm 为 B 的 10 倍，与锚点夹角 100°（轻度有害方向）；样本 B：50 token 短代码，低 loss，与锚点夹角 170°（重度有害方向）。分别用"DataInf 式（含曲率的）dot"和"cosine"给 A、B 的"有害度"排序：谁排第一？哪个排序对"删脏数据"正确，为什么？（注意：删数据的决策依据是**总因果效应** = 方向 × 量级。）
- **定向选 framing**（有用 = 与能力锚点夹角为锐角）：样本 A'：800 token 高 loss，norm 为 B' 的 10 倍，与目标锚点夹角 30°；样本 B'：50 token 低 loss，与锚点夹角 10°。分别用 dot 和 cosine 排序：谁排第一？哪个排序对"选 5% 训推理"正确，为什么？
- 然后回答：**两道任务的最优排序是相反的**——这正是 DataInf（清道夫）与 LESS（星探）分工的数学根源。用一句话概括这个根源。

(d) 论证"影响分数的符号/量级校准"与"排名鲁棒性"不可兼得：前者要求保留 magnitude（从而继承 norm 噪声），后者要求丢掉 magnitude（从而失去校准）。然后设计一个同时需要两者的 pipeline：**先用哪篇的方法做粗筛、用哪篇做精排，阈值/比例怎么定，以及为什么这个顺序不能反**（提示：Day 04 复习第 5 节的 cascade 顺序 + 本轮第 5 节第 4 条的论证）。

答案不许只复述 DataInf 原文；必须实质用到至少两篇对比论文的机制，数学推导要写全。

## 问答补充（2026-09-06）

### Q1: LESS 里的 H 是什么？模型的 Hessian 吗？

**LESS 里根本没有 H。** 定义 $$H = \nabla^2_\theta L_{train}(\hat\theta)$$ 为训练 loss 在最优点的 Hessian（d×d，d 为参数量），它出现在 Day 02 Influence 的 $$S_{IF}(z,z_*) = g_*^\top H^{-1} g_z$$ 里。LESS 的 score 是 $$\cos(\bar\Gamma_{target}, \Gamma(z))$$，其中 $$\Gamma(z) = \hat m_z / (\sqrt{\hat v_z} + \epsilon)$$ 为 Adam 预条件更新表示——**没有任何 H**。LESS 是故意把曲率扔掉的那一支。顺带：Adam 的二阶矩 $$\hat v$$ 可视为**对角曲率近似**（每坐标独立缩放），所以 LESS 保留的是优化器视角的廉价曲率，而非 H 这种带方向耦合的完整曲率。

### Q2: 为什么能用 S（梯度外积矩阵）近似 H？——信息矩阵等式完整推导

设 loss 为负对数似然 $$\ell(\theta; z) = -\log p_\theta(y|x)$$，记 score 函数 $$s(\theta; z) = \nabla_\theta \log p_\theta = -g_z$$。

**推导（对 $$\int p_\theta = 1$$ 求两次导）：**

1. $$\int \nabla_\theta p_\theta\,dy = 0$$，除以 $$p_\theta$$ 得 $$\mathbb{E}_{p_\theta}[s] = 0$$（score 零均值）。
2. 再求导：$$\int \nabla^2_\theta p_\theta\,dy = 0$$。对 $$\nabla_\theta p_\theta = p_\theta \cdot s$$ 用乘积法则：

$$\nabla^2_\theta p_\theta = p_\theta \cdot s s^\top + p_\theta \cdot \nabla^2_\theta \log p_\theta$$

3. 除以 $$p_\theta$$ 取期望：$$\mathbb{E}[s s^\top] + \mathbb{E}[\nabla^2_\theta \log p_\theta] = 0$$。

换成 NLL 语言（$$\nabla^2 \ell = -\nabla^2 \log p$$，$$g_z = -s$$）：

$$\boxed{\mathbb{E}[\nabla^2 \ell(\theta)] = \mathbb{E}[g_z g_z^\top]}$$

即**信息矩阵等式**：NLL 的期望 Hessian = 梯度外积的期望 = Fisher 信息。注意 S 是**外积**（outer product，得 d×d 矩阵），不是内积（标量）。

**从期望到经验，DataInf 偷换了两步：**

- 等式是**模型分布下**的期望，DataInf 用**训练数据平均** $$S = (1/n)\sum_i g_i g_i^\top$$ 代替。这一步要求 $$p_{\hat\theta} \approx p_{data}$$，即**必须在收敛点**——early checkpoint 上模型分布与数据分布差得远，等式两边各说各话（对应第 4 节第 1 条边界）。
- 成立条件清单：① NLL 损失（平方损失无此恒等式；但最小二乘的 Gauss–Newton 近似 $$H \approx J^\top J$$ 是它的非概率版本）；② 收敛点；③ S 满秩——全参空间 rank(S) ≤ n ≪ d 故奇异，**LoRA 小空间是让逆存在的前提**；④ λI 是工程补丁，给"没探索过的方向"一个先验曲率 λ。

**几何解释：** Fisher 是分布空间的度量（θ 动一点，输出分布变化多快），Hessian 是 loss 曲面的曲率。在拟合好的最优点两者重合：loss 弯得厉害的方向正是分布变化快的方向；偏离最优点后分道扬镳。

### Q3: DataInf 的 trick 到底是哪几个？

三块缺一不可：

1. **Fisher 替代**（统计）：$$H \approx S + \lambda I$$，解决"能不能算"——把 LiSSA 几百次 HVP 变成一次 Cholesky。
2. **LoRA**（结构）：解决"算出来对不对"——小空间里 S 满秩良态，逆存在且闭式可算；全参空间下第一步算出来也是垃圾。
3. **重排摊销**（工程）：先算 $$v = (S+\lambda I)^{-1} g_{test}$$ 一次，之后每条样本只是一次点积 $$I(z_j) = -v^\top g_j$$——解决"算得够不够快"，是 nightly 扫 50 万条的计算基础（第 3 节 (e)）。

## 与其他篇的接口

- 直接前驱 Day 02 Influence：最忠实的一支，保留 $H^{-1}$ 用经验 Fisher 近似、算 endpoint 重优化反事实；Day 02 的迭代路线用级数逼近逆矩阵，DataInf 用统计近似代替迭代求解，同一个逆矩阵两种到达方式。
- 平行互补 Day 04 LESS：DataInf 保留曲率放弃优化器、分数有符号有量级、每锚点付一次求逆不可跨目标复用；LESS 放弃曲率保留优化器、只保序不保量、建库后可复用。分工是 DataInf 当清道夫删有害、LESS 当星探选有用，两者不可互换；在 magnitude 上两篇做了相反但各自自洽的选择。
- 对比 Day 03 TracIn：TracIn 靠记忆强度扫异常（self 点积大等于靠死记学会）、不需要验证锚点，DataInf 靠对验证集的负向因果扫错标、必须有锚点，是无监督异常检测与有监督因果归因的区别；数学上 TracIn 是 DataInf 高阻尼极限。
- 后继呼应：Day 11 LIMR / Day 28 ORZ 的困难尾部挖掘可看作 DataInf 式找高影响样本的 RL 版本，只是 RL 里影响靠训后验证集涨没涨度量而非解析计算。
- 迁移到 coding data：取当前 checkpoint 在 HumanEval+ / LiveCodeBench 上做错的 50–100 题做失败锚点、做对的 50 题做成功锚点，算净有害分；先取 top 1% 抽 200 条 judge 加人工确认、删后重训看 delta，小规模验证「删了真涨分」再放大。cascade 顺序先 DataInf 扫脏再 LESS 选 5%，不能反——LESS 的 cosine 对方向对但有害的样本无抵抗力。
- Infra 沉淀：把 influence 分、IFD、complexity 写进数据 registry 同一行做多信号选择基础；LoRA 求逆可用 batched Cholesky，适合 nightly data flywheel 自动清洗。

<!-- viz:stats: 1000倍 提速 | 1秒 单条计算 | 10% 近似误差内 -->
<!-- viz:flow: LoRA梯度 → 闭式近似 → 影响分数 → 扫脏挖掘 -->
<!-- viz:vs: DataInf闭式 | 快1000倍; 误差10%内 || LiSSA/CG迭代 | 慢2-3量级; 真值基准 -->

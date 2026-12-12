# Day 02 — Understanding Black-box Predictions via Influence Functions

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-02-2017-influence-functions/

- 子脉络：选择线
- 出处：Koh et al.，2017，arXiv:1703.04730
- 链接：[https://arxiv.org/abs/1703.04730](https://arxiv.org/abs/1703.04730)

## 为什么读

选择线的源头：不用逐条删数重训，就能估计某条训练数据被加权、删除或微调后对目标 loss 的影响。它把数据质量从静态属性（长度、格式、重复度）改写成带模型和目标分布条件的反事实量，后面 TracIn、LESS、DataInf 都是对它的工程化改造。

## 大纲

- 问题：黑盒模型预测难解释，以往解释围绕「固定模型对输入多敏感」，作者问模型本身从哪里来——能否从训练数据层面解释；逐条删掉重训太贵，需要便宜的闭式近似。
- 核心公式：上调训练点 $z$ 的权重对目标 loss 的影响为 $I_{up,loss}(z,z_t) = -g_t^\top H^{-1} g_z$ ，其中 $g_z$ 、 $g_t$ 是训练点与目标点梯度， $H$ 是平均 Hessian；正值表示上调权重会提高目标 loss（harmful），删除等价于权重变化 $\epsilon = -1/n$ ，删除后目标 loss 变化近似 $-I_{up,loss}/n$ 。
- 关键认识：分数是关系型价值而非全局好/坏标签，同一条数据对目标 A 可能 helpful、对目标 B 可能 harmful；推导是把加权后的最优点对 $\epsilon$ 隐式求导，本质是局部线性反事实，不是精确 leave-one-out。
- 为什么不能只看 loss 或梯度相似度：高训练 loss 让梯度变大，但「不常见方向」也会被 $H^{-1}$ 放大——某方向曲率小、整体数据缺少阻力时影响就大；高 influence 可能是错标，也可能是稀有但关键的长尾。
- 与 TracIn 的数学差别：TracIn 测一步 SGD 更新的即时作用（普通梯度点积），Influence 测改权重并重新优化后的总响应，多出的 $H^{-1}$ 来自其余训练数据通过局部曲率对扰动的抵消或放大；按 Hessian 特征方向分解，TracIn 是各方向分量乘积之和，Influence 还要除以曲率 $\lambda_i$ ，平坦方向被放大、高曲率方向被压低。局部二次损失下 $H^{-1}$ 也可看成一次扰动经未来多步优化传播后的累计效果。
- 怎么算得动：不显式求逆 $H$ ，对一个目标先解 $(H + \lambda I) s_t = g_t$ （共轭梯度只需 Hessian-vector product，或随机 Neumann 递推估计），之后扫描所有训练点只需梯度点积；论文在 55,000 个 MNIST 训练点上用随机估计，非凸 CNN 加 damping $\lambda = 0.01$ 保证可逆。
- 结果一：10 类 MNIST logistic regression 中预测的 leave-one-out loss 变化与真实删点重训贴合；非收敛、非凸 CNN 上相关系数仍为 $R = 0.86$ ；不可微 hinge loss 直接算不准，换 smooth hinge 后 Pearson $R$ 在 $t = 0.001$ 时 0.95、 $t = 0.1$ 时 0.91。
- 结果二：找 helpful / harmful 训练样本比欧氏最近邻准得多（同标签也会 harmful）；Enron spam 人为翻转 10% 标签后，按 self-influence 安排人工检查比按训练 loss 或随机检查更快修复数据、恢复准确率。
- 结果三（攻击）：扰动 1/2/10 张训练图，可分别翻转 57%/77%/几乎全部被单独攻击的正确测试预测——影响高度集中本身是风险信号；input 扰动版还能反向构造投毒样本。
- 边界一局部性失效：删一个小权重点时一阶近似合理，批量删除 5%–20%、改变分布或跨越 basin 后影响不能简单相加。
- 边界二 Hessian 与 checkpoint 敏感：深网非凸、未收敛、负特征值与近零方向多，damping 让求解稳定却会改排名；排名随 $\lambda$ 或随机种子大幅变化时不该据此自动删数。
- 边界三目标集偏置与长尾误伤：分数只相对目标成立，用 HumanEval 当 target 会偏向短函数题、误删对 repo repair、SQL、测试生成有益的数据，被污染的 target 还会主动选出与 benchmark 相似的数据；只按绝对值删 top 1% 会系统性损害覆盖。
- 边界四 LLM loss 混杂：token sum 让长回答梯度天然更大，token mean 可能稀释关键错误，prompt、reasoning、final answer、tests 的 attribution 还可能互相抵消。
- 论文没有证明：全参数 LLM、生成式 coding、LoRA proxy 到大模型迁移、固定 token budget 的数据选择，也没证明单点 influence 能可靠预测成组数据交互；证据支持的是「局部归因近似有诊断价值」，不是「按分数删数据一定提升现代 LLM」。
- 遗产：把鲁棒统计的 influence function 与 infinitesimal jackknife 扩展成「训练数据 → 模型参数 → 单个预测」的可微归因，是现代 data attribution 的起点；金句即「differentiate through the training」。

## 流程图

```mermaid
flowchart TD
    A[训练集] --> B[训得参数]
    B --> C[目标点梯度]
    C --> D[解带 damping 的逆 Hessian 向量积]
    D --> E[与每条训练点梯度做点积得影响分]
    E --> F[排序定位 helpful 与 harmful 样本]
    F --> G[人工与执行复核后处理]
```

## 思考题

综合 **Day 01 StarCoder2、Day 02 Influence Functions、Day 03 TracIn**：一个 coding SFT 池中，某条 Rust bug-fix 样本通过所有规则和执行测试，但对 HumanEval target 的 Influence score 为 harmful，对 repo-repair target 为 helpful；TracIn 又显示它在训练早期 helpful、后期 harmful。你会保留、降权、隔离还是删除它？

请设计决策协议并说明：
- 如何区分 benchmark 偏置、长度效应、曲率/damping 误差与真实负迁移；
- Day 01 的 provenance / coverage 约束如何防止模型分数吞掉 Rust 长尾；
- 用哪些 slice、checkpoint、反事实重训和置信区间证据，才足以推翻“保留这条样本”的默认决定。

## 与其他篇的接口

- 与 Day 01 StarCoder2 级联互补：Day 01 是 model-agnostic gates，便宜可审计、适合全量粗筛，但不知道通过规则的数据是否帮助目标能力；本篇是 model- and target-conditioned attribution，能发现格式正常却损害目标 loss 的数据，但昂贵且依赖模型、checkpoint 与目标集。先用 Day 01 缩池，再用 influence 做定向审计。
- 后继 Day 03 TracIn 去掉 $H^{-1}$ 沿 checkpoint 累积梯度点积，Day 04 LESS 把目标梯度匹配、LoRA 梯度与随机投影变成定向 SFT 选数，Day 05 DataInf 保留曲率思想、用 LoRA/经验 Fisher 近似降低求逆成本。
- 与 Day 03 的关键差别：本篇是终点局部最优附近的反事实（「在当前解附近删点会怎样」），TracIn 是训练路径上的累积贡献（「训练途中这条样本把模型往哪里推过」）。
- 迁移到 coding data：先做 Day 01 粗筛，再建去污染的 200 题分 slice target set（code generation / bug repair / test generation / 长尾语言各 50 题），用 0.5B–1B proxy 固定 adapter 或最后若干层算分，检查排名对 damping 与 seed 的稳定性；只把多 slice 稳定 harmful 的 top 1% 放进 quarantine，指标是 harmful queue 的坏样本 precision / recall。
- 合成数据价值评估：别只看 pass@k，用 influence 对真实评测集打分，平均为负（降低 loss）才留；高 helpful 但彼此冗余的 cluster 只留一个。
- Infra 视角：随机二阶估计本身是 infra 题——大规模 Hessian 逆向量积如何分片、checkpoint、容错。

<!-- viz:flow: 训练集 → 训得参数 → 算影响分 → 定位关键样本 -->

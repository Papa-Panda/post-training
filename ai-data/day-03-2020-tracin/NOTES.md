# Day 03 — Estimating Training Data Influence by Tracing Gradient Descent (TracIn)

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-03-2020-tracin/

- 子脉络：选择线
- 出处：Pruthi et al.，2020，arXiv:2002.08484
- 链接：[https://arxiv.org/abs/2002.08484](https://arxiv.org/abs/2002.08484)

## 为什么读

Influence Functions 要 $H^{-1}$ ，贵、不稳、非凸不成立；TracIn 直接沿训练轨迹记账——每个 checkpoint 的梯度点积累加起来估计影响，是把数据归因做到大模型可用的工程版本，也是 LLM 数据清洗最实用的基线之一。

## 大纲

- 核心命题：不逐点删数重训、不求 Hessian 逆，从已发生的训练轨迹估计「某条训练数据在什么时候、朝哪个方向改变了目标样本的 loss」；衡量的不是静态质量，而是依赖目标样本、模型状态与训练路径的关系量，正为 proponent、负为 opponent。
- 理想定义：只在训练点真正被用于某次更新时记账，记目标 loss 在该步前后的降幅；对全部训练点求和恰好等于目标样本的总 loss 降幅（守恒账本）。
- 一阶展开：SGD 更新下单步 loss 降幅近似 $\eta_t g_{target}^\top g_z$ ，两条梯度同向是 proponent、反向是 opponent；点积混合方向一致性与梯度幅值，不是纯语义相似度——表面不同的样本可训练同一能力，表面相似的样本可因答案冲突而梯度相反。
- TracInCP 近似：只取 $K$ 个 checkpoint 累加点积，把区间内真实访问参数替换为 checkpoint 参数，并假设每区间每样本访问一次、学习率恒定；因此也能给未参加原训练的数据打分，但那时不能再说它「实际造成」了结果，且精确守恒被破坏。
- checkpoint 选择：不是越晚越好，早期 loss 剧烈波动一阶近似差，收敛后梯度太小信息少；高 loss-decrease 区间比等间隔更有信息，不同 checkpoint 暴露不同类别的错标，应覆盖稳定下降阶段。
- Self-influence：目标等于自己时分数是各 checkpoint 梯度平方和，恒非负，本质是沿路径累计的梯度能量；错标样本长期难拟合、梯度大而排名靠前，但罕见正确的长尾、长 sequence、难题、loss 归一化不当也一样靠前——它是人工审计优先级，不是自动删除判决。
- 结果：CIFAR-10 人工把 10% 标签改成模型最高分的错误类后，检查前 20% 数据找回超过 80% 错标，对比方法低于 50%；MNIST 上逐 step 一阶 loss-change 近似与真实 step loss change 的 Pearson 相关 0.978。
- 扩展证据边界：ImageNet 实验只对 ResNet-50 全连接层取梯度，用第 30/60/90 个 checkpoint 并投影到 1,472 维，说明可扩展做案例分析，不是全参数 LLM 级验证；DBPedia、住房与 ImageNet 部分被作者定位为应用展示而非系统评测。
- 实现：训练时保留稳定下降阶段 checkpoints 与学习率，每 checkpoint 算 per-example gradient，点积累积 target-conditioned influence、梯度平方和累积 self-influence；可只取选定层或随机投影存 sketch，多目标查询把各 checkpoint sketch 拼接进近邻索引复用；排名后必须经人工、执行测试、provenance 与 slice coverage 复核。
- 边界一路径依赖：换 seed、数据顺序、学习率、optimizer 或 checkpoint，轨迹与排名都变；高 TracIn 表示在这次路径上同向推动，不保证删/加后重训有同等幅度变化。重复采样、curriculum、动态混合权重、在线 RL 分布都会破坏 TracInCP 近似。
- 边界二 Adam / momentum 不能直接套 SGD 点积：真实更新含一阶矩、二阶矩、weight decay、裁剪与调度， $\eta g_{target}^\top g_{train}$ 解释的只是原始梯度对齐；Day 04 LESS 的 optimizer-aware 设计正补这个缺口。
- 边界三误伤与混杂：高 self-influence 会误伤罕见 Rust unsafe bug、长上下文 repo repair、稀有 API migration 等「难但对」的数据；token-sum loss 让长答案梯度天然更大，prompt、reasoning、final answer、tests 混在一个 loss 中正负贡献会抵消。
- 边界四目标集风险：拿 HumanEval 当唯一 target 偏向短函数生成、可能奖励近重复泄漏，「帮助 benchmark」不等于帮助真实 coding；目标须去污染并按 generation、repair、test、语言长尾分 slice。
- 论文没有证明：TracInCP 是无偏 delete-one estimator、全参数 Transformer/LLM 与 LoRA proxy 到大模型迁移、生成式 token-level attribution，或按分数删数一定提升最终能力。

## 流程图

```mermaid
flowchart TD
    A[训练并保留稳定下降阶段 checkpoints] --> B[各 checkpoint 算候选与目标梯度]
    B --> C[梯度点积乘学习率]
    C --> D[跨 checkpoint 累加得影响分数]
    B --> E[梯度平方和得 self-influence]
    D --> F[按分数排序]
    E --> F
    F --> G[人工 执行与覆盖复核后处理]
```

## 思考题

综合 **Day 02 Influence Functions、Day 03 TracIn、Day 04 LESS**：候选池里一条执行正确的 Rust repo-repair 样本，Influence Functions 在最终 checkpoint 上判断它对 repo-repair target helpful；TracIn 显示它在训练中期强 positive、后期 negative；LESS 因与目标平均梯度 cosine 很高而把它选入 top 5%。与此同时，它的 self-influence 位于 top 0.5%。

请设计一个决策协议，回答保留、降权、分阶段采样还是隔离，并说明：
- 如何用 checkpoint loss-decrease、gradient norm/cosine 分解与 Adam-aware update 区分“后期已学会后的过拟合”与真实负迁移；
- 如何用 Day 02 的局部删点反事实和小规模 leave-one-out 重训校准 Day 03 的路径归因；
- 如何给 LESS 加上 language / repo / task coverage 约束，防止目标平均梯度吞掉 Rust 长尾；
- 哪些跨 seed、跨 target slice、固定 token budget 的证据，才足以把该样本从默认保留改为删除。

## 问答补充（2026-09-04）

本节收录 2026-09-04 晚侧聊中关于 TracIn 的用户问答，不改动上方既有内容。

### Q：TracIn 的数学怎么做

记号： $z=(x,y)$ 为训练样本， $z_{\text{target}}$ 为目标样本， $z_t$ 为第 $t$ 步实际采到的数据。

TracIn 的问题：**在真实的训练路径上，训练样本 $z$ 在哪一步、朝哪个方向改变了目标 loss？**它不问"删掉它会怎样"（那是 Influence 的问题），也不问"文本有多像"（那是 BM25 的问题），而是问训练中**实际发生过什么**。

**理想版本：loss 降幅的逐点分解**

$$\mathrm{TracIn}_{\text{ideal}}(z,z_{\text{target}})=\sum_{t:\,z_t=z}\left[L(z_{\text{target}},\theta_t)-L(z_{\text{target}},\theta_{t+1})\right]$$

这是一个完美守恒账本：对所有训练样本求和，恰好等于目标样本从训练开始到结束的**总 loss 降幅**。

**关键一步：SGD 一阶展开把 loss 降幅写成梯度点积**

$$\theta_{t+1}=\theta_t-\eta_t g(z_t,\theta_t)\quad\Longrightarrow\quad S_{\text{TracIn}}(z,z_{\text{target}})\approx\sum_{t:\,z_t=z}\eta_t\,g_{\text{target}}(\theta_t)^\top g(z_t,\theta_t)$$

点积含义：同向 → 帮目标 loss 下降（proponent）；反向 → 让目标 loss 上升（opponent）。

**现实版本：TracInCP 的两个近似**

$$S_{\text{TracInCP}}(z,z_{\text{target}})=\sum_{k=1}^{K}\eta_k\,g_{\text{target}}(\theta_{t_k})^\top g(z,\theta_{t_k})$$

近似 1：区间内样本真正被访问时的参数，用 checkpoint 参数替代；近似 2：假设每个区间每条数据被访问一次、学习率恒定。checkpoints 不是越晚越好：早期 loss 震荡大一阶近似差，完全收敛后梯度太小没信息；最好选在 **loss 稳定快速下降的阶段**。

**Self-influence 的几何含义**：令目标等于自己：

$$S_{\text{TracInCP}}(z,z)=\sum_k\eta_k\|g(z,\theta_{t_k})\|_2^2\ge 0$$

永远非负，本质是**沿训练路径累计的梯度能量**。错标数据常因长期难拟合而梯度大，排名靠前；但正确的长尾/长 sequence/难题也一样——它是**人工审计优先级**，不是自动删除的判决。

**与 Influence 的数学关系**（呼应本 NOTES"数学补充"第 3 节）：把 $g_*,g_z$ 在 Hessian 特征方向上的分量记为 $a_i,b_i$ 、曲率为 $\lambda_i$ ，则

$$S_{\text{IF}}=\sum_i\frac{a_i b_i}{\lambda_i},\qquad S_{\text{TracIn}}\propto\sum_i a_i b_i$$

TracIn 对所有方向做普通点积；Influence 用 $1/\lambda_i$ 做曲率校正。Influence 是**一次扰动经未来优化传播后的总效果**，TracIn 是**真实训练路径上的即时记账**（真实 trajectory 隐式经历曲率动力学，但有限 checkpoint 的 TracInCP 不等于显式精确的 $H^{-1}$ ）。

一句话：**TracIn 是 loss 降幅的训练路径分解；Influence 是删点权重变化的重新优化响应。**

## 与其他篇的接口

- 与 Day 02 直接对比：十个近重复样本删其一的局部反事实很小，Influence 会认为单个副本不重要，但每个副本都在 SGD 中多次同向推动，TracIn 会记录下来；反过来 TracIn 排名随训练顺序、checkpoint 与 optimizer 变，Influence 在给定终点与 damping 下更接近「删掉这一点」。
- 后继 Day 04 LESS 继承「目标梯度与候选梯度对齐」骨架，目的从解释既有训练转为为目标任务主动选 SFT 数据，加 warmup、LoRA 梯度、Adam-aware 更新与随机投影，是 selection policy 而非忠实重放轨迹。
- 与 Day 05 DataInf 互补而非新旧替代：TracIn 强调 path contribution，DataInf 保留曲率校正、强调 endpoint counterfactual。
- 迁移到 coding data：50k 候选池先做 Day 01 硬门与去污染分 slice 目标集，用 0.5B–1B proxy 或 LoRA 取 4–8 个 checkpoint、梯度随机投影到 1,024–8,192 维，同时算 self 与各 slice 分数并另存 norm/cosine；只 quarantine「高 self + 多 slice 稳定负向」交集，固定 token budget 验证跨 seed 收益且长尾不退化后才升级为自动 gate。
- 合成数据价值评估：对 LiveCodeBench 难例算 TracIn，平均为正才留，比「过得了单元测试就留」更贴近真实 eval；helpful 但梯度余弦彼此很高的样本只留一个做冗余 prune。
- Infra 视角：不用二阶、天然 DDP-friendly，checkpoint 存量随 $K$ 线性增长，只存 LoRA 分支梯度可把成本压到约百分之一；也可扩展到 RLHF 偏好数据对 reward model 难例打分。

<!-- viz:stats: 20% 数据抽查 | 80% 错标签找回 | 10% 清洗不掉点 -->
<!-- viz:flow: 各ckpt梯度 → 点积累加 → 影响分数 → 排序扫脏 -->

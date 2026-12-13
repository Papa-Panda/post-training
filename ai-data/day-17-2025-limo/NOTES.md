# Day 17 — LIMO: Less is More for Reasoning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-17-2025-limo/

- 子脉络：选择线（SFT 极点）
- 出处：Ye et al.，2025，arXiv:2502.03387
- 链接：[https://arxiv.org/abs/2502.03387](https://arxiv.org/abs/2502.03387)

## 为什么读

业界默认复杂推理需 100k+ SFT、且 SFT 只会记忆。LIMO 用 817 条精挑样本反证：预训练已编码知识时，极少但精的认知模板即可唤醒复杂推理，SFT 也能泛化。它是选择线的 SFT 极点，与 LIMR 的 RL 极点互为镜像。

## 大纲

- 核心命题：SFT 数据的作用从知识载体降维成认知过程模板；LIMO 假说两因子——预训练知识完备性（门槛）× 模板有效性（杠杆），是条件命题不是普适命题。
- 基座（复核修正）：Qwen2.5-32B-Instruct，不是 Qwen2-32B-Instruct；纯 SFT、无 RL。
- 候选池（复核修正）：初始池是 tens of millions of problems（NuminaMath-CoT、AIME 历史题、MATH 等多源），不是 100k；100k 是对比基线 NuminaMath-100k 的规模。
- 选择标准一 Complexity：Qwen2.5-Math-7B-Instruct 先粗筛，再用 R1 / R1-Distill-Qwen-32B 等强模型多采样、成功率低于阈值才保留，即 $d(x) = 1 - \mathrm{pass@k}(x; \theta_{\mathrm{strong}})$ 留最高档；论文未披露具体采样数阈值。
- 选择标准二 Knowledge diversity：领域/技能均衡的战略配额采样，先定代数/几何/组合/数论配额再填最难的题，不是训后去重。
- 选择标准三 Deviation from training distribution：选偏离模型训练分布的问题，逼模型用推理而非回忆；是把去重从训练集内部不重复升级为别和预训练分布重复。
- 链质量要求：chain 需 detailed、logically coherent、验证中间结论；论文没有 problem→plan→reason→verify 四段硬性格式，四段是转述。
- 结果口径（复核修正）：v1 为 AIME 57.1% / MATH 94.8%，v3 为 63.3% / 95.6%；OOD 10 基准绝对提升 40.5%（v1）→ 45.8%（v3），是版本差不是两个实验。
- 链质量实验（RQ1）：同一题最高质 L5 vs 最低质 L1 chain，AIME24 差 15pp、MATH500 差 12pp——选链是独立于选题的一维杠杆。
- 机制「毒即是少」：NuminaMath-100k 训练后 32.3% vs 基座 49.9%，100k 把模型训退化；OpenThoughts-114k 58.3% vs LIMO 平均 78.1%。低质 chain 的错误步骤是有毒示范，SFT dense 信号会把错误过程压进分布。
- OOD 不均匀：AMC23 +51.4、CHMath +64.2，但 Minerva 44.9 vs 47.1（-2.2）、GPQA 66.7 vs 73.3（-6.6），科学知识类反而降，是选难等于选窄的分布偏置收据。
- 局限一：预训练完备性不可观测、无阈值，817 在 32B 有效、换 7B 需多少未做消融，假说在前提不满足时静默失效。
- 局限二：817 便宜是样本数便宜不是成本便宜，chain 来源、L5/L1 打分、强模型多采样算力账论文未拆。
- 局限三：去 leak 只有 n-gram surface 级，池中含 AIME 历史题加 MATH，63.3% 里模板迁移与见过同构题不可分。
- 局限四：817 全是数学，答案唯一、chain 对错可判；code 上难度定义必须先过执行门禁，否则失败可能只是环境没配好，迁移未证。

## 流程图

```mermaid
flowchart TD
    A[tens of millions 多源候选池] --> B[7B baseline 难度粗筛]
    B --> C[强模型多采样成功率过滤]
    C --> D[领域与复杂度均衡配额采样]
    D --> E[偏离训练分布与链质量筛选]
    E --> F[817 条认知模板]
    F --> G[Qwen2.5-32B-Instruct 纯 SFT]
    G --> H[AIME 与 MATH 及 OOD 评测]
```

## 思考题

1. 综合 **Day17（LIMO）、Day18（s1）、Day04（LESS）**：

   (a) **"模板 vs 长度"的归因实验**。LIMO 817（短链，~3k tokens）AIME 57.1%（v1）；s1 1k（长链，平均 9k tokens）AIME 50% → 56.7%（+budget forcing）。到底是"选得准"还是"想得长"？设计 2×2 消融：固定同一题集，{短链, 长链} × {LIMO 式难度精选, s1 式三滤精选}，训同基座（Qwen2.5-32B-Instruct）比 AIME/MATH delta。可证伪判据：若"长链"主效应显著而"精选方式"不显著 → s1 的 9k 链长才是真杠杆，LIMO 的难度级联可被"堆长度"替代（TTS 即数据）；若反之 → 认知模板的选择标准才是本质，长度只是 s1 的混杂。追问：budget forcing 的 +6.7% 和"精选"的增益是否可加？若不可加，说明两者在抢同一个自由度——"把推理做对"只有一种方式。

   (b) **"启发式 vs 梯度"的 head-to-head**。同一候选池，三臂各选 817：A = LIMO 难度 × 多样启发式；B = Day04 LESS 式目标梯度相似（以 AIME/MATH 为目标任务， $\cos(\Gamma(z), \bar{\Gamma}_{tgt})$ ）；C = 随机 817。同基座训练比 delta。判据：若 A > B → 推理任务上"强模型失败率"是比"梯度相似"更便宜有效的代理（呼应 9/9 Q&A 情形三：梯度代理的参照系在弱/错切空间里整体跑偏）；若 B > A → LIMO 的启发式仍有算法化空间，LESS 值得在 reasoning 上重做。关键控制：LESS 的目标梯度**来自哪个模型**？若用 7B 算梯度、选给 32B 训，是否复现"错误切空间"跑偏——这正是 9/9 情形三的实验版，顺手把那个思想实验落地了。
2. 没看懂的 / 想深挖的 1 个问题：LIMO 假说二因子中“预训练知识完备性”阈值到底是多少？32B Qwen-Instruct 已够，7B 是否可复现？若换成 7B Llama3.1，817 是否仍有效，还是需要 3k？这对 coding 7B 冷启动的可迁移性至关重要

思考题答案（Gemini 网页版，2026-09-17）：https://gemini.google.com/app/ad3a87f1e79a51af

## 与其他篇的接口

- vs Day23 LIMA：同 1k 尺度纯 SFT，但选择器哲学对立——LIMA 信人的品味选输入好，LIMO 信模型失败率选模型做不出来；共享软肋是预训练完备性都没度量。
- 镜像 Day11 LIMR：同门同 Less-Is-More，LIMR 先全量 RL 再提纯 1,389，LIMO 先离线提纯 817 再 SFT；代理信号便宜、真实 rollout 可信，是成本与可信的 trade-off。
- 双子 Day18 s1：同 1k、同结论、不同池不同机构的独立复现；s1 另把 test-time scaling 变成第二缩放轴。
- vs Day04 LESS / Day12 SuperFiltering：从梯度/IFD 代理退回可解释启发式——算法代理不可靠时，诚实的启发式胜过精致的伪算法。
- vs Day15 R1：反驳 SFT 等于记忆的刻板印象，精心策展的 SFT 也能泛化；与 R1 冷启动互补，两阶段都可极少样本。
- 可迁移 coding：大池组池加 cheap-to-expensive 难度级联、三标准转译（失败率/域配额/基座 perplexity 高优先）、trace 质量门加 sandbox 执行验证，再复刻 RQ1 看选链差距在 code 上是否成立。

<!-- viz:stats: 817条 精选 | 95.6% MATH | 63.3% AIME -->
<!-- viz:flow: 难度筛 → 模板完整性 → 817精挑 → SFT唤醒 -->
<!-- viz:bars: LIMO 63.3% | 10万+SFT 6.5% -->
<!-- viz:vs: 认知模板 | 817条唤醒推理 || 10万+样本训 | 被打赢 -->

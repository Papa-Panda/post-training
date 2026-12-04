# Midtrain Day 01 — Finetuning with Sampling: SFT Learns Better Than You Think

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-01-2026-finetuning-with-sampling/

## 元信息
- Title: Finetuning with Sampling: SFT Learns Better Than You Think
- Authors / Org: Aayush Karan, Sitan Chen, Yilun Du / Harvard University
- Link / arXiv: https://arxiv.org/abs/2610.02140
- Date of publication: 2026-10-01
- Tags: [midtrain, sft, projection-sampling, mcmc, off-policy, on-policy, data-shaping, math, chemistry]

## 一句话总结
SFT 不如 RL 不是目标函数的问题，是数据离策略太远：用 Metropolis-Hastings 把专家轨迹一步步投影到 base 模型分布上（内容不变、形式变得像 base 自己写的），再做普通 SFT，就能在新任务上打平甚至超过 GRPO 和 on-policy 自蒸馏，同时忘得更少。

<!-- viz:stats: MATH500 58.2% | GRPO 31.3% | 先验能力仅 -1.1% -->
<!-- viz:flow: 专家轨迹 → MCMC 投影 → 更像 base 的轨迹 → SFT -->
<!-- viz:bars: Sampling SFT 58.2% | GRPO 31.3% -->
<!-- viz:vs: 投影采样 | 改写即验证，接受率守门 || 普通改写 | 只换措辞，不验对错 -->

## 和之前工作的关系

> 知识图谱位置：midtrain / 数据塑形 / SFT 复兴分支的开篇。接 ai-data 的 SFT vs RL 线，同时是 synthetic-data 八步管线里“改写”这一步的第一个有原则的算子。

- 接了哪条线：
  - SFT vs RL 线：DeepSeek-R1（ai-data Day15）说 SFT 记忆、RL 泛化；LIMO（Day17）说精心挑的 SFT 也能泛化；本篇是第三条路——不改目标、不挑样本，改数据分布本身。
  - 采样线：同组 2025 年 power sampling（Karan and Du）——那篇在推理时用 MCMC 把分布变尖，本篇把同一套 MCMC 搬到训练前，把数据投影到 base 分布上。一次成本，推理零成本。两篇别混。
  - 选数据线：SuperFiltering（Day12，弱模型算 IFD 挑样本）、LIMR（Day11，RL 轨迹对齐选难例）都是“选”；本篇是“改”——不丢样本，把每条都改得更可学。
- 补了哪个短板：
  - phi-1（Day06）说教科书质量的数据让小模型赢大模型；本篇补了另一半：即使数据质量已经很高（GPT-5 专家轨迹），形式上离 base 太远仍然学不好。质量和可学性是两个轴。
  - UFT / OPSD 把专家信息塞进 RL 或自蒸馏，都要改学习目标；本篇证明只动数据不动目标也能达到同样效果，SFT 本体不用动。
- 替代/分叉/改进：
  - 对“改写”这个动作是收敛与提纯：普通改写只换措辞，投影采样给改写立了一个可验证的目标——与 base 的 KL 最小。
  - 对 rejection sampling 是替代：base 太弱采不出正确答案时，rejection sampling 直接失效；MCMC 从专家轨迹出发一步步走过去，不需要 base 自己先会。

## 为什么今天读它

- 直接回答 Jun 2026-12-03 的问题：这篇嵌进八步合成数据管线的哪一步？答案在“可迁移”一节：改写步是主位，验证步是副产品。
- midtrain 系列的开篇立论：mid-training 的核心操作不是堆数据，是把数据塑造成目标模型可学的形状。sampling 本身就是一个 shaping 算子。

## 核心

### 1. 问题从哪来：SFT 的病根是 off-policy

先摆共识与反共识：RL 泛化好、忘得少；SFT 记忆、灾难性遗忘。Chen / Shenfeld 2025 的归因是差别在 on-policy 还是 off-policy——RL 的更新被模型自己的采样拴住，离起点不远；SFT 吃专家数据，梯度大且不稳定（Xiong 2025），遗忘程度与微调后模型离 base 的 KL 正相关（Shenfeld 2025）。

但纯 on-policy 也有死穴：模型自己采样不出正确答案的难题，奖励方差为零，等于没有学习信号（Qu 2026：RL 会直接丢掉一大批难题样本）。引入新能力时模型本来就不会，on-policy 恰恰在最需要的地方失效。

所以问题变成：能不能既吃专家数据的特权信息，又保持 on-policy 的学习动态？前人做法是改目标（重要性加权 Wu 2025、加 KL 项 Zhu 2025、把专家信息塞进 GRPO rollout 即 UFT、on-policy 自蒸馏 OPSD）。本篇不改目标，改数据。

### 2. 第一性原理：目标分布就是信息投影

记号先定死。base 模型分布记为 $p$ ，专家轨迹数据集记为 $\mathcal{D} = \{(\mathbf{q}_i, \mathbf{x}_i)\}$ 。每条专家轨迹定义一个等价类 $\mathcal{C}$ ——所有与这条专家轨迹“信息等价”的轨迹。数学上指“用了专家信息且最终答案正确”的轨迹；事实学习上指“包含同样事实内容”的轨迹（由自动 grader 判定）。

SFT 的目标是对专家策略 $q$ 求交叉熵：

$$\mathcal{L}_{\text{SFT}} = \mathbb{E}_{(\mathbf{q}, \mathbf{x}) \sim \mathcal{D}}[-\log p(\mathbf{x} \mid \mathbf{q})]$$

$q$ 可以任意离谱，所以这个目标可以任意 off-policy。

想要的目标分布：在 $\mathcal{C}$ 里离 $p$ 最近的那个分布，即信息投影：

$$p_{\mathcal{C}} := \arg\min_{\pi \in \mathcal{P}_{\mathcal{C}}} \mathrm{KL}(\pi \parallel p)$$

命题 1 的结论干净得可以手算：最优解就是把 $p$ 限制在 $\mathcal{C}$ 上再归一化， $p_{\mathcal{C}}(\mathbf{x}) = p(\mathbf{x}) \cdot \mathbf{1}(\mathbf{x} \in \mathcal{C}) / Z$ ，其中 $Z = \sum_{\mathbf{x}' \in \mathcal{C}} p(\mathbf{x}')$ 。

证明的关键一步：对任何 $\pi \in \mathcal{P}_{\mathcal{C}}$ ，有

$$\mathrm{KL}(\pi \parallel p) = \mathrm{KL}(\pi \parallel p_{\mathcal{C}}) - \log Z$$

$Z$ 与 $\pi$ 无关，所以最小化前者等于最小化后者，在 $\pi = p_{\mathcal{C}}$ 处取零。

直觉： $p_{\mathcal{C}}$ 是“base 模型在必须说对的前提下最愿意说的话”。rejection sampling（直接从 $p$ 里采样直到落进 $\mathcal{C}$ ）就是它的朴素实现，但 base 太弱时几乎采不到——这正是需要 MCMC 的区域。

### 3. 算法：Metropolis-Hastings，一步步走过去

从专家轨迹 $\mathbf{x}^0$ 出发，用一个“信息保持”的 proposal $\kappa_{\mathcal{C}}$ 提候选 $\mathbf{x}$ ，按接受率决定接受或拒绝：

$$A(\mathbf{x}, \mathbf{x}^i) = \min\left\{1, \frac{p(\mathbf{x}) \cdot \kappa_{\mathcal{C}}(\mathbf{x}^i \mid \mathbf{x})}{p(\mathbf{x}^i) \cdot \kappa_{\mathcal{C}}(\mathbf{x} \mid \mathbf{x}^i)}\right\}$$

命题 2：带信息保持 proposal、对 $p$ 做 MH，等价于对 $p_{\mathcal{C}}$ 做 MH。信息约束被吸收进了 proposal，MH 的目标分布可以直接写成 $p$ 。

命题 3 是本篇最硬的保证。记 $\pi_k$ 为 $k$ 步 MCMC 后的候选分布，则：

$$\mathrm{KL}(\pi_{k+1} \parallel p) \leq \mathrm{KL}(\pi_k \parallel p)$$

证明靠数据加工不等式：MH 转移核 $\Psi$ 以 $p_{\mathcal{C}}$ 为平稳分布， $\mathrm{KL}(\Psi(\pi_k) \parallel \Psi(p_{\mathcal{C}})) \leq \mathrm{KL}(\pi_k \parallel p_{\mathcal{C}})$ ，再用上一步的分解把 $p_{\mathcal{C}}$ 换回 $p$ （差一个常数 $\log Z$ ）。每一步都保证更靠近 base，绝不走偏。

实现（Algorithm 1，projection sampling）：直接对整条轨迹做 MH 太贵（要反复生成全长序列、混合慢），改成分块。块大小 $B = 32$ ，按 kB 递增的截断分布逐段采样，每段用 MH 跑 $N_{\mathrm{MCMC}} = 10$ 步，上一段的结果当下一段的初值。proposal 的做法是把“当前轨迹截断到随机位置 $t$ + 专家轨迹 $\tau$ ”一起放进 prompt，让 base 模型 in-context 续写——利用预训练模型的指令跟随能力来保证候选留在 $\mathcal{C}$ 里。

成本：一条轨迹的期望 token 花费约为：

$$\mathbb{E}_{\text{cost}} \approx |\mathcal{D}| \cdot \frac{N_{\text{MCMC}} T^2}{4B}$$

其中 $T = 1856$ 。增大 $B$ 能省钱，但分辨率下降、近似误差变大。关键：这是一次性成本，只发生在训练前，推理零成本（与 power sampling 不同）。

### 4. 实验：三组任务，两个轴

任务与基线：化学（SciKnowEval L-3，2400 题，专家轨迹由 GPT-5 生成，Qwen2.5-7B-Instruct / OLMo-3-7B-Instruct，基线 34.3% / 32.8%）；数学（MATH 最难 Level 3–5，9254 题，Qwen2.5-3B，基线 31.5%）；医学（HuatuoGPT-o1 SFT 集 19704 问，GPT-5-mini 当 grader，Qwen2.5-7B-Instruct，基线 35.3%）。每组同时测新任务泛化和先验能力保留。

化学（Qwen2.5-7B-Instruct）：Sampling SFT 0.660，SFT 0.618，Rewrite SFT（只改写不做 MCMC，即 $k = 0$ ）0.613，OPSD 0.618。先验能力平均：base 0.597，SFT 0.520，Sampling 0.586——只掉 1.1%，忘得最少，连 OPSD 都不如它。

数学（Qwen2.5-3B）：MATH(3,4,5) 上 Sampling 0.495，GRPO 0.457，UFT 0.470，SFT 反而从基线 0.315 跌到 0.243；MATH500 上 Sampling 0.582，GRPO 0.313，基线 0.245，SFT 0.168；数学平均 Sampling 0.534 vs GRPO 0.457；先接 Sampling SFT 再做 RL（Sampling SFT + RL）0.567，全场最强。

医学（Qwen2.5-7B-Instruct）：新任务 Sampling 0.458，约等于 OPSD 0.466，高于 SFT 0.448；先验能力平均 base 0.597，SFT 0.353（掉了 24.4 个点），Sampling 0.516——把 SFT 造成的遗忘追回了 16.3 个点。

两点注意：(a) $k = 0$ 的纯改写明显弱于完整 MCMC，说明起作用的不只是“换个说法”，而是多步接受-拒绝把分布推过去的过程；(b) 投影是 base 专属的：拿给 OLMo 投影好的数据去训 Qwen，严重劣于所有基线——数据一旦按某个 base 投影，就绑死在这个 base 上。

### 5. 不只是变尖：pass@k 的论证

怀疑：把数据往 base 分布上拉，会不会只是让模型更确信自己本来就会的东西（sharpening），而没有学到新能力？

回答：OLMo-3-7B-Instruct 化学任务上，Sampling SFT 的 pass@k 曲线在所有 $k$ 下都严格高于 base 和 OPSD；有些评测题 base 的 pass 率是 0，训完后达到 67.2% / 53.1%。如果只是变尖， $k$ 增大时曲线应该收敛回 base——没有收敛，说明能力本身变强了。

采样算力的 scaling： $k \in [0, 2, 4, 6, 8, 10]$ ，MCMC 步数越多，数据与 base 的 KL 越小，训完准确率越高。采样步数是一个新的算力轴：花更多采样算力，换更 on-policy 的数据。

## 可迁移：嵌进八步管线的哪一步

- 主位是改写步：projection sampling 本质上是一个有原则的改写算子——输入专家轨迹，输出“内容等价、但像目标模型自己写出来的”轨迹。它回答了改写步“改成什么样才算好”：改到与 base 的 KL 最小，而不是改到读起来顺。
- 副产品是验证步：MH 的接受率本身就是一道验证门。候选只有同时满足“仍在 $\mathcal{C}$ 里”（答案对 / 事实一致）和“base 更愿意说”才会被接受。所以改写和验证可以融合成一个算子，不用先改写再另起一套验证——这正是管线里改写与验证分开的痛点的一个解法。
- 落到数学语料管线，三个具体做法：
  1. $\mathcal{C}$ 的定义直接复用已有的五类 QA：数学上 $\mathcal{C}$ = “用了专家证明信息且最终答案正确”（SymPy + 数值代入验），事实性内容用模型互查 + Lean 验。等价类的判定器越强，投影越可信；判定器弱，投影会把错误也“投影”进来。
  2. proposal 用目标 base 模型 in-context 续写（截断 + 原文 $\tau$ ），不需要另训一个改写模型；但注意投影绑死 base——换 base 要重跑改写，不能一份数据多处复用。
  3. 成本公式里的 $T^2$ 是长文本的坑：教科书段落比 MATH 轨迹长得多， $B$ 要往上调，或者先切段再投影；MCMC 步数 $k$ 是可调的算力旋钮，先在小样本上画 KL–准确率曲线（论文图 5 的做法），再定全量。
- 一个提醒：这篇的实验全是 SFT 规模（3B / 7B，千级样本），mid-training 是更大规模、更长文本， $T^2 / (4B)$ 的成本在全量语料上要先算账再上。

## 疑问 / 下一步

- $\mathcal{C}$ 在教科书改写里到底是什么？“同一道题”够不够，还是要“同一证明结构”？这决定了投影会不会把证明链条改散。
- 如果目标 base 模型本身很弱（比如 mid-training 起点是 base 而非 instruct），in-context proposal 能不能生成留在 $\mathcal{C}$ 里的候选？论文用的 Qwen2.5-Instruct 本身指令跟随很强，换成弱 base 可能需要先 SFT 一个 proposal 模型。

## 原文金句 (1-2句)

> "Rather than modifying the learning objective to accommodate this data, we instead tailor the data distribution to better suit the learner."

> "Sampling as a model-native operator that shapes data for learnability."

## 思考题（3 问）

1. 如果把 projection sampling 放进八步管线，改写步的输出验收标准应该是什么：KL 降了多少，还是下游 SFT 的准确率？
2. 五类 QA 里，哪一类最适合当 $\mathcal{C}$ 的判定器？SymPy / 数值代入验答案，Lean 验结构，模型互查验事实——三者能不能拼成一个 $\mathcal{C}$ ？
3. 投影绑死 base 这个性质，对管线意味着什么：如果以后换 base 模型，改写步是不是要全部重跑？有没有办法让投影结果在不同 base 间复用？

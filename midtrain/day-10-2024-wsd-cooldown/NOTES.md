# Midtrain Day 10 — Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-10-2024-wsd-cooldown/

## 元信息
- Title: Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations
- Authors / Org: Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, Martin Jaggi / EPFL、Hugging Face
- Link / arXiv: https://arxiv.org/abs/2405.18392
- Date of publication: 2024-05-28（v1；本文核对 arXiv HTML v3，2024-10-17 修订，NeurIPS 2024）
- Tags: [midtrain, wsd, cooldown, annealing, learning-rate-schedule, scaling-laws, microanneal, cheap-evaluation, swa]

## 一句话总结
cosine 调度把「总共训多久」提前焊死进每一步的学习率，于是换一个训练长度、换一组数据混合比做消融，原则上都要从零重训；本篇证明一个更简单的替代——warmup 后保持常数学习率、只在最后一段短窗口里衰减到零（即 WSD / trapezoidal，作者称 constant LR + cooldown）——在相同 token 预算下与 cosine 打平：210M 模型上 20% 线性 cooldown 与最优 cosine 几乎完全重合，cooldown 收益在约 20% 处平台化、10%–20% 之间反超 cosine，长跑（200K 步、约 20B token）里仅 5% 的 (1-sqrt) cooldown 就几乎追平 cosine，且常数段最优学习率约为 cosine 峰值的一半；1B / FineWeb 训 100B token 下游聚合分 cosine（衰减到 10%）46.26 对 (1-sqrt) cooldown 46.23，460B token 时 5%–20% cooldown 聚合分 47.84–47.98 对 cosine 到零 48.03；因为 cooldown 可以从常数段任意 checkpoint 事后分叉，scaling-law 实验只需每个规模训一条长轨迹再分叉退火，作者的实验省约一半 FLOPs 与 GPU 小时，估算 Chinchilla 原实验可从 $5.59\times10^{23}$ 降到 $2.36\times10^{23}$ FLOPs 。**对 Jun 的教材管线，这篇是退火步与 microanneal 便宜代理评测的理论地基：共享的常数段 checkpoint 是可复用资产，每组候选教材混合比只需付一段退火尾巴的钱就能比较——但原文全程不换数据混合比，「退火段换教材数据」的增益归因（数据好 vs 学习率衰减本身）必须靠同 checkpoint、同衰减形状、只换数据的对照分叉来测，原文没有替你测。**

<!-- viz:stats: cooldown 约 20% 平台化、10%–20% 反超 cosine | 1B/100B 聚合分 46.23 对 cosine 46.26 | scaling 实验省约一半 FLOPs -->
<!-- viz:flow: warmup → 常数学习率长跑（checkpoint 可复用） → 任意点分叉 cooldown 衰减到零 → 与 cosine 同 token 打平 -->
<!-- viz:bars: 1B/100B 聚合分：cosine到10% 46.26 | 1-sqrt cooldown 20% 46.23 | 线性 cooldown 20% 46.20 | cosine到0 45.88 -->
<!-- viz:vs: constant+cooldown：总时长可事后决定、checkpoint 可分叉复用 || cosine：总时长须预先定死、换长度要从零重训 -->

## 大纲

- 动机：cosine 把总时长焊进每一步学习率，消融与 scaling 实验被迫从零重训
- 第一性原理：常数学习率下模型在噪声球里徘徊，衰减只是把球半径收掉——退火增益是局部的、可分叉的
- 方法：constant + cooldown 的形式、(1-sqrt) 衰减形状、最优常数学习率约为 cosine 峰值一半
- 主结果一：cooldown 长度约 20% 平台化，长跑 5% 即近追平；形状上 (1-sqrt) 胜线性
- 主结果二：1B / 100B 与 460B 下游打平，8B 短跑无不稳定；SWA 免费但差一截，schedule-free 优化器更敏感
- 主结果三：一条长轨迹 + 分叉退火做 scaling law，省约一半算力
- 迁移：microanneal 分叉对照设计、退火增益归因、与 Day 09 RegMix 骨架合体

```mermaid
flowchart TB
    A[cosine 的病<br/>总时长预先定死<br/>换长度从零重训] --> B[常数学习率长跑<br/>模型在噪声球中徘徊<br/>checkpoint 随时可用]
    B --> C[事后分叉 cooldown<br/>最后 5%–20% 衰减到零<br/>loss 陡降追平 cosine]
    C --> D[同 token 打平<br/>1B/100B 聚合 46.23 对 46.26<br/>460B 亦然]
    B --> E[SWA 权重平均<br/>免费逼近但差一截<br/>轨迹中途的便宜读数]
    C --> F[scaling 实验复用<br/>一条轨迹多点退火<br/>省约一半 FLOPs]
    C --> G[管线迁移<br/>同 checkpoint 分叉<br/>只换教材混合比做对照]
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 退火与便宜代理评测 / 把学习率调度从「预先承诺总时长」改写成「常数段探索 + 事后分叉收尾」。接 Day 04 用了但没论证的 WSD、Day 09 的代理评测骨架。

- 接了哪条线：
  - Day 04（SmolLM2）：SmolLM2 四阶段训练用的正是 WSD——2000 步 warmup、峰值学习率 $5.0\times10^{-4}$ 、总步数 10% 内衰减到零——当时只把它当「不预设总时长、方便在线调混合比」的工具。本篇补上它为什么成立：退火增益主要来自最后一段衰减本身而非全程形状，所以 10% 的衰减窗口足够；也补上 SmolLM2 没测的旋钮——衰减形状（(1-sqrt) 胜线性）、常数段学习率应取 cosine 峰值约一半、窗口超过约 20% 不再增益。Day 04 退火阶段数学分 7.27→22.07 的大涨里，有多少是 FineMath-4+ 数据的功劳、多少是学习率衰减本身的功劳，SmolLM2 的消融（同退火换数据）回答了一部分，本篇提醒另一半：没有同 checkpoint 对照分叉时，退火段的涨幅不能整段记在数据头上。
  - Day 09（RegMix）：RegMix 的代理是「许多极小模型从零短跑 + 回归搜混合比」，本篇给出另一种代理形态——「一条共享常数段轨迹 + 许多退火分叉」。Day 09 笔记末尾留的设想正是把 RegMix 的撒点加回归骨架套到 microanneal 上；本篇是这个设想的成立条件：分叉退火的终点与完整 cosine 训练同 token 打平，分叉之间的比较才有意义。两种代理的成本结构也不同：RegMix 每个代理付全程，本篇每个分叉只付退火尾巴（5%–20%），共享前缀只付一次。
  - Day 08（数据受限 scaling）：退火尾巴的 token 同样计入遍数预算。若退火段用的是小而精的教材集、且每个分叉都重复刷同一批教材做比较，比较阶段的重复不进最终模型，但最终交付的那次退火刷几遍要过 Day 08 的闸：4 遍近免费、约 16 遍后收益陡降。反过来，本篇「长跑所需 cooldown 占比下降」与 Day 08「重复收益衰减」共同决定退火段该多长：尾巴越长，教材集遍数越高、边际越低。
  - Day 03（MegaMath）与 Day 04 的 proxy 消融：两篇都用小 proxy 定管线决定。本篇的 scaling 实验（33M–360M、每规模一条轨迹多点退火、终点与 cosine 对角线对齐）是「小规模结论可外推」在调度这一维的证据，与 Day 09 的 rank invariance（混合比排序跨规模稳定）互补：一个保排序、一个保终点。
- 补了哪个短板：
  - 此前系列退火只有 SmolLM2 的用法、没有原理与参数（窗口多长、什么形状、学习率取多少）。本篇把三个旋钮都测了，并给出 SWA 这个零成本的轨迹中途读数。
  - 便宜代理评测此前有两种形态（microanneal 直觉、RegMix 从零小代理），但 microanneal 为什么能代表完整训练一直没核过。本篇的对角线对齐与 1B 下游打平是这块地基。
- 替代/分叉/改进：
  - 对 cosine：不是性能替代而是灵活性替代——同 token 打平，换来总时长事后决定、checkpoint 可续训可分叉。cosine 衰减到零能把 loss 追平 (1-sqrt) cooldown，但 100B 下游聚合分反而最低（45.88），作者猜测是过早饱和；峰值与终值学习率应独立设置、独立扫。
  - 对 schedule-free 优化器（Defazio et al.）：免调度但对动量参数 $(\beta_1,\beta_2)$ 敏感， (0.9, 0.95) 时 loss 后段甚至上升，最好设置 (0.95, 0.99) 仍被 cooldown 追平或反超。免退火的代价是多两个敏感旋钮。
  - 对 SWA：窗口平均（500 步窗口、2500 步即 256M token 以内最优）显著抬升常数段读数且几乎免费，但始终差显式 cooldown 一截；EMA 更差、原文未报告。定位是轨迹中途的便宜估计，不是退火的替代。

## 为什么今天读它

- Day 09 刚把混合比搜索做成回归，留下的开放问题是代理形态：从零小代理与「基座上退火分叉」哪个与真实中训同构。本篇直接回答后者的成立条件与价格——分叉只付 5%–20% 尾巴，且终点可信。
- 教材管线的退火步至今只有 SmolLM2 的经验值（10% 窗口）。本篇给出窗口、形状、学习率三个旋钮的实测曲线，退火配方第一次有出处。
- 它同时是「checkpoint 即资产」的论证：常数段 checkpoint 可以续训、分叉、事后退火读数；cosine 训完的模型学习率已死、续训要 rewarm 且伴随 spike 与遗忘。管线里保存哪个 checkpoint、保存多密，这篇给了理由。

## 核心

### 1. 问题从哪来：cosine 把总时长焊进每一步

cosine 调度的学习率在第 $n$ 步的值取决于总步数 $N$ ：周期必须与训练时长匹配，终点才最优（Chinchilla 的观察，本篇复现）。代价有三层：训练中途的读数系统性低估模型（学习率还没衰减完）；想训得比计划长，学习率已降到太低、续训要 rewarm 并伴随 loss spike 与缓慢恢复；做 scaling 或混合比消融时，每个候选长度都要从零训一个完整 cosine。作者的提问是：衰减的收益真的需要摊满全程吗，还是只靠最后一段就够？

### 2. 第一性原理：噪声球与局部收尾

记峰值学习率为 $\eta_{\max}$ 、总步数为 $N$ 、warmup 与衰减步数为 $N_{\text{warmup}}$ 与 $N_{\text{decay}}$ 。constant + cooldown 的形式是

$$\eta(n)=\begin{cases}\frac{n}{N_{\text{warmup}}}\cdot\eta_{\max}&\text{if }n<N_{\text{warmup}}\\\ eta_{\max}&\text{if }N_{\text{warmup}}<n\le N-N_{\text{decay}}\\ f(n,N,N_{\text{decay}})\cdot\eta_{\max}&\text{if }n>N-N_{\text{decay}}\end{cases}$$

其中 $f$ 是单调递减的衰减形状。关键在反事实结构：cosine 假设终点质量是整条学习率路径的泛函——改总时长就改了每一步；cooldown 假设终点质量近似只依赖两件事：常数段把模型带到哪个盆地、以及最后一段衰减怎么收尾。若后者成立，收尾就可以事后、分叉、多次执行，探索段只需付一次。

为什么这 plausible：常数学习率下 SGD 不收敛到点，而是在盆地里以与学习率成正比的半径徘徊——梯度噪声每步把参数踢开，曲率把参数拉回，平衡在噪声球上。此时读到的 loss 是球面上的平均、系统性高于球心。衰减学习率不改变盆地，只把球半径收掉，模型滑向球心，loss 陡降。三个证据与这个图景一致：cooldown 开始后训练与验证 loss 同步陡降、与学习率衰减形状贴合；衰减前后两个 checkpoint 之间做权重线性插值，loss 沿直线同样平滑下降——说明收尾是在同一个连通盆地内移动，不是跳到新盆地；SWA 把常数段的徘徊点平均起来（估计球心）也能显著抬升读数，只是估得不如显式衰减准。

由此推出两个可检验的预测，原文都测了：衰减窗口不需要很长（收球是局部动作），且所需窗口占比随总训练变长而下降（盆地位置随训练推进变好，收尾的相对工作量变小）。

### 3. 方法旋钮：窗口、形状、学习率

实验底座：decoder-only Transformer、AdamW $(\beta_1,\beta_2)=(0.9,0.95)$ 、weight decay 0.1；小规模实验在 SlimPajama 6B token 子集上（序列长 512、batch 约 0.1M token），大规模在 FineWeb / FineWeb-Edu 上。

- **窗口长度**：124M 模型上 cooldown 收益在约 20% 处平台化，10%–20% 之间反超 cosine，衰减占多数步数时不再改善。长跑验证：200K 步（约 20B token）每 20K 步分叉一次 20% cooldown，且仅 10K 步（5%）的 (1-sqrt) cooldown 就几乎完美追平 cosine——远超 Chinchilla 最优点的长训里，所需衰减占比确实下降。作者其余实验默认取 20%。
- **衰减形状**：作者找到 $(1-\sqrt{x})$ 形（ $x$ 为衰减段内进度）稳定胜过线性，且训练越长差距越大；写成 $(1-x^{a})$ 扫指数， $a=0.5$ 最优， $a=0.1$ 与 0.2 因学习率太早降得太低而明显更差，其余指数与 0.5 差距边际。直觉上 (1-sqrt) 前段降得快（先把噪声球收掉大半）、后段拖长尾（在球心附近细磨），与收球图景一致。附录里 cosine 形、镜像 cosine、(1-square) 都不如它，排序在不同学习率与 10% 窗口下保持。
- **常数段学习率**：最优值略低于 cosine 峰值的一半，敏感性也略低于 cosine。scaling 实验里作者直接把常数学习率设为 cosine 峰值的一半、20% 线性 cooldown。直觉：cosine 的峰值只在开头短暂出现、随后一路下降，平均学习率远低于峰值；常数段全程顶格，峰值自然要打折。
- **cosine 终值**：惯例衰减到峰值 10%。衰减到零能把 loss 追平 (1-sqrt) cooldown，但下游聚合分变差（见下）。作者建议峰值与终值独立设置、独立扫——这也意味着「cosine vs cooldown」的比较对终值口径敏感，引用时要带口径。

### 4. 主结果一：同 token 打平，下游亦然

210M 模型、20% 线性 cooldown：不同训练时长下与最优 cosine 几乎完美重合。放大到现实规模：1B 模型、FineWeb、batch 1.8M token、学习率 $8\times10^{-4}$ （按 DeepSeek scaling law 取近似最优），训 100B token 的下游聚合分（MMLU、ARC、OpenBookQA、PIQA、HellaSwag、CommonSenseQA、SIQA、Winogrande，大基准截断到 1000 样本）：cosine 到 10% 为 46.26，(1-sqrt) cooldown 20% 为 46.23，线性 cooldown 20% 为 46.20，cosine 到零为 45.88。cooldown 开始后部分基准（MMLU、HellaSwag）出现与 loss 陡降同步的上跳，另一些（OpenBookQA）不明显——退火对下游的传导不是均匀的。

460B token 长跑同表：cosine 到零 48.03，线性 cooldown 10% 为 47.98，线性 20% 为 47.92，(1-sqrt) 5% 为 47.91，线性 5% 为 47.84。两个读数：5% 窗口与 20% 窗口聚合分差在 0.1 以内，长窗口不必然更好（原文原话）；cosine 到零在 460B 反而最高，与 100B 的排序相反——终值口径的下游效应不稳定，别把单次排序当定律。8B 模型（Llama 3 架构、FineWeb-Edu 12B token、20K 步）cooldown 同样追平 cosine 且无不稳定，但作者明说这只是短跑初探，完整 8B 训练超出其算力。

### 5. 主结果二：不退火行不行——SWA 与 schedule-free

SWA 用 500 步固定窗口做权重平均（只多存一份参数），窗口 2500 步（256M token）以内最优。常数段上 SWA 显著抬升 loss 读数，但始终差显式 cooldown 一截；cosine 上叠 SWA 也有增益，中间 checkpoint 大体落在更短 cosine 的最优轨迹上。定位很清楚：轨迹中途的免费读数、决定「要不要现在分叉退火」的仪表，不是退火替代品。

schedule-free 优化器免调度，但对动量敏感： $(\beta_1,\beta_2)=(0.9,0.95)$ 后段 loss 上升，(0.95, 0.99) 表现很好仍被同设置的 cooldown 追平或反超。作者未做进一步调参，所以结论是「默认设置下 cooldown 更稳」，不是原理性胜负。

### 6. 主结果三：scaling 实验只付一条轨迹

scaling law 传统做法：每个模型规模按多个 token 数各训一个完整 cosine。作者的替代：33M–360M 共 8 个规模、token/参数比取约 10、20、30 三档；cosine 组每档从零训，cooldown 组每规模只训一条常数段长轨迹、在对应 token 数处分叉 20% 线性退火（SWA 组直接取窗口平均）。结果：cooldown 终点与 cosine 终点几乎落在对角线上（同规模同 token 同 loss），SWA 略偏下；FLOPs 与 GPU 小时各省约一半。外推到 Chinchilla 原实验（token/参数比 10、15、20、25 四档、10% cooldown）估算总 FLOPs 从 $5.59\times10^{23}$ 降到 $2.36\times10^{23}$ ，不到一半；每规模档位越多，差距越大。

这正是 microanneal 的账本：共享前缀付一次，每个候选只付退火尾巴。把「候选」从训练长度换成数据混合比，就是 Day 09 设想的分叉版 RegMix——但注意原文换的只是长度、数据全程同一混合比，换混合比的分叉排序是否同样可信，原文只引了 Hu et al. 与 Llama 3 在退火段换混合比的做法，未亲自测。

### 7. 局限与容易误读的点

- **全程同一数据混合比**：本篇所有分叉只改衰减时机与形状，不改数据。「退火段喂教材数据涨分」是 SmolLM2 / Llama 3 的结论，本篇只提供分叉机制与归因对照的方法，不提供该结论本身。把本篇引作「退火换数据有效」的证据是误引。
- **规模上限**：系统实验到 360M，1B 有 100B / 460B 长跑，8B 只有 12B token 短跑。常数高学习率在现代规模与极长训练下更脆（loss spike），作者引 QK norm 等缓解手段但未测。把 20% / 5% 窗口搬到更大规模是外推。
- **小规模底座的口径**：SlimPajama 子集只有约 6B token，长跑 20B token 意味着多遍重复（Day 08 的领地）；序列长 512、batch 约 0.1M token，与现代预训练口径差很远。窗口与形状的相对排序可信，绝对数值要打折。
- **下游评测口径**：大基准截断 1000 样本，聚合分差 0.03–0.1 在噪声量级内。「打平」的正确读法是无可分辨差异，不是 cooldown 略逊或略胜。退火对各基准的传导不均匀（有的上跳、有的不动），数学类专项能力完全未测。
- **学习率与 batch 的耦合**：常数段最优约为 cosine 峰值一半是在其 batch 与 weight decay 设置下测的；batch 放大、weight decay 改变都会移动最优点。搬配方时峰值、终值、窗口三个旋钮要一起小扫，不能只抄窗口百分比。
- **「省一半」是实验设计账、不是训练账**：省的是消融/scaling 实验的重复前缀，单次交付训练本身不省 token。把省一半读成「训练成本减半」是误读。

## 可迁移：嵌进八步管线的哪一步

- 主位是退火步的配方与便宜代理评测的分叉形态：管线前几步产出的候选混合比（教材改写稿、原文、合成 QA、代码/Lean、通用锚的不同配比），在共享 checkpoint 上各付一段退火尾巴比较，而不是各训一个完整模型。
- 五个可直接落地的换算与做法：
  1. **保存常数段 checkpoint、且保存多密**：交付模型之外，退火前的 checkpoint 是可续训、可分叉的资产；cosine 训完的权重学习率已死。管线里每个中训里程碑都留退火前版本，分叉实验与续训都从它出发。
  2. **退火配方起点**：窗口先取总步数 10%–20%（长训可试 5%），形状用 (1-sqrt)，常数段学习率取同规模 cosine 峰值约一半；三个旋钮做小扫再定版，不要只抄 SmolLM2 的 10% 线性。
  3. **归因对照分叉**：测教材数据价值时，同一 checkpoint、同一衰减形状与窗口、同一 token 数，只换退火段数据（教材 vs 通用对照），差值才是数据的功劳；退火本身的陡降是两组共有的背景，不能记在教材头上。
  4. **与 RegMix 合体**：混合比搜索的代理换成分叉退火——撒点采样混合比、各分叉一段短退火、以 held-out loss 与小基准分为目标拟合回归、搜最优。每个代理的成本从全程降到尾巴（5%–20%），或同预算下代理个数涨 5–20 倍；Day 09 的「个数比长度值钱」在此进一步放大。
  5. **SWA 当仪表**：常数段训练中维护 500–2500 步窗口的 SWA 读数，免费估计「现在退火能到哪」，用来决定分叉时机与是否值得继续训；正式比较仍用显式退火终点。
- 一条红线：分叉排序可信度（换混合比的分叉终点排序 vs 完整训练终点排序的相关性）原文未测。管线第一次用分叉定混合比前，先做一轮小验证：几组混合比同时跑分叉退火与完整小训练，量排序相关；相关不够时分叉只能当粗筛、不能当定版。

## 疑问 / 下一步

- 换混合比的分叉排序与完整训练排序相关多少？设计验证：5 个域撒 16 组混合比，共享常数段 checkpoint 各分叉 10% 退火，再在小规模上完整训同 16 组，量 Spearman 相关。这是把本篇加 Day 09 合体前必须先测的常数。
- 退火段换数据的增益随窗口怎么变？窗口 5% 时教材数据来不及被吸收、20% 时遍数（Day 08）开始打折，最优点在哪、与教材集唯一量什么关系？
- (1-sqrt) 形状在换数据退火时还最优吗？数据切换本身是一个分布跳变，衰减前段降太快可能来不及适应新分布；形状与数据切换时机的交互原文完全未测。
- SWA 读数对数学专项指标的估计偏差多大？loss 上的免费读数能否替代小基准分做分叉时机判断，还是会系统性漏掉退火才解锁的能力（如下游上跳不均匀所示）？
- 常数段 checkpoint 分叉多次退火后，最终交付选哪条分叉、还是把多条分叉权重平均（model soup 式）？分叉间平均与单条最优分叉谁更好，原文未测。

## 原文金句 (1-2句)

> "scaling experiments can be performed with significantly reduced compute and GPU hours by utilizing fewer but reusable training runs."

> "we do not claim to have established the best learning rate schedule — instead, we investigate and demonstrate how an arguably simple recipe can match the performance of the current best practice of cosine"

## 思考题（3 问）

1. 给教材管线算一笔分叉账：共享常数段已训 $T$ token，候选混合比有 $K$ 组。完整训练每组付 $T$ ，分叉退火每组付窗口占比 $r$ 的尾巴（ $r$ 取 0.05、0.1、0.2 三档）。 $K=16$ 时分叉总成本是完整方案的几分之几？若退火段教材集唯一量只有 $U$ 且 $U/(rT)=0.25$ ，每条分叉刷教材几遍、过不过 Day 08 的闸？这个账说明为什么「代理个数」在分叉形态下比 RegMix 从零形态更便宜——以及便宜的代价是哪个未测假设。
2. SmolLM2 退火阶段数学分从 7.27 涨到 22.07。设计一个最小对照实验，把这段涨幅拆成「学习率衰减本身」「换 FineMath-4+ 数据」「两者交互」三部分：需要几条分叉、每条的衰减形状与数据各是什么、交互项怎么估？若交互项占大头，对管线配方的含义是什么——教材数据应该只进退火段、还是全程都喂？
3. 本篇说常数段最优学习率约为 cosine 峰值一半、窗口约 20% 平台化。Jun 的中训是在已有基座上追加数据、总步数远短于预训练——这三个旋钮（常数段学习率、窗口占比、衰减形状）在短中训里会往哪个方向移？用噪声球图景论证：基座已在盆地里、追加数据改变的是盆地位置还是球半径？据此设计一个三旋钮小扫的最小网格。

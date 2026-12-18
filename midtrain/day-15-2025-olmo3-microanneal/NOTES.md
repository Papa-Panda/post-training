# Midtrain Day 15 — Olmo 3 的 midtraining：microanneal 筛源 + 100B integration test

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-15-2025-olmo3-microanneal/

## 元信息
- Title: Olmo 3（本文精读 §3.5 Stage 2: Midtraining 与附录 A.3，不展开预训练、长上下文与后训练全报告）
- Authors / Org: Team Olmo（Allyson Ettinger、Amanda Bertsch、Bailey Kuehl 等）/ Allen Institute for AI、University of Washington 等
- Link / arXiv: https://arxiv.org/abs/2512.13961
- Date of publication: 2025-12-15（v1；本文核对 arXiv HTML v1 原文 §3.5、表 5–10 与附录 A.3）
- Tags: [midtrain, microanneal, data-mixture, cheap-evaluation, decontamination, textbook-pipeline, olmo3]

## 一句话总结
Olmo 3 把 midtraining 做成一套两层实验系统，而不是一次性的配方拍板：预训练至多 5.9T token 之后，用 100B token 的 Dolma 3 Dolmino Mix 做 midtraining（其后再做 50B / 100B 长上下文扩展，7B / 32B 两档）；候选源先过 microanneal——标准形态是从预训练 checkpoint 分叉，5B 候选 token 加 5B web token 退火成 10B，再与 10B 纯 web 的 compute-matched 基线比，回答「把一半 web 换成这个源，净增多少」——光数学一类就考察了 25 个源、跑了 80 次 microanneal，最后留下 5 个数学源、其中 4 个是新合成的；通过筛源的源再进 100B 全量 integration test，共五轮（报告 Round 1 / 3 / 5），每轮还把 checkpoint 拿去做 SFT 验 post-trainability，候选混合的 OlmoBaseEval 平均分从 Round 1 的 49.7 涨到 Round 5 的 53.1、SFT 后平均从 35.2 涨到 37.3，且 Round 5 才引入去污染、所以这组涨幅按作者说法还是低估。最终 99.95B 混合的构成是数学约 19.2B、代码 20.0B、QA 13.9B、thinking traces 约 8.3B、instruction 6.1B、其余约 32.4B 是高质量 web 与科学 PDF 托底防分布漂移。**对 Jun 的 paper-to-textbook 管线，这篇最值钱的不是某个数据源，而是把「便宜代理」做成了同 checkpoint 分叉的对照实验：microanneal 测的是在饱和 checkpoint 上替换掉一半基线数据的净效应（不是小模型从头训的相对排序），integration test 再测源与源的交互和 100B 长跑效应，两层缺一不可——单源筛得再准，也回答不了混合后互相稀释与领域此消彼长（math-code-thinking 混合 Math 60.8 胜最终混合 57.3，但 GenQA 65.9 输给 73.1）。**

<!-- viz:stats: midtrain 100B（池 2.19T） | 数学 25 源 / 80 次 microanneal → 留 5 源 | integration Round 1→5 平均 49.7→53.1，SFT 后 35.2→37.3 -->
<!-- viz:flow: 预训练 checkpoint → microanneal 筛源（5B 候选 + 5B web 对 10B 纯 web）→ 100B integration test 五轮 → SFT 验 post-trainability → 去污染后定版 -->
<!-- viz:bars: integration 平均分：Round 1 49.7 | Round 3 50.7 | Round 5 53.1 -->
<!-- viz:vs: microanneal：同 checkpoint 分叉、测替换净效应、并行筛源 || integration test：100B 全混合、测交互与长跑、贵但只跑五轮 -->

## 大纲

- 定位：5.9T 预训练与长上下文扩展之间的 100B midtraining，目标是定向补 math / code / QA 并为后训练铺 instruction 与 thinking
- 第一性原理：microanneal 是同 checkpoint 分叉的替换对照，估计量是净增益而非绝对分；integration test 估计交互项
- 筛源实证：数学 25 源 80 跑，改写类源（CraneMath、MegaMatt）与种子展开类源（TinyMATH）的 lift 与每 token 效应分层
- 混合实证：五轮 integration 49.7 → 53.1；领域偏斜的代价表；instruction + thinking 全指标受益
- 去污染：对全部 benchmark 全部 split 做 n-gram 检测加簇扩张，DROP 一项删 6 万多条训练例，GSM8K 全泄漏去污染后反而更好
- 局限：microanneal 基线口径不统一、50% 候选占比远高于最终占比、定向合成与评测同源、筛源总成本未报

```mermaid
flowchart TB
    A[预训练 checkpoint<br/>至多 5.9T token] --> B[microanneal 筛源<br/>5B 候选 + 5B web<br/>对 10B 纯 web 基线]
    B --> C[数学 25 源 80 跑<br/>留 5 源 4 个新合成]
    C --> D[100B integration test<br/>五轮候选混合]
    D --> E[SFT 验 post-trainability<br/>35.2 到 37.3]
    D --> F[去污染 decon<br/>全部 benchmark 全部 split]
    E --> G[最终 Dolmino Mix 99.95B<br/>数学 19.2B 代码 20B QA 13.9B<br/>web 与 PDF 约 32.4B 托底]
    F --> G
    G --> H[管线迁移<br/>同 checkpoint 分叉筛教材版本<br/>再全混合测交互]
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 混合比与便宜代理评测 / 同 checkpoint 分叉的 microanneal 筛源系统。接 Day 03 MegaMath、Day 04 SmolLM2、Day 06 Rephrasing the Web、Day 09 RegMix、Day 10 WSD、Day 12 Data Mixing Laws。

- 接了哪条线：
  - Day 09（RegMix）与 Day 12（Data Mixing Laws）：三种便宜代理的对照补齐。RegMix 是许多极小模型从头短跑加回归、假设排序跨规模不变；Data Mixing Laws 是参数函数加 scaling 外推、先预测曲面再选点；本篇 microanneal 既不换模型也不外推——它直接在目标 checkpoint 上分叉退火，测替换净效应。代价也最贵：一次标准 microanneal 就是 10B token 的退火。Jun 此前定的区分在这里有现成实例：小代理回答相对排序，同家族分叉才回答饱和 checkpoint 上的绝对净增减。
  - Day 10（WSD cooldown）：microanneal 的地基。能从常数学习率段的 checkpoint 事后分叉退火，才有「同一出发点、只换数据」的对照；没有这个分叉点，筛源就只能各训各的、出发点差异混进估计量。
  - Day 03（MegaMath）与 Day 06（Rephrasing the Web）：改写步的下游验收。CraneMath 是用 Qwen3 按 SwallowMath 的 prompt 重写 FineMath-4+ 得 5.62B token，microanneal lift 为 MATH +18.5 点、GSM8K +27.4 点；MegaMatt 是重写 MegaMath-Web-Pro 得 3.88B，lift 为 +8.0 / +13.0。Day 06 证明改写有效，本篇给出改写版与原版同台定价的方法——附录表 41 按每 token 效应分层：种子展开的 TinyMATH 最高、改写类居中、天然高质量文本（FineMath-4+ 本身）最低，且效应与可用 token 量反相关。
  - Day 04（SmolLM2）：在线调混合对离线筛源。SmolLM2 把调权重挪进唯一一次全量训练、靠人工看指标；本篇把决策前移到并行筛源加五轮 integration，贵但可复现、每源的去留有对照数据。
- 补了哪个短板：
  - 系列此前有混合比的函数形（Day 12）与回归代理（Day 09），但没有一篇展示真实实验室如何组织筛源的工程系统：分布式并行筛源、集中式 integration、SFT 后验、去污染，四件套的顺序与分工。
  - 去污染此前只有 ai-data 的引用；本篇给出 midtraining 阶段的实测：污染集中在 Flan、Nemotron 等现成数据、甚至是完整 validation / test split；删污染有时掉分（DROP、Minerva、SQuAD）、有时不掉、GSM8K 全泄漏删掉反而涨——污染的危害不能只看泄漏量，要看格式是否对齐评测。
- 替代/分叉/改进：
  - 对「小代理从头训定配方」：本篇的估计量天然包含 checkpoint 已饱和这一事实——候选源要赢的是同等算力的 web 续训，不是赢随机初始化。教材语料进退火段时面对的正是这个反事实。
  - 对单源消融定混合：表 7 的偏斜实验说明单源 lift 加总不等于混合效果。math-code-thinking 混合把 Math 抬到 60.8（最终混合 57.3）、Code 35.6（31.2），代价是 GenQA 65.9 对 73.1、MC 非 STEM 69.6 对 77.4；反过来 Gen-QA 混合几乎不涨 QA、Math 却塌到 27.5。混合比是带约束的多目标问题，不是各源 lift 的加权和。

## 为什么今天读它

- Jun 正在定的 midtrain 代理问题——小代理排序、同家族分叉、microanneal 净效应三档怎么分工——本篇是第三档的完整参考实现，且数字口径（5B + 5B 对 10B 纯 web）可以直接抄进教材管线的筛源协议。
- 教材化改写产出的每个版本（原论文文本、教材改写、习题展开）最终都要回答「替换掉等量基线数据值不值」，microanneal 正是这个问题的标准问法；附录表 41 的每 token 效应分层还提醒：效应最高的源往往 token 最少，预算分配要同时看效应与存量。
- 它也是系列里第一篇把去污染放进 midtraining 定版流程并报告其双向效应的，教材语料源自 arXiv、与数学 benchmark 同源的风险在这里有现成对照。

## 核心

### 1. 问题：100B 预算、2.19T 候选池、每个源都要定价

midtraining 的处境与预训练不同：模型已经训了至多 5.9T token，能力短板明确（math、code、QA），候选源多且异质（合成习题、改写文本、thinking traces、instruction、现成 QA），而总预算只有 100B token、约占预训练的百分之二量级。池子有 2.19T token、最终只取 99.95B。每个源进不进、进多少，都不能靠直觉：进错源的机会成本是被挤掉的等量其他数据，且退火段的分布偏移还会伤到没被针对的能力。作者的解法是把定价拆成两层实验，分别估计两个不同的量。

### 2. 第一性原理：microanneal 估计替换净效应，integration 估计交互项

记预训练 checkpoint 为 $\theta_0$ ，候选源为 $D$ ，基线 web 数据为 $W$ ，退火算子为 $A(\theta_0, \cdot)$ ，评测为 $S(\cdot)$ 。标准 microanneal 的估计量是

$$\Delta(D) = S\big(A(\theta_0, \tfrac{1}{2}D + \tfrac{1}{2}W)\big) - S\big(A(\theta_0, W)\big)$$

两个分叉共享出发点、总 token 量（各 10B）与退火形状，唯一差别是把一半 web 换成了候选源。所以 $\Delta(D)$ 回答的反事实非常具体：在这个已经饱和的 checkpoint 上，候选源每替换一个 web token 净赚多少。它不回答「这个源训小模型好不好」，也不回答「这个源在最终混合里占 5% 时值多少」——后两个问题分别由小代理与 integration test 回答。附录表 41 还把数学源的 lift 除以所见 token 数做每 token 归一化，得到质量分层：TinyMATH 变体每 token 效应最高（PoT 的 $\Delta$ Math 16.58、MMLU 却 -2.90），改写类 CraneMath / SwallowMath 居中（约 4.86 / 4.84，MMLU 近零），天然文本 FineMath-4+ 与 MegaMath-Web 最低（1.51 / 1.30）。作者同时指出分层与存量反相关、且定向越强的源 MMLU 掉得越多——「过火」是可测的。

第二层 integration test 把通过筛源的源按候选比例拼成完整 100B 混合全量退火，估计的是单源实验测不到的东西：源间交互、100B 长跑与 5–10B 短跑的差异、以及 SFT 之后的 post-trainability。五轮里报告三轮，平均分 49.7 → 50.7 → 53.1，Math 47.4 → 48.7 → 57.1，SFT 后平均 35.2 → 35.3 → 37.3。两个口径提醒作者自己写明了：这些轮次跑在更早的预训练 checkpoint 上、不是最终数字；Round 5 才加去污染，所以涨幅被低估。

### 3. 筛源实证：数学 25 源 80 跑，改写与种子展开胜出

数学一类考察 25 个源、80 次 microanneal，最终留 5 个、4 个新合成。几个可比数字（数学 lift 相对退火前基线，见下节口径提醒）：Dolmino-1 数学（OLMo 2 的 10.7B，全量进最终混合）5B 进 10B microanneal 得 MATH +10.4、GSM8K +38.2；TinyMATH（MATH 训练集 7,500 题每题生成 100 道新题、配 Python 解与对话式讲解，共 1.14B）得 +13.2 / +13.9；CraneMath（Qwen3 重写 FineMath-4+，5.62B）得 +18.5 / +27.4，胜过它复刻的 SwallowMath 的 +16.0 / +24.5（3.6B）；MegaMatt 得 +8.0 / +13.0。许可受限的高分源一律用开放模型重生成一遍再验——定价对象是自己能用的那一版，不是原版的分数。

thinking 类两个新源值得单记：meta-reasoning（把自检、回溯、反向链等七种元认知做成任务，含错误恢复与由答案反推题面）相对强 math/code 基线 microanneal 给 Minerva Math 约 +14、HumanEval +14、MBPP +20；program-verifiable（程序可验的题、蒸馏轨迹后用 Python 验证器过滤）只放约 250M token 进 5B microanneal 就给 math 与 code +1 到 2 点。验证信号在这里既是过滤器、也是数据设计原则，与 Jun 管线的 SymPy / 数值代入验证同构。

### 4. 混合实证：此消彼长是真的，instruction + thinking 是例外

表 7 的偏斜实验是全篇对混合比最有信息量的一张表。math-code-thinking 混合（去掉 QA 与 instruction、加重 math/code/thinking）：Math 60.8、Code 35.6，胜最终混合的 57.3 / 31.2，但 MC 非 STEM 69.6 对 77.4、GenQA 65.9 对 73.1。Gen-QA 混合（去掉 math/code/thinking）：QA 侧几乎不涨（GenQA 72.5 对 73.1），Math 塌到 27.5、Code 11.9。读法：math/code 方向还有 headroom、但每一步都要用通用能力付账；QA 方向已饱和、加量不涨只伤别处。最终混合保留约 32.4B web 与 PDF 托底，就是为这笔账买的保险。

例外是表 10：同一中间混合、总 token 不变，去掉 instruction 与 thinking traces 后平均 48.8、全量版 50.7，且全量版在每个 base 指标上都胜（Math 43.1 → 48.7 最明显）。后训练导向的数据在 base 阶段就已净受益，不必等 SFT 才兑现。反面教材是格式：instruction 数据若带 chat 特殊 token 进 midtraining，模型会在推理时吐出这些 token，GSM8K 从 49.43 掉到 0、CruxEval 从 32.89 掉到 18.91；换成普通文本模板则大体无事（46.02 / 29.65）。最终做法是去掉模板与特殊 token、只用双换行拼接。

### 5. 去污染：删的是全部 split，效应双向

decon 两阶段：先按步长抽 n-gram 与全部 benchmark 全部 split 的已知 n-gram 比对，再对命中处向两侧扩张数相邻污染 n-gram、超阈值整篇删。之所以删全部 split，是因为部分开发评测为降噪也评训练 split。实测污染集中在 Flan、Nemotron 等现成集、含完整 validation / test split 与模板化泄漏；DROP 一项从 Flan 等源删掉 6 万多条训练例。删污染后 DROP、Minerva、SQuAD 分数明显下降（部分是真防记忆、部分是删掉了同分布训练例），但 GSM8K 完整泄漏删掉后分数反而更好——作者引 Marin 的解释：泄漏文本的格式与评测格式不对齐，污染数据反而教坏格式。对教材管线的含义：去污染的收益不能预设为掉分、也不能预设为涨分，它买的是估计量的可信度。

### 6. 局限与容易误读的点

- **microanneal 基线口径不统一**：标准形态是 10B 纯 web 对照，但数学 lift 报告的是相对退火前基线（脚注 14），meta-reasoning 相对强 math/code 基线，program-verifiable 相对 math/code 基线，还有变体省掉 compute-matched 基线。跨源比 lift 前必须先对齐基线，否则比的是口径不是数据。
- **50% 占比与最终占比差一个量级**：CraneMath 在 microanneal 里占一半、在最终混合里占 5.63%。单源实验测的是高占比下的边际效应，外推到低占比要靠 integration test 兜底；效应随占比的形状（线性还是饱和）本篇没有系统测。
- **定向合成与评测同源**：TinyMATH 由 MATH 训练集种子展开、目标就是 MATH 分数，每 token 效应最高恰恰因为它离评测最近。把它读成「这类数据普适最优」是误读；它证明的是种子展开对同分布评测的兑现率。
- **筛源总成本未报**：80 次数学 microanneal 加五轮 100B integration，按 token 量粗算（本文推算，非原文数字）已是最终 100B midtraining 的数倍。便宜是相对全量试错而言，不是绝对便宜；小实验室抄协议时要先算这笔账。
- **integration 轮次跑在早期 checkpoint 上**：49.7 → 53.1 是开发轨迹、不是最终模型分数，且 Round 5 引入去污染使轮次间不可直接比。引用时要带这个限定。
- **整份报告的其余部分未精读**：预训练的 token-constrained mixing 与 quality-aware upsampling、长上下文、OlmoRL 等不在本文范围，结论只覆盖 §3.5 与附录 A.3。

## 可迁移：嵌进八步管线的哪一步

- 主位是便宜代理评测与混合比消融，外加去污染的定版流程。四个可直接落地的换算与做法：
  1. **教材版本用同 checkpoint 分叉定价**：原论文文本、教材改写、习题展开三版各取等量 token，与等量基线（通用高质量 web 或未改写语料）50/50 退火，对照纯基线退火。估计量直接回答 Jun 的核心问题——改写替换掉原文净赚多少——而不是小模型上的相对排序。
  2. **两层实验分工写进协议**：microanneal 只负责筛源与排序（并行、分布式），混合比例与源间交互只信全量 integration；单源 lift 不许加总成混合预期。表 7 的此消彼长就是跳过第二层的代价演示。
  3. **每 token 效应与存量联立看**：效应最高的源存量最少且最伤通用能力（TinyMATH 的 MMLU -2.90）。教材语料同理：高密度章节效应高但总量有限，混合设计要同时报效应、存量与通用能力代价三列。
  4. **去污染对全部 split、且在定版轮引入**：教材源自 arXiv、与数学 benchmark 天然同源；按 decon 的两阶段（抽样 n-gram 检测加簇扩张）删全部 split，并接受分数双向变化——买的是可信度。
- 一条红线：microanneal 的 50% 占比是筛源设计、不是混合建议。把筛源占比直接当最终占比，等于把估计量误读成配方；最终占比必须由 integration 层在多目标约束下定。

## 疑问 / 下一步

- microanneal 效应随候选占比的形状：5% / 10% / 25% / 50% 四档测同一源，效应是线性还是饱和？这决定筛源结果如何换算成混合比例，是本篇留下的最大空白、也是教材管线能自己补的实验。
- 分叉点位置的影响：microanneal 从预训练末端 checkpoint 分叉；若目标是退火段注入教材，分叉点应在退火前还是退火中？Day 10 的 WSD 分叉自由度在这里变成设计变量。
- 基线选择的价格：纯 web 基线、强 math/code 基线、退火前基线给出三种 lift。教材管线该用哪种基线作标准对照，才能让跨批次的筛源结果可比？
- 筛源成本与收益的交换率：80 次 microanneal 筛 25 个数学源，最终混合的增益值不值这笔算力？原文未报总成本，管线做预算时需要自己的账。

## 原文金句 (1-2句)

> "a cheap and efficient assessment of the impact of the dataset on base model performance, over and above the impact of continued training on web data alone."

> "the highest-quality sources are also the smallest."

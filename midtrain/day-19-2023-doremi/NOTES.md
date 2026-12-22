# Midtrain Day 19 — DoReMi：混合比不用下游任务也能搜，excess loss 是可学性的定价

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-19-2023-doremi/

## 元信息
- Title: DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining
- Authors / Org: Sang Michael Xie、Hieu Pham、Xuanyi Dong 等 / Google DeepMind + Stanford University
- Link / arXiv: https://arxiv.org/abs/2305.10429
- Date of publication: 2023-05-17（arXiv v1；NeurIPS 2023；本文核对 arXiv HTML 全文 §1–§7 与表 1–3）
- Tags: [midtrain, data-mixture, doremi, group-dro, excess-loss, cheap-proxy]

## 一句话总结
这篇回答「混合比怎么定」里最难的一档：不知道下游任务、也不想训几千个模型扫权重时，权重从哪来。做法是三步——先用参考权重训一个 280M 参考模型，再训一个同尺寸代理模型做 Group DRO（对域做 distributionally robust optimization），最大化方向的对偶变量就是域权重，最后按平均权重重采样训 8B 主模型（代理的约 30 倍大，搜权重算力约为主模型的 8%）。关键量是 excess loss（代理 loss 减参考 loss）：它测的不是「难不难」，而是「参考模型证明可学、代理还没学会」的 headroom。在 The Pile（22 个域、200k 步）上，DoReMi 权重让 8B 模型平均 one-shot 下游准确率比默认权重高 6.5 个百分点，75k 步就追平基线 200k 步的水平（2.6 倍快），且 22 个域的 perplexity 全部下降、包括被降权的域；在 GLaM（8 个域）上迭代两轮后追平用下游任务调出来的 oracle 权重，全程没看过下游任务。**对 Jun 的 paper-to-textbook 管线，这篇是混合比与便宜代理评测的源头参考实现：它证明小代理的对偶变量能跨 30 倍规模迁移，也给出「可学性」这个可计算的量——教材语料与通用语料的配比、不同数学子域的配比，都可以先用 excess loss 排序再用 microanneal 验收，而不是拍脑袋或只看下游分数扫。**

<!-- viz:stats: 280M 代理搜权重、8B 主模型（约 30 倍） | 搜权重算力约主模型 8% | Pile 下游 +6.5 点、75k 步追平基线 200k 步（2.6 倍） | 22 域 perplexity 全降 --><!-- viz:flow: 参考权重训参考模型 → Group DRO 训代理、对偶变量即域权重 → 权重轨迹取平均 → 按新权重重采样训主模型 --><!-- viz:bars: Pile 8B 平均 log-ppl：基线 1.64 | DoReMi 280M 代理 1.40 | 最差域 log-ppl 基线 1.71 对 1.46 --><!-- viz:vs: 下游扫权重（贵、过拟合评测集）|| excess loss 对偶权重（不看下游、代理一次跑出） -->

## 大纲

- 定位：混合比定价的三条路——拍脑袋、用下游扫、用 excess loss 的对偶变量
- 第一性原理：excess loss 测可学性 headroom，Group DRO 的最大化变量就是要找的权重
- Pile 结果：下游 +6.5 点、2.6 倍快、22 域 perplexity 全降，Pile-CC 权重 0.1121 升到 0.6057
- GLaM 结果：迭代两轮追平下游调出的 oracle 权重
- 消融：代理 70M 到 280M 越大越好、1B 反而变差；只看最难或最易都不行
- 局限：域是粗粒度来源标签、代理与主模型训练方式不一致（loss 重加权对重采样）、跨规模迁移无理论

```mermaid
flowchart TB
    A[参考权重<br/>Pile 默认或均匀] --> B[训 280M 参考模型<br/>定每域难度基线]
    B --> C[Group DRO 训 280M 代理<br/>最小化最差域 excess loss]
    C --> D[对偶变量轨迹取平均<br/>得到域权重]
    D --> E[按新权重重采样<br/>训 8B 主模型]
    E --> F[Pile 下游加 6.5 点<br/>75k 步追平基线 200k 步<br/>22 域 ppl 全降]
    D --> G[迭代 DoReMi<br/>新权重当下一轮参考<br/>GLaM 两轮追平 oracle]
    F --> H[管线迁移<br/>excess loss 排子域配比<br/>microanneal 验收净效应]
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 混合比与便宜代理评测 / 对偶变量搜权重。接 Day 09 RegMix、Day 12 Data Mixing Laws、Day 15 Olmo 3 microanneal、Day 17 DataComp-LM。

- 接了哪条线：
  - Day 09（RegMix）：那篇是本篇的直接后继与成本对照——512 个 1M 代理短跑加回归搜权重，定权重算力约 DoReMi 的 10%，且用下游验证 loss 当目标。顺序读法：本篇先立「代理能搜权重、且不用下游」，RegMix 再回答「能不能更便宜、且直接对着下游验证集优化」。两篇的目标函数不同：本篇优化最差域 excess loss（鲁棒性），RegMix 优化预测的下游 loss（针对性）——选哪个取决于管线知不知道目标分布。
  - Day 12（Data Mixing Laws）：那篇给混合比到 loss 的函数形（指数律加域间促进/冲突系数），是「曲面外推」路线；本篇是「对偶变量」路线，不拟合曲面、直接在代理训练中让权重自己长出来。两条路线对域间迁移的读法也不同：Data Mixing Laws 的系数显式测促进与冲突，DoReMi 把迁移隐含在「降权域 perplexity 也降」这个结果里。
  - Day 15（Olmo 3 microanneal）：那篇是便宜代理的第三档（同 checkpoint 分叉测净效应）。本篇是第一档的源头（从头小代理搜权重）。Jun 2026-12-16 定下的分工正好对应：小代理做相对排序与混合比搜索，净效应确认要分叉——DoReMi 的权重是排序档产物，进主训练前仍应过 microanneal 验收。
- 补了哪个短板：
  - 系列此前谈混合比都是「给定候选、比谁好」（RegMix 回归排序、Data Mixing Laws 曲面优化、SmolLM2 在线调），缺「候选权重本身从哪生成」。本篇的答案是优化问题的对偶变量：权重不是搜出来的，是 minimax 训练的副产品，一次代理训练同时产出全部域的权重。
  - 「可学性」此前没有可计算定义。excess loss 给了一个：参考模型 loss 低说明该样本的熵不高、原则上可学，代理 loss 还高说明还没学会，两者之差就是继续投样本的边际价值代理。消融证明只用一半（只看代理 loss 选最难、或只看参考 loss 选最易）都不行，必须用差。
- 替代/分叉/改进：
  - 对 GLaM/PaLM 式下游调权重：本篇在 GLaM 上追平 oracle，且不冒过拟合评测集的风险。代价是目标错位——最差域鲁棒不等于目标任务最优；当目标分布已知且单一（如只做数学），下游针对性方法（RegMix 式）理论上应占优，本篇没有测这一档。
  - 对 DRO-LM（Oren et al. 2019）：原工作用 DRO 训鲁棒模型本身、用 bigram 当参考、在线挑 minibatch 子集；本篇改成同尺寸参考模型、Group DRO 重加权 loss 不挑样本、且丢弃代理模型只取权重。1B 代理变差的结果提示这个改造有规模上限：代理越大，loss 重加权与重采样的不一致越伤。

## 为什么今天读它

- Jun 管线的混合比问题是具体的：教材化数学语料占退火混合多少、代数/几何/分析等子域怎么配、改写版与原文版怎么配。这些配比没有现成下游可扫（扫一次要训大模型），DoReMi 给的是唯一一条「一次小代理跑出全部配比」的路线，且其实测跨 30 倍规模迁移成立。
- excess loss 对教材语料有个直接读法：参考模型在教材文本上的 loss 测教材的「可学上限」，代理与参考的差测当前模型离上限多远。改写质量验收也可以用这个量——好的教材化改写应降低参考 loss（更可学）而不只是降低代理 loss（更眼熟）。
- Pile 权重表是个警告：DoReMi 把 Pile-CC 网页文本从 0.1121 提到 0.6057，把 arXiv 从 0.1052 砍到 0.0036、DM Mathematics 从 0.0198 砍到 0.0018，下游反而大涨。按「高质量来源多给」直觉配比与按可学性配比可以完全反向——数学教材管线若只按来源品味配比，很可能重蹈 Pile 默认权重的覆辙。

## 核心

### 1. 问题与三步法：权重是对偶变量，不是超参数

设共有 $k$ 个域，第 $i$ 个域的数据集为 $D_i$ ，域权重 $\alpha$ 在单纯形 $\Delta^k$ 上，训练分布是各域均匀分布的混合 $P_\alpha = \sum_i \alpha_i \cdot \mathrm{unif}(D_i)$ 。要找的 $\alpha$ 传统上有三条路：启发式拍（Pile 默认权重）、用下游任务扫（GLaM/PaLM，贵且过拟合评测集）、或本篇的 minimax 对偶。

三步：第一步用参考权重 $\alpha_{\mathrm{ref}}$ （Pile 用默认权重、GLaM 用均匀）训 280M 参考模型 $p_{\mathrm{ref}}$ ，步数与 batch 同主模型设定（Pile 200k 步、GLaM 300k 步，batch 512、序列长 1024）。第二步训同尺寸代理模型 $p_\theta$ 做 Group DRO，目标是 minimax：

$$\min_\theta \max_{\alpha \in \Delta^k} \sum_{i=1}^{k} \alpha_i \left[ \frac{1}{\sum_{x \in D_i} |x|} \sum_{x \in D_i} \left( \ell_\theta(x) - \ell_{\mathrm{ref}}(x) \right) \right]$$

其中 $\ell_\theta(x) = -\log p_\theta(x)$ 是代理的负对数似然， $\ell_{\mathrm{ref}}(x)$ 同理， $|x|$ 是 token 数。内层最大化把权重压到 excess loss 最高的域上，所以目标等价于最小化最差域的 excess loss。优化用指数梯度上升更新 $\alpha_t$ 与代理参数 $\theta_t$ 交替进行：每步从均匀域分布采样 minibatch，算逐域 excess loss（逐 token 算、负值截断为 0、按 token 数归一）， $\alpha$ 按 $\exp(\eta \lambda_t)$ 乘性更新后归一并平滑（步长 $\eta = 1$ 、平滑系数 $c = 10^{-3}$ ，作者未细调），再用当前 $\alpha_t$ 重加权 loss 更新代理。最终权重取轨迹平均 $\bar{\alpha} = \frac{1}{T} \sum_{t=1}^{T} \alpha_t$ 。第三步按 $\bar{\alpha}$ 重采样数据、标准流程训 8B 主模型。搜权重总算力（两个 280M 模型）约为主模型的 8%。

注意第二步丢弃代理模型本身、只取权重——这是与 DRO-LM 的根本区别。代理训练的目的是让对偶变量 $\alpha_t$ 在「哪个域最值得多投」的压力下演化，轨迹平均把早期的探索与后期的收敛都计入。

### 2. 第一性原理：excess loss 为什么测可学性

单个域的 loss 高有两种完全不同的原因：该域本身熵高（最优 loss 就高，投再多样本也降不下来），或模型还没学会（投样本能降）。只看代理 loss 分不清这两者，会把权重浪费在高熵域上——这正是消融里「只选最难」失败的原因。参考模型提供熵的估计：参考 loss 低说明存在一个同尺寸模型能把这个域学到低 loss，即该域可学；excess loss 高等于「可学但代理还没学会」，是投样本边际价值的直接代理。反过来 excess loss 低的域要么熵太高（参考也学不会）、要么太易（代理已学会），两种情况都不值得多投。

几何读法： $\alpha$ 的乘性更新是对单纯形上的镜像下降， $\lambda_t$ 是每个域当前的可学性梯度信号；轨迹平均相当于对整个训练过程中各阶段的可学性做时间积分——早期易学的域与晚期才显现的域都被计入，而不是只看终点。作者在局限里提到权重变化主要发生在训练早期，提示可以早停加外推省算力，但未验证。

「降权域 perplexity 也降」的机制，作者的假设是熵分层：最低熵域少量样本即可学会，最高熵域的 token 分布接近均匀先验、也需少量样本；把样本挪给中熵域后，正迁移溢出到所有域。附录 D 给了能复现此现象的模拟。这一假设对教材管线有直接含义：教材文本是低熵域（结构规整、可预测），按此逻辑少量即可、过量投入边际价值低——退火阶段教材占比的上限可能比直觉低，需要实测而不是假设越多越好。

### 3. Pile 结果：权重表与下游收益

8B 主模型、200k 步同算力对照：DoReMi 权重平均 one-shot 下游准确率（TriviaQA、NaturalQuestions、WebQuestions、SQuADv2、LAMBADA 五个生成式任务，exact match）比 Pile 默认权重高 6.5 个百分点，75k 步追平基线终点（2.6 倍快）。逐域 log-perplexity：平均 1.40 对基线 1.64，最差域 1.46 对 1.71，22 个域全部胜基线。

权重变化最大的几项（表 1）：Pile-CC 0.1121 升到 0.6057（加 0.4936），YouTubeSubtitles 0.0042 升到 0.0502，PhilPapers 0.0027 升到 0.0274；降幅最大的是 PubMed Central 0.1071 降到 0.0046、arXiv 0.1052 降到 0.0036、StackExchange 0.0929 降到 0.0153、PubMed Abstracts 0.0845 降到 0.0113、Books3 0.0676 降到 0.0224。Wikipedia 0.0919 降到 0.0699，但源自 Wikipedia 的 TriviaQA 反而变好（附录表 5）。1B 代理的权重趋势不同（OpenWebText2 被提得最多而非 Pile-CC），作者解读为权重空间有多个局部极小——权重本身不唯一，收益对具体权重不敏感，这对管线是好消息：不必追求「最优配比」的精确值。

### 4. GLaM 结果与迭代

GLaM 8 个域、300k 步，基线与参考权重都用均匀。第一轮 DoReMi 与均匀基线下游相当；第二轮（把第一轮权重当参考权重重跑，即 iterated DoReMi）追平用下游任务调出的 oracle 权重，第三轮权重与第二轮几乎相同（收敛判据为最大权重变化小于 $10^{-3}$ ，实测 3 轮收敛）。权重形态与 oracle 同向：filtered webpages 0.51 对 oracle 0.42、conversations 0.22 对 0.27、books 0.17 对 0.20、forums 0.04 对 0.02、news 0.02 对 0.02。作者指出 GLaM 收益小于 Pile，可能因为域数少（8 对 22）——域粒度越细，DoReMi 杠杆越大。迭代的含义是参考模型的选择会实质影响结果：第一轮参考是均匀权重训的，excess loss 的基线偏；用优化后权重重训参考，基线校准后第二轮才追平 oracle。

### 5. 消融：代理规模与 excess loss 两半

代理规模（主模型固定 8B）：70M、150M、280M、1B 代理的平均 log-ppl 分别为 1.53、1.52、1.40、1.54，全部 22 域胜基线；150M 与 1B 代理的权重也让主模型近 2 倍快追平基线。70M 到 280M 单调变好，1B 反而变差。作者的解释是训练方式不一致：代理用 loss 重加权、主模型用重采样，规模越大不一致越伤——1B 代理本身在 22 个域上全输基线（平均 log-ppl 2.02 对基线 1.87），但它产出的权重仍让 1B 主模型 2 倍以上快追平基线。结论是权重质量对代理自身质量不敏感，实践建议用较小的代理（280M）省算力。

同尺寸对照（代理与主模型同为 280M、510M、760M、1B）：DoReMi 一致胜基线约 2 到 3 个百分点、平均 4 倍快追平基线，平均改善 18/22 个域的 perplexity。280M 代理到 8B 主模型是 2.6 倍，同尺寸是 4 倍——跨规模迁移损失了约三分之一的加速比，这是「便宜代理排序、净效应打折」的又一实测。

excess loss 消融：只用代理 loss（选最难域）或只用负的参考 loss（选最易域）都达不到 DoReMi 的下游准确率。两半缺一不可，与第 2 节的熵分层读法一致。

### 6. 局限

作者自承加本文补注：域按数据来源定义、粒度粗，细粒度域（聚类或样本级重加权）可能收益更大，但域太细时 DRO 会把权重全压到一小撮最差样本上、悲观程度需控制；参考模型的选择影响权重，专用参考模型（如只为数学优化）未测；跨规模迁移为什么成立、无理论、极限在哪未知；搜权重跑满主模型步数可能浪费，早停外推未验证；评测只有 5 个 one-shot 生成式任务且以问答为主，下游收益的 6.5 点不能外推到数学推理等任务；目标是最差域鲁棒而非目标任务最优，目标分布已知时是否仍最优未测；权重是静态的（全程一个配比），与 SmolLM2 式在线调配比、WSD 退火阶段换配比如何组合未测。

## 可迁移：嵌进八步管线的哪一步

- 主位是混合比消融步与便宜代理评测步，外加改写步的质量验收。四条可直接落地的换算与做法：
  1. **子域配比用 excess loss 排序、microanneal 验收**：把教材语料按子域（代数、分析、几何、概率等）与来源（原文、改写、合成）切域，训一个参考模型与一个代理模型跑 Group DRO，得到配比候选；候选只当排序档结论，进退火前用 Day 15 的 microanneal 分叉测净效应。预期跨规模打折参照本篇 2.6 倍对 4 倍。
  2. **改写质量用参考 loss 验收**：同一篇论文的原文版与教材版，比较参考模型 loss——教材版应更低（更可学）才算改写成功；只降代理 loss 可能只是改得更眼熟、更模板化。这一条把改写步的验收从品味判断换成可计算量。
  3. **教材占比设上限意识**：教材是低熵域，本篇熵分层假设预测过量投入边际价值低。退火混合里教材占比做梯度消融时，预期曲线先升后平甚至回落，不要默认单调。
  4. **迭代一轮再定版**：GLaM 第一轮只追平均匀基线、第二轮才追平 oracle。管线里第一轮权重不要直接定版，用它重训参考模型再跑一轮，权重变化小于阈值（本篇用 $10^{-3}$ ）再停。
- 一条红线：DoReMi 权重优化的是最差域鲁棒，不是数学能力。Pile 上它把 arXiv 与 DM Mathematics 砍到近乎零而下游大涨——若管线目标是数学单点能力，照搬目标函数会把数学域本身降权。目标函数必须改：要么把数学域设为受保护域（权重下限），要么换成 RegMix 式对数学验证集的针对性目标。权重生成方法可借，目标不能借。

## 疑问 / 下一步

- 受保护域版本怎么做：给数学子域设权重下限后，Group DRO 的对偶更新如何改、收益还剩多少，本篇没有这个变体，管线需要自己测。
- 域粒度：教材语料按子域切还是按难度切、切到多细时 DRO 悲观开始伤人（权重压到一小撮怪样本），需要小规模扫描；作者提示细粒度收益更大但未给曲线。
- excess loss 与验证步的关系：planted-error 或 SymPy 验证通过率低的子域，excess loss 是否也高？若相关，验证预算与混合比可以共用一套域级信号。
- 静态权重对退火调度：WSD cooldown 阶段换配比（Day 10、Day 04）与 DoReMi 静态权重如何组合——是全程用 DoReMi 权重、cooldown 再切教材，还是 cooldown 的配比也用 excess loss 在 checkpoint 上现算，本篇未测。

## 思考题

1. excess loss 是代理 loss 减参考 loss。若参考模型换成强得多的模型（同尺寸但训得更久、或大一号），excess loss 的排序会怎么变？管线里参考模型应该代表「当前主模型」还是「目标上限」，两种选择分别对应什么配比语义？
2. Pile 上 DoReMi 把 arXiv 权重从 0.1052 砍到 0.0036 而 22 域 perplexity 全降。若 Jun 的退火混合里教材语料被 excess loss 建议砍到很低，你会接受还是设下限？判断依据应该看哪个量——教材域自身的 perplexity、下游数学分、还是 microanneal 净效应？
3. 1B 代理本身全输基线、产出的权重却仍让主模型 2 倍快。这说明权重质量与代理质量解耦到什么程度？若代理训练中途崩了或明显欠训，你凭什么判断它产出的权重还能用？

## 原文金句 (1-2句)

> "DoReMi improves average few-shot downstream accuracy by 6.5% points over a baseline model trained using The Pile's default domain weights and reaches the baseline accuracy with 2.6x fewer training steps."

> "Despite downweighting some domains, DoReMi improves log-perplexity on all domains."

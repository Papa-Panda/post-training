# Midtrain Day 03 — MegaMath: Pushing the Limits of Open Math Corpora

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-03-2026-megamath/

## 元信息
- Title: MegaMath: Pushing the Limits of Open Math Corpora
- Authors / Org: Fan Zhou, Zengzhi Wang, Nikhil Ranjan, Zhoujun Cheng, Liping Tang, Guowei He, Zhengzhong Liu, Eric P. Xing / LLM360、MBZUAI
- Link / arXiv: https://arxiv.org/abs/2504.02807
- Date of publication: 2025-04-03
- Tags: [midtrain, math-corpus, common-crawl, fasttext, minhash, dedup, synthetic-data, code, decontamination, scaling]

## 一句话总结
OpenWebMath 证明了数学网页数据有用，但只有 14.7B token；这篇把同一条路推到极限——99 个 Common Crawl 快照重抽、两阶段粗到精提取、MinHash 去重，再加代码召回与三类合成数据，拼出 371.6B token 的开源数学语料；15.1B 的精品子集 Web-Pro 在 55B 预算上打败 FineMath-4+，Llama-3.2-3B 续训 50B token 后 GSM8K 从 30.1% 涨到 56.2%、MATH 从 9.2% 涨到 25.1%。

<!-- viz:stats: 371.6B tokens | Web 263.9B + Code 28.1B + Synth 64.5B | Web-Pro 15.1B 精品子集 -->
<!-- viz:flow: 99 个 CC 快照 → 快抽 + fastText 粗筛 → MinHash 去重 → 精抽 trafilatura → fastText V2 二筛 → MegaMath-Web；Code / Synth 两路汇入 -->
<!-- viz:bars: 55B 预算 Core 平均分：Web-Pro 43.3 | FineMath-4+ 39.0 | FineMath-3+ 35.1 | OpenWebMath 26.6 -->
<!-- viz:vs: 两阶段粗到精 | 快抽先缩量、精抽只做候选 || 单阶段全量精抽 | 要么太慢、要么丢公式 -->

## 大纲

- 动机：专有语料 120B–1T token，开源只有 14.7B；OpenWebMath 的预筛太激进、通用提取器丢公式
- 三路并进：Web 重抽、Code 召回、Synthetic 合成，各自补什么短板
- Web 管线六步与两阶段提取的成本算术
- fastText 两代：分布漂移怎么被发现、OOD 评测集怎么建
- MinHash LSH 去重：公式、参数消融、与 SimHash 的取舍
- Web-Pro 精品子集：质量换数量的杠杆
- Code 召回：SLM 蒸馏打分、双分阈值、占比 ≤ 20% 的红线
- Synthetic 三路：QA 精修、代码翻译、图文码交错块（执行验证 + AST 预滤）
- 去污染：13-gram 精确匹配、12 个 benchmark、删约 0.01%
- 消融方法论：TinyLlama-1B proxy、5/15/55B 预算、Core/Ext 分组、后 5 个 checkpoint 平均
- 实验：55B 横向对比、Llama-3.2 规模验证
- 迁移：对 Jun 管线的启示，及昨天评估研究的对照

```mermaid
flowchart TB
    A[Common Crawl<br/>99 个快照 2014-15 至 2024-46] --> B[第一轮快抽<br/>Resiliparse + HTML 数学优化]
    B --> C[fastText V1 粗筛<br/>OpenWebMath 当正例种子]
    C --> D[MinHash LSH 去重<br/>r=11 b=10 t=0.75]
    D --> E[第二轮精抽<br/>trafilatura 重抽候选 HTML]
    E --> F[fastText V2 二筛<br/>LLM 标注 + CoT 正例 200 万种子]
    F --> G[MegaMath-Web<br/>263.9B tokens]
    G --> H[MegaMath-Web-Pro<br/>FineMath 分类器 + LLM 精修<br/>15.1B tokens]
    I[Stack-V2 代码<br/>11 个语言] --> J[SLM 召回<br/>教育分与数学分双 4 分以上]
    J --> K[MegaMath-Code<br/>28.1B tokens]
    G --> L[合成 QA + 代码翻译<br/>+ 图文码交错块]
    L --> M[MegaMath-Synth<br/>64.5B tokens]
    H --> N[MegaMath 371.6B<br/>Web + Code + Synth]
    K --> N
    M --> N
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 选源 / 数学语料的规模化续作。接 Day 02 的 OpenWebMath，同时是 synthetic-data 八步管线里“选源 + 合成”两步的参考实现。

- 接了哪条线：
  - OpenWebMath 线（Day 02）：同一条 Common Crawl 选源线，但本篇指出 Day 02 的预筛（按 HTML math 标签过滤）太激进，会漏掉大量数学文档；MegaMath 是它的规模化续作，Web 部分 14.7B → 263.9B，约 18 倍。
  - 其他数学语料线：MathPile（arXiv + 教材为主）、InfiMM-WebMath（数学文本配图）、FineMath（从 FineWeb 检索 + BERT 分类器筛清晰分步讲解）。55B 预算横向对比里 MegaMath-Web-Full 与 InfiMM 质量相当（Core 30.0 对 30.8），Web-Pro 43.3 超过 FineMath-4+ 的 39.0。
  - 专有规模锚点线：DeepSeekMath 120B token、Qwen2.5-Math 1T token——本篇开篇就拿这两个数当靶子，MegaMath 371.6B 是开源侧第一次在量级上接近专有语料。
  - 合成线：WebInstruct（从网页抽 QA 对）、MathCode-Pile / MathCoder2（图文码交错）、NuminaMath、OpenMathInstruct-2——MegaMath-Synth 把 QA 抽取、代码翻译、图文码交错三路收进同一个语料。
- 补了哪个短板：
  - Day 02 只给了“筛子”，没给“量”：14.7B token 训 1.4B 模型够，训 7B 以上的中训不够。本篇补的是规模——99 个快照全量重抽，而不是只用已公开的派生数据集。
  - 补了“代码”和“合成”两路：Day 02 是纯文本；本篇证明数学代码（PAL 解题）和合成 QA（结构化知识浓缩）是独立的增益来源，不是 Web 数据的附庸。
  - 补了“精品子集”这个档位：Web-Pro 说明同一批 Web 数据可以按质量切出两个档位，全量跑量、精品跑退火——这正是中训分阶段训练需要的产品形态。
- 替代/分叉/改进：
  - 对“预筛”这个动作是收敛与提纯：Day 02 用字符串/标签预筛求召回，本篇第一轮只用 fastText 粗筛、阈值放宽松，把激进过滤往后推——召回优先的立场没变，执行位置变了。
  - 对 ai-data 已读工作的实例化：FineWeb / RefinedWeb（Day 25）的通用管线、DoReMi（Day 31）的混合比思想、去污染（Day 30）的 13-gram 方法，在本篇里都有数学域的具体实现和数字。
- 和昨天评估研究的对照：本篇的消融方法论（TinyLlama-1B proxy、固定预算、Core/Ext 分组、后 5 个 checkpoint 平均）就是一份可抄的便宜代理评测模板；但昨天研究的提醒同样适用——固定配置的小模型 proxy 排名会随超参小改翻转，单一种子、单预算的消融要留心外推风险。

## 为什么今天读它

- Day 02 只讲了选源的五级筛子；MegaMath 是选源的 2025 年完全体，再加代码与合成三路合一，是八步管线里“选源 + 合成”两步的参考实现。
- 昨天的评估调研刚定下“只有对照训练能证明数据价值、microanneal 是最便宜的工具”——这篇的每一张消融表都是一次对照训练的示范：换一个管线决定、固定其他一切、看 Core/Ext 分数怎么动。读它等于读一份“怎么做消融”的实操手册。
- 对 Jun 的 arXiv 管线最直接的启示不在 Web 那 263.9B，而在 Web-Pro 15.1B 这个档位：精品子集 + 退火阶段，正好是昨天 Stage 计划里 microanneal 的候选 arm。

## 核心

### 1. 问题从哪来：规模与保真度的双重缺口

先摆两个数。专有侧：DeepSeekMath 用 120B token 数学语料，Qwen2.5-Math 用 1T token。开源侧：Day 02 的 OpenWebMath 只有 14.7B token。差的不只是量——开源管线还有两个结构性毛病。

第一，预筛太激进。Day 02 的预筛按 HTML 有没有 math 标签、tex 类名、LaTeX 符号来判断“这页可不可能含数学”。本篇指出，这种按标签的硬过滤会漏掉大量数学文档：很多数学内容根本不带 math 标签，公式藏在纯文本、图片 alt 文本、代码注释里。标签是充分条件，不是必要条件；拿充分条件当预筛，召回率先天受损。

第二，通用提取器丢公式。trafilatura、Resiliparse 这类通用工具提取时直接把 `<math>` 元素丢弃，公式要么消失、要么碎成乱码。Day 02 的解法是现挖 MathJax 定界符；本篇的解法是遍历 Resiliparse 解析出的 HTML DOM 树，在提取前先改写数学相关的节点，把公式统一转成 LaTeX 文本表示——提取器看到的已经是“公式友好”的 HTML。

所以本篇的任务陈述是：**在不丢公式的前提下，把数学网页数据的量做到专有语料的量级，同时把代码与合成数据也收进来**。371.6B 这个数就是答案的规模。

### 2. 第一性原理：语料是一张三路并进的表

记最终语料为 $D$ ，它由三路并进拼成：

$$D = D_{web} \cup D_{code} \cup D_{synth}$$

三路各自回答一个不同的反事实问题：

- $D_{web}$ ：“网上已经写好的数学，能捞出多少？”——存量挖掘，成本在提取与过滤，不在生成。
- $D_{code}$ ：“代码库里藏着的数学推理，能召回多少？”——代码是另一种数学载体，PAL 解题（用代码解数学题）直接受益。
- $D_{synth}$ ：“已有内容能不能改写增值？”——用强模型把网页内容重排成 QA、把非 Python 代码翻成 Python、把文本与代码交错打包，单位 token 的信息密度更高。

总量表（Llama-2 tokenizer 计数）：Web 263.9B（106.5M 文档）、Web-Pro 15.1B（15.0M 文档，是 Web 的子集、不另计）、Code 28.1B（13.4M）、Synth 64.5B（80.2M：翻译代码 7.2B、QA 7.0B、图文码交错块 50.3B），合计 371.6B、215.1M 样本。

关键洞察：三路不是按 token 量平权的。Web 占 71%，但 55B 预算的横向对比里 Web-Full 的 Core 平均分只有 30.0，低于 Web-Pro 的 43.3；Synth 只占 17%，但 QA 消融里 ELI5 + IC 提示词的 Core 达到 48.8。**量与质的兑换率在三路之间差了一个数量级**——这就是为什么语料要分档位、分阶段用，而不是一把梭。

### 3. Web 管线六步与两阶段提取的成本算术

Web 管线六步：取数 → 第一轮快抽 → fastText 粗筛 → 去重 → 第二轮精抽 → 二筛与后处理。核心设计是两阶段提取：

- 第一阶段用 Resiliparse 快抽：快、保真 HTML 元素多，但噪音也多。先用它把 99 个快照（2014-15 至 2024-46）的候选量缩下来。
- 第二阶段只对过筛的候选 HTML 用 trafilatura 精抽：慢、去噪激进，但只处理已缩量后的少数，成本可控。

消融表（15B 预算、2024 年一个快照，Core / Ext 平均分）：base 模型 11.2 / 14.7；原生 trafilatura（无 HTML 优化，直接丢 `<math>`）22.0 / 19.2；Resiliparse + HTML 优化 22.5 / 18.6；**trafilatura + HTML 优化 23.8 / 20.6**。

读这张表要注意两点。第一，HTML 优化本身值约 1.8 个 Core 点（22.0 → 23.8），说明“公式保真”不是玄学，是可量化的增益。第二，同样是优化过的 HTML，trafilatura 反而胜过 Resiliparse——因为 Resiliparse 保真过头、噪音也留下来了。快抽与精抽的取舍不是“谁更好”，而是“谁在哪个阶段更划算”：快抽赢在速度、精抽赢在去噪，两阶段各取所长。这与 Day 02 “成本递增、精度递增”的筛子排序是同一条原则，只是执行成了两轮提取。

### 4. fastText 两代：分布漂移是怎么被发现的

第一代 fastText（V1）用 OpenWebMath 当正例种子、随机网页当负例，在单个快照上开发时效果很好。但放大到全部 99 个快照后准确率下滑——不同年份、不同来源的网页分布在漂移，单快照训出的分类器把“某个快照的风格”也学进去了。

第二代（V2）的三处改动：

1. 从全部快照采样种子，不再只用一个快照。
2. 用 Llama-3.1-70B-Instruct 自动给文档打数学相关分（0–5 分制提示词），连同 CoT 数据一起并入正例集，种子扩到 200 万。
3. 超参与 DeepSeekMath 的 fastText 训练一致。

评测方法的教训更值得记：在分布内（ID）2 万样本上评，F1 轻松超过 90%，掩盖了分类器的真实水平。作者另建了一个分布外（OOD）评测集——从 MathPile 里采样 arXiv、StackExchange、维基、教材四类数据——OOD 平均 F1 从 81.8% 涨到 98.8%，这才证明 V2 真的变好了。

对 Jun 管线的直接启示：**ID 集上的高分会骗人**。如果管线要训“这段 arXiv 文字适不适合改写成教材”的分类器，评测集必须跨来源搭（arXiv / 讲义 / 论坛 / 教材各一类），只在 arXiv 上评等于没评。

### 5. 去重的第一性原理：MinHash LSH

去重用 MinHash 的局部敏感哈希（LSH）实现。记两篇文档的 Jaccard 相似度为 $S$ ，把哈希函数分成 $r$ 个桶、每桶 $b$ 个哈希函数，两篇文档落入同一桶的概率是：

$$P = 1 - (1 - S^{b})^{r}$$

这个公式就是去重的全部设计空间： $S$ 是文档本身的相似度， $b$ 与 $r$ 是你能调的旋钮。 $b$ 越大、 $r$ 越小，概率曲线在阈值处越陡——越像一个“相似度超过 $t$ 就判重复”的硬开关；反之曲线越平缓，误判越多。给定内存预算（ $b$ 与 $r$ 的乘积决定哈希表大小），目标是找一组参数，让 $P$ 在 $S$ 不超过 $t$ 时快速衰减到 0。

作者在排列数 110–128、阈值 t 取 0.70、0.75、0.80 里扫了一组配置，用 55B 预算的训练消融定胜负： $r = 11$ 、 $b = 10$ 、 $t = 0.75$ 最优，保留 26.0B token、Core 19.4 / Ext 17.5——在保住下游分数的前提下留下的 token 最多。注意 $r = 14$ 、 $b = 9$ 、 $t = 0.70$ 只留 16.0B、Core 掉到 17.3：阈值收得太紧，误删的代价直接体现在分数上。

与 Day 02 的 SimHash 0.7 对比：SimHash 是 64 位指纹 + 汉明距离，MinHash 是 Jaccard 相似度的无偏估计。两者都是文档级近去重，但 MinHash 的 $P$ 公式让“阈值陡峭程度”可以解析地调，SimHash 的阈值则更多靠经验。对数学内容还有一层未解问题：两篇讲同一道题的不同解法，字符差异大、语义重复，字符级去重删不掉——那是 SemDeDup / Vendi 那一级语义去重的活（ai-data 已读），本篇没碰。

### 6. Web-Pro：质量换数量的杠杆

Web-Pro 是从 MegaMath-Web 里再筛再精修的精品子集：先用 FineMath 分类器滤掉低质量文本，再用大模型做去噪与重组，产出 15.1B token。作者的定位写得很直白：高质量数据“不仅提升性能，而且成本更低”，特别适合中训或预算有限的后期阶段。

55B 预算横向对比的 Core 平均分：Web-Pro **43.3**、FineMath-4+ 39.0、Web-Top 50% 35.6、FineMath-3+ 35.1、InfiMM-WebMath 30.8、Web-Full 30.0、OpenWebMath 26.6。GSM8K 单项：Web-Pro 24.1%、FineMath-4+ 21.1%、OpenWebMath 8.7%。

这张表有两个读法。第一，Web-Pro 超 FineMath-4+ 约 4 个点，是“迄今最高质量”的出处。第二，同一批 Web 数据，精品子集（43.3）比全量（30.0）高 13 个点——**在固定预算下，质量比数量更值钱**。这对 Jun 的管线是直接的产品启示：arXiv 改写后的语料也该切两个档位，全量跑中训的量、精品子集留给退火；Web-Pro 本身就是昨天 Stage 计划里 microanneal 的一个现成候选 arm。

### 7. Code 召回：小模型蒸馏强模型的打分

代码路从 Stack-V2 出发，先限定 11 个语言（C、C#、C++、Go、Java、JavaScript、Python、R、Rust、Shell、SQL），再用小语言模型（SLM）召回数学相关代码。SLM 的训练数据来自强模型的打分：教育价值分与数学相关分，各 0–5 分。

消融结论两条（5B 预算）：

- 越严格越好：双分都 ≥ 4 时 PAL 平均分 19.5，对纯文本的 15.6；放宽到双分 ≥ 3，PAL 只有 16.1。严格过滤筛掉的量虽大，剩下的仍够训——质量门比数量重要。
- 占比有红线：代码占 20% 时 CoT 19.5 / PAL 18.4；拉到 33.3%，CoT 跌到 16.4。**代码占比 ≤ 20%**，与 DeepSeekMath 的配方一致。代码是调味品，不是主食。

### 8. Synthetic 三路：改写增值的三种形态

合成数据分三路，全部以 Web 或 Code 数据为原料：

- **QA 抽取精修**：从网页文档里识别并抽出问答对，再用 Qwen-2.5-72B-Instruct 与 Llama-3.3-70B-Instruct 两路精修，补全中间推理步骤。提示词消融（5B 预算）：FineMath-4+ Core 28.3、WebInstruct 34.6、普通提示词 39.2、ELI5 风格 41.3、**ELI5 + 信息完备 48.8**。两个发现：结构化（ELI5 风格）与信息完备各贡献一次跃升；QA 形态的数据单位 token 价值高于网页原文。
- **代码翻译**：用 Qwen2.5-Coder-32B-Instruct 或 Llama-3.1-70B-Instruct 把非 Python 代码零样本翻成 Python，扩充 Python 代码量。增益温和（PAL 19.5 → 20.6），是量上的补充，不是质上的跃升。
- **图文码交错块**：给定一篇文档，大模型生成标题、数学表达式、结果与对应代码的结构化块；执行验证保证代码能跑且输出符合预期；验证通过的块打包成一条训练样本。作者还补了原文没做的事：执行前先用抽象语法树（AST）预滤恶意代码，执行成功率 100%、无中途崩溃。full 版（不混文本）CoT 30.8 / PAL 46.5，远超纯代码的 18.8 / 19.5——交错形态本身就是增益来源。

一个诚实的提醒：QA 精修这路**没有验证门**——答案对不对，全靠 72B/70B 教师模型自身。图文码块有执行验证，QA 没有。Jun 管线的五类验证（SymPy、数值代入、模型互查、Lean、planted-error detection）正是补这一块的：教师模型改写完，验证器要独立验算。

### 9. 去污染：13-gram 精确匹配

去污染沿用标准做法：把评测题干与解答拼成整条样本，对 MegaMath 与 12 个下游 benchmark（GSM8K、MATH、MMLU、AIME 等）做 13-gram 精确匹配，命中即删。最终删掉约 0.01% 的文档。

与 ai-data Day 30 的去污染对照：方法同款（13-gram / 8-gram 是 Llama 3 与 GPT-3 的惯例），局限也同款——**改写过的污染抓不到**。一道 MATH 题换个叙述、换个数值，13-gram 就认不出来。Jun 的管线如果收录竞赛题改写版，去污染要补语义级匹配，不能只靠 n-gram。

### 10. 消融方法论：便宜代理评测的一份模板

开发期消融统一用 TinyLlama-1B 当 proxy：预算 5/15/55B token 三档、每训 1B token 评一次、10 个 benchmark 分 Core 组（5 个数学主任务，GSM8K、MATH 等）与 Extended 组（5 个间接相关，MMLU-STEM 等），CoT 与 PAL 两种评测方式，结果取后 5 个 checkpoint 的平均以压住波动。

这套方法论值得抄，也值得审。值得抄的是三点：固定预算、固定 proxy、固定评测分组——换一个管线决定只动一个变量，分数变化才能归因；后 5 个 checkpoint 平均是压方差的便宜手段。值得审的是两点：第一，昨天评估研究指出固定配置的小模型 proxy 排名会随超参小改翻转（Wang 等，ICLR 2026），本篇的消融全是单一种子、单配置，没有多种子复核；第二，消融预算只到 55B，而最终验证跑到 100B/50B——小预算上的排序能不能外推到大预算，本篇靠 Llama-3.2 的规模实验背书，但没有在同一配置下画出预算外推曲线。

## 实验：55B 横向对比与 Llama-3.2 规模验证

设置：横向对比统一在 55B token 预算内做 continued pretraining；规模验证在 Llama-3.2-1B 上训 100B token、3B 上训 50B token，混合配比沿用并调整 DeepSeekMath 与 Llemma 的配方。

横向对比（Core 平均分，55B 预算）：MegaMath-Web-Pro 43.3、FineMath-4+ 39.0、Web-Top 50% 35.6、FineMath-3+ 35.1、InfiMM-WebMath 30.8、Web-Full 30.0、OpenWebMath 26.6。结论：Web-Pro 是当时最高质量的开源数学语料；分数随筛选严格程度单调上升（Full 30.0 → Top 75% 31.4 → Top 50% 35.6 → Pro 43.3），说明 fastText 分数与下游质量确实对齐。

规模验证（CoT 平均分，5 个任务）：Llama-3.2-1B 从 22.3 → **42.2**（GSM8K 8.5% → 25.7%，MATH 4.6% → 9.5%）；Llama-3.2-3B 从 46.6 → **64.4**（GSM8K 30.1% → 56.2%，MATH 9.2% → 25.1%）。PAL 平均分：1B 从 9.9 → 29.7，3B 从 48.6 → 65.3。作者的总结是 CoT 提升 15%–20%。

结论的准确表述：**开源数学语料第一次在量级与质量上同时逼近专有路线**——371.6B 的量、Web-Pro 在 55B 预算上超 FineMath-4+ 约 4 个点、Llama-3.2-3B 续训后 GSM8K 翻近一倍。但要注意基线：Llama-3.2-3B 本身已训 14.8T token，MegaMath 是在它上面再续 50B；增益里有多少是“数学数据”，有多少是“再训 50B 本身”，本篇没有设“续训 50B 通用数据”的对照组——昨天的评估研究会把这记为一个缺失的基线 arm。

## 可迁移：嵌进八步管线的哪一步

- 主位是选源步 + 合成步：Web 六步管线是选源步的 2025 年完全体；Code 召回与 Synthetic 三路是合成步的参考实现。两阶段提取、fastText V2、MinHash 参数、Web-Pro 档位，阈值与配置都可以直接抄——但抄之前要先想清楚每一步在回答哪个反事实问题。
- 对 Jun 的 arXiv 数学论文管线，四个具体做法：
  1. **两阶段提取可以平移**：arXiv 论文是源码、不需要 HTML 优化，但从网页、讲义、知乎爬来的数学内容需要——先用快抽缩量，再用精抽提纯，成本排序与本篇一致。
  2. **OOD 评测集要跨来源搭**：fastText V2 的教训是 ID 集 F1 超 90% 会掩盖真实水平；管线的任何分类器（筛数学、筛可改写性）都要配 arXiv / 讲义 / 论坛 / 教材四源 OOD 集。
  3. **精品子集留给退火**：Web-Pro 模式 = 先用全量跑量、再用精品子集退火，与昨天的 microanneal 评估衔接——Web-Pro 本身就是一个候选 arm，退火预算 5B token 就能验出它值不值。
  4. **合成 QA 的提示词可抄**：ELI5 风格 + 信息完备，两步各贡献一次跃升；但要补本篇没有的验证门——改写完用 SymPy / 数值代入 / Lean 独立验算，不能只信教师模型。
- 一个提醒：本篇的“合成”与 Jun 管线的“教材化改写”不是一回事——本篇的合成是抽 QA、翻代码、打包图文码块，改的是形态；Jun 的改写是把论文扩写成教材，改的是知识组织。两者互补：教材化改写完的内容，也可以再抽一遍 QA。

## 疑问 / 下一步

- 371.6B 里 Web 占 263.9B，但 55B 预算下 Web-Full 的 Core 只有 30.0，远低于 Web-Pro 的 43.3：全量 Web 的边际价值到底在哪？是不是该直接只训 Web-Pro + 合成，把 Web-Full 降级成冷启动？
- fastText V2 靠 Llama-3.1-70B-Instruct 标注 200 万种子：教师模型的数学判断本身有多准？有没有像 MathScore 那样可验证的代理标签，而不是把教师的判断当 ground truth？
- 合成 QA 的 ELI5 + IC 在 5B 预算上 Core 48.8，但这是小预算 proxy 的结果；放大到 50B 以上还成立吗？昨天研究的 proxy 外推提醒在这里正好适用。
- 去污染只用 13-gram 精确匹配：改写过的 benchmark 题目漏网多少？Jun 的管线如果收录竞赛题改写版，语义级去污染怎么做？
- Llama-3.2 规模验证缺一个对照组：续训 50B 通用数据能涨多少？没有这个基线，56.2% 里数学数据的净贡献算不清楚。

## 原文金句 (1-2句)

> "MegaMath delivers 371B tokens with the largest quantity and top quality among existing open math pre-training datasets."

> "High-quality data not only enhances performance but also does so at a lower cost, making it ideal for continual pre-training, mid-training, or scenarios with limited budgets."

## 思考题（3 问）

1. 两阶段提取的本质是“便宜的粗筛先缩量、贵的精抽只做候选”——这个成本排序原则能不能搬到 Jun 管线的验证步？比如先用 SymPy 快验、再用 Lean 慢验，验证器的排序该怎么定？
2. Web-Pro 15.1B 在 55B 预算上打败 263.9B 全量 Web：如果把 Web-Pro 当作退火数据、Web-Full 当作中训数据，混合比和切换时机该怎么设计实验验证？（提示：昨天 Stage 计划里的 microanneal 就是现成的工具。）
3. fastText V2 的 OOD F1 从 81.8% 涨到 98.8%，靠的是“全快照采样 + LLM 标注 + CoT 正例”——如果 Jun 的管线要训一个“这段 arXiv 文字适不适合改写成教材”的分类器，正例、负例与 OOD 评测集该怎么搭？

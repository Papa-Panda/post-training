# Midtrain Day 02 — OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-02-2026-openwebmath/

## 元信息
- Title: OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text
- Authors / Org: Keiran Paster, Marco Dos Santos, Zhangir Azerbayev, Jimmy Ba / Toronto & Vector Institute, Cambridge, Princeton
- Link / arXiv: https://arxiv.org/abs/2310.06786
- Date of publication: 2023-10-10（NeurIPS 2023 MATH-AI workshop）
- Tags: [midtrain, data-curation, source-selection, math-corpus, common-crawl, latex, filtering, dedup]

## 一句话总结
Minerva 的 175 亿 token 数学网页数据不公开，而公开的网页数据集在预处理里把 LaTeX 公式全毁了；这篇从 Common Crawl 里手工搭了一条五级筛子管线，保住公式、筛掉垃圾，做出 147 亿 token 的开源数学语料，1.4B 模型只训 147 亿 token 就在数学困惑度上打败了训 3000 亿通用 token 的 Pythia。

<!-- viz:stats: 14.7B tokens | 6.3M 文档 | GSM8k 困惑度 1.9075 vs Pythia 1.9430 -->
<!-- viz:flow: Common Crawl 2370 亿页 → 预筛 → 提取 LaTeX → 三重过滤 → SimHash 去重 → 人工检查 → OpenWebMath -->
<!-- viz:bars: OpenWebMath GSM8k 困惑度 1.9075 | 混合 1.8968 | The Pile 2.2032 | Pythia-300B 1.9430 -->
<!-- viz:vs: MathScore 代理标签 | 用 LaTeX 存在与否当标签、去掉 LaTeX 当特征 || 直接分类 | 需要人工标注数学 / 非数学 -->

## 大纲

- 动机：Minerva 证明了数学网页数据有用，但数据不公开；公开数据集的提取流程丢公式
- 管线五级：预筛 → 提取（含 LaTeX）→ 过滤 → 去重 → 人工检查
- 提取：为什么 WET 不能用，LaTeX 在网上有 7 种编码方式，MathJax 定界符要现挖
- 过滤三件套：语言识别、MathScore 代理分类器、KenLM 困惑度
- 去重与人工检查：SimHash 0.7、域名黑名单
- 实验：1.4B 模型、147 亿 token，困惑度与准确率两张表
- 迁移：这是八步管线“选源”步的参考实现

```mermaid
flowchart LR
    A[Common Crawl<br/>2370 亿 HTML 页] --> B[预筛 prefilter<br/>tex 类 / math 标签 /<br/>LaTeX 符号 / MathScore 0.8]
    B --> C[提取 extraction<br/>Resiliparse + LaTeX<br/>7 种编码方式]
    C --> D[过滤 filtering<br/>fastText 语言 + MathScore<br/>+ KenLM 困惑度 > 15000 删]
    D --> E[去重 dedup<br/>SimHash 阈值 0.7]
    E --> F[人工检查<br/>域名黑名单]
    F --> G[OpenWebMath<br/>6.3M 文档 / 14.7B tokens]
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 选源 / 数学语料的开篇。接 ai-data 的数据线，同时是 synthetic-data 八步管线里“选源”这一步的第一个完整参考实现。

- 接了哪条线：
  - Minerva 线（Lewkowycz et al. 2022）：Minerva 用 175 亿 token 数学网页 + arXiv 微调 PaLM，MATH 上大幅领先，证明了数学网页数据是推理能力的关键原料；但 Math Web Pages 数据集从未公开。本篇就是它的开源复刻，147 亿 token，只比 Minerva 少 28 亿。
  - ProofPile 线（Azerbayev et al. 2023）：ProofPile 是 142 亿 LLaMA token 的数学文本，来源是 arXiv、Stack Exchange、ProofWiki、维基、公开书籍；OpenWebMath 与它规模相近但重叠极小——一个是“论文 + 论坛精选”，一个是“全网数学页”，两者互补，50/50 混合的效果最好。
  - 通用网页管线线：C4、RefinedWeb、CCNet、The Pile 都是 Common Crawl 三件套（提取 → 过滤 → 去重）；本篇照搬骨架，但每一步都为数学改过——提取要保 LaTeX，过滤要认数学，去重要防公式重复。
- 补了哪个短板：
  - 公开数据集的提取流程（WET、jusText、Trafilatura）把公式当噪音丢掉或打碎：Common Crawl 存的是跑 JavaScript 之前的原始 HTML，MathJax 公式只以原始定界符文本存在，不现挖定界符就提取不到。本篇补的是“数学符号是内容、不是装饰”这一层。
  - Llemma / DeepSeekMath（ai-data 已读，只作引用）站在 OpenWebMath 这类语料的肩膀上：Llemma 用 ProofPile + OpenWebMath 续训，DeepSeekMath 用 1200 亿 token 数学语料；没有选源这一步，后面的续训无米下锅。
- 替代/分叉/改进：
  - 对“质量过滤”这个动作是收敛与提纯：GPT-3 式分类器（维基当正例）认的是“像不像百科”，MathScore 认的是“像不像数学”——标签来自 LaTeX 命令本身，不用人工标注，是远监督（distant supervision）的一次干净示范。
  - 后来的 MegaMath、Nemotron-CC-Math、FineMath 把这条路规模化（上千亿 token、更激进的过滤），但五级筛子的骨架没变；本篇是骨架的出处。

## 为什么今天读它

- 直接回答 Jun 的管线问题：八步管线第一步“选源”到底怎么做？这篇是唯一一份把每一步的阈值、工具、取舍都写出来的数学选源实操手册——预筛阈值、MathScore 的两个阈值、困惑度 15000、SimHash 0.7，全是能直接抄的数字。
- midtrain 系列的第二块拼图：Day 01 讲改写（把数据投影到 base 分布上），今天讲选源（数据从哪来、怎么筛）。改写再好也救不回选源阶段丢掉的内容；选源的召回率是整条管线的上限。

## 核心

### 1. 问题从哪来：数学 token 稀缺，丢一个少一个

先摆共识：Minerva 之后没人怀疑数学网页数据有用，怀疑的是“开源社区拿得到吗”。公开的 Common Crawl 派生数据集（C4、The Pile、RefinedWeb）有两个毛病：第一，提取时把 LaTeX 公式弄丢——WET 是预提取的纯文本，公式早被当成乱码去掉了；第二，过滤是通用质量过滤，不认数学。

更深的约束是数学内容在全网的占比极低。Common Crawl 有 2000 亿页以上的 HTML，数学文档是其中的极小一部分；筛子的每一级都在做减法，最后只剩 630 万篇。筛子太松，垃圾进训练集；筛子太紧，数学内容被误删——而数学 token 稀缺，误删的代价比误留大。作者的立场写得很明确：宁可留少量高质量非数学文档，也不要误删数学内容。选源的第一性原理是：**召回优先，精度靠后补**——因为后处理（改写、验证、过滤）能删垃圾，但删掉的原文找不回来。

### 2. 第一性原理：选源是一串反事实筛子

记原始语料为 $D_0$ ，最终数据集为 $D_5$ 。管线是五个函数的复合：

$$D_5 = f_5 \circ f_4 \circ f_3 \circ f_2 \circ f_1 (D_0)$$

每一级回答一个不同的反事实问题：

- $f_1$ 预筛：“这页有没有可能含数学？”——只求高召回，用最便宜的信号（字符串、标签、符号）先把 2370 亿页砍到可处理量。
- $f_2$ 提取：“这页的数学内容长什么样？”——把公式从 HTML 里捞出来，变成 LaTeX 文本。
- $f_3$ 过滤：“这篇像不像数学、像不像人话？”——语言 + 内容 + 质量三道关。
- $f_4$ 去重：“这篇我见过吗？”——近重复文档只留一份。
- $f_5$ 人工检查：“域名本身可不可信？”——人的先验兜底。

关键洞察：筛子是**按成本递增、精度递增**排的。便宜的粗筛在前（字符串匹配几乎零成本），贵的精筛在后（分类器、困惑度、人工只看过筛后的少数）。这个排序本身就是答案——如果把 KenLM 困惑度放在第一级，算力直接爆炸；如果把预筛放在最后，它省不下任何算力。管线设计的第一性原理是成本与精度的单调配对。

### 3. 提取：LaTeX 是内容，不是装饰

为什么不能直接用 WET 或 Trafilatura？Common Crawl 存的是 JavaScript 执行前的原始 HTML，而网上绝大多数公式是 MathJax 写的：作者在 HTML 里写 `$...$` 或 `\(...\)` 这样的原始定界符，浏览器加载 MathJax 脚本后才渲染成公式。WET 里没有渲染后的公式，只有原始文本——通用提取器要么把定界符当噪音删掉，要么把公式拆碎。

本篇的解法是现挖定界符：先搜页面是否引入 MathJax 脚本，再用正则找 MathJax 配置函数调用，抠出该页面用的定界符，加入默认定界符表，然后把定界符之间的内容当 LaTeX 提取。光这一步还不够，作者筛了一批含 `\frac` 的页面，数出网上 LaTeX 一共有 7 种编码方式：equation / align 环境、tex 类元素的 alttext、codecogs 图片 URL 里的公式、WordPress 插件、带 annotation 的 `<math>` 标签、MathML（用样式表转 LaTeX）、MathJax 定界符文本。通用工具只处理其中一两种，剩下五种全丢。

提取还用了两个小花招：一是基于 Resiliparse（Cython 写的 HTML 解析库，比 jusText 快得多）自研提取，二是**随机化提取参数**——随机选纯文本还是 Markdown 格式、随机调 boilerplate 阈值，给数据集加多样性。同样的页面在不同随机种子下产出略有不同的文本，这是一种廉价的数据增强。

### 4. 过滤三件套：语言、MathScore、困惑度

过滤按顺序三关：

第一关 fastText 语言识别，只留英文——因为后面的分类器和困惑度模型都是英文优化的。

第二关 MathScore，本篇最漂亮的一个设计。问题：怎么判断一篇没提取到 LaTeX 的文档是不是数学？直接人工标注太贵。解法是**代理标签（proxy label）**：取几十万篇已提取的文档，标签 $y = 1$ 当且仅当文档含 top-100 常见 LaTeX 命令之一；然后把文档里的 LaTeX 代码全部删掉，只用剩下的自然语言词训练一个 fastText 分类器，学 $P(y = 1 \mid \text{词})$ 。分类器被迫学“哪些词经常出现在公式附近”——定理、证明、引理、积分这类词——而不是直接抄 LaTeX 符号。人工检查发现 MathScore 低于 0.2 的内容几乎不含可用数学。

阈值是不对称的：已提取到 LaTeX 的文档，MathScore 超过 0.17 就留（公式本身已是强证据）；没提取到 LaTeX 的，超过 0.8 才留（纯靠文字证据，要求高得多）。这是一个贝叶斯直觉的工程化：先验证据越强，后验阈值越低。

第三关 KenLM 困惑度：用 ProofPile 训一个 5-gram 语言模型，给每篇文档打困惑度，超过 15000 的删掉。15000 是个极松的阈值——正常英文文本的困惑度是几十到几百的数量级——它只删极端垃圾（乱码、重复字符、机器生成的无意义文本），不碰正常内容。作者在这里再次贯彻召回优先：困惑度关只负责兜底，不负责精选。

### 5. 去重与人工检查：SimHash 0.7 + 域名黑名单

去重用 text-dedup 的 SimHash 实现，阈值 0.7。SimHash 把文档映射成 64 位指纹，海明距离近的算近重复；0.7 的相似度阈值足够删掉“略有改动的重复文档”（比如同一论坛帖子被多次爬取、带不同导航栏的同一页面），又不会误删内容相近但不同的数学讨论。注意这是文档级近去重，不是段落级——CCNet 的段落级去重能删 boilerplate，但本篇的 boilerplate 已在提取阶段处理，没必要再做一次。

最后一关是人工：看文档数最多、字符数最多、最长的文档所在的域名，拉黑低质量或明显非数学的域名，并加规则删用户主页、摘要托管站、搜索结果页。机器筛子再精，也筛不掉“域名本身就不产数学”这类先验信息——人的领域知识在这里是最后一道、也是最便宜的过滤器（只看头部域名就能覆盖近半字符：前 100 个域名占全部字符的 46%）。

成分结果：131,206 个域名；stackexchange.com 占文档数的 17.99%、字符数的 9.55%；文档类型论坛 40%、教育 21%、参考 16%、论文 12%、博客 6%；主题以数学为主，物理、计算机、统计、化学、经济分其余，12% 不归入任何一类。

## 实验：147 亿 token 打败 3000 亿通用 token

设置：1.4B 模型，Pythia 的架构与超参，batch size 100 万 token，每种数据集各训 147 亿 token（恰好一个 epoch），对照组是训了 3000 亿 token The Pile 的 Pythia 1.4B（20.4 倍 token 量）。评测用困惑度（在小模型上比准确率更平滑）加少量准确率任务。

表 1，GSM8k 困惑度：The Pile（147 亿） 2.2032，ProofPile 2.2350，OpenWebMath **1.9075**，50/50 混合 **1.8968**，Pythia（3000 亿） 1.9430。MATH-Prealgebra 困惑度：1.9127 / 1.7370 / 1.6285 / **1.6055** / 1.7117。OpenWebMath 单独训已经赢了 20 倍 token 的 Pythia，混合最好——两个数学源重叠极小，互补。

表 2，MATH Algebra-Easy 准确率：The Pile 2.81%，ProofPile 2.81%，OpenWebMath **5.62%**，混合 5.06%，Pythia 3.93%；maj@16：3.93% / 3.93% / 9.55% / **10.11%** / 5.62%。LILA multiarith：9.77% / 8.04% / 16.67% / 13.22% / **21.80%**——Pythia 在这里仍是最好的，提醒我们通用数据里的代码能力（LILA 要写程序解题）不是纯数学语料能替代的；混合的 LILA 反而低于纯 OpenWebMath，混合比不是单调的。

结论的准确表述：**每 token 的价值**，不是总 token 量，决定了数学能力。147 亿数学 token > 3000 亿通用 token，差的是 token 的领域密度，不是模型或训练方法。

## 可迁移：嵌进八步管线的哪一步

- 主位是选源步：五级筛子就是选源步的参考实现，阈值可以直接抄——预筛 MathScore 0.8、有 LaTeX 时 0.17、无 LaTeX 时 0.8、KenLM 困惑度 15000、SimHash 0.7。但抄之前要先想清楚每一步在回答哪个反事实问题，阈值是召回与精度的交易点，不是魔法数字。
- 对 Jun 的 arXiv 数学论文管线，三个具体做法：
  1. **MathScore 的代理标签法可以直接复用**：arXiv 论文天然带 LaTeX 源码，标签 $y$ 就是“是否含 top-100 LaTeX 命令”，特征去掉 LaTeX 后训练，得到一个“这段文字像不像数学”的打分器——用来筛 arXiv 之外爬来的网页、博客、讲义，比关键词匹配准得多。
  2. **召回优先的立场要写进管线原则**：选源阶段误删的论文找不回来，而垃圾可以在改写步（Day 01 的投影采样自带验证门）和验证步（SymPy、Lean）再删。选源筛子宁松勿紧，精度留给后面更便宜的验证器。
  3. **去重粒度要分层**：文档级 SimHash 防整篇重复，但教科书改写后，同一证明的不同改写版会在语义上重复——那是 SemDeDup / Vendi 那一级的语义去重（ai-data 已读），不是 SimHash 的活。两级去重不要混成一级。
- 一个提醒：本篇是英文-only、不要图、只要文本。Jun 的管线如果收中文数学内容（知乎、中文教材），fastText 语言识别和 KenLM 困惑度模型都要重训，MathScore 的 top-100 LaTeX 命令倒是语言无关，可以直接复用。

## 疑问 / 下一步

- 困惑度阈值 15000 松到几乎不删东西：如果把它收紧到比如 1000，数学困惑度会更好还是更差？作者自己在结论里留了口子——“未来工作可以探索更激进的过滤”。激进过滤的收益曲线没画出来，这是选源步最大的未解参数。
- SimHash 0.7 是字符级相似度：两篇讲同一道题的不同解法，字符差异大、语义重复，SimHash 删不掉；反过来同一证明换个符号重排，字符相似度高、可能被误删。数学去重的正确粒度到底是字符、公式结构还是语义？
- LILA 上 Pythia 仍赢：数学语料 + 代码语料的混合比，在 mid-training 阶段的最优值是多少？本篇只试了 50/50 一个点，混合比消融是管线下一步要补的实验。

## 原文金句 (1-2句)

> "We prefer having a small percentage of non-mathematical but high quality documents in the dataset rather than removing them and potentially losing relevant mathematical content."

> "Models trained on 14.7B tokens of our dataset surpass the performance of models trained on over 20x the amount of general language data."

## 思考题（3 问）

1. 选源筛子的每一级都在做减法，但减法的顺序（成本递增、精度递增）本身有没有反例？如果把最贵的验证器（比如 Lean）提前到选源阶段，管线会变好还是变慢？
2. MathScore 的代理标签法里，标签来自 LaTeX 命令、特征去掉 LaTeX——如果反过来，标签来自人工标注、特征保留 LaTeX，分类器会学到什么？为什么作者的选择更适合“筛出没公式的数学内容”这个目标？
3. 对 Jun 的 arXiv 管线：选源步的召回优先原则，与去污染（decontamination，删掉与评测集重叠的内容）之间有没有冲突？去污染要求宁可误删，召回优先要求宁可误留，两者怎么在同一条管线里共存？

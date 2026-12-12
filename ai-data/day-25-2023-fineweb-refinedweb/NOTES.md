# Day 25 — FineWeb: Decanting the Web for the Finest Text Data at Scale（对照 RefinedWeb）

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-25-2023-fineweb-refinedweb/

- 子脉络：预训练/合成线（端到端网页语料瀑布）
- 出处：Penedo et al.，2024，arXiv:2406.17557（对照 RefinedWeb，arXiv:2306.01116）
- 链接：[https://arxiv.org/abs/2406.17557](https://arxiv.org/abs/2406.17557)

## 为什么读

Day21→24 完成了合成扩量、复杂度演化、少量策展、语义去重，今天补预训练数据工厂本身：原始网页怎样经可复现门禁变成万亿 token 级训练池。FineWeb 把 RefinedWeb「只靠高质量 Common Crawl 也能训练强模型」的路线扩展为 15T-token、可复现且经消融验证的管线，把「过滤规则清单」升级为可审计的数据配方。

## 大纲

- 问题：只报 token 规模不足以定义高质量 web corpus；RefinedWeb 的根本问题是流程不可复现、增益无法归因到具体哪一级过滤。
- 贡献：15T-token 网页语料 + 完整开源管线，每一级过滤都做成可消融、可复现的步骤，数据决策由小模型训练评测验证而非当常识。
- Gate 1 URL 黑名单过滤：先在 URL 层删已知低质 / 违规来源。
- Gate 2 正文抽取：用 trafilatura 抽正文，弃用 WET 现成文本。
- Gate 3 语言识别：fastText 英文分数 > 0.65，这是单步削减最大的一级。
- Gate 4 Gopher 启发式质量规则：文档词数、平均词长、符号比、项目符号行占比、字母词占比等。
- Gate 5 C4 规则及 FineWeb 自定义行级过滤：在行粒度再删模板化 / 低质行。
- Gate 6 MinHash 近重复去重：5-gram；关键选择是按每个 dump 分片独立去重、不做全局去重，用全局最优换可扩展和增量更新。
- Gate 7 PII 匿名化：正则处理邮箱 / IP 等个人信息。
- 每级审计三件事：保留率、被删集的分层抽样快照（可回溯）、小模型消融结论（删掉这一级下游变好还是变坏）；误杀率靠被删集抽检估计。
- 派生集 FineWeb-Edu：用合成标注训练教育价值分类器切尾，得到约 1.3T tokens——模型打分切尾，与 Llama3 质量分类器同构，区别只在标注来源。
- 去重定位：FineWeb 的 MinHash 是词面文档级近重复；组合顺序应是词面 MinHash 先行（便宜，先删硬重复），Day24 SemDeDup 后行（贵，只删语义重复），反过来会把 embedding 预算浪费在硬重复上。
- 质量消融是分水岭：FineWeb 每一级有公开的小模型消融曲线，D4 用下游任务验证语义去重阈值，Llama3 只公布最终配方无法归因——差别不在步骤多寡，在每一步有没有公开的保留 / 回滚证据。
- 局限（迁移视角）：高分过滤器最容易系统性删掉难例、长解法和非模板化解法，这在网页语料里是特性，搬到 RL 题池就是事故；按 dump 分片去重放弃了跨分片的全局去重最优。

## 流程图

```mermaid
flowchart TD
    A[Common Crawl 原始网页] --> B[URL 黑名单过滤]
    B --> C[trafilatura 正文抽取]
    C --> D[fastText 语言识别英文分数大于 0.65]
    D --> E[Gopher 启发式质量规则]
    E --> F[C4 与自定义行级过滤]
    F --> G[按 dump 分片 MinHash 近重复去重]
    G --> H[PII 正则匿名化]
    H --> I[15T tokens FineWeb 语料]
    I --> J[教育价值分类器切尾得 FineWeb-Edu]
    B -.每级记录保留率与消融.-> K[小模型训练评测验收]
    E -.每级记录保留率与消融.-> K
    G -.每级记录保留率与消融.-> K
```

## 思考题

1. FineWeb 从 Common Crawl 到 15T-token 语料依次经过哪些 data gates？URL、语言、文本质量、重复与个人信息等过滤分别改变了什么，应该记录哪些保留率和误杀率？
2. 对比 Day24 D4 与 Day07 Llama3：FineWeb 的去重粒度、去重时机和质量消融，如何与 D4 的语义去重/多样化剪枝组合，哪些步骤与 Llama3 的闭源五级过滤可以一一对应？
3. 迁移到 coding / SFT / RL data 时，怎样建立“规则或模型过滤器 → 小规模训练/评测 → 保留或回滚”的可审计闭环，避免高分过滤器把长尾、难例或新颖解法一起删掉？

## 问答补充（2026-10-02）

**Q1：FineWeb 从 Common Crawl 到 15T-token 语料依次经过哪些 data gates？每级应记录什么？**

答：顺序是 URL 黑名单过滤 → trafilatura 正文抽取（弃用 WET 现成文本）→ fastText 语言识别（英文分数 > 0.65，这是单步削减最大的一级）→ Gopher 启发式质量规则（文档词数、平均词长、符号比、项目符号行占比、字母词占比）→ C4 规则及 FineWeb 自定义行级过滤 → MinHash 近重复去重（5-gram；关键选择是按每个 dump 分片独立去重、不做全局去重，用全局最优换可扩展和增量更新）→ PII 正则匿名化（邮箱/IP）。每一级至少记录三件事：保留率、被删集的分层抽样快照（可回溯）、以及小模型消融结论（删掉这一级，下游指标变好还是变坏）。误杀率靠被删集抽检估计。RefinedWeb 的根本问题就是流程不可复现、增益无法归因到具体哪一级；FineWeb 的主要贡献恰是把每一级都做成可消融、可复现的开源管线。派生集 FineWeb-Edu 再用合成标注训练教育价值分类器切尾，得到约 1.3T tokens。

**Q2：对比 Day24 D4 与 Day07 Llama3：去重粒度、时机与质量消融如何对应？**

答：粒度是三层递进：FineWeb 的 MinHash 是词面文档级近重复；D4 的 SemDeDup 是 embedding 语义级（改写过的近义重复也能抓），再叠加原型重采样把簇分布拉平（多样化）；Llama3 是 URL 级 + 文档级 + 行级 MinHash 多层词面去重，粒度最细但仍停在词面。时机上，FineWeb 按 dump 分片去重、与增量更新兼容；D4 是全语料离线聚类后簇内剪枝，计算贵、偏一次性；Llama3 的去重在配比与高质量域上采样之前完成，与 mixture 决策耦合。组合顺序应是词面 MinHash 先行（便宜，先删硬重复），SemDeDup 后行（贵，只删语义重复），反过来会把 embedding 预算浪费在硬重复上。质量消融是三者真正的分水岭：FineWeb 每一级都有公开的小模型消融曲线，D4 用下游任务验证语义去重阈值，而 Llama3 只公布最终配方（启发式 + 质量分类器 + 领域分类），无法归因——差别不在步骤多寡，在每一步有没有公开的保留/回滚证据。Llama3 的质量分类器与 FineWeb-Edu 的教育分类器同构，都是模型打分切尾，区别只在标注来源。

**Q3：迁移到 coding / SFT / RL data 的可审计闭环怎么建？**

答：五件套：1）过滤器注册表：规则与分类器全部版本化，记录每级输入/输出量、保留率与被删样本快照，数据集内容寻址、可回滚。2）被删集审计：固定比例抽检被删集估计误杀率；coding 有执行真值，误杀率就是被删集中本可通过测试的题占比，这是任何分类器分数都给不了的信号。3）小规模 A/B 门：过滤器变更先 shadow 训练（小模型、小步数、固定评测集），指标不升即回滚，禁止凭分数好看直接全量。4）长尾保护：按难度与来源分层设保留配额——高分过滤器最容易系统性删掉难例、长解法和非模板化解法，这在网页语料里是特性，搬到 RL 题池就是事故；删除要求双信号（分类器低分且执行失败或规则命中），单信号只降权、不删除。5）上线后持续监控长度、来源、难度分布漂移，并定期重跑被删集回归。

## 问答补充（2026-11-22）

**mid-training 数学语料管线：SFT 语料生成论文总结 + 六处改进（跨 Day 19 / 24 / 25 等）**

**问题（用户，11:53 PST）**：总结下 SFT 语料生成的论文。

**问题（用户，11:54 PST）**：我现在在搞 mid-train 数学语料，不太确定我现在的做法是否能有别的改进。

**核心答案**：两问相隔 26 秒，助手合并一次回答。先对齐现状——把数学研究论文转成 textbook 式内容做 mid-training，合作方 Shuchao Bi，质量关五类 QA（SymPy、数值代入、模型交叉、Lean、故意放错测检出率）。六处可抠的方向：

1. **选源**：加教育价值分类器（FineWeb-Edu 思路，按定理密度、证明完整度、符号内容占比打分，只转高分区）；或用小模型跑 selective language modeling 式打分（Rho-1 思路），只保留对目标能力"可学"的部分。
2. **转换**：输出格式锁死成固定结构——定义 → 直觉 → 定理 → 证明梗概 → 例题 → 习题；定理和证明核心步骤尽量贴原文，只扩写解释性文字。
3. **去重和去污染**：同一条定理从不同论文转出来，n-gram 去重抓不住，语义去重（SemDeDup 那套，Day 24）才抓得住；去污染对着 GSM8K / MATH / AIME 做 n-gram + embedding 两层，别等训完才发现分数是漏的。
4. **验证**：五类 QA 再加两道——往返一致性（从生成的教材内容自动出习题，用独立模型解，答案对不上就把那段教材打回）；多样性尺子（整个语料算一个 Vendi 分数，Day 19，看覆盖是不是塌到几个热门方向上了）。
5. **混合比**：数学教材 : 通用数据的比例、退火阶段怎么收尾，先做小规模消融（30% / 50% / 70% 三档），用固定评测套件看曲线再定全量。Llemma、DeepSeekMath 的经验都是配比错了，单篇质量再好也救不回来。
6. **评估**：便宜的代理评估先行——held-out 数学文本的 perplexity、base 模型 few-shot MATH/GSM8K、"教材续写"探针（给定义让模型补定理陈述）；小规模跑通了再放大。

**后续（未定）**：助手问选源、转换、验证、混合这四段里哪段最没把握、往那段深挖；用户未直接回答，随后只要求重印带阅读版链接（见下一条）。

**问题（用户，15:00 PST）**：重新打印上面这些，相应的文章给一个 GitHub 阅读版链接。

**核心答案**：重印六条，每条附链接，并说明 repo 里有阅读版的只有三篇（Vendi、SemDeDup、FineWeb），Llemma、DeepSeekMath、Rho-1 在 repo 里没有，给 arXiv 原文链接：

- FineWeb / RefinedWeb（最接近 FineWeb-Edu 的 repo 内阅读版）：[Day 25 阅读版](https://papa-panda.github.io/post-training/ai-data/day-25-2023-fineweb-refinedweb/)
- Rho-1（repo 里没有阅读版）：[arXiv:2404.07965](https://arxiv.org/abs/2404.07965)
- SemDeDup / D4：[Day 24 阅读版](https://papa-panda.github.io/post-training/ai-data/day-24-2023-semdedup-d4/)
- Vendi Score：[Day 19 阅读版](https://papa-panda.github.io/post-training/ai-data/day-19-2023-vendi-score/)
- Llemma（repo 里没有阅读版）：[arXiv:2310.10631](https://arxiv.org/abs/2310.10631)
- DeepSeekMath（repo 里没有阅读版）：[arXiv:2402.03300](https://arxiv.org/abs/2402.03300)

**关联**：Day 19 Vendi Score、Day 24 SemDeDup / D4、Day 25 FineWeb / RefinedWeb；repo 外：Rho-1（arXiv:2404.07965）、Llemma（arXiv:2310.10631）、DeepSeekMath（arXiv:2402.03300）。

## 与其他篇的接口

- 接线：Day19 Vendi（度量）→ Day24 D4（语义去重流程）→ Day25 FineWeb（端到端瀑布）；把 Day07 Llama3、Day14 StarCoder2、Day16 Qwen2.5-Coder 里分散的工业清洗步骤组织成可复现、可消融的数据瀑布。
- vs Day24 D4：D4 深挖 semantic dedup / diversification，FineWeb 覆盖端到端网页语料生产；组合为「规模过滤瀑布 + 语义去重 / 覆盖审计」，词面 MinHash 先行、SemDeDup 后行。
- vs Day07 Llama3：FineWeb 是公开可复现的 web-only 对照组，每级过滤的边际收益可见；Llama3 是 URL 级 + 文档级 + 行级 MinHash 多层词面去重、粒度最细但仍停在词面，且去重与 mixture 决策耦合、配方不可归因。
- 数据配比层：FineWeb 补的是配比决策的上游——每级保留率与消融决定各域进池的量，FineWeb-Edu 的教育价值切尾（15T→1.3T）本质是配比层的一次模型化选择；mid-training 混合比（数学教材 : 通用数据）应同样先小规模消融再定全量，配比错了单篇质量再好也救不回来。
- 迁移到 coding / SFT / RL：过滤器注册表版本化 + 被删集审计（coding 有执行真值，误杀率 = 被删集中本可通过测试的题占比）+ 小规模 A/B 门（shadow 训练，指标不升即回滚）+ 长尾保护（按难度与来源分层保留配额，删除要求双信号）+ 分布漂移监控。

<!-- viz:stats: 15T tokens | 可复现 | 消融验证 -->
<!-- viz:flow: URL过滤 → 语言识别 → 重复控制 → 质量评测 -->

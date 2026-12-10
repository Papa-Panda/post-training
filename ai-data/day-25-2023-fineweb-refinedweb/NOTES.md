# Paper 模板 - Day 25

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-25-2023-fineweb-refinedweb/

> 自动生成骨架 2026-08-25，基于 PAPER_TEMPLATE.md，纯 Data 视角；算法只一句带过，不在本轨道展开。

## 元信息
- Title: FineWeb: Decanting the Web for the Finest Text Data at Scale（对照 RefinedWeb）
- Authors / Org: Penedo et al. / Hugging Face（RefinedWeb: Penedo et al. / Technology Innovation Institute）
- Link / arXiv: https://arxiv.org/abs/2406.17557
- Supporting paper: https://arxiv.org/abs/2306.01116
- Date of publication: 2024-06-25
- Tags: [pretraining, web-data, data-curation, filtering, deduplication, quality, scale]
- Folder: day-25-2023-fineweb-refinedweb
- GitHub: https://github.com/Papa-Panda/post-training/tree/master/ai-data/day-25-2023-fineweb-refinedweb

## 一句话总结
FineWeb 把 RefinedWeb 开创的“只靠高质量 Common Crawl 也能训练强模型”路线扩展为 15T-token、可复现且经消融验证的网页语料管线，用 URL/文本过滤、语言识别、重复控制和质量评测把“过滤规则清单”升级为可审计的数据配方。


<!-- viz:stats: 15T tokens | 可复现 | 消融验证 -->
<!-- viz:flow: URL过滤 → 语言识别 → 重复控制 → 质量评测 -->

## 和之前工作的关系

> 知识图谱位置：大规模预训练过滤主干；接 Day24 D4 的“去重且保覆盖”，并把 Day07 Llama3、Day14 StarCoder2、Day16 Qwen2.5-Coder 里分散的工业清洗步骤组织成可复现、可消融的数据瀑布。

- **接了哪条线：**接 Day24 D4 / Day19 Vendi 的 dedup-diversity 线，也回接 Day07 Llama3 的网页预训练瀑布与 Day14 StarCoder2 的规则化 code curation。
- **补了哪个短板：**Day24 重点解释“怎样删语义重复并保多样性”，但没有给出从原始 Common Crawl 到训练语料的完整、可审计 web pipeline；FineWeb 补上逐步过滤、去重位置、质量代理和消融评测。
- **替代 / 分叉 / 改进：**它不是替代 D4，而是上层系统化配方；相对 RefinedWeb，它把管线设计选择和过滤步骤做了更细的消融，强调每个数据决策都要由小模型训练评测验证，而不是把规则当常识。
- **对之前 Day X 的直接对比：**vs Day07 Llama3，FineWeb 更像公开可复现的 web-only 对照组，便于看清每级过滤的边际收益；vs Day24 D4，D4 深挖 semantic dedup / diversification，FineWeb 覆盖端到端网页语料生产，两者应组合为“规模过滤瀑布 + 语义去重/覆盖审计”。

## 为什么今天读它

Day21→24 已完成“合成扩量 → 复杂度演化 → 少量高质策展 → 语义去重与多样化剪枝”，今天补齐预训练数据工厂本身：原始网页怎样经过可复现的门禁变成万亿 token 级训练池。对 coding data，可直接借鉴规则分层、去重顺序、每一步保留率与小规模训练消融；对 SFT / RL data，则可迁移“每个过滤器都必须用下游质量曲线验收”的方法，而不是照搬网页规则。本文只讨论数据获取、过滤、去重、质量与评测，不展开训练算法。

## 今天的 3 问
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

## 核心
1. **Motivation**: [待读后填写] 为什么仅报告 token 规模不足以定义高质量 web corpus？RefinedWeb 留下了哪些可复现性与过滤归因问题？
2. **Data Pipeline**: [待读后填写] Common Crawl 获取 → URL/语言/文本质量过滤 → 重复控制 → 数据混合与质量评测 → 发布数据集；记录每级输入、输出、保留率和失败样本。
3. **Key Tricks**: [待读后填写] 只记 data 细节：过滤规则、阈值、去重范围/顺序、质量分类器、抽样与消融设计；不展开 optimizer 或训练算法。
4. **Results**: [待读后填写] 只记录数据规模、保留率、污染/重复变化、与 RefinedWeb/C4 等数据集的控制变量评测及计算成本。

## 可迁移
- 对你现在 coding data 工作的 1-2 个直接可试的点：[待读后填写]
- Infra 视角：可扩展性 / 成本 / 评测自动化的启发：[待读后填写]

## 疑问 / 下一步
- 没看懂的 / 想深挖的 1 个问题：[待读后填写]

## 原文金句 (1-2句)
> [阅读后补原文，勿凭记忆引用]

## 今晚产出
- 按模板补齐 Data Pipeline / Key Tricks / Results / 可迁移
- 保留并完善「和之前工作的关系」小节
- 全程只写数据：curation / selection / quality / diversity / complexity / synthetic / execution-filter；算法只一句带过

> 自动化：reading-log 已追加 / commit 由本次自动化推送 / ai data sheet 由本次自动化同步

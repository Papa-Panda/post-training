# Day 07 — The Llama 3 Herd of Models

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-07-2024-llama3/

- 子脉络：预训练/合成线（工业级预训练数据瀑布与配比）
- 出处：Grattafiori et al.，2024，arXiv:2407.21783
- 链接：[https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

## 为什么读

Phi-1「配方」的工业化：15.6T 语料上回答「哪些该留、留多少、用什么便宜方法证明」，把预训练数据配方从炼丹变成可工程迭代的决策流程；也是后续各家配方的对标基准。

## 大纲

- 问题：Llama 2 在约 1.8T 见顶，瓶颈不在 token 量而在 web 噪声、重复与配比错位；要可控地训到 15.6T、405B 对标 GPT-4 级。
- 三个可迁移决策机制：级联过滤瀑布、配比决策双工具、annealing 既是训练收尾也是数据源评估器；共同模式是数据决策用比最终训练便宜 1–2 个数量级的 proxy 做。
- 去重三级（粗到细、各管一种重复）：URL 级只留最新版本（时间重复）→ 文档级全局 MinHash（近重复转载）→ 行级激进去重（30M 文档桶内出现超 6 次的行删掉，管导航栏/cookie 警告/日志样板）；顺序不能反，先砍大颗粒再砍细颗粒。
- 行级去重的诚实注脚：人工质检发现它删掉不少高频高质量文本，下游评测仍 strong improvements——假设是高频文本信息熵贡献低于记忆/过拟合成本；对通用 web 成立，对 code（import 块、license header 天然高频）不一定，故 code/math 另起 domain-specific 抽取管线对冲，行级阈值抄到 coding 池须按域重调。
- 质量过滤成本升序级联：heuristic 免费规则（duplicated n-gram coverage、dirty word counting、token 分布 KL 散度）→ fastText（Wikipedia-reference 信号）→ DistilRoberta（Llama 2 chat 模型按文字描述的质量要求打标签、只做标注集，再蒸馏全量打分）；设计原则是单位成本越来越贵、精度越来越高，便宜的先砍大头、贵的只看难例。
- 复核修正：论文没有「educational value」一词（那是 Phi-1 概念被误安），也没有任何一级的保留率/阈值、Llama 2 打标签的 prompt、MinHash 参数——瀑布是存在性证明不是可复现配方，可复现性去 Day25 FineWeb 找。
- 领域专用抽取：code/math classifier 同样是 DistilRoberta，在 Llama 2 标注的 web 数据上训练，prompt tuning 瞄准数学推导、STEM 推理、代码与自然语言交错页；论文自述此想法学自 DeepSeek-AI et al. 2024，非原创。
- HTML 解析取舍：自研 parser 优化样板去除精度 + 内容召回，去掉所有 markdown（称其对主要训 web 数据的模型有害），保留数学/代码结构与图片 alt 文本（公式常以预渲染图片存在）——格式标记是噪声，结构是信号。
- 配比决策：knowledge classification 给 web 打领域标签、下采样 over-represented 类别（先知道池子里有什么）；scaling law 小模型实验在多配比候选上训 40M–16B 模型（compute 6e18 到 1e22 FLOPs），用 NLL→accuracy 两阶段映射预测大模型表现。
- 最终配比约 50% 通用知识 / 25% 数学与推理 / 17% 代码 / 8% 多语；复核修正：25% 是 math+reasoning 不是 code，初读「code 17%→25% 上采样、HumanEval +8–12 pts」无出处已收回，论文未披露 code 配比消融，收益曲线未知。
- 配比不是常数：50/25/17/8 是在 128K tokenizer（英文压缩率 3.94 chars/token）、dense 架构、15T 预算下搜出的，换架构/预算/tokenizer 都要重搜（MoE 能容纳更高 code 占比即反例）；Day31 DoReMi 要把这个重搜自动化。
- Annealing 双重角色：末段上采样高质 code/math，8B 上 GSM8k +24.0%、MATH +6.4%，405B 上 improvements negligible——收益与模型容量负相关，小模型缺 in-domain 样本、大模型靠 in-context learning 就够；annealing 数据不含常用 benchmark 训练集（防污染声明）。
- Annealing 评估法（廉价替代 scaling law）：拿训到 50% 的 8B 模型、LR 线性 anneal 到 0、40B tokens 中 30% 权重给待评估新数据源、70% 给默认 mix，看 GSM8k/MATH delta——数据源价值被操作定义为它在 annealing 窗口的分数增益；局限是只对数据敏感验证集灵敏，且 8B 选出的高价值源不能断言对 405B 同等有价值（跨规模迁移 gap）。
- 合成角色复核修正：预训练 §3.1 对合成几乎无披露，合成主力在后训练 §4（SFT/RS/DPO 数据合成）与 annealing 高质 code/math；15.6T 主体仍是过滤后的真实 web + 专用抽取，不要把 Llama 3 当「合成预训练」论文引用。
- 结果：15.6T 训完 405B，MMLU 87.3%、HumanEval 89.0%、MBPP 81%，长上下文 128K NIAH 接近满分；同配方 8B/70B 都超 Llama 2 同尺寸。
- 遗产：闭源配方的存在性证明；FineWeb 是它的可验证影子，annealing 数据评估法是 Qwen 式数据飞轮门禁的早期形态。

## 流程图

```mermaid
flowchart TD
    A[Web 与 code 与多语原始语料] --> B[PII 与安全过滤及 HTML 解析]
    B --> C[URL 与文档 MinHash 与行级三级去重]
    C --> D[heuristic 规则过滤]
    D --> E[fastText 粗筛]
    E --> F[DistilRoberta 质量打分]
    F --> G[code 与 math 专用抽取]
    G --> H[领域分类与 scaling law 定配比]
    H --> I[15.6T 预训练]
    I --> J[高质 code 与 math annealing]
    J --> K[405B 与 8B 与 70B 模型]
```

## 思考题

综合 **Day07 Llama 3、Day25 FineWeb、Day31 DoReMi**，三者恰好构成"数据决策"的三层：

- Llama 3：**先过滤（§3.1.1）再定配比（§3.1.2）**，配比靠手工 + scaling law 小模型实验；
- DoReMi：配比可以**学出来**（proxy 模型的跨域 excess loss → domain weights）；
- FineWeb：每个过滤器都要**小模型消融验证**，而不是当常识照搬。

**问题（两问，都要答，答案不在任何一篇原文里）：**

**(a) 样本级过滤 vs 域级配比，谁的边际贡献更大？** 在你的 500k coding 池、固定总 token 预算下，设计一个 2×2 实验：过滤 ∈ {开（FineWeb 式 gate 全开）， 关（只做基础去重）} × 配比 ∈ {均匀， DoReMi 式学习权重}，四个格子各训一个同预算 proxy，看 HumanEval+ delta。先**预测**四个格子的排序并写出理由，再说说这个实验设计本身有什么漏洞（提示：DoReMi 的 domain 怎么切？切分方式本身会不会吃掉"过滤"的功劳？）。

**(b) "先过滤再定配比"的顺序是最优的吗？** Llama 3 的顺序是过滤 → 配比。如果反过来——先用 DoReMi 在**未过滤**的池子上学出 domain weights，再做样本级过滤——结果会一样吗？从数学上想：过滤改变的是域内分布 $P(x|d)$ ，配比改变的是域间权重 $P(d)$ ，两者不正交——过滤掉某域 30% 低质样本后，该域的 excess loss 会系统性变化（噪声少了，proxy 学得更快，excess loss 下降），学出的权重会**系统性低估**该域。反过来，先定配比再过滤，权重是在含噪声的分布上估计的，又会**系统性高估**噪声域。那么：正确的顺序是什么？还是说需要**交替迭代**（过滤 → 配比 → 再过滤 → 再配比）直到不动点？给出在你 500k 池上可操作的一次迭代方案：domain 怎么定义（来源 × 语言 × 可执行性，要互斥且有 provenance）、excess loss 用什么 proxy 算、收敛判据是什么。

## 与其他篇的接口

- 前驱 Day06 Phi-1（配方 → 工厂）：单级 textbook classifier 放大为三级质量 classifier 级联，「慢模型造标签、快模型全量打分」的两级蒸馏链是该抄的机制。
- 直接对比 Day25 FineWeb：每一步都有开源实现且每个 gate 有消融评测，关键差异在可审计性不在步骤；Llama 3 是存在性证明，FineWeb 是可复现对照组。
- 同级对标 Day08 DeepSeek-V3（15.6T vs 14.8T）：Llama 3 给过滤瀑布存在性、DeepSeek 给表示层精确规格；code/math 专用抽取想法 Llama 3 学自 DeepSeek。
- 配比层 Day31 DoReMi：50/25/17/8 是手工 + scaling law 搜出的经验配比，DoReMi 把配比本身变成可学习问题；互补 Day24 D4/SemDeDup 补 Llama 3 缺的语义去重与误删覆盖问题。
- 后继 Day09 Qwen2.5 把数据门禁系统化为飞轮，Day10 把后训练做成 6 轮 SFT+RS+DPO 引擎。
- 可迁移实验：把 annealing 评估法做成 500k 合成池的廉价数据门禁（约 50% 训好的 proxy、评估窗口 30% 候选源 + 70% 默认 mix、看 HumanEval+/MBPP+ delta 定通过阈值），评估边际价值而非绝对质量，并从第一天记录每级保留率形成可审计 recipe。

<!-- viz:stats: 15.6T 训练tokens | 405B 参数 | 87.3% MMLU -->
<!-- viz:flow: MinHash去重 → heuristic过滤 → fastText过滤 → DistilRoberta打分 → annealing -->
<!-- viz:vs: 5级瀑布 | 成本/召回可控 || 单级分类器 | Phi-1式; 粗 -->

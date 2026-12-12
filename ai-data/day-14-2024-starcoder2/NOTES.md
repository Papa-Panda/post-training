# Day 14 — StarCoder 2 and The Stack v2: The Next Generation

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-14-2024-starcoder2/

- 子脉络：预训练/合成线（代码预训练的 curation 地基）
- 出处：Lozhkov et al.，2024，arXiv:2402.19173
- 链接：[https://arxiv.org/abs/2402.19173](https://arxiv.org/abs/2402.19173)

## 为什么读

代码预训练的天花板是 curation 不是 tokens。这篇把权属不清、重复严重、可能泄漏 benchmark 的代码公地变成可追溯、可删除、可审计的训练资产，是上游清洗的教科书，也是后续所有选择工作的地基。

## 大纲

- 问题：The Stack v1 噪声、许可证、PII、去重不足，训 15B 已到天花板；需要合规、可追溯、多语、长上下文友好的代码预训练底座。
- 核心命题：code 预训练质量 = 门禁 × 按容量配比 × 上下文格式化，三者缺一不可；门禁解决能不能用，容量匹配解决小模型吃不下 619 语言，repo-context 与 FIM 解决文件级样本教不会跨文件结构。
- 门禁串联形式化（每道门回答不同问题：合法性、隐私与恶意、重复、漏题、作者删除、配比）：

$$D_{\text{train}}=G_{\text{mix}}\circ G_{\text{optout}}\circ G_{\text{risk}}\circ G_{\text{contam}}\circ G_{\text{dedup}}\circ G_{\text{PII}}\circ G_{\text{license}}(D_{\text{raw}})$$

- License 门禁（code 独有）：GHArchive 拿 repo 级 license，但 96.93% 的 repo 没有 repo 级信息，改用 ScanCode 做 file 级检测并把检出的 license 传播给同目录所有文件；白名单为 Blue Oak Council 与 ScanCode 的 Permissive/Public Domain 分类。传播是假设，monorepo 多 license 时会错。
- Dedup 保留优先级：5-gram MinHash 加 LSH、Jaccard 0.7，同桶只留一个且优先留 star/fork 高的 repo 文件、最新 commit 做 tiebreaker；去重时顺手做质量选择，star 是全篇唯一的弱信号选优，藏在去重里。
- 去污染：删含 HumanEval/MBPP docstring 与 solution、APPS docstring、GSM8K 题目、DS1000 prompt 的文件，匹配时先折叠空白提 recall；只能防 verbatim 级，换变量名的语义改写防不住。
- 尾部风险门禁：ClamAV 加 SaneSecurity 扫恶意代码，只踢 59,442 个文件（654M 文件的 0.009%）；opt-out 删 1,561 个 repo、91 个用户或组织、22,066 个文件。踢掉的量极小但不踢的风险极大，风险门禁优化尾部、质量门禁优化均值。
- 按容量配比：smol 为 17 语言 / 525.5B tokens（3B/7B 用），full 为 619 语言 / 775.48B tokens（15B 用），依据是语言间竞争模型容量的 capacity competition；手动 downsampling 把 Java/JavaScript 各压到 200GB（原始 479.68GB / 277.25GB），markdown 留 254GB、HTML 压到 100GB，JSON/XML/YAML 压到 8GB。
- 复核修正一：「600+」指 619 种语言数，不是 600 条过滤规则，论文不存在 600 条 heuristics 清单，门禁是许可证、PII、恶意代码、去重、去污染五件套。
- 复核修正二：「去重后 3T」不成立；unique tokens 为 3B 用 622.09B、7B 用 658.58B、15B 用 913.23B，3.3–4.3T 是含多 epoch（不超过 5 epochs）的训练 token 数。
- 天然指令格式化（格式层面的 dropout）：PR 渲染时 base 文件以 0.2 概率全文收录、否则只给 diff hunks（变更前后各 32 行）；同 repo 文件随机序串成一个样本；repo 级 FIM 对 50% 候选、每 chunk 50% 概率变换；repo 名与路径元数据 50% 概率前置。让模型能利用结构信号又不依赖它。
- 对话数据脱敏：issue/PR 参与者用户名换成 username_0/1/2 伪匿名计数器，保留 speaker 身份但脱敏。
- 结果：StarCoder2-3B 在 622B unique tokens 上训 3.3T+ tokens，打平或超过 StarCoderBase-15B，参数不是瓶颈、数据配方是；15B 的 HumanEval 46.3 打赢 CodeLlama-34B 的 37.8，低资源语言优势在 15B 的 MultiPL-E 上验证。
- 局限一（静态门禁的语义盲区）：全部门禁是静态的，900B unique tokens 的 exec pass 率未报告；通过全部静态门禁的 repo 可能全是过时 API 的不可编译代码，证明了干净、没证明能跑。
- 局限二（容量匹配反例，论文自承）：7B 不如预期，DeepSeekCoder-6.7B 在 HumanEval+/MBPP+ 上强 32.4%/24.1%，论文称原因不明；smol/full 二分无 7B 加 full 消融，容量匹配不是单调的。
- 局限三：0.7 近重阈值会误伤同语义多写法，star-priority 只缓解留哪个、不解决该不该踢；长尾语言在 smol 里直接消失，小模型对低资源语言从数据上被判死刑。
- 局限四：0.2 全文收录、32 行 hunks、50% FIM 等工程常数无消融，issue 无质量过滤；且无「门禁对未门禁」的对照实验，curation 是因目前是相关性论证而非因果，epoch 数也是混杂变量。初读疑问「StarCoderData 子集如何再选、多语权重如何定」论文未给出可复现阈值，仍开放。

## 流程图

```mermaid
flowchart TD
    A[Software Heritage 原始代码] --> B[许可证检测与传播]
    B --> C[PII 脱敏与恶意代码扫描]
    C --> D[MinHash 去重按 star 保留]
    D --> E[benchmark 去污染与 opt-out]
    E --> F[按容量配比 smol 或 full]
    F --> G[repo 打包与 FIM 格式化]
    G --> H[训 StarCoder2 3B 7B 15B]
```

## 思考题

1. The Stack v2 的 5 步清洗流水是什么（来源合规性/Secrets/PII → Exact dedup → Near dedup MinHash 0.7/0.85 → 600+ 规则过滤 → 长上下文 repo 打包）？每步踢掉多少 tokens？和 Day 7 Llama3 的 5 级瀑布、Day 8 DeepSeek 的 MinHash 0.90、Day 9 Qwen 的弱模型 scorer 相比，StarCoder2 哪一步对 code 最独有（比如许可证/Opt-Out）？
2. 它的“天然指令”数据是怎么构造的（GitHub issue+comment → 对话、PR + review、Jupyter notebook cell 链、commit message + diff）？和 Day 6 Phi-1 的 textbook 合成相比，质量/多样性/成本 trade-off 在哪？对你的 50 万合成池，你会选“StarCoder2 天然+10% 合成”还是“Phi-1 10% 精筛+90% 合成”，为什么？
3. 【对比题】对比 Day 6 Phi-1 (1.3B 50.6% HumanEval 靠 6B 精筛+1B 合成)、Day 7 Llama3 8B code 25% (15.6T 通用)、Day 8 DeepSeek-V3 MoE code 30%+FIM 10% PSM 执行过滤、Day 9 Qwen2.5 7B 5.5T code file+repo级弱模型过滤、Day 10 Llama3.1/3.2 code专家+tool轨迹、Day 11 Superfiltering 125M 弱过滤、Day 12 LIMR 1,389 难例 RL、Day 13 DPO-gap 10% 难偏好——StarCoder2 3B 35%、7B 40%、15B 46% HumanEval 在 code 模型里算什么水平？如果让你定你 50 万池的“StarCoderData 700B 子集→Superfiltering 125M 过滤→LESS 5% 挑→LIMR/DPO-gap 10% 难留”的四段流水，每段阈值/比例你怎么设？Infra 视角：BigCode 的大规模许可证/近重去重流水 vs Llama3 的 Bloom+分布式MinHash vs Qwen 弱模型 scorer，哪个是 700B code 规模下的真正瓶颈？

> **综合 Day14（StarCoder2）、Day24（D4/SemDeDup）、Day31（DoReMi）、Day16（Qwen2.5-Coder exec）**：
>
> (a) **三种"预算分配"解法的统一视角**。D4 是"在嵌入空间做原型剪枝"、StarCoder2 smol/full 是"在语言维度按容量手动配"、DoReMi 是"用 proxy excess loss 学 domain weights"——三者都在解"token 预算有限时冗余/低价值 token 怎么分配"。设计三臂实验：固定 7B 模型、固定 600B token 预算——(A) StarCoder2 smol（17 语言）；(B) full 619 语言 + D4 式语义剪枝压到 600B；(C) full 619 + DoReMi weights 重采样到 600B。问题：① 在 HumanEval（高资源 Python）和 MultiPL-E 低资源语言（Lua/Perl/D）上，三臂的预期排序各是什么，为什么（提示：用 §3(c) 的 capacity competition 解释 A 在低资源上的结构性劣势）；② D4 的 0/1 剪枝和 DoReMi 的连续 weights 在数学上是不是同一个东西？区别在哪（静态原型 vs 学出来的 weights；剪枝丢信息 vs 配比保信息）？③ StarCoder2 把 Java/JS 手动压到 200GB——如果换 DoReMi 来学，你预测 Java 的 weight 会比 200GB 对应的比例高还是低？用 excess loss 的定义论证（提示：高资源语言的 excess loss 先被吃掉）。
>
> (b) **静态门禁的盲区有多大**。StarCoder2 证明了"干净"但没证明"能跑"（exec pass 率未报告），Qwen 的 exec 门禁又只覆盖可运行片段。设计实验：从 the-stack-v2-train-smol 随机抽 10 万文件跑 exec，得 pass 率 $p$ 。① 若 $p<40\%$ ，说明什么（门禁的"质量"定义与可执行性正交——写出这个正交性的形式化：静态门禁的通过事件 $S$ 与 exec 通过事件 $E$ 的互信息 $I(S;E)$ 接近 0 意味着什么）？② 不跑全量 exec，如何估计全池的 $p$ ？给出按（语言 × 文件长度 × 来源）分层的抽样估计公式，并说明每层的样本量怎么定（提示：Neyman 分配，用层内方差）；③ 对 exec-fail 的文件，parser 挂（语法错）vs import 缺失（环境错）——哪类该踢、哪类该留？用"对 SFT 的信息价值"论证（提示：import 缺失的代码仍保留 API 调用模式的知识）。

相关讨论（Gemini 网页版，2026-09-14）：https://gemini.google.com/app/b980730adb955e95

## 与其他篇的接口

- 上游 Day25 FineWeb/RefinedWeb 定义过滤工厂范式，本篇是 FineWeb for code，但多三道文本不需要的门：许可证、PII 与恶意代码、opt-out；代码数据里法律与治理是第一性约束。
- 方法上游 Day24 D4/SemDeDup 同用 MinHash 加 LSH，本篇多一步去重桶内按 star/fork 保留；下游 Day30 去污染是本篇字符串匹配的语义级升级，Day31 DoReMi 是手动配比的学出来版本。
- 对照 Day16 Qwen2.5-Coder：本篇静态门禁回答能不能用、619 语言全覆盖，Qwen 动态 exec 门禁回答能不能跑、只覆盖可运行片段；正确串联是本篇门禁第 0 步、exec 第 1 步，且 Qwen 上游本身就含 The Stack v2。
- 对照 Day06 Phi-1：同为质量大于数量，Phi-1 走合成教科书，本篇走真实大规模加重清洗，并用 issue/PR、Jupyter、commit 构造天然指令，是合成路线的真实版 counterpart。
- 对位 Day07–Day09 通用预训练三角：把通用模型里 code 占比这条线单独抠出做极致，补多语许可证、去重、PII、近重过滤的工程细节；不把上游洗干净，LESS 挑出来的也还是脏。
- 迁移 coding：50 万池先过静态门禁（ScanCode 许可证、MinHash 0.7 同桶按 star 保留、PII 正则、空白折叠去污染），再对 Python 子集跑沙盒 exec 分 parser 挂与 import 缺失，三组 SFT 对照量化静态与动态门禁各贡献多少。

<!-- viz:stats: 600 语言 | 1T tokens | 15B 模型 -->
<!-- viz:flow: 许可过滤 → 去重/PII → 600规则清洗 → repo打包 -->
<!-- viz:vs: 真实大规模+重清洗 | The Stack v2; 天花板在curation || 纯合成路线 | Phi-1式; 不同路 -->

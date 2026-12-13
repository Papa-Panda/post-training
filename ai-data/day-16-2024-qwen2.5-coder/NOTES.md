# Day 16 — Qwen2.5-Coder Technical Report

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-16-2024-qwen2.5-coder/

- 子脉络：预训练/合成线（执行过滤）
- 出处：2024，arXiv:2409.12186
- 链接：[https://arxiv.org/abs/2409.12186](https://arxiv.org/abs/2409.12186)

## 为什么读

规则过滤只能删格式坏的代码，删不掉语法对、跑不通、幻觉的代码。这篇把 execution 从训后评测前移到进训练前的数据门禁，是 coding data 里「可验证性放哪」的代表作，也是后续可验证 RL 的数据底座。

## 大纲

- 问题：code 预训练被不可编译、不可执行、重复、低质代码拖累，合成数据幻觉多；HumanEval 高分不等于真实仓库任务（Aider/SWE）好。
- 核心命题：分诊式执行门禁——承认 verifier 的定义域边界，不假装一个信号能评一切。质量函数从 $Q(x) = f_{rule}(x)$ 升级为 $Q(x) = f_{rule}(x) \land f_{exec}(x) \land f_{judge}(x)$ ，其中 $f_{exec}$ 只在可执行子集上有定义。
- 数据规模口径（复核修正）：摘要 5.5T 是全 corpus headline，§3.1.2 的 final training dataset 是 5.2T tokens，配比 70:20:10（Code:Text:Math），复现以后者为准。
- 静态门：全部 snippet 先过 tree-sitter AST 检查，多语言，解析错的直接出局。
- 执行门：只有 self-contained（算法题类）代码进五模块 sandbox（语言支持、样本代码库、单元测试生成器、执行引擎、结果分析器），隔离并行执行、带 timeout，pass/fail 二值信号。
- 判断门：非自包含的复杂片段不强行编测试，分流给 LLM-as-judge，用 checklist 9 项加权打分 $s = w_1 s_1 + \dots + w_9 s_9$ ，权重 $w_i$ 预定义；论文未披露 judge 规模或大小级联，级联只是工程推断。
- Checklist 张力：9 项中 5 项是风格项（命名、缩进、注释、清晰、易学），可能主导总分；难度与正确性天然负相关，加权会系统性惩罚难例，与 Day13 DPO-Gap 留难例方向相反。
- 弱评估器消融：Text-Code Grounding 数据经 4-stage fastText 过滤后，1.5B 上 HumanEval+MBPP 均分 41.6% → 46.8%；fastText 只看 surface feature，是 weak-to-strong 哲学在预训练数据上的实例。
- 配比实验：Code:Text:Math 对比 100:0:0 / 85:15:5 / 70:20:10，7B 上 70:20:10 最优（coding 48.3、综合 55.0），甚至超过纯 code；但只在 7B 测过，0.5B/32B 同配比最优无证据。
- Coarse-to-fine SFT：先 tens of millions 低质多样合成指令买覆盖，再 millions 高质样本（rejection sampling + 同 query 多候选、LLM 打分取最优）买精度，与 LIMA 直接 1k 高质是相反时序。
- DPO 执行反馈分诊：算法类片段用 sandbox 测试结果当偏好信号，复杂片段用 LLM judge；偏好对胜负第一次有了不依赖大模型的 ground truth，但只适用于测试可判定的部分。
- 结果：7B-Instruct HumanEval 88.4、32B-Instruct 92.7，32B 超 Claude-3.5-Sonnet 的 92.1；同源 GitHub 数据下 StarCoder2-7B base HumanEval 35.4 vs Qwen2.5-Coder-7B base 61.6，但差距不能全归因执行过滤（token 量、配比、架构都不同）。
- 局限一（幸存者偏差）：只留可执行的，系统性偏向易写测试的简单算法题，惩罚并发、分布式、胶水代码；真实仓库代码大多进不了 sandbox，HumanEval 涨不代表仓库任务涨。
- 局限二（测试可信度未校准）：测试用例是模型生成的，通过可能是测试太弱；论文未报告覆盖率、突变分数，优化「通过自生成测试」可能选出测试友好型代码。
- 局限三（去污染只有 surface 一半）：10-gram word-level overlap，变量重命名即可绕过，语义级泄漏不在门禁内。
- 局限四（归因缺口）：全文没有「执行过滤 vs 不执行」的直接消融，88.4/92.7 是 5.2T 预训练 + coarse-to-fine SFT + DPO 的联合产物，不能归因到执行过滤单步；「执行过滤大于参数扩大」论文没有给对照。

## 流程图

```mermaid
flowchart TD
    A[GitHub 与合成 code 语料] --> B[tree-sitter AST 静态检查]
    B --> C[去重与 10-gram 去污染]
    C --> D{self-contained 代码}
    D -->|是| E[sandbox 生成测试并执行]
    D -->|否| F[LLM checklist 9 项打分]
    E --> G[执行 pass 样本]
    F --> H[高分复杂样本]
    G --> I[70:20:10 配比预训练]
    H --> I
    I --> J[coarse-to-fine SFT]
    J --> K[执行反馈与 judge 分诊 DPO]
```

## 思考题

1. 执行过滤的pass阈值设计：Qwen2.5-Coder用二值pass/fail硬过滤vs DeepSeek-V3用更狠的去重+10% FIM，你认为对你当前code pool哪种更能提HumanEval vs Aider等仓库级任务的gap？如何用LIMR的难度分层校准exec的hardness？
2. 对比LESS（Day 04 gradient similarity选5%打赢全量）和SuperFiltering（Day 12 124M IFD弱选强），execution signal在选数据效率/迁移性上是否本质优于influence/IFD？什么场景下influence仍不可替代？
3. 如果要把Qwen2.5-Coder的file→repo→exec流水线搬到你现在的SFT/RL数据工厂，最小的可验证闭环（sandbox + MinHash + LLM judge级联）需要多少机器/时间？如何与Day 15 DeepSeek-R1的<10k（估计）冷启动合成接起来做RL前的clean seed？
4. 综合 **Day16（Qwen2.5-Coder）、Day14（StarCoder2）、Day29（SWE-Gym）**：

   (a) **"规则门禁 vs 执行门禁"的归因实验**。固定同一批 GitHub 数据（Feb 2024 前），三臂：A 只跑 StarCoder2 式规则过滤（license + near-dedup + AST 可解析）；B 在 A 基础上加 Qwen 式 sandbox 执行过滤（仅 self-contained 进测试）；C 在 B 基础上对非自包含样本加 LLM checklist 打分过滤。三臂各自训同规模小模型（如 1.5B），在 HumanEval（函数级）、BigCodeBench（工具/指令）、SWE-bench-style 仓库任务三档 benchmark 上看 delta。写出可证伪判据：① 若 B−A 在 HumanEval 上显著为正、但在仓库任务上 $\approx 0$ ，则执行门禁的收益局限在"可测试分布"内，证实 §4.1 的幸存者偏差假说；② 若 C−B 在 BigCodeBench 上为正而 HumanEval 上为负，则 checklist 风格项确实在"用 HumanEval 分数换指令跟随"，量化 §4.5 的风格–正确 trade-off。追问：如何控制"三臂数据量不同"的混杂？（提示：下采样到同 token 数再比；或者把"过滤"重 framing 为"给定 token 预算下的数据选择"，与 Day04 LESS 的 5% 预算视角统一——过滤和选择是同一枚硬币。）

   (b) **从"样本可执行"到"任务可验证"的升级路线**。Qwen 的 sandbox 验证"代码片段能跑"，SWE-Gym 验证"issue 被修好"。设计一条数据管线，把 Qwen 式 exec 过滤的输出（带 $\text{pass\_rate}$ 的 self-contained 样本池）升级为 SWE-Gym 式任务池：① 哪些 Qwen 样本天然可升级（有明确输入输出、可构造 FAIL_TO_PASS）？② 对不可升级的样本，能否用"issue 合成"（从 commit/PR 反推任务描述——Day14 的 PR/Commit 数据正好是原料）批量制造仓库级任务？③ 写出质量门禁：合成任务的 verifier 可信度如何评估（测试翻转率？人工抽检率？），以及当 verifier 不可信时 RL 会学到什么（呼应 Day15 §4.5：verifier 的盲区 = RL 的精确攻击面；执行过滤的 Goodhart 在这里会以"刷合成测试"的形式复活）。

思考题答案（Gemini 网页版，2026-09-16）：https://gemini.google.com/app/ec4cc52e59c2a854

## 与其他篇的接口

- vs Day14 StarCoder2：规则门禁之上叠执行门禁，两者正交——规则删格式坏的，执行删跑不通的。
- 后继 Day29 SWE-Gym：Qwen 验证样本级可执行性，SWE-Gym 升级为任务级可验证性（repo snapshot + unit tests + trajectory）；Qwen 止步处正是 SWE-Gym 起点。
- 互补 Day15 R1：Qwen 的 Unit Test Generator + 执行引擎是生产 $(x, \text{tests})$ 对的工厂，R1 拿它当 reward；同一资产，清洗与训练信号两种用法。
- 上游 Day27 OSS-Instruct：锚定真实代码合成（真实性）可串 Qwen 式 exec 校验（正确性），形成真实来源加可验证闭环。
- vs Day04 LESS / Day12 SuperFiltering：execution 是白盒硬门禁，便宜、与模型无关，但只答能不能跑；influence/IFD 软选择答对目标任务有没有用，不可替代。
- 可迁移：双门禁加分诊最小闭环——AST 第一道门、self-contained 进 sandbox 并记录测试来源（human/generated）、非自包含走 checklist 并用下游相关性学权重；产出四元组 $(x, \text{verifier}, \text{pass\_rate}, \text{test\_source})$ 直接对接 RL 数据格式。

<!-- viz:stats: 5.2T final dataset | 32B 超同级模型 -->
<!-- viz:flow: parser过滤 → 执行验证 → LLM质检 → 去重 -->

# Day 22 — WizardLM: Empowering Large Language Models to Follow Complex Instructions

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-22-2023-evol-instruct/

- 子脉络：预训练/合成线（复杂度演化）
- 出处：Xu et al.，2023，ICLR 2024，arXiv:2304.12244
- 链接：[https://arxiv.org/abs/2304.12244](https://arxiv.org/abs/2304.12244)

## 为什么读

Self-Instruct 解决了「没有指令池时怎么造池」，但造出的池停留在简单任务分布；Evol-Instruct 补「复杂度如何生成」——把复杂度从事后评分变成生成阶段的可控算子。对 coding data，它给出可控难度梯度的生成方法（边界条件、多文件上下文、性能约束），也是 Day20 DEITA 的 Evol-Complexity scorer 的来源。

## 大纲

- 问题：2023 年初指令数据两极分化——Alpaca（52K，自举，偏简单）vs Vicuna（70K，真实用户，难但有人工参与）；SFT 的 scaling law 到底 scale 条数还是复杂度，未有答案。
- 种子：52K Alpaca 指令，本身已是 Self-Instruct 从 175 条人工种子自举而来；链条 175→52K→250K，三级远离人工标注，每级继承并放大上一级的分布偏置。
- 演化算子：6 个零样本 prompt——5 个 in-depth（增加约束 / 深化 / 具体化 / 增加推理步骤 / 复杂化输入）+ 1 个 in-breadth（基于原指令造全新任务扩覆盖）；每轮每条指令等概率随机选一个，不是固定流水线，也没有 easy→hard 课程表。
- 渐进约束：每次演化只「a bit harder」，新增词数限制在 10–20 词——复杂度空间里的小步随机游走，防止一步跳到不可解区域。
- 轮次与产出：4 轮演化得到 250K 指令；70K 只是为与 Vicuna 的 70K 真实用户数据公平对比而采样的子集（初读误读为总量，已修正）。
- Elimination Evolving：LLM 裁判淘汰演化失败 / 不可解样本；但演化、淘汰、回答生成全是 ChatGPT，裁判与运动员同一人。
- 回答重生成：ChatGPT 重写全部回答（temp 1，top-p 0.9，max 2048 tokens），既统一质量，也把指令-回答对齐到同一模型风格分布；基线 Alpaca 的 Davinci-003 回答也替换为 ChatGPT 回答再对比，控制了「指令变难」与「回答变好」的混杂。
- 成本：API 总调用量 $52 \times 4 \times 3 = 624\text{K}$ 次（演化 / 淘汰 / 生成回答各一次）；正式版 LLaMA-13B，8×V100，140 小时，3 epoch。
- 结果：70K 子集训出的 WizardLM 在代码、数学、GPT-4 评测与人工评测（WizardEval，人工构造的难度均衡新测试集）上显著超同等规模的 Alpaca 与 Vicuna。
- 核心结论（论文自称 preliminary investigation）：SFT 效果的第一变量是指令复杂度分布，而非「是否人类写」。
- 机制洞察：「加难」可被 prompt 编程化（零样本算子），这是后来 DEITA 能把演化序列反向蒸馏成 Evol-Complexity scorer 的前提；有序复杂度序列比直接打分更可靠。
- 局限一自裁判盲区：Elimination 淘汰的是「ChatGPT 认为失败」的样本，它自己不擅长的推理类型会被系统性继承。
- 局限二复杂度与词数绑定：+10–20 词硬约束把「难」和「长」绑在一起，啰嗦的简单题可能被误判为复杂，「具体化 / 复杂化输入」最容易产生伪复杂。
- 局限三无语义去重：4 轮演化每条种子长出一条演化链，近重复必然累积，250K 里「真多样 vs 啰嗦近重复」的比例论文没回答；Day24 语义去重是天然补丁。
- 局限四未证明项：70K 采样策略未细说（选择偏置可能部分解释结论）；第 8 轮会不会 collapse、复杂度边际收益曲线、in-breadth 对多样性的真实贡献、演化数据在 RL 阶段是否有效，均未测（全文只在 SFT 验证）。

## 流程图

```mermaid
flowchart TD
    A[52K Alpaca 种子指令] --> B[每条等概率抽一个演化算子]
    B --> C[In-depth 五算子加难改写]
    B --> D[In-breadth 生成全新任务]
    C --> E[新增词数限制 10 到 20 词]
    D --> E
    E --> F[Elimination Evolving 淘汰失败样本]
    F -->|未满 4 轮| B
    F -->|满 4 轮| G[250K 演化指令池]
    G --> H[ChatGPT 重生成全部回答]
    H --> I[采样 70K 子集 SFT 训练]
    I --> J[WizardEval 与人工评测]
```

## 思考题

1. In-depth 与 In-breadth 的演化算子里，哪些真的增加任务约束或推理结构，哪些只是拉长表述？应如何用数据指标审计“复杂度上升但质量不降”？
2. 对比 Day21 Self-Instruct 的 ROUGE-L 去重与分类/非分类分池，递归演化后还需要哪些门禁来拦截语义漂移、不可解任务、重复约束和答案幻觉？
3. 把 Evol-Instruct 迁移到 coding data 时，如何把“增加约束/具体化/增加推理步骤”改写成边界条件、多文件依赖、性能约束与测试用例，并在进 SFT / RL 数据池前接 Day16 的 parser + execution filter？
- **(a) 演化复杂度 vs 有效多样性**：取 Evol-Instruct 式 250K 演化池，三臂各取 70K：A = 随机采样；B = DEITA 式 $s = c \times q$ 取 top；C = 先 SemDeDup 语义去重（cos>0.9）再随机取。评：Evol-Complexity 分布、Vendi 多样性、下游分数。判据：若 B≈C 且都显著>A → 复杂度选择与去重殊途同归，演化的"难" mostly 是真金；若 C>B → 演化制造了大量啰嗦近重复，"复杂度上升"部分是词数幻觉，DEITA 的 $c$ 分被长度污染了。
- **(b) 客观淘汰 vs LLM 淘汰**：同一批 code in-depth 演化样本，A = ChatGPT 当 Elimination 裁判；B = parser+编译+单元测试三级客观淘汰。看两点：① 下游 HumanEval/SWE-bench 分数；② B 误杀 / A 漏杀的样本里，"测试难写但任务有价值"的难样本占比。判据：若 B 下游赢但误杀率高 → 客观门禁系统性偏向"易验证任务"，coding 数据会被执行器反向选择成"短算法题"，这正是 Day27 疑问的定量版；此时正确做法是淘汰分级：编译失败直接杀，测试难写但语义合理的进人工/强模型复审池。

## 问答补充（2026-10-07）

> 来自 `ai data` side chat 用户主动问答（2026-10-07 10:47 PDT），归档时精简整理。

**问题（用户）**：我们读过一篇讲 synthetic data generation 用 LLM 来做 seed 的深入推演、变化来得到更多 seed 的，是哪篇？

**核心答案**：是本篇 **Day22 Evol-Instruct（WizardLM）**。它拿种子指令当起点，让 LLM 做两类演化：纵深演化（In-depth：加约束、深化、具体化、增加推理步数、复杂化输入，把简单指令改难）和广度演化（In-breadth：仿照种子生成全新任务），迭代几轮后得到量更大、难度分布更宽的指令池，再筛掉退化 / 失败的演化结果。这正是问题里说的「深入推演 + 变化，从 seed 长出更多 seed」。

**不要混淆的两篇同线工作**：

- **Day21 Self-Instruct** 是源头：175 条人工种子自举出 52k 指令，靠 ROUGE-L 去重；它解决的是「从少量种子扩规模」，不显式提升复杂度。
- **Day27 OSS-Instruct** 换的是种子来源：拿真实代码片段当 seed，让 LLM 出题 + 解题；它动的是来源分布，不是难度演化。

**关联**：Day22 Evol-Instruct（WizardLM，arXiv:2304.12244）；对照 Day21 Self-Instruct、Day27 OSS-Instruct。

**图谱关系**：合成指令主线中，Day21 解决「无中生有扩规模」→ Day22 在种子之上做深度 / 广度演化「控难度」→ Day27 把 seed 路线迁移到真实代码片段；三篇同属 seed 驱动的 synthetic data generation，但改动的轴不同（规模 / 难度 / 来源）。

## 与其他篇的接口

- vs Day21 Self-Instruct（直接前驱 / 被改进）：Self-Instruct 解决「无中生有」，Evol-Instruct 解决「有而不难」——给生成器能力天花板打的复杂度补丁；合成线第二站，后接 Day27 OSS-Instruct 迁移到 code。
- vs Day20 DEITA（造↔量闭环）：Evol-Instruct 把复杂度「做」出来，DEITA 把演化序列蒸馏成 scorer 把复杂度「量」出来；链条 175→52K（造）→250K（控难造）→ DEITA 三因子→6K（选）。DEITA 的教训（IFD 把「难」和「烂」混为一谈）反证演化序列是更可靠的复杂度定义。
- vs Day27 OSS-Instruct（正交轴）：合成分布 = 来源分布 $P(\text{source})$ × 条件难度分布 $P(\text{difficulty}\mid\text{source})$ ；Evol-Instruct 只动后者，OSS-Instruct 只动前者，可串联：先定来源，再拉难度。
- vs Day24 D4/SemDeDup 与 Day12 SuperFiltering：演化池缺语义去重（Day24 补）；演化用强模型自裁判，SuperFiltering 证明 124M 弱模型 IFD 就能筛数据——弱模型能否审出演化失败是开放问题，能则成本降一个量级。
- 迁移到 coding：OSS-Instruct 75K 当种子池 → code 版 in-depth 四算子（加边界条件 / 加多文件依赖 / 加性能约束 / 要求测试用例）→ 2 轮演化 → 淘汰裁判换客观门禁（parser + 编译 + 单元测试，Day16），执行器没有「觉得难」的偏置 → DEITA 式 $s = c \times q$ 分层采样；给 post-training 的教训是先做难度审计，再决定演化加难还是换源重造。

<!-- viz:stats: 7万 演化指令 | 2种 演化算子 -->
<!-- viz:flow: 简单指令 → In-depth演化 → In-breadth演化 → 70k复杂集 -->
<!-- viz:vs: Evol-Instruct | 递归改写变复杂 || Self-Instruct | 停留简单分布 -->

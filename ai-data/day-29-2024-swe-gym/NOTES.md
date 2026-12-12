# Day 29 — Training Software Engineering Agents and Verifiers with SWE-Gym

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-29-2024-swe-gym/

- 子脉络：预训练/合成线
- 出处：Jiayi Pan et al.，2024，arXiv:2412.21139
- 链接：[https://arxiv.org/abs/2412.21139](https://arxiv.org/abs/2412.21139)

## 为什么读

它是 coding data 从静态 SFT 样本走向 agentic RL data 的关键桥：真实 issue 提供任务分布，仓库快照提供上下文，隔离执行环境与单元测试提供低噪声 verifier，agent rollout 再产出可筛选的成功 / 失败轨迹。这里只关注任务如何采集、封装、去重、验证与形成轨迹池，训练算法一句带过。

## 大纲

- 问题：静态 coding 数据缺少真实仓库上下文、依赖环境和可执行验证，无法直接支持仓库级软件工程 agent 的训练数据闭环；此前数据大多是静态文本或单轮答案，缺少依赖可复现、跨文件修改、测试反馈与失败轨迹。
- 贡献：从 11 个开源 Python 仓库整理 2,438 个真实 issue 任务，为每题封装代码库、自然语言需求、可执行环境与单元测试，把静态 coding 样本升级为可验证的仓库级交互数据，并公开训练轨迹供 SFT / RL 数据构造使用。
- 原文定位：自称「the first environment for training real-world software engineering (SWE) agents」，每题含 codebase、executable runtime environment、unit tests 与自然语言任务描述。
- 数据管线：GitHub 真实 issue / 代码库 → 固定仓库状态与依赖 → 封装可执行 runtime → 配套 unit tests → agent rollout → 按测试结果形成可验证轨迹数据。
- 数据单位升级：从「代码片段—合成问答」推进为「issue—完整仓库—交互轨迹—测试结果」。
- 执行反馈升级：把执行从离线清洗门禁推进为每个任务自带的训练反馈，verifier 是环境内单元测试。
- 轨迹：论文最终用于训练 491 条轨迹（其从 rollout 池的选择方式见思考题 2，笔记未记录结论）。
- 关键设计待核：任务采集规则、环境复现门禁、测试可靠性、轨迹筛选与污染控制，原笔记标注待读论文后填写。
- 结果待核：有效环境比例与下游 resolve-rate 增益原笔记未记录，引用前需回原文核对；算法细节不展开。
- 局限/未答：只留成功轨迹会不会损失失败诊断信号、引入多大的 agent scaffold 偏置，未有结论。
- 局限/未答：如何做 train / eval 的仓库、时间与语义级去重，避免来自同一代码演化链的近重复 issue 造成 benchmark contamination。
- 定位：Day 27 OSS-Instruct（开源代码锚定合成 instruction）→ Day 16 Qwen2.5-Coder（parser / compiler / execution 过滤）→ Day 29 SWE-Gym（真实 issue + repo context + executable environment + unit tests + agent trajectories）。
- 遗产：补的是可运行的环境化数据，不是新的优化算法；不替代 OSS-Instruct 的低成本规模化合成，而是分叉到更贵但真实性和可验证性更高的 repo-level 数据，数据工程成本也显著上升。

## 流程图

```mermaid
flowchart TD
    A[11 个开源 Python 仓库真实 issue] --> B[固定仓库状态与依赖]
    B --> C[封装可执行 runtime]
    C --> D[配套 unit tests]
    D --> E[2438 个仓库级任务]
    E --> F[agent rollout]
    F --> G[按测试结果筛选轨迹]
    G --> H[可验证轨迹数据]
```

## 思考题

1. 2,438 个任务从 11 个 Python 仓库进入 SWE-Gym 前，issue / PR、仓库快照、依赖和测试分别经过了哪些过滤与可复现性门禁？
2. 论文最终用于训练的 491 条轨迹如何从 rollout 池中选择：只留成功轨迹会不会损失失败诊断信号，又会引入多大的 agent scaffold 偏置？
3. 对比 Day 27 OSS-Instruct 与 Day 16 Qwen2.5-Coder：SWE-Gym 的真实 repo + 单元测试到底补了哪些静态合成 / execution-filter 无法覆盖的数据维度，代价又是什么？

相关讨论（Gemini网页版，2026-10-15）：https://gemini.google.com/app/bc6e3cbf805f2fa3

## 问答补充（2026-09-09）

**仓库级 agent：Qwen 式还是 R1 式？（跨 Day09 / Day15 / Day29）**

**问题（用户，11:23 PDT）**：对自己的 coding 数据工作：如果目标是"仓库级 agent 能力"（SWE-bench 类），选 Qwen 式还是 R1 式？啥叫仓库级 agent？如果是说出厂就有推理能力，当然是 R1。

**核心答案**：

**定义**：仓库级 agent 和 HumanEval 那种"给函数签名、补全函数体"完全不是一个物种。仓库级 = 以**整个代码仓库为环境**的任务：输入是一个真实的 GitHub issue（"点击 X 按钮报 500 错误"），agent 要自己读仓库结构、定位相关文件、写复现脚本、改多处代码、跑测试套件、根据报错迭代——几十到上百步的工具调用（读文件、跑 shell、跑测试），最后用仓库自带的测试集判定：FAIL_TO_PASS 测例变绿且 PASS_TO_PASS 没变红。SWE-bench 就是这个范式的标准考场。

**拆解**：仓库级 agent = **推理引擎 + 长程行为**，而这两半要的数据不一样。

- **推理那半，确实选 R1 式。** 仓库级任务有白盒 outcome reward（测试集通过/不通过），这是 R1 范式的直接平移：outcome 可验证 → 小冷启动 + RL，SFT 只给最小剂量固定格式。
- **但行为那半，纯 R1 走不动，原因叫 credit assignment。** 数学题的 trajectory 是几百 token，batch 里总有一定比例做对，reward 不至于全零；仓库级任务的 trajectory 是 50~100 步工具调用，cold policy 的成功率接近零——RL 拿到的全是零信号，学不动。所以必须先有一步 Qwen 式的 dense 信号：**在 expert agent trajectories 上做小量 SFT（behavior cloning）**，教工具调用格式、ReAct 循环、"先复现再修"的仓库导航规范。这正是 SFT 把策略"搬进 basin"——只不过这里的 basin 是"能跑出非零成功率的 agent 行为空间"。

**三段管线**（正好对应 Qwen §4.2 的分诊哲学）：

1. **SFT（小，约 10k 条 expert trajectory）**：只教格式——工具调用语法、多轮观察-行动循环、长上下文里不丢 issue 描述（这是 Qwen SFT 九轴里 long-gen 那条轴的活）。
2. **RL（主干，R1 式）**：容器化仓库环境里 rollout，outcome reward = 测试集翻转，GRPO 每 issue 采多条 trajectory。
3. **把稀疏 reward 变稠（仓库级特有的）**：中间可验证里程碑当 process reward——复现脚本跑通、单个 FAIL_TO_PASS 翻绿，都给分。这是"白盒信号能评的走白盒"那句话在长程任务上的实例化。

一句话：选 R1 式当主干，但"仓库级"这个定语强制你在 R1 前面加一段 Qwen 式的前置——不是因为推理需要 SFT，而是因为 **100 步的稀疏奖励下，RL 需要 SFT 先把它送进 reward 非零的区域**。

**关联**：Day 09 Qwen2.5（§4.2 分诊、SFT 九轴）、Day 15 DeepSeek-R1（纯 RL）、Day 29 SWE-Gym（仓库级可执行环境与 agent 轨迹数据）。

## 与其他篇的接口

- 接 Day27 的 coding synthetic 线，但把数据单位从「代码片段—合成问答」推进为「issue—完整仓库—交互轨迹—测试结果」；也接 Day16 的 execution-filter 线，把执行从离线清洗门禁推进为每个任务自带的训练反馈。
- 把 Day28 ORZ 的「可验证题池」从数学最终答案扩展到仓库级代码修改：与 Day28 相比，verifier 从答案匹配升级为环境内单元测试，数据工程成本也显著上升。
- 防污染质量门线：repo-level 任务须过 Day30 的防污染质量门——做 train / eval 的仓库、时间与语义级去重，避免同一代码演化链的近重复 issue 造成 benchmark contamination，函数级语义相似之外还要结合 commit graph 与时间切分。
- 对 coding data 可试：把数据 schema 从 `{prompt, answer}` 扩展为 `{issue, repo_snapshot, environment, tests, trajectory, outcome}`，并显式记录编译、运行、测试与基础设施失败类型。
- Infra 视角：关注环境构建成功率、冷启动成本、可复现率、测试 flakiness、sandbox 隔离、轨迹存储与 verifier 吞吐，而不是展开具体 RL 优化器。

<!-- viz:stats: 11 开源仓库 | 2438 真实任务 -->
<!-- viz:flow: 真实issue → 封装环境 → 配单测 → 可验证轨迹 -->
<!-- viz:vs: 仓库级交互数据 | 可验证 || 静态coding样本 | 不可执行验证 -->

# Day 38 — Tülu 3: Pushing Frontiers in Open Language Model Post-Training

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-38-2024-tulu-3/

- 子脉络：RL 补充系列
- 出处：Lambert et al.，2024，arXiv:2411.15124
- 链接：[https://arxiv.org/abs/2411.15124](https://arxiv.org/abs/2411.15124)

## 为什么读

开源后训练落后闭源不是算法问题，是数据配方不透明——训练数据和配方同时是最关键的部分和透明度最低的部分。Tülu 3 在 Llama 3.1 base 上给出可复现的全配方，权重、数据、代码、完整报告全开源（只训 8B / 70B 两个规模），三阶段全是数据工程。

## 大纲

- SFT 数据混合：23,327,961 prompt 池精选 939,344 条。构成 = 通用（WildChat GPT-4 子集 241,307→用 100,000、OpenAssistant、No Robots）+ 知识（FLAN v2 89,982、SciRIFF、TableGPT）+ 数学（OpenMathInstruct-2 池 21,972,791 占 94% 但只用 50,000、NuminaMath-TIR 64,312 全用）+ 代码（Evol CodeAlpaca 107,276）+ 安全（CoCoNot 10,983、WildJailbreak / WildGuardMix 各 50,000）+ 多语（Aya 202,285→用 100,000）+ 精确指令遵循（Persona IF 29,980）。
- persona 合成：按约 250K Persona Hub 人设约束合成，GPT-4o-2024-08-06 生成（数学解用 GPT-4o、Python 程序用 claude-3-5-sonnet），产出 Persona MATH 149,960 / Persona IF 29,980 等，共约 220K 数学 + 约 35K 代码实例。
- DPO 偏好数据：总量 354,192 实例，最终混合 8B 271,409 对 / 70B 334,302 对。三阶段：选 prompt（SFT 用过/没用过的 + 清洗后 UltraFeedback + IF-augmented）→ 4 个外部模型（Llama 3.1、GPT-4o、Qwen2.5 等）+ 1 个 on-policy（当前 Tülu SFT 模型）各采样 → GPT-4o 按 helpfulness / instruction-following / honesty / truthfulness 四维度 1–5 打分，Argilla 法取最高为 chosen、低分随机抽为 rejected；训练用 length-normalized DPO。
- on-policy 偏好数据：每个 prompt 必采 1 条当前 SFT 模型的回复，偏好数据不只来自更强的外部模型，on-policy 样本让 DPO 学的是自己错在哪。
- RLVR（可验证奖励 RL）：GSM8K Train 7,473 + MATH Train 7,500 + IF 可验约束 14,973 = 29,946 prompts；奖励是二值验证器（答对 α=10、答错 0，缺 EOS 额外 −10），数学题抽答案精确匹配，IF 约束每个模板配专用 verifier 函数；PPO + KL 惩罚，value model 从通用 RM 初始化。α=10 是 pilot 实验定的，没再调。
- 验证器即数据：奖励函数不是模型，数据工作的形态从标注变成写 verifier。
- 去污（8-gram 匹配，Dubey et al. 2024 做法）：测试样本 >50% token 与同一训练样本共享 8-gram 判显著重叠；训练集与任一评测集重叠 >2% 实例判污染，污染 vs 未见集整集弃用、vs 开发集整集删或实例级删。
- 污染实测：Evol CodeAlpaca–HumanEval 重叠 70.7%、NuminaMath-TIR–MATH 18.2%、LMSys Chat 1M–AlpacaEval 46.5%（后者直接弃用）；实际删除 NuminaMath-TIR 11.3%、Evol CodeAlpaca 3.5%、WildChat GPT-4 5.4%、WildJailbreak 0.7%、WildGuardMix 1.1%。多轮去污导致中间混合版本 small drops in performance，宁可掉点也要做实例级删除。
- 评测设计：开发集（MMLU、PopQA、TruthfulQA、BBH、DROP、MATH、GSM8K、HumanEval(+)、IFEval、AlpacaEval 2、Tülu3 Safety 六任务均值）调模型时用；未见集（MMLU-Pro、GPQA、AGIEval、Deepmind Mathematics、BigCodeBench、IFEval-OOD 52 约束、HREF）只评最终模型，开发时绝不看分，防评测过拟合。
- 没进配方的尝试：Online DPO（200K episodes 数学）、rejection sampling、RM 分数叠加可验奖励（更差更噪声）、Persona Math/Code 偏好数据（轻微掉均分，只保留 Persona IF）全被判没可靠提升；SFT 训 2 epoch 最优。负结果是配方的一部分。
- 阶段消融（开发集均值）：8B SFT 60.4 → DPO 64.4 → RLVR 64.8；70B 72.6 → 75.9 → 76.0——DPO 贡献最大，RLVR 在 8B 上对数学/IF 有实质提升（MATH 42.0→43.7、GSM8K 84.3→87.6、IFEval-strict 81.1→82.4），70B 上已饱和（GSM8K 93.5→93.5）。
- 主结果 8B：64.8 vs Llama 3.1 8B Instruct 62.2、Qwen 2.5 7B 57.8；AlpacaEval 2 LC 胜率 34.5 vs Llama 24.2；GSM8K 87.6 vs 83.4；MATH 43.7 vs 42.5。
- 主结果 70B：76.0 vs Llama 3.1 70B 73.4、Qwen 2.5 72B 71.5、GPT-4o-mini 69.6、Claude 3.5 Haiku 75.3；AlpacaEval 2 49.8 vs Llama 33.4、vs GPT-4o-mini 49.7；安全均值 88.3 vs Llama 76.5。
- 局限：OpenMathInstruct-2 只用 50,000 的 multi-skill selection 具体采样策略论文没给；14,973 道 IF 可验题从约束模板批量生成的细节、Persona IF 有效而 Persona Math/Code 无效的原因（verifier 质量还是任务性质）未展开。

## 流程图

```mermaid
flowchart TD
    A[2332 万 prompt 池] --> B[8-gram 去污]
    B --> C[精选 SFT 93.9 万条]
    C --> D[SFT 训练]
    D --> E[外部模型与 on-policy 采样]
    E --> F[GPT-4o 四维打分]
    F --> G[DPO 偏好对训练]
    G --> H[RLVR 三万可验题]
    H --> I[二值验证器奖励]
    I --> J[70B 开发集均分 76.0]
```

## 思考题

1. Tülu 3 用 8-gram 去污（>50% token 重叠判显著、>2% 判污染），代价是中间版本"small drops in performance"；而 Evol CodeAlpaca–HumanEval 70.7%、NuminaMath-TIR–MATH 18.2% 的重叠说明开源 coding/math 数据污染极重：coding data 里"爬来的代码 vs 评测集"的污染阈值该怎么定？去污的性能代价和"分数虚高"之间怎么做取舍？
2. RLVR 在 8B 上 GSM8K 84.3→87.6 有实质提升，70B 上 93.5→93.5 零增益（饱和）；而 Online DPO、rejection sampling 根本没进最终配方：什么信号下 RL 该停、什么信号下该加数据？可验奖励的"天花板"到底是数据集饱和还是模型能力饱和，怎么区分？

相关讨论（Gemini网页版，2026-09-30）：https://gemini.google.com/app/21bded1ac781f6f6

## 与其他篇的接口

- 与 Day 37 DAPO 同源：答案转整数和写 verifier 代替标注都是把奖励噪声在数据源头掐死；RLVR 的 IF 约束模板→verifier 管线可类比 coding 的 lint 规则、格式约束、单测模板。
- coding 迁移一：on-policy 偏好采样——code 偏好数据别只用外部强模型生成，混入自己模型的 on-policy 样本，用可验信号（编译通过/单测通过）做 judge。
- coding 迁移二：去污是评测 infra 的前置成本，8-gram 全量训练集 × 评测集比对是固定工程投入，爬来的代码 vs 评测集同样要做。
- 评测纪律：开发集/未见集两套评测、开发时绝不看未见集分数，coding eval harness 的 holdout 测试集必须物理隔离。
- Persona Hub 式合成（约 250K 人设 × 任务约束）是防合成数据模式塌缩的低成本多样性来源，code 合成 prompt 可照抄。

<!-- viz:stats: SFT 939,344条 | DPO 8B 271,409对 | RLVR 29,946题 | 70B开发集均分76.0 -->
<!-- viz:flow: 2332万prompt池 → 8-gram去污 → SFT → DPO → RLVR -->
<!-- viz:bars: 8B SFT 60.4 | 8B DPO 64.4 | 8B RLVR 64.8 -->

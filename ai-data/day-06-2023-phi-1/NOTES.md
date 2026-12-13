# Day 06 — Textbooks Are All You Need (Phi-1)

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-06-2023-phi-1/

- 子脉络：预训练/合成线（合成教科书、数据质量）
- 出处：Gunasekar et al.，2023，arXiv:2306.11644
- 链接：[https://arxiv.org/abs/2306.11644](https://arxiv.org/abs/2306.11644)

## 为什么读

合成线上第一个「合成不为量、为结构」的证明：web code 的问题不只是噪声重复，而是没有教学结构；把数据做成教科书，用密度 × 组织结构替代堆 token 量，小模型也能学会推理模式。

## 大纲

- 问题：scaling 叙事下堆 web code，但 The Stack 级语料又臭又长又重复，概念、例子、练习被打散，1.3B 小模型没有容量从 100B 噪声里自己归纳推理模式。
- 核心命题：数据替模型做一部分归纳偏置——「概念 → worked example → 练习」三件套把推理模式和验证闭环压进同一短上下文，「怎么做对」与「为什么对」相邻共现；用 scaling law 语言说，高质量结构化数据放大了有效数据量。
- 数据一（判别选）：classifier 给 The Stack 的 Python 文件打「教育价值」分，选出解释性强的 textbook-like 文件 6B tokens，保留真实 API、长尾库调用等 grounding；massive dedup + benchmark decontamination。
- 数据二（生成造）：GPT-3.5 按主题章节结构化合成 CodeTextbook 1B tokens（概念 → 例子 → 练习），提供 web 上不存在的 pedagogical 结构；6B:1B 是「现实锚定 + 结构注入」的折中，纯合成会坍缩成教师先验，纯筛选受限于 web 已有分布。
- 数据三（格式对齐）：CodeExercises 为 10k 级合成小练习 + 解法做微调，学的是 HumanEval 要的答题格式而非知识——50.6% 里有一部分是格式分；格式对齐数据与能力数据是两种数据（Day15 R1 cold-start 的早期影子）。
- 训练：1.3B Transformer，8 张 A100 训 4 天，先预训 6B+1B 再在练习上微调；compute 极小、可复现门槛低是 feature，影响力正来自「小预算可跑的配方」。
- 结果：Phi-1（1.3B）HumanEval pass@1 50.6%、MBPP 55.5%，超过当时很多 7B–15B 直接在 web code 上训的模型。
- 结果：Phi-1-small（350M）同流程仍 45% HumanEval——350M 记不住多少事实，学会的是模式，模式只能从结构化数据高效提取。
- 局限一：合成代码未经执行验证，GPT-3.5 的幻觉错误解法被当 ground truth 蒸馏进模型；Day16 Qwen2.5-Coder 的 parser+exec+LLM 三级过滤正是补「答案对不对」这道门。
- 局限二：教师泄漏防不住——n-gram 去重挡不住 GPT-3.5 训练时见过 HumanEval，教师记忆经出题风格/解题套路渗入，50.6% 里多少是教师记住答案，论文无法回答；引用该数字须加此限定。
- 局限三：章节式生成有模板坍缩风险，DP/图/贪心等算法范式覆盖是否均匀无多样性度量；「干净」与「多样」是 trade-off（Day19 Vendi 视角），不是免费午餐。
- 局限四：证据只在短函数级（HumanEval/MBPP 单函数短题），repo 级、多文件协作、长尾库调用无证据；纯教科书会不会掉长尾 recall 未量化（Day29 SWE-Gym 是后来者）。
- 局限五：「知识可压缩成讲解」只对推理密集的封闭域成立，对不可压缩的长尾事实（API 签名、版本号、冷门库行为）不成立；6B web 精筛保留了部分 grounding，但两部分各自贡献未量化。
- 局限六：「像教科书」classifier 学的是风格（注释多、解释性强）不是正确或有用，会系统性偏好教程式 verbose 代码、筛掉生产级简洁代码；「教育价值」打分器的定义本身是价值判断，Day07 用模型当打分器时继承同样问题。
- 遗产：把「数据质量 > 数据规模」从口号变成人人可跑的实验；classifier 选高质量是 FineWeb 式管线的精神前驱，educational value 评分思想被 Llama 3 放大到工业级。

## 流程图

```mermaid
flowchart TD
    A[The Stack 原始 code] --> B[classifier 选 textbook-like 文件]
    B --> C[去重与去污染得 6B 精筛 web]
    D[主题章节大纲] --> E[GPT-3.5 合成 CodeTextbook 1B]
    E --> F[合成 CodeExercises 练习与解法]
    C --> G[1.3B 预训练 6B 加 1B]
    F --> H[练习微调做格式对齐]
    G --> H
    H --> I[HumanEval 50.6%]
```

## 思考题

综合 **Day06 Phi-1、Day16 Qwen2.5-Coder、Day27 OSS-Instruct**：

**(a) 格式 vs 正确性：2×2 消融。** Phi-1 证明了"教科书格式"（结构化、带讲解）有用，但它的合成代码**未经执行验证**；Qwen2.5-Coder 证明了 parser+exec 三级过滤有用，但它没碰"格式"这个变量。设计实验区分两者对 HumanEval 的各自贡献：

$$\text{格式} \in \{\text{raw}, \text{textbook}\} \times \text{验证} \in \{\text{未验证}, \text{exec验证}\}$$

四个格子各训一个同预算 proxy 模型。

- 预测四个格子的 HumanEval 排序并给出理由（提示：想想"格式好但答案错" vs "格式糙但答案对"，哪个更糟？）。
- 再回答：在 **SFT（teacher-forcing 模仿）** vs **RL（verifiable reward 过滤）** 两种设定下，"格式好但答案错"的数据危害是否相同？为什么？（提示：SFT 的 loss 是对 token 分布的模仿——错答案的每个 token 都在被鼓励；而 RL 的 reward 只认最终执行结果。把"模仿"和"验证"两种学习信号的数学形式写出来对比。）

**(b) 干净 vs 现实：谁更容易坍缩。** OSS-Instruct **有意保留不完整 solution** 保现实性，Phi-1 狠删只留干净教科书。从 Day24 D4（语义去重+原型剪枝）和 Day19 Vendi（kernel 熵多样性度量）的视角看：哪种策略更容易导致训练分布坍缩？给出在你自己 500k 池上**可操作**的检测方案：用什么 embedding、算什么指标（Vendi score？簇内/簇间距离？模板 n-gram 熵？）、阈值怎么定，才能在"教科书重排"推广前发现"教科书式坍缩"？

## 与其他篇的接口

- 合成线前驱：Day21 Self-Instruct 解决「有没有指令」、Day22 Evol-Instruct 解决「难不难」，Phi-1 解决「好不好学」。
- 直接对比 Day27 OSS-Instruct（同期同题、相反维度）：Phi-1 赌 density/pedagogy（怎样让小模型学会，代价是现实性），OSS-Instruct 赌 coverage/realism（怎样让合成数据像真的，代价是干净度）；可串联——真实片段做 seed，教科书模板做结构化改写。
- 后继 Day07 Llama 3 是其工业化版本：15.6T 上多级质量打分器、code/math 专用抽取、annealing，「配方 → 工厂」。
- 互补 Day16 Qwen2.5-Coder 补正确性验证：Day27（题从哪来）+ Day16（答案对不对）+ Day06（好不好学）合起来才是 coding 合成数据完整闭环。
- 平行 Day24 SemDeDup / Day25 FineWeb：Phi-1 的朴素 n-gram 去重与 classifier 筛选，分别是语义去重与开源可复现过滤工厂的精神前驱。
- 可迁移实验：500k 合成池做「教科书重排」配对 ablation（同题同解，raw vs 概念→worked example→练习+边界测试，练习须过 execution filter），同预算 proxy 对比 HumanEval+/MBPP+、早期 loss 斜率与长尾库 recall；成立再训教育价值 classifier 对全池打分留 top 5%。

<!-- viz:stats: 1.3B 参数 | 6B 精筛web | 1B 合成教科书 | 50.6% HumanEval -->
<!-- viz:bars: Phi-1 50.6% | Phi-1-small 45% -->
<!-- viz:vs: 教科书合成数据 | 1B合成+6B精筛; 质量大于数量 || Web原生code训 | 7B-15B; 效果反输 -->

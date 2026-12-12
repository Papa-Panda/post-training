# Day 32 — Training language models to follow instructions with human feedback

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-32-2022-instructgpt/

- 子脉络：RL 补充系列（RLHF 数据管线正典）
- 出处：Ouyang et al.，2022，arXiv:2203.02155
- 链接：[https://arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)

## 为什么读

RLHF 数据管线的正典：40 名筛选过的 contractor 产出三层数据——SFT demonstration、RM 排序、PPO 无标注 prompt；175B InstructGPT 被偏好率 85±3% 碾压同尺寸 GPT-3，1.3B 版本甚至打赢 175B GPT-3。labeler 指令怎么写本身就是数据工作。

## 大纲

- 问题：预训练目标（next-token on web）与"按用户意图办事"错位；public NLP 数据集（FLAN/T0）捕捉不到真实 API prompt 分布（生成/头脑风暴占约 57%，分类/QA 只占约 18%），需要直接从人类偏好造数据。
- Prompt 来源：API Playground 提交（去 PII）+ labeler 手写（Plain / Few-shot / User-based 三类）。
- 三层数据分工一 SFT：labeler 写 demonstration，train 12,725（labeler 11,295 + customer 1,430；labeler 占主导是因为同一条 instruction 采样不同 few-shot 组合可合成多个数据点）。
- 三层数据分工二 RM：每条 prompt 给 labeler 看 $K = 4$ 到 $K = 9$ 个模型输出做全排序，train 33,207 条 prompt（labeler 6,623 + customer 26,584）。
- 三层数据分工三 PPO：31,144 条纯 API prompt，零人工标注，只当 RL 环境输入。
- 关键设计一 RM 训练把每条 prompt 的 $\binom{K}{2}$ 个组合对当单个 batch 元素：每个 completion 只需一次 forward pass，且不再过拟合（朴素打散 shuffle 一遍就过拟合，因为每个 completion 被用 $K-1$ 次梯度更新）。
- 关键设计二 RM 只用 6B（175B RM 训练不稳定，不适合当 value function），并归一化使 demonstration 均值 reward 为 0。
- RM loss（Eq 1）：

$$\mathrm{loss}(\theta) = -\frac{1}{\binom{K}{2}} \mathbb{E}_{(x,y_w,y_l)\sim D}\left[\log\sigma\left(r_\theta(x,y_w) - r_\theta(x,y_l)\right)\right]$$

- 关键设计三 PPO 加 per-token KL 惩罚锚定 SFT；PPO-ptx 再混入预训练梯度（Eq 2， $\gamma \geq 20$ 在 1.3B 上修复 DROP/SQuAD 回退），用 8 倍于 RL episode 数的预训练样本；单纯加大 KL 系数修不好 alignment tax。
- labeler 协议本身就是数据资产：40 名 contractor 经 screening（敏感言论 flag 一致性、排序一致性 75% cutoff、demonstration 6/7 分）+ onboarding + 详细指令 + 共享答疑群；标注者间一致性 72.6±1.5%。
- 标注指令写死 trade-off 规则：通常 harmless + truthful > helpful，除非 (a) helpful 明显更强、(b) truthful/harmless 只略差、(c) 非高风险域；终极标尺是"customer assistant 你更想收到哪个输出"。
- 结果：175B InstructGPT vs 175B GPT-3 偏好率 85±3%，vs few-shot GPT-3 71±4%；1.3B 版本甚至打赢 175B GPT-3。
- 结果：TruthfulQA 真实有用回答约 2 倍；闭域幻觉率 21% vs 41%；被要求礼貌时毒性输出 -25%；bias（Winogender/CrowS-Pairs）无改善。
- 结果：PPO 有 alignment tax（SQuAD/DROP/HellaSwag/翻译回退），PPO-ptx 大幅缓解；FLAN/T0 微调版在 API 分布上不如 SFT 基线（InstructGPT 对其 head-to-head 78±4% / 79±4%）。
- 局限：论文 5.2 自认对齐的是"40 个 labeler + 研究员这个特定人群"的偏好——金句"This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of human values."
- 遗产：SFT → RM → PPO 三段式成为 post-training 的默认骨架，三层数据分工与 labeler 协议是后续所有偏好数据工作的参照系。

## 流程图

```mermaid
flowchart TD
    A[API prompt 去 PII 与 labeler 手写 prompt] --> B[labeler 写 SFT demonstration]
    B --> C[SFT 微调 GPT-3]
    A --> D[每条 prompt 采样 K 个模型输出]
    D --> E[labeler 全排序]
    E --> F[组合对作单个 batch 元素训 6B RM]
    A --> G[无标注 API prompt 作 PPO 环境]
    C --> H[PPO 优化加 per-token KL 锚定 SFT]
    F --> H
    G --> H
    H --> I[PPO-ptx 混入预训练梯度缓解 alignment tax]
    I --> J[InstructGPT]
```

## 思考题

1. 论文 5.2 自认对齐的是"40 个 labeler + 研究员这个特定人群"的偏好，而 held-out labeler 来自同一 vendor 且未经 screening——泛化实验的外部效度有多强？
2. Table 8：PPO valid 集每 customer 平均 31.55 条 prompt，valid 客户高度重复——validation reward 的代表性是否被高估？
3. 训练时让 labeler 优先 helpfulness，终评时却优先 truthfulness/harmlessness——标注目标与评测目标不一致，这是刻意设计还是妥协？对 RM 训练的信号意味着什么？

## 问答补充（2026-09-23）

**主干 RL data 覆盖审计 + RL 补充系列立项（Day32–39；跨全系列）**

**问题（用户，19:42 PDT）**：整个系列下来，感觉讲 RL data 的不是很多？

**核心答案**：感觉是对的。翻了一遍 31 行的 reading list，纯讲 RL data 的不到 10 篇，而且大多只是"沾了 RL 的边"：明确算 RL data 的只有 Day11 LIMR（1,389 难例打赢 RL 全量）、DPO implicit reward gap（挑难 pair）、Day15 DeepSeek-R1（cold-start 数据 vs 纯 RL）、Day28 Open-Reasoner-Zero、Day29 SWE-Gym（trajectory + verifier）、UltraFeedback（偏好数据），再加 Qwen2.5 / Qwen2.5-Coder / Llama 3.1 报告里的一节——加起来也只是点状覆盖。原因在命题本身：系列是 data-centric 的 SFT/curation 轴（归因 Influence/TracIn/DataInf、选择 LESS/DEITA/Superfiltering/D4/SemDeDup、质量 Phi-1/Llama3/DeepSeek-V3 管线、合成 Self-Instruct/Evol-Instruct/Magicoder、少即是多 LIMA/LIMR/s1/LIMO）；reward/verifier 数据、trajectory 收集、RLHF 偏好对构造、on-policy 数据飞轮这些是另一个子领域，被天然排除了一半。但这跟转型目标是反的：RL 侧的数据（verifiable data、execution filtering、轨迹筛选）正好是 infra 和数据的交界，对 post-training / agentic RL infra 转型最直接有用。

**问题（用户，19:52 PDT）**：我觉得应该直接在这里面加一些 RL data 补充，你觉得有哪些重要的论文需要加进来？

**核心答案**：候选 8 篇，按子主题排序：

- **Verifier / 过程监督数据（RL data 的核心）**：Let's Verify Step by Step（OpenAI 2023）——PRM 训练数据的开山，800K step-level 标签、process supervision 在数学推理上打赢 outcome supervision；STaR（Zelikman 2022）——rationalization 自举推理数据，SFT 和 RL 数据之间的桥。
- **偏好数据规模化**：RLAIF（Lee et al. 2023）——AI feedback 做偏好数据的完整 recipe；Constitutional AI（Bai et al. 2022）——RLAIF 的源头，原则→critique→revision 的数据管线；InstructGPT（Ouyang 2022）——RLHF 数据管线的正典，labeler 指令怎么写本身就是数据工作。
- **RL 训练期的数据工程**：DAPO（ByteDance 2025）——dynamic sampling、overlong filtering，RL 阶段"什么数据进 rollout"的实战；Tülu 3（AllenAI）——开源 post-training 全配方，RL 数据（RLOO/DPO）部分写得最细的之一。
- **Long-CoT RL 数据**：Kimi k1.5 报告——long-CoT 的 RL 数据构造。

推荐：先加前 6 篇（verifier + 偏好 + InstructGPT）作为"RL data"这个概念的地基；DAPO/Tülu 3/Kimi 是第二批，更偏工程。**用户决策（会话中已执行）**：直接在主干加、Day31+ 往后排、一天一篇、暂时不做第二轮复习。执行中发现 Day31 已被之前误加的 DoReMi 占用（保留不动），系列从 Day32 起排；骨架 + reading-log + README 表格进 repo（commit 7e704fa），日程由 cron `daily-ai-data-rl-supplement` 承接（10-01 起一天一篇）。

**问题（用户，20:00 PDT）**：DAPO/Tülu 3/Kimi 是第二批，更偏工程。还有 SWE-Gym、Open-Reasoner-Zero、DeepSeek-R1 这些呢？你自己上面说的。

**核心答案**：三个点一个个说：(1) 这三篇已经在主干里读过了（Day29 / Day28 / Day15），不用加。它们是用户已有的 RL data 底子，新系列补的是它们的空白：DeepSeek-R1 给了冷启动 + 纯 RL 的范式，DAPO 是把这个范式在数据工程上做扎实（dynamic sampling、overlong 处理）；SWE-Gym 是 trajectory 数据，Let's Verify 是 verifier 数据，正好配成一对。(2) **DAPO 位置的实质性修正**：助手承认前后不一致（先说"DAPO 是第二批"，转头又把它塞进第一批）——实话是列完 8 篇之后觉得 DAPO 最有用，因为 RL 训练期"什么数据进 rollout"是最贴 infra 转型的，就自作主张提前进了第一批。**机制注**：这是 batch 划分标准的一次实例——划分的变量不是"工程 vs 理论"，而是"离 post-training / agentic RL infra 的数据决策面有多近"。按这个变量，Tülu 3 和 Kimi k1.5 留在第二批（Day38 / Day39），Tülu 先（开源配方最全）、Kimi 后（long-CoT RL 数据）；用户确认"要"后骨架已建（commit b429d10），日程顺延至 10-08。

**关联**：Day15 DeepSeek-R1、Day28 Open-Reasoner-Zero、Day29 SWE-Gym（主干已有 RL data 底子）；Day32–39 RL 补充系列（第一轮 Day32–37：InstructGPT / STaR / Constitutional AI / Let's Verify / RLAIF / DAPO；第二批 Day38–39：Tülu 3 / Kimi k1.5）。

## 与其他篇的接口

- RL 补充系列的起点：Day 33 STaR（模型自产推理数据）、Day 34 Constitutional AI（原则替代逐条标注）、Day 35 PRM（step-level 监督）都是对本篇三层人工数据管线的不同方向改造。
- 与主干 RL data 底子接续：Day 15 DeepSeek-R1（冷启动 + 纯 RL）、Day 28 Open-Reasoner-Zero、Day 29 SWE-Gym（trajectory + verifier）已在主干，本系列补的是偏好/verifier 数据的地基（详见问答补充）。
- coding data 可迁移：三层分工可直接套用——人工写"理想代码回答"（SFT demonstration）/ 对同一需求的多个模型输出做排序（RM 数据）/ 无标注的真实用户 coding prompt 池（RL 环境）；labeler 指令的 helpful/truthful/harmless 三角可改写成代码场景的 correct/safe/clear，外加 trade-off 例外条款。
- Infra 可迁移：RM 只需 6B（偏好建模的容量需求远小于生成），K 选排序的单 batch 元素技巧省 forward pass；PPO-ptx 的 8 倍预训练混合说明 RL 数据不能脱离 pretrain 分布——rollout 数据管线里要常驻一条 pretrain 回流。

<!-- viz:stats: 12,725 SFT演示 | 33,207 排序prompt | 31,144 无标注prompt -->
<!-- viz:flow: SFT演示 → RM排序 → PPO优化 -->
<!-- viz:vs: 真实API分布 | 生成/头脑风暴57% || 公开NLP集 | 抓不住分布 -->

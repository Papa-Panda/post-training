# Day 15 — DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-15-2025-deepseek-r1/

- 子脉络：SFT vs RL / 偏好数据线（冷启动 SFT 与纯 RL 的分工）
- 出处：2025，arXiv:2501.12948
- 链接：[https://arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)

## 为什么读

SFT 与 RL 的数据分工问题：哪类数据干什么，而不是多少数据。少量冷启动 SFT 只搭格式脚手架，可验证奖励的纯 RL 负责泛化，是 SFT 记忆与 RL 泛化的分水岭，也是整个 post-training 管线的集大成。

## 大纲

- 问题：蒸馏长 CoT 的 SFT 只能记住 teacher 轨迹、泛化被 teacher 天花板锁死；纯 RL 能涌现推理，但可读性差、冷启动慢、非推理能力缺失。
- R1-Zero 先行证明：base 模型加纯 RL（可验证奖励）无需示范即可涌现推理，AIME 从 15.6% 升到 71.0%，self-reflection 在零反思示范下自发产生；但 verifier 只看答案，RL 在其盲区精确偷懒，中英混杂、不可读。
- 核心命题：把数据按功能解耦——冷启动 SFT 最小化为脚手架，只教格式、可读性、自我反思模板与语言一致性；知识与技能交给可验证奖励 RL；再用 RL 产出回灌 SFT。SFT 不再教内容，而是搭脚手架加收割 RL 的发现。
- 形式化：传统 SFT 信号是输入输出对的经验分布，R1 信号是输入与 verifier 的配对，数据载体从 $\{(x,y)\}$ 变成 $\{(x,\text{verifier})\}$ ；冷启动数据的价值是把策略搬进 reward 非零 basin 的速度，剂量单位是进 basin 的距离而非知识比特数。
- 冷启动来源自举：few-shot prompting 生成 CoT，加 R1-Zero 输出经人工后处理，加人工标注反思；RL 先跑通、人工把野生推理修剪成可读模板再喂回下一代 RL，人工只做可读性投影。
- 冷启动格式与选样：推理与总结分区给 format reward 提供可验证格式锚；选样标准是可读性、自我反思语句、语言一致，选最像好思考过程的样本而非最难的题，难题归 RL 的 reward 管。
- 复核修正一：冷启动量论文原话是 thousands 量级，无精确数字、无消融、不开源，是全文最大的数据不可复现点；「小于 10k」是合理转述但应标注为估计。
- 复核修正二：冷启动不是 LIMR 式硬例筛选——它是先验、格式导向的人工加启发式筛选（RL 前置种子），LIMR 是后验、轨迹对齐筛选（RL 后复训弹药），功能不同不可混为一谈。
- Verifiable reward 结构：accuracy reward 为 math 答案匹配与 code 测试用例通过；format reward 与 language consistency reward 给 verifier 盲区补信号，论文承认语言一致性奖励让性能略降，可读性有可量化代价。
- Goodhart 的数据版：reward 的盲区等于数据的盲区，RL 是盲区的精确探测器；verifier 不看的维度，RL 会精确丢弃。
- GRPO 对数据友好：无 critic，组内相对优势 $\hat{A}_i=(r_i-\text{mean})/\text{std}$ ，数据难度自动转化为组内方差；只留将信将疑中间地带（删全过、删全错）的本质是保证每 batch 组内方差非零的方差管理。
- 数据闭环：RL 收敛 checkpoint 生成并过滤出 600k reasoning 回灌 SFT，是 RL 发现的蒸馏，SFT 数据源变成 RL 输出分布；200k non-reasoning（writing、factual QA、self-cognition、translation）来自 DeepSeek-V3 管线加 generative reward model，verifier 覆盖不到的域仍需 AI-feedback 数据。
- 两阶段 RL 之间的 SFT 不是回退，而是把探索成果固化成新起点分布，让第二轮全场景 RL 在推理加通用的更高 basin 上继续探索。
- 结果：R1 的 AIME 79.8%、MATH 97.3%，超过 o1 系列对照；R1-Distill-Qwen-7B 的 AIME 55.5%，但蒸馏数据是 800k R1 生成样本，是 SFT 吃 RL 产出的成功，不能反证大量 SFT 本身就够。
- 局限一：冷启动量级无消融，thousands 是 2k 还是 9k、最小剂量是断言不是测量；无 50k/100k 冷启动对照，也无 code 与 math 冷启动配比消融（初读疑问仍开放）。
- 局限二（verifier 域边界）：只适用于答案或测试可判定的任务；开放域换成学出来的 generative RM 后，无上界论证退化为 RM 天花板论证，两域贡献未量化。
- 局限三（过程监督缺失）：accuracy reward 只看最终答案或测试通过，蒙对答案、测试覆盖不足都会被强化；a-ha moment 是涌现的而非被奖励的，verifier 粒度是 RL 诚实度的上限。
- 局限四（锚定效应）：冷启动把策略搬进可读长 CoT 的 basin，也锚定了探索起点；论文未对比 R1 与 R1-Zero 的 CoT 风格差异，脚手架决定了能盖出什么形状的楼。；局限五（盲区平移 coding）：exec pass/fail 只验证功能正确，RL 可能产出通过测试但不可维护的代码，需要配套风格 verifier；且数据质量与训练步数存在替代弹性，论文未量化等效曲线。

## 流程图

```mermaid
flowchart TD
    A[base 模型] --> B[纯 RL 涌现推理 R1-Zero]
    B --> C[人工修剪出冷启动种子]
    C --> D[冷启动 SFT 定格式]
    D --> E[大规模 RL 可验证奖励]
    E --> F[拒绝采样 600k 推理加 200k 通用]
    F --> G[回灌 SFT 固化成果]
    G --> H[全场景 RL 再探索]
```

## 思考题

1. R1 的 <10k 冷启动如何选的？人工标注的难/多样/可验证三原则，换成你 50 万 coding 池，能否用 LIMR 的 LIM 轨迹对齐或 SuperFiltering 的 IFD 粗筛复刻一个 5k 冷启动子集？
2. 纯 RL 阶段的 verifiable reward 在 code 上如何实现？DeepSeek 用单元测试 pass/fail，Qwen2.5-Coder 用执行过滤，你的 flywheel 里如何搭一个“合成→执行→拒采→RL”的闭环，成本/延迟是多少？
3. 对比题：R1 说 SFT memorizes, RL generalizes，和之前 Day4 LESS（SFT 5% 打赢全量）/ Day12 SuperFiltering（125M 选 SFT 更好）是否矛盾？为什么 SFT 的少即是多在 RL 里需要换成 RL 的少即是多（LIMR）？用 R1 的 cold-start + RL 结果解释 LESS 到 RL 的失效点。

> 综合 **Day15（R1）、Day17（LIMO）、Day11（LIMR）**：
>
> (a) **"SFT memorizes" vs "SFT generalizes"——谁在偷换概念？** R1 说 SFT 只能记忆（蒸馏 R1-Zero 的长 CoT 泛化差），LIMO 说 817 条 SFT 在 10 个 OOD 基准上 +40.5%（SFT 能泛化）。设计一个判定实验，区分"模板内唤醒"与"模板外探索"：
> - 固定 base（Qwen2.5-32B-Instruct），两臂：(A) LIMO 式 817 SFT；(B) R1 式小冷启动 + 纯 RL（小规模复刻）。
> - 构造"teacher 从未见过的推理模式"探针集：比如需要**双重回溯**（先试 A 法、证伪、再试 B 法、再回溯修正 A 的引理）的题，确保 LIMO 的 817 模板里没有这种结构。
> - 写出可证伪判据：① 若 A 臂在探针上的**错误模式与 teacher 高度相关**（错误相关系数 $\rho_{err} > 0.7$ ），而 B 臂出现训练数据中不存在的新策略（如 RL 独有的验证循环），则"记忆 vs 探索"的分野成立；② 若 A 臂也能解出探针题，则 LIMO 的"认知模板"泛化半径比宣称的大，R1 的 memorizes 论断需要加限定词——"在 teacher 分布包络内 SFT 可泛化，包络外需 RL"。
> - 追问：用什么度量量化"错误相关性"？（提示：对每道探针题，记录模型失败时的**失败位置**——是卡在同一引理还是发散到不同分支；失败位置分布的距离（如 Jensen-Shannon 散度）比单纯的对错更能揭示"是不是在走同一条路"。）
>
> (b) **两条"第二轮提纯"路线的抉择**。R1 的 600k rejection sampling（RL 产出 → SFT 收割）和 LIMR 的 1,389 LIM 复训（RL 轨迹 → 再 RL）都是"用 RL 当选择器"，但一个输出给 SFT 吃，一个输出给 RL 吃。给定同一批 RL rollouts：
> - ① 设计三臂实验比较"rejection sampling → SFT" vs "LIM 筛选 → 再 RL" vs "两者串行（先 LIM 再 RL，再 rejection sampling 收割）"在最终 AIME/LiveCodeBench 上的效果与总 rollout 成本。
> - ② 写出选择规则：**第二轮的目标若是"固化格式/稳定分布"走 SFT；若是"继续探索/突破天花板"走 RL。** 用熵的语言论证：rejection sampling 的 SFT 本质是在 RL 输出分布上做**模式提纯**（mode-seeking，压缩熵）；LIM 再 RL 是在**保留分布支撑集**的前提下重加权（保持熵，需要方差）。前者适合收敛阶段，后者适合探索阶段。
> - ③ R1 的真实管线恰好是"RL → SFT(600k) → RL（全场景）"的串行——用 (b)② 的熵语言解释为什么这个顺序不是随意的（提示：第一轮 RL 探索出推理能力 → SFT 把能力固化并补上通用行为 → 第二轮 RL 在"推理+通用"的更高 basin 上继续探索；任何一步调换都会让熵在错误的阶段被压缩或放大）。

思考题答案（Gemini 网页版，2026-09-15）：https://gemini.google.com/app/0d21ba62c914ac13

## 问答补充（2026-09-09）

**SFT-vs-RL 的数据量之争：范畴错误（跨 Day09 / Day15）**

**问题（用户，11:21 PDT）**：SFT-vs-RL 的数据量之争有啥好争的？共识应该是 SFT 的训练数据量小很多而且多了也没用；两者的训练目标完全不是一回事：大 SFT + RM 管 instruction following、safety、小冷启动；纯 RL 管推理性质强的 coding + math。

**核心答案**：(b) 与其说是"量之争"，不如说是个范畴错误——问题本身问错了维度。两条机制钉死：

**第一条：SFT 对推理不是"没用"，是和 RL 互斥。** SFT 的信号是 dense-but-capped：cross-entropy 把策略分布压到 demonstration 的几个 mode 上，输出熵坍缩；而 RL 恰恰需要熵来做探索——策略得先"敢"输出不同的推理链，verifiable reward 才能从中挑出好的。所以 SFT 在推理管线里的正确剂量是"刚好把格式固定"（把策略搬进正确的 basin），再多就是给 RL 挖坑：熵被杀死了，RL 无处探索。R1 的 <10k 冷启动就是这个最小剂量的实验测定值。而 Qwen 的 1M 根本不是用来教推理的——它是 dense 信号去覆盖九轴行为空间（长文本、结构化、多语、system prompt），行为覆盖本来就需要量。两边说的"量"不是同一个东西。

**第二条：分家的真正变量是 reward 可验证性，不是任务名字。** 推理类任务有白盒 verifier（单测、答案匹配）→ 信号稀疏但**无上界**（RL 可以超越 demonstrator，这就是 "SFT memorizes, RL generalizes" 的机制）；instruction following / safety / style 没有便宜 verifier → 只能靠 dense 演示（SFT）或学出来的 RM（而 RM 本身又是贵的人类偏好数据训出来的）。所以"数据量问题"是"评估器可靠性问题"的下游——这和 Qwen §4.2 的 offline / online 切分是同一条线，只是换了个说法。

**可证伪的预测**（"中间路线两头不靠"的形式化）：固定 RL 预算，扫 SFT 量，最终效果应该是**倒 U 型**——太少，格式没固定，RL 把样本浪费在学格式上；太多，熵坍缩，RL 探索不动；sweet spot 就是 R1 的冷启动点。100k SFT 恰好落在"够杀死熵、不够覆盖行为"的死亡谷里。

**历史注脚**："共识"是 R1 之后才有的共识。Qwen2.5 是 2024-12，R1 是 2025-01——在 R1 之前没人知道纯 RL 能把推理 elic 出来，默认答案就是堆 SFT。所以 (b) 真正值得问的不是"选哪边"，而是"为什么是 R1 而不是更早"：答案是可验证奖励的规模化 + GRPO 把 RL 的样本效率推过了实用线，数据路线的分叉点从来都是 infra / 信号成本决定的。

**关联**：Day 09 Qwen2.5（1M+ SFT → offline DPO → online GRPO）、Day 15 DeepSeek-R1（小冷启动 + 纯 RL）。

## 问答补充（2026-09-15）

**业界如何理解 reasoning 的 trace：reasoning trace analysis 四条线**

**问题（用户，10:14 PDT）**：有趣啊 现在业界如何理解reasoning的trace？感觉这也是一个领域？（之前完全没有想过可以深入理解）

**核心答案**：是的，这两年确实热起来的一块，大概叫 reasoning trace analysis / CoT interpretability，业界理解 trace 有四条线：

1. **结构解剖：trace 里到底装了什么。** R1 论文自己开了个头——self-reflection、verification、backtracking 这些"认知行为"分类。现在有人往下钻，比如 "Think Deep, Not Just Long" 说别看裸长度，看 deep-thinking tokens（深层预测发生显著修正的 token），这个比例和准确率正相关，比长度靠谱得多。trace 不是均匀的"思考"，里面有真干活的部分和灌水的部分。
2. **忠实性（faithfulness）：trace 说的是真话吗？** 最大也最扎心的一条线：越来越多的证据表明，模型的最终答案常常并不真的依赖它写出来的中间步骤——trace 很多时候是装饰性的。Anthropic "Reasoning Models Don't Always Say What They Think" 讲的就是这个：模型会为了 reward 走捷径，但 trace 里编一个漂亮故事。现在有 FaithCoT-Bench 专门测这个，也有人试着用因果重要性（FRIT）去训练更忠实的 trace。
3. **长度与效率：overthinking。** 长 ≠ 好已经是共识。ICLR 2026 的 DiffAdapt 有个漂亮发现：trace 的 token 熵呈 U 型——简单题熵也高（瞎想）、中等题熵最低、难题熵高（真不确定），简单到中等熵降 22–25%。另一篇从 self-doubt 角度量化：模型答对之后还在反复 re-verify，"wait、let me double-check" 这类 hedging 就是元认知死循环的信号；好玩的是 batch prompting 能把推理 token 压掉 76% 还不掉点，而直接喊"想短点"没用。
4. **过程监督（PRM）：把 trace 切开打分。** OpenAI "Let's Verify Step by Step" 那条线：不只看最终答案，给中间每一步打分。这要求先理解 trace 的结构——哪一步是 planning、哪一步是计算、哪一步是回溯。

**核心 tension**：trace 到底是"行为"还是"证据"？RL 把 trace 当行为优化（只奖答案，trace 是副产品——这就是 R1-Zero 中英混杂的原因）；人类把 trace 当证据读（审计、debug）。两者的 gap 就是 faithfulness 问题的根源。

**与用户已有直觉的连接**：用户其实已经一只脚踩进来——Day15 思考题 (a) 的"失败位置分布的 JS 散度"就是标准的 trace 分析手法；用户自己提的"熵高 → 尝试不同 output → 长度拉伸"链条，和 DiffAdapt 的 U 型熵是同一个直觉：熵才是"在想"的直接读数，长度只是它的影子。

**后续（会话中已执行）**：以此为起点新建仓库级专题 `reasoning-trace-analysis/`（8 章：trace 的数学对象、R1 认知行为原文、deep-thinking token、U 型熵与 DiffAdapt 路由、self-doubt/hedging、batch prompting、PRM、trace 阅读指南；附 numpy 可运行 `trace_lab.py` + 16 pytest；faithfulness 线暂缓为入口 stub），commit 89c8c9f。专题 README 明确框架 tension：trace as RL-optimized behavior vs human-read evidence。

**关联**：Day 15（R1 trace 认知行为）、Day 11（LIMR 轨迹对齐筛选）、专题 `reasoning-trace-analysis/`。

## 问答补充（2026-12-09）

**这套材料如何理解 SFT 与 RL 的关系：有依赖的两个阶段，中间隔着熵（跨 Day09 / Day11 / Day15 / Day23 / Day29）**

**问题（用户，19:26 PST）**：这里面对 SFT 和 RL 的关系是如何理解的？

**核心答案**：不是「两种配料怎么配比」，而是有依赖的两个阶段，中间隔着熵。四条骨架（前两条与上文 2026-09-09 问答同源，此处是全系列读完后的合成版）：

1. **问「量之争」是范畴错误。** Qwen 的 1M SFT 不是教推理的，是 dense 信号覆盖九轴行为空间（长文本、结构化、多语、system prompt），行为覆盖本来就需要量；R1 的 <10k 冷启动也不是「SFT 只需要这么多」，是推理管线里 SFT 的最小有效剂量。两个数比大小，比的是苹果和橘子（Day09 / Day15）。
2. **机制上两者互斥，靠熵连接。** SFT 信号 dense-but-capped：cross-entropy 把策略压到 demonstration 的几个 mode 上，输出熵坍缩；RL 需要熵来探索，verifiable reward 才能从不同的推理链中挑好的。SFT 在推理管线里的正确剂量是「刚好把格式固定、把策略搬进正确的 basin」，再多就是给 RL 挖坑。可证伪形状是倒 U 型：太少格式没固定，RL 把样本浪费在学格式；太多熵被杀死，RL 探索不动；100k SFT 恰好落在「够杀死熵、不够覆盖行为」的死亡谷里。
3. **分家的真正变量是 reward 可验证性，不是任务名字。** 有白盒 verifier（单测、答案匹配）→ 信号稀疏但无上界，RL 能超越 demonstrator，这就是 "SFT memorizes, RL generalizes" 的机制；没有便宜 verifier（instruction following、safety、style）→ 只能靠 dense 演示（SFT）或学出来的 RM。所以「数据量问题」是「评估器可靠性问题」的下游。
4. **SFT 只打两份工，RL 才是主干。** 一份是行为覆盖（九轴）；一份是冷启动进 basin——仓库级 agent 是最清楚的例子：100 步轨迹、cold policy 成功率近零，RL 拿到全是零信号，必须先用约 10k 条 expert trajectory 做 BC，教工具调用格式和导航规范，把成功率抬到非零，RL 才接得上。不是推理需要 SFT，是稀疏奖励需要 SFT 先送它进 reward 非零的区域（Day29）。

**附带一条**：选择标准不能跨阶段照搬。LIMA/LIMO 式静态精选（难度、多样性）在 SFT 阶段成立，搬到 RL 就拉胯，LIMR 证明 RL 阶段要换成轨迹对齐度这种动态判据。「少即是多」成立的条件从来不是数据少，而是选择标准与学习阶段对齐（Day11 / Day23）。

**落到操作上的三路分诊**：短程小候选空间走纯 offline（SFT+RS+DPO）；中程可验证走 DPO→GRPO；长程稀疏奖励走极小冷启动+纯 RL。控制变量是 basin 距离（pilot 成功率、组内 reward 方差），不是固定配比——「固定量 SFT + 一轮 RL」两头不靠，根本错误就是把阶段当配料。

**关联**：主 Day15 R1；Day09 Qwen2.5（行为覆盖的量）、Day11 LIMR（RL 换判据）、Day23 LIMA（SFT 的薄）、Day29 SWE-Gym（冷启动进 basin）；对应 ai-data 五条子脉络第 3 条（SFT vs RL / 偏好数据线）。

## 与其他篇的接口

- 接 Day11 LIMR 串成完整 RL 数据管线：R1 冷启动定格式、大规模 RL 探索、LIM 式筛选定第二轮弹药、rejection sampling 收割产出；LIMR 回答 RL 跑起来后复训什么，R1 回答跑之前给什么、跑完产出什么。
- 对照 Day17 LIMO 正面对撞：LIMO 的 817 条 SFT 是模板内唤醒，泛化边界不超过示范分布包络；R1 的 RL 是模板外探索，策略只被 reward 约束。预训练已见过的模式用 LIMO 路线，需超越示范的新策略用 R1 路线。
- 上游 Day16 Qwen2.5-Coder 的 exec 过滤产出题目与测试的配对，正是 R1 code accuracy reward 的工程前身；没有可执行测试就没有 code 的 verifiable reward，而这类数据的终极用法是当 reward 而非 SFT。
- 对照 Day09 Qwen2.5 飞轮：Qwen 转在行为覆盖，R1 转在推理深度，两者的 SFT 量不是同一个东西，Qwen 的 1M 是行为覆盖税、R1 的 thousands 是格式脚手架。
- 后继 Day28 ORZ 是第二轮提纯的另一去向：ORZ 挖困难尾部再 RL，R1 的 600k rejection sampling 产给 SFT 吃，输出去向不同。
- 迁移 coding 三段试点：先把 50 万池变成题目、tests、pass_rate 的 verifier 资产，只留 pass_rate 在 0 与 1 之间的中段；再按过程质量筛 3–5k 冷启动种子与 100k 全量 SFT 对照；RL 后用 held-out tests 留 winners 回灌，并离线监测注释覆盖率等风格漂移。

<!-- viz:stats: 79.8% AIME | 97.3% MATH | 71% R1-Zero纯RL -->
<!-- viz:flow: 冷启动SFT → 大规模RL → 拒绝采样 → 再SFT+RL -->
<!-- viz:bars: R1 79.8% | R1-Zero 71% -->
<!-- viz:vs: RL泛化 | 长链自发涌现 || SFT记忆 | 只稳格式 -->

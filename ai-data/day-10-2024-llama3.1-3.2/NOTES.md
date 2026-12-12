# Day 10 — Llama 3.1 / 3.2 - Post-training Expansion, Multilingual / Long-Context / Tool Use, Distillation & Pruning for 1B/3B and Vision 11B/90B

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-10-2024-llama3.1-3.2/

- 子脉络：预训练/合成线（后训练数据引擎与小模型蒸馏）
- 出处：2024，arXiv:2407.21783
- 链接：[https://arxiv.org/abs/2407.21783](https://arxiv.org/abs/2407.21783)

## 为什么读

预训练堆量到头之后，数据工作怎么从一次性配方变成可产品化的后训练数据引擎：专项能力数据工业化、把数据选择做进训练循环、把教师模型变成数据源；与 Qwen2.5 的飞轮是两种相反的后训练架构。

## 大纲

- 定位：复用 Day07 的 15.6T（cutoff 拉到 Dec 2023），不再加预训练量级；增量在后训练——8 语言多语、128K 长上下文、tool use / function calling、6 轮 SFT+RS+DPO，外加 1B/3B 蒸馏剪枝与 11B/90B Vision。
- 核心立场（引言）：用相对简单的 SFT+RS+DPO 代替更复杂的 RL 算法，后者 tend to be less stable and harder to scale——把对齐从在线优化问题转化成离线数据策展问题，难度转移到 RM 质量与数据管线。
- 6 轮循环（§4.1.6 原文 six rounds）：每轮收集新偏好标注与 SFT 数据、从最新模型采样合成数据；模型变强 → 采样质量更高 → 数据更难，是自举的涌现课程；另有 model averaging 把不同数据/超参版本模型平均，对冲单轮数据方差。
- RS（§4.2.2）：每 prompt 采样 K 个响应（K 通常 10–30），用 RM 选最优进 SFT，用模型自己的裁判提纯数据；PagedAttention 使 RS 吞吐提升 2 倍以上，后几轮加 system prompt 引导语气/格式。
- DPO 细节：KL 系数取 0.1、LR $10^{-5}$ ；mask 掉 formatting tokens 防 chosen/rejected 共有 token 对比冲突，chosen 序列加 0.2 系数 NLL 正则防其 logprob 被对比 loss 压下去。
- 偏好数据双速消费（§4.2.1）：RM 用全部历史偏好数据（要覆盖度），DPO 只用最新 batch（要新鲜度、与当前 policy 分布对齐）——同一 preference 池两种消费速度。
- 数据质量门四件套（§4.2.3）：① topic classification（8B finetune 成分类器全量打标签）；② quality scoring（RM 取 top quartile，或 Llama-based 满分——通用 3 点量表 accuracy/instruction-following/tone，code 2 点量表 bug-identification/user-intention，两者分歧率高取并集 recall 最好）；③ difficulty scoring（Instag 意图数 + Llama-based 3 点难度）；④ semantic dedup（RoBERTa 聚类 + 簇内按 quality×difficulty 排序 + 贪心保留低相似者）——质量 × 难度二维选择加多样性，是 Day20 DEITA 三因子的人工版先驱。
- SFT 构成复核修正：论文只给百分比（General English 52.66% / Code 14.89% / Reasoning and tools 21.19% / Multilingual 3.01% / Exam-like 8.14% / Long context 0.11%），无绝对数量，初读「5.5M+」收回；合成数字是 code 域 2.7M。
- 专家模型是数据前置不是后训练调出：code expert 从主预训练分叉，在 1T tokens（>85% code）上 continued pretraining，再 LCFT 拉到 16K 上下文，然后才 SFT/DPO；multilingual expert 在 90% 多语 mix 上继续预训练——专项能力上限是那批前置数据定的，不是 6 轮 DPO 定的。
- Code 合成与 405B 自举失效（§4.3.1）：2.7M 合成 SFT 样本三路生成，execution feedback 做 source of truth（出题→写解→静态检查+自出 unit test 执行→带报错迭代修正→全过才进 SFT，约 20% 初始错误解法被纠回）；8B/70B 吃 405B 生成数据涨点明显，但 405B 吃自己生成数据无提升甚至变差——自举有规模上限，上限后必须引入外部 ground truth（机制见问答补充 Q5）。
- Multilingual SFT 构成（§4.3.2）：2.4% 人工标注 / 44.2% NLP 任务改写 / 18.8% RS / 34.6% 翻译推理数据；Blaser2.0 + LID 过滤，RM 选择前做语言匹配检查，最终轮温度固定 0.6 防 code-switching；7 种非英语 + English 共 8 语言。
- 1B/3B 蒸馏剪枝：预训练至多 9T tokens，pretraining 阶段融入 Llama 3.1 8B/70B 的 logits 做 soft target，pruning 后用知识蒸馏恢复性能——教师是数据源不是初始化，soft target 每 token 信息量远高于 one-hot，9T 的有效信息量被教师放大；复核修正：top-k 存储、温度等细节 Model Card 未披露，属工程推断，pruning 宽度/深度细节官方亦未披露。
- Vision adapter（§7）：cross-attention adapter 接 image encoder，冻结 LM 参数、只在 text-image pairs 上训 adapter——新模态数据需求被结构压缩到只训对齐层；复核修正：Llama 3.2-Vision 无独立 arXiv 论文，初读引用的 2409.17379 实为四旋翼 MPC 论文已收回，机制见 Herd 论文 §7–§8 与 3.2 Model Card。
- 结果：405B Instruct 多语/tool use/128K 长上下文接近 GPT-4o 级，8B/70B 专项能力提升，1B/3B 端侧保留大部分能力；但人类评估显示 405B 在 Hindi/Spanish/Portuguese prompt 上不如 GPT-4，是 8 语言支持度的论文内反例。
- 局限一：零数据消融——6 轮 vs 单轮、DPO vs PPO、logits 蒸馏 vs 同数据从零训、code expert 1T continued pretraining vs 纯后训练都没做；「PPO 不稳定难扩展」是立场陈述不是实验结论。
- 局限二：RM 单点故障——RS 数据门与 DPO pair 质量都依赖 RM，偏见在 6 轮中迭代放大（与 Qwen 三重偏见同构，Llama 是单重但多轮），论文未做 RM 偏见审计；Day13 难例选择正是对「RM 打分即质量」的质疑。
- 局限三：蒸馏偏见继承——教师偏见、幻觉模式、RM 偏好全被蒸进 1B/3B，小模型容量只够记忆教师分布、无力纠正，论文未量化偏见放大；多语翻译投影抹平本土表达（34.6% 翻译推理数据），Vision 冻结 LM 的深层跨模态对齐天花板无对照实验。
- 遗产：后训练数据飞轮的 Meta 版存在性证明——合成从「造文本」进化到「造带验证信号的轨迹」，管线可复制到新能力上。

## 流程图

```mermaid
flowchart TD
A[复用 15.6T 预训练基座] --> B[code 与多语专家 continued pretraining]
B --> C[SFT 人工加合成数据]
C --> D[每 prompt 采样 K 个响应]
D --> E[RM 打分选最优 RS]
E --> F[偏好对 DPO]
F -->|六轮迭代数据变难| C
F --> G[8B 与 70B 与 405B 对齐模型]
A --> H[1B 与 3B 剪枝加 logits 蒸馏]
A --> I[Vision adapter 冻结 LM]
```

## 思考题

1. Llama 3.1/3.2 的后训练为什么从PPO转成“多轮SFT+Rejection Sampling+DPO”循环？6轮迭代里每轮的SFT/RS/DPO数据是怎么分工的（比如tool use、长上下文、多语、安全性各在哪轮加）？和 Day 9 Qwen2.5 的 RM→SFT→新RM→RL self-improvement相比，稳定性/成本trade-off在哪？
2. 1B/3B的“在pretrain阶段融入8B/70B logits做distillation + pruning + 恢复训练”是怎么做的？logits做token-level target和普通CE loss怎么加权？prune用的是width pruning MAW还是depth？恢复训练用了多少tokens？和你如果把50万池用70B教师打logits蒸到1.3B相比，预期HumanEval涨多少、MMLU掉多少，infra成本是升是降？
3. 对比Day7 Llama3 (15.6T pretrain、5级瀑布、code 17%、annealing；2026-09-10 纠正：初读"code 25%"有误，见 Day07 第二轮复习 §4.1)、Day8 DeepSeek-V3 (14.8T MoE、提升 math/code 配比+去冗余保多样+FIM；2026-09-10 注：本题原前提中的"MinHash0.90 / code30%+ / FIM10% PSM"已在 Day08 第二轮复习 §4 中收回，四词在论文全文零命中，比较时以存在性而非阈值数字为准)、Day9 Qwen2.5 (18T file+repo级code 5.5T、弱模型scorer、1M SFT+多阶段RL)、Day10 Llama3.1/3.2 (复用15.6T、后训练多轮专项、1B/3B distill+prune、11B/90B vision adapter)——四家在“code占比/去重阈值/合成策略/后训练轮次/小模型化”五轴上各有什么取舍？如果你要为你50万合成池定下“25%→30% code + MinHash0.90 + FIM+exec过滤 + 1M级SFT多阶段 vs 多轮DPO小步快跑”二选一，基于这四篇论文的证据你选哪个，为什么？Infra视角：Bloom+分布式MinHash vs 弱模型scorer vs distillation logits，哪一个是18T/15T规模下的真正瓶颈？

综合 **Day10 Llama 3.1/3.2、Day13 DPO-Gap、Day09 Qwen2.5、Day15 R1**（答案不在任何一篇原文里）：

**(a) RS 与 DPO-Gap 的数据矛盾。** Llama 的 RS 策略是"每轮用 RM 选最优响应进 SFT"（§4.2.2）——要的是**远离决策边界的高质量正例**；Day 13 的 DPO-Gap 说"留 gap 最小的 10% 难对做 DPO"——要的是**贴近决策边界的难分正负例**，其中 gap $= \hat r(x,y_w) - \hat r(x,y_l)$ ， $\hat r(x,y)=\beta\log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ 。问题：设计一个统一的采样-选择框架，从每个 prompt 的 $N$ 个采样响应中**同时**产出 SFT 数据和 DPO pairs，并回答：① 为什么"RM 高分正例"和"小 gap 难对"不能是同一批数据（从 $\hat r(x,y_w)$ 与 gap 的数学关系论证）；② 你的框架里， $N$ 个响应按什么顺序被"消费"（先做 SFT 筛选还是先做 pair 构造），为什么这个顺序不能反（提示：论文 §4.2.1 "DPO 只用最新 batch"而 RM 用全历史——这个双速消费决定了什么依赖关系）；③ 在你的 500k coding 池上，这个框架的"预算分配"（多少采样预算给 SFT、多少给 DPO pair 挖掘）应该由什么信号决定（不许回答"训完看 HumanEval"，给出训练**前**可算的 proxy）。

**(b) 三条后训练路线的分诊台。** Llama 路线 = 纯 offline（6 轮 SFT+RS+DPO，无 online RL）；Qwen 路线 = offline DPO（白盒信号）→ online GRPO（RM 奖励）；R1 路线 = 极小冷启动 + 纯 RL（可验证奖励）。从"**数据信号的可验证性**"画一张二维图：横轴 = 信号可验证性（execution/答案匹配 ←→ RM 主观打分），纵轴 = 任务开放度（数学/代码推理 ←→ 开放问答/风格）。把三条路线放进去，并回答：① Llama 的"无 online RL"选择在 tool use（execution 可验证）上为什么成立、在数学推理上为什么可能不成立（提示：GRPO 的 group 相对优势 $\hat A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$ 需要什么样的奖励信号才能提供学习信号；再想想论文 §4.3.1 "405B 自举失效"的反例意味着什么）；② 对你的 coding 数据工作（目标：仓库级 agent 能力，SWE-bench 类），设计三路分诊：哪类数据走纯 offline、哪类走 DPO→GRPO、哪类走纯 RL——每路写出准入条件（什么数据信号准入）、退出条件（什么指标触发停），并论证为什么"中间路线"（固定量 SFT + 一轮 RL）可能两头不靠。

## 问答补充（2026-09-10）

### Q1：SFT + RS + DPO 是啥？（用户，10:14 PDT）

**核心答案**：Day 10 后训练数据引擎的三个齿轮。先钉符号： $\pi_\theta$ = 正在训的模型， $\pi_{\text{ref}}$ = 参考模型（通常是上一轮 SFT 模型）， $r_\phi(x,y)$ = RM 给 (prompt $x$ ，响应 $y$ ) 的打分， $\beta$ = KL 惩罚系数（Llama 取 0.1）。

- **SFT**：给定 (prompt, 好回答) 对，最小化 $-\mathbb{E}[\log \pi_\theta(y|x)]$ 。信号 dense（每 token 都有梯度），但上限被示范质量卡死——模型学不会比示范更好的东西。
- **RS**：每 prompt 采样 $K$ 个响应（论文 $K$ 通常 10–30），用 $r_\phi$ 打分只留最高分进 SFT——"用模型自己的裁判提纯数据"，解决人工写不出那么多好回答的瓶颈。
- **DPO**：在 $(x, y_w, y_l)$ 上直接优化，loss $= -\mathbb{E}[\log \sigma(\hat r(x,y_w)-\hat r(x,y_l))]$ ，隐式奖励 $\hat r(x,y) = \beta\log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ ； $\beta\log(\pi_\theta/\pi_{\text{ref}})$ 天然带 KL 约束。
- **为什么循环**：每轮 $\pi_\theta$ 变强 → 下轮采样质量更高 → RM 挑出的数据更难 → "模型变强 → 数据变难"的自举课程（涌现的 curriculum）。§4.1.6 原文 "we apply the above methods in six rounds"。
- **为什么不用 PPO**：引言 L111–113——PPO 在线 rollout + value 网络 + KL 难控，"tend to be less stable and harder to scale"；SFT+RS+DPO 全 offline，数据可攒、可审、可复用。
- **可执行纪律**：RS 的数据门（RM/judge）每轮必须用 held-out 人工抽检校准一致率（< 80% 则停轮、先回炉 RM），防 RM 偏见 6 轮迭代放大。

### Q2：思考题 (a)①——为什么"RM 高分正例"和"小 gap 难对"不能是同一批数据？（用户先给直觉，助手补数学骨架）

用户直觉：高分例子要质量特别高，小 gap 难对要质量接近，所以大概率不会是高分。

数学骨架：记 $r_w = \hat r(x,y_w)$ ， $r_l = \hat r(x,y_l)$ 。一个 pair 有两个自由度，做 45° 旋转：质量水位 $m = (r_w+r_l)/2$ ，落差 $g = r_w - r_l$ （即 gap）。

1. **正交坐标**：RS 筛的是 $m$ （只筛 $r_w$ 那一端，要冲顶）；DPO-Gap 筛的是 $g$ （要小而为正）。一个响应得分再高，也只字不提它和舞伴的落差——两个过滤器活在不同坐标轴上。
2. **梯度权重**：DPO 单 pair 梯度权重 $\sigma(-g) = 1/(1+e^{g})$ ， $g$ 越小权重越大。RS 顶分 $y_w$ 配普通 $y_l$ → $g$ 大 → $\sigma(-g)\approx 0$ ，对 DPO 贡献几乎为零。RS 正例的"顶"结构性地导致它在 DPO 里的"废"。
3. **交集 = 噪声角**： $m$ 顶 + $g$ 小的交集是 $(r_w,r_l)$ 平面右上角贴对角线的一小块 = 两个都极好的回答、偏好靠抛硬币——全池标注分歧最大的地方。DPO 在此训练学的是标注噪声，不是信号。

结论：真正教得动模型的难对住在**中等水位、小落差**区——模型在那里真分不清，而不是标注员随手。

### Q3：思考题 (a)②—— $N$ 个响应的消费顺序：先 SFT 筛选，再 pair 构造；顺序不能反（用户判断，助手给硬理由）

硬理由：**DPO 的 gap 量在一个"还没出厂的坐标系"里**。DPO loss 每一项的分母 $\pi_{\text{ref}}$ 就是本轮 SFT 之后的模型； $g = \hat r_w - \hat r_l$ 只有在 SFT 锚定 $\pi_{\text{ref}}$ 后才有定义。先造 pair = 用上一轮旧 $\pi_{\text{ref}}$ 量的 gap，SFT 一更新坐标系平移，"小 gap"可能不再是小 gap。

论文 §4.2.1 "双速消费"的依赖含义：RM 用全历史 = 外部裁判帧 $r_\phi$ 稳定、与当前策略解耦 → RS 可先行；DPO 只用最新 batch = gap 策略相对，帧是本轮 SFT 后的 $\pi_{\text{ref}}$ → 必须后行。慢消费者提供稳定的"先"，快消费者依赖新鲜的"后"——这是数据依赖图，不可反向。

两个次理由：① 去噪副作用——SFT 先拿走顶部 $k$ 个，pair 挖掘池自动避开"双顶贴对角线"噪声角；② 梯度不打架——不交消费避免同一 $y$ 在 SFT 被推高、在 DPO 当 $y_l$ 被压低。

### Q4：思考题 (a)③——500k 池的预算分配：训练前可算的 proxy（用户提议 proxy 小模型 sweep，助手补两层结构）

用户方案：小模型 + 不同配比分别训练，同一 eval 下测试——这是**第二层（标定层）**，正确但只解决常数。

**第一层（训练前可算，每轮重算）**：每轮开工前 $n_0$ 个 prompt × $K_0$ 响应做 pilot， $r_\phi$ 打分、算隐式奖励，得两个数：

- $p_{\text{SFT}}$ ：best 响应过质量线 $\tau$ 的 prompt 占比（RS 良品率）；低 → 策略弱 → 预算大头给 SFT， $K$ 开大。
- $q_{\text{DPO}}$ ：pair 中 gap 落在信息带 $[g_{\min}, g_{\max}]$ 的占比（DPO 可挖矿量）；下限排除标签噪声角，上限排除 $\sigma(-g)\approx 0$ 的死 pair。

分配规则**边际回报拉平**： $\frac{\alpha}{1-\alpha} \approx \frac{p_{\text{SFT}}\cdot v_{\text{SFT}}}{q_{\text{DPO}}\cdot v_{\text{DPO}}}$ ， $\alpha$ = SFT 采样预算占比。

第二层标定 $v_{\text{SFT}}, v_{\text{DPO}}$ （"一个好 demo / 一个好 pair 值多少"）用 1B 小模型 × 2–3 种配比跑一次即可。动态含义：早期轮策略弱 → $\alpha$ 大（SFT-heavy）；后期轮 gap 收窄进信息带 → $\alpha$ 下降转 DPO。答案不是数字，是**控制器**—— $\alpha$ 的 schedule 就是 basin 距离的度量。

### Q5："405B 自举失效"具体指什么？出自哪篇论文？（用户，11:33 PDT；原文已核对）

出自 **Llama 3 Herd 论文**（arXiv 2407.21783）§4.3.1 "Synthetic data generation: execution feedback"。原文：

> "The 8B and 70B models show significant performance improvements when trained on data generated by a larger, more competent model. However, our initial experiments revealed that **training Llama 3 405B on its own generated data is not helpful (and can even degrade performance)**. To address this limitation, we introduced execution feedback as a source of truth, enabling the model to learn from its mistakes and stay on track."

背景：code expert 的合成 SFT 数据（2.7M 中的约 1M 走此路线）——模型自己出题、自己写解。8B/70B 吃 405B 生成的数据涨点明显（向下蒸馏）；405B 吃自己的生成数据无用甚至掉点。解法：引入模型之外的真值源 execution feedback——出题 → 写解 → parser/linter 静态检查 + 自出 unit test 容器执行 → 失败则带 stdout/stderr/return code 迭代修正 → 全过才进 SFT；约 20% 解法初始错误被纠回。

机制（转述，非论文原话）：向下蒸馏成立因 teacher 分布有 student 没有的信息（净流入）；405B 自采样分布即自身已表示的分布，信息净流入为零，且自身系统性错误模式会被当示范强化——即 "can even degrade" 的来源。注意论文措辞是 "initial experiments revealed"，是作为引入 execution feedback 的动机，不是一次大规模消融。图谱位置："自举有规模上限"在工业论文中的最早书面证据。

## 问答补充（2026-09-10）

**思考题 (b)：tool use vs 数学推理的路线分野 + 仓库级 agent 三路分诊（跨 Day10 / Day13 / Day15 / Day29）**

**问题（用户，11:20 PDT）**：b1/ tool use 不需要强推理，匹配比较多；b2/ 三路分诊不知道，你讲讲。

**核心答案**：

**b1 的机制翻译**：GRPO 的组相对优势 $\hat A_i = \frac{r_i - \text{mean}(\mathbf r)}{\text{std}(\mathbf r)}$ 能提供学习信号，当且仅当 $\text{std}(\mathbf r)$ 显著大于 0——组内得有方差。全对/全错则 $\hat A_i = 0/0$ ，无梯度方向（这就是 R1 系按难度过滤 prompt、只留"将信将疑"中间地带的原因）。tool use 的行为空间小（意图→API 签名映射 + slot filling）， $K\in[10,30]$ 的 offline 采样基本枚举完候选，execution 一跑对错立分，方差天然存在——**它的学习信号不需要在线探索来制造**，所以 Llama 纯 offline 成立。数学推理链长，正确 trajectory 在当前策略下是稀有事件，offline 采 $G$ 条大概率全错 → $\text{std}(\mathbf r)\approx 0$ → GRPO 断粮；online RL 的作用是让策略在训练中自己动起来，把 group 分布推回可学习区。§4.3.1 "405B 自举失效"是同一机制的 offline 版证据：采样分布锁死在生成器能力内、无外部信息注入；打破它需要外部真值（tool use 的 execution）或让 reward 在线带策略发现超典型采样更好的 trajectory（数学）。

**b2 三路分诊**（每路只写准入/退出，不写固定配比）：

- **Route A 纯 offline（SFT+RS+DPO）**：准入 = 短程行为 + 候选空间小到 offline $K$ 采样可覆盖 + 信号可白盒验证（tool-call JSON 格式、单函数生成、复现脚本模板）。退出 = 连续两轮边际增益 < 1pt 或 RS 良品率 > 90%。
- **Route B offline DPO → online GRPO**：准入 = 中程任务（5–20 步）+ 可验证 outcome + pilot 显示已进 basin（非零成功率）但 offline 增益见顶（debug 小循环；reward 按测试翻转数，中间里程碑稠密化）。退出 = 组内 $\text{std}(\mathbf r)\to 0$ 或边际增益 < 阈值；成功率长期为 0 则**退回** Route A 补 SFT。
- **Route C 极小冷启动 + 纯 RL**：准入 = 长程（50+ 步）+ 稀疏 outcome reward + 需超越示范分布的探索（完整 SWE-bench 任务）；冷启动只给格式（约 10k trajectories），不给"怎么做对"的示范。退出 = 同 Route B 的方差/边际准则；连续 $N$ 轮零增长先查 reward 稀疏度（加白盒里程碑），不加 SFT。
- **为什么"固定量 SFT + 一轮 RL"两头不靠**：对 Route A 的任务 RL 纯属加戏；对 Route C 的任务固定量 SFT（如 100k）最可能落入"够杀死熵、不够覆盖行为"的死亡谷假说区间（熵被压低锁死探索），一轮 RL 又不够推出 frontier。根本错误是把 SFT/RL 当可加配料，而它们是有依赖的阶段（同 (a)② 的依赖图）；真正的控制变量是 basin 距离，即 (a)③ 的控制器（ $p_{\text{SFT}}$ 、 $q_{\text{DPO}}$ 、pilot 成功率）。

**关联**：Day 10（§4.3.1 自举失效）、Day 13（DPO-Gap）、Day 15（R1 纯 RL）、Day 29（SWE-Gym 仓库级环境）。

## 与其他篇的接口

- 前驱 Day07 Llama 3：15.6T 瀑布回答「数据怎么搭」，Day10 回答「基座训完后数据团队干什么」；最终配比 50/25/17/8 中 25% 是 math+reasoning 不是 code（Day07 复核）。
- 直接对比 Day09 Qwen2.5：Qwen 是 SFT → offline DPO（白盒）→ online GRPO 两阶段带 online，Llama 是 6 轮纯 offline 无 online RL；共同点是不用 PPO、都用 RM 当数据门、都零消融——Llama 更便宜稳定可审查，天花板可能低于 online RL（Day15 R1 为反例）。
- 偏好支线 Day13 DPO-Gap / Day11 LIMR：Day10 是 preference pair 的供给者，Day13 是筛选器（gap 小的难对留 10% 打赢全量），合起来才是完整故事——规模化生产出的 pairs 里 90% 可能是水。
- 正交 Day08 DeepSeek-V3（预训练之中表示重写 vs 预训练之后产品化，可叠加）；合成用途分野对 Day06 Phi-1（pretrain 教科书合成 vs post-train 专项轨迹合成）。
- 选择线 Day04 LESS / Day05 DataInf：Llama 不用梯度影响，用 RM/人工偏好做选择，RS/DPO 的 pair 就是「对偏好影响最大」的子集，更便宜可产品化。
- 可迁移实验：500k 池按能力维切分跑 2–3 轮离线小步快跑（轮数由边际增益阈值决定、RM 每轮 held-out 人工校准一致率、抄四件套 QC）；tool 轨迹合成 + execution filter，失败轨迹直接做 DPO 负例零 RM 成本；pretrain-time distillation 小规模验证并查教师偏见继承。

<!-- viz:stats: 128K 长上下文 | 8语言 多语 | 1B 小模型蒸馏 -->
<!-- viz:flow: 多轮SFT → 多轮RS → DPO → 蒸馏剪枝 -->
<!-- viz:vs: 后训练飞轮 | 数据飞轮+蒸馏剪枝 || 预训练堆量 | 15.6T已到头 -->

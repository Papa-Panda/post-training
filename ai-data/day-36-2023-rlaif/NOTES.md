# Day 36 — RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-36-2023-rlaif/

- 子脉络：RL 补充系列
- 出处：Lee et al.，2023，arXiv:2309.00267
- 链接：[https://arxiv.org/abs/2309.00267](https://arxiv.org/abs/2309.00267)

## 为什么读

RLHF 有效但人工偏好标签贵、难规模化；本篇首次直接对比人 vs AI 反馈，回答 AI 标注能否平替人工，并顺带测两个更激进的问题：标注器可以小到什么程度、能不能跳过 RM。ICML 2024。

## 大纲

- 问题：Bai et al. 2022b 首次提出 RLAIF（Day 34 Constitutional AI 的人+AI 混合），但从未做过人 vs AI 反馈的直接对比。
- 标注器：PaLM 2 L（instruction-tuned、未做过 RL）纯 off-the-shelf 做 AI labeler；策略与 RM 基座都是 PaLM 2 XS，大模型只做离线标注，小模型做训练与推理。
- prompt 结构：Preamble（Base 版只问哪个好；Detailed 版模仿给人工标注员的详细评分指令）+ few-shot exemplars（可选）+ 待标样本 + Ending；取 token "1"/"2" 的 log-prob 做 softmax 得 soft 标签（如 [0.6, 0.4]）。
- soft 标签蒸馏：不 argmax 成硬标签，保留分布以 cross-entropy 训 RM；RM 本质是 AI labeler 的压缩版，信息量多于 one-hot。
- 位置偏置对消：每对候选调换顺序标两次、结果平均，几乎零成本；小尺寸 labeler 偏置更严重。
- CoT elicitation：先让 LLM 写 rationale，再拼回 prompt 打分，普适涨点；但自洽性采样（温度大于 0 采样多条 rationale 平均）严格降点，不要加。
- few-shot 反直觉：只在 harmless 任务涨点；摘要/helpful 上 exemplars 越多对齐度越低，10 次随机试验最高也只追平 Base 0-shot 的 76.1%——任务 labeler 本来就懂，exemplar 是干扰。detailed preamble 只对摘要有效。
- 标注实验规模：为快速迭代下采样到每任务 3–4k 例（训练 split 的 15% / 10% / 10%）；摘要只留人工高置信例（confidence 1/2/8/9）。最优 prompt 比 Base 0-shot 高 +1.9% / +1.3% / +1.7%（摘要/helpful/harmless）。
- RL 训练：带 baseline 的改进 REINFORCE，policy/value 均从 SFT 初始化，作者认为比 PPO 简单但够用；评测三件套为 AI Labeler Alignment、人工盲排 Win Rate、Harmless Rate（每条独立判 harmless/harmful）。
- 主结果：摘要 vs SFT，RLAIF 71% vs RLHF 73%（差异不显著）；helpful 63% vs 64%；头对头 50% / 52%，与 50% 无显著差异。RLAIF 还 79% 胜过人工参考摘要（RLHF 80%）。
- 无害对话：harmless rate RLAIF 88% ＞ RLHF 76% ＞ SFT 64%，显著超过；AI 标注器对齐度 78.0%，已达人工互评水平（73%–77%）。
- 标注器规模：对齐度 L 78.0% → S 73.8% → XS 62.7%，单调正相关；但 canonical RLAIF 里 labeler 只跑一次、不进 RL 循环，用更大的 labeler 做离线标注并不贵。AI 标注比人工便宜 10 倍以上。
- 自改进：同尺寸标注器（PaLM 2 XS）仍 68% 胜 SFT（与 71% 的差异 p=0.07，不显著）；helpful 上 d-RLAIF 用与初始策略同一 checkpoint 打分，构成严格自改进。
- d-RLAIF：LLM 直接 1–10 打分，加权分数 $s(y|x)=\sum_{i=1}^{10}iP(i|y,x)$ 归一化到 [-1, 1] 当 reward，跳过 RM 训练，顺带解决 RM staleness（RM 训在初始策略分布上，策略越训越 OOD）。摘要 74% 胜 SFT、头对头 60% 胜同尺寸 RLAIF（显著）；helpful 66% 胜 SFT。
- 失败与局限：人+AI 混合反馈没超过纯人工；Stanford Human Preferences 数据集上校正长度偏置后 RLHF/RLAIF 都没涨，长度偏置是偏好评测的老坑。定性上 RLHF 有时幻觉、RLAIF 有时不流畅，70 例盲评 accuracy/coverage/coherence 无显著差异。
- 未决问题：位置偏置对消只是两次推理平均，coding 长 patch 对的顺序效应更强时是否够用；78.0% 对齐度是否已是偏好任务天花板；d-RLAIF 的 1–10 打分标尺漂移怎么校准。

## 流程图

```mermaid
flowchart TD
    A[候选回复对] --> B[PaLM 2 L 写 rationale]
    B --> C[拼回 prompt 打偏好标签]
    C --> D[调换顺序再标一次]
    D --> E[平均对消位置偏置]
    E --> F[soft 标签训 RM]
    F --> G[REINFORCE 训练策略]
    G --> H[人工 win rate 评测]
    I[LLM 直接 1-10 打分] --> J[加权求 reward]
    J --> G
```

## 思考题

1. Day34 的 Constitutional AI 也是 AI feedback——它用"宪法原则→self-critique→revision"定义对错，RLAIF 直接用 LLM 当偏好标注器：两者在"谁定义对错"上有何本质区别？coding data 里哪种更适合"哪个 patch 更好"这类偏好？
2. Day35 的 PRM 花 800K 人工 step 标签换精度，RLAIF 证明 AI 标注可平替人工偏好：coding 的 code review 偏好数据，AI labeler 的对齐度天花板是人工互评一致率吗？CoT + 位置偏置对消这套 recipe 能直接搬吗？

相关讨论（Gemini网页版，2026-09-28）：https://gemini.google.com/app/39e98a837a007ae1

## 与其他篇的接口

- 接 Day 34 Constitutional AI 的 AI feedback 线：那里 AI 按宪法原则 critique/revision，这里 AI 直接当偏好标注器并蒸馏进 RM。
- 与 Day 35 PRM 对照：800K 人工 step 标签换精度 vs AI 标注平替人工偏好，两条路的成本/精度取舍。
- coding 迁移一：patch 偏好对的 AI 标注可直接搬先写 rationale 再打分 + 调换顺序对消位置偏置；先用 3–4k 高置信人工偏好测对齐度（天花板约人工互评一致率），达标再大规模铺开。
- coding 迁移二：d-RLAIF 式捷径——LLM 直接 1–10 打分当 reward 跳过偏好对到 RM 蒸馏；verifier/PRM 训练前可先用 LLM judge 直接打分做数据筛选，在线打分也解 RM staleness。
- Infra 视角：大小模型分工，大模型只做离线一次性标注、小模型做策略/RM 训练与在线推理，算力账好算；d-RLAIF 把大模型放进 RL 循环，在线打分成本要重估。

<!-- viz:stats: 摘要win rate RLAIF 71% | RLHF 73% | 头对头打平50% -->
<!-- viz:flow: 候选回复对 → LLM偏好标注 → 位置偏置对消 → soft标签训RM → RL训练 -->
<!-- viz:bars: 无害harmless率 RLAIF 88% | RLHF 76% | SFT 64% -->

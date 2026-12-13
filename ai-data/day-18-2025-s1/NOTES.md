# Day 18 — s1: Simple test-time scaling

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-18-2025-s1/

- 子脉络：选择线（SFT 1k + test-time scaling）
- 出处：Muennighoff et al.，2025，arXiv:2501.19393
- 链接：[https://arxiv.org/abs/2501.19393](https://arxiv.org/abs/2501.19393)

## 为什么读

R1/o1 用大规模 RL 同时解决会想和想多久，s1 把两者解耦：1k 精选轨迹 SFT 装上长思考行为，budget forcing 把 thinking 长度变成解码旋钮。它与 LIMO 双盲互证少即是多，又把 scaling 轴搬到推理时算力。

## 大纲

- 核心命题：(a) 过程行为安装（s1K 1k 轨迹装长思考加自我修正）与 (b) 推理算力弹性（budget forcing）正交，SFT 装行为、TTS 给算力，无需大规模 RL。
- 数据来源（复核修正）：59,029 题来自 16 源（NuminaMATH 30,660、AIME 1983–2021 历史题、OlympicArena 4,250、OmniMath 4,238、AGIEval 2,385，另自建 s1-prob 182、s1-teasers 23）；全部轨迹由 Google Gemini Flash Thinking API 生成，是策展过的蒸馏，不是去蒸馏。
- 去污染（复核修正）：8-gram 对 MATH500 / GPQA-Diamond / AIME24 去污染加去重，不是 13-gram。
- Quality 滤：API 错误丢弃（→54,116），格式问题丢弃（→51,581），384 条可信源直接锁定；滤的是格式不是答案对错。
- Difficulty 滤：Qwen2.5-7B 与 32B 各解一遍、Claude 3.5 Sonnet 判分，两模型都错才留（→24,496）；另以轨迹长度作难度代理。论文未披露「4/4 全错」类阈值。
- Diversity 滤：Claude 3.5 按 MSC 分类分 50 域，先均匀抽域、再域内按长度偏好抽题至 1,000，是配额式多样性不是训后去重。
- 过程与答案分离：s1K 只有 53.6% 最终答案正确，近一半答案错的轨迹照样教出高分——SFT 拟合的是思考的状态转移算子（检查、回溯、修正），不是答案记忆。
- Budget forcing 双向旋钮：Max 侧 append 终止 thinking 的 delimiter 强制交卷；Min 侧压住 delimiter、append "Wait" 逼继续反思。前提是模型已装 thinking 模式，s1K 是安装 delimiter 行为的最小剂量。
- 训练成本：Qwen2.5-32B-Instruct，5 epochs / batch 16 / 共 315 步 / lr 1e-5 余弦 / AdamW / bfloat16，16×H100 仅 26 分钟；但这是训练成本，真数据成本含 59k Gemini 轨迹加 Claude 全量判分与分类。
- 结果口径（复核修正）：s1-32B 为 AIME24 56.7 / MATH500 93.0 / GPQA 59.6；摘要 50%→57% 是 budget forcing 前后 50%→56.7% 的四舍五入；超 o1-preview（非 o1）最高相对 27%。
- 消融：随机选 / 只选最长 / 只选最多样，AIME24 都掉约 30%；训全量 59k 池不比 1k 好。三标准是乘法关系，未策展数据是稀释剂而非中性。
- 局限一：过程/答案分离的剂量曲线没测，正确率降到 30%/10% 或中间逻辑全错时是否还有效未知。
- 局限二：难度自参照——用 Qwen 家族双失败定义难、再微调同家族模型，筛出的可能是家族共享盲区；LIMO 用异家族多采样，自参照更轻。
- 局限三：去污染只有 surface 级，池含 AIME 历史题，56.7% 里模板迁移与见过同构题不可分。
- 局限四：只在 32B 验证，7B 上 s1/LIMO 模板已证失效（LIMR §3.3：SFT 15.8 vs RL 32.5），结论外推边界是 32B+；且未做 1k 加 BF vs 1k 加 RL 的路线成本 head-to-head，BF 正斜率在 coding 上未证。

## 流程图

```mermaid
flowchart TD
    A[16 源 59029 题] --> B[Gemini Flash Thinking 生成轨迹]
    B --> C[8-gram 去污染与去重]
    C --> D[Quality 格式过滤]
    D --> E[Difficulty 双模型都错过滤]
    E --> F[Diversity 50 域配额采样]
    F --> G[s1K 1000 条长链]
    G --> H[Qwen2.5-32B-Instruct SFT]
    H --> I[budget forcing 控制 thinking 长度]
    I --> J[AIME24 与 MATH500 及 GPQA 评测]
```

## 思考题

1. 综合 **Day18（s1）、Day17（LIMO）、Day04（LESS）**：

   (a) **"过程 vs 答案"的归因实验**。s1 保留 46% 答案错的轨迹仍有效（过程 > 答案）；LIMO RQ1 证明 L5 vs L1 链质差 15pp（链质重要）。设计 2×2 消融：同一题集，{答案对，答案错} × {过程好（含检查/回溯/修正），过程坏（灌水/跳步）}，四组各 250 条，同基座（Qwen2.5-32B-Instruct）SFT，比 AIME/MATH delta。可证伪判据：若"过程好 + 答案错" ≈ "过程好 + 答案对" >> "过程坏 + 答案对" → s1 机制得证：SFT 拟合的是*状态转移算子*（思考行为），不是答案记忆；R1 的"SFT memorizes"刻板印象需要修正为"SFT memorizes 行为模式，好的过程 memorization 是有益的"。若"答案错"组显著差 → s1 的 53.6% 只是"错得不够离谱"的幸存者偏差，过程/答案分离不成立。追问：把"过程好坏"换成 LIMO 的 L5/L1 人工分级，15pp 的 gap 在"答案错"组里是否还存在？

   (b) **"难"的自我参照实验**。s1 用 Qwen2.5-7B/32B 双失败定义难（同家族、自参照）；LIMO 用 7B 粗筛 + R1 级异家族多采样（跨家族）；LESS 用目标梯度（任务参照）。同一 59k 候选池，三臂各筛 1k：A = s1 式同家族双失败；B = LIMO 式异家族失败率；C = LESS 式目标梯度相似（目标任务 = AIME/MATH）。同基座 SFT 比 delta。判据：若 B > A → "难"需要跨家族验证，同家族双失败筛出的是家族共享盲区（呼应 9/9 Q&A 情形二：自我参照评估器的系统性跑偏）；若 C 最优 → 推理任务上梯度代理仍有效，s1/LIMO 的启发式有算法化空间。关键控制：LESS 的目标梯度来自 7B 还是 32B？若用 7B 梯度选给 32B 训，是否复现"错误切空间"跑偏——把 9/9 情形三的思想实验和 s1 的难度定义放在同一个实验里对质。
2. 没看懂的 / 想深挖的 1 个问题：s1 和 LIMO 同 1k 规模但 s1 thought 平均 9k vs LIMO 3k，是否说明 coding 需要更长 thought？Qwen2.5-32B 基座是否足够，还是 7B 也可复现 50% AIME？若换 7B Qwen2.5-Coder，1k 是否仍有效还是需 3k？这对 7B coding冷启动的可迁移阈值至关重要。

思考题答案（Gemini 网页版，2026-09-19）：https://gemini.google.com/app/d7b79aa9541e966a
思考题答案（Gemini 网页版，2026-09-19）：https://gemini.google.com/app/a4b7a82f4d165617

## 与其他篇的接口

- 双子 Day17 LIMO：同 1k、同基座、同三滤同结论的独立复现；表面张力（LIMO 重链质、s1 留错答案）可调和——两者一致的是 SFT 学过程分布。
- vs Day23 LIMA：同 1k 纯 SFT，选择器对立——LIMA 信品味教助手口吻，s1 信模型行为教思考行为；SFT 天花板不在 SFT 本身而在解码时第二缩放轴。
- 镜像 Day11 LIMR：7B 判决给少即是多加上容量条件——32B 靠模板唤醒，7B 靠自己探索 RL。
- vs Day15 R1：分叉竞争——R1 冷启动加纯 RL 涌现长链，s1 用 SFT 1k 加 TTS 达到同级，infra 更轻。
- vs Day16 Qwen2.5-Coder：exec 过滤保可执行池，s1 三滤做池上第二级精选，串联即 coding 1k 冷启动路线。
- 可迁移 coding：三滤转译（格式加 repro 门、双失败加长度代理、域配额）加「答案对错 × 过程好坏」2×2 实验，再把 budget forcing 移植到 SWE-bench 扫 thinking budget 验证 TTS 是否为 coding 第二缩放轴。

<!-- viz:stats: 1000条 长链 | 1.7% 入选率 | 56.7% AIME24 -->
<!-- viz:flow: 难度筛 → Gemini蒸馏轨迹 → 完整性 → 强制续写 -->
<!-- viz:bars: s1 56.7% | o1-preview 44.6% -->
<!-- viz:vs: SFT+TTS | 1k数据+推理时缩放 || 大规模RL | 可被替代 -->

# Day 20 — DEITA: What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-20-2023-deita/

- 子脉络：选择线（三因子自动选择）
- 出处：Liu et al.，2023，arXiv:2312.15685
- 链接：[https://arxiv.org/abs/2312.15685](https://arxiv.org/abs/2312.15685)

## 为什么读

少即是多在 LIMR/LIMO/s1 上各用启发式，缺统一可自动化的「好」定义。DEITA 把好数据分解为复杂度 × 质量 × 多样性三维并做成可打分配方，是选择线的工程化收束。

## 大纲

- 问题形式化：在数据预算 $m$ 下选子集 $S^{(m)}_{\pi}$ 最大化对齐性能 $Q$ ；SFT 池越大简单、重复、低质占比越高，人工过滤不规模化。
- 受控设计：在 300K 高质 $X_{sota}$ 与 100K 低质冗余 $X_{base}$ 两池上做单维消融，分离三维各自贡献。
- Evol Complexity：对单样本做 Evol-Instruct 式多级演化（加深/加广/具体化/加约束/加推理），ChatGPT（gpt-3.5-turbo-0613）给同一系列变体排序打分，小种子集上蒸馏出 complexity scorer；演化产生有序序列，scorer 学相对排序而非绝对分，直接打分 5.16 vs 演化式 6.27。
- Evol Quality：同理对 response 做质量演化提升，打分蒸馏出 quality scorer；低质池上质量维度方差效应更大（6.19→5.67 vs 随机 4.93）。
- 融合： $s = c \times q$ 乘积而非加权，任一维接近 0 则整体淘汰，是 AND 语义；多轮对话按 turn 求和。
- 多样性：按 $s$ 降序贪心遍历，已选集 embedding 最近邻距离门禁（Repr Filter，出自 TAGLM），太近丢弃， $O(n \log n)$ 级无需聚类；正文未披露具体阈值，不写死 cos 数值。
- 结果：Deita-Mistral-7B 6K 为 7.22 MT-Bench / 80.78% AlpacaEval，10K 为 7.32 / 81.67，加 DPO（10K UltraFeedback 对）为 7.55 / 90.06%；LLaMA-1/2-13B 与 Mistral-7B 三基座一致打赢同基座 10 倍数据 SOTA，Open LLM Leaderboard 上 6K/10K 为 SFT 模型平均分最高。
- 评测口径（复核修正）：只有 MT-Bench、AlpacaEval、Open LLM Leaderboard（ARC/HellaSwag/MMLU/TruthfulQA）加附录人工评测，无 IFEval；初读的 HumanEval coding 子集数字论文不存在，已删除。
- 最反直觉发现：scaling 非单调， $X_{sota}$ 300K 全量不比 3K 精选好，加数据到一定量性能下降——是好数据浓度问题，但论文只有现象无归因。
- 对照证据：LIMA 1K 人工精选只有 4.29 / 41.98%，人工品味在复杂池上不如自动三因子；Alpagasus 同为 ChatGPT 打分选数据（对照数字 6.46 vs 5.61），DEITA 赢在演化式细粒度打分加三因子。
- 局限一：乘积 AND 语义系统性淘汰高质量简单指令，对齐是否不需要简单样本未测；增益集中在 coding/math/reasoning 高复杂度域。
- 局限二：scorer 蒸馏自 ChatGPT 小种子打分，复杂度观是 ChatGPT 的复杂度观，换更强标注者是否改变排序未测。
- 局限三：Repr Filter 的 embedding 多样不等于功能多样，同语义不同措辞可能被过度去重，与 Day19 kernel 即定义同坑。
- 局限四：DPO 的 10K 对是 Zephyr UltraFeedback 子集随机抽的、不是 DEITA 选的，7.55 / 90.06% 里 DPO 数据贡献未消融。
- 局限五：非单调 scaling 未归因，是低质负迁移还是 SFT dense 信号稀释（同 Day18 毒性稀释）未做实验。

## 流程图

```mermaid
flowchart TD
    A[300K 高质池与 100K 低质池] --> B[指令多级演化]
    B --> C[ChatGPT 排序打分蒸馏复杂度 scorer]
    A --> D[response 质量演化]
    D --> E[蒸馏质量 scorer]
    C --> F[乘积分数排序]
    E --> F
    F --> G[embedding 最近邻贪心去重]
    G --> H[6K 与 10K 精选集]
    H --> I[SFT 三条基座评测]
```

## 思考题

- **(a) 贪心 vs 全局**：DEITA 的多样性步骤是"分数优先的贪心最近邻去重"，Day19 Vendi 是谱熵全局度量。设计：同一 300K 池，先按 $s$ 排序取 top 30k，再用 Vendi 最大化从中选 6k（全局优化），vs DEITA 原生贪心 6k，同基座 SFT 比 MT-Bench。判据：若 Vendi 版显著更好 → DEITA 的多样性步骤是次优近似，有算法化升级空间；若持平 → 分数优先贪心已是工程最优点。
- **(b) "质量"的目标依赖**：LESS（Day04）的质量是目标任务梯度参照，DEITA 的 $q$ 是通用质量。设计：同一候选池，A = DEITA 6k，B = LESS（目标=AIME/MATH）6k，C = A∩B 交集；双评 MT-Bench（通用）+ MATH（专用）。判据：若 B 在 MATH 上大胜但在 MT-Bench 上输给 A → "质量"的定义依赖目标任务，DEITA 的通用 $q$ 在专用任务上是错的切空间（呼应 9/9 Q&A 情形三）；若 C 双赢 → 通用 × 专用的交集才是真"好数据"，配方可合并。
- 没看懂的 / 想深挖的 1 个问题：Complexity scorer用Evol-Instruct训练，是否对coding复杂度定义偏算法题而忽略系统设计？若换成AST depth / cyclomatic complexity + execution trace kernel，DEITA三因子中c分数是否更高且更贴coding质量真实？决定coding 6k集配比c>8与c=6~8阈值

相关讨论（Gemini 网页版，2026-09-20）：https://gemini.google.com/app/f615e5f9debd80bf

## 与其他篇的接口

- vs Day04 LESS：梯度相似是目标任务参照的影响，DEITA 的 $q$ 与 $c$ 是通用质量与复杂度，互补不替代；两池对照解释 targeted 方法在低质池更吃香。
- vs Day12 SuperFiltering：同小模型自动选，IFD 单维在低质池崩到 2.46（困惑度把难和烂混为一谈），Evol Complexity 稳在 5.57——显式解耦 $c$ 和 $q$ 是真正改进。
- vs Day17/18 LIMO/s1：同 less-is-more 家族，DEITA 把人工过滤变成可打分自动化配方；代价是 scorer 要蒸馏 ChatGPT，s1 双失败只用开源小模型，成本结构不同。
- vs Day19 Vendi：Vendi 给多样性公理定义，Repr Filter 贪心是工程近似；Vendi 反过来可审计 DEITA 子集多样性保留率。
- 前驱：WizardLM Evol-Instruct 提供复杂度进化，TAGLM 提供 Repr Filter，LIMA/Alpagasus 是人工与单维打分对照。
- 可迁移 coding：exec 过滤池上 $c$ 用 CF rating / AST depth / cyclomatic 演化打分， $q$ 用编译加 hidden tests 通过率加可读性， $s = c \times q$ 排序加 CodeBERT 近邻去重；质量维在低质高方差的 coding 合成池投入产出比最高，可用三臂实验验证乘积 AND 语义。

<!-- viz:stats: 6000条 三因子精选 | 5% AlpacaEval提升 -->
<!-- viz:flow: 复杂度打分 → 质量打分 → 多样性去重 → 6k精选 -->
<!-- viz:vs: 乘积排序 | 消量纲; 优2-3% || 加权排序 | 有量纲偏置 -->

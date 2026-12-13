# Day 19 — The Vendi Score: A Diversity Evaluation Metric for Machine Learning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-19-2023-vendi-score/

- 子脉络：选择线（多样性度量）
- 出处：Friedman et al.，2022，arXiv:2210.02410
- 链接：[https://arxiv.org/abs/2210.02410](https://arxiv.org/abs/2210.02410)

## 为什么读

LIMO/s1 的多样性步骤靠 embedding 余弦阈值等启发式，没有数学定义。Vendi 给多样性一个公理化标尺——有效不同元素数，是少即是多背后的数学标尺（此定位是系列语境的外推，不是原文结果）。

## 大纲

- 问题：现有多样性度量各坏一种——avg pairwise similarity 被样本数绑架，distinct-n / self-BLEU 对长度敏感，IS/FID 混质量与多样性，uniqueness/novelty 只数是否见过不度量分布形状。
- 定义：样本 $x_1,\dots,x_n$ ，相似函数 $k$ 满足 $k(x,x)=1$ 且 kernel 矩阵 PSD；归一化 kernel $K_{ij}=k(x_i,x_j)/n$ ，特征值 $\lambda_1,\dots,\lambda_n$ 构成概率分布， $VS_k=\exp(-\sum_i\lambda_i\log\lambda_i)$ 。
- 谱直觉：单位范数 embedding 加 cosine 相似时，非零特征值等于协方差 PCA 谱，Vendi 即数据集有效秩的 Shannon 版本；谱平则 $VS\approx n$ ，谱塌到单个特征值则 $VS=1$ 。
- 性质一 Effective number：全异则 $VS=n$ ，全同则 $VS=1$ ，给出「和 $m$ 个全异元素一样多样」的解释标尺。
- 性质二 Identical elements（复核修正方向）：probability-weighted 形式下合并全同样本 VS 不变——对重复是「不膨胀计数」，不是「对重复敏感」；Vendi 是分布的度量不是样本的度量。
- 性质三 Partitioning：跨子集零相似时 $VS(S_1,\dots,S_m)=\exp(H(p_1,\dots,p_m))\prod_{i=1}^m VS(S_i)^{p_i}$ ，可对分域配额 curation 做分块审计，定位哪个域拖累整体。
- 性质四 Symmetry：与样本顺序无关，度量集合不是序列。论文只证明 VS 满足四条性质，没有唯一性 claim。
- q 阶推广： $VS_q=\exp(\frac{1}{1-q}\log\sum_i\bar\lambda_i^q)$ ，q=0 趋向 rank（长尾猎手），q=1 为标准 Vendi，q=∞ 趋向 $1/\lambda_{\max}$ （塌缩检测器）；保长尾用低 q 审计，查头部失衡用高 q。
- Kernel 即定义：相似函数是输入，换 $k$ 等于换问题；embedding cos 下 VS 高只说明表示散，不说明功能散。
- 实验性质：评估/诊断论文，零训练实验——分子生成、图像生成、文本解码、GAN mode collapse、benchmark 数据集诊断；「1k 多样集打赢 10k 冗余集」及初读的下游数字（ImageNet-C +5%、LESS×Vendi +3% 等）原文都不存在，已划掉。
- 与 DPP 的关系（复核修正）：DPP 优化 $\log\det(K_S)$ ，Vendi 优化特征值熵，是不同谱目标；论文没提 greedy 算法，更无等价性，DEITA/D4 启发式只是谱家族的工程近似。
- 局限一（kernel 盲区）：同一算法题 100 种正确解法可能彼此很近而低估功能多样，同模板换数字可能很散而高估；共享 boilerplate 但功能迥异的程序会被判相似。
- 局限二（PSD 约束）：相似矩阵非 PSD 则负特征值使熵无定义，clip 负特征值扭曲度量且无论文内误差界。
- 局限三（size-coupled）： $VS\le n$ ，不同大小集合不可直接比，拿 VS 论证 1k 打赢 10k 是范畴错误； $VS/n$ 可比但论文主要用 raw VS。
- 局限四（只管散不管好）：100 条各不相同但全错的解 VS 很高，多样性与质量、难度正交，不能单独当 selection objective。
- 局限五（成本）： $O(n^2)$ 建 kernel 加 $O(n^3)$ 特征分解，100k+ 需 Nyström/采样近似，近似误差无论文内保证；greedy max-VS 当选择目标是外推，无收敛/泛化保证。

## 流程图

```mermaid
flowchart TD
    A[样本集与相似函数] --> B[构造归一化 kernel 矩阵]
    B --> C[特征分解得特征值谱]
    C --> D[特征值归一为概率分布]
    D --> E[Shannon 熵取指数得 Vendi Score]
    E --> F[q 阶谱审计长尾与头部]
    F --> G[分域 partitioning 合并审计]
    G --> H[多样性诊断结论]
```

## 思考题

1. 综合 **Day19（Vendi）、Day24（D4）、Day20（DEITA）**：

   (a) **"kernel 即定义"的证伪实验**。同一 10k coding 候选池（先过 exec 质量门）， $k_{\text{text}}$ （CodeBERT cos）与 $k_{\text{exec}}$ （hidden-test 通过向量 RBF）各 greedy 选 1k。同基座 SFT，比 HumanEval/MBPP（分布内）与 SWE-bench-lite slice（分布外）。判据：若两者打平 → 表示多样 ≈ 功能多样，cos kernel 够用，Vendi 的 kernel 选择不敏感；若 $k_{\text{exec}}$ 版在分布外显著更好 → "什么算多样"的定义权在 kernel，Vendi 只负责度量不负责定义——那所有用 embedding cos 算多样性的工作（s1 的去重、DEITA 的近邻、D4 的 SemDeDup）都在度量一个可能错的"多样"。追问：q 阶怎么选？q=0（rank，长尾敏感）选出的 1k vs q=∞（ $1/\lambda_{\max}$ ，头部敏感）选出的 1k，哪个在长尾仓库任务上更好？把 Vendi 的 q 旋钮和 D4 "保长尾"的目标放进同一个实验对质。

   (b) **Vendi 审计 D4**。取 D4 管线（SemDeDup → prototype diversification）的前/中/后三个快照，算 VS 三件套（VS、 $VS/n$ 、q=0/1/∞ 谱）。可证伪判据：若 diversification 后 VS 上升但 q=0 的 VS 下降 → D4 在压平头部的同时砍了稀有尾部，"保覆盖"不成立，prototype 步的阈值要回退；若 q=0 不降反升 → D4 的"去重+保多样"自洽，Vendi 从此可作 D4 的 nightly 质量门禁。追问：partitioning 公式允许分域独立算 VS 再精确合并——能否用它给 D4 的每个语义簇设"簇内 VS 下限"，把全局启发式变成逐簇可验证的约束？
2. 没看懂的 / 想深挖的 1 个问题：Vendi 基于 kernel，code 时不同 domain 的 kernel 定义是否应分 domain？cos kernel 在 algo 和 system 设计 embedding 上是否可区分？若换成 AST kernel 或 execution trace kernel，Vendi 是否更高且更贴 coding 多样真实？这决定 coding 1k 集的 domain 配比。

## 与其他篇的接口

- vs Day24 D4：标尺 vs 流程——Vendi 只给度量不告诉删谁，D4 给可执行流程但没写标量目标；组合是用 Vendi 当 D4 审计器，q 阶查有没有砍稀有尾部。
- vs Day18 s1：cos<0.8 是去重规则，Vendi 是多样性定义；硬阈值无公理支撑且 pairwise 判定非单调，partitioning 回答子集多样性分块合并。
- vs Day20 DEITA：DEITA 近邻去重是 max-VS 的工程贪心近似，但 diversity 只列三因子之一，因为 VS 不管质量不管难度。
- vs Day04 LESS：LESS 是 train 到 val 的影响相似，Vendi 是 train 到 train 的相似，两轴正交，可组合避免选出一堆同梯度方向难例。
- 前驱：生态学 Hill numbers / Jost 有效物种数加量子统计 von Neumann 熵，替代 avg pairwise sim、distinct-n、self-BLEU、GuacaMol uniqueness/novelty。
- 可迁移 coding：双 kernel 审计——文本 embedding cos 与 hidden-test 通过向量 RBF 各算 $VS_q$ ，gap 量化表示多样但功能单一；先过 exec 质量门再在行为 kernel 下贪心选 1k，q=0 不得下降作硬门禁。

<!-- viz:stats: 0 训练实验 | 4条 性质 | 5类 诊断实验 -->
<!-- viz:vs: Vendi多样性选 | 可微; 与样本数耦合 || 影响分数选 | 缺多样性维度 -->

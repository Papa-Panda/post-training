# Day 13 — Difficulty-Based Preference Data Selection by DPO Implicit Reward Gap

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-13-2025-dpo-reward-gap/

- 子脉络：SFT vs RL / 偏好数据线（偏好对的难度选择）
- 出处：Qi et al.，2025，arXiv:2508.04149
- 链接：[https://arxiv.org/abs/2508.04149](https://arxiv.org/abs/2508.04149)

## 为什么读

偏好数据的学习价值在训练前是否可观测？这篇用 DPO 自己的隐式奖励 gap 在训前算出每个 pair 能产生多大梯度，留最小 gap 的 10% 难例打赢全量，是偏好数据线「少即是多」的机制版。

## 大纲

- 问题：RLHF/DPO 依赖大偏好集且昂贵，高质量偏好对怎么选没有判据；全量里大量 pair 其实已被模型学会，训练算力花在零梯度上。
- 核心命题：「选小 gap」不是文学修辞的选难，而是在 DPO 自己的坐标系里做重要性采样——留下的 10% 恰好是 DPO 梯度不为零的 pair。
- 隐式奖励定义（ $\pi_\theta$ 为打分模型， $\pi_{\text{ref}}$ 为参考模型， $\beta$ 为 KL 系数）：

$$\hat r(x,y)=\beta\log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$$

- $\hat r$ 不是外部 RM 学出来的，而是 DPO loss 数学上等价的奖励函数，即训练目标里真实在用的那个。
- gap 与梯度：记 $g=\hat r(x,y_w)-\hat r(x,y_l)$ ，DPO 单 pair 梯度为：

$$\nabla_\theta\mathcal{L}_{\text{pair}}=-\sigma(-g)\nabla_\theta g,\qquad \sigma(-g)=\frac{1}{1+e^{g}}$$

- $\sigma(-g)$ 是该 pair 的有效学习率： $g$ 很大（模型早就会区分）时权重趋于 0， $g$ 约 0（分不清）时权重约 0.5 为最大值；选小 gap 即按有效学习率做重要性采样，是 loss 结构的直接推论。
- Pipeline：偏好池每条 pair 用 $\pi_\theta$ 与 $\pi_{\text{ref}}$ 各做一次前向得 logprob，算 $g$ 后升序留最小 10%，再训 DPO；chosen/rejected 标签不参与打分，筛选器相对标签无监督。
- 为何不用外部 RM：外部 margin 活在 RM 的坐标系，DPO 真正走的是 $\hat r$ 坐标系，两者的「难」不是一回事；筛选信号与训练信号同坐标，消掉跨坐标外推误差，这也是它比 External Margin / IFD-Z 的 Low-Gap 更稳的机制解释。
- 结果：10% 难例在 AlpacaEval 2.0 / RewardBench 上超过 5 个强基线、接近或超过全量，RewardBench 上 75% 维度打赢其他基线（相对胜率而非绝对分），常在 Chat-Hard、Safety、Reasoning 上赢。
- 证据注记：复核时 ar5iv 全文不可达，上述核心数字沿用初读全文核对的行引用，机制部分为复习轮重建；引用数字时应知此来源层级。
- 成本账：每条 pair 两次前向，无训练、无 RM、无人工；节省不在筛选而在训练步数，10% 数据约等于 10% 的 DPO 训练 FLOPs 且效果打赢全量。
- 与 LESS 的机制镜像：LESS 把更新预算集中到目标方向（去噪声），本篇把预算集中到梯度非零处（去已学会）；外形同为少即是多，机制不同。
- 局限一（噪声富集）：小 gap 混着真难例与标注噪声，噪声 pair 的 gap 天然集中在 0 附近，选难会系统性富集噪声；纠正方向是设下限，只留信息带 $[g_{\min},g_{\max}]$ 。
- 局限二（不看绝对质量）：记质量水位 $m=(r_w+r_l)/2$ ，两个都很烂的回答 gap 也可以很小，「一样烂」不等于难；DPO 在此对齐的是相对排序而非绝对质量，需先用绝对分砍低 $m$ 尾部再选难。
- 局限三：gap 静态一次性打分，训练后大小关系会变，无训中重筛消融；gap 依赖特定 $(\pi_\theta,\pi_{\text{ref}})$ 与 $\beta$ ，未验证跨模型迁移，不要默认它有 transfer。
- 局限四：10% 是预算不是定律，未报告 5%/10%/20% 曲线与「越难越好」的单调性；无 coding / 推理专项评测，coding 偏好对是否成立无直接证据。

## 流程图

```mermaid
flowchart TD
    A[偏好池 chosen 与 rejected 对] --> B[策略与参考模型各一次前向]
    B --> C[算隐式奖励 gap]
    C --> D[按 gap 升序排序]
    D --> E[留最小 gap 的 10% 难例]
    E --> F[训 DPO 并对比全量]
```

## 思考题

> **综合 Day13（DPO-Gap）、Day10（Llama RS + $\left(m,g\right)$ 分解）、Day11（LIMR 轨迹选择）、Day26（UltraFeedback 造池）**：
>
> (a) **二维选择的象限图**。记质量水位 $m=(r_w+r_l)/2$ ，落差 $g=r_w-r_l$ 。Day 13 只在 $g$ 轴上切（留最小的 10%），Day 10 的 RS 只在 $m$ 轴上切（留顶分）。请画出 $\left(m,g\right)$ 平面的四个象限并回答：① "高 $m$ + 小 $g$ "（双顶贴对角线）为什么是标注噪声角——用 $\sigma(-g)$ 权重和 annotator 分歧率两个角度论证 DPO 在此学的是噪声；② "低 $m$ + 小 $g$ "（一样烂）为什么 execution 信号能识别而 gap 不能——写出 coding 上的可操作规则（什么 pair 直接丢）；③ 真正的"金矿"象限是哪个，用一句话定义它（提示：Day 10 问答的结论是"中等水位、小落差"——请用 $\sigma(-g)$ 和 $m$ 的语言重新表述为什么）。
>
> (b) **静态 gap vs 动态轨迹：谁预测"学到了多少"？** LIMR 用训练后的轨迹相关性选数据（动态、后验），Day 13 用训练前的 gap 选数据（静态、先验）。设计一个实验检验"静态 gap 是否预测真实学习量"：在 DPO 训练的每个 checkpoint $t$ 记录每条 pair 的 $g_t$ ，定义该 pair 的学习量为 $\Delta g = g_T - g_0$ （gap 被拉开的程度）。问题：① 如果"小 $g_0$ "的 pair 系统性地有更大的 $\Delta g$ ，说明了什么（用 $\sigma(-g)$ 权重解释）；② 如果反而"中等 $g_0$ "的 $\Delta g$ 最大、最小 $g_0$ 的 $\Delta g\approx 0$ ，说明了什么（提示：LIMR §3.3 "长期 near-zero 的硬题是纯噪声" + §4 的噪声角）；③ 这个实验需要几个 checkpoint、每个 checkpoint 算 $g_t$ 的成本是多少（前向次数），和"直接全量训完看效果"相比，它回答了什么后者回答不了的问题？
>
> (c) **噪声富集的定量**。设池子标签噪声率为 $\epsilon$ （chosen/rejected 标反或无差异），噪声 pair 的 gap 分布集中在 0 附近（方差 $\sigma_n^2$ ），干净难例的 gap 分布均值为 $\mu_c>0$ 。Day 13 留最小 10% gap：① 定性推导保留集里的有效噪声率 $\epsilon'$ 与 $\epsilon$ 的关系（是放大还是稀释，取决于什么）；② 不用人标，给出一个**可计算**的"噪声角污染度" proxy——coding 场景用 execution（写出公式），通用场景用"同一 prompt 多采样的一致性"（写出公式）；③ 基于 (c)② 的 proxy，写出 $g_{\min}$ 的选择规则（不许回答"调参试出来"，要写出用 proxy 分布定阈值的规则）。

相关讨论（Gemini 网页版，2026-09-14）：https://gemini.google.com/app/debdc4a65f36cd4c

## 与其他篇的接口

- 上游 Day26 UltraFeedback 回答 pair 从哪里来，本篇回答留下哪些；但 UltraFeedback 的分是外部裁判坐标，本篇 gap 是 DPO 自身坐标，筛选器坐标必须与训练坐标一致。
- 对照 Day10 Llama RS 的 $\left(m,g\right)$ 分解：RS 筛质量水位 $m$ 的顶分正例，本篇筛落差 $g$ 小而为正的难对，两过滤器在正交坐标轴上；RS 顶分正例配普通负例使 $g$ 大、梯度约 0，即 SFT 数据与 DPO 数据不能是同一批。
- 对照 Day04 LESS：LESS 选 SFT 单条样本、关系型信号、要 warmup 与梯度库；本篇选偏好对、内在型信号、两次前向且不需 warmup，更像 Day12 SuperFiltering 的兄弟，只是把指令难度换成偏好区分难度。
- 对照 Day11 LIMR：同为难例才值钱，但 LIMR 是动态后验的轨迹选择，本篇是静态先验的一次打分；静态 gap 分辨不出可学的难与标注噪声的难。
- 迁移 coding（盲区挖掘）：每题采样 8 个回答跑单测，只组 pass 对 fail 的 pair，留 $g$ 在信息带内者，按「execution 分歧大且 gap 小」排序置顶——模型觉得差不多、测试说一个过一个不过的 pair 是模型盲区的精确定义；execution 同时补掉标注噪声与 both-bad 两个洞。

<!-- viz:stats: 10% 难例精选 | 75% 维度打赢 -->
<!-- viz:flow: 算gap → 排序 → 留10%难例 → 训DPO -->
<!-- viz:vs: gap小难例 | 信号大; 10%胜全量 || 全量偏好对 | 水数据多 -->

# Day 33 — STaR: Bootstrapping Reasoning With Reasoning

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-33-2022-star/

- 子脉络：RL 补充系列（推理数据自举）
- 出处：Zelikman et al.，2022，arXiv:2203.14465
- 链接：[https://arxiv.org/abs/2203.14465](https://arxiv.org/abs/2203.14465)

## 为什么读

SFT 数据与 RL 数据之间"模型自己造数据"的开山之作：以 10 条带 rationale 的 few-shot 例子为种子，让模型对无 rationale 的大数据集自产推理过程、按答案对错过滤、多轮外循环滚大——CQA 上 6B 的 GPT-J 做到 72.5%，逼平 30 倍参数的 GPT-3（73.0%）。

## 大纲

- 问题：CoT rationale 能涨点，但人逐条写 rationale 太贵、每个新任务都要重来；纯 few-shot in-context 精度远不如在 (x, y) 数据上直接做答案 SFT；而现成数据集只有问题和答案、没有中间推理。
- 思路：把"模型已有的推理能力"本身变成数据生产引擎，用少量种子把无 rationale 的数据集"翻译"成 rationale 数据集。
- 外循环（expert iteration 式）每轮三步：生成 → rationalization → 重训，重复直到 plateau。
- 生成：当前模型在 few-shot prompt 下对每条 $x$ 生成 $(\hat{r}, \hat{y})$ ，只保留 $\hat{y} = y$ 的（核心假设：能得出正确答案的 rationale 质量更高）。
- Rationalization：答错的题把正确答案作为 hint 塞进 prompt 反向生成 rationale，能推出正确答案才保留——采样分布从 $p(r\mid x)$ 换成 $p(r\mid x, y)$ ，已知答案的反推搜索空间小得多。
- 重训：每轮从原始预训练模型 $M$ 从头训练（不接续上一轮，防过拟合），训练集 = 本轮保留的自生成 rationale + rationalization 样本。
- 数据规模：算术任务从 50,000 条均匀采样（按位数），每轮抽 10,000 条，每位数用 10 条随机 few-shot rationale 例；CQA 用固定 10 例 prompt；GSM8K 用 7,473 train / 1,319 test。
- 关键设计一低温 greedy 解码：不用高温多采样扩数据——高温会让"答案对、推理错"的污染样本混入，算术任务上 scratchpad 会发散成无意义文本、训练停滞；rationalization 是更便宜的扩数据手段（多采 10 个样本 ≈ 10 倍生成时间）。
- 关键设计二训练时保留 few-shot prompt：CQA 上 60.9%→68.8%（无 rationalization）、69.9%→72.5%（有），且显著抑制多轮后 rationale 风格漂移（drift）。
- 信号强度：rationalization 样本的梯度信号更强——未 rationalization 的保留样本都是模型低温度下最自信的输出，梯度反而弱。
- 结果 CQA（dev）：STaR + rationalization 72.5%（用了 86.7% 训练数据：78.2% 自生成 + 8.5% rationalization），vs 直接答案微调 60.0%（100% 数据）、few-shot CoT 36.6%、175B GPT-3 直接微调 73.0%——6B 追平 30 倍大模型。
- 结果算术（n 位加法）：16 轮后 89.5%，vs 无 rationalization 的 10,000 例 baseline 76.3%；第 1 轮后 2 位数加法从 <1% 跳到 32%；带 rationalization 能同时学多位数，不带则是逐级 stage-wise。
- 结果 GSM8K：10.1%→10.7%（只用了 25.0%/28.7% 数据，其中 0.5% 来自 rationalization），vs 直接答案微调 5.8%、few-shot CoT 3.1%；收敛用了 36 轮 + 额外 10 轮（30 轮后还 cap 了步数防训练过长）。
- 人评：20 名众包工作者 30% 更偏好 STaR 生成的 rationale（vs few-shot， $p = .039$ ），74% 更偏好 vs 人写 rationale（ $p < .001$ ）——作者自认不代表人类水平，只说明高质量 rationale 难 elicited。
- 局限：过滤信号只有"答案对错"——CQA 是 5 选 1，随机就有 20%、简单启发式约 30%，蒙对的 rationale 也会混进训练集，这是该方法的数据质量上限来源；启动有门槛，GPT-2 量级连算术都启动不了（首轮 few-shot 须高于 chance）。
- 遗产：金句"STaR lets a model improve itself by learning from its own generated reasoning"——自产数据飞轮的原型，后续 rejection sampling / RFT 一脉的源头。

## 流程图

```mermaid
flowchart TD
    A[10 条 few-shot rationale 种子] --> B[当前模型对数据集生成 rationale 与答案]
    B --> C{答案是否正确}
    C -->|答对| D[保留自生成 rationale]
    C -->|答错| E[正确答案作 hint 反向生成 rationale]
    E --> F{能否推出正确答案}
    F -->|能| G[保留 rationalization 样本]
    F -->|不能| H[丢弃]
    D --> I[从原始预训练模型从头重训]
    G --> I
    I -->|未 plateau| B
    I -->|plateau| J[得到自举后的推理模型]
```

## 思考题

1. coding 里"单测通过但推理过程胡扯"的样本怎么筛？STaR 的答案级过滤够吗，还是需要 Day35 的 step-level（PRM）信号？
2. rationalization 的 hint 法（把正确答案塞进 prompt）在开放域/无标准答案任务上还成立吗——和 Day32 labeler 手写 demonstration 的成本边界在哪？
3. CQA 5 选 1 有 20% 蒙对率，蒙对 rationale 混入训练集的真实比例有多大？对多轮后的风格漂移贡献多少？

相关讨论（Gemini 网页版，2026-09-25）：https://gemini.google.com/app/94ddf894506e0a29
相关讨论（Gemini 网页版，2026-12-04）：https://gemini.google.com/app/30448803b23a4111

## 与其他篇的接口

- 与 Day 32 InstructGPT 对比：那边靠 labeler 手写 demonstration，STaR 靠模型自产 + 答案阀，数据成本结构完全不同；hint 法的适用边界见思考题 2。
- 与 Day 35 PRM 互补：STaR 的答案级过滤筛不掉"答案对、推理错"，step-level 信号是候选的下一块拼图。
- coding data 可迁移：coding 天然有"答案"（单测通过/CI 绿）——pass 的题保留自生成 CoT，fail 的题把正确解法或单测报错塞进 prompt 做 rationalization，就是 STaR 的 coding 版；采样保持低温 + 答案过滤做数据阀，别用高温多样性采样凑量。
- Infra 可迁移：外循环 = 生成→过滤→重训的数据飞轮，每轮从 base 重训防过拟合，代价是训练 compute 随轮数线性涨（GSM8K 36+10 轮才收敛）；先小模型/小数据验证启动条件，再放大。

<!-- viz:stats: 10条 few-shot种子 | 72.5% CQA | 30倍 参数规模追平 -->
<!-- viz:flow: 答对保留 → 答错反推 → 多轮外循环 → 数据滚大 -->
<!-- viz:bars: STaR 6B 72.5% | GPT-3 175B 73.0% -->
<!-- viz:vs: 低温greedy | 防污染 || 高温多采样 | 推理错混入 -->

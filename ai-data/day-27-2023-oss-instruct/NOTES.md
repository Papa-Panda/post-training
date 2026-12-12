# Day 27 — Magicoder: Empowering Code Generation with OSS-Instruct

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-27-2023-oss-instruct/

- 子脉络：预训练/合成线
- 出处：2023，arXiv:2312.02120
- 链接：[https://arxiv.org/abs/2312.02120](https://arxiv.org/abs/2312.02120)

## 为什么读

通用合成指令、复杂度演化和偏好池构造都已补齐，但 coding data 还缺一条「从真实代码资产生成 SFT 任务」的公开配方。OSS-Instruct 把开源代码片段变成可控的合成种子：对 SFT 是更现实的 instruction-response pool，对 RL data 可进一步接 execution tests、难度分层和可验证筛选。

## 大纲

- 问题：只靠少量人工 seed tasks 或固定演化规则生成 coding instructions，容易继承教师模型与预定义任务的偏置，覆盖不足。
- 对照短板：Self-Instruct 的 code 版本 Code Alpaca 仅从 21 个 seed tasks 扩展，Code Evol-Instruct 依赖 5 类演化规则。
- 贡献：从开源代码中抽取 80K 个短片段作为多样化现实锚点，让教师模型据此合成 coding problem + solution，经去重与 benchmark decontamination 后得到约 75K 条指令数据。
- 数据源：starcoderdata 的 80K 个 code documents，覆盖 9 种语言。
- 种子抽取：每个文档随机截取 1–15 行 seed snippet，不同语言、结构与语义的真实代码片段约束生成。
- 合成：教师模型据 snippet 生成 coding problem + solution，提升任务的现实性、多样性与可控性。
- 清洗：去除重复样本 / 重复 seed，再做 benchmark decontamination，落成约 75K 条 OSS-Instruct 数据。
- 噪声取舍：只移除重复与 benchmark contamination，却有意保留部分不完整 solution——哪些噪声被保留、为什么，笔记未记录细节。
- 关键设计待核：seed 语言配比、生成 prompt 如何约束「借鉴而非复述」、去重与 contamination 匹配规则，原笔记标注待读后填写。
- 结果待核：数据多样性、相似度与下游消融数字原笔记未记录，引用前需回原文核对；只讨论数据配方带来的变化，不展开优化或训练算法。
- 局限/未答：加入 execution filtering 后，怎样避免只留下容易验证的短算法题、反而损失真实长尾任务。
- 定位：合成指令线的 coding 专用分叉——Day21 通用自举 → Day22 显式提升复杂度 → Day27 用真实开源代码片段扩展任务来源。
- 遗产：把生成起点从少量人工 seed / 固定改写 heuristics 换成大规模开源代码片段，减少只靠少量人工种子或固定演化规则带来的分布偏置。

## 流程图

```mermaid
flowchart TD
    A[starcoderdata 开源代码文档 80K] --> B[随机截取 1-15 行 seed snippet]
    B --> C[教师模型合成 coding problem 与 solution]
    C --> D[去除重复样本与重复 seed]
    D --> E[benchmark decontamination]
    E --> F[约 75K 条 OSS-Instruct 数据]
```

## 思考题

1. 从 starcoderdata 的 80K 个 code documents 中随机截取 1–15 行、覆盖 9 种语言，经过哪些去重与 benchmark decontamination 才落成约 75K 条数据？哪些噪声被有意保留，为什么？
2. 对比 Day22 Evol-Instruct：真实代码 snippet grounding 与固定 complexity heuristics 分别改变任务分布的哪一维；如何组合两者而不牺牲多样性或放大教师模型偏差？
3. 回接 Day16 Qwen2.5-Coder：若为 OSS-Instruct 增加 parser / compile / unit-test execution filter，应如何记录 provenance、失败类型与难度，才能把 SFT pool 继续转成可验证 RL data？
相关讨论（Gemini网页版，2026-11-09）：https://gemini.google.com/app/6ade0e14fbebf23c

## 与其他篇的接口

- 与 Day22 正交而非替代：Day22 从已有 instruction 出发问「怎样把题变难、变广」，改写难度分布；本篇从 source code 出发问「怎样产生更真实、更分散的新题」，改写 seed/source 分布，两者可以串联或混合。
- 回接 Day16 Qwen2.5-Coder：本篇解决上游「题从哪里来」，Day16 的 execution-filter 解决下游「答案是否可执行/正确」，合起来是 source-grounded synthesis → execution validation 的 coding-data 闭环；也向下连接 Day06 Phi-1 的合成 code 数据。
- 防污染质量门线：本篇清洗已含 benchmark decontamination，Day30 再把防污染升级为 surface + semantic 双重匹配的质量门，合成数据入库前应过这道门。
- 对 coding data 可试：用真实 repository snippet 作为任务生成锚点；为每条合成题保留 source language、repo/document provenance、生成 prompt 版本、去重簇和 execution status。
- Infra 视角：将 snippet sampling、generation、dedup、decontamination、execution validation 拆成可重放 stage，按语言/库/任务类型监控覆盖与失败率。

<!-- viz:stats: 80K 代码片段 | 75K 指令数据 -->
<!-- viz:flow: 抽代码片段 → 合成题解 → 去重 → 防污染 -->
<!-- viz:vs: 真实代码锚定 | 分布偏置小 || 少量种子合成 | 分布偏置大 -->

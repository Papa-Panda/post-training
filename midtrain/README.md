# midtrain · 中训研究系列

每天一篇 mid-training / continued pretraining 论文精读，第一性原理讲解 + 大纲 + mermaid 图，结构照 ai-data 系列。

主线：Jun 的 paper-to-textbook 数学语料管线（选源 → 教材化改写 → 语义去重与去污染 → 验证 → 混合比消融 → 退火 → 便宜代理评测）。

## 目录

| Day | 论文 | 一句话 |
|-----|------|--------|
| [Day 01](day-01-2026-finetuning-with-sampling/) | Finetuning with Sampling: SFT Learns Better Than You Think（Harvard, 2026-10-01） | MCMC 把专家轨迹投影到 base 分布上再做 SFT，泛化超 GRPO、忘得最少；改写步的第一个有原则的算子 |
| [Day 02](day-02-2026-openwebmath/) | OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text（Paster et al., 2023-10-10） | 五级筛子从 Common Crawl 捞出 14.7B token 数学语料，1.4B 模型打败训 300B 通用 token 的 Pythia；选源步的参考实现 |

## 问答记录

（跨篇或不归属单篇的问答记在这里；单篇问答进对应 NOTES.md 的“问答补充”小节，紧跟问题节之后。）

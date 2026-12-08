# midtrain · 中训研究系列

每天一篇 mid-training / continued pretraining 论文精读，第一性原理讲解 + 大纲 + mermaid 图，结构照 ai-data 系列。

主线：Jun 的 paper-to-textbook 数学语料管线（选源 → 教材化改写 → 语义去重与去污染 → 验证 → 混合比消融 → 退火 → 便宜代理评测）。

## 目录

| Day | 论文 | 一句话 |
|-----|------|--------|
| [Day 01](day-01-2026-finetuning-with-sampling/) | Finetuning with Sampling: SFT Learns Better Than You Think（Harvard, 2026-10-01） | MCMC 把专家轨迹投影到 base 分布上再做 SFT，泛化超 GRPO、忘得最少；改写步的第一个有原则的算子 |
| [Day 02](day-02-2026-openwebmath/) | OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text（Paster et al., 2023-10-10） | 五级筛子从 Common Crawl 捞出 14.7B token 数学语料，1.4B 模型打败训 300B 通用 token 的 Pythia；选源步的参考实现 |
| [Day 03](day-03-2026-megamath/) | MegaMath: Pushing the Limits of Open Math Corpora（Zhou et al., 2025-04-03） | 99 个 CC 快照重抽 + 代码召回 + 三类合成，拼出 371.6B token；Web-Pro 15.1B 精品子集超 FineMath-4+，Llama-3.2-3B 续训 50B 后 GSM8K 30.1%→56.2%；选源的规模化续作 |
| [Day 04](day-04-2026-smollm2/) | SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model（Ben Allal et al., Hugging Face, 2025-02-04） | 1.7B 小模型 11T token 四阶段在线调混合比，FineMath-4+ 退火消融 GSM8K 约 2 倍 / MATH 约 6 倍于 InfiMM-WebMath；退火阶段数学分 7.27→22.07；混合比与退火的完整示范 |
| [Day 05](day-05-2026-textbooks-are-all-you-need/) | Textbooks Are All You Need（Gunasekar et al., Microsoft Research, 2023-06-20） | 1.3B 的 phi-1 只用 7B token（6B 筛出的教科书质量代码 + 不到 1B GPT-3.5 合成教科书），HumanEval 50.6% 打赢 15.5B 的 StarCoder；教材化改写三件套（过滤 + 合成 + 习题）的源头论文 |

## 问答记录

（跨篇或不归属单篇的问答记在这里；单篇问答进对应 NOTES.md 的“问答补充”小节，紧跟问题节之后。）

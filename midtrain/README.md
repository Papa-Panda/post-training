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
| [Day 05](day-05-2026-openmathinstruct-2/) | OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data（Toshniwal et al., NVIDIA, 2024-10） | 14M 问答对 / 约 600K 唯一问题，Llama-3.1-8B 只做 SFT 就 MATH 51.9%→67.8%；四个消融：格式要短、教师要强、SFT 扛 20% 错解、多样性才是命脉；合成 + 验证的消融手册 |
| [Day 06](day-06-2026-rephrasing-the-web/) | Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling（Maini et al., CMU + Apple, 2024-01） | Mistral-7B 把 C4 按四种风格改写、真实:改写 1:1 混合，1.3B 只用 85B 真实 token 通用理解 47.4%→49.4%、约 3 倍加速；改写者只管风格不当知识库，教材化改写步的参考实现 |

| [Day 07](day-07-2023-d4-dedup-diversification/) | D4: Improving LLM Pretraining via Document De-Duplication and Diversification（Tirumala et al., Meta AI, 2023-08） | MinHash 后还有语义重复密簇：SemDeDup 保留 0.75 稀疏密簇、重新聚类、再删最典型者，总留 25%；6.7B 省约 20% 步数、零样本约 +2 点，选对子集训 2 遍胜随机新数据 1 遍；语义去重步的参考实现 |

| [Day 08](day-08-2023-data-constrained-scaling/) | Scaling Data-Constrained Language Models（Muennighoff et al., Hugging Face, 2023-05） | 重复数据有定价：4 epoch 近免费（8.7B loss 仅高 0.5%）、约 16 epoch 后收益陡降，有效 token 指数衰减半衰尺度约 15 次重复；数据受限时 epoch 涨得比参数快，少 27% 参数反而更好；遍数预算的定价公式 |

| [Day 09](day-09-2024-regmix/) | RegMix: Data Mixture as Regression for Language Model Pre-training（Liu et al., Sea AI Lab, 2024-07） | 512 个 1M 代理短跑 + LightGBM 回归搜混合比，预测 1B 排序 Spearman 97.12，定权重算力约 DoReMi 的 10%，7B / 100B 平均胜人工 2.0 点；混合比与便宜代理评测的合体参考实现 |

| [Day 10](day-10-2024-wsd-cooldown/) | Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations（Hägele et al., EPFL + Hugging Face, 2024-05） | 常数学习率 + 最后 5%–20% cooldown（WSD）同 token 追平 cosine，(1-sqrt) 形状最优、常数段学习率取 cosine 峰值约一半；1B/100B 聚合分 46.23 对 46.26；checkpoint 可事后分叉退火，scaling 实验省约一半 FLOPs；退火与 microanneal 代理的地基 |

| [Day 11](day-11-2023-math-shepherd/) | Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations（Wang et al., 北大 + DeepSeek-AI, 2023-12） | 步的好坏定义为续写到达金答案的可达性，completer 蒙特卡洛续写自动打步级标签（HE 准确率 86%，N=4）；256 候选重排胜 ORM 与自洽、MATH 胜人工 PRM800K，逐步 PPO 使 Mistral-7B MATH 28.6%→33.0%；验证步模型互查档的参考实现 |

| [Day 12](day-12-2024-data-mixing-laws/) | Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance（Ye et al., 复旦 + 上海 AI Lab, 2024-03） | 验证 loss 对混合比呈指数律、系数读作域间促进或冲突，三层嵌套 scaling 外推后优化的 RedPajama 混合让 1B/100B 只用 73% 步数追平默认、终点约当多训 48%；与 RegMix 构成排序代理对曲面外推的对照，混合比与便宜代理评测的函数形参考实现 |

| [Day 13](day-13-2023-textbooks-are-all-you-need/) | Textbooks Are All You Need（Gunasekar et al., Microsoft Research, 2023-06） | 教材四性（清晰/自包含/有教学性/均衡）做成选源与合成标准：GPT-4 标注 100k 蒸馏分类器筛 35B+→6B，GPT-3.5 合成教材 <1B 与习题约 180M，1.3B 约 8 遍训 HumanEval 50.6%；350M 消融未过滤饱和 12.19%、过滤 17.68%、加合成 20.12%；去污染剪 40% 重训仍胜 StarCoder；整个教材管线的命名源头 |

| [Day 14](day-14-2023-metamath/) | MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models（Yu et al., Cambridge + Huawei Noah's Ark, 2023-09） | 约 15K 道种子题四视角展开成 395K：AnsAug 155K / 改写 130K / SV 与 FOBAR 反向题各 55K，金答案一致性验收；7B GSM8K 66.5% / MATH 19.8%，正向两算子冗余、反向题补新信息，多样性增益与涨分相关 0.972；改写步的算子清单与多样性定价表 |

| [Day 15](day-15-2025-olmo3-microanneal/) | Olmo 3 §3.5 Midtraining（Team Olmo, AI2, 2025-12-15） | 100B Dolmino Mix 两层定价：microanneal 同 checkpoint 分叉筛源（5B 候选 + 5B web 对 10B 纯 web，数学 25 源 80 跑留 5 源），100B integration 五轮平均 49.7→53.1、SFT 后 35.2→37.3；偏斜混合此消彼长，去污染删全部 split 效应双向；便宜代理第三档（分叉净效应）的参考实现 |

| [Day 16](day-16-2025-swallowmath-rewriting/) | Rewriting Pre-Training Data Boosts LLM Performance in Math and Code（Fujii et al., Institute of Science Tokyo + AIST, 2025-05） | transform-and-retain 胜筛选：FineMath-4+ 五条指令改写成 SwallowMath 约 2.3B，同槽位替换 GSM8K 52.92→65.35、MATH 24.0→31.6，GSM-Plus 验自污染；代码线分解过滤 1–2 点、打分 <1 点、两段改写约 14 点且成本仅打分 1.22 倍；教材化改写步的定价实验 |

| [Day 17](day-17-2024-datacomp-lm/) | DataComp-LM: In search of the next generation of training sets for language models（Li et al., UW + Apple 等, 2024-06） | 固定池/配方/评测只换数据集，416 个实验逐项定价：bigram fastText 正例取 OH-2.5+ELI5、留前 10% Core 41.0 对 Wikipedia 正例 35.7，7B/2.6T MMLU 64%；人类一致性最高的过滤器下游反而差，强过滤语料再混高质量源 -1.6；便宜代理与选源方向的测量地基 |

| [Day 18](day-18-2023-prm800k/) | Let's Verify Step by Step（Lightman et al., OpenAI, 2023-05） | 只标到第一个错误步就值 5.8 点：PRM800K 约 800K 步级标签训的 PRM 在 500 道留出 MATH 题 best-of-1860 解 78.2%，ORM 72.4%（训练数据还大一个数量级）、多数投票 69.6%，差距随搜索宽度拉宽；主动学习挑有说服力但答错的解答，标注效率约 2.6 倍；验证步的粒度定价表 |

| [Day 19](day-19-2023-doremi/) | DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining（Xie et al., Google DeepMind + Stanford, 2023-05） | 280M 代理 Group DRO 的对偶变量即域权重，excess loss 测可学性 headroom；8B 主模型 Pile 下游 +6.5 点、75k 步追平基线 200k 步、22 域 ppl 全降，GLaM 迭代两轮追平下游 oracle；混合比与便宜代理的源头参考实现，目标是鲁棒不是单点能力 |

| [Day 20](day-20-2024-omegaprm/) | Improve Mathematical Reasoning in Language Models by Automated Process Supervision（Luo et al., Google DeepMind + Google, 2024-06） | 二分定位第一个错误步加 MCTS 复用 rollout，过程标注同算力 75 倍（蛮力 200K 对 15M，下采样 1.5M 训 PRM）；MATH500 多数投票 67.2% 到 PRM 加权 69.4%（标题 51% 到 69.4% 里投票占大头），软标签步级准确率 70.1% 胜硬标签 63.3%；验证步模型互查档的成本定价表 |

| [Day 21](day-21-2025-beyondweb/) | BeyondWeb: Lessons from Scaling Synthetic Data for Trillion-scale Pretraining（Maini et al., DatologyAI, 2025-08） | 合成收益拆三笔账：简单摘要 46.7% 几乎追平 Cosmopedia 教材 47.1%（密度是大头）、风格对齐只值 0.9 点且 20% 后饱和、多样性决定长程斜率；改写高质量源胜低质量源（49.2% 对 48.6%），改写者四家族差不到 1 点、3B 到 8B 只涨 0.4 点；8B/180B 63.7% 胜 Nemotron-Synth 2.6 点；改写步的预算分配定价表 |

| [Day 22](day-22-2021-deduplicating-training-data/) | Deduplicating Training Data Makes Language Models Better（Lee et al., Google Research + UPenn, 2021-07） | ExactSubstr 后缀数组删 50 token 以上逐字重复子串、NearDup MinHash 加编辑相似度 0.8 删整篇近重复；C4 验证集 4.60% 与训练集重叠，无提示生成复制率 1.926% 降到 0.138%，删 3%–19% 数据困惑度不伤反降；语义去重之前的确定性地基层与评测去污染操作定义 |

| [Day 23](day-23-2023-test-set-contamination/) | Proving Test Set Contamination in Black Box Language Models（Oren et al., Stanford + Columbia, 2023-10） | 可交换性给零分布：没见过评测集的模型对样本顺序无偏好，分片似然差加 t 检验只用 log probability 查询即可证明逐字污染、假阳性可控；金丝雀重复 1 次测不出、约 4 次起可靠、10 次 p 值小到 1.96e-11 以下，GSM8K 四模型全不显著；去污染步的事后审计层 |

## 问答记录

（跨篇或不归属单篇的问答记在这里；单篇问答进对应 NOTES.md 的“问答补充”小节，紧跟问题节之后。）

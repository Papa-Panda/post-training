# Midtrain Day 04 — SmolLM2: When Smol Goes Big

> 📖 阅读版：https://papa-panda.github.io/post-training/midtrain/day-04-2026-smollm2/

## 元信息
- Title: SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model
- Authors / Org: Loubna Ben Allal, Anton Lozhkov 等 22 人 / Hugging Face
- Link / arXiv: https://arxiv.org/abs/2502.02737
- Date of publication: 2025-02-04
- Tags: [midtrain, smollm2, finemath, stack-edu, data-mixture, annealing, multi-stage, ablation, small-lm]

## 一句话总结
1.7B 的小模型没有大模型的容量冗余，数据里每一点噪音都直接吃掉能力；这篇把“数据为中心”做到极致——先为数学、代码、指令各造一个新数据集（FineMath、Stack-Edu、SmolTalk），再用 11T token 四阶段训练在线调混合比：前 10T token 只打地基，数学平均分只从 3.21 爬到 7.27，最后 1T token 的退火阶段一把拉到 22.07；小模型的全部秘密就一句话：**好数据留到最后、学习率衰到零时再喂**。

<!-- viz:stats: 1.7B 参数 | 11T tokens 四阶段 | 退火阶段数学分 7.27 → 22.07 -->
<!-- viz:flow: FineWeb-Edu + DCLM 网页打底 → OWM / InfiMM 中途加入 → FineMath-4+ + Stack-Edu 退火收尾 -->
<!-- viz:bars: 阶段数学平均分：Stage 1 3.21 | Stage 2 3.70 | Stage 3 7.27 | Stage 4 22.07 -->
<!-- viz:vs: 在线人工再平衡 | 训中看指标、逐阶段改混合比、一次跑完 || 离线固定混合比 | 先跑多轮小实验定权重、再全量训一次 -->

## 大纲

- 动机：小模型的数据账——容量有限、噪音代价大、全量重训一次 25 万美元跑不起
- 第一性原理：混合比是一组反事实问题；annealing ablation 是便宜代理
- FineMath 三阶段管线：3 分银标签 → 域扩展 → 5 分精筛 → 去重去污染
- FineMath 档位制：3+（34B）与 4+（10B），质量换数量的第二把杠杆
- 去污染：13-gram + 最长公共子序列 0.6
- Stack-Edu：15 个语言分类器，代码也要“教育价值”
- 四阶段训练：WSD 调度、逐阶段混合比、退火 10%
- 在线再平衡 vs 离线定权重：与 DoReMi 的取舍
- 小模型的两个反直觉发现：MCF 超随机、135M / 360M 单阶段更好
- 实验：阶段表、最终 base 表、instruct 表
- 迁移：对 Jun 管线的启示，及昨天评估研究的对照

```mermaid
flowchart TB
    A[Common Crawl<br/>FineWeb 5.8B URLs] --> B[3 分银标签<br/>Llama-3.1-70B-Instruct]
    B --> C[域扩展<br/>≥10 页 ≥2 分 + OWM / InfiMM 域名]
    C --> D[7.7B URLs 重抽<br/>OWM 管线保 LaTeX]
    D --> E[7.1B 页 / 6.5T tokens]
    E --> F[5 分精筛<br/>推理 + 中学水平定向]
    F --> G[MinHash 去重<br/>单带 10 hashes + fastText 英文]
    G --> H[FineMath-3+ 34B<br/>FineMath-4+ 10B]
    H --> I[退火消融<br/>60B 待评 + 40B 原混合<br/>LR 衰到 0]
    I --> J[四阶段训练<br/>Stage 4 数学占 14%]
    J --> K[SmolLM2-1.7B<br/>GSM8K 31.1 / MATH 11.6]
```

## 和之前工作的关系

> 知识图谱位置：midtrain / 混合比与退火 / 小模型数据路线的完整示范。接 Day 02–03 的选源线，同时是“混合比消融 + 退火”两步的参考实现。

- 接了哪条线：
  - OpenWebMath 线（Day 02）：FineMath 的重抽直接复用 OWM 管线（Resiliparse + LaTeX 保留）；本篇的消融里 OWM 是被 FineMath 击败的基线——GSM8K 上 InfiMM-WebMath 14%、OWM 10%，FineMath-4+ 是前者的约 2 倍。
  - MegaMath 线（Day 03）：两篇是同一时间段的平行答案。MegaMath 靠规模（371.6B）与 fastText 两代筛子；FineMath 靠教师标注（Llama-3.1-70B-Instruct 打分）与档位制。Day 03 的 55B 横向对比里 Web-Pro 43.3 超 FineMath-4+ 的 39.0，但本篇的退火消融里 FineMath-4+ 在 GSM8K / MATH 上是 InfiMM-WebMath 的 2 倍 / 6 倍——两个评测口径（55B 横向续训 vs 60B 退火消融）量的是不同的东西，不要直接拼分数。
  - FineWeb-Edu / DCLM 线（ai-data Day 25 读过 FineWeb，只作引用）：本篇的网页底座就是 60% FineWeb-Edu + 40% DCLM 的混合，350B 消融里 FineWeb-Edu 在 MMLU / ARC / OpenBookQA 占优、DCLM 在 HellaSwag / CommonsenseQA 占优，混合后两边几乎都不丢。
  - 混合比线（ai-data Day 31 DoReMi，只作引用）：DoReMi 是离线学一组静态权重；本篇是在线人工再平衡——训中看指标、逐阶段改混合比。两者不是竞争，是成本不同：DoReMi 要先跑代理模型学权重，本篇把“学权重”的活儿挪到了唯一一次全量训练里。
  - 退火线：本篇的 annealing ablation（从 3T checkpoint 出发、LR 线性衰到 0、60B 待评 + 40B 原混合）正是昨天评估研究里 microanneal 的已发表实例化——便宜代理评测不是新发明，HF 已经这样用了。
- 补了哪个短板：
  - 现有数学语料“不够大、不够讲步骤”：OWM 只有 12B token（按本篇口径；Day 02 用另一种 tokenizer 计为 14.7B），InfiMM-WebMath 40B 但偏学术论文、缺分步推理。FineMath 补的是“中小学水平 + 分步解题”这个内容档位，5 分提示词明确定向到这一档。
  - 现有代码语料“量大但不讲人话”：StarCoder2Data 900B token 里教育价值参差，Stack-Edu 用 15 个语言分类器筛出 125B。
  - 固定混合比“训前定死、训中失明”：11T token 一次约 25 万美元 GPU 成本，全量跑两次不现实；四阶段在线调比是小团队的无奈之选，也是本篇最值得抄的方法论。
- 替代/分叉/改进：
  - 对“教师标注”这个动作是收敛与提纯：FineMath 的 3 分 / 5 分银标签全由 Llama-3.1-70B-Instruct 打分，分类器只是它的蒸馏版。教师的数学判断本身没有可验证的代理标签——这是 Day 02 MathScore（LaTeX 存在与否当标签）之后的一次退化，Jun 的管线如果训“适不适合改写成教材”分类器，应该学 MathScore 的可验证标签，而不是学这里的银标签。
  - 对“退火”的理解是收敛：多篇工作（Blakeney et al.、Ai2）都把最好的数据留到 LR 衰减阶段，本篇把这个共识写成了四条原则之一，并用阶段表把收益量化了——数学分 7.27 → 22.07 的跳变几乎全发生在退火阶段。

## 为什么今天读它

- 直接回答 Jun 的管线问题：混合比与退火到底怎么做？这篇是唯一一份把“先消融定档位、再四阶段在线调比、最后退火收尾”全流程连同每一步的数字都写出来的小模型实操手册——350B 消融、60B + 40B 退火消融、四阶段混合比、10% 退火窗口，全是能直接抄的数字。
- midtrain 系列的第四块拼图：Day 01 讲改写、Day 02–03 讲选源，今天讲混合比与退火——数据从哪来、筛成什么样之后，下一个问题就是“各喂多少、什么时候喂”。三块拼完，管线的前半段（选源 → 混合 → 退火）就有了三份互相咬合的参考实现。
- 和昨天的评估研究直接咬合：microanneal 的设计（小预算、LR 衰到 0、看增益）在这里有现成实例；昨天 Stage 计划里“Web-Pro 当退火数据”的想法，在这里对应 FineMath-4+ 在 Stage 4 的用法。

## 核心

### 1. 问题从哪来：小模型的数据账

先摆三个数：1.7B 参数、11T token、约 25 万美元一次。Chinchilla 最优解会说 1.7B 模型训 34B token 就够了，本篇训了 320 倍——overtrain 是小模型的常态，因为推理便宜比训练便宜重要：模型越小，部署越广，训练时多花的钱能在推理侧成百倍赚回来。Qwen2.5-1.5B 训了 18T token、Llama3.2-1B 蒸馏训了 9T token，都是同一个逻辑。

但 overtrain 把数据账算紧了：11T token 里每个数据源都要反复用，重复超过 4–5 个 epoch 就开始亏（Muennighoff et al. 2023，本篇的第四条原则）。FineMath-4+ 只有 10B token，11T 里它只能占一小部分——所以问题不是“有没有好数据”，而是“好数据在什么时候、以多大比例出现”。这就是混合比与多阶段训练要回答的问题。

更深的约束是成本：一次全量训练约 1e23 FLOPs、25 万美元，跑两次才敢调参的路线小团队走不起。固定混合比训前定死，训中发现数学不行也只能干瞪眼；本篇的答案是把训练切成四段，每段结束看一次指标、改一次混合比，用一次训练的钱买到四次调参的机会。

### 2. 第一性原理：混合比是一组反事实问题

记候选数据源为 $D_1, D_2, \dots, D_k$ ，混合比为权重向量 $w = (w_1, \dots, w_k)$ ， $\sum_i w_i = 1$ 。选混合比的本质是回答一组反事实：“如果把 $w_i$ 从 0 提到 5%，模型在数学上变好多少、在常识上变差多少？”

直接回答需要全量重训，太贵。本篇的便宜代理是 **annealing ablation**：取一个已经训到 3T token 的中间 checkpoint，把学习率线性衰减到 0，同时训一个小混合——60B 待评数据 + 40B 训前混合。形式上：

$$\theta^* = \text{anneal}(\theta_{3T}, D_{eval} \cup D_{base})$$

为什么这个代理有效？三点：第一，LR 衰到 0 把 checkpoint 推到收敛，数据差异不再被“还没训够”掩盖；第二，40B 原混合当锚，防止待评数据的效应被“换了分布”污染——测的是增量，不是裸换；第三，100B 的量级让一次消融的成本只有全量训练的约 1%，却足够让 GSM8K 从个位数爬到两位数、把好坏分开。

这个设计有个前提：3T checkpoint 的能力分布要和最终模型足够像，否则在它身上测出的排序推不到 11T。论文没有证明这一点，只是沿用了 Blakeney et al. 与 Llama 3 的做法——这是本篇方法论里最该被质疑、也最值得 Jun 的管线复用的地方：便宜代理的排序保真度，本身就是一个要测的量。

### 3. FineMath 三阶段管线：教师打分 + 域扩展 + 精筛

管线分三步，每一步都在回答不同的反事实：

- **第一步，银标签 + 域扩展**：从 FineWeb 的 5.8B 个 URL 出发，用 Llama-3.1-70B-Instruct 按 3 分制打分（1 分 = 有数学内容，3 分 = 分步解题）。训一个小分类器筛出“至少 10 页 ≥ 2 分”的域名，再并上 OWM 与 InfiMM-WebMath 出现过的域名——域名是召回的抓手，因为好数学内容成簇出现在论坛、题库、讲义站上。最后从 Common Crawl 索引里捞出 7.7B 个 URL（分类器找到 5.7B、OWM 补 0.6B、InfiMM 补 1.3B）。
- **第二步，重抽**：用 OWM 的提取管线重抽这 7.7B 页，保留 LaTeX、去掉纯模板页，得到 7.1B 页、6.5T token。注意这里的量级：6.5T 是 FineMath-3+ 最终 34B 的约 190 倍——筛子的大头在第三步。
- **第三步，5 分精筛 + 去重**：换 5 分制提示词，定向“有推理过程、中小学水平”的内容；再用单带 MinHash LSH（10 个 hash）去重、fastText 只留英文。最后按分数切档：4–5 分是 FineMath-4+（10B token、6.7M 文档），3–5 分是 FineMath-3+（34B token、21.4M 文档）。

同一个分类器又被拿去筛了一遍 InfiMM-WebMath，得到 Infi-WebMath-4+（8.5B、6.3M 文档）与 Infi-WebMath-3+（20.5B、13.9M 文档）——分类器是跨语料复用的资产，不是 FineMath 一次性的耗材。

### 4. 档位制：质量换数量的第二把杠杆

FineMath-3+ 与 4+ 的差别只有阈值：3 分以上全留 vs 只留 4–5 分。退火消融的结果是：两个档位都赢 OWM 与 InfiMM-WebMath；FineMath-4+ 在 GSM8K 上约是 InfiMM-WebMath 的 2 倍、在 MATH 上约是 6 倍。

档位制的意义在于把“质量换数量”变成一个可以调的旋钮，而不是一次性的审美判断。Day 03 的 Web-Pro 是同一个旋钮的另一端（fastText 分数切档）；本篇证明教师打分切档同样有效。Jun 的管线里，这个旋钮的对应物是“教材化改写后的质量分档”——全量改写稿当中训、最高档留给退火。

但要注意消融口径：FineMath-4+ 的 2 倍 / 6 倍是在 60B 退火消融里测的，不是 55B 横向续训。Day 03 里 Web-Pro 43.3 超 FineMath-4+ 39.0 的那个表，量的是另一个实验——两个数不能直接拼出“谁更好”。

### 5. 去污染：13-gram + 最长公共子序列

去污染沿用 Yang et al.（2024c）的做法：对 GSM8K、MATH、MMLU 做 13-gram 精确匹配，再加最长公共子序列重叠比 ≥ 0.6 的阈值。13-gram 这个数和 Day 03 的 MegaMath 一致——开源数学语料在这件事上已经收敛到同一个常量。

但 13-gram 只能抓原样抄袭。改写过的 benchmark 题目（比如把数字换掉的 GSM8K 变体）漏网多少，本篇没有量。Jun 的管线如果收录竞赛题改写版，语义级去污染得自己补——这是 Day 03 疑问节留下的同一个缺口。

### 6. Stack-Edu：代码也要“教育价值”

代码数据的处理与数学平行：从 StarCoder2Data 里取 15 个最大语言（约 450B token），用 StarEncoder 给每个语言训一个分类器，教师还是 Llama-3-70B-Instruct，0–5 分评教育质量，每类 500k 样本，阈值 3 分时多数语言 F1 超 0.7。筛完剩约 125B token。

效果（MultiPL-E，原始 → 过滤后）：Python 20.7 → 25.6，C++ 16.7 → 24.8，JavaScript 18.2 → 22.4，Java 17.6 → 22.7。注意 Java 的量几乎没筛掉（45.6B → 42.1B）但分数照样涨——说明分类器筛掉的主要是低质长尾，而不是按比例砍量。唯一的例外是 Java 在阈值 2 时更好，作者照通用阈值 3 处理——一个“统一阈值省事、个别语言次优”的取舍，写得很诚实。

### 7. 四阶段训练：好数据留到最后

训练用 WSD（Warmup Stable Decay）调度：2000 步 warmup、峰值学习率 $5.0 \times 10^{-4}$ 、需要时在总步数 10% 内衰减到 0。WSD 的意义是“不预设总时长”——stable 阶段可以一直训，决定退火时再衰减，这正是四阶段在线调比的前提。

四段混合比：

- **Stage 1（0–6T）**：网页 60% FineWeb-Edu + 40% DCLM，代码 StarCoderData 占 10%，不加数学——数学语料太小，早加会被稀释。
- **Stage 2（6–8T）**：数学 OWM 5%、代码提到 20%、网页 75%。数学几乎没动（OWM 太小），代码先涨。
- **Stage 3（8–10T）**：数学提到约 10%（InfiMM-WebMath + OWM），网页比例改回 40/60（DCLM 更多），代码换成 Stack-Edu，另加 Jupyter Notebook（代码与讲解交错）。本阶段出现一次原因不明的 loss spike，倒带重训、跳过可疑数据后 spike 还在，最后多数指标自行恢复——原因至今未明，论文如实写了。
- **Stage 4（10–11T，退火）**：LR 线性衰到 0；数学占 14%（FineMath-4+ + Infi-WebMath-3+ 为主，另加 0.08% OWM 与 0.02% AugGSM8K）；Stack-Edu 占 24%；网页 58%；Cosmopedia v2（30B token 合成教科书）占 4%。

阶段平均分（Table 3）：知识 / 推理 55.50 → 56.76 → 57.47 → 60.24；数学 3.21 → 3.70 → 7.27 → **22.07**；代码 8.87 → 10.56 → 16.75 → 23.21；生成任务 31.54 → 31.30 → 34.70 → 36.12。数学分的跳变几乎全在退火阶段——前 10T token 只把数学从 3.21 推到 7.27，最后 1T 推了 14.8。这就是“一句话总结”里那句话的数字依据。

### 8. 在线再平衡 vs 离线定权重

本篇的四条原则里，第一条是“性能驱动的干预”：训中监控指标、哪里弱补哪里。Stage 2 之后数学没动，就知道 OWM 5% 不够、得造 FineMath；Stage 3 之后 MMLU 的 MCF 上来了，就调网页比例。

与 DoReMi（ai-data Day 31）的对比：DoReMi 先在小代理模型上学一组静态权重，再全量训一次——权重是离线的、可复现的，但要多付代理训练的钱，且权重在全量训练里是死的。本篇把调权重的活儿挪进唯一一次全量训练：省了代理训练的钱，但调参靠人工判断、不可复现，且每次干预都是一次不可逆的赌博（Stage 3 的 loss spike 就是赌输一半的例子）。

Jun 的管线处在两者之间：改写与验证的成本结构还没定型，早期抄本篇的在线路线更便宜；等配方稳定了，再把“哪段喂什么”沉淀成 DoReMi 式的静态权重。

### 9. 小模型的两个反直觉发现

- **MCF 超随机**：Stage 2 之后，MMLU 的多选直出式（multiple-choice formulation，直接输出 A / B / C / D）准确率超过 25% 的随机水平。之前的工作认为小模型做不了 MCF，本篇的解释是“训得够久的小模型能长出大模型才有的能力”。这是 overtrain 的第二层回报：不只是分数涨，还有能力形态的跃迁。
- **135M / 360M 单阶段更好**：两个更小的模型（360M 训 4T、135M 训 2T）没有用四阶段，而是单阶段全程高质数据 + WSD（20% 衰减、学习率 $3.0 \times 10^{-3}$ ）。作者的判断是：模型越小、训练越短，在线调比的收益越低，不如一开始就把数据配好。这是一个可迁移的判断准则——调比的收益与训练长度成正比，短训直接抄终版配方。

## 实验：阶段表、最终表与 instruct 表

**FineMath 退火消融**（从 3T checkpoint 出发，60B 待评 + 40B 原混合）：FineMath 各子集在 GSM8K、MATH、MMLU-STEM 上全面超过 OWM 与 InfiMM-WebMath；FineMath-4+ 在 GSM8K 上约 2 倍、在 MATH 上约 6 倍于 InfiMM-WebMath。Infi-WebMath-4+ 在约 80B token（约 10 个 epoch）后 plateau，疑似数据重复所致；FineMath-4+ 没有出现这个平台——34B 的 3+ 档位提供了重复缓冲。

**网页消融**（350B token、1.7B 模型、学习率 $3.0 \times 10^{-4}$ 、序列 2048）：FineWeb-Edu 在 MMLU 37.5、ARC 57.5、OpenBookQA 41.9 上占优；DCLM 在 HellaSwag 62.3、CommonsenseQA 40.1 上占优；60/40 混合后 MMLU 37.0、ARC 56.0、HellaSwag 62.2，几乎两边都不丢，合计 5.1T token。

**最终 base 模型**（Table 4，零样本为主）：SmolLM2-1.7B 在 HellaSwag 68.7、ARC 60.5 上超过 Qwen2.5-1.5B（66.4、58.5）；在 held-out 的 MMLU-Pro 上 19.4，比 Qwen2.5-1.5B 高近 6 个点（13.7），比 Llama3.2-1B（11.7）高 7.7 个点。但数学与代码仍落后 Qwen：GSM8K 31.1 vs 61.7，MATH 11.6 vs 34.3，HumanEval 22.6 vs 37.2——小模型 + 开源数据的天花板，诚实地写在表里。

**Instruct 模型**（Table 5，SFT 2 个 epoch + DPO，UltraFeedback）：IFEval 56.7，大幅超过 Qwen2.5-1.5B-Instruct 的 47.4 与 Llama3.2-1B 的 53.5；GSM8K 48.8、MATH 21.0，数学上超过 Llama3.2-1B-Instruct（37.4、19.5）；MT-Bench 6.13，介于两者之间。

**上下文扩展**（2k → 8k，RoPE 130k）：取 Stage 4 末尾前 75B token 的 checkpoint 续训，40% 长文档（DCLM 10% + FineWeb-Edu 10% + Dolma 书籍 20%），其余 60% 沿用 Stage 4 混合；扩展后性能几乎无损，HELMET 与 Needle in the Haystack 表现良好。

## 可迁移：嵌进八步管线的哪一步

- 主位是混合比步 + 退火步：四阶段混合比表是混合比步的第一个完整实例；退火消融是便宜代理评测步的已发表实例。两个都可以直接抄——但抄之前要先想清楚每一步在回答哪个反事实问题。
- 对 Jun 的 arXiv 数学论文管线，四个具体做法：
  1. **档位制平移**：FineMath-3+ / 4+ 的切法可以直接搬到“教材化改写稿”上——改写稿按质量分档，全量当中训、最高档留给退火。档位阈值（3 分 vs 4 分）本身就是一个要消融的参数。
  2. **退火消融当 proxy**：microanneal 的设计与本篇 §3.1 的退火消融同构——从一个中途 checkpoint 出发、LR 衰到 0、待评数据 + 原混合锚。Jun 的管线评“这批改写稿值不值得进退火”，直接抄 60B + 40B 的结构，按比例缩到自己的预算。
  3. **域名扩展平移**：FineMath 用“好域名成簇出现”做召回抓手；arXiv 论文的对应物是“好作者 / 好机构成簇出现”——选源时可以先筛出一批高信号作者，再扩他们的合作者网络。
  4. **在线再平衡的节奏**：四阶段的比例（0–6T 打底、6–8T 补代码、8–10T 补数学、10–11T 退火）是一个可抄的节奏模板——先让模型学会语言，再补推理数据，最后用最好的数据收尾。
- 一个提醒：本篇的“教师银标签”是 Jun 管线最不该抄的部分——Llama-3.1-70B-Instruct 的判断被当作 ground truth，没有可验证的代理标签兜底。管线的“适不适合改写”分类器，应该学 Day 02 MathScore 的做法（找一个可验证的信号当标签），而不是学这里的银标签。

## 疑问 / 下一步

- 教师银标签的准确性从未被独立验证：Llama-3.1-70B-Instruct 的 3 分 / 5 分打分，有多少是真的在认“分步推理”、有多少是在认“像教科书的表面风格”？分类器蒸馏之后，误差是放大还是缩小？Jun 的管线如果用教师打分，至少要留一个 SymPy / 数值代入可验证的子集当校准集。
- Stage 3 的 loss spike 原因未明：倒带重训、跳过可疑数据后 spike 还在，最后自行恢复。一次 25 万美元的训练里出现无法归因的 spike，是数据问题、优化器问题，还是 WSD 调度本身的问题？论文没有答案。
- AugGSM8K 的灰色地带：Stage 4 混了 0.02% 的 GSM8K 训练集增强版——量极小，但它进的是预训练。GSM8K 31.1 里有多少是这 0.02% 的功劳？论文没有消融这一项。
- Infi-WebMath-4+ 在约 80B token（约 10 个 epoch）后 plateau，与 Muennighoff 的 4 个 epoch 阈值张力何在？是 10 个 epoch 才亏，还是小数据集上 4 个 epoch 的结论本来就有条件？
- 小模型数学天花板：GSM8K 31.1 vs Qwen2.5-1.5B 的 61.7，差了一倍。差的是数据（Qwen 的数学语料不公开、可能大得多），还是 1.7B 容量本身？本篇没有回答——但这个问题正是 Jun 的管线要回答的：改写 + 验证能不能把小模型的数学天花板顶上去。

## 原文金句 (1-2句)

> "Data curation has an especially outsized influence for smaller models, as their limited capacity must be carefully optimized for learning core knowledge and fundamental capabilities rather than memorizing incidental facts."

> "Our approach highlights the critical role of high-quality, specialized datasets in enabling smaller models to achieve strong performance across a variety of benchmarks."

## 思考题（3 问）

1. 退火消融的代理有效性依赖“3T checkpoint 的排序能推到 11T”——这个前提怎么验证？如果在 3T 上 FineMath-4+ 赢、到 11T 反而输，整个混合比决策就站不住。设计一个实验：在 3T、6T、9T 三个 checkpoint 上各跑一次退火消融，看排序稳不稳定。
2. FineMath-4+ 的 2 倍 / 6 倍是在 60B 退火消融里测的，Day 03 的 Web-Pro 43.3 超 FineMath-4+ 39.0 是在 55B 横向续训里测的——两个口径量的是不同的东西。如果 Jun 的管线要比较“两批改写稿谁更好”，应该用哪个口径？什么情况下两个口径会给出相反的排序？
3. Stage 4 的数学分跳变（7.27 → 22.07）里，有多少是 FineMath-4+ 的功劳、有多少是“LR 衰到 0”本身的功劳？设计一个对照：同样的 Stage 4 混合比、LR 不衰减，数学分涨多少？（提示：这正是昨天评估研究里“退火 vs 续训”对照组缺失的同一个问题。）

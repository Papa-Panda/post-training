# Day 08 — DeepSeek-V3 Technical Report

> 📖 阅读版：https://papa-panda.github.io/post-training/ai-data/day-08-2024-deepseek-v3/

- 子脉络：预训练/合成线（MoE 的架构-数据协同设计）
- 出处：2024，arXiv:2412.19437
- 链接：[https://arxiv.org/abs/2412.19437](https://arxiv.org/abs/2412.19437)

## 为什么读

与 Llama 3 同级对标的另一极：MoE 架构下预训练数据的表示形式与混合比例必须按架构重设计，不能照搬 dense 配方；但论文只给存在性证明、零数据消融，读它要分清哪些是论文事实、哪些是推断。

## 大纲

- 规模：671B 总参、37B 激活的 MoE，14.8T tokens 预训练，2.788M H800 GPU 时，训程零不可恢复 loss spikes、无 rollback；开源模型 SOTA、对标闭源 GPT-4 级，长上下文 128K，推理激活参数小一个量级。
- 核心命题：§4.1 只有一段话，藏三个「架构-数据耦合」决策——文档级 FIM、packing 保 document integrity、tokenizer 本身就是数据管线；数据配方是表示层面的重写，不是 Llama 3 配方的超参微调。
- 复核修正（四处初读推断收回）：「code 30%+」「MinHash 0.85→0.90」「20T 粗筛到 14.8T」「MoE 更吃噪声故做高影响子集选择」在论文全文零命中（检索 "30%" / "MinHash" / "deduplication" / "20T" 均无）；原文只有 enhancing the ratio of mathematical and programming samples（无数字无基线）与 minimize redundancy while maintaining corpus diversity（无方法无阈值）。
- FIM 设计：rate 0.1（约每 10 个文档 1 个）、PSM 框架 `<|fim_begin|> pre <|fim_hole|> suf <|fim_end|> middle <|eos_token|>`（以 eos 结尾）、document level 且在 pre-packing 阶段完成；训练信号从只看前文续写变成在前后文约束下补全，信息约束更强。
- Packing：document packing（Ding et al. 2024）但不做 cross-sample attention masking，与 FIM 耦合——FIM 样本的 suf 不能跨文档泄漏，否则补全任务被污染；integrity 不是效率词，是正确性词。
- Tokenizer 即数据管线：128K byte-level BPE，pretokenizer 合并标点+换行（code 换行密集，直接放大 code 有效 token 预算），但引入 token boundary bias（Lundberg 2023），修复是训练时随机拆分一部分合并 token——tokenization 从确定性预处理变成训练时随机增强；分词器改动 = 数据配比改动，要记同一张 recipe 表。
- 跨 tokenizer 的 token 数不可比：14.8T 是「in our tokenizer」计数，与 Llama 3 的 15.6T（3.94 chars/token）直接比较是范畴错误；更诚实的单位是原始字符量或训练卡时（180K H800 GPU-hours 每 1T tokens，去重每多砍 1T 约省 180K 卡时）。
- Aux-loss-free 的数据含义（§4.2）：expert bias 更新速度前 14.3T tokens 为 0.001、最后 500B 为 0（冻结），sequence-level balance loss 权重仅 0.0001；末期路由冻结后若 annealing 换入分布不同的高质数据，expert 负载失衡无机制拉回——数据管线接管了架构的负载均衡职责（机制详见问答补充）。
- MTP 的数据税：depth 1，loss weight 0.3（前 10T）→ 0.1（后 4.8T），每 token 产生约 1.3 / 1.1 个预测损失；「14.8T tokens」是输入计数不是信号计数，比较论文 token 数要意识到 per-token 梯度信号被通胀。
- 局限一：零数据消融——无 FIM 0.1 vs 0、无 math/code 配比、无去重强度、无 tokenizer 修改对比；不能引用 V3 证明「30% code 对 MoE 最优」或「FIM 提升 code 能力」。
- 局限二：FIM 有效性直接证据来自 DeepSeekCoder-V2（code 专用模型），搬到通用 14.8T 语料的 0.1 rate 无消融；对非 code 文档随机切分是否引入噪声、稀释通用 next-token 信号，论文未讨论。
- 局限三：训练稳定性归功于算法-框架-硬件整体 co-design，未归因到数据管线；不能引用 V3 说「更干净的数据带来训练稳定」。
- 局限四：aux-loss-free + 末期 bias 冻结是「训练末期换数据」的特有风险，dense 模型和 aux-loss MoE 都没有；末段 LR 已极小（2.2e-5 → 7.3e-6）。
- 未答疑问：tokenizer 合并+随机拆分标点/换行对 code FIM 的收益有多大，论文无消融，只能自己在小模型上跑。
- 遗产：「表示要有设计」的存在性证明，与 Llama 3「过滤要有层级」互补；FIM 不损害 next-token 能力的经验证据来自 DeepSeekCoder-V2。

## 流程图

```mermaid
flowchart TD
    A[Web 与多语与 math 与 code 语料] --> B[提高 math 与 code 样本占比]
    B --> C[去冗余保多样]
    C --> D[文档级 FIM 重组 10%]
    D --> E[document packing 保完整性]
    E --> F[128K tokenizer 随机拆分增强]
    F --> G[14.8T MoE 预训练]
    G --> H[末段 bias 冻结与小 LR 收尾]
    H --> I[SFT 与 RL 后训练]
```

## 思考题

1. （2026-09-08 收回重写：原题干"为什么 MoE 要把 MinHash 阈值和 code 占比调得更高"的前提非论文事实，论文未披露这两项数字。）修正版：论文 §4.1 只说了"提高数学与代码占比、去冗余保多样"，如果你是数据负责人，你会设计怎样的可验证实验来补上这些缺失的披露？
2. 它的合成数据是怎么做执行过滤的？和 Day 6 Phi-1 的 textbook 合成比，多了哪一级“可验”？
3. 如果把 DeepSeek 这套搬到你 1.3B dense 上，有哪一条不能抄？为什么 MoE 能抗 30% code，dense 不行？

综合 **Day08 DeepSeek-V3、Day07 Llama 3、Day24 D4、Day31 DoReMi**（答案不在任何一篇原文里）：

**(a) 拼图与缺口。** 四者恰好拼出"预训练数据决策"的完整拼图：Llama 3 给了过滤瀑布的存在性证明，FineWeb（Day25）给了可复现配方，D4 给了语义去重工程，DoReMi 给了可学习的配比——而 DeepSeek-V3 的 §4.1 只有一段话：去重无方法、配比无数字、质量门无披露。假设你是 DeepSeek 的数据负责人，要在内部复现并超越 V3 的 14.8T 配方：设计一个三层可审计流程——L1 去重（D4 式语义去重）、L2 配比（DoReMi 式可学习 domain weights）、L3 门禁（Llama 3 式 annealing 评估）——明确每一层的输入、输出信号、proxy 模型规格、"通过 / 回滚"判据。关键难点：L2 的 domain 怎么切，才能不吃掉 L1 的功劳？（提示：Day07 复习思考题 (b) 的"过滤改变域内分布、配比改变域间权重、两者不正交"问题，在这里同样成立；先想清楚你的 domain 定义要不要包含"是否被 L1 删过"这个 provenance 维度。）

**(b) 冻结的路由与换挡的数据。** V3 用 aux-loss-free 做负载均衡，且最后 500B tokens 把 expert bias 更新速度设为 0（§4.2）。从数据视角论证：这个选择对"训练末期换入高质 annealing 数据"是利还是弊？给出完整机制链条（数据域分布变化 → token 路由分布变化 → expert 负载失衡 → loss 里无惩罚项 → ？），并设计一个**不许改架构**的数据管线侧对冲方案：annealing 窗口的数据域分布要满足什么约束，才能保证冻结的路由不失衡？把这个约束写成在你 500k 池子上可执行的检查规则（输入：候选 annealing 数据集的域直方图；输出：通过 / 降权 / 拒绝；并说明阈值怎么定——不能拍脑袋，要给出定阈值用的 proxy 实验）。

## 问答补充（2026-09-08）

> 来自 `ai data` side chat 用户主动问答（2026-09-08 10:26 PDT），归档时精简整理；答案保留原符号定义与结论。

**问题（用户）**：Aux-loss-free 啥意思？

**核心答案**：

先定义符号。MoE 有 $E$ 个 expert，一批 $T$ 个 token。门控网络给 token $t$ 对 expert $i$ 打亲和分 $a_{t,i}$ ，每个 token 选 top- $K$ 个 expert。

**问题**：训练初期路由会坍缩——少数几个 expert 被所有 token 选中，其他 expert 饿死。负载记 $f_i$ = 分到 expert $i$ 的 token 比例，理想是 $f_i \approx K/E$ 。

**传统解法（aux loss）**：在总 loss 里加一项负载均衡惩罚，最常见的是：

$$L_{\mathrm{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$

其中 $P_i$ 是 expert $i$ 的平均路由概率。 $f_i \cdot P_i$ 在均匀分布时最小，失衡时变大，所以最小化它能把负载拉平。代价是：**这项 loss 的梯度和主 LM loss 的梯度打架**——模型要在"预测准"和"负载平"之间妥协， $\alpha$ 选不好两头受损。

**Aux-loss-free（DeepSeek-V2 首创，V3 沿用）**：loss 里**完全没有**这一项。做法是给每个 expert 加一个偏置 $b_i$ ，加在亲和分上再做 top- $K$ ：

$$\mathrm{选中的\ expert} = \mathrm{topK}_i(a_{t,i} + b_i)$$

$b_i$ **不走梯度**，而是走一个控制回路（像恒温器）：统计最近 expert $i$ 的实际负载，超载就调小 $b_i$ ，空闲就调大 $b_i$ 。负载均衡从"优化问题"变成了"反馈控制问题"，主 loss 的梯度干干净净。

V3 论文 §4.2 给的具体数字：前 14.3T tokens， $b_i$ 更新速度 0.001；最后 500B tokens 更新速度设为 **0（冻结）**。另外留了一个权重仅 0.0001 的 sequence-level balance loss 做兜底——"just to avoid extreme imbalance within any single sequence"，防止单个序列内出现极端失衡。

为什么这事值得在数据视角下单拎出来：bias 控制回路是**跟着数据分布学**的——数据里 code 多，code 擅长的 expert 的 $b_i$ 就被调到合适位置。一旦最后 500B 把 $b_i$ 冻结，而此时换入分布不同的 annealing 数据（比如突然加了很多数学），token 的路由分布变了，expert 负载失衡，但**没有任何机制能把它拉回来**（loss 里没有 aux loss，bias 也不更新了）。所以 aux-loss-free 把"负载均衡"这个职责在训练末期**移交给了数据管线**：annealing 窗口的数据域分布必须和之前保持兼容，否则 expert 直接失衡。这就是"架构-数据耦合"最锋利的一个实例。

**关联**：Day 08 DeepSeek-V3 §4.2（aux-loss-free 负载均衡）；与第二轮复习（2026-09-08）思考题 (b)"冻结的路由与换挡的数据"直接呼应——本问答是该思考题的前置机制解释。

## 与其他篇的接口

- 同级对标 Day07 Llama 3：Llama 3 公开瀑布存在但不给阈值，DeepSeek 连瀑布存在都没给、却给表示层精确规格；两者互补，引用 DeepSeek 去重结论的可复现性要去 Day25 FineWeb 找。
- 互补 Day24 D4/SemDeDup：D4 的语义去重 + 原型多样化剪枝是「去冗余保多样」一句话的操作化版本；配比层 Day31 DoReMi 与其「enhanced ratio 无数字无 proxy」成极端反例。
- 后继 Day09 Qwen2.5 讲「预训练之后」的飞轮门禁，DeepSeek 讲「预训练之中」的架构-数据耦合，正交可叠加。
- 合成线 Day06 Phi-1 同构思想：Phi-1 改变数据的文本分布，FIM 改变数据的呈现结构，都不增加 token 数、靠改变组织方式教能力。
- 选择线 Day04 LESS / Day05 DataInf：expert 路由让数据影响天然有 expert 维度，DataInf 的闭式 influence 可平移到 expert 子空间定位脏数据毒了哪个 expert（论文未做）。
- 可迁移实验：500k 池 code 子集做 10% FIM（pre=签名+docstring、suf=单元测试、middle=函数体，document 级 packing 前重组）对照原格式，双指标看 HumanEval 与自建 infill 通过率；另抄末段约 3.4% tokens 小 LR 只喂 execution-verified 高质 code，并记录每个数据源进入训练时的 LR 阶段。

<!-- viz:stats: 14.8T tokens | 671B 参数 | 37B 激活 | 2.788M H800 GPU时 -->

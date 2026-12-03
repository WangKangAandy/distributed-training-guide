<!-- PDF page 510 -->

# 第 11 章 分布式 AI 不断演进的格局

探索分布式 AI 的新兴技术与未来方向

> 译注：本章的“如今”“目前”“近期”等时间表述，以及市场、规模、性能和硬件支持数据，均对应原书写作时的叙述，未作为当前状态重新核实。

> 预测未来的最佳方式，就是创造未来。
>
> ——Alan Kay，计算机科学家

## 分布式 AI 的演进

本书一路走来，我们探讨了分布式 AI 的基础：从 DDP 的梯度同步到 FSDP 的内存优化，从 vLLM 的 PagedAttention 到 SGLang 的 RadixAttention。这些技术让我们能够训练和部署仅仅几年前还难以想象的模型。但这个领域并未停步，其格局仍在不断变化，连经验丰富的从业者也常感到意外。

### 我们如今所处的位置

这些数字讲述了一个引人注目的故事。借助 NCCLX 和 Torchcomms 等新的通信框架，训练基础设施已扩展到单集群超过 100,000 块 GPU 的规模。SGLang 已为全球超过 400,000 块 GPU 提供支持[1]，运行着 xAI 的 Grok 3 和 Microsoft Azure 的生产工作负载。也许最惊人的是经济性：DeepSeek-V3 是一个拥有 6710 亿参数、每个 token 激活 370 亿参数的 MoE 模型，在 2,048 块 H800 GPU 上完成训练仅花费了 550 万美元；仅仅几年前，这样低的成本似乎还不可能实现。

<!-- PDF page 511 -->

端侧 AI 已跨过一个关键门槛。Gemma 3n 等模型通过 Per-Layer Embeddings（逐层嵌入）等技术，可以在 2–3 GB RAM 中顺畅运行，让 LLM 在智能手机上的应用变得切实可行。曾经似乎还停留在实验阶段的 4 位量化方法，如今已成为常规做法。

不过，最重要的变化或许在于优先事项。多年来，AI 行业一直执着于训练：建设更大的集群、训练更大的模型、推进能力前沿。那个时代并未结束，但训练已不再占据主导地位。推理工作负载目前消耗了超过 55% 的 AI 基础设施支出，而且这一比例仍在增长。对未来几年全球推理市场的预测，从数千亿美元到远超一万亿美元不等；差异反映出分析师统计的是芯片、云服务，还是打包交付的应用。

仔细想来，这种转变合乎逻辑。训练只进行一次，推理却会发生数百万次。随着模型成熟、部署规模扩大，经济因素必然会推动推理优化。过去几年里，基础设施成本大幅下降，使 AI 在过去不切实际的场景中部署也具备了经济可行性。

### 新的瓶颈

增长也带来了新的约束。有意思的是，首要瓶颈已不再是芯片供应，而是供电与散热。数据中心设计开始围绕散热极限，而非机架空间展开。组织如今会将冷却系统改造计入总拥有成本，并提前数月协商云容量承诺。

剩余的技术挑战同样值得关注。要高效扩展到超过 10 万块 GPU，需要新的通信模式和容错机制。在生产推理中平衡延迟与吞吐量，既是一门科学，也是一门艺术。而跨混合云边架构的成本优化，正逐渐成为一门独立的专业。

### 新兴趋势概览

在深入各个领域之前，先概览正在重塑分布式 AI 的趋势：

**先进的 MoE 架构：**LatentMoE 通过软硬件协同设计，优化每 FLOP 所带来的准确率，已被 NVIDIA 的 Nemotron-3 采用。MoSE（Mixture of Slimmable Experts，可调宽度专家混合）支持可变宽度的专家执行，从而在准确率与计算量之间进行连续权衡。Elastic MoE 可将推理时的专家数扩展到训练时的 2–3 倍。ReMoE 用 ReLU 替代 TopK+Softmax，引入完全可微的路由。

**端侧与边缘 AI：**不足十亿参数的模型如今能够有效完成实际任务。Gemma 3n 的 Per-Layer Embeddings 降低了 RAM 需求：5B/8B 模型可以按 2B/4B 模型的内存占用运行。限制边缘推理的是内存带宽，而非 FLOPs；当草稿模型能够较好地跟随目标模型时，推测解码会有所帮助。

<!-- PDF page 512 -->

**下一代通信：**PyTorch 的新 API Torchcomms 面向 10 万块以上 GPU 的规模设计，并支持异构硬件。NCCLX/RCCLX（Meta 的增强后端）可将 AllReduce 操作加速 10%–50%。借助缓存计划并减少 GIL 竞争，异步检查点处理速度已提升至原来的 6 倍。

**推理引擎的演进：**SGLang 在 H100 上达到 16,215 tok/s，使用 RadixAttention 自动复用前缀，并通过流水线并行支持百万 token 上下文。vLLM 的 PagedAttention 将 KV 缓存浪费从 60%–80% 降至不足 4%。二者目前均支持 AMD MI355/MI300、Intel Xeon、Google TPU 和 Ascend NPU。

## 专家混合：占据主导地位的架构

我们在[第 5 章](../chapters/chapter-05.zh-CN.md)介绍了 MoE 基础（用于训练的专家并行，见图 5.8），并在[第 6 章](../chapters/chapter-06.zh-CN.md)讨论了使用 vLLM 进行 MoE 推理。这里重点关注进一步推动 MoE 能力发展的前沿研究。

研究仍在持续推进 MoE 的能力，超越前几章所介绍的范围：

**LatentMoE[2]** 通过软硬件协同设计，针对不同推理场景优化每 FLOP 对应的准确率。NVIDIA 的 Nemotron-3 模型采用了这一技术，表明恰当的协同设计可以在不牺牲能力的前提下显著提高效率。

**MoSE（Mixture of Slimmable Experts）[3]** 支持可变宽度的专家执行。专家不再具有固定大小，MoSE 可以在推理时动态调整专家宽度，从而实现准确率与计算量之间的连续权衡。这对于延迟要求会发生变化的部署场景尤其有价值。

**Elastic MoE[4]** 可以让激活专家的数量超过训练时的数值。使用 top-2 路由训练的模型，可以在推理时使用 top-4 或 top-6，将专家数增加到训练时的 2–3 倍，同时改善性能。这使训练配置与推理配置得以解耦。

**ReMoE[5]** 用基于 ReLU 的完全可微路由，替代不可微的 TopK+Softmax 路由。这能够更高效地动态分配计算，并简化训练动态。

`code/moe_layer.py` 中的代码提供了对[第 5 章](../chapters/chapter-05.zh-CN.md)概念的扩展实现，包括采用无辅助损失方法的负载均衡路由。

## 边缘与云的连续体

分布式 AI 最深刻的变化之一，是云与边缘之间的界限日益模糊。多年来，人们的假设很简单：在云中训练，也许在云中提供服务，而边缘设备负责使用服务。这种模式正在瓦解。

<!-- PDF page 513 -->

### 为什么边缘 AI 如今如此重要

边缘 AI 的吸引力很强。消除网络往返后，延迟可从数百毫秒降至个位数毫秒。当数据始终留在设备上时，隐私保护会大幅改善。不必按 token 为云推理付费，成本便会降低。离线能力还会打开全新的应用场景。

究竟发生了什么变化，使这一切变得可行？三个因素汇聚到了一起。首先，模型架构变得更加高效。不到十亿参数的模型，如今能处理以前需要 7B 以上模型才能完成的实际任务。其次，量化技术已经成熟。从 16 位降到 4 位，可以将存储和内存流量都减少到原来的四分之一，GPTQ[6] 和 AWQ[7] 等方法则让质量损失很小。第三，硬件取得了进步。移动 NPU 已有足够能力，以可接受的速度运行这些量化模型。

但这里有一个常被忽略的细节。移动设备的瓶颈不是计算，而是内存带宽。手机的数据传输速度约为 50–90 GB/s；H100 级数据中心 GPU 则达到每秒数 TB。通常的比较中，两者差距为 30–50 倍；与 H200 相比差距更大，与 V100 等较老的显卡相比则更小。量化之所以重要，是因为它减少了每次前向传播时穿过该总线的字节数，而不仅仅是减少磁盘上保存的权重。

### 实用的端侧模型

可用于边缘部署的模型格局已迅速成熟：

| 模型 | 参数量 | 内存 | 用途 |
| --- | --- | --- | --- |
| Gemma 3n | 5B/8B | 2–3 GB | 通用助手 |
| Llama 3.2 | 1B/3B | 1–2 GB | 文本任务 |
| Phi-4 mini | 3.8B | 2 GB | 推理 |
| Qwen2.5 | 0.5B–1.5B | <1 GB | 轻量任务 |

Google 的 Gemma 3n 使用 Per-Layer Embeddings，使 5B 和 8B 参数模型分别以 2B 和 4B 模型的内存占用运行，总计约为 2–3 GB。Meta 的 Llama 3.2 提供了专门面向边缘部署设计的 1B 和 3B 版本。Microsoft 的 Phi-4 mini 在 3.8B 参数中融入了强大的推理能力。Alibaba 的 Qwen2.5 则为最轻量的任务提供了 0.5B 到 1.5B 的模型。

关键认识是，在小规模模型上，架构和训练质量比单纯的模型大小更重要。在许多任务上，训练充分的 1B 模型可以胜过训练不佳的 3B 模型。

<!-- PDF page 514 -->

### 边云协同

最有意思的系统不会将边缘与云视为两个独立的世界，而是设法让两者协作。还记得[第 7 章](../chapters/chapter-07.zh-CN.md)的推测解码吗？我们让一个小型草稿模型提出 token，再由更大的模型验证，从而加快单服务器推理。同样的思路跨越边云边界也能发挥出色作用。

想象一下，手机上运行着一个很小但很快的模型。它生成一串候选 token，比如 “The cat sat on the”，然后将它们发送给强大的云端模型。云端不生成内容，只检查每个 token 是否与它本来会生成的 token 一致。验证的成本很低：云端模型可以在一次前向传播中评估全部五个 token，而逐个生成则需要五次。当草稿大多正确时（对于可预测的文本，这种情况很常见），你就能以接近边缘计算的速度获得云端质量的输出。收益取决于任务：代码或 JSON 等结构化输出往往能达到 3–4 倍的端到端加速，而开放式创意文本由于经常被拒绝，可能只有 1.2–1.5 倍的提升[8]。

![图 11.1：边云推测解码工作流程](../assets/original/page-514-image-01.png)

图 11.1：边云推测解码工作流程。

图中文字：Edge Device＝边缘设备；Cloud＝云端；Draft Model (Small, Fast)＝草稿模型（小、快）；Verifier Model (Large, Accurate)＝验证模型（大、准确）；Send draft tokens＝发送草稿 token；Return accepted tokens＝返回接受的 token；Draft Tokens＝草稿 token；Verified Tokens＝已验证 token；Draft＝草稿；Accepted＝接受；Rejected＝拒绝。示例 token 保留为 “The cat sat on the”。

图 11.1 展示了这一配合过程。边缘设备提出 token（黄色圆圈），将其发送到云端，验证器将每一个标为接受（绿色）或拒绝（红色）。在这个例子中，“on” 被拒绝了，也许云端模型更偏好另一个介词，因此边缘端需要从那里重新生成。但五个 token 中有四个顺利通过，节省了大量延迟。

> 译注：原图将被拒绝的 “on” 后面的 “the” 仍标为接受，正文同时说应从拒绝处重新生成。此处保留原图和原文表述，未对示意流程作修改。

智能路由让这种协同更进一步。并不是每个请求都真的需要云端。设计良好的系统会估计每个请求的难度，检查

<!-- PDF page 515 -->

边缘模型的置信程度，再查看网络状况，然后决定：在本地处理，还是发送到云端？“东京现在几点？”之类的简单查询留在设备上。复杂的推理任务交给云端。路由逻辑甚至可以从过去的决策中学习，越来越准确地预测哪些请求能在本地成功处理。

`code/edge_cloud.py` 文件实现了这些模式：`EdgeCloudSpeculativeDecoding` 实现草稿—验证循环，`IntelligentOffloading` 实现基于复杂度的路由，`AdaptiveRouter` 则会随时间不断改进。

## 大规模并行

前面介绍的并行策略——数据并行（[第 3 章](../chapters/chapter-03.zh-CN.md)的 DDP、[第 4 章](../chapters/chapter-04.zh-CN.md)的 FSDP）、张量并行和流水线并行（[第 5 章](../chapters/chapter-05.zh-CN.md)）——仍是基础。但在超过 10 万块 GPU 的规模上，会出现需要新方案解决的新挑战。

### 通信变革

PyTorch 推出 Torchcomms，标志着分布式训练基础设施的一次重大演进。原有通信栈虽然可以工作，但在超大规模下已显出老态。Torchcomms 从设计之初就面向 10 万块以上 GPU 的部署，并包含几项关键创新。

首先，它将通信原语与 PyTorch 核心解耦，使研究人员能够独立迭代新的集合通信操作和后端。其次，它采用即时初始化以及针对模型的提示，在超大规模下优化通信器与资源分配。第三，它支持异构硬件，即在同一个训练任务中混合部署多个厂商、多个代际的 GPU。第四，它内置了过去常在事后补充的容错机制。

与 Torchcomms 一同发布的 Meta NCCLX 后端，以及面向 AMD 平台的 RCCLX，通过 Direct Data Access（DDA，直接数据访问）等技术，将 AllReduce 操作加速 10%–50%。这些并非微小改进；它们可能决定一次训练在经济上是否可行。

### 分层并行

在大规模场景中，你不会只选择一种并行策略，而是将它们组合起来。典型的大规模训练可能在节点之间使用数据并行，在节点内部使用张量并行，在模型阶段之间使用流水线并行。数学关系很直接：若有 `world_size` 块 GPU，则：

`dp_size × tp_size × pp_size = world_size`。

诀窍在于选择正确的组合。张量并行在节点内部的通信开销很低（NVLink 很快），但跨节点的开销很高。流水线并行可以隐藏通信延迟，但会引入气泡开销。数据并行具有良好的扩展性，

<!-- PDF page 516 -->

但需要梯度同步。最佳配置取决于模型架构、硬件拓扑以及批大小约束。

`code/parallelism.py` 中的 `HierarchicalParallelism` 类负责管理这三个维度的进程组创建，确保每块 GPU 都知道自己在每种并行方式下属于哪些组。

### 面向长上下文的序列并行

随着上下文长度增长，序列并行变得不可或缺。其思路是将序列维度切分到各块 GPU 上。每块 GPU 为自己本地的序列分块计算注意力，但注意力计算需要看到完整的键和值张量。这意味着需要从所有序列并行 rank 对 K 和 V 执行 all-gather。

SGLang 的流水线并行报告了出色的长提示性能数据：DeepSeek-V3.1 的预填充吞吐量达到 3.31 倍，在百万 token 上下文上，TTFT 最多降低 81%，扩展效率达到 82.8%。这些技术解决的是内存和延迟问题；检索质量是另一个问题，很多模型在文档长度远未达到其宣称的上下文上限时，就已出现准确率下降。

### 环形注意力

我们在[第 5 章](../chapters/chapter-05.zh-CN.md)中将环形注意力作为上下文并行的一部分进行了介绍（见图 5.6）。这里从扩展到百万 token 序列的角度重新讨论它。

环形注意力[9]为标准序列并行提供了一种更节省内存的替代方法。它不对完整的 K 和 V 张量执行 all-gather（这需要每块 GPU 提供 `O(sequence_length)` 的内存），而是让 K 和 V 分块沿 GPU 构成的环传递，并在每一步计算部分注意力分数。每块 GPU 最初持有自己的本地 Q、K、V 分块。每一轮中，GPU 计算本地 Q 与当前 K、V 之间的注意力，然后将 K 和 V 传给下一块 GPU。经过 $N-1$ 轮，每个 rank 都已对全部键和值执行过注意力计算。

这种方式用更多通信轮次换取内存效率，当内存受限但通信带宽有余量时很有用。在百万 token 规模上，这种权衡越发有吸引力：避免完整 K、V 的 all-gather 所节省的内存，可能决定工作负载究竟能否容纳，还是会耗尽内存。`code/parallelism.py` 中的 `RingAttention` 类实现了这一模式。

## 出现问题时：容错

如果每块 GPU 的每日可靠性为 99.9%，那么一个拥有 100,000 块 GPU 的集群，每 24 小时预计会出现约 100 次故障。所有设备全天均不发生故障的概率为 $0.999^{100,000}\approx$

<!-- PDF page 517 -->

$3.7\times10^{-44}$，实际上等于零。在这种规模上，故障是正常运行状态，而非例外。

### 检查点的挑战

传统检查点是同步的：停止训练、将状态保存到磁盘、恢复训练。当保存检查点只需数秒、训练只持续数小时时，这种方式可以接受。在大规模场景下，检查点可能要花数分钟，而训练会持续数周。此时开销就变得显著了。

PyTorch 的 Distributed Checkpointing（DCP，分布式检查点）引入了几项优化，使检查点处理速度约达到原来的 6 倍：

- **缓存保存计划：**在不同检查点之间复用张量元数据；形状和 dtype 没变，何必重新计算？
- **后台保存：**将实际 I/O 转移到独立线程，减少 GIL 竞争。
- **增量保存：**只写入自上次检查点以来发生变化的张量。

`code/fault_tolerance.py` 中的 `AsyncCheckpointer` 实现了这些思路。它维护一个后台线程，处理队列中的保存请求，让训练可以在写入检查点期间继续进行。它还管理检查点保留策略，自动清理旧检查点以节省磁盘空间。

### 检测和处理故障

故障检测听起来很简单：只需检查工作进程是否响应。但细节很重要。等待多久才判定一个工作进程已失效？时间太短，网络短暂波动就会引发误报；时间太长，又会把时间浪费在等待一个确实已失效的工作进程上。

`FailureDetector` 类采用心跳机制。工作进程定期发送心跳；缺失心跳会触发故障回调。系统随后可以决定如何响应：使用剩余工作进程继续运行、重启失败的工作进程，或者保存检查点后中止。

关键设计决策包括：

- **心跳间隔：**通常为 1–5 秒，在响应速度与开销之间取得平衡。
- **超时阈值：**通常在漏掉 3–5 次心跳后判定故障。
- **故障回调：**应采取什么行动：记录日志、告警、保存检查点或中止。

### 弹性训练

最先进的做法是弹性训练，即系统无需停止，就能适应工作进程的变化。工作进程可以在训练期间加入或退出。当一个工作进程失败时，系统保存检查点，在剩余工作进程之间重新分配工作，然后继续。当新的工作进程加入时，它会分得一部分工作。

<!-- PDF page 518 -->

这需要仔细协调：

- 梯度平均必须考虑工作进程数量的变化。
- 数据加载必须动态重新分配分片。
- 对于不同的工作进程数量，可能需要调整学习率调度。
- 检查点机制必须处理转换期间的部分状态。

`code/fault_tolerance.py` 中的 `ElasticTrainer` 类处理这些问题，提供故障时的自动检查点保存和优雅降级。

## 超越文本：多模态分布式训练

如今最受关注的模型并非纯文本模型，而是多模态模型：能够看图和阅读的视觉语言模型（VLM）、处理视频的模型，以及同时理解音频和文本的系统。要高效地将这些模型分布式运行，需要新的模式。

### 跨模态挑战

一个 VLM 通常包含用于生成图像特征的视觉编码器（往往基于 ViT），以及处理文本并关注这些图像特征的语言模型。跨模态注意力让文本 token 关注视觉特征，是不同模态的交汇处。

这种跨模态注意力可以使用张量并行，将注意力头分片到各块 GPU 上。但有一个细节：视觉编码器与语言模型的最佳并行策略可能不同。视觉编码器处理固定大小的图像，而语言模型处理可变长度的文本，因此适合它们的批大小也不同。

`code/multimodal.py` 文件提供了这些组件的实现：

- `VisionEncoder`：ViT 风格的图像编码器，包含图像块嵌入和 Transformer 块。
- `CrossModalAttention`：支持张量并行的文本到视觉注意力。
- `VisionLanguageModel`：组合视觉与语言组件的完整 VLM。

<!-- PDF page 519 -->

### 处理多种模态

不同模态具有不同的特性：

| 模态 | 大小 | 特性 |
| --- | --- | --- |
| 图像 | 预处理后固定 | 适合批处理，内存需求可预测 |
| 文本 | 长度可变 | 需要填充，内存需求动态变化 |
| 视频 | 多帧 | 内存需求高，具有时间结构 |
| 音频 | 时长可变 | 具有时间结构，支持流式处理 |

`MultimodalDataParallel` 负责将批次分发到各工作进程，同时保持不同模态之间的对齐。这比听起来更棘手：即使各模态的批大小不同，你也必须确保与某个文本提示对应的图像最终落在同一个工作进程上。

## 联邦学习：另一种范式

本书始终假设所有 GPU 都能访问一个共享数据集，或者至少能访问存储在同一个数据中心的数据分片。但如果数据不能移动呢？如果隐私法规、竞争顾虑或纯粹的实际操作困难让集中数据变得不可能呢？这正是联邦学习发挥作用的地方。

### 联邦范式

联邦学习颠倒了原有思路：不把数据送到模型处，而把模型送到数据处。每个参与方，无论是智能手机、医院还是银行，都使用自己的本地数据进行训练，只共享模型更新，绝不共享原始数据。中央服务器聚合这些更新，生成全局模型。这种范式从 2016 年起就已存在，并已发展为隐私敏感领域中的实用解决方案。

图 11.2 展示了这种架构。顶部的中央服务器协调训练并持有全局模型。底部的四个客户端——拥有患者病历的医院、拥有交易数据的银行、拥有用户行为数据的移动应用，以及拥有传感器读数的 IoT 设备——分别利用私有数据进行本地训练。蓝色箭头表示服务器分发当前模型；绿色箭头表示客户端回传更新。底部强调的关键点是：数据永远不会离开客户端。只有梯度和权重在网络上传输。

<!-- PDF page 520 -->

![图 11.2：联邦学习——数据留在客户端](../assets/original/page-520-image-01.png)

图 11.2：联邦学习——数据留在客户端。

图中文字：Central Server (Global Model)＝中央服务器（全局模型）；Distribute Model＝分发模型；Send Updates＝发送更新；Hospital A / Patient Records＝医院 A／患者病历；Hospital B / Medical Images＝医院 B／医学影像；Bank C / Transaction Data＝银行 C／交易数据；Mobile D / User Behavior＝移动端 D／用户行为；Private＝私有；Data never leaves the client＝数据永远不会离开客户端。

> 译注：上一页原文列举的四个客户端包含 IoT 设备；原图实际显示的是两家医院、一家银行和一个移动端。此处分别保留原文与原图，未静默统一两者。

经典算法是 FedAvg[10]。每一轮中，服务器将当前模型发送给一部分客户端。客户端在本地训练若干 epoch，然后将更新后的权重传回。服务器对这些权重求平均，得到新的全局模型。这套协议听起来简单，却已被证明非常有效，而该领域也在其基础上发展出了许多改进。

### 联邦学习蓬勃发展的领域

联邦学习已在一些特定垂直领域得到广泛采用：

**医疗：**医院无需共享患者病历，就能合作训练诊断模型。NVIDIA FLARE[11] 等项目在保持 HIPAA 合规的同时，支持多机构医学影像研究。跨 20 家医院训练的模型，能接触到比任何单一机构所能提供的更多样的病理情况。

**手机键盘：**Google 的 Gboard 使用联邦学习改进下一个词的预测，而无需上传用户输入。模型从数百万台设备中学习，同时将文本保留在设备上。这是最早的大规模联邦学习生产部署之一。

<!-- PDF page 521 -->

**金融服务：**银行可以在不共享交易数据的情况下，协作构建欺诈检测模型。每家机构贡献其客户群中的模式；组合后的模型能识别任何一家银行的数据都无法揭示的欺诈。

**边缘 IoT：**工业传感器、自动驾驶车辆和智能设备会产生大量数据，将这些数据集中起来成本高昂或不切实际。联邦学习无需大规模数据传输，就能改进模型。

### 异构性的挑战

联邦学习面临着传统分布式训练中不存在的挑战：

**非独立同分布（Non-IID）数据：**在数据中心，可以打乱数据，确保每块 GPU 都看到具有代表性的样本。在联邦学习中，每个客户端的数据反映其本地分布。在日本训练的键盘模型看到的文本，与在巴西训练的模型不同。这种统计异构性可能导致模型发散，并减慢收敛。

**系统异构性：**客户端的计算能力差别巨大。旗舰智能手机与一部使用了三年的低价手机，不可能以相同速度训练。一些客户端还可能因电量限制或网络问题，在一轮训练中途退出。系统必须能够应对慢节点和部分参与。

**通信约束：**与通过 NVLink 连接的 GPU 不同，联邦客户端通过移动网络或互联网通信。带宽有限而且昂贵。梯度压缩、量化、降低同步频率等技术变得不可或缺，目的不是提升性能，而是让联邦学习切实可行。

### 现代联邦学习技术

研究通过越来越精细的方法应对这些挑战：

**FedProx[12]** 在本地目标函数中加入近端项，防止客户端偏离全局模型太远。当数据高度非独立同分布时，这能稳定训练。

**Scaffold[13]** 使用控制变量校正客户端漂移，在异构数据上比 FedAvg 收敛得更快。

**差分隐私（Differential Privacy）** 可以叠加到联邦学习之上，提供形式化的隐私保证。通过向更新添加经过校准的噪声，即使是聚合模型，也只能揭示有关任何个人数据的有限信息。这在医疗和金融领域尤其重要。

**安全聚合（Secure Aggregation）[14]** 确保服务器只能看到客户端更新的总和，而看不到各个客户端的贡献。即使服务器遭到入侵，也无法提取任一客户端的模型更新。

<!-- PDF page 522 -->

### 面向 LLM 的联邦学习

将联邦学习应用于大语言模型，会带来独有的挑战。一个 7B 参数模型无法装入智能手机，即使微调也需要大量内存。近期工作探索了几种方法：

**使用 LoRA 的联邦微调：**客户端不更新全部参数，而是训练低秩适配器。这既减少通信量（只交换适配器权重），也降低内存需求（适配器很小）。FedIT[15] 及类似方法，让 LLM 的联邦微调变得切实可行。

**拆分学习（Split Learning）：**模型被拆分到客户端与服务器之间。客户端在自己的数据上运行前面的层，并将激活值（而非原始数据）发送给服务器，由服务器完成前向传播。这使得客户端无需持有整个模型，也能训练大模型。

**端侧个性化：**每台设备都维护一个个性化版本，而非训练单一的全局模型。全局模型提供起点，本地微调则适应各个用户。这对于应当体现用户偏好的助手尤其重要。

### Flower 框架

Flower[16] 已成为领先的开源联邦学习框架。它提供：

- 用于定义联邦训练循环的简洁 API。
- 对多种聚合策略（FedAvg、FedProx 等）的支持。
- 与 PyTorch、TensorFlow 和 JAX 的集成。
- 用于开发和研究的仿真能力。
- 生产部署工具。

该框架抽象掉了许多复杂性，让研究人员可以专注于算法，而非基础设施。建立一个基本的联邦训练配置，只需几十行代码。

<!-- PDF page 523 -->

### 何时考虑联邦学习

联邦学习并不是传统分布式训练的替代品，而是适用于特定情境的工具：

| 适合考虑联邦学习的情况 | 适合继续使用传统训练的情况 |
| --- | --- |
| 数据无法离开其来源（隐私、监管要求） | 数据可以集中存储 |
| 数据天然分散（移动设备、边缘设备） | 你能控制基础设施 |
| 参与者互不信任 | 由单一组织开展训练 |
| 通信成本高昂 | 可以使用高带宽互连 |

联邦学习的开销——收敛较慢、通信受限、异构性带来的挑战——意味着当数据可以直接集中时，它并不是合适的选择。但当隐私或实际条件使数据无法集中时，联邦学习能够实现原本无法开展的协作。

## Agentic AI：下一个前沿

近期最令人兴奋的发展之一，或许就是 agentic AI 的兴起。这些系统不只是响应 prompt，还会制定计划、使用工具并执行操作。它们正在把分布式推理推向新的方向。

### 为什么智能体需要分布式系统

考虑智能体决定调用工具时会发生什么。工具可能是代码解释器、网页浏览器、数据库查询或 API 调用。每种工具都有不同的资源需求和延迟特征。有些工具有状态，必须运行在特定 worker 上；有些工具天然容易并行化，另一些则是串行瓶颈。

多智能体系统又增加了一个层次。多个具有不同能力的智能体可能协作完成一项任务，需要相互通信、协调，有时还会产生不同意见。这类通信既可以发生在单个节点内，也可以跨分布式系统进行。

o1 和 DeepSeek-R1[17] 这类模型产生的长推理链，需要跨多个步骤持续进行推理。每一步都可能涉及工具调用、记忆检索或与其他智能体协调。此时，推理不再是一次前向传播，而是可能持续数分钟的长时间计算过程。

<!-- PDF page 524 -->

### 多智能体协作模式

如何编排多个智能体协同工作？目前已经形成了三种常用模式，各自适合不同的问题结构。

![图 11.3：三种常见的多智能体协调模式](../assets/original/page-524-image-01.png)

**图 11.3：三种常见的多智能体协调模式。**

图中英文标签对照：Sequential 为顺序处理，Parallel 为并行处理，Hierarchical 为层级处理；Task 为任务，Agent 为智能体，Aggregate 为汇总，Coordinator 为协调者，Worker 为工作执行者，Output 为输出。

图 11.3 展示了这些模式。在顺序处理模式中，智能体组成一条流水线：第一个提取信息，第二个据此推理，第三个组织输出格式。每个智能体的输出成为下一个智能体的输入。当任务可以自然分解为多个阶段，且阶段间交接清晰时，这种模式很有效。

并行处理采用另一种方式：多个智能体同时处理同一任务。你可能希望获得不同视角，例如一个智能体寻找有创造性的方案，另一个寻找稳妥方案；也可能让不同策略竞速，采用最先完成的结果。结果会传给汇总器，由它合并或选择。

层级处理类似于人类团队的常见工作方式。协调者接收任务，将其分解为子任务，并委派给专门的工作执行者。执行者向协调者报告结果（图中的绿色虚线箭头），协调者再综合这些结果形成最终输出。对于能够自然分解的复杂任务，这种模式尤为合适：协调者负责策略，执行者负责具体实施。

`code/agentic_inference.py` 文件实现了这三种模式，以及根据任务特征选择模式的路由逻辑。

### 分布式工具执行

当智能体决定调用某个工具时，工具究竟在哪里运行？并非所有工具都一样。代码解释器需要具有适当安全隔离的沙箱环境；不能随便在任何地方运行任意代码。

<!-- PDF page 525 -->

网页浏览器可能需要 GPU 加速渲染。另一方面，简单计算器可以在任何具有空闲计算资源的 worker 上运行。

`code/agentic_inference.py` 中的 `DistributedToolExecutor` 负责这类路由。工具注册时可以声明可选的 worker 约束，例如“我需要沙箱”“我需要 GPU”或“我是无状态工具，可以在任何地方运行”。当智能体请求使用工具时，执行器寻找合适的 worker、派发调用，再返回结果。

这使更精细的部署策略成为可能。经常使用的工具可以复制到多个 worker 上，实现负载均衡。有状态工具——例如数据库连接或浏览器会话——固定在特定 worker 上，使状态能够在多次调用间保留。资源密集型工具隔离到专用 worker，避免挤占其他操作的资源。执行器跟踪执行统计，并逐渐学习哪些部署方式最有效。

### 推理型智能体

最复杂的智能体不只是响应，还会思考。面对复杂问题，它们会分解问题、尝试方法、观察结果并调整。这就是 o1、DeepSeek-R1 等推理型智能体所处的领域：推理并非一次前向传播，而是可能跨越数十个步骤的持续思考。

`code/agentic_inference.py` 中的 `ReasoningAgent` 体现了这种模式。它维护一条推理轨迹，持续记录思考、工具调用和观察。每一步，智能体都需要作出选择：进一步思考当前状态，调用工具收集信息，或者给出最终答案。调用工具后，结果会成为新的观察，进入下一轮思考。这个循环持续进行，直到智能体认为已有足够把握回答，或达到步骤上限。

这只是生产级推理系统的简化版本，但体现了其核心动态：思考与行动、内部推演与外部观察之间的相互作用，使智能体能够解决复杂到无法通过单次推理完成的问题。

## 规模化的经济因素

随着分布式 AI 走向成熟，经济因素日益重要。“再加一些 GPU 就行”的时代正在结束，效率和成本优化已成为首要考量。

<!-- PDF page 526 -->

### 工作负载分布

企业工作负载的分布表明，没有任何一个类别占据绝对主导地位：

| 工作负载类型 | 占比 |
| --- | --- |
| 大规模推理 | 34.6% |
| 基础模型训练 | 24.9% |
| 领域专用训练 | 23.3% |
| 微调 | 17.2% |

这种多样性意味着基础设施必须灵活。如果只针对一种工作负载优化，就无法满足全部需求。

组织正在采用混合策略：

- 公有云：处理需求不可预测、具有弹性且变化较大的工作负载。
- 本地部署：承载大量生产推理，此时成本可预测性很重要。
- 近边缘数据中心：处理面向用户、对延迟敏感的 AI 服务。

### 资源管理

当工作负载变化时，动态资源分配不可或缺。`code/resource_management.py` 中的 `AdaptiveGPUAllocator` 根据以下因素估算 GPU 需求：

- 模型大小（内存需求）。
- Batch size（吞吐量需求）。
- 作业优先级（业务重要性）。

它为无法立即调度的作业维护一个队列，资源可用时再处理队列。

### 多租户 GPU 共享

`MultiTenantGPUScheduler` 实现了基于时间片的 GPU 共享：

- 按优先级加权的轮询调度。
- 在租户之间公平分配资源。
- 管理待处理任务队列。
- 允许高优先级作业抢占。

<!-- PDF page 527 -->

这样，多个团队或服务便可以公平共享 GPU 资源，并通过优先级体现业务重要性。

### 梯度压缩

规模扩大后，通信开销可能超过计算耗时。`code/resource_management.py` 中的 `GradientCompression` 可以降低这种开销：

**Top-k 稀疏化[18]**：只保留最大的 k 个梯度值。当保留的梯度占 1% 时，可实现 100 倍压缩。通过误差反馈——将丢弃的梯度累积到下一次迭代——保持收敛性。

**量化**：将精度降低到 8-bit，可实现 4 倍压缩，同时对训练动态的影响很小。它还可以与稀疏化结合，实现更高压缩比。

关键在于梯度具有很强的可压缩性。大多数梯度值很小，对学习的贡献有限。将通信集中在最大的值上，并累积其余梯度，就可以在不牺牲收敛性的情况下大幅降低带宽需求。

## 为未来做好准备

### 需要培养的技能

**MoE 与稀疏架构**：随着 MoE 成为默认架构，理解专家路由策略（TopK、基于 ReLU 的路由）、负载均衡机制和推理时弹性专家扩展，变得越来越重要。

**边缘与云的协同**：推测解码的实现、移动设备内存带宽优化，以及量化技术（GPTQ、AWQ），带来了直到近期才具备可行性的新部署选择。

**大规模通信**：Torchcomms API、NCCLX/RCCLX 后端、异步检查点策略和异构硬件部署，使更大规模的训练和更高效的基础设施利用成为可能。

**推理优化**：理解 RadixAttention 和 PagedAttention 的内部机制、长上下文的流水线并行及多租户 GPU 调度，可以提高服务效率并降低成本。

**智能体系统**：多智能体编排模式、分布式工具执行和推理链优化，代表了分布式 AI 与复杂问题求解相结合的下一个应用前沿。

<!-- PDF page 528 -->

### 持续跟进发展

这一领域发展很快，今天看似前沿的技术，六个月后可能已成为常规做法。跟上进展，需要围绕几个关键信息来源养成习惯。

在日常学习中，arXiv 不可或缺。cs.DC 和 cs.LG 每天都有新论文发布，最优秀的工作往往比会议发表提前数月出现。可以为“distributed training”“inference optimization”和“mixture of experts”等关键词设置提醒。开源项目同样重要：vLLM、SGLang、DeepSpeed 和 Megatron-LM 是理论与实践结合的地方。关注它们的发布说明和 GitHub 讨论，可以了解什么方法在大规模环境中真正有效。xAI、Anthropic、Google 和 Meta 等团队的行业博客定期发布深入技术文章，提供论文中未必包含的实践见解。也不要忽视社区：Hugging Face 论坛、PyTorch Discuss 和 SGLang Discord 是从业者分享实战经验、共同排查棘手问题的地方。

要深入学习，会议仍然不可或缺。NeurIPS、ICML 和 ICLR 等研究会议是新算法和新架构的首发场所，应特别关注高效 ML 和大规模系统相关 workshop。MLSys、OSDI 和 SOSP 等系统会议聚焦基础设施、通信优化和生产部署；如果你关心如何提高系统速度，这些内容非常值得阅读。GTC 和 PyTorch Conference 等行业活动则是厂商发布新硬件和框架的场合，可让你提前了解未来 12–18 个月的发展。

本章末尾的参考资料部分提供了前文提及的关键论文和项目 URL。

## 小结

本章探讨了分布式 AI 的现状，以及影响其未来的趋势：

1. **重心向推理转移**：推理工作负载目前消耗超过 55% 的 AI 基础设施支出，而训练在总计算中的占比逐渐缩小。这正在改变基础设施的优先事项和优化目标。
2. **MoE 占据主导地位**：DeepSeek-V3 等架构表明，一个 671B 参数模型，在每个 token 仅激活 37B 参数的情况下，可以用 550 万美元完成训练。理解专家路由、负载均衡和并行性至关重要。
3. **设备端 AI 已具备实用性**：十亿参数以下的模型、4-bit 量化和 Per-Layer Embeddings 等技术，使 LLM 可以在移动设备上运行。瓶颈是内存带宽，而不是计算能力。

<!-- PDF page 529 -->

4. **100K+ GPU 的规模**：新的通信 API（Torchcomms、NCCLX/RCCLX）和异步检查点，使前所未有规模的训练成为可能。异构硬件支持也越来越重要。
5. **容错不可或缺**：规模扩大后，故障是预期内的事件；一个 100K GPU 集群每天大约发生 100 次故障。弹性训练和异步检查点是必需项，而非可选项。
6. **多模态与智能体**：VLM 和多智能体系统需要用于跨模态 attention 和工具执行的新分布式模式。这些代表了下一个应用前沿。
7. **联邦学习提供另一种范式**：当隐私或监管约束使数据无法集中时，联邦学习是一种成熟的替代方案。FedProx 和安全聚合等技术，能够应对非独立同分布数据与不可信参与者带来的独特挑战。
8. **推理引擎的演进**：SGLang 利用 RadixAttention 达到 16,215 tok/s；vLLM 的 PagedAttention 将 KV cache 浪费降到 4% 以下。两者都支持多种硬件平台。

本书介绍的 DDP、FSDP、DeepSpeed、Megatron-LM、vLLM 和 SGLang 等技术仍是基础，但整个领域还在快速演进。当前的主要瓶颈是供电和散热约束，而非芯片供给。

如果你从第 1 章一路读来，你的起点与大多数实践者相同：模型超出了单张 GPU 的能力，随之而来的是关于硬件、并行策略、训练框架、推理引擎和生产部署的越来越多的问题。本章将这些内容放到下一阶段的发展中审视：大规模 MoE、设备端推理、容错，以及推理而非训练主导基础设施支出的世界。工具会持续变化，但你在这一过程中建立的系统思维不会过时。

分布式 AI 的未来正在由突破边界的研究者和开展大规模部署的实践者共同书写。完成本书的学习后，你已更有能力跟进这些工作，并参与创造未来。

## 代码摘要

- `torch.distributed.checkpoint.save`：使用 DCP 进行异步分布式检查点保存。
- `torch.distributed.checkpoint.load`：跨 rank 加载分片检查点。
- `torch.distributed.elastic.multiprocessing`：具有容错能力的弹性训练。
- `torch.ao.quantization.quantize_dynamic`：用于模型压缩的动态量化。

<!-- PDF page 530 -->

- `flwr.client.NumPyClient`：Flower 联邦学习客户端接口。
- `flwr.server.strategy.FedAvg`：联邦平均聚合策略。
- `megatron.core.transformer.moe.router.TopKRouter`：Megatron MoE 的 top-k 路由。
- `vllm.LLM`：带 PagedAttention 的 vLLM 推理引擎。
- `sglang.Engine`：带 RadixAttention 的 SGLang 运行时。

## 有用链接

### MoE 架构

- DeepSeek-V3 Technical Report：<https://arxiv.org/abs/2412.19437>
- LatentMoE: Toward Optimal Accuracy per FLOP：<https://arxiv.org/abs/2601.18089>
- MoSE: Mixture of Slimmable Experts：<https://arxiv.org/abs/2602.06154>
- Elastic MoE: Inference-Time Expert Scaling：<https://arxiv.org/abs/2501.03140>
- ReMoE: Fully Differentiable MoE with ReLU Routing：<https://arxiv.org/abs/2412.14711>

### 通信与规模扩展

- NVIDIA NCCL：<https://developer.nvidia.com/nccl>
- Torchcomms API：<https://pytorch.org/blog/torchcomms/>
- RCCLX for AMD Platforms：<https://engineering.fb.com/2026/02/24/data-center-engineering/rrcclx-innovating-gpu-communications-amd-platforms-meta/>
- PyTorch Distributed Checkpoint：<https://pytorch.org/docs/stable/distributed.checkpoint.html>
- Async Checkpointing Improvements：<https://pytorch.org/blog/6x-faster-async-checkpointing/>
- Deep Gradient Compression：<https://arxiv.org/abs/1712.01887>

### 推理引擎

- SGLang（RadixAttention）：<https://arxiv.org/abs/2312.07104>
- SGLang Pipeline Parallelism：<https://lmsys.org/blog/2026-01-15-chunked-pipeline/>
- SGLang 文档：<https://sgl-project.github.io/>
- vLLM（PagedAttention）：<https://arxiv.org/abs/2309.06180>

<!-- PDF page 531 -->

- vLLM 文档：<https://docs.vllm.ai/>
- Speculative Decoding：<https://arxiv.org/abs/2211.17192>

### 节省内存的 attention

- Multi-head Latent Attention（DeepSeek-V2）：<https://arxiv.org/abs/2405.04434>
- Ring Attention：<https://arxiv.org/abs/2310.01889>
- FlashAttention-2：<https://arxiv.org/abs/2307.08691>

### 设备端 AI 与量化

- GPTQ: Post-Training Quantization：<https://arxiv.org/abs/2210.17323>
- AWQ: Activation-aware Weight Quantization：<https://arxiv.org/abs/2306.00978>
- KV Cache Compression：<https://arxiv.org/abs/2405.12981>
- Google LiteRT：<https://ai.google.dev/edge/litert>
- Gemma 3n：<https://ai.google.dev/gemma/docs/gemma-3n>

### 推理与 Agentic AI

- DeepSeek-R1：<https://arxiv.org/abs/2501.12948>
- ReAct: Reasoning and Acting in Language Models：<https://arxiv.org/abs/2210.03629>

### 容错与弹性训练

- PyTorch Elastic：<https://pytorch.org/docs/stable/elastic/run.html>
- TorchSnapshot：<https://pytorch.org/torchsnapshot/>

### 联邦学习

- FedAvg: Communication-Efficient Learning from Decentralized Data：<https://arxiv.org/abs/1602.05629>
- FedProx: Federated Optimization in Heterogeneous Networks：<https://arxiv.org/abs/1812.06127>
- SCAFFOLD: Stochastic Controlled Averaging：<https://arxiv.org/abs/1910.06378>
- Secure Aggregation for Privacy-Preserving ML：<https://eprint.iacr.org/2017/281>
- Flower Framework：<https://flower.ai/>
- NVIDIA FLARE：<https://github.com/NVIDIA/NVFlare>
- FedIT: Federated Instruction Tuning of LLMs：<https://arxiv.org/abs/2409.12568>

<!-- PDF page 532 -->

## 参考资料

1. LMSYS/SGLang project updates. <https://github.com/sgl-project/sglang>，<https://lmsys.org/blog/>
2. LatentMoE: Toward Optimal Accuracy per FLOP. <https://arxiv.org/abs/2601.18089>
3. MoSE: Mixture of Slimmable Experts. <https://arxiv.org/abs/2602.06154>
4. Elastic MoE: Inference-Time Expert Scaling. <https://arxiv.org/abs/2501.03140>
5. ReMoE: Fully Differentiable Mixture-of-Experts with ReLU Routing. <https://arxiv.org/abs/2412.14711>
6. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. <https://arxiv.org/abs/2210.17323>
7. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. <https://arxiv.org/abs/2306.00978>
8. Fast Inference from Transformers via Speculative Decoding. <https://arxiv.org/abs/2211.17192>
9. Ring Attention with Blockwise Transformers for Near-Infinite Context. <https://arxiv.org/abs/2310.01889>
10. Communication-Efficient Learning of Deep Networks from Decentralized Data. <https://arxiv.org/abs/1602.05629>
11. NVIDIA FLARE: Federated Learning Application Runtime Environment. <https://github.com/NVIDIA/NVFlare>
12. Federated Optimization in Heterogeneous Networks. <https://arxiv.org/abs/1812.06127>
13. SCAFFOLD: Stochastic Controlled Averaging for Federated Learning. <https://arxiv.org/abs/1910.06378>
14. Practical Secure Aggregation for Privacy-Preserving Machine Learning. <https://eprint.iacr.org/2017/281>
15. Federated Instruction Tuning of LLMs with Domain Coverage Augmentation. <https://arxiv.org/abs/2409.12568>
16. Flower: A Friendly Federated Learning Framework. <https://flower.ai/>

<!-- PDF page 533 -->

17. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. <https://arxiv.org/abs/2501.12948>
18. Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training. <https://arxiv.org/abs/1712.01887>

## 练习

### 选择题

1. MoE（Mixture of Experts）架构的主要优势是什么？

   a) 更快的训练收敛；b) 扩展模型容量而无须按相同比例增加计算量；c) 不再需要分布式训练；d) 减小模型大小。

2. 在一个具有 64 个专家、使用 top-2 路由的典型 MoE 层中，每个 token 由多少个专家处理？

   a) 1；b) 2；c) 32；d) 64。

3. 在移动设备上进行设备端 LLM 推理时，主要瓶颈是什么？

   a) CPU 计算能力；b) 存储空间；c) 内存带宽；d) 电池容量。

4. 推测解码在边缘与云协同场景中实现了什么？

   a) 减小模型大小；b) 使用小型草稿模型提出 token，再由较大模型验证；c) 消除网络延迟；d) 压缩梯度。

5. 在 100K GPU 的规模下，每张 GPU 的可靠性为 99.9% 时，每天大约会发生多少次故障？

   a) 1；b) 10；c) 100；d) 1000。

6. MoE 训练中，负载均衡损失的目的是什么？

   a) 减少内存使用；b) 鼓励均匀利用专家；c) 加快推理；d) 压缩模型权重。

7. 专家并行中，哪种通信模式的成本最高？

   a) Broadcast；b) Reduce；c) All-to-all；d) Gather。

8. Ring Attention 以什么为代价减少内存使用？

   a) 准确率；b) 更多通信轮次；c) 更大的 batch size；d) 更少的专家。

### 简答题

1. 解释为什么推理工作负载如今消耗超过 55% 的 AI 基础设施支出，而仅仅几年前还是训练占主导地位。
2. 描述同步检查点和异步检查点的关键区别，以及异步检查点为何对大规模系统很重要。

<!-- PDF page 534 -->

3. VLM（Vision-Language Model，视觉语言模型）使用跨模态 attention。请解释其含义，并说明将它分布式部署时面临的一项挑战。
4. 比较梯度压缩中的 top-k 梯度稀疏化与量化。它们各有哪些取舍？

### 动手练习

#### 实现基本的 MoE 路由

创建一个简单的 MoE 路由器，要求如下：

- 接收输入 token，并将其路由到 top-k 专家。
- 计算负载均衡损失。
- 返回加权后的专家输出。

参考 `code/moe_layer.py` 获取指导。使用 4 个专家、top-2 路由进行测试，并测量一个输入 batch 中的专家利用率。

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按页面步骤操作。

![原书资源解锁二维码](../assets/original/page-534-image-01.png)

![立即解锁（UNLOCK NOW）](../assets/original/page-534-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

<!-- PDF page 535 -->

<!-- 原 PDF 此页为空白，保留页标以对应原书。 -->

<!-- PDF page 1 -->

# 分布式 AI 系统

## 面向生产级 AI 的可扩展训练、推理与服务系统构建实用指南

![原书封面：分布式 AI 系统](../assets/original/page-001-image-01.png)

封面文字译文：

- Distributed AI Systems：分布式 AI 系统。
- A practical guide to building scalable training, inference, and serving systems for production AI：面向生产级 AI 的可扩展训练、推理与服务系统构建实用指南。
- Foreword by Gang Zhao, Staff Engineer, NVIDIA：NVIDIA 资深工程师（Staff Engineer）Gang Zhao 作序。
- 作者：Fuheng Wu。
- 出版社：Packt。

<!-- PDF page 2 -->

# 分布式 AI 系统

面向生产级 AI 的可扩展训练、推理与服务系统构建实用指南

Fuheng Wu

![扉页上的 Packt 出版社标志](../assets/original/page-002-image-01.png)

<!-- PDF page 3 -->

<!-- 原书此页为空白页，已对照源 PDF 渲染图确认。 -->

<!-- PDF page 4 -->

![书法题字：分布式 AI 系统](../assets/original/page-004-image-01.png)

图中文字：Distributed AI Systems（分布式 AI 系统）；右上署名为“玄心”。原图中的印章一并保留。

<!-- PDF page 5 -->

# 分布式 AI 系统

版权所有 © 2026 Packt Publishing

保留所有权利。未经出版商事先书面许可，不得以任何形式或任何方式复制本书的任何部分，将其存储于检索系统中，或进行传播；但评论性文章或书评中引用的简短引文除外。

编写本书时，我们已尽一切努力确保所呈现信息的准确性。然而，本书所含信息在销售时不附带任何明示或默示的保证。对于因本书而直接或间接造成，或被声称因本书而直接或间接造成的任何损害，作者、Packt Publishing 及其经销商和分销商均不承担责任。

Packt Publishing 已尽力通过适当使用大写字母，提供本书提及的所有公司和产品的商标信息。然而，Packt Publishing 无法保证这些信息的准确性。

- 出版业务总监：Kunal Chaudhari
- 合作关系负责人：Rithika Shetty
- 项目经理：Ankit Maroli
- 内容工程师：Deepayan Bhattacharjee
- 技术编辑：Aditya Bharadwaj
- 文字编辑：Deepayan Bhattacharjee
- 索引编制：Tejal Soni
- 制作设计师：Ganesh Bhadwalkar
- 增长负责人：Vinishka Kalra

首次出版：2026 年 6 月

制作编号：1290626

出版商：Packt Publishing Ltd.

Grosvenor House  
11 St Paul's Square  
Birmingham  
B3 1RB, UK.

ISBN 978-1-80730-171-2

[www.packtpub.com](https://www.packtpub.com)

<!-- PDF page 6 -->

献给我的父母，Chuntao He 和 Zongyuan Wu。

—— Fuheng Wu

<!-- PDF page 7 -->

# 序

我与 Fuheng Wu 相识多年。我们都曾在 Bloomberg 和 Uber 工作，此后也一直深耕同一领域。后来我先后去了 Meta、Anyscale 和 NVIDIA，我们仍不断交流有关分布式 AI 的心得。在 Uber 时，我们经常交换技术想法：当时我在做 OpenSearch，而他正使用 Petastorm 构建分布式 AI 系统，并在 Michelangelo 上使用 Horovod 训练模型。我近距离见识过他那种以生产实践为先的本能：调试时的反复排查、集群故障，以及在真实约束下交付的压力。当他告诉我准备写这本书时，我毫不怀疑，书中内容一定会立足于这些经历，而不会停留在教科书式的抽象论述。这一区别从未像现在这样重要，因为 AI 已进入一个新时代：进步越来越不仅取决于更好的模型，还取决于能够训练这些模型并为其提供服务的系统。

这一转变正发生在技术史上最具变革性的时代之一。人工智能飞速演进，从小众的统计模型发展为拥有数十亿乃至数万亿参数的庞大语言模型和多模态系统，从根本上改变了我们与计算的关系。然而，尽管这些模型的数学表述仍优雅地遵循深度学习的基本原理，运行它们的工程现实却已经变得极其复杂。如今，制约 AI 进步的瓶颈已不只是算法上的创造力；从根本上说，它是一项系统工程挑战。

在单个 GPU 上构建神经网络已经成为常规工作，其复杂性被现代软件库封装起来。然而，将同一个网络的训练分布到数千块专用芯片上，或为数百万并发用户编排低延迟、高吞吐量的推理，则是截然不同的挑战。这要求对物理硬件、高速网络拓扑、内存管理技巧、复杂的软件编排以及算法的细微之处，具备深入的跨学科掌握能力。在这个领域，即使只有一个处理不当的通信瓶颈，也可能让硬件利用率从极致高效降至举步维艰，令价值数百万美元的计算基础设施闲置。

长期以来，分布式 AI 领域的知识一直彼此割裂。希望掌握这一领域的工程师，不得不自行拼凑分散的学术论文、零碎的博客文章、顶尖科技公司内部口耳相传的经验，以及杂乱的开源仓库文档。在并行机制的高层理论解释与运行稳定、容错的工作负载所需的实际代码之间，一直存在明显鸿沟；从在 HPC 集群上启动多节点训练，到在生产环境中可靠地提供模型服务，无不如此。

<!-- PDF page 8 -->

《分布式 AI 系统：面向生产级 AI 的可扩展训练、推理与服务系统构建实用指南》正是业界迫切需要的全面蓝图，也是一本我希望 Fuheng 多年前就已写出的书。

Fuheng Wu 通过本书完成了一件了不起的事情：他揭开了 AI 基础设施工程这个黑箱的神秘面纱。本书将训练、推理和集群管理视为一个完整的生命周期，而不是彼此孤立的领域。它系统地带领读者走过完整的运行流程：从理解构成物理基石的芯片与高速互连，到掌握 PyTorch DDP、FSDP、DeepSpeed ZeRO 优化，以及用于多节点扩展的 Megatron 风格张量并行、流水线并行和专家并行。

关键在于，本书认识到训练只是战斗的一半。在现实世界的 AI 部署中，能否高效地提供模型服务，决定了 AI 在经济和工程上是否可行。通过深入介绍分布式推理基础、vLLM 和 SGLang，Fuheng 为工程师提供了驾驭内存碎片问题、释放巨大吞吐潜力的工具。本书还介绍了如何使用 SLURM 在 HPC 集群上运行多节点训练，以及如何利用 Kubernetes、GPU 调度和可观测性构建生产服务栈，让你的系统不仅在理论上可行，还能在真实工作负载下保持韧性和可维护性。

无论你是希望突破单个加速器限制来扩展模型的机器学习工程师，承担现代 AI 集群建设任务的平台工程师，还是正在设计下一代企业 AI 基础设施的架构师，本书都将成为你的权威指南。Fuheng 以实践为导向、以代码为先的方法，把令人望而生畏的基础设施挑战转化为可预测、可重复的工程方法。

阅读这些章节时，我鼓励你不仅要理解代码，还要深入研究其背后的资源估算、内存管理和网络通信模式。当今的框架必然会不断演进，但本书细致阐述的分布式系统原理，在未来多年仍将是 AI 基础设施的根基。

Gang Zhao  
NVIDIA、Anyscale、Meta、Uber 资深工程师（Staff Engineer）  
2026 年 6 月

<!-- PDF page 9 -->

# 参与人员

## 关于作者

Fuheng Wu 是 Oracle Generative AI 的首席机器学习技术负责人，专注于面向企业 AI 工作负载的分布式训练、推理和 GPU 系统。他曾交付 Oracle 大规模视觉与文档 AI 模型以及 Oracle Code Assist（Oracle 的 AI 编程助手）的核心组件，并与他人合著了一篇 Microsoft–Oracle 博客文章，介绍使用 ONNX Runtime 进行高性能深度学习。他毕业于新加坡—麻省理工学院联盟项目，期间跟随 MIT 的 Gilbert Strang 学习线性代数。他的职业生涯始于网易的应用机器学习工作，随后前往华尔街从事量化金融，在 Bloomberg 为可转换债券定价，并在 WorldQuant 开发算法交易策略。之后，他加入 Uber，使用 Petastorm 和 Horovod 在 Michelangelo 上构建分布式训练系统。

Fuheng 在 PyTorch Distributed、DeepSpeed、Megatron 风格并行、Kubernetes GPU 集群和生产环境 LLM 服务方面均有实践经验。他参与贡献的开源项目包括 SGLang、vLLM、genai-bench、pyLLaMA、chatLLaMA 和 HiQ，并著有《Mathematics for AI and Machine Learning》。他在得克萨斯大学奥斯汀分校 McCombs 商学院教授生成式 AI 基础课程，也指导准备参加 AI 奥林匹克竞赛的学生。他还以 Xuan Xin 为笔名，创作了诗意回忆录《Above the Clouds: From Mountain Springs to the Edge of AI in Silicon Valley》和音乐专辑《Let's Train the Model》（2024），后者将深度学习与 AI 概念化为音乐。技术之外，他还是一位禅意书法家和志愿数学辅导教师。

感谢以下人士对本书早期草稿提供的详细反馈：

- Liu Yong：新加坡国立大学（NUS）博士。
- Huaizheng Zhang：ByteDance 资深研究科学家（Staff Research Scientist）。
- Junwei Zhang：生成式 AI（GenAI）｜工程师｜版主｜1.8 万以上关注者｜曾任职于 Uber、DoorDash。
- Junnan Li：Salesforce 研究总监；研究方向包括时间序列、CUA 和多模态 AI（BLIP）。
- Jerry Liu：LlamaIndex 联合创始人兼 CEO。
- Henry Mao：smithery.ai 联合创始人｜曾为 Jenni.ai 联合创始人（已退出）。
- Doris Xin：Disarray CEO 兼联合创始人｜加州大学伯克利分校计算机科学博士｜曾任职于 LinkedIn、Google、Databricks。
- You Yang：新加坡国立大学教授。
- Juncong Jack Wu：2026 年美国 AI 奥林匹克竞赛全国赛铜牌；加拿大 AI 奥林匹克竞赛全国资格赛杰出荣誉榜、国家队选拔前 18 名；USACO 银组。

<!-- PDF page 10 -->

## 关于审阅者

Xuanyu Zhang 是一位机器学习工程师，专注于分布式 AI 基础设施、大语言模型服务和推理性能优化。他的工作聚焦于现代生成式 AI 背后的系统层，包括模型服务运行时、推测解码、量化、连续批处理、GPU 性能工程，以及大规模模型的多 GPU 和多节点部署。

Xuanyu 曾在 Apple、Together AI 和 Mistral AI 等领先科技及 AI 公司从事生产级机器学习和 AI 基础设施工作。在这些岗位上，他参与了用于大规模模型推理的高性能系统的设计、优化和部署，将前沿 AI 研究与可靠的生产工程相结合。他的经验涵盖实际系统实现，以及对分布式训练和推理架构的深入技术评估。

作为《分布式 AI 系统》的审阅者，Xuanyu 为本书带来了业界实践者的视角，尤其关注书中关于大语言模型训练和推理系统的讲解与练习是否准确、清晰且具有实际价值。他的审阅重点在于确保内容在技术上严谨，易于工程师和研究人员理解，并立足于现实世界的 AI 基础设施挑战。

<!-- PDF page 11 -->

<!-- 原书此页为空白页，已对照源 PDF 渲染图确认。 -->

<!-- PDF page 12 -->

# 目录（原书目录）

> 以下为原书完整目录；条目右侧页码均为**原书页码**，不是本中文译稿的 PDF 页码。英文专业名、API 名称和缩写按原文保留。目录尚未重建为中文 Markdown 各节跳转链接；原 PDF 的链接目标保存在 `../source/page-assets.json`。

<!-- 原书标题：Table of Contents；目录首张页未显示罗马页码。 -->

## 前言（Preface） — xxxi

### 随书免费福利（Free benefits with your book） — xxxv

## 第 1 章：现代分布式 AI 简介（Chapter 1: Introduction to Modern Distributed AI）— 1

### 概述（Overview）— 1

### 为什么现代 AI 需要分布式系统（Why modern AI requires distribution）— 2

#### 规模挑战（The scale challenge）— 4

#### 估算模型资源需求（Estimating model resource requirements）— 5

##### 训练内存需求（Training memory requirements）— 6

##### 推理内存需求（Inference memory requirements）— 16

##### GPU 需求估算（GPU requirements estimation）— 17

##### 现实世界的考量（Real-World considerations）— 17

#### 从经典 ML 到基础模型的演进（The evolution from classic ML to foundation models）— 18

### 现代 AI 模型生命周期（The modern AI model lifecycle）— 19

#### 训练：学习阶段（Training: the learning phase）— 20

#### 推理：预测/生成阶段（Inference: the prediction/generation phase）— 20

#### 服务：生产系统（Serving: the production system）— 21

### 决策框架：何时需要分布式系统？（Decision framework: when do you need distributed systems?）— 21

#### 决策树：快速参考（Decision tree: quick reference）— 22

#### 理解决策树（Understanding the decision tree）— 22

### 动手实践：运行分布式训练（Hands-On: running distributed training）— 23

#### 环境设置（Environment setup）— 24

#### 单 GPU 基线（Single-GPU baseline）— 25

#### 多 GPU 分布式训练（Multi-GPU distributed training）— 26

#### 扩展训练：CIFAR-10，20 个 epoch（Extended training: CIFAR-10 with 20 epochs）— 28

#### 分布式推理：吞吐量扩展（Distributed inference: throughput scaling）— 30

### 使用 PyTorch 掌握分布式 AI 基础（Distributed AI fundamentals with PyTorch）— 31

<!-- PDF page 13 -->
<!-- 原书目录页码：xii -->

#### 分布式 AI 技术栈（The distributed AI stack）— 31

#### 进程组与秩（Process Groups and Ranks）— 34

#### 初始化进程组（Initializing the process group）— 34

#### 集合通信操作（Collective operations）— 36

##### AllReduce — 36

##### AllGather — 37

##### Broadcast — 39

##### Reduce — 40

##### Gather — 42

##### Scatter — 43

##### ReduceScatter — 45

##### AlltoAll — 46

##### 选择正确的操作（Choosing the right operation）— 48

#### DistributedDataParallel（DDP）— 48

#### DistributedSampler — 49

#### 启动分布式作业（Launching distributed jobs）— 50

### 代码总结（Code summary）— 50

### 参考文献（References）— 51

### 练习（Exercises）— 51

#### 进程组初始化（Process group initialization）— 51

#### 手动实现 AllReduce（Manual AllReduce implementation）— 52

#### 带验证的 Broadcast（Broadcast with verification）— 53

#### DistributedSampler 封装器（DistributedSampler wrapper）— 54

#### 梯度同步计时（Gradient synchronization timing）— 55

#### 预期学习成果（Expected learning outcomes）— 56

## 第 2 章：GPU 硬件、网络与并行策略（Chapter 2: GPU Hardware, Networking, and Parallelism Strategies）— 57

### 计算能力：AI 集群与指标（Computational power: AI clusters and metrics）— 57

#### 什么是计算能力？（What is computational power?）— 57

#### 为什么需要集群？（Why clusters?）— 59

#### AI 集群：为训练和推理而构建（AI clusters: built for training and inference）— 60

#### AI 集群的关键指标（Key metrics for AI clusters）— 61

<!-- PDF page 14 -->
<!-- 原书目录页码：xiii -->

### 中央处理器（CPU）（Central Processing Unit (CPU)）— 64

#### CPU 架构基础（CPU Architecture Basics）— 64

#### CPU-GPU 交互（CPU-GPU Interaction）— 65

#### NUMA 与 CPU 亲和性（NUMA and CPU affinity）— 65

#### 分布式训练的 CPU 需求（CPU requirements for distributed training）— 66

### 图形处理器（GPU）（Graphics Processing Unit (GPU)）— 66

#### 理解 GPU 内存与计算架构（Understanding GPU memory and compute architecture）— 66

#### 关键架构里程碑（Key architecture milestones）— 69

#### 这些数字对训练意味着什么（What these numbers mean for training）— 69

#### 图形处理器（GPU）产品系列（Graphics Processing Unit (GPU) product families）— 70

#### 选择合适的 GPU（Choosing the right GPU）— 71

#### 重要的架构特性（Architecture features that matter）— 71

### 张量处理器（TPU）（Tensor Processing Unit (TPU)）— 72

#### TPU 为何存在（Why TPUs exist）— 72

#### TPU 架构：脉动阵列（TPU architecture: systolic arrays）— 73

#### TPU 代际（TPU generations）— 73

#### TPU pod 架构（TPU pod architecture）— 73

#### TPU 与 GPU：何时使用哪一种（TPU vs GPU: when to use which）— 74

#### TPU 编程模型（TPU programming model）— 75

#### 稀疏核心（自 v4 起）（Sparse core (since v4)）— 75

### 神经处理器（NPU）（Neural Processing Unit (NPU)）— 76

#### NPU 有何不同（What makes NPUs different）— 76

#### NPU 架构：AI 核心与内存（NPU architecture: AI cores and memory）— 77

#### 训练型与推理型 NPU（Training vs inference NPUs）— 77

#### NPU 软件栈（NPU software stack）— 78

#### NPU 与 GPU：何时选择哪一种（NPU vs. GPU: when to choose which）— 78

#### NPU 互连与扩展（NPU interconnects and scaling）— 78

#### NPU 格局（The NPU landscape）— 79

### 高速互连：网络骨干（High-Speed interconnects: the network backbone）— 79

### 芯片编程系统：SPMD 与 CUDA（Chip programming systems: SPMD and CUDA）— 81

#### 编程模型与执行模型（Programming models vs. execution models）— 81

#### SPMD：单程序多数据（SPMD: single program, multiple data）— 81

<!-- PDF page 15 -->
<!-- 原书目录页码：xiv -->

#### CUDA 的执行模型：SIMT（CUDA's execution model: SIMT）— 82

#### 为什么采用 SIMT 而非 SIMD？（Why SIMT over SIMD?）— 83

#### CUDA 线程索引（CUDA thread indexing）— 83

#### CUDA 中的内存层次结构（Memory hierarchy in CUDA）— 84

#### 框架如何使用 CUDA（How frameworks use CUDA）— 84

#### 分布式训练中的 SPMD（SPMD in distributed training）— 85

#### AMD 与其他替代方案（AMD and other alternatives）— 85

### 分布式通信：模式与原语（Distributed communication: patterns and primitives）— 85

### 并行：核心策略（Parallelism: core strategies）— 86

#### 并行分类表（Parallelism taxonomy table）— 87

#### 确定并行方式的三个问题（The three questions for parallelism determination）— 88

#### 数据并行：复制式与分片式（Data parallelism: replicated and sharded）— 89

#### 模型并行：计算分片（Model parallelism: compute sharding）— 89

#### 组合策略（Combining Strategies）— 90

#### 组合模式（混合并行）（Composition patterns (hybrid parallelism)）— 90

### 策略选择：选择正确的方法（Strategy selection: choosing the right approach）— 91

#### 训练策略决策树（Training strategy decision tree）— 91

#### 训练的关键考量（Key considerations for training）— 94

#### 推理策略决策树（Inference strategy decision tree）— 94

#### 推理的关键考量（Key considerations for inference）— 96

#### 实用技巧（Practical tips）— 97

### 动手实践：硬件检查与带宽测试（Hands-On: hardware inspection and bandwidth testing）— 97

#### 环境设置（Environment Setup）— 97

#### 步骤 1：检查 GPU 硬件（Step 1: inspect GPU hardware）— 97

#### 步骤 2：检查硬件拓扑（Step 2: inspect hardware topology）— 98

#### 步骤 3：测量单 GPU 内存带宽（Step 3: measure Single-GPU memory bandwidth）— 99

#### 步骤 4：基准测试 GPU 间通信（Step 4: benchmark Inter-GPU communication）— 100

#### 步骤 5：分析结果（Step 5: analyze results）— 102

### 代码总结（Code summary）— 103

### 注释与参考文献（Notes and references）— 104

### 练习（Exercises）— 104

#### GPU 硬件检查器（GPU hardware inspector）— 104

<!-- PDF page 16 -->
<!-- 原书目录页码：xv -->

#### 内存需求计算器（Memory requirement calculator）— 105

#### 拓扑检测与分析（Topology detection and analysis）— 106

#### 并行策略选择器（Parallelism strategy selector）— 107

#### 预期学习成果（Expected learning outcomes）— 109

## 第 3 章：使用 PyTorch DDP 进行分布式训练（Chapter 3: Distributed Training with PyTorch DDP）— 111

### DDP 的内部工作原理（How DDP works internally）— 111

#### 基本流程（The basic flow）— 112

#### 数据并行（DP）与分布式数据并行（DDP）（Data Parallel (DP) vs. Distributed Data Parallel (DDP)）— 113

#### 梯度分桶：为何重要（Gradient bucketing: why it matters）— 114

#### 通信–计算重叠（Communication–Computation overlap）— 114

#### AllReduce 操作（The AllReduce operation）— 115

#### 混合精度与梯度缩放（Mixed precision and gradient scaling）— 116

#### 缓冲区同步（Buffer Synchronization）— 117

#### DDP 前向传播实现细节（DDP forward pass implementation details）— 117

#### DDP 计算–通信重叠实现（DDP Computation–Communication overlap implementation）— 118

### 设置单节点 DDP（Setting up Single-Node DDP）— 118

#### 使用 torchrun（推荐）（Using torchrun (recommended)）— 118

#### 理解环境变量（Understanding the environment variables）— 121

#### 使用 DistributedSampler（Using DistributedSampler）— 121

#### 分布式训练的 DataLoader 内部机制（DataLoader internals for distributed training）— 124

#### 设备选择最佳实践（Device selection best practices）— 125

#### 完整的单节点示例（A complete single node example）— 126

### 设置多节点 DDP（Setting up Multi-Node DDP）— 128

#### 多节点架构（Multi-Node rchitecture）— 129

#### 启动多节点训练（Launching Multi-Node training）— 129

##### 使用 SLURM 启动多节点任务（Using SLURM for Multi-Node launch）— 130

#### 网络配置（Network configuration）— 131

#### 多节点环境变量（Environment variables for Multi-Node）— 132

#### 完整的多节点示例（A complete Multi-Node example）— 132

### 调试与故障排除（Debugging and troubleshooting）— 133

#### 挂起：最常见的问题（Hangs: the most common problem）— 134

<!-- PDF page 17 -->
<!-- 原书目录页码：xvi -->

#### 结果错误或梯度不一致（Wrong results or inconsistent gradients）— 136

#### CUDA 内存不足（CUDA out of memory）— 137

#### 性能问题（Performance issues）— 139

#### 网络调试（Network debugging）— 141

### 分析 DDP 性能（Profiling DDP performance）— 141

#### 使用 torch.profiler.profile 分析 DDP（Using torch.profiler.profile for DDP analysis）— 141

#### 分析计算–通信重叠（Analyzing Computation–Communication overlap）— 145

#### 分析多节点 DDP（Profiling Multi-Node DDP）— 146

### 优化 DDP 性能（Optimizing DDP performance）— 148

#### 混合精度训练（Mixed precision training）— 148

#### 梯度累积（Gradient accumulation）— 149

#### 通信重叠优化（Communication overlap optimization）— 150

#### 调整分桶大小（Tuning bucket sizes）— 151

#### 查找未使用的参数（Finding unused parameters）— 151

#### 静态图优化（Static graph optimization）— 152

### 分布式作业的检查点与恢复（Checkpointing and resuming distributed jobs）— 152

#### 保存检查点（Saving checkpoints）— 153

#### 加载检查点（Loading checkpoints）— 153

#### 保存 RNG 状态以保证可复现性（Saving RNG state for reproducibility）— 154

#### 原子检查点（Atomic checkpointing）— 155

#### 检查点最佳实践（Checkpointing best practices）— 155

### DDP 高级特性（Advanced DDP features）— 156

#### 梯度钩子（Gradient hooks）— 156

#### 通信钩子（Communication hooks）— 156

#### 使用 join() 处理不均衡输入（Handling uneven inputs with join()）— 157

### 最佳实践与常见模式（Best practices and common patterns）— 158

### 弹性数据并行（Elastic data parallelism）— 160

#### 弹性训练的工作原理（How elastic training works）— 160

#### 启动弹性训练（Launching elastic training）— 161

#### 何时使用弹性训练（When to use elastic training）— 162

### 完整示例：使用 Transformer 的 DDP（Complete example: DDP with a transformer）— 162

### 总结（Summary）— 162

<!-- PDF page 18 -->
<!-- 原书目录页码：xvii -->

### 代码总结（Code summary）— 163

### 参考文献（References）— 164

### 练习（Exercises）— 164

#### 实现手动梯度同步（Implement manual gradient synchronization）— 164

#### 比较 DP 与 DDP 的性能（Compare DP vs DDP performance）— 165

#### 实现梯度分桶（Implement gradient bucketing）— 166

#### 实现容错 DDP 训练（Implement Fault-Tolerant DDP training）— 167

#### 使用 NCCL 分析通信模式（Analyze communication patterns with NCCL）— 168

#### 预期学习成果（Expected learning outcomes）— 170

## 第 4 章：使用全分片数据并行（FSDP）进行扩展（Chapter 4: Scaling with Fully Sharded Data Parallel (FSDP)）— 171

### 从 DDP 到 FSDP（From DDP to FSDP）— 171

### FSDP 为何能支持超出内存容量的模型（Why FSDP enables Larger-Than-Memory models）— 172

#### FSDP 的工作原理（How FSDP works）— 173

#### FSDP1 与 FSDP2：演进过程（FSDP1 vs FSDP2: the evolution）— 174

#### 原始 FSDP（FSDP1）（Original FSDP (FSDP1)）— 175

### FSDP2：逐参数分片 API（FSDP2: the per-parameter sharding API）— 177

#### 设备网格：基础（Device mesh: the foundation）— 178

#### 关键参数（Key parameters）— 179

#### 分层分片（Hierarchical sharding）— 181

### 完整工作示例：使用 FSDP 进行 T5 摘要生成（A complete working example: T5 summarization with FSDP）— 182

### 使用 FSDP2 进行检查点处理（Checkpointing with FSDP2）— 187

#### 使用 DCP API（推荐）（Using the DCP API (recommended)）— 187

#### 手动分片检查点（Manual sharded checkpointing）— 188

#### 用于评估的完整 state dict（Full state dict for evaluation）— 190

### 预取：优化通信（Prefetching: optimizing communication）— 191

#### 前向预取（Forward prefetching）— 191

#### 反向预取（Backward prefetching）— 192

#### 何时使用预取（When to use prefetching）— 192

### 激活检查点与卸载（Activation checkpointing and offloading）— 192

#### 激活检查点对 FSDP 为何重要（Why activation checkpointing matters with FSDP）— 193

#### 使用激活检查点（Using activation checkpointing）— 193

<!-- PDF page 19 -->
<!-- 原书目录页码：xviii -->

#### CPU 卸载（CPU offloading）— 194

#### 何时使用卸载（When to use offloading）— 195

### 性能优化（Performance optimization）— 195

#### 分析 FSDP 训练（Profiling FSDP training）— 195

#### 优化通信（Optimizing communication）— 196

#### 优化激活内存（Optimizing activation memory）— 197

#### 内存分析（Memory profiling）— 197

### 多节点 FSDP 训练（Multi-node FSDP training）— 197

#### 设置多节点 FSDP（Setting up multi-node FSDP）— 198

#### 多节点网络配置（Network configuration for multi-node）— 198

#### 多节点检查点（Checkpointing on multi-node）— 199

#### SLURM 集成（SLURM integration）— 199

#### 扩展性考量（Scaling considerations）— 200

### 调试 FSDP 问题（Debugging FSDP issues）— 201

#### 内存不足（OOM）（Out of Memory (OOM)）— 201

#### 挂起或死锁（Hanging or deadlocked）— 201

#### 训练缓慢（Slow training）— 201

#### 结果不正确（Incorrect results）— 202

#### 调试工具（Debugging tools）— 202

### 将 FSDP2 与 ZeRO、DDP 比较（Comparing FSDP2 with ZeRO and DDP）— 202

#### 内存与性能（Memory and performance）— 203

#### 何时使用哪一种（When to use what）— 203

### 实用技巧（Practical tips）— 203

#### 初始化最佳实践（Initialization best practices）— 204

#### 数据加载与梯度裁剪（Data loading and gradient clipping）— 204

#### 混合精度（Mixed precision）— 204

#### 渐进式优化（Progressive Optimization）— 204

### 高级主题（Advanced topics）— 205

#### 混合分片（HSDP）（Hybrid sharding (HSDP)）— 205

#### 编译器集成（Compiler integration）— 205

#### 其他集成（Other integrations）— 205

#### 使用 SPMD 进行 FSDP，以支持 TPU/XLA（FSDP via SPMD for TPU/XLA）— 205

<!-- PDF page 20 -->
<!-- 原书目录页码：xix -->

### 总结（Summary）— 207

### 代码总结（Code Summary）— 208

### 有用链接（Useful links）— 208

### 注释与参考文献（Notes and references）— 209

### 练习（Exercises）— 210

#### 实现手动参数分片（Implement manual parameter sharding）— 210

#### 比较 FSDP 分片策略（Compare FSDP sharding strategies）— 211

#### 实现自定义 FSDP 封装策略（Implement custom FSDP wrapping policy）— 212

#### 使用 FSDP 实现混合精度（Implement mixed precision with FSDP）— 213

#### 实现 FSDP 检查点（Implement FSDP checkpointing）— 214

#### 预期学习成果（Expected learning outcomes）— 215

## 第 5 章：使用 DeepSpeed 与 Megatron 超越状态分片（Chapter 5: Beyond State Sharding with DeepSpeed and Megatron）— 217

### 超越状态分片（Beyond state sharding）— 217

### ZeRO 阶段 1：优化器状态分区（ZeRO stage 1: optimizer state partitioning）— 218

### ZeRO 阶段 2：优化器状态与梯度分区（ZeRO stage 2: optimizer state and gradient partitioning）— 220

### ZeRO 阶段 3：完整分片（类似 FSDP）（ZeRO stage 3: full sharding (like FSDP)）— 221

### ZeRO-Offload：扩展 CPU 内存（ZeRO-Offload: CPU memory extension）— 222

### ZeRO-Infinity：为超大模型卸载到 NVMe（ZeRO-Infinity: NVMe offload for massive models）— 223

### ZeRO++：通信优化的 ZeRO（ZeRO++: Communication-Optimized ZeRO）— 226

### Megatron：作为第二轴的计算并行（Megatron: computation parallelism as a second axis）— 228

#### 状态分片与计算分片（State sharding vs. computation sharding）— 228

#### 张量并行：分片层（Tensor Parallelism: sharding the layer）— 229

#### 流水线并行：分片深度（Pipeline Parallelism: sharding the depth）— 231

#### 序列并行与上下文并行：长上下文（Sequence parallelism and context parallelism: long contexts）— 233

#### DeepSpeed-Ulysses：ring attention 的替代方案（DeepSpeed-Ulysses: an alternative to ring attention）— 236

#### 专家并行：扩展 MoE 模型（Expert Parallelism: scaling MoE models）— 238

#### FSDP2 为何不能取代 Megatron（Why FSDP2 cannot replace Megatron）— 240

#### 混合并行：结合状态与计算分片（Hybrid Parallelism: combining state and computation sharding）— 241

#### Megatron core：面向生产的库（Megatron core: Production-Ready library）— 242

#### Megatron-FSDP：优化的状态分片（Megatron-FSDP: optimized state sharding）— 242

#### 分布式优化器：内存高效的优化（Distributed optimizer: Memory-Efficient optimization）— 243

<!-- PDF page 21 -->
<!-- 原书目录页码：xx -->

#### FP8 训练：下一代精度（FP8 training: Next-Generation precision）— 244

#### 何时需要 Megatron？（When do you need Megatron?）— 245

#### 现实世界的训练配置（Real-World training configurations）— 245

#### 使用 Megatron 的完整训练示例（Complete training example with Megatron）— 248

### 实践中的混合并行（Hybrid Parallelism in practice）— 249

#### 双轴视角（The Two-Axis view）— 249

#### 构建混合配置（Building a hybrid configuration）— 250

#### 为什么这样可行（Why this works）— 250

#### 选择配置（Choosing your configuration）— 250

#### 运维现实（Operational realities）— 251

#### 性能优化最佳实践（Performance optimization best practices）— 251

#### 配置模式（Configuration patterns）— 252

### 选择正确的策略（Choosing the right strategy）— 252

#### 决策框架（A decision framework）— 253

#### 理解权衡（Understanding the Trade-Offs）— 254

#### 具体内存示例（Concrete memory example）— 254

### 总结（Summary）— 254

### 代码总结（Code summary）— 255

### 有用链接（Useful links）— 256

### 参考文献（References）— 257

### 练习（Exercises）— 258

#### 比较 ZeRO 各阶段（Compare ZeRO stages）— 258

#### 实现 CPU 卸载（Implement CPU offloading）— 259

#### 实现张量并行（Implement Tensor Parallelism）— 261

#### 实现流水线并行（Implement Pipeline Parallelism）— 262

#### 配置混合并行（Configure Hybrid Parallelism）— 263

#### 预期学习成果（Expected learning outcomes）— 264

## 第 6 章：分布式推理与 vLLM（Chapter 6: Distributed Inference and vLLM）— 267

### 从训练到推理（From training to inference）— 267

### vLLM 简介（Introduction to vLLM）— 268

#### 前置要求（Prerequisites）— 268

<!-- PDF page 22 -->

<!-- 目录续页：承接 PDF 第21页第6章“vLLM 简介”；“安装”与上一页的“前置要求”同级。以下页码均为原书页码。 -->

#### 安装 • 268

##### Docker 环境配置 • 268

##### 通过包管理器（uv、conda、pip）安装并运行 • 272

##### 从本地源码编译、安装并运行 • 274

##### 离线推理 • 274

##### 在线推理 • 275

### KV 缓存 • 276

#### 仅解码器（Decoder-Only）Transformer 架构 • 277

#### 文本生成过程：预填充（prefill）与解码（decode） • 279

#### 解码阶段及其低效之处 • 281

#### KV 缓存解决方案 • 283

### PagedAttention：解决 KV 缓存碎片化 • 286

#### KV 缓存碎片化问题 • 287

#### PagedAttention 的工作原理 • 288

#### 消除填充带来的 FLOPs • 289

#### 与分布式推理的联系 • 291

### 动机：“内存不足”问题 • 291

### vLLM 架构概述 • 292

### vLLM 并行策略概述 • 293

### 张量并行（TP） • 294

#### 线性代数基础 • 294

#### 张量并行的优势 • 294

#### 何时使用张量并行 • 295

### 用于扩展吞吐量的数据并行（DP） • 295

#### 将数据并行与其他策略结合 • 296

#### 部署模式 • 296

#### 优势与权衡 • 297

### 流水线并行（PP） • 298

#### 流水线气泡问题 • 298

#### 用分块预填充让流水线运行更顺畅 • 299

### 专家并行（EP）：用于 MoE 模型的行为修饰标志 • 299

#### 理解 MoE 架构 • 300

目录 · xxi

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_328 → PDF 305; h3_329 → PDF 305; h3_330 → PDF 309; h3_331 → PDF 311; h3_332 → PDF 311; h3_333 → PDF 312; h1_334 → PDF 313; h2_335 → PDF 314; h2_336 → PDF 316; h2_337 → PDF 318; h2_338 → PDF 320; h1_339 → PDF 323; h2_340 → PDF 324; h2_341 → PDF 325; h2_342 → PDF 326; h2_343 → PDF 328; h1_344 → PDF 328; h1_345 → PDF 329; h1_346 → PDF 330; h1_347 → PDF 331; h2_348 → PDF 331; h2_349 → PDF 331; h2_350 → PDF 332; h1_351 → PDF 332; h2_352 → PDF 333; h2_353 → PDF 333; h2_354 → PDF 334; h1_355 → PDF 335; h2_356 → PDF 335; h2_357 → PDF 336; h1_358 → PDF 336; h2_359 → PDF 337 -->

<!-- PDF page 23 -->

##### 解码器层结构 • 301

##### 专家结构 • 302

##### 路由机制 • 302

#### 专家并行如何改变行为 • 303

### 组合并行策略 • 304

#### TP + PP：标准多节点配置 • 304

#### 专家并行的组合方式 • 305

#### TP + DP：从两个方向扩展 • 305

#### EP 的启用约束 • 306

### 动手实践示例 • 306

#### 使用张量并行的基本 vLLM 配置 • 306

#### 使用 TP 和 PP 的多节点配置 • 306

#### 自定义分块预填充配置 • 307

#### 使用 Nsight Systems 进行性能分析 • 308

#### 最佳实践 • 308

### 小结 • 308

### 代码汇总 • 309

### 实用链接 • 310

### 参考文献 • 311

### 练习 • 311

#### 实现 KV 缓存管理 • 311

#### 实现连续批处理 • 312

#### 对 vLLM 吞吐量进行基准测试 • 313

#### 实现推测解码 • 315

#### 部署提供 OpenAI 兼容 API 的 vLLM • 316

#### 预期学习成果 • 318

### 订阅 Deep Engineering • 318

## 第7章：使用 SGLang 进行跨请求优化 • 319

### 分布式推理的另一种理念 • 319

#### 先决条件 • 320

#### 安装 • 320

目录 · xxii

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h3_360 → PDF 338; h3_361 → PDF 339; h3_362 → PDF 339; h2_363 → PDF 340; h1_364 → PDF 341; h2_365 → PDF 341; h2_366 → PDF 342; h2_367 → PDF 342; h2_368 → PDF 343; h1_369 → PDF 343; h2_370 → PDF 343; h2_371 → PDF 343; h2_372 → PDF 344; h2_373 → PDF 345; h2_374 → PDF 345; h1_375 → PDF 345; h1_376 → PDF 346; h1_377 → PDF 347; h1_378 → PDF 348; h1_379 → PDF 348; h2_380 → PDF 348; h2_381 → PDF 349; h2_382 → PDF 350; h2_383 → PDF 352; h2_384 → PDF 353; h2_385 → PDF 355; h1_386 → PDF 355; h1_387 → PDF 356; h1_389 → PDF 356; h2_390 → PDF 357; h2_391 → PDF 357 -->

<!-- PDF page 24 -->

##### Docker 环境配置 • 320

### SGLang 架构概述 • 324

### SGLang 核心原理 • 326

#### RadixAttention：前缀缓存复用 • 326

#### 使用 XGrammar 进行结构化输出解码 • 329

#### 算子融合 • 331

#### 零开销调度器 • 331

### 基于路由器的分布式架构 • 332

#### SGLang 模型网关架构 • 333

#### 基于路由器的架构适用于哪些场景 • 333

### 预填充与解码分离（Prefill/Decode disaggregation） • 334

#### PD 分离架构 • 335

#### 传输引擎 • 336

#### PD 分离配置 • 336

### 分布式推理架构与并行策略 • 337

#### 张量并行：权重分片 • 338

#### 流水线并行：按层分片 • 339

#### 数据并行：请求级复制 • 339

#### 混合并行：组合多种策略 • 341

#### 通信模式 • 341

### SGLang 多节点部署 • 342

#### 使用张量并行的多节点部署 • 342

#### 基于路由器的多节点部署 • 343

#### 路由策略与负载均衡 • 344

#### 会话亲和性与缓存局部性 • 345

#### 容错 • 345

### MoE 模型的专家 • 346

### 推测解码 • 347

### 数据并行注意力 • 348

### 生产部署模式 • 348

### 动手实践示例 • 349

#### 基本多节点部署 • 349

目录 · xxiii

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h3_392 → PDF 357; h1_393 → PDF 361; h1_394 → PDF 363; h2_395 → PDF 363; h2_396 → PDF 366; h2_397 → PDF 368; h2_398 → PDF 368; h1_399 → PDF 369; h2_400 → PDF 370; h2_401 → PDF 370; h1_402 → PDF 371; h2_403 → PDF 372; h2_404 → PDF 373; h2_405 → PDF 373; h1_406 → PDF 374; h2_407 → PDF 375; h2_408 → PDF 376; h2_409 → PDF 376; h2_410 → PDF 378; h2_411 → PDF 378; h1_412 → PDF 379; h2_413 → PDF 379; h2_414 → PDF 380; h2_415 → PDF 381; h2_416 → PDF 382; h2_417 → PDF 382; h1_418 → PDF 383; h1_419 → PDF 384; h1_420 → PDF 385; h1_421 → PDF 385; h1_422 → PDF 386; h2_423 → PDF 386 -->

<!-- PDF page 25 -->

#### 使用 Mooncake 进行 PD 分离 • 350

#### 测试会话亲和性 • 351

#### 使用 EP+TP 的 MoE 模型 • 352

### 小结 • 353

### 代码汇总 • 354

### 实用链接 • 355

### 参考文献 • 356

### 练习 • 356

#### 实现 RadixAttention 缓存 • 356

#### 对前缀缓存进行基准测试 • 357

#### 实现受约束解码 • 359

#### 实现有状态的多轮对话 • 360

#### 使用 fork 实现并行生成 • 361

#### 预期学习成果 • 363

## 第8章：使用 SLURM 运行分布式训练 • 365

### 面向 HPC 和 AI 训练的集群简介 • 365

#### 为什么使用 SLURM 进行 AI 训练？ • 366

#### SLURM 架构简述 • 367

### 为多 GPU 训练配置 SLURM • 368

#### 模拟多节点集群 • 369

#### 快速配置与验证 • 370

### 提交分布式训练作业 • 371

### 使用 srun 交互式执行 • 371

#### 使用 sbatch 提交批处理作业 • 372

#### 理解 SLURM 环境变量 • 373

### 使用 SLURM 启动分布式训练框架 • 376

#### 在 SLURM 中使用 DDP • 377

#### 在 SLURM 中使用 FSDP {#sec:slurm-fsdp-example} • 379

#### 在 SLURM 中使用 DeepSpeed • 380

#### 在 SLURM 中使用 Megatron-LM • 383

### 用于训练的 SLURM 高级功能 • 387

目录 · xxiv

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_424 → PDF 387; h2_425 → PDF 388; h2_426 → PDF 389; h1_427 → PDF 390; h1_428 → PDF 391; h1_429 → PDF 392; h1_430 → PDF 393; h1_431 → PDF 393; h2_432 → PDF 393; h2_433 → PDF 394; h2_434 → PDF 396; h2_435 → PDF 397; h2_436 → PDF 398; h2_437 → PDF 400; h1_439 → PDF 402; h1_441 → PDF 402; h2_442 → PDF 403; h2_443 → PDF 404; h1_444 → PDF 405; h2_445 → PDF 406; h2_446 → PDF 407; h1_447 → PDF 408; h1_448 → PDF 408; h2_449 → PDF 409; h2_450 → PDF 410; h1_451 → PDF 413; h2_452 → PDF 414; h2_453 → PDF 416; h2_454 → PDF 417; h2_455 → PDF 420; h1_456 → PDF 424 -->

<!-- PDF page 26 -->

#### 用于超参数调优的作业数组 • 387

#### 使用 salloc 运行交互式作业 • 388

#### 作业依赖关系 • 388

#### 检查点保存与作业恢复 • 389

### 监控与调试 • 389

#### 作业监控 • 390

#### 日志记录与输出 • 391

#### 分布式训练性能分析 • 392

### 最佳实践 • 393

#### 资源分配 • 393

#### 检查点策略 • 393

#### 故障处理 • 394

### 常见问题排查 • 394

#### 节点不可用 • 394

#### GPU 分配问题 • 395

#### 通信错误 • 395

#### 作业挂起 • 395

### 代码汇总 • 396

### 实用链接 • 396

### 参考文献 • 397

### 练习 • 398

#### 编写基本 SLURM 作业脚本 • 398

#### 使用 SLURM 实现自动保存检查点 • 398

#### 配置多节点 NCCL 通信 • 400

#### 使用作业数组实现超参数搜索 • 402

#### 监控 SLURM 作业并进行性能分析 • 404

#### 预期学习成果 • 406

## 第9章：生产环境 LLM 服务栈 • 407

### 生产环境 LLM 服务系统剖析 • 407

### 请求路由与流量管理 • 411

#### 路由策略 • 412

目录 · xxv

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_457 → PDF 424; h2_458 → PDF 425; h2_459 → PDF 425; h2_460 → PDF 426; h1_461 → PDF 426; h2_462 → PDF 427; h2_463 → PDF 428; h2_464 → PDF 429; h1_465 → PDF 430; h2_466 → PDF 430; h2_467 → PDF 430; h2_468 → PDF 431; h1_469 → PDF 431; h2_470 → PDF 431; h2_471 → PDF 432; h2_472 → PDF 432; h2_473 → PDF 432; h1_474 → PDF 433; h1_475 → PDF 433; h1_476 → PDF 434; h1_477 → PDF 435; h2_478 → PDF 435; h2_479 → PDF 435; h2_480 → PDF 437; h2_481 → PDF 439; h2_482 → PDF 441; h2_483 → PDF 443; h1_484 → PDF 444; h1_486 → PDF 444; h1_487 → PDF 448; h2_488 → PDF 449 -->

<!-- PDF page 27 -->

#### 负载均衡 • 412

#### 金丝雀部署与 A/B 测试 • 413

### 运维：可观测性、可靠性与成本 • 414

#### 可观测性 • 415

#### 可靠性与容错 • 415

#### 成本优化 • 416

### 在 Kubernetes 上部署 LLM 服务 • 416

#### 使用 k3d 进行本地开发 • 419

#### 在 k3d 上部署 vLLM • 421

#### 清理 • 424

#### 多模型与多引擎服务 • 424

##### 多模型路由 • 424

##### 多引擎路由 • 427

### 使用 llm-d 进行 Kubernetes 部署 • 430

#### 什么是 llm-d？ • 431

#### 主要特性 • 431

#### 部署架构 • 433

#### llm-d 入门 • 434

#### 成熟部署路径（Well-Lit paths） • 435

#### 监控与可观测性 • 436

#### 选择适合的路径 • 436

#### 多模型服务 • 436

#### 比较 k3d 与 llm-d 方案 • 440

### 小结 • 441

### 代码汇总 • 441

### 实用链接 • 442

### 参考文献 • 442

### 练习 • 443

#### 构建支持模型路由的 API 网关 • 443

#### 实现限流中间件 • 444

#### 实现支持自动回滚的金丝雀部署 • 446

#### 使用 OpenTelemetry 添加分布式追踪 • 447

目录 · xxvi

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_489 → PDF 449; h2_490 → PDF 450; h1_491 → PDF 451; h2_492 → PDF 452; h2_493 → PDF 452; h2_494 → PDF 453; h1_495 → PDF 453; h2_496 → PDF 456; h2_497 → PDF 458; h2_498 → PDF 461; h2_499 → PDF 461; h3_500 → PDF 461; h3_501 → PDF 464; h1_502 → PDF 467; h2_503 → PDF 468; h2_504 → PDF 468; h2_505 → PDF 470; h2_506 → PDF 471; h2_507 → PDF 472; h2_508 → PDF 473; h2_509 → PDF 473; h2_510 → PDF 473; h2_511 → PDF 477; h1_512 → PDF 478; h1_513 → PDF 478; h1_514 → PDF 479; h1_515 → PDF 479; h1_516 → PDF 480; h2_517 → PDF 480; h2_518 → PDF 481; h2_519 → PDF 483; h2_520 → PDF 484 -->

<!-- PDF page 28 -->

#### 在 k3d 上部署多模型服务 • 449

#### 预期学习成果 • 450

## 第10章：分布式基准测试与性能优化 • 451

### 分布式系统中的性能差距 • 451

### 为什么基准测试很重要 • 452

### 基准测试基础 • 453

#### 理解延迟百分位数 • 453

#### 效率指标 • 453

#### 基准测试方法 • 454

### 训练基准测试 • 454

#### 关键训练指标 • 455

#### PyTorch profiler • 456

#### NVIDIA Nsight Systems • 456

#### 自定义训练基准测试 • 457

#### 测量扩展效率 • 458

#### 验证分布式训练的准确性 • 458

#### 网络与通信性能分析 • 459

#### 扩展瓶颈分析 • 460

### 推理基准测试 • 461

#### 关键推理指标 • 461

#### 基准测试工具：genai-bench • 464

#### 自定义推理基准测试 • 465

#### 冷启动与预热后的性能 • 465

#### 推理与多步骤模型 • 466

#### 验证推理准确性 • 466

### 小结 • 467

### 代码汇总 • 468

### 实用链接 • 468

### 参考文献 • 469

### 练习 • 469

目录 · xxvii

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_521 → PDF 486; h2_522 → PDF 487; h1_524 → PDF 488; h1_526 → PDF 488; h1_527 → PDF 489; h1_528 → PDF 490; h2_529 → PDF 490; h2_530 → PDF 490; h2_531 → PDF 491; h1_532 → PDF 491; h2_533 → PDF 492; h2_534 → PDF 493; h2_535 → PDF 493; h2_536 → PDF 494; h2_537 → PDF 495; h2_538 → PDF 495; h2_539 → PDF 496; h2_540 → PDF 497; h1_541 → PDF 498; h2_542 → PDF 498; h2_543 → PDF 501; h2_544 → PDF 502; h2_545 → PDF 502; h2_546 → PDF 503; h2_547 → PDF 503; h1_548 → PDF 504; h1_549 → PDF 505; h1_550 → PDF 505; h1_551 → PDF 506; h1_552 → PDF 506 -->

<!-- PDF page 29 -->

#### 选择题 • 469

#### 简答题 • 471

#### 参考答案 • 471

#### 预期学习成果 • 472

## 第11章：不断演进的分布式 AI 格局 • 473

### 分布式 AI 的演进 • 473

#### 当前所处的阶段 • 473

#### 新的瓶颈 • 474

#### 新兴趋势概览 • 474

### 混合专家：占主导地位的架构 • 475

### 边缘—云连续体 • 475

#### 为什么边缘 AI 如今如此重要 • 476

#### 实用的端侧模型 • 476

#### 边缘—云协同 • 477

### 大规模并行 • 478

#### 通信革命 • 478

#### 分层并行 • 478

#### 面向长上下文的序列并行 • 479

#### 环形注意力（Ring attention） • 479

### 出现问题时：容错 • 479

#### 检查点的挑战 • 480

#### 检测与处理故障 • 480

#### 弹性训练 • 480

### 超越文本：多模态分布式训练 • 481

#### 跨模态挑战 • 481

#### 处理多种模态 • 482

### 联邦学习：另一种范式 • 482

#### 联邦学习范式 • 482

#### 联邦学习适用的领域 • 483

#### 异构性带来的挑战 • 484

#### 现代联邦学习技术 • 484

目录 · xxviii

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_553 → PDF 506; h2_554 → PDF 508; h2_555 → PDF 508; h2_556 → PDF 509; h1_557 → PDF 510; h1_559 → PDF 510; h2_560 → PDF 510; h2_561 → PDF 511; h2_562 → PDF 511; h1_563 → PDF 512; h1_564 → PDF 512; h2_565 → PDF 513; h2_566 → PDF 513; h2_567 → PDF 514; h1_568 → PDF 515; h2_569 → PDF 515; h2_570 → PDF 515; h2_571 → PDF 516; h2_572 → PDF 516; h1_573 → PDF 516; h2_574 → PDF 517; h2_575 → PDF 517; h2_576 → PDF 517; h1_577 → PDF 518; h2_578 → PDF 518; h2_579 → PDF 519; h1_580 → PDF 519; h2_581 → PDF 519; h2_582 → PDF 520; h2_583 → PDF 521; h2_584 → PDF 521 -->

<!-- PDF page 30 -->

#### 面向 LLM 的联邦学习 • 485

#### Flower 框架 • 485

#### 何时考虑联邦学习 • 486

### 智能体 AI（Agentic AI）：下一个前沿 • 486

#### 为什么智能体需要分布式系统 • 486

#### 多智能体模式 • 487

#### 分布式工具执行 • 487

#### 推理智能体 • 488

### 规模经济 • 488

#### 工作负载分配 • 489

#### 资源管理 • 489

#### 多租户 GPU 共享 • 489

#### 梯度压缩 • 490

### 为未来做好准备 • 490

#### 需要培养的技能 • 490

#### 跟进最新进展 • 491

### 小结 • 491

### 代码汇总 • 492

### 实用链接 • 493

### 参考文献 • 495

### 练习 • 496

#### 选择题 • 496

#### 简答题 • 496

#### 动手练习 • 497

##### 实现基本 MoE 路由 • 497

## 第12章：解锁你的专属权益 • 499

### 三个简单步骤，解锁本书免费权益 • 500

### 附录 • 502

### OpenAI 兼容 API 端点 • 502

目录 · xxix

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h2_585 → PDF 522; h2_586 → PDF 522; h2_587 → PDF 523; h1_588 → PDF 523; h2_589 → PDF 523; h2_590 → PDF 524; h2_591 → PDF 524; h2_592 → PDF 525; h1_593 → PDF 525; h2_594 → PDF 526; h2_595 → PDF 526; h2_596 → PDF 526; h2_597 → PDF 527; h1_598 → PDF 527; h2_599 → PDF 527; h2_600 → PDF 528; h1_601 → PDF 528; h1_602 → PDF 529; h1_603 → PDF 530; h1_604 → PDF 532; h1_605 → PDF 533; h2_606 → PDF 533; h2_607 → PDF 533; h2_608 → PDF 534; h3_609 → PDF 534; h1_611 → PDF 536; h1_613 → PDF 537; h1_618 → PDF 539; h1_619 → PDF 539 -->

<!-- PDF page 31 -->

## 你可能感兴趣的其他图书 • 506

### 订阅 Deep Engineering • 510

## 索引 • 511

目录 · xxx

<!-- 原PDF内部链接目标（源顺序，去除重复点击区域；目标页为PDF物理页）：h1_622 → PDF 543; h1_625 → PDF 547; index → PDF 548 -->

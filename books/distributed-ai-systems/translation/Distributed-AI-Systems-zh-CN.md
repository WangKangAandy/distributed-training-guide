# Distributed AI Systems：中文译本

> 各章依据用户提供的英文 PDF 翻译，保留专业名称、原始代码和原图。译注与原文分开。各章已进行独立内容复核；代码未在 GPU 集群实际运行。

> 本汇总文件中的原书目录与索引页码沿用英文原书页码；不是未来中文 PDF 页码。

## 章节导航

- [分布式 AI 系统](#frontmatter)
- [前言](#preface)
- [第1章 现代分布式 AI 导论](#chapter-01)
- [第2章 GPU硬件、网络与并行策略](#chapter-02)
- [第 3 章 使用 PyTorch DDP 进行分布式训练](#chapter-03)
- [第 4 章 使用全分片数据并行（FSDP）扩展训练规模](#chapter-04)
- [第 5 章 使用 DeepSpeed 与 Megatron：超越状态分片](#chapter-05)
- [第6章 分布式推理与 vLLM](#chapter-06)
- [第 7 章 使用 SGLang 进行跨请求优化](#chapter-07)
- [第 8 章 使用 SLURM 运行分布式训练](#chapter-08)
- [第 9 章：生产环境 LLM 服务栈](#chapter-09)
- [第 10 章 分布式基准测试与性能优化](#chapter-10)
- [第 11 章 分布式 AI 不断演进的格局](#chapter-11)
- [第 12 章 解锁你的专属权益](#chapter-12)
- [附录](#appendix)
- [书后资料](#backmatter)

<a id="frontmatter"></a>

<!-- PDF page 1 -->

# 分布式 AI 系统

## 面向生产级 AI 的可扩展训练、推理与服务系统构建实用指南

![原书封面：分布式 AI 系统](assets/original/page-001-image-01.png)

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

![扉页上的 Packt 出版社标志](assets/original/page-002-image-01.png)

<!-- PDF page 3 -->

<!-- 原书此页为空白页，已对照源 PDF 渲染图确认。 -->

<!-- PDF page 4 -->

![书法题字：分布式 AI 系统](assets/original/page-004-image-01.png)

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


<a id="preface"></a>

<!-- PDF page 32 -->

# 前言

大型 AI 模型如今已达到数十亿甚至数万亿参数。训练并为这些模型提供服务，已不再是单张 GPU 的任务，而是一个分布式系统问题。你往往需要在同一周内同时考虑 GPU 内存、高速互连、集合通信、作业调度器、推理批处理和生产环境可观测性。很多资料能把其中某一层讲清楚：这里介绍训练框架，那里介绍推理引擎，另一处则提供 Kubernetes 指南。一直缺少的是一条贯穿分布式训练、推理和生产服务的完整路径，并配有能在你自己的硬件上执行的代码。

本书提供的就是这条路径。通过完整的动手代码示例，它带你从零构建分布式 AI 系统，涵盖分布式训练、推理和生产服务。目标不是记住 API，而是建立直觉：为什么梯度同步会挂起，什么时候 FSDP 优于 DDP，PagedAttention 如何改变服务的成本效益，以及调优前应该进行哪些性能分析。如果按章节完成示例，你将能够把工作负载从单张 GPU 扩展到多节点集群，并部署速度更快、更节省内存、更易于运维的推理系统。框架会不断演进，而本书介绍的系统模式会长期适用。

## 本书面向哪些读者

本书面向需要大规模训练或服务大型 AI 模型的 ML 工程师、AI 研究人员和 DevOps 工程师。平台工程师、HPC 集群管理员和云架构师也可以通过本书提升技能。开始学习前，需要具备 Python 和 PyTorch 基础知识。了解分布式系统、集群调度器或容器编排会有帮助，但不是必需条件；本书会从资源估算、数据准备和硬件基础开始，循序渐进地介绍这些概念。

## 本书涵盖哪些内容

[第 1 章《现代分布式 AI 简介》](#chapter-01)介绍资源估算、数据准备，以及你的第一个 PyTorch 分布式训练示例。

[第 2 章《GPU 硬件、网络与并行策略》](#chapter-02)介绍 GPU 架构、高速互连，以及本书后续章节使用的并行策略。

<!-- PDF page 33 -->

[第 3 章《使用 PyTorch DDP 进行分布式训练》](#chapter-03)介绍单节点和多节点集群上的数据并行，包括调试和性能调优。

[第 4 章《使用 Fully Sharded Data Parallel（FSDP）进行扩展》](#chapter-04)介绍参数分片、混合分片和检查点，以实现节省内存的训练。

[第 5 章《超越状态分片：DeepSpeed 与 Megatron》](#chapter-05)介绍 DeepSpeed ZeRO 优化、Megatron 风格的张量并行、流水线并行和专家并行，以及何时选择各个框架。

[第 6 章《分布式推理与 vLLM》](#chapter-06)介绍推理基础、PagedAttention、连续批处理，以及服务中的张量并行和专家并行。

[第 7 章《使用 SGLang 进行跨请求优化》](#chapter-07)探讨结构化生成、RadixAttention，以及基于路由器的服务优化。

[第 8 章《使用 SLURM 运行分布式训练》](#chapter-08)展示如何在 HPC 集群上启动和管理多节点训练作业。

[第 9 章《生产环境 LLM 服务栈》](#chapter-09)利用 Kubernetes、GPU 调度、路由和可观测性构建完整的服务栈。

[第 10 章《分布式基准测试与性能优化》](#chapter-10)介绍基准测试方法、性能分析工具和系统化性能调优。

[第 11 章《分布式 AI 的演进》](#chapter-11)概览 MoE 架构、边缘与云协同以及未来方向等新趋势。

## 如何充分利用本书

运行大多数示例需要一台至少配有一张 NVIDIA GPU 的机器；后续分布式训练和推理章节会使用多 GPU 和多节点配置。全书主要使用 Linux 环境，所有代码示例均使用 Python 和 PyTorch。熟悉命令行、虚拟环境和基本深度学习概念（模型、优化器、损失函数）将帮助你更快上手。

我们建议克隆示例代码仓库，并按顺序完成各章练习。前面章节建立的硬件和并行概念，是后续章节的基础。如果无法使用本地 GPU，可以用提供多张 GPU 的云端 Notebook（例如 Kaggle）完成部分练习，具体说明见[第 1 章](#chapter-01)。对于集群相关章节，理想条件是具备 SLURM 环境或带 GPU 节点的本地 Kubernetes 集群，但理解启动模式和配置并不严格要求具备这些环境。

<!-- PDF page 34 -->

## 下载示例代码文件

你可以从 GitHub 下载本书的示例代码文件：<https://github.com/PacktPublishing/Distributed-AI-Systems>。如果出版后代码有所更新，可以在 GitHub 上找到最新版本。也可以访问 Packt 网站，在搜索框中输入书名，进入本书产品页面并查看 **Support** 部分，以下载代码文件。

我们丰富的图书和视频目录中的其他代码包也可从 <https://github.com/PacktPublishing/> 获取，欢迎查看。

## 下载彩色图片

我们还提供了一份 PDF，其中包含本书截图和示意图的彩色图片。下载地址：<https://packt.link/gbp/9781807301712>。

## 本书采用的排版约定

全书采用以下文本约定。

`CodeInText`：表示正文中的代码词、数据库表名、文件夹名、文件名、文件扩展名、路径名、示例 URL、用户输入和 Twitter 用户名。例如：将下载的 `WebStorm-10*.dmg` 磁盘映像文件挂载为系统中的另一块磁盘。

代码块采用如下形式：

```python
import json
from sglang import Engine

llm = Engine(model_path="Qwen/Qwen2.5-0.5B-Instruct")
schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
    "required": ["name", "age"],
}
```

所有命令行输入或输出采用如下形式：

```bash
docker pull lmsysorg/sglang:latest-runtime
```

**粗体**：表示新术语、重要词语或重要信息。例如，菜单或对话框中的文字会以这种形式出现在正文中。例句：`wordByWord()` 函数*使用正则表达式分隔*输入文件每一行中的单词。

<!-- PDF page 35 -->

> **注意**：警告或重要说明会以这种形式呈现。

## 联系我们

我们始终欢迎读者反馈。

**一般反馈**：如果你对本书任何方面有疑问，或希望提供一般性反馈，请发送邮件至 `customercare@packt.com`，并在主题中注明书名。

**勘误**：尽管我们已尽力确保内容准确，错误仍难免发生。如果发现本书有错误，欢迎告诉我们。请访问 <http://www.packt.com/submit-errata>，点击 **Submit Errata** 并填写表单。

**盗版**：如果你在互联网上发现我们的作品以任何形式被非法复制，欢迎提供所在地址或网站名称。请通过 `copyright@packt.com` 联系我们，并附上相关材料的链接。

**如果你有兴趣成为作者**：如果你精通某个主题，并有兴趣撰写或参与编写图书，请访问……

> **译注**：原 PDF 此句以“please visit .”结束，未提供网址；译文保留这一缺项，不自行补写目标地址。

<!-- PDF page 36 -->

## 随书免费权益

本书附带辅助学习的免费权益。现在即可激活并访问，操作说明见下方“如何解锁”。

以下简要介绍购买后可立即解锁的内容：

![原书随书权益图](assets/original/page-036-image-01.png)

图中文字对照：

| 权益 | 说明 |
| --- | --- |
| 无 DRM 的 PDF 版本（DRM-Free PDF Version） | 下载本书不受 DRM 限制的 PDF 和 ePub 副本。 |
| Packt Library 的 7 天访问权限（7-Day Packt Library Access） | 7 天内不限量访问 8,000 多本图书和视频，无须信用卡。仅适用于首次试用 Packt+ 的用户。 |
| 新一代阅读器访问权限（Next-Gen Reader Access） | 在 Packt Reader 上阅读本书，支持进度同步、深色模式和笔记功能。 |

### 如何解锁

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按页面步骤操作。

<!-- PDF page 37 -->

![原书权益解锁二维码](assets/original/page-037-image-01.png)

![立即解锁（UNLOCK NOW）](assets/original/page-037-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

## 分享你的看法

读完《Distributed AI Systems》后，我们希望听到你的看法！扫描下方二维码，直接进入本书的 Amazon 评论页面并分享反馈。

![原书 Amazon 评价页面二维码](assets/original/page-037-image-03.png)

<https://packt.link/r/1807301710>

你的评论对我们和技术社区都很重要，有助于我们确保提供优质内容。


<a id="chapter-01"></a>

<!-- PDF page 38 -->
# 第1章 现代分布式 AI 导论

从单块 GPU 到分布式集群，构建可扩展的 AI 系统

> 分布式系统就是这样一种系统：一台你甚至不知道其存在的计算机发生故障，便可能让你自己的计算机无法使用。
>
> ——Leslie Lamport，1987 年

## 概述

现代 AI 模型的规模已经超出了单块 GPU 的承载能力。大型语言模型的参数量如今从数十亿到超过一万亿不等。在单块 GPU 上训练具有数百亿参数的模型，即使显存能够容纳，也需要数月时间。要大规模提供这些模型的服务，就需要分布式架构。

本章将介绍资源估算、用于在分布式训练、微调和推理之间做出选择的决策框架，以及帮助你入门的实践示例。

<!-- PDF page 39 -->
## 为什么现代 AI 需要分布式

![图1.1：模型参数量与年份](assets/original/page-039-image-01.png)

图1.1：模型参数量与年份。横轴为年份（Year），纵轴为参数量（Parameters，对数刻度）；B 表示十亿，T 表示万亿。图中保留原书的模型名称、年份和参数标注。

几年前，大多数模型还可以在单块 GPU 上训练。在 ImageNet 上训练 ResNet-50 只需要几天。如今，在单块 GPU 上训练一个 70B（700 亿）参数的语言模型，即使显存能够装得下，也需要数月。模型变大了，数据集也变大了，单 GPU 训练已不再切实可行。

如图1.1所示，近年来模型参数量呈现明显的指数增长趋势。表1.1列出了近期模型的详细情况，清楚地展示了这种规模[1]。GPT-4 的参数量超过一万亿，前沿模型还在不断突破这一规模[2]。训练它们需要数千块 GPU 协同工作[3]。即使是 Llama 2（70B 参数）这样的较小模型，仅为了装入显存也需要多块 GPU，更不用说高效训练了。

> 译注：本段、图1.1及表1.1中的模型名称、年份、参数量及估算均按原书保留，包括原书对未公开参数量模型的陈述；这些数字不代表译者已独立核实。原图与表格个别标注精度不同，也按各自原貌保留。

<!-- PDF page 40 -->
这不仅仅是训练问题：要在生产工作负载中大规模提供这些模型的服务，就需要能够处理数千个并发请求的分布式推理架构。

单机 AI 的时代已经结束；现代 AI 系统在设计上就具有分布式属性。根据 PyTorch 的分布式训练文档，分布式训练是将训练工作负载分散到多个工作节点上，这对深度学习中的大模型和计算密集型任务尤其有益。此外，行业报告指出，训练万亿参数模型需要数千万美元的基础设施投入[4]。因此，对于现代 AI 开发，分布式计算既是技术上的必需，也是一项经济上的必然要求。

| 模型 | 参数量 | 公司 | 年份 |
| --- | --- | --- | --- |
| ViT-22B | 22B | Google | 2023 |
| Grok-1 | 314B | xAI | 2023 |
| Gemini-1 | 1.6T | Google | 2023 |
| LLaMA-2 | 70B | Meta | 2023 |
| PanGu-Σ | 1.085T | Huawei | 2023 |
| DeepSeek-V1 | 6.7B | DeepSeek | 2023 |
| GPT-4V | ~1.8T | OpenAI | 2024 |
| DeepSeek-V2 | 236B | DeepSeek | 2024 |
| Qwen-Max | ~1.2T | Alibaba | 2025 |
| GPT-5 | ~2–5T | OpenAI | 2025 |
| DeepSeek-V3 | 671B | DeepSeek | 2025 |
| Gemini 3.1 Pro | ~2–3T | Google | 2026 |
| Grok 4.3 | ~3–6T | xAI | 2026 |
| Claude Opus 4.7 | ~1T+ | Anthropic | 2026 |
| GPT-5.5 | ~2–5T | OpenAI | 2026 |

<!-- PDF page 41 -->
| 模型（续） | 参数量 | 公司 | 年份 |
| --- | --- | --- | --- |
| Kimi K2.6 | 1T | Moonshot AI | 2026 |
| DeepSeek-V4-Pro | 1.6T | DeepSeek | 2026 |
| Grok V9 Medium | 1.5T | xAI | 2026 |
| Claude Mythos 5 | ~10T | Anthropic | 2026 |

表1.1：大型 AI 模型比较。

### 规模挑战

以一个 70B 参数模型为例。在全精度（FP32）下，仅模型权重就需要 280GB 内存。如今没有主流数据中心 GPU 能容纳这么多数据，即使 H200（141 GB）和 B200（192 GB）也不够（第2章将讨论 GPU 的代际发展和显存趋势）。仅仅加载模型就需要多块 GPU，更不用说训练了。

训练这些模型需要数千 GPU 小时。在单块 GPU 上进行一次训练可能需要数月。数据集同样非常庞大，达到数万亿 token。要高效地加载和预处理这些数据，需要分布式流水线。

这种不匹配十分明显：模型规模和计算需求呈指数增长，而单块 GPU 的显存容量和计算能力至多呈线性增长。

![图1.2：模型指数增长与GPU线性增长之间的不匹配](assets/original/page-041-image-01.png)

图1.2：增长速度不匹配——模型规模呈指数增长，GPU 能力呈线性增长。左图横轴为年份，纵轴为模型参数量（对数刻度），虚线表示“指数趋势”（Exponential trend）；右图横轴为年份，纵轴为 GPU 显存容量（GB），虚线表示“线性趋势”（Linear trend）。右图标注包括 V100 16GB、P100 16GB、A100-40 40GB、A100-80 80GB、H100 80GB、H200 141GB 和 B200 192GB。

> 译注：原图的部分模型标签、位置与表1.1并不完全一致，图中的星号也未在此页说明；图文均保留原书内容，不据此补造参数或年份。

<!-- PDF page 42 -->
## 估算模型资源需求

在开始训练或部署之前，你需要知道会用到多少内存和计算资源。估算错误，就会遇到内存不足错误，或者因过度配置基础设施而浪费资金。

内存占用取决于你要存储什么。对于模型权重本身，计算很直接。每个参数采用 FP32 时占 4 字节，采用 FP16/BF16 时占 2 字节，采用 Int8 时占 1 字节，采用 Int4 时占 0.5 字节。因此，一个 7B 参数模型在 FP32 下占 28GB，在 BF16（或 FP16）下占 14GB，在 Int8 下占 7GB，在 Int4 下占 3.5GB。

下面是常见精度格式的速查表：

| 格式 | 字节数 | 格式详情 | 主要用途 |
| --- | --- | --- | --- |
| FP32 | 4 | 32 位浮点数（1 位符号、8 位指数、23 位尾数） | 训练、高精度推理 |
| BF16 | 2 | 16 位 bfloat（1 位符号、8 位指数、7 位尾数） | 训练（首选）、推理 |
| FP16 | 2 | 16 位浮点数（1 位符号、5 位指数、10 位尾数） | 推理 |
| FP8 E4M3 | 1 | 8 位浮点数（1 位符号、4 位指数、3 位尾数） | 推理（激活值、权重） |
| FP8 E5M2 | 1 | 8 位浮点数（1 位符号、5 位指数、2 位尾数） | 训练（梯度存储） |
| MXFP8 | ~1 | E4M3 + 每 32 个值一组的块缩放因子 | Blackwell 训练 |
| NVFP4 | ~0.5 | E2M1 + 每 16 个值一组的块缩放因子 | Blackwell 推理 |
| Int8 | 1 | 8 位整数 | 量化推理 |
| Int4 | 0.5 | 4 位整数 | 量化推理（极限压缩） |

注意，FP8 有两种格式：E4M3 的精度更高，用于推理中的激活值和权重；E5M2 的动态范围更宽，用于存储。两者每个参数都占 1 字节，但用途不同。在 NVIDIA Blackwell 上，MXFP8 使用更精细的分块缩放，改进了 Hopper 风格的逐张量 FP8；NVFP4 则将推理（以及某些训练软件栈）的精度进一步降低到 8 位以下。

<!-- PDF page 43 -->
这两种格式都使用微缩放（microscaling），因此实际内存占用略高于每个值的标称位数。硬件背景请参见第2章，FP8 训练请参见第5章。

训练时，BF16（bfloat16）比 FP16（float16）更受青睐。BF16 与 FP32 具有相同的指数位数（8 位），但尾数缩减为 7 位，因此具有与 FP32 相同的动态范围。这使训练更稳定，不易发生上溢或下溢。FP16 的指数位数更少（5 位），可能在训练中引起数值问题。现代 GPU（A100、H100）的 Tensor Core 已针对 BF16 优化。推理时，FP16 和 BF16 都可以使用，但为与训练保持一致，仍更倾向于采用 BF16。

不过，模型权重只是开始。训练时，还需要为梯度、优化器状态和激活值留出空间。推理时，注意力机制需要 KV 缓存。KV 缓存对于 LLM 推理至关重要：它存储序列中先前 token 的键值对，让模型不必在生成每一个新 token 时重新计算整个序列的注意力。这显著加快了自回归生成速度，但也需要大量内存，而且占用会随批大小和序列长度增长。总内存需求可能是模型权重本身的数倍。

### 训练内存需求

训练需要的内存远多于推理。你需要存储模型权重、梯度（每个参数对应一个梯度）、优化器状态，以及前向传播产生的激活值。

#### 优化器状态

优化器状态的大小取决于使用哪种优化器。以随机梯度下降（Stochastic Gradient Descent，SGD）为例，模型权重按以下公式更新：

![SGD权重更新原式](assets/original/page-043-image-01.png)

其中：

- $w_t$：第 $t$ 次迭代时的模型参数。
- $w_{t+1}$：更新后的参数。
- $g_t$：第 $t$ 次迭代时损失对参数的梯度，$g_t=\nabla_w L(w_t)$。
- $\eta$：学习率，SGD 和自适应矩估计（Adaptive Moment Estimation，Adam）都会使用。

方框标出的变量是我们需要保存在内存中的量。SGD 只需要学习率 $\eta$（一个标量）就能更新参数。从公式可见，在反向传播中计算出 $g_t$，然后从 $w_t$ 中减去 $\eta g_t$。优化器状态只有 $\eta$，内存占用可以忽略。你需要存储 $w_t$（模型权重）和 $g_t$（梯度），但不需要额外的优化器张量。

Adam 的公式更复杂：

<!-- PDF page 44 -->
![Adam权重更新原式](assets/original/page-044-image-01.png)

原式将一阶矩、二阶矩更新与偏差修正合并写为：

$$
w_{t+1}=w_t-\eta\frac{\beta_1m_{t-1}+(1-\beta_1)g_t}{\sqrt{\beta_2v_{t-1}+(1-\beta_2)g_t^2}+\epsilon}\cdot\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t}.
$$

> 译注：上式按原图转写，保留了原书中 $\epsilon$ 与偏差修正因子的位置；不将其静默替换成其他 Adam 写法。

变量定义如下：

- $\beta_1$：一阶矩（均值）的衰减率。
- $\beta_2$：二阶矩（未中心化方差）的衰减率。
- $m_{t-1}$：上一步的一阶矩估计。
- $v_{t-1}$：上一步的二阶矩估计。
- $\epsilon$：用于保持数值稳定性的小常数。
- $t$：用于偏差修正的迭代索引。

Adam 需要更多状态。从公式可以看出，它维护了两个逐参数张量：$m_{t-1}$（一阶矩估计）和 $v_{t-1}$（二阶矩估计）。二者都与 $w_t$ 具有相同形状，每个参数对应一个值。因此，Adam 存储的 $m_{t-1}$ 占模型大小的 1 倍，$v_{t-1}$ 也占 1 倍，优化器状态合计为模型大小的 2 倍。

$\beta_1$ 和 $\beta_2$ 是超参数，即标量常数（通常 $\beta_1=0.9$、$\beta_2=0.999$）。它们作为配置只保存一份，而不是为每个参数分别保存。$\eta$（学习率）和 $\epsilon$ 也是如此：它们是标量，内存占用可以忽略。只有与 $w_t$ 形状相同、每个参数对应一个值的张量才需要大量内存：$w_t$、$g_t$、$m_{t-1}$ 和 $v_{t-1}$。

这就是为什么 Adam 的优化器状态需要模型大小的 2 倍内存，而 SGD 的额外开销几乎为零。AdamW（采用解耦权重衰减的 Adam）与 Adam 的内存需求相同：两者都维护 $m_{t-1}$ 和 $v_{t-1}$，合计为模型大小的 2 倍。唯一的区别在于权重衰减的应用方式：AdamW 将其直接应用于参数，而 Adam 将其加入梯度。

下面汇总了常见优化器的状态内存需求：

| 优化器 | 优化器状态 | 内存 |
| --- | --- | --- |
| SGD | 学习率 $\eta$（标量） | ~0× |
| SGD+Momentum | $v_{t-1}$（速度／动量） | 1× |
| Nesterov | $v_{t-1}$（速度／动量） | 1× |

<!-- PDF page 45 -->
| 优化器（续） | 优化器状态 | 内存 |
| --- | --- | --- |
| Adagrad | 梯度平方的累加值 | 1× |
| RMSProp | $v_{t-1}$（二阶矩） | 1× |
| Adam | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩） | 2× |
| AdamW | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩） | 2× |
| Adafactor | 行、列统计量（因子化） | ~0.5× |
| LAMB | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩） | 2× |
| Lion | $m_{t-1}$（仅一阶矩） | 1× |
| Nadam | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩） | 2× |
| AMSGrad | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩）+ $v_{\max}$ | 3× |
| SparseAdam | $m_{t-1}$（一阶矩）+ $v_{t-1}$（二阶矩，稀疏） | 2× |
| Shampoo | 每个参数的左、右预条件矩阵 | >2×（随情况变化） |
| AdaBelief | $m_{t-1}$（一阶矩）+ $s_{t-1}$（置信项） | 2× |

表中只列出了优化器状态。无论使用哪种优化器，都还需要存储模型权重（1×）和梯度（1×）。

> 译注：上述倍数保留原书的简化估算口径，不等同于任意张量形状、状态精度及实现下的严格字节数；尤其 Adafactor 的“~0.5×”、SparseAdam 和 Shampoo 的状态占用需要结合实现解释。

#### 激活输出

激活层（例如 ReLU、GELU、sigmoid）没有参数，它们只是逐元素应用的函数。但训练期间必须将其输出（激活输出，通常简称“激活值”）存储在内存中。

<!-- PDF page 46 -->
下面考虑一个简单的三层深度神经网络 SimpleDNN：

![图1.3：SimpleDNN](assets/original/page-046-image-01.png)

图1.3：SimpleDNN。图中依次显示输入 $x$、权重为 $W_1$ 的线性层、激活前的值 $z$、sigmoid 激活层、激活输出 $h$、权重为 $W_2$ 的线性层、预测值 $\hat y$，以及损失 $\mathcal L$。

数据流如下：

![数据流：x到z到h到预测值](assets/original/page-046-image-02.png)

网络依次包含 Linear → Sigmoid → Linear 各层。输入 $x$ 经过第一个线性层产生 $z$，再经过 sigmoid 激活产生 $h$，最后经过第二个线性层产生预测值 $\hat y$。对应的 PyTorch 代码如下：

~~~python
class SimpleDNN(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=1, bias=False):
        super(SimpleDNN, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim, bias=bias)  # x -> z
        self.activation = nn.Sigmoid()                            # z -> h
        self.linear2 = nn.Linear(hidden_dim, output_dim, bias=bias) # h -> y_hat

    def forward(self, x):
        z = self.linear1(x)      # z = W_1 * x
        h = self.activation(z)   # h = sigmoid(z)
        y_hat = self.linear2(h)  # y_hat = W_2 * h
        return y_hat
~~~

前向传播为：

![前向传播与平方损失原式](assets/original/page-046-image-03.png)

$$
z=W_1x,\qquad h=\sigma(z),\qquad \hat y=W_2h,\qquad L=\frac12(y-\hat y)^2.
$$

为了通过反向传播计算梯度，我们应用链式法则。

对于以下梯度：

![损失对W2的偏导](assets/original/page-046-image-04.png)

有：

![W2的梯度链式法则](assets/original/page-046-image-05.png)

$$
\frac{\partial L}{\partial W_2}=\frac{\partial L}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial W_2}=(\hat y-y)\cdot h.
$$

> 译注：原书用简化的标量记法演示链式法则。推广到一般向量／矩阵维度时，需要考虑相应的转置、外积及批维度归约；此处保留原式，不替换为另一组公式。

<!-- PDF page 47 -->
这个梯度依赖于 $h$，即 sigmoid 层的激活输出。要计算该梯度，就需要将 $h$ 保存在内存中。

对于以下梯度，链式展开更长：

![损失对W1的偏导](assets/original/page-047-image-01.png)

![W1的梯度链式展开](assets/original/page-047-image-02.png)

$$
\frac{\partial L}{\partial W_1}=\frac{\partial L}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial h}\cdot\frac{\partial h}{\partial z}\cdot\frac{\partial z}{\partial W_1}.
$$

逐项展开：

![损失对预测值的导数](assets/original/page-047-image-03.png)

此项需要 $\hat y$。

![预测值对h的导数](assets/original/page-047-image-04.png)

此项需要 $W_2$。

![h对z的导数](assets/original/page-047-image-05.png)

此项需要 $h$。

![z对W1的导数](assets/original/page-047-image-06.png)

此项需要输入 $x$。

因此：

![W1的最终梯度表达式](assets/original/page-047-image-07.png)

$$
\frac{\partial L}{\partial W_1}=(\hat y-y)\cdot W_2\cdot h(1-h)\cdot x.
$$

这个梯度同时需要 $h$（sigmoid 层的激活输出）和 $x$（输入数据）。这就是为什么在前向传播期间，必须将激活输出和输入数据保存在内存中，直到反向传播计算出相应的梯度。

一个有趣的观察是：不需要 $z$。从梯度计算中可见，需要下面这一项：

![sigmoid导数](assets/original/page-047-image-08.png)

来计算：

![损失对W1的偏导](assets/original/page-047-image-09.png)

对 sigmoid 而言，导数为 $\sigma'(z)=\sigma(z)(1-\sigma(z))=h(1-h)$。由于前向传播时已经保存了 $h$，我们可以直接利用 $h$ 计算导数，不需要原始的 $z$ 值。这是 sigmoid 和某些其他激活函数的一个性质：它们的导数可以用输出表示，因此不必存储激活前的值。

不过，并非所有激活函数都如此。一些激活函数的导数显式依赖于输入值 $z$，而不仅仅依赖输出 $h$。这意味着，不能只根据 $h$ 计算导数，而必须保存原始的 $z$ 值。

为了理解哪些激活函数需要保存激活前的值 $z$，哪些只根据激活后的值 $h$ 就能计算导数，下面考察常见激活函数的导数：

<!-- PDF page 48 -->
![常见激活函数、公式及导数原表](assets/original/page-048-image-01.png)

原表三列分别为“激活函数”（Activation）、“公式”（Formula）和“导数”（Derivative）。下面按原表逐行转写，保留原图作为公式核对依据：

| 激活函数 | 公式 | 导数 |
| --- | --- | --- |
| Sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ | $\sigma'(z)=\sigma(z)(1-\sigma(z))$ |
| Tanh（双曲正切） | $\tanh(z)=\frac{e^z-e^{-z}}{e^z+e^{-z}}=2\sigma(2\cdot z)-1$ | $\tanh'(z)=1-\tanh^2(z)=\operatorname{sech}^2(z)$ |
| ReLU | $\operatorname{ReLU}(z)=\max(0,z)$ | $z>0$ 时为 $1$；$z\leq0$ 时为 $0$ |
| Leaky ReLU | $\operatorname{LeakyReLU}(z)=\max(\alpha z,z)$ | $z>0$ 时为 $1$；$z\leq0$ 时为 $\alpha$ |
| ELU | $z>0$ 时为 $z$；$z\leq0$ 时为 $\alpha(e^z-1)$ | $z>0$ 时为 $1$；$z\leq0$ 时为 $\alpha e^z$ |
| GELU | $\operatorname{GELU}(z)=z\cdot\Phi(z)$ | $\operatorname{GELU}'(z)=\Phi(z)+z\cdot\phi(z)$ |
| Swish | $\operatorname{Swish}(z)=z\cdot\sigma(z)$ | $\operatorname{Swish}'(z)=\sigma(z)+z\cdot\sigma(z)(1-\sigma(z))$ |
| Mish | $\operatorname{Mish}(z)=z\cdot\tanh(\operatorname{Softplus}(z))=z\cdot\tanh(\ln(1+e^z))$ | $\operatorname{Mish}'(z)=\frac{e^z(4(z+1)+4e^{2z}+e^{3z}+e^z(4z+6))}{(1+e^z)^2(1+e^{2z})}$ |
| GEGLU | $\operatorname{GEGLU}(z)=z\odot\operatorname{GELU}(z)$ | $\operatorname{GEGLU}'(z)=\operatorname{GELU}(z)+z\cdot\operatorname{GELU}'(z)=\operatorname{GELU}(z)+z(\Phi(z)+z\cdot\phi(z))$ |
| ReGLU | $\operatorname{ReGLU}(z)=z\odot\operatorname{ReLU}(z)$ | $z>0$ 时为 $2z$；$z\leq0$ 时为 $0$ |
| SwiGLU | $\operatorname{SwiGLU}(z)=z\odot\operatorname{Swish}(z)=z^2\cdot\sigma(z)$ | $\operatorname{SwiGLU}'(z)=2z\cdot\sigma(z)+z^2\cdot\sigma(z)(1-\sigma(z))$ |
| Softplus | $\operatorname{Softplus}(z)=\ln(1+e^z)$ | $\operatorname{Softplus}'(z)=\sigma(z)=\frac{1}{1+e^{-z}}$ |
| Softmax | $\operatorname{Softmax}(\mathbf z)_i=\frac{e^{z_i}}{\sum_{j=1}^{n}e^{z_j}}$ | $i=j$ 时，$\nabla_z\operatorname{Softmax}(\mathbf z)_{ij}=\operatorname{Softmax}(\mathbf z)_i(1-\operatorname{Softmax}(\mathbf z)_i)$；$i\ne j$ 时为 $-\operatorname{Softmax}(\mathbf z)_i\cdot\operatorname{Softmax}(\mathbf z)_j$ |

> 译注：Mish 行的导数严格按原图转写，分母为 $(1+e^z)^2(1+e^{2z})$；该表达式疑有原书排印或推导错误，待技术审校，不应视为译者已验证的实现公式。分段函数在 $z=0$ 处的写法也按原表保留。

> **说明：激活函数表中的约定**
>
> 上表中的激活函数除 Softmax 外，都是逐元素函数，即每个输出仅依赖其对应的输入。Softmax 是向量值函数：它接受一个向量，输出总和为 1 的概率分布。Softmax 的导数是雅可比矩阵，记作 $\nabla_z$。Leaky ReLU 和 ELU 中的参数 $\alpha$ 是常数超参数，通常 Leaky ReLU 使用 $\alpha=0.01$，ELU 使用 $\alpha=1.0$。GLU（Gated Linear Unit，门控线性单元）系列（GEGLU、ReGLU、SwiGLU）属于门控激活，通过逐元素乘法 $\odot$ 合并两个分支：一个分支直接传递原值 $z$，另一个分支应用激活函数。实践中，GLU 变体通常为两个分支分别使用独立的线性投影，但此处给出的简化形式让两个分支使用同一个输入 $z$。

<!-- PDF page 49 -->
考察这些导数，可以根据它们是否能完全由输出 $h$ 表示，将激活函数分为两类：

- **导数只用输出就能表示：**Sigmoid、Tanh 和 Softplus 属于这一类。如前所示，sigmoid 的 $\sigma'(z)=h(1-h)$ 只依赖于 $h$。同样，$\tanh'(z)=1-h^2$，而 $\operatorname{Softplus}'(z)=\sigma(z)$ 也可以根据输出计算。对于这些函数，在前向传播时只需要保存 $h$。
- **导数需要输入 $z$：**ReLU、Leaky ReLU、ELU、GELU、Swish、Mish，以及 GLU 系列（GEGLU、ReGLU、SwiGLU）需要保存 $z$，因为它们的导数显式包含 $z$，或者依赖 $z$ 的符号。对于 ReLU，必须知道 $z>0$ 还是 $z\leq0$，才能计算导数。对于 GELU、Swish、Mish 和 GLU 变体，导数公式中显式包含 $z$，因而无法仅根据 $h$ 恢复 $z$。

> 译注：以上分类是原书的陈述，不能将“导数公式含有输入”直接等同于“数学上必须保存原始输入”。例如，按原表对 ReLU 的约定，输出 $h>0$ 与 $z>0$ 等价，可据此判断导数；是否保存输入、输出或掩码，还取决于实现。此处保留原文论述，并将该分类列为技术审校项。

下面详细考察 GELU 和 Swish，以说明为什么它们需要保存 $z$。GELU（Gaussian Error Linear Unit，高斯误差线性单元）的精确形式使用累积分布函数：

![GELU精确形式原式](assets/original/page-049-image-01.png)

其中，$\Phi$ 是标准正态分布的累积分布函数。其导数为：

![GELU导数原式](assets/original/page-049-image-02.png)

其中，$\phi$ 是标准正态分布的概率密度函数（PDF）。这个导数在下述项中显式包含 $z$：

![GELU导数中的z乘概率密度项](assets/original/page-049-image-03.png)

> 译注：本页首个公式原图写作 $h=z\cdot\phi(z)$（小写 $\phi$），但紧随其后的文字将其解释为累积分布函数 $\Phi$，且前页表格也写作 $z\Phi(z)$。此处保留公式原图，明确记录大小写符号不一致；导数原图为 $\frac{\partial h}{\partial z}=\Phi(z)+z\cdot\phi(z)$。

实践中，为提高计算效率，常使用 tanh 来近似 GELU。

![GELU的tanh近似原式](assets/original/page-049-image-04.png)

$$
h=0.5\cdot z\cdot\left(1+\tanh\left(\sqrt{\frac2\pi}\cdot(z+c\cdot z^3)\right)\right).
$$

其中 $c\approx0.044715$ 是常数。这个近似式的导数为：

![GELU近似导数第一行](assets/original/page-049-image-05.png)

![GELU近似导数续行](assets/original/page-049-image-06.png)

$$
\begin{aligned}
\frac{\partial h}{\partial z}
={}&0.5\left(1+\tanh\left(\sqrt{\frac2\pi}\cdot(z+c\cdot z^3)\right)\right)\\
&+0.5\cdot z\cdot\left(1-\tanh^2\left(\sqrt{\frac2\pi}\cdot(z+c\cdot z^3)\right)\right)\cdot\sqrt{\frac2\pi}\cdot(1+3c\cdot z^2).
\end{aligned}
$$

<!-- PDF page 50 -->
即使采用 tanh 近似，导数仍在多个项中显式包含 $z$，包括 $z$ 本身，以及 tanh 参数中的 $z^2$ 和 $z^3$。由于 tanh 不容易求逆，而且表达式在多个位置包含 $z$，无法仅根据 $h$ 恢复 $z$。因此，无论采用 GELU 的精确形式还是 tanh 近似，都需要保存原始的 $z$ 值，以便在反向传播时计算导数。

> 译注：本段按原文保留。“tanh 不容易求逆”并非严格的数学表述；原式中的 $z^2$ 实际出现在链式求导因子中，而非 tanh 的参数内部。这些问题不影响对原书保存激活中间值这一意图的理解，但需要在技术审校中区分。

类似地，Swish（也称为 SiLU，即 Sigmoid Linear Unit，Sigmoid 线性单元）的表达式为：

![Swish函数原式](assets/original/page-050-image-01.png)

其导数为：

![Swish导数原式](assets/original/page-050-image-02.png)

同样，这个导数显式包含 $z$，无法完全用 $h$ 表示。计算以下导数时：

![h对z的偏导](assets/original/page-050-image-03.png)

既需要 $z$，也需要 $\sigma(z)$，因此需要存储原始的 $z$ 值。

实践中，PyTorch 等框架会保存反向传播计算梯度所需的中间值。对于导数可以由输出表示的激活函数（例如 sigmoid），框架可能只保存激活后的值。对于导数需要输入的函数（例如 GELU 或 Swish），框架则保存激活前的值。自动微分系统会根据计算图中的操作，自动决定需要保存什么，在确保梯度能够正确计算的同时，尽可能减少内存使用。

前向传播时，会计算并保存所有层的激活输出（我们简称为“激活值”）。反向传播时，从最后一层开始逐层向前计算梯度。对每一层，都需要其激活输出来计算梯度。一旦计算出某一层的梯度并更新了参数，就可以释放该层的激活输出，因为它们不再需要了。不过，在反向传播期间会存在重叠：计算某层梯度时，更早各层的激活输出仍然驻留在内存中。当激活值（来自前向传播）和梯度（来自反向传播）同时存在时，就会达到内存占用峰值。

> 译注：原书在此将梯度计算与参数更新连在一起叙述。一般训练循环中的反向传播与优化器更新是不同步骤，激活值何时释放还取决于计算图、引用和保留图等条件；峰值发生位置也依具体执行方式而定。正文保留原书描述，避免将其当作所有框架实现都遵循的时序保证。

激活内存随批大小和序列长度增长：批次越大、序列越长，需要保存的激活输出就越多。梯度检查点等技术通过重新计算激活值，而不是将它们全部保存下来，以计算换取内存。

#### 训练阶段

训练过程中，内存使用量会随训练循环的不同阶段变化。理解每一种组成部分何时需要驻留，有助于估算峰值内存需求，并找出优化机会。

<!-- PDF page 51 -->

```python
for epoch in range(num_epochs):
    model.train()                         # 设置为训练模式
    for x_batch, y_batch in dataloader:    # 遍历各批次
        optimizer.zero_grad()             # 1. 清除梯度
        y_hat = model(x_batch)             # 2. 前向传播
        loss = criterion(y_hat, y_batch)   # 3. 计算损失
        loss.backward()                   # 4. 反向传播
        optimizer.step()                  # 5. 更新参数
```

下面逐步说明每一步发生的事情，以及内存中存储的内容：

**步骤 2（前向传播）：**模型根据输入 `x_batch` 计算预测值 `y_hat`。在这个过程中，它会保存反向传播所需的中间激活值（例如前面示例中的 $h$）。此时，内存中包含模型权重 $w_t$、激活值，以及前几次迭代留下的优化器状态（例如 Adam 的 $m_{t-1}$ 和 $v_{t-1}$）。

**步骤 4（反向传播）：**`loss.backward()` 为所有参数计算梯度 $g_t = \nabla_w L(w_t)$。这需要使用前向传播期间保存的激活值。此时内存中包含 $w_t$、激活值（仍然需要）、梯度 $g_t$ 和优化器状态。

**步骤 5（优化器更新）：**`optimizer.step()` 使用梯度 $g_t$ 和优化器的内部状态，将参数从 $w_t$ 更新为 $w_{t+1}$。对于 Adam，这意味着使用 $m_{t-1}$、$v_{t-1}$ 和 $g_t$ 计算更新量。完成这一步后，优化器状态也会更新（例如 $m_{t-1}$ 变为 $m_t$，$v_{t-1}$ 变为 $v_t$），并保存下来供下一次迭代使用。此时可以释放激活值，因为已经不再需要它们。

激活值、梯度和优化器状态并非始终同时存在于内存中。前向传播期间，只有激活值在被实际使用——梯度尚不存在，优化器状态虽然从之前的迭代中保留下来，却不会被访问。反向传播期间，激活值和梯度会同时存在，因为计算梯度需要用到激活值。优化器更新期间，梯度和优化器状态会同时存在，因为优化器使用二者更新参数。激活值通常在反向传播完成后释放，因此不会与优化器状态重叠。

峰值内存占用出现在反向传播期间，此时激活值和梯度同时保存在内存中。反向传播之后即可释放激活值，因此优化器更新只需要梯度和优化器状态。

> **译注：**以上保留原文表述。原文最后所说的激活值“不与优化器状态重叠”，与前面“优化器状态从之前的迭代中保留”以及图 1.4 中各阶段均包含优化器状态的画法不一致；“未被访问”不等于“不占内存”。

<!-- PDF page 52 -->

![图 1.4：训练内存占用时间线](assets/original/page-052-image-01.png)

*图 1.4：训练内存占用时间线*

图内中文说明：纵轴为内存（GB），刻度为 0、10、20、30、40、50、60、70、80。红色虚线表示 A100 GPU（80 GB）的容量。图例依次为权重、优化器状态、激活值、梯度。横轴三个阶段依次为前向传播、反向传播、优化器更新。前向传播柱由 14 GB 权重、28 GB 优化器状态和 12 GB 激活值组成，总计 54 GB；反向传播柱在此基础上增加 14 GB 梯度，总计 68 GB，箭头标注“峰值内存”；优化器更新柱为 14 GB 权重、28 GB 优化器状态和 14 GB 梯度，总计 56 GB。

如图 1.4 所示，这条时间线展示了一个使用 Adam 的 7B 模型在训练循环中的内存占用，假设全程采用 BF16，即权重、梯度和优化器状态（m、v）均按每参数 2 字节存储。这是一个简化的教学示例。许多生产配置采用不同的混合精度方式：前向和反向传播通过 `torch.autocast` 使用 BF16，但优化器状态（有时还包括一份主权重副本）使用 FP32，这使优化器内存更接近 56 GB（4 字节 × 2 个状态 × 7B 个参数），而不是 28 GB。

下面说明各阶段与代码的对应关系。在第 2 行（`y_hat = model(x_batch)`），前向传播计算并保存激活值。内存占用为权重（14 GB）加优化器状态（28 GB）加激活值（12 GB），总计 54 GB。此时梯度尚不存在。

在第 4 行（`loss.backward()`），反向传播产生峰值内存占用。在反向传播过程中，既需要用于计算梯度的激活值，也需要保存正在算出的梯度。内存占用为权重（14 GB）加优化器状态（28 GB）加激活值（12 GB）加梯度（14 GB），总计 68 GB。这是峰值，因为激活值和梯度同时存在于内存中。

在第 5 行（`optimizer.step()`），反向传播完成后即可释放激活值。优化器使用梯度及其内部状态更新参数。内存占用为

<!-- PDF page 53 -->

权重（14 GB）加优化器状态（28 GB）加梯度（14 GB），总计 56 GB。此时不再需要激活值。

68 GB 的内存峰值出现在 `loss.backward()`（第 4 行），因为此时激活值和梯度同时保存在内存中。这就是遇到内存不足错误时，减小批大小、使用梯度累积（运行多个较小的微批次，只在最后一个微批次之后调用 `optimizer.step()`，保持相同的有效批大小，同时降低激活值内存峰值）或使用梯度检查点能够起作用的原因：前两种方法缩减反向传播期间的激活值内存；检查点则通过额外计算减少激活值存储。

**内存构成：**

对于同样的 7B Adam 配置（全程 BF16），模型权重（14 GB）+ 梯度（14 GB）+ 优化器状态（28 GB）= 56 GB，这是计入激活值之前的固定部分。激活值根据批大小和序列长度再增加 8–16 GB；时间线采用 12 GB，因此反向传播的峰值为 68 GB（56 + 12）。所以每个 GPU 的完整范围是 64–72 GB（56 GB + 8–16 GB 激活值），并非独立于该图的另一套估算。使用 SGD 可以节省 28 GB 优化器状态内存，但 Adam 的自适应学习率通常收敛更快，因此多数情况下这种取舍是值得的。这就是为什么在上述内存占用下，使用 Adam 训练 7B 模型至少需要一张 A100（80 GB）；FP32 优化器状态或主权重副本还会进一步提高需求。较小的 GPU 必须借助分片（FSDP、DeepSpeed）或本书后文介绍的其他技术才能胜任。

### 推理的内存需求

推理与训练的内存需求不同，主要由模型权重和注意力计算使用的键值（KV）缓存组成。KV 缓存保存序列中先前 token 已计算好的键值对，避免对整个序列历史重复进行注意力计算，从而实现高效的自回归生成。这项优化虽然显著加快推理，但 KV 缓存也引入了随批大小、序列长度和模型深度线性增长的内存开销；第 6 章将详细介绍如何估算其大小。

推理的内存占用主要随三个因素变化：模型大小、批大小和序列长度。对于采用 BF16 精度的 70B 参数模型，模型权重大约占用 140 GB。批大小为 32、序列长度为 2048 时，KV 缓存额外增加 20–40 GB，使总内存需求达到 160–180 GB。这超出了单张 A100 GPU（80 GB）的容量，因此推理工作负载需要多 GPU 配置或模型并行策略。

对于具有超长上下文窗口的模型，内存需求会显著增加。例如，meta-llama/Llama-4-Scout-17B-16E-Instruct 模型

<!-- PDF page 54 -->

支持 1000 万 token 的上下文窗口。尽管它是一个拥有 16 个专家的 17B 参数混合专家（MoE）模型，每个 token 只会激活其中的一部分专家，但在完整上下文长度下，仅单条序列的 KV 缓存就可能超过 1 TB 内存[5]。这种规模的内存需求使单节点推理架构难以实现，让使用数十张 GPU 的分布式推理系统不仅有益，而且从根本上成为必需。超长上下文模型的计算和内存需求，使分布式系统成为唯一可行的部署架构。

### GPU 需求估算

估算 GPU 需求需要同时考虑模型内存和运行开销。对于训练工作负载，先计算模型的内存占用，再增加 10–20% 的安全余量，以容纳通信缓冲区和框架开销。以采用 BF16 精度的 13B 参数模型为例：基础内存需求约为每 GPU 72 GB。加上安全余量后，这一数字增加到 85 GB。由于一张 A100 GPU 提供 80 GB 内存，这种配置需要 2 张 GPU，采用模型并行或完全分片数据并行（FSDP）策略。

推理需求采用类似的计算方式，将模型权重与 KV 缓存内存相加。BF16 精度的 70B 参数模型仅权重就需要 140 GB。计入 KV 缓存开销后，总内存需求达到 160–180 GB。这至少需要 2 张 A100 GPU；也可以使用 Int8 量化，将权重内存降至约 70 GB，并通过谨慎管理 KV 缓存，有可能实现单 GPU 部署。

> **译注：**这里保留原书的估算值。13B 训练所需的“72 GB”未注明状态精度等假设，与下一页速查表中的“约 110–130 GB”不一致；两张 80 GB GPU 的总容量为 160 GB，无法直接容纳这里给出的 180 GB 上限。原文没有给出进一步的分片或缓存约束，不宜把这些数字视为保证可运行的配置。

### 实际部署中的考虑因素

实际部署会在模型基础需求之外引入额外内存开销。PyTorch 框架通常消耗 1–2 GB，而操作系统需要 5–10 GB。分布式训练架构还会为每个 GPU 分配额外的 2–5 GB 通信缓冲区。保存检查点会造成临时内存峰值，容量规划时必须将其纳入考虑。保守的做法是在基础估算上增加 20–30% 的缓冲，以应对这些开销和运行波动。

内存优化策略在实际部署中至关重要。与 FP32 相比，使用 BF16 的混合精度训练（或推理采用 FP16/BF16）可将内存消耗降低约 50%，对模型准确率的影响很小。对于推理工作负载，Int8 量化还可将内存需求进一步减半，同时将精度损失维持在可接受的范围内。通过 `nvidia-smi` 等工具监控实际内存使用情况，可以用实测结果验证理论估算。需要认识到，激活值内存随批大小线性增长；遇到内存不足（OOM）错误时，减小批大小是最直接的缓解方法。

> **译注：**本节将框架、操作系统和 GPU 缓冲区的内存开销并列列出，但没有明确区分主机内存与 GPU 显存；容量规划时不应将所有数值无条件相加为显存需求。

<!-- PDF page 55 -->

**速查表[6]：**

| 模型大小 | FP32 权重 | BF16 权重 | 训练（BF16 + Adam） | 推理（BF16） |
|---|---|---|---|---|
| 1B | 4 GB | 2 GB | 约 8 GB | 2–4 GB |
| 7B | 28 GB | 14 GB | 约 60–70 GB | 14–20 GB |
| 13B | 52 GB | 26 GB | 约 110–130 GB | 26–35 GB |
| 70B | 280 GB | 140 GB | 约 600–700 GB | 140–180 GB |

### 从经典机器学习到基础模型的演进

从经典机器学习发展到现代基础模型，意味着计算需求和架构范式发生了根本转变。经典机器学习模型面向单机运行而设计。传统算法包括线性回归、逻辑回归、决策树、随机森林、支持向量机（SVM）以及梯度提升方法（XGBoost、LightGBM）；它们通常包含数千到数百万个参数，训练数据集可以完整装入系统内存。

深度学习时代出现了拥有数亿参数的模型，典型架构包括 ResNet 和 BERT。虽然这些模型需要 GPU 加速，但仍可在单设备配置上处理。当代基础模型时代从根本上改变了这一局面：如今模型的参数量从数十亿跨越到数万亿（例如 GPT-4、Gemini、LLaMA），分布式系统成为架构上的前提条件，而不仅是一项优化。

向分布式 AI 的转变带来了突破性能力，包括能够理解和生成人类般文本、代码及多模态内容的模型。这一变化也推动了企业采用 AI，组织开始大规模部署 AI 系统来承载生产工作负载。此外，分布式架构支持在多个计算节点上并行实验，加快迭代周期，从而促进了研究进展。

<!-- PDF page 56 -->

## 现代 AI 模型生命周期

构建 AI 模型并不是一次性过程，而是一个循环：收集数据、训练模型、部署模型、观察其表现，然后返回并改进数据或模型。每个阶段都为下一阶段提供输入。

![图 1.5：现代 AI 模型生命周期](assets/original/page-056-image-01.png)

*图 1.5：现代 AI 模型生命周期*

图内中文说明：箭头依次连接“数据工程 → 模型训练 → 模型推理 → 模型基准测试 → 模型部署 → 数据工程”，构成循环。

- **数据工程：**数据收集、整理、转换、验证、探索。
- **模型训练：**前向传播、反向传播、梯度下降、超参数调优、参数高效微调（PEFT）、微调、基于人类反馈的强化学习（RLHF）。
- **模型推理：**量化、缓存、ONNX 转换、算子融合、CUDA 内核优化。
- **模型基准测试：**精确率/召回率、工程性能、性能剖析、压力测试、场景测试。
- **模型部署：**自动扩缩容、调度、负载均衡、可观测性。

如图 1.5 所示，生命周期始于数据工程：收集、整理、转换、验证、清洗 TB 级的数据，并为训练做好准备。随后进行训练，包括前向传播、反向传播、梯度下降、超参数调优，乃至微调。训练完成后，通过量化、ONNX 转换、算子融合和 CUDA 内核优化来优化模型推理。部署之前，全面的基准测试通过精确率和召回率指标、工程性能剖析、瓶颈分析和压力测试评估模型表现，其中分布式评估可加速大数据集上的测试。生产部署需要自动扩缩容、调度、负载均衡、可观测性、API 网关和监控基础设施，以处理每秒数千次请求。生产反馈会揭示数据收集的优先事项和模型的失效模式，为后续数据工程和模型改进提供依据，从而闭合整个循环。

<!-- PDF page 57 -->

本书重点介绍训练、推理、基准测试和部署所需的分布式技术。数据工程会有简要概述，但不是主要关注点。分布式数据处理虽然重要，却已经是一个成熟的主题；Spark、Dask 和 Ray 都已存在多年。本书主要聚焦 AI 特有的分布式挑战：训练大型模型、优化推理，以及大规模提供模型服务。

### 训练：学习阶段

训练就是从数据中学习模型参数。其过程遵循一种固定模式：模型前向传播、计算损失、反向传播计算梯度，以及通过梯度更新调整参数。这个过程会在多个训练轮次（epoch）中反复进行，直到模型收敛。

训练需要将激活值、梯度和优化器状态保存在内存中。计算密集且反复迭代。在分布式训练中，需要频繁地跨设备同步梯度，以保持所有模型副本的一致性。其挑战包括梯度同步开销、大模型的内存限制、持续数天乃至数周的漫长训练时间，以及容错和检查点需求。

在 1 万亿 token 上训练一个 7B 参数模型，通常需要 8 张 A100 GPU（每张 80 GB）连续训练约 2 周。你需要谨慎同步梯度，以维持所有 GPU 上的训练稳定性。

### 推理：预测/生成阶段

推理就是使用训练好的模型生成预测。与训练不同，推理只需要前向传播，不需要梯度、反向传播或优化器状态。由于只需要模型权重和注意力机制的 KV 缓存，内存需求较低。每个请求的计算量较小，但为了同时服务大量请求，需要较高的吞吐量。通信量很少，主要发生在分布式推理中。

挑战包括延迟（交互式应用要求低于 1 秒）、吞吐量（每秒数千次请求）、通过 KV 缓存管理高效利用内存，以及有效的批处理和调度。为聊天场景提供 70B 参数模型服务，需要 vLLM 或 SGLang 等优化的推理引擎，使用连续批处理最大限度提升 GPU 利用率，并针对变长序列谨慎管理 KV 缓存。

<!-- PDF page 58 -->

### 服务：生产系统

模型服务的目标是提供可靠、可扩展的模型访问能力。它不只是运行推理，而是构建一个包含模型运行器、API 网关、负载均衡器和监控的生产系统。其要求包括高可用性、容错和可观测性。在大规模场景下，还需要处理多模型、多租户系统。

挑战包括系统可靠性和正常运行时间、多模型路由与负载均衡、通过 GPU 利用率和自动扩缩容优化成本，以及支持调试的可观测性。生产级 LLM 服务平台可能包含多种模型变体（不同大小、微调版本）、A/B 测试基础设施、金丝雀部署流水线，以及分布式追踪和监控。

下面是训练、推理与服务的对照表：

| 维度 | 训练 | 推理 | 服务 |
|---|---|---|---|
| 目标 | 学习参数 | 生成预测 | 提供访问能力 |
| 内存 | 高（激活值 + 梯度） | 中等（权重 + KV 缓存） | 可变 |
| 计算 | 迭代、密集 | 单次前向传播 | 请求驱动 |
| 通信 | 频繁（梯度） | 中等 | API 层面 |
| 延迟 | 数小时至数天 | 毫秒至秒 | 毫秒 |
| 吞吐量 | 每秒样本数 | 每秒 token 数 | 每秒请求数 |

## 决策框架：何时需要分布式系统？

分布式系统会增加复杂度、通信开销和成本。应当在确有必要时使用，而不是仅仅因为想用。

<!-- PDF page 59 -->

### 决策树：快速参考

如图 1.6 所示，下面的决策树概括了这一决策框架。首先确定你的使用场景：训练（或微调），还是推理和服务。

### 理解决策树

进行训练或微调时，首先检查模型是否能装入内存。计算 BF16 下的模型大小（参数量 × 2 字节）。如果超过单张 GPU 的容量，就需要 FSDP 或张量并行等模型并行或参数并行方法。13B 模型仅权重就需要 26 GB。加上 Adam 优化器状态，总量将达到 78 GB，已经非常接近 80 GB A100 的容量。

如果模型装得下，但训练要持续数周或数月，数据并行可以加快训练。在 1T token 上训练一个 7B 模型，使用 8 张 GPU 大约需要两周，而单 GPU 则需要数月。

当模型大小和训练时间都可控时，微调方式就很重要。LoRA 和 QLoRA 等参数高效方法会改变资源需求。对 70B 模型使用 QLoRA 可以在一张 48 GB GPU 上运行，因为它只训练适配器权重，而同一模型的全量微调需要多张 GPU。不过，如果基础模型装不下，那么无论选择哪种训练方法，仍然需要模型并行。

对于数据加载成为瓶颈的大型数据集，分布式数据加载能够带来收益。多 TB 数据集很适合采用数据并行。

对于推理或服务，判断逻辑类似。如果模型超过单 GPU 内存，就使用模型并行。70B 模型在 BF16 下需要 140 GB 权重内存。加上 KV 缓存，总量为 160–180 GB，至少需要 2 张 A100 GPU。如果内存足够，但需要每秒数千次请求的高吞吐量，则使用多张 GPU 进行分布式推理。

要求在高吞吐量下保持亚秒级延迟的实时服务，通常需要张量并行或多个推理实例。当内存和吞吐量都在单 GPU 能力范围内时，就坚持使用一张 GPU，并通过 vLLM 或 SGLang 等优化引擎最大限度提高效率。

> **译注：**这里的 78 GB 按原文仅计权重和 Adam 状态，没有包含梯度与激活值；原文重复出现的“160–180 GB 至少需要 2 张 A100”也未解决 180 GB 超过两张 80 GB GPU 总容量的问题。训练时长和 QLoRA 容量均为原书示例，原文未在此列出完整实验配置。

<!-- PDF page 60 -->

![图 1.6：决策框架——何时需要分布式系统？](assets/original/page-060-image-01.png)

*图 1.6：决策框架——何时需要分布式系统？*

图内中文说明（按原图全部节点和“是/否”分支展开）：

| 起点/判断节点 | 分支 | 到达的节点或结论 |
|---|---|---|
| 开始：你的使用场景是什么？ | 训练或微调 | 模型是否超过单 GPU 内存？ |
| 开始：你的使用场景是什么？ | 推理或服务 | 模型是否超过单 GPU 内存？ |
| 训练或微调：模型是否超过单 GPU 内存？ | 是 | 分布式训练（模型/参数并行） |
| 训练或微调：模型是否超过单 GPU 内存？ | 否 | 训练时间是否过长？ |
| 训练时间是否过长？ | 是 | 分布式训练（数据并行） |
| 训练时间是否过长？ | 否 | 是否使用 LoRA/QLoRA 微调？ |
| 是否使用 LoRA/QLoRA 微调？ | 是 | 单 GPU |
| 是否使用 LoRA/QLoRA 微调？ | 否 | 数据集是否很大？ |
| 数据集是否很大？ | 是 | 考虑分布式配置 |
| 数据集是否很大？ | 否 | 单 GPU |
| 推理或服务：模型是否超过单 GPU 内存？ | 是 | 分布式推理（模型并行） |
| 推理或服务：模型是否超过单 GPU 内存？ | 否 | 是否需要高吞吐量？ |
| 是否需要高吞吐量？ | 是 | 分布式推理（多 GPU） |
| 是否需要高吞吐量？ | 否 | 单 GPU |

## 实践：运行分布式训练

我们先从一个简单的基线开始，建立性能参考点，然后转向分布式训练，实际观察加速效果。

<!-- PDF page 61 -->

### 环境配置

本书以 PyTorch 为主要框架，代码可以从本书的 Git 仓库克隆：

```bash
git clone https://github.com/PacktPublishing/Distributed-AI-Systems
```

运行代码时，最好有一台多 GPU 机器，例如配备 A10、A100、H100/200，甚至 B200 的机器。如果本地无法使用多张 GPU，Kaggle 提供免费的多 GPU 环境。登录 [Kaggle](https://www.kaggle.com)，点击 **Create（创建）**，然后选择 **Notebook（笔记本）**。

![图 1.7：创建 Kaggle Notebook](assets/original/page-061-image-01.png)

*图 1.7：创建 Kaggle Notebook*

图内中文说明：Kaggle 侧栏的“Create”为“创建”；展开菜单包括“Notebook（笔记本）”“Dataset（数据集）”“Competition（竞赛）”“Hackathon（黑客马拉松）”“Benchmark（基准测试）”；下方“More”表示“更多”。这里选择“Notebook”。

创建 Jupyter Notebook 后，进入 **Settings（设置）→ Accelerator（加速器）**，选择 **GPU T4x2**。

![图 1.8：Kaggle GPU 设置](assets/original/page-061-image-02.png)

*图 1.8：Kaggle GPU 设置*

图内中文说明：顶部菜单依次为“File（文件）”“Edit（编辑）”“View（视图）”“Run（运行）”“Settings（设置）”“Add-ons（附加组件）”“Help（帮助）”。设置菜单包括“Turn off internet（关闭互联网）”“Accelerator（加速器）”“Environment Preferences（环境偏好设置）”。加速器子菜单包括“None（无）”“GPU T4 ×2”“GPU P100”“TPU v5e-8”，其中“GPU T4 ×2”已勾选。背景代码可见 `import numpy as np`（线性代数）及 `import pandas as pd`（数据处理、CSV 文件输入/输出）；其余背景注释被菜单遮挡或在截图边缘截断。

<!-- PDF page 62 -->

现在应当可以使用 2 张 T4 GPU。要验证 GPU 配置，请运行 `code/check_cuda.py` 中的代码：

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Number of GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU {i}: {props.name} ({vram_gb:.1f} GB)")
```

代码说明：

- 第 2 行：检查系统是否支持 CUDA。
- 第 3 行：获取 GPU 总数。
- 第 5 行：获取当前 GPU 的属性。
- 第 6 行：将内存从字节换算为 GB。

![图 1.9：GPU 配置——2 张 Tesla T4 GPU](assets/original/page-062-image-01.png)

*图 1.9：GPU 配置——2 张 Tesla T4 GPU*

图内中文说明：上方代码与本页的 GPU 检查代码一致。输出中的“CUDA available”表示“CUDA 是否可用”，“Number of GPUs”表示“GPU 数量”。图中完整输出如下：

```text
CUDA available: True
Number of GPUs: 2
GPU 0: Tesla T4 (14.6 GB)
GPU 1: Tesla T4 (14.6 GB)
```

如图 1.9 所示，运行这段代码应当会显示可用的 GPU。

### 单 GPU 基线

我们将使用 ResNet18，这是一种面向图像分类的轻量级 18 层卷积神经网络。它足够小，能够快速训练，同时又能有效展示分布式训练概念。数据集采用 FashionMNIST，其中有 70,000 张灰度图像（28×28 像素），涵盖 10 个服装类别。它可以直接替代 MNIST，难度略高一些，非常适合快速实验。

<!-- PDF page 63 -->

运行基线训练脚本：

```bash
python code/single_gpu_baseline.py
```

经过 3 个训练轮次后，你应当看到类似以下的输出：

```text
Epoch 1/3, Loss: 0.4164, Accuracy: 84.94%
Epoch 2/3, Loss: 0.2936, Accuracy: 89.17%
Epoch 3/3, Loss: 0.2531, Accuracy: 90.58%

Total training time: 8.78s
```

具体结果会因硬件不同而有所变化，但损失和准确率应当相近。这个基线为我们提供了参考点：分布式版本将使用相同的模型架构，以便公平比较。

> **注意：ResNet18 与 FashionMNIST**
>
> torchvision 中的 ResNet18 是为 3 通道 RGB 图像设计的，而 FashionMNIST 使用 1 通道灰度图像。为了让 ResNet18 适配 FashionMNIST，我们修改两个层：（1）替换第一个卷积层，使其接受 1 个输入通道，而不是 3 个：`model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)`。（2）替换最后的全连接层，使其为 FashionMNIST 输出 10 个类别：`model.fc = nn.Linear(model.fc.in_features, 10)`。这些最小修改使 ResNet18 能够处理 FashionMNIST 的灰度图像，同时保留该架构其余部分经过验证的设计。

### 多 GPU 分布式训练

现在运行分布式版本。脚本同样在 FashionMNIST 上使用 ResNet18 模型，但将工作分配到多张 GPU。

```bash
torchrun --nproc_per_node=2 code/multi_gpu_ddp.py
```

也可以使用启动脚本：

```bash
bash code/launch_torchrun.sh
```

<!-- PDF page 64 -->

使用 2 个 GPU 时，你会看到相近的损失和准确率数值，但训练在 5.91 秒内完成，而不是 8.78 秒，获得 **1.48× 加速**。

我们测试了从 1 个到 8 个 GPU 的扩展，以观察性能如何提升：

| GPU 数 | 训练时间 | 加速比 |
|---:|---:|---:|
| 1 | 8.78s | 1.00× |
| 2 | 5.91s | 1.48× |
| 4 | 3.69s | 2.38× |
| 6 | 2.92s | 3.01× |
| 8 | 2.44s | 3.60× |

**图 1.10：FashionMNIST 扩展性能**

![图 1.10：FashionMNIST 训练时间与 GPU 数量](assets/original/page-064-image-01.png)

图中标签：FashionMNIST Training Time vs Number of GPUs＝FashionMNIST 训练时间与 GPU 数量；横轴 Number of GPUs＝GPU 数量；纵轴 Training Time (seconds)＝训练时间（秒）。

<!-- PDF page 65 -->

使用 8 个 GPU 时，训练时间从 8.78 秒降至 2.44 秒，实现 3.6× 加速。

增加 GPU 数量可以显著缩短训练时间并加快开发周期。对于更大的工作负载，加速效果会更加明显，下一节将看到这一点。

### 扩展训练：CIFAR-10，20 个 epoch

为了模拟更真实的工作负载，我们使用 20 个 epoch 在 CIFAR-10 上测试了 ResNet18。CIFAR-10 比 FashionMNIST 更大、更复杂，包含 50,000 张训练图像，图像为 32×32 像素的 3 通道 RGB 图像。这能更好地展示分布式训练的优势。

运行单 GPU 基线：

```bash
python code/single_gpu_extended.py --epochs 20
```

然后测试分布式训练：

```bash
torchrun --nproc_per_node=2 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=4 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=6 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=8 code/multi_gpu_ddp_extended.py --epochs 20
```

结果显示出更好的扩展性：

| GPU 数 | 训练时间 | 加速比 |
|---:|---:|---:|
| 1 | 73.00s（1.22 min） | 1.00× |
| 2 | 46.47s（0.77 min） | 1.57× |
| 4 | 27.72s（0.46 min） | 2.63× |
| 6 | 21.24s（0.35 min） | 3.44× |
| 8 | 18.20s（0.30 min） | 4.01× |

<!-- PDF page 66 -->

**图 1.11：CIFAR-10 扩展性能**

![图 1.11：CIFAR-10 训练时间与 GPU 数量](assets/original/page-066-image-01.png)

图中标签：CIFAR-10 Training Time vs Number of GPUs (20 epochs, ResNet18)＝CIFAR-10 训练时间与 GPU 数量（20 个 epoch，ResNet18）；横轴 Number of GPUs＝GPU 数量；纵轴 Training Time (seconds)＝训练时间（秒）。

使用 8 个 GPU 时，训练时间从 73 秒降至 18.2 秒，实现 4.01× 加速——优于 FashionMNIST 的结果。每个 epoch 的计算工作量更大，因此梯度同步占总时间的比例更小。在 20 个 epoch 中，通信开销被摊销到更多训练步骤上。每个 GPU 在通信步骤之间都有足够的计算工作，从而最大限度地提高并行效率。

这说明了为什么分布式训练对于大规模模型训练不可或缺。随着每一步的计算量增加，通信的相对成本会降低，从而带来更好的扩展效率。对于拥有数十亿参数的模型，分布式训练的扩展效果会更加明显；随着计算成为训练时间的主导，加速比会接近线性扩展。

这里展示的 DDP 方法使用数据并行：每个 GPU 都保存模型的完整副本，并处理不同的数据。这是最简单的分布式训练形式，适用于能够装入单个 GPU 的模型。对于超过单 GPU 内存容量的大型模型，后续章节将介绍更高级的并行策略，例如张量并行（将模型层拆分到多个 GPU 上）、流水线并行（将模型阶段拆分到多个 GPU 上），以及结合多种并行技术的混合方法。

<!-- PDF page 67 -->

### 分布式推理：吞吐量扩展

训练侧重于缩短达到收敛所需的时间，而推理侧重于吞吐量——即每秒可以处理多少请求。分布式推理允许多个 GPU 同时处理不同请求，从而显著提高吞吐量。

我们在 FashionMNIST 上对 ResNet18 推理进行了基准测试，以测量吞吐量扩展。与训练不同，推理没有梯度同步开销；每个 GPU 只需独立处理分配给它的请求。这使分布式推理非常适合服务场景。

分配推理请求有两种常见方法。**数据拆分模式**（`multi_gpu_inference.py`）使用 `DistributedSampler` 预先将请求分配给各个 GPU，每个 GPU 处理一个固定的数据子集。这种方法对于批处理而言简单且高效。**请求拆分模式**（`multi_gpu_inference_queue.py`）以轮询方式动态分配请求，每个 GPU 按分配到的请求进行处理，模拟真实的队列系统。对于请求异步到达的生产服务，这种模式更合适。

运行基准测试。先运行单 GPU 基线：

```bash
python code/single_gpu_inference.py --requests 1000
```

然后使用数据拆分模式测试分布式推理：

```bash
torchrun --nproc_per_node=2 code/multi_gpu_inference.py --requests 1000
torchrun --nproc_per_node=4 code/multi_gpu_inference.py --requests 1000
torchrun --nproc_per_node=8 code/multi_gpu_inference.py --requests 1000
```

再测试请求拆分模式：

```bash
torchrun --nproc_per_node=2 code/multi_gpu_inference_queue.py \
  --requests 1000
```

<!-- PDF page 68 -->

基准测试示例结果：

| GPU 数 | 模式 | 时间 | 吞吐量 | 加速比 |
|---:|---|---:|---:|---:|
| 1 | 基线 | 1.85s | 541.00 req/s | 1.00× |
| 2 | 数据拆分 | 0.98s | 1025.45 req/s | 1.89× |
| 2 | 请求拆分 | 1.22s | 819.09 req/s | 1.51× |

使用 2 个 GPU 的数据拆分模式时，我们获得了 1.89× 加速，吞吐量几乎翻倍。数据拆分模式的扩展接近线性，因为每个 GPU 都独立处理请求，协调开销极小。请求拆分模式的吞吐量略低（1.51×），原因是轮询分配会产生开销，并且所有 GPU 都需要遍历数据集；但在请求异步到达的生产环境中，它对动态请求处理更加灵活。

两种模式都展示了分布式推理的能力：吞吐量几乎随 GPU 数量线性扩展，因此非常适合需要高请求率的生产服务工作负载。这里展示的推理模式使用数据并行，适合能够装入单个 GPU 的模型。对于超出单 GPU 内存容量的大型语言模型，后续章节将介绍专家并行、序列并行、张量并行，以及 vLLM 和 SGLang 等服务框架。

## 使用 PyTorch 的分布式 AI 基础

现在你已经看到分布式训练和推理的实际运行方式，接下来理解使其工作的基本概念和 API。

### 分布式 AI 技术栈

分布式 AI 系统由多个层次构成，从高层框架一直到底层物理硬件。理解这个技术栈有助于调试问题、优化性能，并决定使用哪些工具。

虽然这个技术栈适用于所有分布式框架（PyTorch、JAX、TensorFlow），本书以 PyTorch 作为主要示例。这些概念可以迁移到其他框架，但 API 和实现细节各不相同。本书后续将重点介绍 PyTorch 的分布式 API。

<!-- PDF page 69 -->

**图 1.12：分布式 AI 技术栈：从框架到底层物理层**

![图 1.12：分布式 AI 技术栈](assets/original/page-069-image-01.png)

图中各层从上到下依次为：Framework Layer＝框架层；Messaging Layer＝消息层；Collective Operations Layer＝集合通信操作层；Data Transfer Layer＝数据传输层；Topology Layer＝拓扑层；Link Layer＝链路层；Physical Layer＝物理层。箭头从下层指向上层。

最上层是**框架层**。你在这里编写代码——PyTorch 的 `torch.distributed` 模块、DDP、FSDP 等。当你定义模型并调用 `loss.backward()` 时，PyTorch 会处理梯度计算并决定何时

<!-- PDF page 70 -->

需要通信。在这一层，你不需要考虑网络数据包或硬件链路；只需编写训练循环，让 PyTorch 编排分布式操作。

在框架层之下，PyTorch 会将张量组织成桶。DDP 不会分别发送每个梯度张量，而是将多个张量分组。这可以减少通信开销。如果有数千个很小的梯度张量，逐个发送会很低效；分桶会将它们批量发送，从而减少网络调用次数。这个过程会自动发生，你无法直接控制，但理解它有助于调试通信耗时为何超出预期。

**集合通信操作层**定义要使用的通信模式。`AllReduce` 会跨所有 rank 对梯度求和，并将结果发回每个 rank。`AllGather` 会从所有 rank 收集数据。`Broadcast` 会将数据从一个 rank 发送给所有其他 rank。这些是高层 API（如 DDP）使用的基本原语。当 DDP 同步梯度时，底层调用的就是 `AllReduce`。这一层定义需要发生什么，而不定义如何实现。

**数据传输层**是实际实现所在的位置。NCCL（NVIDIA 集合通信库）是 GPU 训练最常用的后端。它以针对 NVIDIA GPU 优化的方式实现 AllReduce 及其他集合通信操作。GLOO 是基于 CPU 的后端，没有 GPU 时可用于测试。PyTorch 对 GPU 后端默认使用 NCCL，对 CPU 后端默认使用 GLOO，覆盖了大多数使用场景。MPI 是另一种选择，主要用于 CPU 集群。当你使用 `backend="nccl"` 初始化进程组时，就是选择由哪个库处理实际的数据移动。

**网络拓扑层**决定设备的连接方式。在环形拓扑中，GPU 组成一个环，每个 GPU 将数据发送给环中的下一个 GPU。这种方式简单，但可能造成瓶颈。Fat-Tree 拓扑在设备之间提供多条路径，可减少拥塞。Mesh 和 Torus 拓扑在复杂度和带宽之间提供不同的权衡。拓扑会影响 NCCL 如何路由数据，进而影响带宽和延迟。

**物理链路**承载数据。NVLink 以高带宽连接单个节点内的 GPU——根据代际不同，每个 GPU 大约为 600 GB/s–1.8 TB/s（见第 2 章）。当一台机器中有多个 GPU 时，它们通过 NVLink 通信。带 RDMA（远程直接内存访问）的 InfiniBand 能够在不经过 CPU 的情况下实现跨节点直接内存访问，这对多节点训练至关重要。PCIe 将 GPU 连接到 CPU，Ethernet 速度较慢但更常见。链路层决定可用的原始带宽。

最底层是**物理硬件**：用于并行计算的 GPU、用于张量运算的 TPU（见第 2 章），以及负责协调的 CPU。这一层决定原始计算能力和内存上限。上层再多的优化也无法克服这里的硬件限制。

<!-- PDF page 71 -->

当你在代码中调用 `dist.all_reduce()` 时，请求会沿着整个技术栈向下传递。PyTorch 将张量组织成桶，调用 AllReduce 集合通信操作；NCCL 利用发现到的网络拓扑实现它；数据通过节点内的 NVLink 或节点间的 InfiniBand 链路移动；最后结果回到 GPU 内存中。

理解这个流程有助于调试通信速度慢或分布式任务挂起的问题。问题出在拓扑吗？链路带宽不足吗？还是集合通信操作本身有问题？了解技术栈可以帮助你缩小范围。

现在我们已经了解各层如何配合，接下来看看在 PyTorch 中会使用的基本概念。核心构件是进程组、rank 和通信原语。无论你使用 DDP 或 FSDP 进行数据并行训练、实现自定义并行策略，还是构建分布式推理系统，它们都是所有分布式操作的基础。

### 进程组与 Rank

在分布式训练中，多个进程协同工作。每个进程运行在不同的 GPU 或节点上。PyTorch 将这些进程组织到一个进程组中。在进程组内，每个进程都有唯一的 rank——从 0 开始的整数标识符。进程总数称为 world size。

“world”指整个分布式任务，即参与训练或推理任务的所有进程。world size 是所有节点和 GPU 上的进程总数。例如，如果在 2 个节点上、每个节点使用 4 个 GPU 进行训练，则 world size 为 8。

如果有 4 个 GPU，就会有 4 个进程。进程 0 运行在 GPU 0 上，进程 1 运行在 GPU 1 上，依此类推。rank 告诉每个进程应使用哪个 GPU，以及应处理哪部分数据。

rank 有两种：全局 rank 和本地 rank。全局 rank 在整个分布式任务（world）内唯一，范围为 0 到 `world_size - 1`。本地 rank 只在单个节点内唯一，每个节点都从 0 开始。例如，在每个节点有 4 个 GPU 的 2 节点设置中，节点 0 的本地 rank 为 0–3（全局 rank 为 0–3），节点 1 的本地 rank 为 0–3（全局 rank 为 4–7）。本地 rank 通常对应该节点上的 GPU 索引，这也是为什么你经常会在分布式代码中看到 `torch.cuda.set_device(local_rank)`。

### 初始化进程组

在任何分布式操作之前，都需要初始化进程组。这会告诉 PyTorch 各进程如何通信。GPU 训练最常用的后端是 NCCL（NVIDIA 集合通信库）。

<!-- PDF page 72 -->

最基本的初始化模式如下：

```python
import torch.distributed as dist

def setup(rank, world_size):
    dist.init_process_group(
        backend="nccl",  # 使用 NCCL 进行 GPU 通信
        rank=rank,       # 此进程的 rank
        world_size=world_size  # 进程总数
    )
    torch.cuda.set_device(rank)  # 设置此进程使用的 GPU
```

用于验证分布式设置是否正常工作的最简单测试位于 `code/distributed_basic_test.py`。这是一个验证进程组初始化和通信的基础分布式测试。它不使用 DDP，只测试多个进程是否可以通信。

使用多个 GPU 进行测试：

```bash
torchrun --nproc_per_node=2 code/distributed_basic_test.py
```

如果只有一个 GPU，但想测试分布式逻辑，可以在单个 GPU 上模拟多个进程：

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=2 code/multi_gpu_simulation.py
```

无论使用哪种方式，你都会看到不同进程打印的 “Rank 0 says hello” 和 “Rank 1 says hello”，这就确认了分布式设置工作正常。

使用 `torchrun` 运行分布式训练或推理时，可能会看到有关 `OMP_NUM_THREADS` 的警告。这是因为 PyTorch 希望控制 CPU 线程使用，避免系统过载。在 `torchrun` 命令之前设置 `OMP_NUM_THREADS=4`（或适合你系统的其他值），就可以消除该警告：

```bash
OMP_NUM_THREADS=4 torchrun --nproc_per_node=2 code/distributed_basic_test.py
```

应在 `torchrun` 启动前于 shell 中设置该变量；在 Python 脚本内部设置不起作用，因为 `torchrun` 会在启动进程前检查环境。

<!-- PDF page 73 -->

### 集合通信操作

集合通信操作是分布式通信的构建模块，定义数据如何在进程之间移动。每种操作都有特定用途。理解这些操作有助于为任务选择正确的操作，并调试通信问题。

PyTorch 提供八种主要的集合通信操作。下面逐一介绍，并给出代码示例。

#### AllReduce

**图 1.13：AllReduce 操作：跨所有 Rank 的归约**

![图 1.13：AllReduce 操作](assets/original/page-073-image-01.png)

图中标签：rank 0–rank 3＝进程编号 0–3；in0–in3＝各 rank 的输入；out＝归约输出。每个 rank 都得到同一个逐元素求和结果：

$$
\mathrm{out}[j]=\sum_i\mathrm{in}_i[j]
$$

如图 1.13 所示，AllReduce 是分布式训练中最常见的操作。它在所有 rank 上执行归约（求和、最大值、最小值），并将结果存储到每个 rank 的缓冲区中。这是一种全对全通信模式：每个 rank 提供数据，每个 rank 都接收聚合后的结果。

AllReduce 是数据并行训练的基础构件。在 DistributedDataParallel（DDP）中，每个 rank 在本地数据分片上执行反向传播并计算梯度。这些本地梯度必须在所有 rank 之间同步，以确保模型一致。DDP 使用 AllReduce 对所有 rank 的梯度求和，并将平均后的结果发回每个 rank[7]。AllReduce 之后，所有 rank 都拥有相同的梯度值，可以锁步更新模型参数。如果没有 AllReduce，每个 rank 只会使用本地梯度更新参数，导致模型发散和训练不稳定。

归约操作可以是 SUM（梯度最常用）、MAX（查找最大值）、MIN（查找最小值）或 PRODUCT（很少使用）。梯度同步使用 SUM，结果通常除以 `world_size` 以计算平均值。这个平均过程确保有效批大小随 rank 数量扩展——使用 8 个 GPU 训练时，每一步处理的数据量是单 GPU 训练的 8 倍。

AllReduce 比先执行 Reduce 再执行 Broadcast 的等价序列更高效。两者都能得到相同结果，但 NCCL 会将 AllReduce 优化为单个操作，并使用

<!-- PDF page 74 -->

环形 AllReduce 或树形 AllReduce 等算法，以减少通信步骤和带宽使用。例如，环形算法只需要 `world_size - 1` 个通信步骤，而 Reduce+Broadcast 序列需要 `2 × (world_size - 1)` 个步骤。

```python
# 每个 rank 有不同的输入
tensor = torch.tensor([rank + 1, rank + 2, rank + 3], device=device)

# 使用 SUM 执行 all_reduce 后，所有 rank 都有相同结果
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

# 结果：[sum(1..world_size), sum(2..world_size+1), sum(3..world_size+2)]
```

运行演示：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_allreduce.py
```

AllReduce 的通信成本同时随数据大小和 world size 增加而增加，但 NCCL 环形 AllReduce 等优化实现可以实现接近线性的扩展效率。对于拥有数百万参数的大型模型，AllReduce 可能成为瓶颈，因此梯度压缩、分桶以及将通信与计算重叠等技术对于性能至关重要。

#### AllGather

**图 1.14：AllGather 操作：从所有 Rank 收集数据**

![图 1.14：AllGather 操作](assets/original/page-074-image-01.png)

图中标签：rank 0–rank 3＝进程编号 0–3；in0–in3＝各 rank 的输入；out＝拼接输出。每个 rank 的输出都按编号顺序包含四个输入块。图中索引关系为 `out[Y*count+i] = inY[i]`，其中 Y 为输入所属的 rank，count 为每个输入块的元素数，i 为块内索引。

如图 1.14 所示，AllGather 从所有 rank 收集数据，并将拼接后的结果分发给每个 rank。每个 rank 提供 N 个值，每个 rank 接收 `world_size × N` 个值。输出按 rank 索引排序：先是 rank 0 的数据，接着是 rank 1 的数据，依此类推。这是一种全对全通信模式，每个 rank 都会向所有其他 rank 发送数据，并从它们接收数据。

<!-- PDF page 75 -->

当你需要让每个 rank 都拥有跨所有 rank 分布的数据的完整视图时，AllGather 非常重要。与聚合数据（求和、最大值、最小值）的 AllReduce 不同，AllGather 保留每个贡献并将它们拼接起来。因此，AllGather 非常适合收集嵌入、特征表示或来自所有 GPU 的中间激活，用于注意力机制、跨 rank 批归一化或分布式评估指标等全局操作。

在全分片数据并行（FSDP）训练中，AllGather 用于在前向和反向传播之前重建完整的参数分片。每个 rank 持有模型参数的一个分片，AllGather 收集所有分片，使每个 rank 都能使用完整模型进行计算。计算完成后，使用 ReduceScatter 重新分发这些分片。这种模式允许训练大于单 GPU 内存容量的模型，同时保持参数一致性。

其他常见用例包括：收集所有 rank 的预测结果用于集成评估；收集特征图以在 Transformer 模型中执行跨 rank 注意力；收集分布式批归一化的统计量；以及在语言模型训练中同步嵌入或 token 表示。AllGather 也用于流水线并行，以收集不同流水线阶段的输出。

```python
# 每个 rank 有不同的输入
input_tensor = torch.tensor([rank * 10 + 1, rank * 10 + 2], device=device)

# 准备输出列表
output_list = [torch.zeros_like(input_tensor) for _ in range(world_size)]

dist.all_gather(output_list, input_tensor)

# 现在所有 rank 都有：[rank0_data, rank1_data, ..., rankN_data]
```

运行演示：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_allgather.py
```

AllGather 的通信成本随数据大小和 world size 增加而增加。每个 rank 发送 N 个值并接收 `world_size × N` 个值，因此总数据移动量为 `world_size² × N`。这种二次扩展使 AllGather 对大型 world size 的代价很高；因此 FSDP 和其他分片策略会选择性地使用 AllGather，并将其与 ReduceScatter 结合，以尽量降低通信开销。

### 译注（PDF 第 64–75 页）

以下说明与原文正文分开，正文中的技术表述和示例均按原文保留。

1. **第 66 页，扩展性推论**：原文将增加 epoch 数与通信开销摊销联系起来，并称数十亿参数模型会更接近线性扩展。仅增加 epoch 数不会自动降低每步梯度通信占比；实际扩展效率还取决于每步计算量、通信量及互联条件。这些结论应结合具体基准测试条件理解。
2. **第 70–71 页，分桶与通信链路**：自动梯度分桶主要是这里讨论的 DDP 行为；不能把直接调用 `dist.all_reduce()` 一概理解为会先自动分桶。“无法直接控制”是原文的概括。单机多 GPU 也不必然具有或使用 NVLink，具体链路由硬件连接决定。
3. **第 72 页，初始化示例**：原文仅列出 `import torch.distributed as dist`，随后使用 `torch.cuda`；若将该片段独立运行，需留意 `torch` 的导入。此外，`torch.cuda.set_device(rank)` 将 rank 直接用作设备编号，仅适用于相应编号与本地 GPU 索引一致的情形；多节点代码应区分正文已解释的全局 rank 和本地 rank。代码按原文保留。
4. **第 73–74 页，AllReduce**：有效全局批大小随 rank 数增加还以各 rank 的本地批大小保持不变为前提，不能仅归因于梯度平均。原文称环形 AllReduce 只需 `world_size - 1` 步；常见的 ReduceScatter 加 AllGather 两阶段环形算法，各阶段需要 `world_size - 1` 步，合计 `2 × (world_size - 1)` 步。正文保留原文数字，以免把勘误当作翻译。
5. **第 75 页，FSDP**：原文“使用 ReduceScatter 重新分发这些分片”容易将参数分片与梯度分片混淆。通常 AllGather 用于收集当前计算单元所需的参数，而 ReduceScatter 用于归约并分片梯度；不应据此理解为 ReduceScatter 重新分发模型参数，或每个 rank 必须一次性持有整个模型。
6. **第 75 页，AllGather 数据量**：原文的 `world_size × N` 是每个 rank 的完整输出大小，包含本地已有的 N 个值；`world_size² × N` 对应所有 rank 的输出总量。若讨论实际跨设备传输量，需区分本地已有数据与网络移动的数据，并明确通信算法和计量口径。

<!-- PDF page 76 -->

> **注意：AllReduce 的分解**
>
> ReduceScatter 后接 AllGather 与 AllReduce 等价。有些系统利用这一分解进行优化，尤其是 FSDP：ReduceScatter 和 AllGather 可以与计算重叠，从而隐藏通信延迟。

#### Broadcast

如图 1.15 所示，Broadcast 将数据从 root rank 复制到其他所有 rank。初始时，只有 root rank 需要拥有数据；操作结束后，所有 rank 都具有相同数据。这是一对多通信，也是分布式系统中最简单的数据分发形式。

Broadcast 是分布式训练初始化的基础。训练开始时，rank 0 通常加载模型权重、优化器状态或检查点数据。这些数据必须分发到所有 rank，使每个进程从相同的模型参数出发。如果没有 Broadcast，每个 rank 都需要独立加载同一份数据，浪费 I/O 带宽和存储访问。Broadcast 确保各 rank 在状态同步的前提下开始训练。

![图 1.15：Broadcast 操作](assets/original/page-076-image-01.png)

**图 1.15：Broadcast 操作——从 root 向所有 rank 发送数据。** 图中以 rank 2 为 root；`in` 表示输入，`out` 表示输出，`out[i] = in[i]` 表示输出逐元素等于 root 的输入。

Broadcast 可用于分发从磁盘加载的模型权重、共享超参数（学习率、batch size、训练配置）、同步随机种子以实现可复现性，以及发送控制信号或标志来协调分布式执行。在自定义并行策略中，Broadcast 用于复制模型分片或同步流水线阶段之间的状态。

Broadcast 也是其他集合通信操作的构件。正如 AllReduce 小节所述，AllReduce 可以分解为 Reduce（将数据收集到 root），再接 Broadcast。

<!-- PDF page 77 -->

Broadcast 会将结果分发回所有 rank。不过，NCCL 将 AllReduce 优化为单个操作，因此比显式分成两步执行更高效。

```python
root = 0
if rank == root:
    tensor = torch.tensor([10.0, 20.0, 30.0], device=device)
else:
    tensor = torch.zeros(3, device=device)
# 广播后，所有 rank 都有 [10.0, 20.0, 30.0]
dist.broadcast(tensor, src=root)
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_broadcast.py
```

Broadcast 的通信成本随数据量变化，但与 rank 数量无关：无论 world size 多大，root 都发送相同数量的数据。因此，Broadcast 能够高效地将大型张量（例如模型权重）分发到大量 GPU，带宽开销由所有接收 rank 分摊。

#### Reduce

如图 1.16 所示，Reduce 执行与 AllReduce 相同的归约，但只有 root rank 接收结果，其他 rank 的缓冲区保持不变。这是一种多对一通信，数据从所有 rank 流向一个目的地。

当只有一个 rank 需要聚合结果时，Reduce 比 AllReduce 更高效。AllReduce 会将结果分发给所有 rank，因此需要额外的 Broadcast 步骤，而 Reduce 可以避免这一步。对于日志记录、检查点保存或决策等集中式操作，如果聚合数据只需由单个 rank 使用，这种方式能节约带宽并减少通信开销。

<!-- PDF page 78 -->

![图 1.16：Reduce 操作](assets/original/page-078-image-01.png)

**图 1.16：Reduce 操作——只将归约结果交给 root rank。** 图中 `in0`–`in3` 是四个 rank 的输入；rank 2 为 root，`out[i] = Σ(inX[i])` 表示对各 rank 的同位置元素求和。

Reduce 的主要用途是把所有 rank 的指标和统计量收集到 rank 0。训练过程中，每个 rank 在自己的数据分片上计算局部指标（loss、accuracy、梯度范数）。Reduce 聚合这些指标，使 rank 0 能够记录全局统计、保存包含聚合数值的检查点，或根据全局状态作出训练决策（早停、学习率调度）。其他常见用途包括收集各 rank 的验证结果、聚合性能分析数据，以及汇总错误次数或收敛指标，用于分布式监控。

与保证所有 rank 状态同步的 AllReduce 不同，Reduce 保持其他 rank 的缓冲区不变。因此，Reduce 结束后，只有 root rank 拥有聚合结果，其他 rank 仍保有原来的局部值。如果希望所有 rank 都获得结果，应使用 AllReduce，或在 Reduce 后执行 Broadcast。

```python
root = 0
tensor = torch.tensor([rank + 1, rank + 2, rank + 3], device=device)
dist.reduce(tensor, dst=root, op=dist.ReduceOp.SUM)
# 只有 root 拥有总和；其他 rank 不变
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_reduce.py
```

Reduce 后接 Broadcast 等价于 AllReduce。但 NCCL 将 AllReduce 优化为单个操作，因此比显式的两步序列更高效。仅当确实只需要单个 rank 获得聚合结果、无须再分发给其他 rank 时，才使用 Reduce。

### 关于原书通信语义的译注

> 上文保留了原书关于“非 root 缓冲区不变”和通信成本的表述。实际使用 API 时，不应把这些概述直接当作对所有后端、算法及网络拓扑的保证；尤其要区分操作的有效输出与中间缓冲区状态，以及每个 rank 的数据量与全网络通信量。本译文未通过运行来验证这些断言。

<!-- PDF page 79 -->

#### Gather

如图 1.17 所示，Gather 将所有 rank 的数据收集到 root rank。每个 rank 发送 N 个值，root 接收按 rank 索引顺序拼接的 `world_size × N` 个值。这是一种多对一通信，数据从所有 rank 流向单个目的地。

Gather 是 Scatter 的逆操作，是分布式训练中集中式操作的重要基础。与将收集到的数据发回所有 rank 的 AllGather 不同，Gather 只向 root 发送数据，因此当只有一个 rank 需要完整数据集时更高效。它尤其适用于 I/O、日志记录、检查点和集中式决策。

Gather 的主要用途是将所有 rank 的结果收集到 rank 0，以进行处理或保存。训练期间，每个 rank 会在本地数据分片上计算预测值、指标或中间结果。Gather 收集这些结果，使 rank 0 能够进行汇总、保存检查点、记录全局统计或执行集中式评估。其他常见用途包括收集验证预测以进行集成评估、汇集特征表示用于集中分析、收集所有 rank 的调试信息，以及聚合模型输出用于最终推理或服务。

![图 1.17：Gather 操作](assets/original/page-079-image-01.png)

**图 1.17：Gather 操作——将所有 rank 的数据收集到 root。** 图中 rank 2 为 root；`in0`–`in3` 的数据按 rank 顺序拼接为 `out`。图中公式 `out[Y·count + i] = inY[i]` 表示 rank Y 的第 i 个元素放在输出中相应的连续区间。

输出顺序是确定的：rank 0 的数据在前，随后是 rank 1，依此类推。重建分布式数据结构时，或下游处理依赖 rank 顺序时，这一顺序至关重要。root rank 必须预先分配输出列表，为各 rank 的贡献预留空间；非 root rank 则将输出列表参数设为 `None`。

<!-- PDF page 80 -->

```python
root = 0
input_tensor = torch.tensor([rank * 10 + 1, rank * 10 + 2], device=device)
if rank == root:
    output_list = [torch.zeros_like(input_tensor) for _ in range(world_size)]
    dist.gather(input_tensor, output_list, dst=root)
    # Root 拥有拼接后的全部数据
else:
    dist.gather(input_tensor, None, dst=root)
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_gather.py
```

Gather 的通信成本随数据量和 world size 增长。root rank 接收 `world_size × N` 个值，因此带宽需求随 rank 数量线性增长。对于大型数据集，rank 0 可能成为瓶颈。也正因如此，当所有 rank 都需要收集到的数据时，应优先采用 AllGather，由全部 rank 分担带宽负载。

#### Scatter

![图 1.18：Scatter 操作](assets/original/page-080-image-01.png)

**图 1.18：Scatter 操作——从 root 向所有 rank 分发数据。** 图中 rank 2 为 root，将 `in` 拆成 `out0`–`out3`。`outY[i] = inX[Y·count + i]` 表示 rank Y 接收 root 输入中的对应数据块。

如图 1.18 所示，Scatter 是 Gather 的逆操作。root rank 向所有 rank 分发数据，每个 rank 收到不同的数据块。这是一对多通信，由单个来源向多个目的地发送不同的数据。

当数据需要按 rank 划分时，Scatter 是分布式训练初始化的重要操作。Broadcast 将相同数据发给所有 rank，而 Scatter 将不同的数据块发给各 rank，实现每个 rank 处理数据集独立子集的数据并行。

<!-- PDF page 81 -->

这种方式尤其适合分发单个 rank 无法容纳的大型数据集，或者预先对数据分区，以便高效地执行分布式处理。

Scatter 的主要用途是把一个 rank 上的不同数据块分发给全部 rank，例如将大型数据集划分到多个 GPU。root rank 准备一个张量列表，每个 rank 对应一个张量。Scatter 分发这些张量，使 rank 0 收到第一块，rank 1 收到第二块，以此类推。其他常见用途包括在自定义并行策略中分发模型分片、将输入 batch 划分给各 rank 进行数据并行处理、分发各 rank 不同的配置参数，以及使用 rank 专属数据初始化分布式状态。

root rank 必须准备包含 `world_size` 个同形状张量的 `scatter_list`。每个 rank 接收与其索引对应的张量。非 root rank 不提供输入数据，应将 `scatter_list` 设为 `None`。所有 rank 都必须预先分配正确形状的 `output_tensor`，以接收各自的数据块。

```python
root = 0
if rank == root:
    scatter_list = [torch.tensor([r * 10 + 1, r * 10 + 2], device=device)
                    for r in range(world_size)]
output_tensor = torch.zeros(2, device=device)
if rank == root:
    dist.scatter(output_tensor, scatter_list=scatter_list, src=root)
else:
    dist.scatter(output_tensor, scatter_list=None, src=root)
# 每个 rank 收到自己的数据块
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_scatter.py
```

Scatter 的通信成本随数据量变化，但从 root 的角度看与 world size 无关：无论 rank 数量多少，root 发送的总数据量相同。不过，在实际数据划分中，Scatter 往往不如 `DistributedSampler` 高效，因为后者不要求先将所有数据加载到 rank 0 再分发。

<!-- PDF page 82 -->

#### ReduceScatter

![图 1.19：ReduceScatter 操作](assets/original/page-082-image-01.png)

**图 1.19：ReduceScatter 操作——先归约，再分发。** 各 rank 的输入都划成多个区间，相同区间在各 rank 间求和后，分别交给对应 rank；`out0`–`out3` 是分散后的归约结果。原图中的 `outY[i] = Σ(inX[Y·count + i])` 表示输出分片 Y 的元素来自各输入同一区间的求和。

如图 1.19 所示，ReduceScatter 将 Reduce 和 Scatter 合并：先在所有 rank 上执行归约，再将结果按大小相等的数据块分发。每个 rank 根据其索引获得不同的数据块。这是分片并行策略中的关键操作，可高效地同步梯度和分发参数更新。

ReduceScatter 是 Fully Sharded Data Parallel（FSDP）训练的基础。FSDP 将模型参数分片到各 rank，每个 rank 仅持有部分参数。反向传播期间，每个 rank 为自己的局部参数分片计算梯度。但由于参数已分片，必须先将所有 rank 的梯度归约，再重新分发，使每个 rank 使用对应的梯度块更新自己的参数分片。ReduceScatter 将这些操作高效地合为一步，避免单独执行 Reduce 和 Scatter 的开销。

每个 rank 的 ReduceScatter 输入由一个张量列表组成。列表中的每个张量对应一个分片，将与其他 rank 的对应分片一起归约。归约后，每个 rank 收到与其索引对应的结果块。这样，rank 0 获得归约结果的第一块，rank 1 获得第二块，依此类推，从而使分片与参数分布对齐。

在 FSDP 以及每个 rank 仅需要一部分归约结果的其他分片并行策略中，可使用 ReduceScatter。具体用途包括 FSDP 的梯度同步（归约梯度并分发分片）、优化后的参数更新分发、大模型训练中跨 micro-batch 的梯度累积，以及需要按分片归约的自定义分片策略。

<!-- PDF page 83 -->

```python
# 每个 rank 的输入大小为 world_size * N
input_list = [torch.tensor([rank * 10 + i, rank * 10 + i + 1], device=device)
              for i in range(world_size)]
input_tensor = torch.cat(input_list)
# 每个 rank 接收归约结果中的一块
output_tensor = torch.zeros(2, device=device)
dist.reduce_scatter(output_tensor, input_list, op=dist.ReduceOp.SUM)
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_reducescatter.py
```

ReduceScatter 的通信成本与 AllReduce 类似，但输出是分散的，而不是在各 rank 上复制。每个 rank 为归约发送 `world_size × N` 个值，并接收 N 个值（自己的分片）。因此，当只需要分片时，它比 AllReduce 更节省内存。ReduceScatter 后接 AllGather 等价于 AllReduce；一些系统使用这种分解进行优化，尤其是能够将这些操作与计算重叠的 FSDP。

#### AlltoAll

![图 1.20：AlltoAll 操作](assets/original/page-083-image-01.png)

**图 1.20：AlltoAll 操作——全互换通信。** 每个输入 `in0`–`in3` 包含发往不同 rank 的数据块；每个输出 `out0`–`out3` 则收集各发送方发给该接收方的数据块。图中 `outX[Y·count + i] = inY[X·count + i]` 表示接收方 X 从发送方 Y 取得发给自己的区间。

如图 1.20 所示，AlltoAll 是最通用的操作。每个 rank 向其他每个 rank 发送不同的数据。每个 rank 提供 `world_size` 个数据块，并从每个 rank 接收一块，共接收 `world_size` 块。这形成完整的全互换通信模式，各 rank 同时与其他所有 rank 交换数据。

AlltoAll 是最复杂、最通用的集合通信操作，可实现其他集合通信操作无法表达的复杂通信模式。AllGather 将所有 rank 的数据拼接起来，而 AlltoAll 则不同。

<!-- PDF page 84 -->

AlltoAll 允许每个 rank 为各个目标 rank 发送不同数据，形成针对各目标分别组织的通信模式。这种灵活性使其成为张量并行的重要操作：张量的不同部分需要按照特定模式在 rank 之间交换。

AlltoAll 的主要用途是张量并行：模型层被划分到各 rank，不同张量切片需要相互交换。例如，在列并行线性层中，每个 rank 持有权重矩阵的不同列切片。前向传播时，输入激活必须分发到各 rank（每个 rank 一片）；反向传播时，则必须收集并重新分发输出梯度。AlltoAll 能高效处理这些复杂交换模式。其他常见用途包括 Transformer 中的序列并行（交换序列块）、Mixture-of-Experts 中的专家并行（将 token 路由到不同专家），以及需要任意数据交换的自定义并行策略。

每个 rank 准备包含 `world_size` 个数据块的 `input_list`，其中 `chunk[i]` 发给 rank i。AlltoAll 结束后，各 rank 获得一个 `output_list`，其中 `output_list[i]` 是从 rank i 接收的数据。这在所有 rank 间形成完整的数据重排，可实现较简单集合通信操作无法完成的复杂通信拓扑。

```python
# 每个 rank 准备发给其他各 rank 的数据
input_list = []
for dst_rank in range(world_size):
    chunk = torch.tensor([rank * 100 + dst_rank * 10 + 1,
                          rank * 100 + dst_rank * 10 + 2], device=device)
    input_list.append(chunk)
# 每个 rank 接收来自所有 rank 的数据
output_list = [torch.zeros(2, device=device) for _ in range(world_size)]
dist.all_to_all(output_list, input_list)
```

运行示例：

```bash
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/demo_alltoall.py
```

AlltoAll 在所有集合通信操作中通信成本最高，因为每个 rank 都要向其他每个 rank 发送数据。总数据移动量为 `world_size² × chunk_size`，随 world size 呈二次增长。因此，大 world size 下 AlltoAll 的成本较高，通常只在通信模式无法通过较简单集合通信表达的张量并行及其他高级并行策略中选择性使用。

<!-- PDF page 85 -->

> **注意：AlltoAll 需要 NCCL**
>
> AlltoAll 需要 NCCL 后端，GLOO（CPU 后端）不支持它。如果使用 `--use_cpu` 时遇到错误，请切换到 GPU 模式。这一限制的原因是 AlltoAll 的复杂通信模式能从 NCCL 这样的 GPU 优化通信库中显著受益。

> 译注：本组集合通信示例及上述提示按原书保留。后端支持范围应结合具体 API 与版本确认，不将这一提示扩展为所有 AlltoAll 接口的通用结论。原书对 FSDP 局部梯度、列并行线性层和通信量的说明也作了简化，需与前述参数分片／梯度分片及计量口径区分。部分示例用整数输入配合默认浮点输出缓冲区，原书未统一说明 dtype；这些片段依赖进程组、设备及张量形状和类型等前提，本译文未将其改写为保证可直接运行的完整程序。

#### 选择正确的操作

什么时候应使用哪一种操作？对于梯度同步，AllReduce（图 1.13）是标准选择。包装模型后，DDP 会自动使用它，无须自己调用。如果需要从所有 rank 收集 embedding 或指标，可使用 AllGather（图 1.14）；它会让每个 rank 都获得其他所有 rank 的数据副本。

如果某个 rank 的数据需要发给所有其他 rank，Broadcast（图 1.15）是最简单的选择，可以将它理解为一对多通信。反过来，当所有 rank 都有数据，需要集中到一个 rank（通常是 rank 0）进行日志记录或保存时，使用 Gather（图 1.17）。Scatter（图 1.18）执行相反过程，将一个 rank 的不同数据块分发到所有 rank。

对于 FSDP 等分片并行策略，你会看到 ReduceScatter（图 1.19）和 AlltoAll（图 1.20）。ReduceScatter 将归约与分发结合起来，当各 rank 只需要结果的一个分片时很高效。AlltoAll 是最一般的情况：每个 rank 向其他各 rank 发送不同数据，这会出现在张量并行中。

多数情况下，你不会直接调用这些操作。DDP 在梯度同步时替你处理 AllReduce（图 1.13）；FSDP 在内部使用 ReduceScatter（图 1.19）和 AllGather（图 1.14）。但理解各操作的作用，有助于排查通信缓慢问题，或实现标准 API 尚未覆盖的自定义并行策略。

### DistributedDataParallel（DDP）

在各种分布式训练策略中，DDP 最容易理解和使用。它只需要对单 GPU 训练代码做少量修改，是开始使用分布式训练时最常见的选择。本节简要概述 DDP；[第 3 章](#chapter-03)会深入介绍其具体实现、优化技术和最佳实践。

<!-- PDF page 86 -->

DDP 包装模型，使之用于数据并行分布式训练。使用 DDP 包装后，PyTorch 自动在所有进程间同步梯度。每个进程根据本地数据计算梯度，DDP 在模型更新前对梯度求平均。

DDP 假设每个进程都持有完整模型副本。只有数据被划分：每个进程在不同数据子集上训练，但每个训练步骤结束后，所有进程都维护相同的模型参数。模型能放入单张 GPU 时，DDP 效果很好。对于更大的模型，FSDP（Fully Sharded Data Parallel）在 GPU 之间分片模型，同时仍使用数据并行。后续章节会介绍 FSDP，以及张量并行、流水线并行等其他策略。

使用 DDP 包装模型：

```python
from torch.nn.parallel import DistributedDataParallel as DDP
model = YourModel().cuda(rank)
model = DDP(model, device_ids=[rank])
```

包装后，模型的使用方式与单 GPU 训练完全相同。DDP 在 `loss.backward()` 期间处理同步。

### DistributedSampler

每个进程应当在不同数据上训练，因此需要 `DistributedSampler`。它划分数据集，使每个进程获得独立子集。没有它，所有进程会看到相同数据，失去分布式训练的意义。

```python
from torch.utils.data import DataLoader, DistributedSampler
sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,  # 进程总数
    rank=rank  # 当前进程的 rank
)
dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
```

在每个 epoch 开始时调用 `sampler.set_epoch(epoch)`，以保证跨 epoch 的数据打乱行为正确。

<!-- PDF page 87 -->

### 启动分布式作业

现代方式是使用 `torchrun`，由它自动处理进程创建：

```bash
torchrun --nproc_per_node=2 code/multi_gpu_ddp.py
```

这会在当前机器上启动两个进程。进行多节点训练时，还要指定 `--nnodes`、`--node_rank` 和 `--master_addr`。

这条命令使用了本章介绍的多个分布式原语：`init_process_group()` 建立通信，`barrier()` 同步数据集下载，`DistributedSampler` 划分数据；DDP 则在 `loss.backward()` 期间通过内部的 `allreduce()` 同步梯度。

本章介绍了分布式 AI 系统的资源估算、决策框架和实践示例。核心思路很简单：先估算需求，再判断是否真正需要分布式系统。不要预先假定需要分布式，而应先计算内存和计算需求，检查模型是否放得下，再考虑分布式方案。

现在，我们已经理解何时以及为何使用分布式系统，还需要理解承载它们的硬件。下一章将探讨 GPU 硬件、网络拓扑，以及使分布式 AI 成为可能的基础并行策略。理解这些基础，对于有依据地选择分布式方案至关重要。

## 代码摘要

- `torch.distributed`：PyTorch 分布式计算的核心模块，用于训练和推理。
- `dist.init_process_group()`：使用 NCCL、Gloo 等后端初始化分布式通信进程组。
- `dist.all_reduce()`：对所有 rank 的张量应用 sum、max、min 等归约，并将结果存入所有 rank。
- `dist.all_gather()`：从所有 rank 收集张量，并在所有 rank 上拼接结果的集合通信操作。
- `dist.broadcast()`：将一个张量从源 rank 广播到其他所有 rank。
- `dist.reduce()`：将所有 rank 的张量归约到单个目标 rank（通常是 rank 0）。
- `dist.gather()`：将所有 rank 的张量收集到单个目标 rank。

<!-- PDF page 88 -->

- `dist.scatter()`：将源 rank 的张量列表分发到其他所有 rank。
- `dist.reduce_scatter()`：对所有 rank 的张量归约，再将结果分发到各 rank。
- `dist.all_to_all()`：使每个 rank 向其他各 rank 发送不同的数据块。

## 参考资料

1. 波浪号（`~`）表示参数量为近似值。许多大型模型是闭源模型，其准确参数量并未公开。这些近似值是根据模型架构、训练成本及行业估计推断的。
2. Wu，"The LLM Parameter Lie"，Summer in Charlotte（日记），2026 年 6 月 7 日。<https://wu-99.com/diary/20260607.html#the-llm-parameter-lie>。讨论 MoE 的总参数量与激活参数量、不可靠的回归探测方法、业界对前沿闭源模型的估计（GPT-4 总参数约 1.76T，Claude Opus 4.x 为约 5T 的 MoE，GPT-5/Gemini 3.1 约处于 2T–5T 区间），以及 Claude Mythos 5 作为首个公开讨论的约 10T 级模型（每个 token 激活约 800B–1.2T 参数）。
3. SemiAnalysis，"GPT-4 Architecture, Infrastructure, Training Dataset, Costs, Vision, MoE"，2023；Epoch AI，"Compute Trends Across Three eras of Machine Learning"，2023。
4. Epoch AI，"Trends in GPU price-performance"，2024；SemiAnalysis，"The Cost of Training Large Language Models"，2023；OpenAI，"GPT-4 Technical Report"，2023。
5. Llama 4 in vLLM：<https://blog.vllm.ai/2025/04/05/llama4.html>。
6. 训练估算假设使用 Adam 优化器及中等 batch size。实际值随模型架构、序列长度和 batch size 而变化。
7. AllReduce 是分布式训练中最常用的集合通信操作。

## 练习

### 初始化进程组

实现一个初始化分布式进程组的函数，并进行适当的错误处理。

要求：

- 函数签名：`setup_distributed(rank, world_size, backend='nccl')`。
- 使用 `torch.distributed.init_process_group()` 初始化进程组。
- 为当前 rank 设置 CUDA 设备：`torch.cuda.set_device(rank)`。
- 对 CUDA 不可用的情况添加错误处理。

<!-- PDF page 89 -->

- 成功时返回 `True`，否则返回 `False`。
- 打印包含 `rank` 和 `world_size` 的初始化成功消息。

测试你的函数：

```python
import torch.distributed as dist
import os

# 从环境变量模拟 rank 和 world_size
rank = int(os.environ.get('RANK', 0))
world_size = int(os.environ.get('WORLD_SIZE', 1))
if setup_distributed(rank, world_size):
    print(f"Rank {rank}/{world_size} initialized successfully")
    dist.destroy_process_group()
```

### 手动实现 AllReduce

使用 AllReduce 实现手动梯度平均函数，模拟 DDP 内部的工作方式。

要求：

- 函数签名：`average_gradients(model, world_size)`。
- 遍历模型中的全部参数。
- 对每个 `requires_grad=True` 的参数，使用 `dist.all_reduce()` 和 `op=dist.ReduceOp.SUM`，对所有 rank 的梯度求和；将梯度除以 `world_size` 得到平均值。
- 处理梯度为 `None` 的情况，跳过这些参数。

测试你的函数（代码跨原 PDF 第 89–90 页）：

<!-- PDF page 90 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist

# 创建一个简单模型
model = nn.Linear(10, 1).cuda()
loss_fn = nn.MSELoss()
# 前向与反向传播
x = torch.randn(32, 10).cuda()
y = torch.randn(32, 1).cuda()
output = model(x)
loss = loss_fn(output, y)
loss.backward()
# 在各 rank 间对梯度求平均
average_gradients(model, world_size=2)
# 验证梯度已平均（all_reduce 后各 rank 应相同）
print(f"Gradient on rank {rank}: {model.weight.grad}")
```

### 带验证的 Broadcast

实现一个函数，将张量从 rank 0 广播到其他所有 rank，并验证结果。

要求：

- 函数签名：`broadcast_and_verify(tensor, root=0)`。
- 当前 rank 是 root 时，创建或使用提供的张量。
- 当前 rank 不是 root 时，创建一个形状相同的全零张量。
- 使用 `dist.broadcast()` 将 root 的数据发送到所有 rank。
- 广播后验证各 rank 的数据完全相同。
- 返回广播后的张量，以及表示验证是否通过的布尔值。

测试你的函数（代码跨原 PDF 第 90–91 页）：

<!-- PDF page 91 -->

```python
import torch
import torch.distributed as dist
rank = dist.get_rank()
world_size = dist.get_world_size()
if rank == 0:
    # Root rank 创建数据
    data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device='cuda')
else:
    data = None
result, verified = broadcast_and_verify(data, root=0)
print(f"Rank {rank}: {result}, Verified: {verified}")
```

> 译注：上一题的原始测试在非 root rank 上传入 `None`，但要求创建同形状接收张量；题目未规定形状及数据类型等元数据如何获得。这里保留该输入与要求，将元数据约定留给练习实现，不提供解答。各练习测试片段还依赖相应的进程组初始化、设备设置及启动环境，不是可逐段独立运行的完整程序。

### DistributedSampler 包装类

为 `DistributedSampler` 创建一个包装类，自动处理 epoch 设置。

要求：

- 类名：`AutoEpochDistributedSampler`。
- 继承 `torch.utils.data.distributed.DistributedSampler`。
- 重写 `__iter__()`，使用内部 epoch 计数器自动调用 `set_epoch()`。
- 添加 `reset()` 方法，重置 epoch 计数器。
- 添加 `get_epoch()` 方法，返回当前 epoch 编号。
- 每次调用 `__iter__()` 时，采样器都应递增 epoch 计数器。

测试你的函数（代码跨原 PDF 第 91–92 页）：

<!-- PDF page 92 -->

```python
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist
# 模拟数据集
class DummyDataset(Dataset):
    def __init__(self, size=100):
        self.data = list(range(size))
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

dataset = DummyDataset(100)
sampler = AutoEpochDistributedSampler(
    dataset,
    num_replicas=world_size,
    rank=rank
)
dataloader = DataLoader(dataset, batch_size=10, sampler=sampler)
# 遍历 epoch；epoch 应自动递增
for epoch in range(3):
    for batch in dataloader:
        pass  # 处理 batch
    print(f"Epoch {sampler.get_epoch()} completed")
```

### 梯度同步计时

编写脚本，测量使用 AllReduce 同步梯度所需的时间。

要求：

- 函数签名：`measure_sync_time(model, num_iterations=10)`。
- 创建参数量可配置的模型。
- 执行前向和反向传播。
- 对全部梯度的 `dist.all_reduce()` 操作计时。
- 返回平均同步耗时，单位为毫秒。
- 测试不同模型大小（1M、10M、100M 参数）和不同 world size。
- 打印结果，说明同步时间如何随模型大小和 world size 变化。

测试你的函数（代码跨原 PDF 第 92–93 页）：

<!-- PDF page 93 -->

```python
import torch
import torch.nn as nn
import time
import torch.distributed as dist

def create_model(num_params):
    """创建一个参数量约为 num_params 的简单模型。"""
    # 使用简单线性层近似给定参数量
    layers = []
    # 粗略计算：对于 Linear(in, out)，参数量 = in * out + out
    # 此处经过简化，请按需调整
    return nn.Sequential(
        nn.Linear(1000, num_params // 2000),
        nn.ReLU(),
        nn.Linear(num_params // 2000, 10)
    ).cuda()

model_sizes = [1e6, 10e6, 100e6]  # 1M、10M、100M 参数
for size in model_sizes:
    model = create_model(int(size))
    sync_time = measure_sync_time(model, num_iterations=10)
    print(f"Model size: {size/1e6:.1f}M params, "
          f"Avg sync time: {sync_time:.2f} ms, "
          f"World size: {dist.get_world_size()}")
```

> 译注：上一题的 `create_model` 是原书给出的近似示例，并未严格生成标签所称的 1M、10M、100M 参数。令 `h = num_params // 2000`，所示两层线性层（含偏置）的参数总数为 `1011 * h + 10`；因此打印的 `Model size` 是传入的目标大小，而非实测参数量。原代码及测试要求均保留，计时函数仍由读者实现。

## 预期学习成果

完成这些练习后，你应该能够：

- 计算不同模型大小和精度下的内存需求。
- 正确初始化分布式进程组。
- 理解 DDP 中梯度同步的工作方式。
- 有效使用 AllReduce、Broadcast 等集合通信操作。
- 使用 DistributedSampler 进行数据划分。
- 测量和分析分布式训练中的通信开销。

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按照页面上的步骤操作。

![原书资源解锁二维码](assets/original/page-093-image-01.png)

![立即解锁（UNLOCK NOW）](assets/original/page-093-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。


<a id="chapter-02"></a>

<!-- PDF page 94 -->
# 第2章 GPU硬件、网络与并行策略

*理解分布式AI的硬件拓扑与并行策略*

> 创新不仅关乎芯片，还关乎整个技术栈。
>
> ——黄仁勋（Jensen Huang）

## 计算能力：AI集群与指标

第1章已经说明，分布式AI为何必不可少：模型已超出单块GPU的容量，模型需求与硬件能力之间的计算差距仍在扩大。现在需要理解使分布式训练成为可能的硬件基础。在深入探讨GPU之前，先退一步看看我们究竟在构建什么：能够提供巨大计算能力的AI集群。这里的数字很重要——训练700亿参数模型时，使用的并非只是几块GPU，而是在协调数百乃至数千块GPU。它们的连接方式决定训练任务究竟需要几天还是几周才能完成。

### 什么是计算能力？

计算能力，或称计算容量（compute capacity），衡量系统每秒能执行多少次运算。对于AI工作负载，我们关心每秒浮点运算次数（FLOPS）。其数量级呈指数增长：H200这样的现代单块GPU在FP16下能够提供约1,000 TFLOPS（teraFLOPS，即每秒10¹²次运算）。包含1,000块此类GPU的集群大约提供1,000 PFLOPS（petaFLOPS，即每秒10¹⁵次运算），也就是1

<!-- PDF page 95 -->
EFLOPS（exaFLOPS，即每秒10¹⁸次运算）：

**1,000块GPU × 1,000 TFLOPS = 10⁶ TFLOPS = 1,000 PFLOPS = 1 EFLOPS。**

不过，仅看FLOPS数字并不能说明全部情况。峰值吞吐率取决于计算精度：传统高性能计算（HPC）使用FP64；FP32是训练的基准精度；现代AI训练使用FP16/BF16；推理与量化使用FP8及更低精度（参见第1章的精度格式表）。当有人说“这个集群可以提供500 PFLOPS”时，要追问是在什么精度下：HPC集群可能报告FP64性能，而AI集群报告FP16或BF16性能。同一套硬件会因测量格式不同而呈现截然不同的数字。

AI计算需求的增长令人惊叹。根据工作负载和模型扩展情况，大语言模型所需的计算资源可能在几年内增长数个数量级，而同期硬件能力仅增长约3倍。这一差距使分布式训练不再是可选方案，而是在合理时间内训练现代模型的唯一途径。

如图2.1所示，模型内存需求呈指数增长，单块GPU的显存容量却增长得较为缓慢。不断扩大的差距意味着，要在合理时间内训练现代大规模模型，分布式训练不仅有益，而且必不可少[1]。

![图2.1：GPU显存容量与模型内存需求](assets/original/page-095-image-01.png)

*图2.1：GPU显存容量与模型内存需求。*

> 图中文字：Year为年份（2020—2026），Memory (GB)为内存容量（GB，对数刻度）。红色三角线为“前沿模型估计值，含未披露模型（约数，BF16）”；黄色方块虚线为“开放权重代表模型（BF16）”；蓝色圆点线为“主流单GPU HBM（A100/H100/H200/B200）”；红色阴影为“内存缺口（需要分布式训练）”。图中参数标注为GPT-3（175B）、MT-NLG（530B）、PaLM（540B）、Gemini-1（1.6T）、GPT-4V（约1.8T）、GPT-5（约2T）、Claude Mythos 5（约10T）；开放权重曲线标有GPT-2（1.5B）、GPT-J（6B）、BLOOM（176B）、Grok-1（314B）、LLaMA 3（405B）、DeepSeek-V3（671B）、DeepSeek-V4-Pro（1.6T）。B表示十亿，T表示万亿。
>
> 译注：名称和参数规模均按原图保留，未披露模型的估计值不应视为已经公开确认的事实。图例采用BF16权重口径，不等于包含梯度、优化器状态和激活值的完整训练显存需求。

<!-- PDF page 96 -->
### 为什么需要集群？

对于现代AI工作负载，单块GPU即便是高端型号也不够。700亿参数、采用FP16权重的模型，仅存储模型就需要约140 GB。加上梯度、优化器状态和激活值，每个训练步需要超过500 GB，超出了任何单块GPU所能容纳的容量。

集群是一组通过高速网络连接、作为单一系统协同工作的计算机（节点）。每个节点通常配备多块GPU、CPU、内存和存储。关键在于，通过协调多个节点上的工作，可以：

- **扩展内存容量**：将模型参数、梯度和优化器状态分布到多块GPU上。
- **扩展计算能力**：通过并行处理，处理更大的批次或加快训练。
- **扩展存储容量**：处理单台机器无法容纳的数据集。

![图2.2：AI集群](assets/original/page-096-image-01.png)

*图2.2：AI集群。Node 1、Node 2分别为节点1、节点2；CPU为中央处理器，GPU为图形处理器。每个节点内的GPU0至GPU7通过NVSwitch互连，节点间通过InfiniBand连接；省略号代表未逐一画出的组件。*

如图2.2所示，AI集群由多个节点组成，每个节点包含多个CPU和GPU（现代系统通常每个节点8块GPU）。节点内，GPU通过NVSwitch连接，以NVLink速度提供全互连能力：Ampere至Hopper系统中，每块GPU为300—900 GB/s；Blackwell B200最高为1.8 TB/s。所有数字均指每块GPU的双向聚合带宽。节点间，GPU通过InfiniBand等高速网络（每条链路200—400 Gb/s）通信，从而支持整个集群上的分布式训练和推理。这种架构能够协调所有可用资源上的工作。

图中的集群展示了如何通过将模型参数、梯度和优化器状态分布到GPU上来扩展内存容量，以及如何通过在节点间并行处理工作负载来扩展计算能力。每个节点都是独立服务器，拥有自己的CPU、内存和存储；高速网络连接（节点内的NVSwitch、

<!-- PDF page 97 -->
节点间的InfiniBand）则使它们能够作为统一系统共同处理大规模AI工作负载。

集群并非新事物——高性能计算（HPC）使用集群已有数十年。AI的不同之处在于通信模式。HPC工作负载通常进行规模较大、频率较低的数据交换；AI训练则频繁进行规模较小的交换（每步同步梯度），这使网络带宽和延迟至关重要。第8章将讨论如何在SLURM管理的集群上运行分布式训练任务。

### AI集群：为训练与推理而构建

AI集群是专门面向AI工作负载设计的集群。与处理多种工作负载的通用云数据中心不同，AI集群针对深度学习的独有特点进行了优化。

对于训练，AI集群需要：

- **高带宽互连**：每个训练步都要同步梯度。通信缓慢时，GPU就会闲置并等待梯度。节点内采用NVLink（Ampere至Hopper每块GPU为300—900 GB/s，Blackwell B200最高1.8 TB/s）、节点间采用InfiniBand（每条链路200—400 Gb/s）是标准配置。
- **较大的总内存容量**：模型参数、梯度和优化器状态分片存储在多块GPU上。即使采用FSDP等技术（见第4章），700亿参数模型也可能仅为了装入显存就需要8—16块GPU。
- **高速存储**：训练数据集很大（ImageNet为150 GB，文本数据集可能达到TB级）。需要节点间可用的高速并行文件系统或对象存储，每个节点还需要高速本地NVMe存储（见下文CPU配套说明）。

对于推理，需求有所不同（见第6章和第9章）：

- **更低延迟的网络**：训练关注带宽，推理关注延迟。用户期望毫秒级而非秒级响应。
- **高效利用内存**：注意力机制的KV缓存可能消耗大量内存。需要在缓存大小（支持更长上下文）和内存限制之间取得平衡。
- **负载均衡**：推理负载具有突发性，需要高效地将请求路由到不同GPU，并处理流量高峰。

硬件拓扑——节点内GPU如何连接、节点间如何连接——直接影响哪些并行策略能够奏效。所有GPU都通过NVSwitch连接（全互连）的集群可以有效使用张量并行；GPU仅通过PCIe连接的集群则难以高效运行通信密集型策略。

<!-- PDF page 98 -->
### AI集群的关键指标

评估或优化AI集群需要具体指标。单纯的FLOPS数字只是宣传，真正重要的是使用硬件的效率。以下才是实际重要的指标。

**模型FLOPS利用率（Model FLOPS Utilization，MFU）**是衡量训练效率最重要的指标。它衡量实际使用了硬件峰值FLOPS的百分之几：

**MFU =（每次迭代的模型FLOPs / 迭代时间）/ 峰值FLOPS**

MFU能够帮助判断工作负载是受计算能力限制，还是受其他因素限制。针对大模型，优化良好的集群可能达到40%—60%的MFU。若MFU较低（例如20%），很可能遇到内存带宽限制、通信瓶颈或低效的内核启动。

在H100 GPU上训练700亿参数Transformer模型时，可能得到：

- 每次迭代的理论浮点运算量：约860 TFLOP（取决于批大小、序列长度）。
- 迭代时间：约2.0秒。
- 每秒实际运算吞吐率：约860 TFLOP / 2.0 s ≈ 430 TFLOPS。
- H100峰值FLOPS：约989 TFLOPS（BF16）。
- MFU：430/989 ≈ 43%。

这落在许多团队针对大模型追求的40%—60%区间。如果MFU低得多（例如20%），很可能遇到内存带宽限制、通信开销，或批大小太小而无法让GPU保持忙碌。

也可以对自己的训练任务进行同样检查。先计算每步处理多少token：单块GPU上通常等于微批大小乘以序列长度；若要计算整个集群，再乘以数据并行度。对于稠密Transformer，前向和反向合计，每个token的FLOP数可以近似估为参数量的6倍[2]。训练器日志给出每步耗时；将这些FLOP数除以实际经过的秒数，再除以数据手册中对应训练精度的峰值矩阵乘法速率。H100训练采用BF16或FP16时，应使用相应数字，而不是宣传页中的FP8性能。上述700亿参数的例子，就是把这些量代入同一条计算式。

> 译注：MFU的运算量和峰值算力必须采用同一统计范围。上例以单块H100的峰值为分母，约860 TFLOP也须理解为与之相匹配的工作量；统计多GPU任务时，应使用参与计算的GPU总峰值算力。原文未给出示例的批大小、序列长度或GPU数量。

**线性扩展效率**衡量性能随集群规模扩展的程度：

**线性扩展效率 = 多GPU吞吐量 /（单GPU吞吐量 × GPU数量）**

<!-- PDF page 99 -->
完美扩展时，该值为1.0（100%）。实际中，优化良好的集群通常为0.7—0.9。如果扩展效率低于0.5，说明存在通信瓶颈。

**GPU利用率**更简单，指GPU花在计算而非等待上的时间百分比。可以使用以下命令查看：

~~~bash
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
~~~

较高的利用率（90%以上）是好事，但无法告诉你是否使用了正确的内核，或通信是否阻塞了计算。MFU更具参考价值。

**通信效率**衡量网络带宽的利用程度：

**通信效率 = 实际带宽 / 理论带宽**

对于InfiniBand HDR（200 Gb/s），实际带宽可能达到180 Gb/s，对应90%的效率。若效率较低，可能存在拓扑问题、丢包或通信模式不理想等情况。

**吞吐量（每秒样本数或每秒token数）**是衡量训练速度时关心的指标，有两种测量方式：

**集群吞吐量**（所有GPU每秒处理的token总数）：

**Throughput_cluster =（全局批大小 × 序列长度）/ 总训练时间**

**单GPU吞吐量**（每块GPU每秒处理的token数）：

**Throughput_per_GPU =（全局批大小 × 序列长度）/（总训练时间 × GPU数量）**

吞吐量越高越好，但要兼顾收敛性：更大的批次可能使每次迭代训练更快，却需要更多迭代才能收敛。

> 译注：两式按原文保留“总训练时间”。分子表示单个全局批次的token数时，分母应对应处理该批次的时间；若分母为多步或完整训练的总耗时，分子也应是同一时间区间内的token总数。低扩展效率不能单独证明瓶颈必然来自通信；nvidia-smi利用率也不等于峰值算力利用率。

**资源利用情况**进一步细分时间花在何处：

- **GPU计算时间**：实际执行矩阵乘法。
- **内存传输时间**：在CPU与GPU之间，或GPU之间移动数据。
- **通信时间**：梯度同步、AllReduce操作。
- **空闲时间**：等待数据、同步或其他瓶颈。

优化良好的集群会将70%—80%的时间用于计算、10%—20%用于通信，并尽量减少空闲时间。

<!-- PDF page 100 -->
**能源效率**对于大型集群很重要。每瓦FLOPS衡量计算能效：

**FLOPS/Watt = 总FLOPS / 总功耗**

H100在FP16下大约提供1.4 TFLOPS/Watt。该值越高越好，意味着以相同电费获得更多计算能力。

**PUE（Power Usage Effectiveness，电能使用效率）**衡量数据中心能效：

**PUE = 设施总功率 / IT设备功率**

PUE为1.0意味着所有电力都用于IT设备（现实中不可能做到）。实际数据中心可达到1.2—1.5。该值越低越好，意味着用于冷却和辅助开销的电力越少。

运行持续一周的训练任务时，**可靠性指标**很重要：

- **MTBF（Mean Time Between Failures，平均故障间隔时间）**：系统故障之间的平均时间。10,000块GPU的集群可能每隔几小时就会发生故障。
- **可用性**：系统正常运行的时间百分比。生产集群目标为99%以上。
- **MTTR（Mean Time To Recovery，平均恢复时间）**：从故障中恢复所需的平均时间。良好的集群应在几分钟内恢复，而不是数小时。

**通信延迟**对于分布式训练至关重要。AllReduce延迟应为：

- **节点内（NVLink）**：典型梯度大小下，小于1 ms。
- **节点间（InfiniBand）**：节点间通信小于5 ms。
- **P99延迟**：第99百分位延迟比平均值更重要，一个慢节点可能拖住整个训练任务。

对集群进行基准测试时，应在不同规模下测量这些指标：8块、64块、512块、2,048块GPU。随规模增大而下降的指标（如线性扩展效率或通信效率）能够帮助定位瓶颈。

> 译注：本节效率范围、故障间隔和AllReduce延迟均保留原书经验描述。AllReduce耗时依赖消息大小、GPU数量、算法和拓扑，不能脱离这些条件将1 ms或5 ms作为通用验收阈值。

有了这些基础，接下来考察让集群运转的硬件组件。先从协调整个系统的CPU开始，再介绍承担实际计算的GPU，随后讨论其他加速器、互连技术，最后说明如何根据集群拓扑选择并行策略。

<!-- PDF page 101 -->
## 中央处理器（CPU）

虽然GPU承担分布式训练中繁重的计算，CPU仍发挥关键的辅助作用。理解CPU架构有助于优化数据加载、管理GPU协同，以及排查性能瓶颈。

### CPU架构基础

CPU基于冯·诺依曼架构构建：中央处理器包含算术逻辑单元（ALU）、控制单元（CU）和存储单元（寄存器）。GPU针对吞吐量优化，而CPU针对延迟优化：借助复杂控制逻辑，实现快速的单线程执行。

关键区别在于，CPU将大部分芯片面积用于控制逻辑和缓存，而不是计算单元。现代CPU可能有8—64个核心，每个核心都具有复杂的乱序执行、分支预测和多级缓存。GPU则拥有数千个针对并行负载优化的简单核心。

分布式训练中，CPU负责：

- **数据加载与预处理**：读取磁盘、解码图像、对文本分词。
- **任务协调**：启动GPU内核、管理进程组、处理通信。
- **系统管理**：内存分配、进程调度、网络协议栈。

若CPU成为瓶颈，GPU就会闲置并等待数据。数据加载流水线之所以重要，原因就在这里：必须有足够的CPU核心和高速存储，才能持续向GPU提供数据。

<!-- PDF page 102 -->
### CPU与GPU的交互

![图2.3：CPU与GPU的交互](assets/original/page-102-image-01.png)

*图2.3：CPU与GPU的交互。Control: CUDA Kernels意为“控制：CUDA内核”，箭头从CPU指向GPU；Data: Memory Transfers意为“数据：内存传输”，双向箭头表示数据往返；PCIe Gen4/5指第4/5代PCIe连接。*

运行分布式训练时，会发生：

1. **CPU启动GPU内核**：在CPU上运行的Python代码调用PyTorch，由其生成CUDA内核。CPU通过PCIe将它们发送给GPU。
2. **CPU管理内存**：CPU分配GPU显存，将数据从CPU RAM传到GPU显存，并协调多GPU通信。
3. **CPU处理通信**：多节点训练中，CPU进程处理网络通信（InfiniBand、以太网），并配合NCCL完成GPU集合通信。

如图2.3所示，CPU与GPU之间的PCIe连接往往是瓶颈。PCIe Gen 4 x16每个方向约31.5 GB/s（双向约63 GB/s）；GPU之间的NVLink在Ampere至Hopper系统中每块GPU为300—900 GB/s（Blackwell B200最高1.8 TB/s），为双向聚合带宽。因此应让GPU通过NVLink直接通信，而不是经CPU中转。

> 译注：以上是原书的概念性描述。启动内核不意味着每次都由CPU重新生成并传输内核代码；CPU协调通信也不意味着通信数据必然经CPU内存中转。具体数据路径取决于硬件和通信后端。

### NUMA与CPU亲和性

现代服务器具有多个CPU插槽（NUMA节点）。每个插槽有自己的内存控制器和PCIe通道。连接到不同插槽的GPU具有不同的内存访问模式。

<!-- PDF page 103 -->
可以检查NUMA拓扑：

~~~bash
numactl --hardware
~~~

分布式训练应尽量让进程与其GPU位于同一NUMA节点，以降低内存访问延迟。PyTorch不会自动完成这一点；可能需要手动设置CPU亲和性，或在启动任务时使用numactl。

### 分布式训练对CPU的要求

对于典型的8 GPU服务器：

- **CPU核心数**：每块GPU至少需要2—4个CPU核心用于数据加载和协调。8 GPU系统至少应有16—32个CPU核心。
- **内存**：用于数据暂存的CPU RAM应为GPU显存总量的1.5—2倍。配备8 × 80 GB GPU时，CPU RAM至少应为1 TB。
- **PCIe通道数**：每块GPU需要PCIe x16。8 GPU系统需要128条PCIe通道，通常意味着使用双插槽CPU（AMD EPYC或Intel Xeon）。
- **NVMe存储**：8 GPU训练节点的本地NVMe聚合顺序读取速度应以约10—20 GB/s为目标（例如2—4块PCIe Gen4/Gen5硬盘，通常组成RAID-0），以免数据加载器和检查点I/O使GPU停顿。TB级数据集通常位于集群并行文件系统；本地NVMe对节点缓存和临时工作空间仍然重要。

CPU不必是最新一代，因为实际计算并不由它承担。但它需要足够的核心数和PCIe带宽，才能让GPU持续忙碌。现在转向承担繁重计算的组件：GPU。

## 图形处理器（GPU）

构建分布式训练系统时，GPU架构很重要。NVIDIA自2010年以来一直在迭代GPU设计，每代变化都会影响训练流水线的设计。以下介绍实际可能遇到的GPU所需了解的知识。

### 理解GPU的内存与计算架构

GPU为吞吐量而非低延迟而构建。CPU针对快速单线程执行优化，而GPU集成数千个简单核心，并优先考虑高带宽内存访问。训练大模型时，这种设计会带来收益，但也意味着需要以不同方式思考内存和计算。

<!-- PDF page 104 -->
内存层次结构十分重要。寄存器最快，但容量极小。共享内存（L1缓存）很快，但容量有限。L2缓存位于共享内存与设备DRAM之间，设备DRAM是GPU的主要显存。当出现“内存不足”（out of memory）错误时，通常是设备DRAM已满，而非缓存已满。

![图2.4：GPU内存层次结构](assets/original/page-104-image-01.png)

*图2.4：GPU内存层次结构。*

| 图中层级 | 容量 | 带宽 | 延迟 |
| --- | --- | --- | --- |
| Registers：寄存器 | 约256 KB/SM | 大于100 TB/s | 约1个周期 |
| L1 / Shared Memory：L1缓存／共享内存 | 约128 KB/SM | 约20 TB/s | 约30个周期 |
| L2 Cache：L2缓存 | 40—96 MB | 约5 TB/s | 约200个周期 |
| VRAM (HBM/GDDR)：显存（HBM/GDDR） | 16—80+ GB | 1—3.5 TB/s | 400—800个周期 |

> 图中文字说明：SM为流式多处理器，Latency为延迟。图左侧双向箭头配合“Latency ↑”标示延迟维度，各层级的具体延迟见表中周期数及下文解释。数值逐项保留自原图，不代表某个型号的统一规格。译注：L1缓存与共享内存是不同机制，原文将二者并列或括注表述，不表示两者完全相同。

如图2.4所示，GPU内存层次结构有多个层级，各具不同特点：寄存器带宽最高、延迟最低，但容量很小；L1／共享内存在每个流式多处理器（SM）上提供快速访问，容量有限；L2缓存提供较大的共享缓存，带宽适中；VRAM（HBM/GDDR）容量最大，但相对较小的存储层级，其延迟更高、带宽更低。这反映了内存设计的根本权衡：更高带宽和更低延迟以更小容量为代价，更大容量则需接受更高延迟和更低带宽。

容易让人困惑的一点是：内存带宽往往比计算能力更早成为瓶颈。如果内核受内存限制，增加计算能力并无帮助。可以通过性能剖析识别：若GPU利用率低，而内存带宽已用满，则工作负载受内存限制。

要了解所用硬件，可以检查GPU规格：

~~~bash
nvidia-smi \
  --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max \
  --format=csv
~~~

<!-- PDF page 105 -->
下面是在不同系统上可能看到的结果。首先是有8块GPU的H200系统：

~~~console
$ nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
name, memory.total [MiB], pcie.link.gen.max, pcie.link.width.max
NVIDIA H200, 143771 MiB, 5, 16
NVIDIA H200, 143771 MiB, 5, 16
...
~~~

这表示PCIe Gen 5、16条通道，每个方向约64 GB/s。再与消费级RTX 4090比较：

~~~text
NVIDIA GeForce RTX 4090, 24564 MiB, 4, 16
~~~

PCIe Gen 4同样有16条通道，但每个方向只有约31.5 GB/s（双向约63 GB/s）。GPU通过PCIe与CPU通信，但多GPU通信需要更快的连接。

PCIe只是其中一部分。多GPU通信需要NVLink——直接连接GPU、完全绕过CPU的链路。查看系统实际连接可运行：

~~~bash
nvidia-smi topo -m
~~~

命令显示拓扑矩阵。输出可能相当密集，以下是应关注的内容。

GPU之间若显示NV18、NV12或NV4，说明具有NVLink连接。这是好事：这些连接在Ampere至Hopper系统中每块GPU提供300—900 GB/s的双向聚合带宽（Blackwell B200最高1.8 TB/s），远快于PCIe。配置良好的DGX或HGX系统中，所有GPU经由NVSwitch通过NVLink互连，意味着每块GPU都能以全速与其他任意GPU通信。

GPU之间若显示PIX或PXB，则只通过PCIe连接。这能工作，但会更快遇到带宽限制。还可能看到NODE或SYS，原文称这意味着连接跨越NUMA边界，也是减速因素。

> 译注：原文将NODE和SYS一并解释为跨NUMA边界。NODE实际表示跨越同一NUMA节点内的PCIe主桥；SYS表示还需跨越NUMA节点之间的互连。NV后面的数字表示绑定的NVLink链路数，不宜仅凭标记直接套用全部代际的带宽范围。

下面是带NVSwitch的H200系统的实际示例。所有8块GPU两两之间都显示NV18连接：

~~~text
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18
~~~

<!-- PDF page 106 -->
这是理想配置。每块GPU都能以NVLink速度与其他任意GPU通信。普通服务器可能有一些GPU仅以PIX或PXB连接，意味着通过PCIe通信。这仍然可用，但对通信密集操作，应更谨慎地选择配对的GPU。

还要注意CPU亲和性列。GPU 0—3可能位于NUMA节点0，GPU 4—7位于NUMA节点1。进行多节点训练时，应尽量让进程位于同一NUMA节点，因为跨NUMA通信增加延迟。

### 关键架构里程碑

**截至Pascal（2016年）**：Fermi和Pascal奠定了CUDA和多GPU系统早期NVLink的基础，如今的生产AI集群中已不太可能见到它们。

**Volta和Ampere（2017—2020年）**：Volta引入Tensor Core；A100（Ampere）增加TF32/BF16、NVLink 3.0（每块GPU 600 GB/s）和NVSwitch。A100在推理和较早建设的训练集群中仍然常见，但新建大规模训练系统已转向更新产品。

**Hopper（2022年）**是当前分布式训练的主力。H100带来FP8、动态切换精度的Transformer Engine，以及NVLink 4.0（每块GPU 900 GB/s，双向聚合）。H200保持相同计算能力，但增加HBM3e容量（141 GB，相比H100的80 GB）——当模型状态和激活值占据大部分内存时，这很重要。

**Blackwell（2024年）**是当下新建集群时NVIDIA的高端训练代际。路线图已列出Vera Rubin等后继产品，因此决定采购前，应向供应商或云提供商确认SKU清单和交付周期。B200将NVLink带宽翻倍至每块GPU 1.8 TB/s（双向聚合），采用双裸片封装（每模块两颗裸片），将HBM带宽提高至每块GPU 8 TB/s——大规模部署时，其Transformer训练吞吐量约为H100的2倍。同代中更大显存的Blackwell变体（例如B300级GPU）增加HBM容量以支持超大模型，额外余量往往以更高功耗和更严格冷却要求为代价。

> 译注：“当前”“当下”等时间性描述及产品数字沿用原书语境，没有按译制日期更新。NVSwitch的表述也按原文保留，不据此认定它首次出现于Ampere。

### 这些数字对训练意味着什么

为分布式训练选择GPU时，需要关注三个方面。

**显存容量与带宽**：700亿参数、采用FP16权重的模型，仅模型本身约需140 GB。加上梯度、优化器状态（原文称Adam使用模型大小的2倍）和激活值，每训练步需要超过500 GB。H100有80 GB HBM3，H200为141 GB，B200为192 GB（B300级等大显存Blackwell变体为288 GB）。更大显存意味着更大批次或更少的GPU。

> 译注：Adam通常保存两份矩估计状态，但其字节占用取决于状态精度，混合精度训练也可能保存FP32主权重。因此不能将“模型大小的2倍”理解为所有混合精度配置中相对于FP16权重字节数的固定倍数。此处保留原书数字。

HBM带宽同样重要。A100为2 TB/s，H100为3 TB/s，B200为8 TB/s（均为每块GPU）。不过，跨GPU梯度同步的主要瓶颈通常是互连带宽（NVLink/InfiniBand）。HBM带宽主要影响本地


<!-- PDF page 107 -->

归约内核和融合算子等操作——更高的 HBM 带宽意味着更快的本地归约和内存受限操作。

**计算吞吐量：**这是 Tensor Core 大显身手的地方。H100 的 FP16 算力约为 1 PFLOP，而 B200 达到 2.25 PFLOP。但单看原始 FLOPS 并不能说明全部问题，还需要看实际使用的精度。FP8 训练的速度可以达到 FP16 的 2 倍，但并非所有模型都能在 FP8 下良好训练。Hopper 的 Transformer Engine（Blackwell 继续沿用）在训练期间自动切换 FP8 和 FP16；NVIDIA 的 H100 架构白皮书报告称，启用 FP8 和 Transformer Engine 后，Transformer 工作负载的训练吞吐量最高可达 A100 的 6 倍[3]。这并不保证每一种模型或软件栈都能达到这一结果。

**互连带宽：**NVLink 带宽（每 GPU 的双向聚合带宽）决定了 GPU 同步梯度的速度。A100 为 600 GB/s，H100 为 900 GB/s，B200 为 1.8 TB/s（均为每 GPU 的双向聚合带宽）。采用数据并行时，每一步都会执行 AllReduce 操作。更快的 NVLink 意味着更少的通信开销。

### 图形处理器（GPU）产品系列

NVIDIA 根据不同需求提供不同形态的 GPU 产品：

**HGX（Hyperscale GPU eXchange）**是供 OEM 集成到服务器中的基板模块。HGX H100 配备 8 块通过 NVSwitch 连接的 H100 GPU，提供总计 640 GB 的 HBM、每 GPU 900 GB/s 的 NVLink 带宽，以及整块基板约 3.6 TB/s 的 NVSwitch 二分带宽。用户从 Dell、Supermicro 或浪潮等服务器厂商购买这类产品，由这些厂商配置 CPU、存储和网络。

**DGX（Deep GPU Xceleration）**是 NVIDIA 提供的完整系统。DGX H100 是一台预集成服务器，配备 8 块 H100、AMD EPYC CPU、NVMe 存储和 InfiniBand 网络。它更昂贵，但附带经过优化的软件栈和支持服务。多数 AI 公司使用 DGX 系统进行训练：它们经过测试，文档完备，能够直接投入使用。

> 译注：此处 CPU 型号及“多数 AI 公司”的表述均按原书保留，属于待复核的产品配置和概括性判断，不应作为采购配置依据。

**SuperPOD**将规模扩展到单台服务器之外。DGX SuperPOD 通过 InfiniBand 连接多个 DGX 系统（通常为 32–64 个节点），构成拥有数千块 GPU 的集群。GB200 SuperPOD 连接 8 个 GB200 NVL72 单元，每个单元有 72 块 GPU；按照 NVIDIA 的规格，每机架 NVLink 容量约为 130 TB/s。系统总计 576 块 GPU，并在机架之间增加 NVLink 交换连接。

> 译注：原文对 SuperPOD 的机架间 NVLink 连接以及带宽聚合范围的描述需进一步核对具体系统拓扑；译文保留原说法，未将其扩展为适用于所有 SuperPOD 的结论。

GB200 NVL72 很有意思：它是一个液冷机架单元，包含 36 颗 GB200 超级芯片（总计 72 块 GPU），通过 NVLink 连接。NVIDIA 将其宣传为“单个巨型 GPU”，因为 NVLink 以极高带宽将整个机架连在一起。但这是一种营销说法，并不是一种编程模型。运行的仍然是 72 块 GPU，需要显式使用并行策略（TP/PP/DP、集合通信以及经过规划的张量放置）；框架会替你对模型进行分片。不要指望它能提供透明的

<!-- PDF page 108 -->

统一内存，像 CPU NUMA 那样。它的价值是为万亿参数训练提供快速的机架内通信，而不是让你无需分布式代码就得到一个逻辑设备。

### 选择合适的 GPU

对于大多数分布式训练，你会在 H100、H200 和 B200 之间选择。下面是选择思路：

- **H100：**仍是主力。80 GB 内存、3 TB/s 内存带宽、900 GB/s NVLink 带宽，在性能和可获得性之间取得良好平衡。如果现在建设集群，需要经过验证的硬件，可以选择它。
- **H200：**计算能力与 H100 相同，但内存为 141 GB。如果瓶颈在内存，例如模型更大、序列更长，或希望使用更大的批大小，可以选择它。额外的内存会增加成本，但可能减少所需的 GPU 数量。
- **B200：**Blackwell 面向训练的旗舰产品，每 GPU 配备 192 GB HBM，内存带宽为 8 TB/s，NVLink 带宽为 1.8 TB/s。如果需要最大吞吐量，而且能够获得资源，可以选择它。双芯粒设计带来约为 H100 两倍的计算能力，但价格更高，供货情况也随季度和地区而变化。

需要注意，可获得性与规格表同样重要。需求激增和产品换代往往使旧款 GPU 继续用于生产环境，而新 SKU 仍在逐步扩大供给，因此交付周期、云端配额以及哪一代最容易买到，都可能逐季变化。在冻结设计前，应向供应商或云服务商确认有关订单积压的传闻：过去的产品周期中，高需求部件曾需要等待数月；随着新芯片出货，这种情况可能缓解，也可能再次出现。Blackwell 后续产品的路线图发布，也可能改变实际能采购到的产品，因此准备购买时应再次确认。

推理场景的考量有所不同。B200 的 FP4 性能（20 PFLOP）对高吞吐量推理很有吸引力，但每次请求的成本比峰值 FLOPS 更重要。许多推理部署仍然使用 A100，甚至消费级 GPU，因为它们更便宜，而且已经够用。

### 重要的架构特性

**Tensor Core** 是关键。它是专门执行矩阵乘法的单元，速度比 CUDA 核心高 10–100 倍。现代训练框架（PyTorch、TensorFlow、JAX）都会通过 cuBLAS 和 cuDNN 自动使用它。不需要编写特殊代码，只要确保使用 FP16/BF16/FP8 精度即可。

**Transformer Engine（Hopper 和 Blackwell）**在训练期间自动切换 FP8 和 FP16。它监控激活统计量，在安全时使用 FP8，在需要保证精度时使用 FP16；上文所引“Transformer 训练最高提升至 6 倍”的说法便源于此[3]。

<!-- PDF page 109 -->

A100 和 H100 上的 **MIG（Multi-Instance GPU，多实例 GPU）**允许把单块 GPU 划分为多个虚拟 GPU。每个分区都获得专用的内存和计算资源。对于希望向多个客户出租 GPU 时间的云服务商，这很有用；但训练大型模型时，你通常需要使用整块 GPU。

Grace Hopper 系统中的 **NVLink-C2C** 以 900 GB/s 的带宽（双向聚合）连接 CPU 和 GPU。这允许 GPU 直接访问 CPU 内存，对于无法装入 GPU 内存的模型很有用。Grace CPU 配备 512 GB LPDDR5X，因此 GH200 系统提供总计 608 GB 可寻址内存（96 GB GPU 内存加上 512 GB CPU 内存）。

设计分布式系统时，这些架构细节决定并行策略。较高的 NVLink 带宽使张量并行切实可行。较大的内存容量意味着可以容纳更大的模型，或使用更少的 GPU。更快的 HBM 则意味着可以处理更大的批次，而不触及内存带宽限制。

虽然 NVIDIA GPU 在分布式训练领域占据主导地位，但了解其他加速器也很有价值。Google 的张量处理器（TPU）采用另一种专门针对神经网络优化的架构，而神经网络处理器（NPU）则代表另一类领域专用选项。理解这些替代方案有助于选择硬件，或在平台之间迁移代码。

## 张量处理器（TPU）

Google 的张量处理器（Tensor Processing Unit，TPU）采用与 GPU 不同的架构。TPU 是从设计之初就面向神经网络工作负载的专用集成电路（ASIC）。如果在 Google 工作或使用 Google Cloud，你就会接触 TPU。理解它与 GPU 的差异，有助于硬件选型和跨平台代码迁移。

### 为什么会出现 TPU

Google 在 2013 年开始设计 TPU，因为他们意识到在 CPU 上运行神经网络的成本过高。他们预测：如果人们每天使用基于神经网络语音识别的语音搜索 3 分钟，就需要将数据中心容量翻倍。CPU 无法以经济的方式扩展，而当时（2013 年）的 GPU 尚未针对神经网络优化。

TPU v1 于 2016 年交付，从设计到部署仅用了 15 个月。对芯片而言，这非常快。第一版硅片无需修改任何掩膜就能够工作，这十分少见。其关键认识是：神经网络并不需要 CPU 或 GPU 的灵活性。它们主要执行矩阵乘法，因此可以设计一颗把这一件事做到极致的芯片。

<!-- PDF page 110 -->

### TPU 架构：脉动阵列

TPU 的核心是矩阵乘法单元（Matrix Multiply Unit，MXU），它采用**脉动阵列**架构。GPU 使用数千个配有寄存器和缓存的 CUDA 核心，而脉动阵列是由处理单元（Processing Element，PE）构成的网格。数据像心跳一样流经阵列，因此得名“脉动”。

其工作方式如下：数据直接从一个 PE 流向下一个 PE，而不是先将中间结果存入寄存器，再稍后取出。每个 PE 将两个数相乘，并把结果传给相邻单元。由于数据在流经阵列时得到复用，这消除了大部分内存访问。对于矩阵乘法，这种方式极其高效：每个输入值只读取一次，却能重复使用多次。

TPU v1 采用 256×256 的脉动阵列（65,536 个 PE），运行频率为 700 MHz，INT8 运算性能约为 92 TOPS。TPU v2 及后续版本使用 128×128 阵列，但每颗芯片包含多个 MXU。脉动阵列设计使 TPU 擅长稠密矩阵乘法，但在其他操作上不如 GPU 灵活。

### TPU 的代际演进

Google 的产品线经历了几个关键跃升，这些变化至今仍会出现在论文和 Pod 设计中：v1（2016 年）仅支持推理（通过 PCIe 执行 INT8）；v2 增加了 BF16 训练、HBM 和芯片间链路；v4 增加了用于嵌入的 Sparse Core、规模达数千颗芯片的三维环面 Pod，以及光路交换（OCS）。GCP 已不再提供早期产品，但这些里程碑解释了旧文献中的一些术语。

在 Google Cloud 上，当前相关的公开 TPU 系列包括 v5e/v5p、Trillium、TPU7x/Ironwood，以及更新的第八代 TPU 8t/8i 产品线，不过可用性取决于地区、配额和部署模式。峰值 FLOPS、每芯片内存、Pod 规模和区域可用性都会随代际变化，但软件栈保持一致：JAX 或 TensorFlow 通过 XLA 执行，使用下节介绍的 `jax.jit` 和 Pod 分片。可查阅 [Google Cloud TPU 文档](https://cloud.google.com/tpu/docs)，了解能够申请使用的 SKU。

### TPU Pod 架构

TPU Pod 是 Google 对 TPU 集群的称呼。与使用 InfiniBand 交换机的 GPU 集群不同，TPU Pod 使用定制互连。新一代产品扩大了 Pod 规模，也改变了网络细节；下面的概念源自 v2–v4 的设计，但仍可说明流量通常如何在环面上流动：

- **二维环面（早期 Pod）：**芯片排列成网格，每颗芯片有四个邻居，边界首尾相接。本地带宽良好；距离较远的芯片对之间需要经过更多跳。

<!-- PDF page 111 -->

- **三维环面（自 v4 起）：**每颗芯片有六个邻居，即边界首尾相接的三维网格。在芯片数量相同的情况下，其直径小于二维环面，这对 Pod 规模很重要。
- **光路交换（OCS）：**在 v4 的规模上引入，使用 MEMS 光交换机在芯片之间路由光信号，降低转换损耗。可以重新配置路径，以实现容错。

环面拓扑不同于 GPU 集群采用的 Clos/胖树网络。环面成本更低（交换机更少、布线更简单），本地通信延迟也更低，但在扩展和负载均衡方面灵活性较差。Clos 网络是无阻塞的，即任何输入都能同时以全带宽与任何输出通信，而环面网络可能出现拥塞。

> 译注：原文对 Clos“无阻塞”的表述省略了具体组网和带宽配置条件；实际是否无阻塞，仍需结合网络设计判断。

### TPU 与 GPU：何时选择哪一种

以下情形适合使用 TPU：

- 你在 Google 工作，或使用 Google Cloud Platform。
- 工作负载主要是稠密矩阵乘法（Transformer、CNN）。
- 希望特定模型达到最高性能（Google 会针对自家模型优化 TPU 软件栈）。
- 训练规模达到 Google 的级别，即数千颗芯片。

以下情形适合使用 GPU：

- 需要灵活性，例如不同模型架构或研究工作。
- 使用 PyTorch（虽然支持 TPU，但 GPU 是一等支持对象）。
- 需要在本地或多个云上运行。
- 工作负载包含稀疏操作或不规则模式。
- 需要切实可用的调试能力：XLA 错误信息晦涩，性能分析工具弱于 NVIDIA Nsight；除非是 Google/GCP 的大客户，否则公开社区支持也较少。

**性能特征：**

- TPU 擅长稠密矩阵运算。每芯片峰值 FLOPS 随代际变化：v4 的 BF16 性能约为 275 TFLOPS；Trillium、Ironwood 和第八代 SKU 更高，详见 GCP 规格。v4 时代每芯片性能大致属于 Ampere 级别，而非 H100 级别（BF16/FP16 稠密运算约为 990 TFLOPS）。当 XLA 和工作负载与软件栈相匹配时，端到端 Transformer 训练在 Pod 规模上仍然可以具有竞争力。

<!-- PDF page 112 -->

- GPU 的通用性更强，能更好地处理稀疏操作、自定义内核和混合工作负载。
- TPU 软件栈（XLA 编译器）经过高度优化，但灵活性较差。你将模型编译到 XLA，由编译器生成优化代码。对于支持的操作，这可能比 GPU 更快，但调试也更困难。

**调试与工具：**GPU 提供成熟的工具（`nvidia-smi`、Nsight、PyTorch profiler）以及庞大的社区。在 TPU 上，故障往往表现为晦涩的 XLA 编译错误：编译日志很长，却缺少具体代码行的上下文。性能分析能力也不够成熟，求助渠道主要是 GCP/Google，缺乏 Stack Overflow 那样深厚的公共支持。对于正在学习分布式训练的团队，除 FLOPS 和每小时价格之外，这种阻力也是实实在在的成本。

**成本与可用性：**

- TPU 只能通过 Google Cloud 使用，无法直接购买。
- GPU 价格随云服务商和供货情况变化。H100 昂贵，但可以从多家供应商获得。
- TPU 在 GCP 上按小时计费。对于大规模训练，只要工作负载适合，TPU 就可能具有成本效益。

### TPU 编程模型

TPU 通过 XLA（Accelerated Linear Algebra，加速线性代数）运行。你编写 TensorFlow 或 JAX 代码，XLA 将其逐步转换为 TPU 指令。这与 GPU 的典型工作流不同：GPU 通常依赖 CUDA 内核和 cuDNN 等库，而不是整个程序的编译步骤。

代价是启动时间。首次运行会编译完整计算图，可能耗时数分钟；之后的运行复用编译好的二进制文件，速度快得多。GPU 通常启动更快，但每一步可能承担更多运行时开销。

在多芯片训练中，TensorFlow 分布式策略仍很常见。在 JAX 中，使用 `jax.jit` 配合分片标注，即设备网格上的 `PartitionSpec` 和 `NamedSharding`，描述张量如何映射到整个 Pod；需要显式编写每芯片逻辑时，使用 `jax.shard_map`。在环面上，放置方式仍然重要：应对张量分片，使大多数流量保持在相邻芯片之间，再让 XLA 优化其余部分。不良布局仍会表现为训练步变慢，或调试时令人困惑的错误。

### Sparse Core（自 v4 起）

Sparse Core 首次出现在 TPU v4 中，后续面向训练的代际仍保留了这一组件，包括嵌入操作密集的 TPU 8t 工作负载。嵌入层将离散 ID 映射为稠密向量；访问模式不规则，不适合纯脉动阵列矩阵乘法。Sparse Core 的计算分块通过专用 HBM 路径获取并

<!-- PDF page 113 -->

处理这些查表操作。这是算法与硬件协同设计的例子，而 GPU 通常在软件中处理这些操作。

如果训练推荐模型或包含大型嵌入表的模型，应检查所用 GCP SKU 是否配备 Sparse Core。对于只含 Transformer 的工作负载，它的重要性较低。

除 GPU 和 TPU 外，还出现了另一类加速器：神经网络处理器（NPU），它代表更广泛的一类领域专用 AI 芯片。虽然 NPU 在大规模训练中较少见，但仍值得了解，因为它体现了灵活性与效率之间另一种取舍。

## 神经网络处理器（NPU）

神经网络处理器（Neural Processing Unit，NPU）代表另一条路线：针对 AI 工作负载优化的领域专用架构（DSA）芯片。NPU 是从设计之初就面向神经网络运算的专用集成电路（ASIC），以通用灵活性换取效率。

### NPU 的不同之处

NPU 围绕 AI Core 构建，这是针对矩阵乘法、卷积及其他神经网络原语优化的专用单元。早期 GPU 起源于图形处理；如今的训练 GPU 也依赖类似的专用模块（Tensor Core、矩阵单元），因此历史上的“GPU 与 NPU 之争”，既涉及芯片是否根本不同，也同样涉及软件和市场策略。

这种架构取舍是一种有用的思维模型，而不是严格的界限：

- **CPU：**通用控制和编排。
- **GPU：**面向吞吐量的并行处理器，拥有庞大的软件栈。
- **NPU：**以 AI 为先，以灵活性换取效率的设计。

**趋同：**这些界限正在模糊。现代数据中心 GPU 每演进一代，就更不像传统的“图形芯片”。NVIDIA Tensor Core 是面向训练和推理的领域专用矩阵引擎；AMD MI300X（CDNA3）将很大一部分芯片面积用于矩阵单元和 HBM，其方式也很像 NPU。纯 NPU 在软件上仍有区别，例如专有软件栈和对边缘场景的侧重；但选择硬件时，通常是在比较专用化程度，而不是三个完全不同的物种。生态系统（CUDA/ROCm、PyTorch、NCCL）仍比幻灯片上的标签重要。

实际部署仍呈现混合格局。华为昇腾（910C 及后续产品）将数据中心 NPU 与通过定制互连连接的机架级 SuperPoD 系统结合，在中国及部分出口市场较常见。AWS Trainium 是 Amazon 在 EC2 上提供的训练 ASIC，部署形态从 Trainium2 实例一直延伸到多机架集群。Google 的 Edge TPU 是一条独立的低功耗

<!-- PDF page 114 -->

边缘推理产品线，与上一节的云端 TPU Pod 不同。当其软件栈和供应链适合你的工作负载时，寒武纪 MLU 等区域性厂商也很重要。规格和 SKU 变化很快，确定硬件之前应查阅厂商文档。

### NPU 架构：AI Core 与内存

NPU 架构以 AI Core 为中心，即执行神经网络运算的专用计算单元。每个 AI Core 通常包含：

- **矩阵乘法单元：**针对 GEMM（General Matrix Multiply，通用矩阵乘法）操作优化。
- **向量处理单元：**用于逐元素运算、激活和归一化。
- **专用单元：**用于池化、卷积、注意力等操作。

内存层次结构至关重要。NPU 与 GPU 类似，使用高带宽内存（HBM），但内存子系统通常更简单：缓存层级更少，到计算单元的路径更直接。这可以降低延迟，但要求谨慎管理内存。

如今面向训练的数据中心 NPU 往往每芯片配备 64–128 GB 或更多 HBM，BF16/FP16 峰值性能达到数百 TFLOPS，具体取决于厂商，明显高于早期 200–300 TFLOPS 的级别。架构仍以每颗芯片上的多个 AI Core 和以矩阵为主的执行方式为中心。

### 训练 NPU 与推理 NPU

与 GPU 一样，NPU 也有训练和推理两类：

**训练 NPU 需要：**

- 高精度支持（FP32、BF16、FP16），以稳定地计算梯度。
- 大容量内存，用于模型参数、梯度和优化器状态。
- 用于多芯片训练的高带宽互连。
- 支持各种模型架构的灵活性。

**推理 NPU（例如 Edge TPU）优先考虑：**

- 以较低精度（INT8、INT4）提高效率。
- 以较低功耗支持边缘部署。
- 以较低延迟满足实时应用。
- 适合大规模部署的成本效益。

同一颗芯片很少能同时在两方面表现出色。训练需要灵活性和精度；推理需要效率和低成本。

<!-- PDF page 115 -->

### NPU 软件栈

NPU 软件栈通常比 GPU 生态系统更加专有化。各家厂商提供自己的框架和运行时，例如 MindSpore、CANN。CUDA 能跨 NVIDIA GPU 使用，而 NPU 软件往往限定于某个厂商。

这会带来厂商锁定风险：为一家厂商 NPU 编写的代码，如果不做大量移植，就无法在其他 NPU 上运行。与 CUDA 在 GPU 领域占据主导地位的格局相比，NPU 生态系统更为碎片化。

不过，一些框架正在尝试对此进行抽象。PyTorch 对部分 NPU 后端提供实验性支持，ONNX Runtime 也可以面向多家 NPU 厂商。但其体验还没有 GPU 开发那样顺畅。

### NPU 与 GPU：何时选择哪一种

以下情形适合选择 NPU：

- 你有 NPU 专门优化的特定工作负载，例如某些模型类型或操作。
- 正在构建边缘设备，能效比灵活性更重要。
- 正与提供 NPU 优化方案的厂商合作。
- 针对特定用例，需要 NVIDIA GPU 以外的替代方案。

以下情形适合选择 GPU：

- 需要灵活性，例如研究工作或不同模型架构。
- 希望使用规模最大的生态系统，PyTorch、TensorFlow、JAX 都对 GPU 提供一等支持。
- 需要在多个云上或本地运行。
- 从事通用机器学习工作，而不仅仅是特定的 NPU 优化工作负载。

**性能比较：**对于专门优化过的特定工作负载，NPU 可以达到或超过 GPU。某些模型的训练性能可以与 A100 相当。但 GPU 支持的模型更广，软件生态也更完善。

**成本：**NPU 价格随厂商和地区变化。GPU 生态系统的成熟度通常使 GPU 成为多数场景下更好的选择，但对于特定工作负载或地区，NPU 也可能更具成本效益。

### NPU 互连与扩展

与 GPU 一样，NPU 也需要高带宽互连来实现分布式训练。NPU 厂商采用定制的集合通信服务和互连。与 GPU 集群类似，NPU 集群也可以扩展到数千颗芯片。

<!-- PDF page 116 -->

互连拓扑很重要。NPU 系统通常采用分层架构，包括芯片间、节点间和集群级互连。理解这种拓扑有助于设计分布式训练策略。

其中一个挑战是：NPU 互连往往是专有的。InfiniBand 是开放标准，而 NPU 互连通常由厂商自行定义。这会增加构建多厂商集群的难度。

### NPU 领域的格局

NPU 的市场格局与 GPU 不同。NVIDIA 仍主导全球 GPU 训练市场；NPU 则分布在不同的超大规模云厂商、地区和短周期产品中。Tesla 已逐步结束 Dojo，Graphcore 已被 SoftBank 收购，不再是一个独立的比较对象。你实际会遇到的是超大规模云厂商的软件栈，例如 AWS 上的 Trainium、华为云上的昇腾 SuperPoD，以及 Google Edge TPU 这样的边缘芯片；它们各自有自己的集合通信和编译器。

对于分布式训练，只要厂商软件栈与你的框架和地区相匹配，NPU 就是可行的选择，但应预期其移植工作多于 CUDA/NCCL。在多云部署和研究灵活性方面，GPU 仍是默认选项；在特定部署中，NPU 则可能在成本、本地可获得性或经过调优的工作负载上胜出。

现在我们已经介绍了计算硬件（CPU、GPU、TPU 和 NPU），接下来需要理解这些组件如何通信。互连技术，也就是芯片之间交谈的方式，往往是分布式训练的瓶颈。快速互连可以高效地同步梯度和移动数据；而慢速互连则可能严重拖累性能，无论计算硬件本身有多强。

## 高速互连：网络骨干

GPU 有多种连接方式，哪一种重要，取决于你讨论的是节点内通信还是节点间通信。

**单台服务器内部：**

**PCIe** 是默认连接方式。每块 GPU 都通过 PCIe 连接到 CPU；如果没有 NVLink，GPU 之间也通过 CPU 交谈。这种方式可用，但最慢，通常为 16–64 GB/s，具体取决于 PCIe 代际。由于所有通信都经过 CPU，延迟也更高。

> 译注：原文将“没有 NVLink”概括为 GPU 间数据必须经过 CPU，技术上需要区分 PCIe 拓扑、对等访问能力与数据是否实际经过 CPU/主机内存；此处保留原文，待技术复核。

**NVLink** 是 NVIDIA 的 GPU 到 GPU 直连互连。当两块 GPU 之间有 NVLink 时，它们可以直接通信，无需 CPU 参与。带宽高得多：Ampere–Hopper 每 GPU 为 300–900 GB/s，Blackwell B200 最高为 1.8 TB/s，均为双向聚合带宽。限制在于，并非所有系统都具备 NVLink；即便具备，也未必连接了所有 GPU 对。

<!-- PDF page 117 -->

**NVSwitch** 常见于 DGX 或 HGX 这类高端系统。本质上，它是一种通过 NVLink 连接所有 GPU 的交换机，提供全互连。每块 GPU 都可以同时以完整 NVLink 速度与其他每块 GPU 通信。这正是大规模分布式训练所需要的节点内互连。

> 译注：这里的“每块 GPU 与其他每块 GPU 同时全速”容易被理解成每一对 GPU 都独占完整端口总带宽；原文表述需结合 GPU 总注入带宽和交换网络容量复核。

**跨多台服务器：**

**InfiniBand** 是多节点 GPU 集群的标准选择。在多台服务器上运行分布式训练时，不同节点的 GPU 需要通信，这正是 InfiniBand 发挥作用的地方。它提供高带宽、低延迟网络：每端口通常为 200–400 Gb/s（25–50 GB/s），延迟低于一微秒。现代系统使用 InfiniBand HDR（200 Gb/s）或 NDR（400 Gb/s）。

使 InfiniBand 高速运行的关键特性是 **RDMA（Remote Direct Memory Access，远程直接内存访问）**。RDMA 允许网络适配器直接读写内存，无需 CPU 或内核参与。InfiniBand 从设计之初就原生支持 RDMA，它已经内置于协议中。使用 InfiniBand，就默认获得 RDMA。

在 `nvidia-smi topo -m` 的输出中，你会看到 InfiniBand NIC，它们就是将服务器连接到集群网络的网络接口卡。NCCL 进行多节点通信时会使用 GPUDirect RDMA，这是 NVIDIA 将 RDMA 扩展到 GPU 内存的实现。数据可以直接从一个节点的 GPU 内存传输到另一个节点的 GPU 内存，完全绕过 CPU 和系统 RAM。这就是它如此之快的原因。

**以太网**是多节点网络的另一种选择，有两种形式：

**标准以太网（TCP/IP）**能够工作，但较慢。每端口通常为 10–100 Gb/s，而且由于所有数据都经过内核网络栈，延迟更高。对于小型集群或成本敏感的场景，它可以使用，但规模扩大后会出现性能下降。

**RoCE（RDMA over Converged Ethernet，融合以太网上的 RDMA）**很值得关注。顾名思义，它是在以太网上而不是 InfiniBand 上实现 RDMA。因此 RDMA 并非 InfiniBand 专属，而是一种能够在不同网络技术上实现的能力。RoCE v2 在标准以太网基础设施上提供同样的 RDMA 优势，即 GPU 到 GPU 的直接内存访问，并绕过 CPU。带宽也相近，取决于 NIC，为 100–400 Gb/s；但延迟通常高于 InfiniBand，而且需要正确配置交换机（DCB/PFC），避免负载下丢包。

实际区别是：InfiniBand 专为 HPC 工作负载设计，在大规模场景下通常更可靠。已有以太网基础设施时可以使用 RoCE，但必须仔细调优，包括 DCB/PFC 和无损网络。

<!-- PDF page 118 -->

对于大多数本地集群，InfiniBand 仍是默认选择。如果已有的是以太网基础设施，RoCE 则是可行的替代方案。大规模梯度同步仍主要受带宽和延迟支配，因此应对环境实际提供的能力进行基准测试。

如果要采购硬件，DGX 是预集成系统：NVIDIA 交付一个包含 GPU、CPU、网络（包括 InfiniBand）及软件栈的完整系统。HGX 更加模块化，是供 OEM 构建定制服务器的基板设计。两者都可以包含用于节点内通信的 NVSwitch，以及用于节点间通信的 InfiniBand。

要实际测量互连带宽，可以使用 NCCL 测试，也可以编写简单的基准程序。`code/bandwidth_test.py` 脚本提供基本的单 GPU 测试。对于节点内多 GPU，应使用 `nccl-tests`。对于节点间集群，NCCL 测试可以显示 InfiniBand 带宽。

理解硬件只是其中一半。要编写高效的分布式训练代码，还需要理解如何为芯片编程。编程模型（如何编写代码）和执行模型（硬件如何运行代码）属于不同层次，了解二者都有助于性能调试和跨平台代码迁移。

## 芯片编程系统：SPMD 与 CUDA

理解如何为芯片编程，有助于编写高效的分布式训练代码。编程模型（如何编写代码）和执行模型（硬件如何运行代码）属于不同层次，了解二者都有助于性能调试和跨平台代码迁移。

### 编程模型与执行模型

**编程模型**是面向开发者的抽象。它规定如何组织代码，使用哪些概念（线程、线程块、内核），以及如何表达并行性。你使用编程模型来编写代码。

**执行模型**描述硬件实际上如何运行代码。硬件可能执行 SIMD 指令，但你使用线程来编程。编译器弥合两者之间的差异。

在分布式训练中，通常是在编程模型层面工作（PyTorch、TensorFlow、JAX），但当出现问题或需要优化时，理解执行模型会有所帮助。

### SPMD：单程序、多数据

SPMD（Single Program, Multiple Data，单程序、多数据）是 CUDA 使用的编程模型。其思想是：编写一个程序（内核），让它在多个线程上运行，每个线程处理不同的数据。

<!-- PDF page 119 -->

下面是一个将两个向量相加的简单 CUDA 内核：

```cpp
__global__ void vectorAdd(float *A, float *B, float *C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
```

使用以下方式启动它：

```cpp
vectorAdd<<<numBlocks, threadsPerBlock>>>(A, B, C, N);
```

每个线程执行相同的代码（`vectorAdd`），但 `threadIdx.x` 为各线程提供唯一 ID，因此它们处理不同的数组元素。这就是 SPMD：一个程序，多个数据元素。

> 译注：`threadIdx.x` 的唯一性限于同一线程块的相应维度；上面的内核使用 `blockIdx.x * blockDim.x + threadIdx.x` 组合得到一维全局索引。原文在这里省略了线程块范围。

SPMD 不同于 SIMD（Single Instruction, Multiple Data，单指令、多数据）。SIMD 是一种执行模型，硬件同时对多个数据元素执行一条指令。SPMD 则是一种编程模型：编写代码时，将每个线程视为独立执行，尽管硬件可能以 SIMD 方式运行它们。

### CUDA 的执行模型：SIMT

NVIDIA GPU 使用 SIMT（Single Instruction, Multiple Thread，单指令、多线程）执行 SPMD 程序。工作方式如下。

**线程层次结构：**CUDA 将线程组织为以下层次：

- **线程（Thread）：**最小单位。每个线程都有自己的寄存器，可以独立执行。
- **线程束（Warp）：**一组共同执行的 32 个线程。这是硬件调度单位。
- **线程块（Block）：**一组线程，通常为 128–1024 个，可以共享内存并同步。
- **网格（Grid）：**执行同一个内核的一组线程块。

**线程束执行：**启动内核时，GPU 将线程组织为线程束。一个线程束中的 32 个线程同时执行相同指令，类似 SIMD，但各线程操作的数据不同。如果同一线程束内的线程进入不同分支，即发生分支发散，线程束就会顺序执行两条路径，从而损害性能。

<!-- PDF page 120 -->

**细粒度多线程（FGMT）：**GPU 使用 FGMT 隐藏内存延迟。当一个线程束等待内存时，调度器会切换到另一个已准备好执行的线程束。这样，即便个别线程束停顿，执行单元仍能保持忙碌。

这就是 GPU 利用率为何重要。如果线程束足够多，GPU 就能通过在线程束之间切换来隐藏延迟。如果并行度不足，线程束会空等内存，利用率随之下降。

### 为什么使用 SIMT 而不是 SIMD？

SIMT（GPU 使用的方式）比传统 SIMD（CPU 用于向量化的方式）更灵活：

**数据对齐：**SIMD 要求数据对齐且连续，SIMT 则不要求如此，每个线程都可以独立访问不同的内存位置。因此，不规则内存访问模式更容易处理。

**分支发散：**在 SIMD 中，如果某个元素进入不同分支，就要执行两条路径并对结果加掩码。SIMT 处理得更自然：线程可以发生分支发散，尽管这仍有性能代价。

**编程模型：**SIMT 允许编写标量代码，即一个线程处理一个元素，再编译为 SIMD 执行。无需手动向量化，也不必考虑向量宽度。

**动态分组：**SIMT 硬件动态地将线程组织为线程束。编写代码时无需知道线程束大小，硬件会处理这些细节。

> 译注：此处关于 SIMD 必须对齐且连续、以及线程束“动态分组”的说法均为原书的简化描述，需结合具体指令集和 CUDA 线程映射规则复核；不宜将其理解为普遍成立的硬件限制。

### CUDA 线程索引

理解线程索引对于编写正确的 CUDA 内核至关重要。每个线程都有以下标识或相关维度信息：

- `threadIdx.x/y/z`：线程在所属线程块中的位置（从 0 到 `blockDim.x-1`）。
- `blockIdx.x/y/z`：线程块在网格中的位置。
- `blockDim.x/y/z`：每个线程块的线程数，在启动时设置。
- `gridDim.x/y/z`：网格中的线程块数。

> 译注：原文在 `x/y/z` 后统一写作 `blockDim.x-1`；对 y、z 维度，应分别理解为对应维度的上限。

对于一维网格，计算全局线程 ID 的方法是：

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

<!-- PDF page 121 -->

对于二维网格（常见于图像处理）：

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
```

关键在于：利用这些索引确定每个线程处理哪些数据。如果有 N 个元素，并启动 M 个线程，那么线程 i 就处理元素 i（需要进行边界检查）。

### CUDA 中的内存层次结构

CUDA 暴露了一套与硬件相对应的内存层次结构：

- **寄存器**：速度最快，由各线程私有。数量有限（通常每个 SM 为 64 KB）。
- **共享内存**：速度快，在线程块内共享，用于通信和缓存。通常每个 SM 为 48 KB 或 96 KB。
- **全局内存**：速度慢，但容量大。所有线程都能访问。它就是 GPU 的 DRAM（HBM）。
- **常量内存**：只读，带缓存。适合存放不变的值。
- **纹理内存**：带缓存，针对二维访问模式进行了优化。

在分布式训练中，主要使用的是全局内存，用于存放模型权重、激活值和梯度。不过，在编写自定义内核或优化数据加载时，了解共享内存也很有帮助。

> 译注：本段的寄存器和共享内存容量按原书保留；具体容量取决于 GPU 架构与配置，不宜将这些数值视为所有 SM 的统一规格。

### 框架如何使用 CUDA

当你编写这样的 PyTorch 代码时：

```python
output = torch.matmul(input, weight)
```

PyTorch 不会即时生成 CUDA 内核，而是调用 cuBLAS（用于矩阵乘法）或 cuDNN（用于卷积）等库中预先编译好的内核。这些库经过高度优化，采用的技术包括：

- **内核融合**：将多个操作合并成一个内核，以减少内存流量。
- **分块算法**：将大矩阵拆成能够放入共享内存的小块。
- **使用 Tensor Core**：在 Tensor Core 可用时自动使用。

> 译注：这里按原书描述保留，所举例子对应调用已有库内核的执行路径；“不会即时生成”不应理解为对 PyTorch 所有编译执行路径的概括。

在分布式训练中，很少需要直接编写 CUDA 内核。但了解 CUDA 的工作方式，有助于应对以下情况：

- 调试性能问题（为什么我的 GPU 利用率这么低？）。

<!-- PDF page 122 -->

- 编写自定义操作（也许需要一个融合内核）。
- 理解框架的局限（为什么 PyTorch 做不了 X？）。

### 分布式训练中的 SPMD

SPMD 可以自然地扩展到分布式训练。每块 GPU 都运行同一个程序（你的训练脚本），但处理不同的数据：

- **数据并行**：每块 GPU 获得不同的批次。模型相同，数据不同。
- **模型并行**：每块 GPU 获得模型的不同层。数据相同，模型部分不同。

通信原语（AllReduce、AllGather 等）负责协调 GPU 之间的工作，但每块 GPU 仍然执行相同的程序结构。

这就是分布式训练框架（DDP，见第 3 章；FSDP，见第 4 章）用起来与单 GPU 训练很相似的原因：你仍然在编写 SPMD 代码，只是增加了通信。

### AMD 和其他替代方案

AMD GPU 使用不同的执行模型。AMD 的 CDNA 架构（MI300X）使用 SIMD 执行单元，而非 SIMT。每个计算单元（Compute Unit，CU）有 4 个 SIMD 单元，调度器负责选择使用哪个 SIMD 单元。

ROCm（AMD 的 CUDA 替代方案）提供了类似 CUDA 的编程接口，但底层硬件的执行方式不同。这可能带来性能差异：针对 NVIDIA GPU 优化的代码，在 AMD GPU 上未必表现同样出色。

对于分布式训练，如果条件允许，就继续使用 NVIDIA。其生态系统（CUDA、cuDNN、NCCL）成熟，且经过充分优化。AMD 正在追赶，但 NVIDIA 在软件支持方面仍然占有优势。

> 译注：上述 AMD/NVIDIA 执行模型的对比和平台建议均为原书表述，反映作者写作时的概括与判断；SIMD 与 SIMT 的术语层次及具体硬件实现应结合架构理解。

既然已经了解单个芯片如何工作、如何编程，接下来就需要了解分布式训练中多个芯片如何通信。通信模式和原语决定了梯度与数据在 GPU 之间流动的效率。

## 分布式通信：模式与原语

第 1 章通过图示和可运行的示例，定义了 Broadcast、AllReduce、AllGather、ReduceScatter 等通信原语。这些调用描述了各 rank 之间必须完成什么操作；在生产环境中，**NCCL**（PyTorch 默认的 GPU 后端，`backend="nccl"`）通过前文介绍的互连来实现它们。仅使用 CPU 的任务或调试任务也可以改用 Gloo。后续章节还会再次介绍这些原语与训练操作的对应关系：AllReduce 用于 DDP 梯度同步（第 3 章）；

<!-- PDF page 123 -->

ReduceScatter 和 AllGather 用于 FSDP 式分片（第 4 章）；张量并行则每层都执行 AllGather（下文介绍）。

900 GB/s 的 NVLink 或 400 Gb/s 的 InfiniBand 端口速率只是上限，并不等于你的 AllReduce 吞吐量。集合通信会引入启动延迟，NCCL 还可能根据消息大小和拓扑选择环形或树形算法。框架也会隐藏部分开销：DDP 将梯度分桶，使 AllReduce 能与反向计算重叠（第 3 章）。因此，前面的互连一节以 NCCL 基准测试收尾：限制训练的是集合通信的实际有效带宽，而不是幻灯片上的峰值数字。

NCCL 会发现与你通过 `nvidia-smi topo -m`（见后面的实操）查看到的相同拓扑：GPU 之间的 NVLink 或 PCIe，以及用于节点间流量的网卡。当通信缓慢或挂起时，在改变并行策略之前，先尝试以下方法：

- `NCCL_DEBUG=INFO`：打印 NCCL 选择的路径与算法（NVLink、PCIe、InfiniBand）。运行一个短任务即可；长时间运行的生产任务应关闭此选项。
- `NCCL_IB_DISABLE=1`：禁用 InfiniBand/RoCE，使通信回退到 TCP 套接字。这有助于定位 IB 配置问题；对于应通过 IB 进行训练的集群，请使用 `NCCL_IB_DISABLE=0`（或取消设置该变量）。
- `NCCL_TOPO_FILE=/path/to/topo.xml`：当拓扑可见性有误时（例如容器、异常的 PCIe 树或仅使用部分 GPU），覆盖自动发现的拓扑。这种情况很少见；XML 格式请参阅 NCCL 文档。

在多节点集群上，设置 `NCCL_SOCKET_IFNAME`（例如 `ib0`），让 NCCL 使用互连一节介绍的高速网卡，而不是管理用以太网端口。更多标志将在第 3 章的 DDP 故障排查中介绍。

本章末尾的实操会把这些内容串起来：运行 `topo -m` 之后，使用 `torchrun` 运行 `code/allreduce_microbench.py`，测量真实链路上的 AllReduce 性能（启动方式与第 1 章的 `distributed_basic_test.py` 相同）。将打印出的总线带宽与前文的 NVLink 和 InfiniBand 带宽范围进行比较，这个差距能够帮助你判断，并行策略还有多大的优化空间。

了解了链路、集合通信和 NCCL 的行为之后，下一个问题就是如何将模型与批次分配到各块 GPU 上，也就是接下来要讨论的并行策略。

## 并行：核心策略

有多种方法可以在 GPU 之间拆分工作。每种方法都有取舍，而且经常需要组合使用。不过，首先要把术语说清楚：对于什么算“模型并行”、什么算“数据并行”，存在不少混淆。

<!-- PDF page 124 -->

关键区别很简单：**你分片的是计算，还是状态？** 如果单个样本的前向传播需要多块 GPU 才能完成，那就是模型并行。如果每块 GPU 独立处理样本，而你只是同步梯度或对优化器状态进行分片，那就是数据并行。

### 并行分类表

下表对大模型训练和推理中使用的各种并行化与扩展技术给出了规范分类。分类依据是**被分片的对象**：计算、模型状态或数据。

| 并行方式 | 类别 | 子类别 | 阶段 | 实现 |
| --- | --- | --- | --- | --- |
| 数据并行（DP） | 数据 | 复制模型，分片数据 | 训练 | PyTorch DDP（第 3 章）/ Horovod |
| 全分片数据并行（FSDP） | 状态 | 全部状态分片 | 训练 | PyTorch FSDP（第 4 章） |
| ZeRO-1 | 状态 | 优化器状态分片 | 训练 | DeepSpeed（第 5 章） |
| ZeRO-2 | 状态 | 优化器状态 + 梯度分片 | 训练 | DeepSpeed（第 5 章） |
| ZeRO-3 | 状态 | 参数 + 梯度 + 优化器状态分片 | 训练 | DeepSpeed（第 5 章） |
| 张量并行（TP） | 计算 | 层内拆分（隐藏维度/注意力头） | 训练/推理 | Megatron-LM（第 5 章） |

<!-- PDF page 125 -->

| 并行方式 | 类别 | 子类别 | 阶段 | 实现 |
| --- | --- | --- | --- | --- |
| 序列并行 | 计算 | 沿序列长度维度拆分 | 训练 | Megatron-LM（第 5 章） |
| 上下文并行 | 计算 | 拆分长上下文的注意力/KV | 推理 | vLLM（第 6 章）/ SGLang（第 7 章） |
| 流水线并行（PP） | 计算 | 按层/阶段拆分 | 训练/推理 | GPipe / DeepSpeed PP（第 5 章） |
| 专家并行（MoE EP） | 计算 | 稀疏条件计算 | 训练/推理 | DeepSpeed-MoE（第 5 章） |
| 算子并行/算子内并行 | 计算 | 通用算子级分片（SPMD） | 训练/推理 | XLA SPMD / JAX jit + sharding / PyTorch DTensor |

> 译注：表中的“阶段”列保留原书分类；将上下文并行列为“推理”，不表示这种方法只能用于推理。

### 判断并行类型的三个问题

要对一种并行技术进行分类，可以问三个问题：

1. **是否拆分计算？** 是将前向/反向传播本身拆分到多台设备上，还是仅拆分模型状态（参数、梯度、优化器状态）？
2. **单个样本是否必须跨设备处理？** 处理一个样本是否需要多台设备，还是每台设备都能独立处理样本？
3. **是否引入新的设备间协作？** 是否需要新的通信模式，还是使用 AllReduce 之类的既有原语？

**这些答案意味着什么：**

- **模型并行（计算类）**：对问题 1 和问题 2 都回答“是”。例如 TP、PP、EP、序列并行和上下文并行。

<!-- PDF page 126 -->

- **状态分片（状态类）**：对问题 1 和问题 2 回答“否”，对问题 3 回答“是”。例如 FSDP（第 4 章）、ZeRO（第 5 章）。它们**不是**模型并行：它们对状态进行分片，但不拆分计算。
- **数据并行（数据类）**：对问题 1 和问题 2 回答“否”，对问题 3 回答“是”。例如 DDP（第 3 章）。每块 GPU 独立处理不同的样本。

### 数据并行：复制与分片

**复制式数据并行（DDP）**（见第 3 章）最简单。你在每块 GPU 上复制整个模型，并把批次拆分到多块 GPU 上。每块 GPU 独立处理不同的数据样本，然后通过 AllReduce 同步梯度。这种方式容易实现，而且当模型能放入单块 GPU 时效果很好。缺点是每块 GPU 都要存储完整模型，因此内存用量随 GPU 数量增加而增长。

> 译注：这里“随 GPU 数量增加而增长”指所有 GPU 的模型副本所占内存总量；对于固定模型，单块 GPU 上的副本大小并不会因此增加。

**分片式数据并行（FSDP/ZeRO）**不复制模型，而是在多块 GPU 之间对参数、梯度和优化器状态进行分片。FSDP（见第 4 章）对这三者都进行分片。ZeRO（见第 5 章）则分为不同阶段：Stage 1 对优化器状态分片，Stage 2 增加梯度分片，Stage 3 再增加参数分片。两者都能让你在相同数量的 GPU 上训练大得多的模型。

FSDP 和 ZeRO 不是模型并行：它们分片的是状态，而非计算。每块 GPU 仍然独立处理样本，只是不再在每块 GPU 上保存完整的模型状态。

> 译注：本段第一句是原书的概括；具体哪些状态被分片，取决于随后所列的 ZeRO 阶段，不能将“不复制模型”理解为所有阶段都已对参数分片。

### 模型并行：计算分片

模型并行意味着将单个样本的计算拆分到多块 GPU 上。实现方式有多种：

**张量并行（TP）**将单个层拆分到多块 GPU 上。它不是复制一层，而是拆分权重矩阵。例如，一个线性层的权重矩阵大小为 4096×4096，可以将它拆成两个 4096×2048 的矩阵，分别放在两块 GPU 上。在前向传播期间，每块 GPU 计算一部分输出，再通过 AllGather 合并结果。这使你能够容纳更大的层，但每一层都要通信，开销可能很大。

> 译注：这里以及前文“每层都执行 AllGather”的说法按原书保留，描述的是一种简化示例；实际通信原语与次数取决于张量切分方式及算子布局。

**序列并行**沿序列长度维度拆分计算。不同 GPU 负责同一序列中不同的 token 位置。在 Megatron-LM 之类的系统中，它常与张量并行结合使用（见第 5 章）。当序列很长、注意力计算成为瓶颈时，这种方式很有用。

**上下文并行**与序列并行类似，但专门面向长上下文场景。它将注意力计算与 KV 缓存管理拆分到多块 GPU 上，使你能够处理单块 GPU 容纳不下的上下文窗口。这对于长提示词的推理尤其重要（见第 6 章）。

<!-- PDF page 127 -->

**流水线并行（PP）**沿深度方向拆分模型。GPU 0 处理第 0–10 层，GPU 1 处理第 11–20 层，以此类推。让微批次以流水线方式经过各个阶段，可以使所有 GPU 都保持忙碌。挑战在于流水线气泡：当某个阶段已经完成，而下一个阶段尚未准备好时，GPU 就会空闲。因此，合理的调度很重要。

**专家并行（EP）**面向 MoE（Mixture of Experts，混合专家）模型。你把不同专家分布到多块 GPU 上，并将 token 路由给相应专家。如果有 64 个专家和 8 块 GPU，每块 GPU 可以放置 8 个专家。难点在于负载均衡：一些专家收到的流量比其他专家更多，因此需要良好的路由机制。这仍然属于模型并行，因为单个样本的前向传播可能需要多块 GPU（不同 token 使用不同专家）。

### 组合策略

实践中，你会将这些策略组合起来。一个 70B 模型的常见配置可能是：使用 FSDP（第 4 章）提高内存效率，对最大的层使用一些张量并行（第 5 章），如果 GPU 足够多，再加入流水线并行。对于 MoE 模型，可以采用专家并行，并在专家组之间使用数据并行。

### 组合模式（混合并行）

下表列出了常见的组合模式。它们是基本策略的组合，本身并不是新的原语：

| 组合模式 | 组成原语 | 典型用途 | 代表性系统 |
| --- | --- | --- | --- |
| DP + TP | 数据 + 计算 | 大型稠密 LLM 训练 | Megatron-LM（第 5 章） |
| DP + PP | 数据 + 计算 | 内存受限的深层模型 | GPipe + DDP（第 3 章） |
| DP + TP + PP | 数据 + 计算 | 数千块 GPU 的训练 | Megatron-DeepSpeed（第 5 章） |
| DP + EP | 数据 + 计算 | 稀疏 MoE 模型 | DeepSpeed-MoE（第 5 章） |
| FSDP + TP | 状态 + 计算 | 高内存效率的大型 LLM | PyTorch FSDP（第 4 章）+ Megatron（第 5 章） |

<!-- PDF page 128 -->

| 组合模式 | 组成原语 | 典型用途 | 代表性系统 |
| --- | --- | --- | --- |
| ZeRO-3 + PP | 状态 + 计算 | 超大规模模型 | DeepSpeed（第 5 章） |
| TP + 上下文并行 | 计算 + 计算 | 长上下文推理 | vLLM（第 6 章）/ SGLang（第 7 章） |

大多数人不会从零实现这些策略，而是使用 PyTorch 的 DDP（第 3 章）/FSDP（第 4 章）、DeepSpeed 的 ZeRO（第 5 章），或 Megatron-LM（第 5 章）这类负责处理张量并行细节的库。不过，了解底层发生了什么，有助于在出现问题时排查原因。

## 策略选择：选择合适的方法

下面介绍一种系统化的思考方式。

### 训练策略决策树

图 2.5 提供了一棵系统化的决策树，用来指导训练策略的选择。

**步骤 1：一个完整的模型副本能否放入单台设备？**

如果能，就使用**复制式数据并行（DDP）**（见第 3 章）。它很简单，而且只要通信没有占据主导，就能获得不错的加速效果。对于大多数模型，这是起点。

如果不能，就转向分片式数据并行。

**步骤 2：使用分片式数据并行（FSDP/ZeRO）**

FSDP（见第 4 章）或 ZeRO-3（见第 5 章）会对参数、梯度和优化器状态进行分片。仅这样做可能就已经足够：在增加模型并行之前，先尝试这种方法。

<!-- PDF page 129 -->

**步骤 3：单个样本的计算是否拆分到了多台设备？**

如果仍然受内存限制，或者希望获得更高的吞吐量，可能就需要拆分计算。这时才真正引入模型并行。

**步骤 4：如何拆分计算？**

- **张量/注意力头/隐藏维度**：使用**张量并行**（见第 5 章）。适合单块 GPU 放不下的大层。由于每层都要通信，因此需要高速互连（NVLink 或高带宽 InfiniBand）。
- **序列长度**：使用**序列并行**（见第 5 章）。对于很长的序列，通常与张量并行结合使用。
- **层/阶段**：使用**流水线并行**（见第 5 章）。当 GPU 数量足以分摊各层时，适用于深层模型。要注意流水线气泡。
- **专家/稀疏路由**：使用**专家并行**（见第 5 章）。仅适用于 MoE 模型。需要良好的负载均衡。

**步骤 5：混合组合**

大多数大模型会组合使用多种策略：

- **DP + TP**：节点间使用数据并行，节点内使用张量并行。
- **DP + PP**：将数据并行与流水线阶段结合。
- **DP + TP + PP**：三者结合，用于超大模型。
- **DP + EP**：将数据并行与专家并行结合，用于 MoE。

**步骤 6：系统级优化**

如果内存仍然不足：

- **激活检查点**：在反向传播期间重新计算激活值（几乎总是与 FSDP 一起使用，见第 4 章）。
- **CPU/NVMe 卸载**：将优化器状态或参数移出 GPU（速度较慢，但能够支持更大的模型）。

<!-- PDF page 130 -->

![图 2.5：训练策略决策树](assets/original/page-130-image-01.png)

*图 2.5：训练策略决策树*

图中文字对照：

- “一个完整的模型副本能否放入单台设备？”——“是”：复制式数据并行（DDP），简单的起点；“否”：对参数、梯度和优化器状态分片？→分片式数据并行（FSDP / ZeRO-3）。
- “仍受内存限制”→“单个样本的计算是否跨设备拆分？”各分支为：“大层”→张量并行（注意力头/隐藏维度）；“长序列”→序列并行（长序列）；“深层模型”→流水线并行（层/阶段拆分）；“稀疏/MoE”→专家并行（MoE 模型）。
- “仍需进一步扩大规模？（混合组合）”→三维并行（DP + TP + PP）→“内存仍然不足？”——“是”：系统级优化，包括激活检查点和 CPU/NVMe 卸载。

<!-- PDF page 131 -->

### 训练的关键考量

**网络拓扑很重要。** 如果系统中有些 GPU 对通过 NVLink 相连，另一些则通过 PCIe 相连，应尽量把通信密集型操作（如张量并行）安排在 NVLink 连接的 GPU 对上。PyTorch 和大多数框架不会自动完成这件事，因此可能需要手动设置进程组或设备放置方式。

**互连速度决定哪些方案可行。** 张量并行每层都需要通信，因此必须有高速互连（节点内使用 NVLink，节点间使用 InfiniBand）。如果只有 PCIe，就避免使用张量并行，采用 FSDP/ZeRO 或流水线并行。

**内存与吞吐量之间的取舍。** FSDP/ZeRO 能最大化内存效率，但未必提高吞吐量。张量并行可以通过拆分大层来提高吞吐量，但每块 GPU 会占用更多内存。如果 GPU 数量足够多，而且能够让流水线持续满载，流水线并行也能提高吞吐量。

> 译注：“只有 PCIe 就避免使用张量并行”以及“每块 GPU 会占用更多内存”均保留作者的经验性表述。前者不是功能限制，后者没有明确比较基线，实际取舍需要结合模型、分片布局和通信性能判断。

**从简单方案开始，仅在需要时增加复杂度。** 大多数模型仅用 DDP 或 FSDP 就能训练。每增加一种并行策略，都会增加复杂度和潜在的故障方式。

### 推理策略决策树

推理与训练的约束不同（见第 6 章和第 9 章）。推理无需存储梯度或优化器状态，但需要处理注意力的 KV 缓存，而且在许多情况下，延迟比吞吐量更重要。图 2.6 提供了一棵系统化的决策树，用来指导推理策略的选择。

**步骤 1：要扩展的是单个请求，还是多个请求？**

如果要为多个请求提供服务，先从**请求级并行**入手（见第 7 章）：

- **批处理**：将多个请求组成批次，以提高 GPU 利用率。
- **多个模型副本**：运行模型的多个副本，为更多并发请求提供服务。
- **负载均衡服务**：将请求分配到各个副本。

如果要扩展单个请求的处理能力（例如模型非常大或上下文很长），则转向模型并行。

**步骤 2：模型计算能否容纳在单台设备上？**

如果能，就使用配合优化内核的**单 GPU 推理**：

- **FlashAttention**：经过优化的注意力内核，可减少内存占用并提高速度。
- **量化**：使用 INT8/INT4 量化，减少内存占用并提高吞吐量。
- **内核融合**：合并操作，减少内核启动开销。

<!-- PDF page 132 -->

如果不能，就需要模型并行推理。

**步骤 3：如何拆分计算？**

- **张量/注意力头/隐藏维度**：使用**张量并行**。常见于 vLLM（见第 6 章）和 TensorRT-LLM 等推理系统。需要高速互连。
- **长上下文/KV**：使用**上下文并行**（见第 6 章）。当上下文窗口无法放入单块 GPU 时，它对于长上下文推理至关重要。它将注意力计算和 KV 缓存拆分到多块 GPU 上。
- **层/阶段**：使用**流水线并行**。它在推理中不如在训练中常见，但对于既非常庞大又希望保持低延迟的模型很有用。
- **专家**：使用**专家并行**。仅适用于 MoE 模型。将 token 路由到不同 GPU 上的专家。

**步骤 4：内存或 KV 缓存是否是瓶颈？**

对于推理，KV 缓存可能成为主要的内存瓶颈，尤其是在上下文很长、并发请求很多时。可以使用系统级服务技术：

- **KV 缓存分页 / PagedAttention**：将 KV 缓存内存虚拟化，使你能够服务比 GPU 内存原本可容纳数量更多的并发请求。vLLM 使用了这种技术（见第 6 章）。
- **KV 缓存分离**：将 KV 缓存存储在独立设备或 CPU 内存中，按需获取。适用于特别长的上下文（见第 6 章）。
- **CPU/NVMe 卸载**：将模型参数或 KV 缓存移出 GPU。虽然较慢，但能够服务更大的模型或更多并发请求（见第 9 章）。

> 译注：PagedAttention 这一条按原书保留。分页管理本身并不会增加 GPU 的物理内存容量；这里的并发提升应理解为更有效地使用既有容量，不应据此认为分页就能无条件存放超出物理容量的数据。

<!-- PDF page 133 -->

![图 2.6：推理策略决策树](assets/original/page-133-image-01.png)

*图 2.6：推理策略决策树*

图中文字对照：

- “要扩展单个请求，还是多个请求？”——“多个”：请求级并行，包括批处理、模型副本和负载均衡；“单个/大型”：模型计算能否容纳在单台设备上？
- “是”：单 GPU 优化，包括 FlashAttention、量化（INT8/4）和内核融合；“否”：如何拆分计算？
- 按“注意力头/隐藏维度”拆分：张量并行（vLLM / TRT-LLM）；按“长上下文”拆分：上下文并行（长上下文/KV 拆分）；按“层”拆分：流水线并行（逐层拆分）；按“MoE”拆分：专家并行（MoE 模型）。
- “内存或 KV 缓存是否是瓶颈？”——“容量”：PagedAttention（虚拟化 KV 缓存）；“严格的内存限制”：卸载（CPU/NVMe/分离）。

### 推理的关键考量

- **延迟与吞吐量。** 服务系统关注首 token 时间（TTFT）与每 token 延迟；模型并行每层都会增加通信，因此只在需要时使用（第 6 章、第 9 章）。
- **KV 缓存。** 与训练不同，在长上下文和高并发情况下，内存占用主要来自 KV 缓存；PagedAttention 及相关技术至关重要（第 6 章）。
- **批处理和副本。** 在考虑 TP 之前，先采用模型副本和请求批处理（第 6 章、第 7 章、第 9 章）。
- **量化。** INT8/INT4 往往能让模型无需重新训练就放入单块 GPU（第 6 章）。
- **从简单方案开始。** 先尝试单 GPU 配合量化与融合内核，再考虑 TP/PP（第 6 章）。

<!-- PDF page 134 -->

### 实用建议

- **先分析性能，再做优化。** 用 nvidia-smi 观察显存使用情况，用 PyTorch 的 profiler 查看时间花在哪里。你可能认为瓶颈在通信，但也可能是数据加载或其他环节。
- **GPU 集合通信使用 NCCL。** 它经过优化，会自动处理 NVLink。其他后端（GLOO、MPI）的速度较慢。
- **混合精度有帮助。** FP16 或 BF16 能将显存与带宽需求减半。大多数模型都能正常使用混合精度训练，并获得显著加速。
- **留意 NUMA。** 如果使用多插槽系统，尽量让进程留在同一个 NUMA 节点上。跨 NUMA 通信会增加延迟。
- **先进行小规模测试。** 先让并行策略在 2–4 个 GPU 上工作，再扩展到多个节点。小规模时调试要容易得多。

## 动手实践：硬件检查与带宽测试

在设计分布式训练策略之前，了解硬件拓扑和带宽特征至关重要。本实践部分将带你检查 GPU 硬件、测量显存带宽，并对 GPU 间通信进行基准测试。

### 环境设置

代码示例位于 `code/` 目录。如果尚未克隆仓库，请运行：

```bash
git clone https://github.com/PacktPublishing/Distributed-AI-Systems
cd Distributed-AI-Systems/chapter2-gpu-hardware-networking-and-parallelism-strategies
```

运行这些示例需要一台至少配备一个 GPU 的机器，最好有多个 GPU。多 GPU 测试需要两个或更多通过 NVLink 或 PCIe 连接的 GPU。

### 第 1 步：检查 GPU 硬件

首先验证 GPU 配置并收集基本硬件信息。运行 `check_cuda.py` 脚本（预计耗时**远小于一秒**）：

```bash
python code/check_cuda.py
```

<!-- PDF page 135 -->

该脚本显示关键 GPU 信息：

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Number of GPUs: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU {i}: {props.name}")
    print(f"  Total memory: {vram_gb:.1f} GB")
    print(f"  Compute capability: {props.major}.{props.minor}")
    print(f"  Multiprocessors: {props.multi_processor_count}")
```

**代码说明：**

- 第 2 行：检查系统是否支持 CUDA。
- 第 3 行：获取 GPU 总数。
- 第 5 行：获取每个 GPU 的属性。
- 第 6 行：将显存容量从字节换算为 GB。

H100 系统上的示例输出：

```text
CUDA available: True
CUDA version: 12.1
Number of GPUs: 8

GPU 0: NVIDIA H100
  Total memory: 80.0 GB
  Compute capability: 9.0
  Multiprocessors: 132
...
```

这确认 GPU 已被检测到，并显示显存容量、计算能力和多处理器数量。计算能力（H100 为 9.0）表明支持哪些 CUDA 功能。

> 译注：原书示例输出包含 CUDA version，而本页展示的代码片段没有打印该字段；两者均按原文保留。代码按 1024³ 换算的容量严格说是 GiB，原书标为 GB。

### 第 2 步：检查硬件拓扑

要了解 GPU 如何连接，使用 nvidia-smi 检查拓扑（**立即完成**，无需运行训练作业）：

```bash
nvidia-smi topo -m
```

<!-- PDF page 136 -->

该命令显示 GPU 之间连接方式的连接矩阵。关注以下标记：

- **NV18、NV12、NV4**：NVLink 连接（很好，带宽高）。
- **PIX 或 PXB**：PCIe 连接（较慢，但仍可使用）。
- **NODE 或 SYS**：跨越 NUMA 边界（增加延迟）。

显示 NVLink 连接的示例输出：

```text
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18
```

所有 GPU 都显示 NV18 连接，意味着每个 GPU 都能以 NVLink 速度与其他每个 GPU 通信，这非常适合张量并行及其他通信密集型策略。

你还可以检查 PCIe 代际和通道宽度：

```bash
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
```

这会显示 PCIe Gen 4/5 和 x16 宽度，它们决定 CPU-GPU 带宽（每个方向约 31–64 GB/s）。

### 第 3 步：测量单 GPU 显存带宽

测试 GPU 间通信之前，先通过测量单 GPU 显存带宽建立基线。它可以告诉你每个 GPU 的最大显存吞吐量：

```bash
python code/bandwidth_test.py
```

在现代 GPU 上预计耗时**几秒**（针对 64 MB 张量进行 200 次类似预热的迭代）。

脚本通过在 GPU 显存内部复制数据测量带宽。每次 `copy_` 都会读取 a 并写入 b，因此每次迭代按张量大小的 **2 倍**计算流量，即读取与写入流量之和：

<!-- PDF page 137 -->

<!-- 以下连续代码跨原PDF136–137页；行号说明对应原书1–20行。 -->

```python
import torch
import time
size_mb = 64
iterations = 200
nbytes = size_mb * 1024 * 1024
a = torch.randn(nbytes // 4, device='cuda')
b = torch.empty_like(a)
# 预热
for _ in range(10):
    b.copy_(a)
torch.cuda.synchronize()
# 基准测试
t0 = time.time()
for _ in range(iterations):
    b.copy_(a)
torch.cuda.synchronize()
t1 = time.time()
bytes_moved = 2 * nbytes * iterations  # 每次迭代读取 a 并写入 b
bandwidth_gb_per_s = bytes_moved / (1024**3) / (t1 - t0)
print(f"Effective bandwidth (read+write): {bandwidth_gb_per_s:.2f} GB/s")
```

**代码说明：**

- 第 6 行：在 GPU 上创建张量（float32 每个元素为 4 字节）。
- 第 7 行：创建同样大小的空张量。
- 第 10 行：在 GPU 显存内部复制数据。
- 第 18 行：每次复制移动 2 × nbytes 字节（从 a 读取，向 b 写入）。

示例结果（取决于硬件）：

```text
GPU Memory Bandwidth Test
Data size: 64 MB
Iterations: 200
Effective bandwidth (read+write): 1980.45 GB/s
```

典型的有效复制带宽（读取与写入合计）：

- **H100**：2–3 TB/s（2000–3000 GB/s）。
- **A100**：1.5–2 TB/s（1500–2000 GB/s）。
- **H200**：2–3 TB/s（2000–3000 GB/s）。

如果测得的带宽明显偏低，可能存在显存带宽饱和或其他瓶颈。这条基线有助于判断显存带宽是否限制了训练性能。

### 第 4 步：对 GPU 间通信进行基准测试

对于分布式训练，GPU 间通信带宽往往比单 GPU 显存带宽更关键。`allreduce_microbench.py` 脚本测量多个 GPU 上的 AllReduce 性能；使用 torchrun 启动它，方式与在第 1 章中运行

<!-- PDF page 138 -->

`distributed_basic_test.py` 相同。采用下面的默认参数（100 MB 张量、50 次迭代），在 2–4 个 GPU 上预计耗时约**几秒到几十秒**，而不是几分钟。

```bash
torchrun --nproc_per_node=2 code/allreduce_microbench.py
```

使用 4 个 GPU 时：

```bash
torchrun --nproc_per_node=4 code/allreduce_microbench.py
```

脚本为 `dist.all_reduce` 计时，并报告两个带宽数值。**算法带宽**是 NCCL 基准测试采用的指标：每个 rank 持有 size_mb 大小的数据，全部 n 个 rank 都参与，因此有效吞吐量为 `n × size / time`。**总线带宽**根据环形 AllReduce 中实际通过互连的数据量进行调整：n 个 rank 中，每个 rank 的传输量约为其张量大小的 `2×(n−1)/n` 倍，即每次迭代总共传输 `2×(n−1)×size`：

```python
import torch.distributed as dist
size = size_mb * 1024 * 1024 // 4  # 每个 GPU 上的 float32 元素数
tensor = torch.ones(size, device=f'cuda:{local_rank}')
for _ in range(warmup):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
start = time.time()
for _ in range(iterations):
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
torch.cuda.synchronize()
elapsed = time.time() - start
size_bytes = size_mb * 1024 * 1024
n = world_size
alg_bytes = size_bytes * n * iterations
bus_bytes = size_bytes * 2 * (n - 1) * iterations  # 环形：每个 rank 为 2*(n-1)/n，再乘 n
ranks
alg_bw_gb_s = alg_bytes / (1024**3) / elapsed
bus_bw_gb_s = bus_bytes / (1024**3) / elapsed  # 等于 alg_bw * 2*(n-1)/n
```

> 译注：原书第 15 行注释末尾排为“× n”，第 16 行单独出现 `ranks`；这里保留该独立行，没有擅自修复。它疑似原书换行错误，可能导致片段运行失败。另外，本段按全体 rank 的合计数据量计算带宽；“NCCL 基准测试采用的指标”这一表述及随后数值均按原书保留，不据此替换为其他统计口径。

**代码说明：**

- 第 3 行：每个 GPU 上以 float32 元素数表示的张量大小。

<!-- PDF page 139 -->

- 第 5 行：AllReduce 对所有 rank 的张量求和。
- 第 15 行：环形 AllReduce 每次迭代在网络上传输约 2×(n−1)×size 字节（NCCL 也可能选择树形算法）。

两个通过 NVLink 连接的 GPU 的示例输出（数值随硬件和驱动而变化）：

```text
AllReduce Benchmark Results
World size: 2 GPUs
Tensor size: 100 MB per GPU
Iterations: 50
Total time: 0.248 seconds
Algorithm bandwidth: 40322.58 MB/s (39.38 GB/s)
Bus bandwidth (ring estimate): 40322.58 MB/s (39.38 GB/s)
```

当 n = 2 时，环形系数 2×(n−1)/n 为 1，因此算法带宽和总线带宽相同。对于 4 个 GPU，在环形模型下总线带宽是算法带宽的 1.5 倍。

预期的 **AllReduce 总线带宽**（取决于消息大小；100 MB 属于合理范围）：

- **通过 NVLink 连接的 GPU**：通常为几十 GB/s 到较低的数百 GB/s 区间。
- **仅通过 PCIe 连接的 GPU 对**：通常约为 10–50 GB/s。

这些数值是有效集合通信吞吐量，并非数据手册中的 **NVLink 链路峰值规格**（Ampere 到 Hopper 每个 GPU 为 300–900 GB/s，Blackwell B200 最高为 1.8 TB/s）。如果 AllReduce 带宽远低于上述范围，请用 `nvidia-smi topo -m` 检查拓扑。仅通过 PCIe 连接的 GPU 带宽会明显更低，这会影响哪些并行策略可行。

### 第 5 步：分析结果

将实测带宽与理论值进行比较：

| 指标 | 你的系统 | 预期范围 | 说明 |
| --- | --- | --- | --- |
| 单 GPU HBM | ? GB/s | H100：2–3 TB/s；A100：1.5–2 TB/s | 较低的数值表明显存瓶颈 |
| GPU 间 AllReduce（NVLink） | ? GB/s | 几十到较低的数百 GB/s 区间（总线带宽） | 来自第 4 步；取决于消息大小 |

<!-- PDF page 140 -->

| 指标 | 你的系统 | 预期范围 | 说明 |
| --- | --- | --- | --- |
| GPU 间 AllReduce（PCIe） | ? GB/s | 约 10–50 GB/s（总线带宽） | 远慢于 NVLink |

**这些数值意味着什么：**

- **HBM 带宽高，但 GPU 间带宽低**：系统适合单 GPU 工作负载，但难以应对通信密集型并行方式（张量并行、频繁 AllReduce）。优先考虑 FSDP/ZeRO 或流水线并行。
- **GPU 间带宽高（NVLink）**：系统可以高效使用张量并行及其他通信密集型策略。所有 GPU 通过 NVSwitch 连接是理想情况。
- **GPU 间带宽低（仅 PCIe）**：避免张量并行，否则通信开销将占主导。采用通信频率较低的 FSDP/ZeRO 或流水线并行。

这些测量可以帮助你为硬件选择合适的并行策略。在后续章节，我们会了解 DDP、FSDP 及其他框架如何使用这些通信原语；不过，在调试性能问题时，理解底层带宽特征很有帮助。

对于实际工作负载，你会使用 PyTorch 或 DeepSpeed 的高层 API，但当结果不符合预期时，理解底层发生了什么会有所帮助。

有了这些硬件基础，我们就可以开始构建分布式训练系统。第 3 章将深入探讨 PyTorch DDP（DistributedDataParallel），这是实现复制式数据并行最常见的方式。DDP 是分布式训练的主力，大多数生产训练流水线都在使用它；理解其工作原理是构建可扩展 AI 系统的关键。我们将介绍配置方法、常见陷阱、调试技术，以及如何针对自己的工作负载进行优化。

## 代码总结

- `nvidia-smi`：监控 GPU 状态和利用率的命令行工具。
- `torch.cuda.device_count()`：获取可用 CUDA 设备的数量。
- `torch.cuda.get_device_name()`：获取 CUDA 设备的名称。
- `torch.cuda.is_available()`：检查 CUDA 是否可用。
- `torch.distributed.get_world_size()`：获取分布式组中的进程总数。

<!-- PDF page 141 -->

- `torch.distributed.get_rank()`：获取当前进程的 rank。
- `torch.distributed.get_backend()`：获取后端名称（如 'nccl'、'gloo'）。
- `nvidia-ml-py`：用于查询 NVIDIA GPU 信息的 Python 库。
- `ibstat`：检查 InfiniBand 适配器状态的命令。

## 注释与参考资料

1. GPU 显存容量数据来自 NVIDIA 规格：A100（2020 年，80GB）、H100（2022 年，80GB HBM3）、H200（2023 年，141GB HBM3e）、B200（2024 年，192GB）。每一代通常都会增加 HBM 容量和 NVLink 带宽，因此，尽管图中展示的是具有代表性的已部署 SKU，后续旗舰 GPU 也遵循同样趋势。模型显存需求根据已公布的参数量（见 `@tbl:model-comparison`）按 BF16 精度计算（每个参数 2 字节）：GPT-3 175B（2020 年，约 350GB）、LLaMA-2 70B（2023 年，约 140GB）、DeepSeek-V2 236B（2024 年，约 472GB）、DeepSeek-V3 671B（2025 年，约 1342GB）、DeepSeek-V4-Pro 1.6T（2026 年，约 3200GB）。图中采用这些已披露的里程碑数据，省略了更大的近似参数量（表中以 ~ 标记）。所示数值仅代表模型权重的单 GPU 显存需求；实际训练还需要为梯度、优化器状态和激活值分配额外显存，因此更需要分布式训练。
2. Chowdhery 等，《PaLM: Scaling Language Modeling with Pathways》，*Journal of Machine Learning Research* 24（2023）：1–113，附录 B（每个 token 的矩阵乘法计算量为 6N FLOPs，以及模型 FLOPs 利用率）。Kaplan 等，《Scaling Laws for Neural Language Models》，arXiv:2001.08361，2020 年。
3. NVIDIA，《NVIDIA H100 Tensor Core GPU Architecture》，白皮书，2022 年，[Hopper 架构资料](https://resources.nvidia.com/en-us-hopper-architecture)（支持 FP8 的 Transformer Engine；Transformer 模型训练吞吐量最高可达 A100 的 6 倍）。关于经过独立审计的大型语言模型训练结果，请参阅 NVIDIA，《Breaking MLPerf Training Records with NVIDIA H100 GPUs》，技术博客，2023 年，[技术博客原文](https://developer.nvidia.com/blog/breaking-mlperf-training-records-with-nvidia-h100-gpus/)（MLPerf Training 3.0；使用 Transformer Engine 和 FP8 的 GPT-3 175B 与 BERT）。

> 译注：`@tbl:model-comparison` 是原书未解析的交叉引用，按原样保留。本条参考资料中的型号、年份、参数量及容量均沿用原书口径，未改写为现时事实。

> 译注：参考资料第 1 条称图中省略未披露模型的近似参数量，但图 2.1 实际包含“含未披露模型的前沿估计”曲线，两处存在原书内部不一致；图和参考资料均按原样保留。

## 练习

### GPU 硬件检查器

实现一个全面的 GPU 硬件检查函数，收集可用 GPU 的详细信息。

<!-- PDF page 142 -->

**要求：**

- 函数签名：

  ```python
  inspect_gpu_hardware()
  ```

- 为每个 GPU 返回一个包含下列键的字典：
  - `name`：GPU 名称。
  - `memory_total_gb`：总显存，单位为 GB。
  - `memory_free_gb`：可用显存，单位为 GB。
  - `compute_capability`：字符串形式的计算能力（如 "9.0"）。
  - `multiprocessor_count`：流式多处理器数量。
  - `cuda_version`：CUDA 版本。
- 处理 CUDA 不可用的情况（返回空列表）。
- 打印格式化的汇总表，显示全部 GPU 信息。

**测试你的函数：**

```python
import torch

gpu_info = inspect_gpu_hardware()
print(f"Found {len(gpu_info)} GPU(s)")

for i, info in enumerate(gpu_info):
    print(f"\nGPU {i}:")
    print(f"  Name: {info['name']}")
    print(f"  Memory: {info['memory_total_gb']:.1f} GB total, "
          f"{info['memory_free_gb']:.1f} GB free")
    print(f"  Compute Capability: {info['compute_capability']}")
    print(f"  Multiprocessors: {info['multiprocessor_count']}")
```

### 显存需求计算器

实现一个函数，计算使用不同精度和优化器配置训练模型时的显存需求。

<!-- PDF page 143 -->

**要求：**

- 函数签名：

  ```python
  calculate_training_memory(num_params, precision='bf16', optimizer='adam',
  batch_size=1, seq_length=2048)
  ```

- 计算以下部分的显存需求：
  - 模型参数（权重）。
  - 梯度（与参数大小相同）。
  - 优化器状态：
    - Adam：参数大小的 2 倍（动量 + 方差）。
    - SGD：参数大小的 1 倍（仅动量）。
  - 激活值：近似为 `batch_size × seq_length × hidden_size × num_layers × bytes_per_element`。
- 精度选项：'fp32'（4 字节）、'bf16'/'fp16'（2 字节）、'int8'（1 字节）。
- 返回包含各部分明细的字典：`{'parameters': ..., 'gradients': ..., 'optimizer': ..., 'activations': ..., 'total': ...}`。
- 所有数值均以 GB 为单位。

**测试你的函数：**

```python
# 70B 参数模型，使用 BF16 和 Adam 优化器
memory = calculate_training_memory(
    num_params=70e9,
    precision='bf16',
    optimizer='adam',
    batch_size=4,
    seq_length=2048
)

print("Memory Requirements (GB):")
for key, value in memory.items():
    print(f"  {key}: {value:.2f} GB")
```

> 译注：原题的激活值估算需要 hidden_size 和 num_layers，但函数签名没有提供这两个参数，也未说明如何确定它们；此处保留原题要求，不补写实现或假设。

> 译注：本题将 SGD 按含动量状态的情形计算；优化器状态与参数采用同一字节大小、以及 INT8 训练选项，均属于原题的简化计算口径，不构成通用训练显存公式。

### 拓扑检测与分析

实现一个函数，解析 `nvidia-smi topo -m` 的输出，检测 GPU 互连拓扑。

<!-- PDF page 144 -->

**要求：**

- 函数签名：

  ```python
  analyze_gpu_topology()
  ```

- 使用 subprocess 运行 `nvidia-smi topo -m` 并捕获输出。
- 解析拓扑矩阵，识别：
  - 通过 NVLink 连接的 GPU（查找 NV18、NV12、NV4）。
  - 仅通过 PCIe 连接的 GPU（查找 PIX、PXB）。
  - 全互连情况（所有 GPU 都能通过 NVLink 到达其他所有 GPU）。
- 返回包含以下内容的字典：
  - `num_gpus`：GPU 数量。
  - `nvlink_pairs`：通过 NVLink 连接的 GPU 对列表。
  - `pcie_only_pairs`：仅通过 PCIe 连接的 GPU 对列表。
  - `has_all_to_all_nvlink`：布尔值，表示是否所有 GPU 都与其他所有 GPU 通过 NVLink 连接。
  - `recommended_parallelism`：根据拓扑建议的并行策略。

**测试你的函数：**

```python
import subprocess

topology = analyze_gpu_topology()
print(f"Number of GPUs: {topology['num_gpus']}")
print(f"NVLink pairs: {topology['nvlink_pairs']}")
print(f"PCIe-only pairs: {topology['pcie_only_pairs']}")
print(f"All-to-all NVLink: {topology['has_all_to_all_nvlink']}")
print(f"Recommended strategy: {topology['recommended_parallelism']}")
```

### 并行策略选择器

实现一个函数，根据模型大小、硬件拓扑和训练要求推荐并行策略。

**要求：**

- 函数签名：

  ```python
  recommend_parallelism_strategy(model_size_gb, num_gpus, topology_info,
  has_nvlink_all_to_all, training_type='training')
  ```

<!-- PDF page 145 -->

- 考虑以下因素：
  - 模型大小与单 GPU 显存的关系。
  - 拓扑（NVLink 全互连与仅 PCIe 连接）。
  - 训练与推理的要求。
- 返回包含以下内容的字典：
  - `primary_strategy`：主要并行方式（DDP、FSDP、TP、PP 或混合方式）。
  - `reasoning`：选择该策略的原因说明。
  - `alternative_strategies`：其他可行方案的列表。
  - `estimated_gpu_count`：所需的最少 GPU 数量。
  - `memory_per_gpu_gb`：每个 GPU 的预计显存用量。

**测试你的函数：**

```python
# 70B 模型（BF16 下为 140 GB），运行于 8 个 NVLink 全互连的 GPU
strategy = recommend_parallelism_strategy(
    model_size_gb=140,
    num_gpus=8,
    topology_info={'has_all_to_all_nvlink': True},
    has_nvlink_all_to_all=True,
    training_type='training'
)

print(f"Recommended: {strategy['primary_strategy']}")
print(f"Reasoning: {strategy['reasoning']}")
print(f"Estimated GPUs needed: {strategy['estimated_gpu_count']}")
print(f"Memory per GPU: {strategy['memory_per_gpu_gb']:.1f} GB")
```

> 译注：原题要求比较模型大小与单 GPU 显存，但函数签名未显式提供单 GPU 容量，测试中的 topology_info 也只有连接性信息；此处保留题目条件，不补写容量假设或练习答案。

<!-- PDF page 146 -->

### 预期学习成果

完成这些练习后，你应该能够：

- 使用 PyTorch 和 CUDA API，以编程方式查询 GPU 硬件属性。
- 计算以不同精度和优化器训练大模型时的显存需求。
- 解析并理解 nvidia-smi 提供的 GPU 拓扑信息。
- 区分 GPU 之间的 NVLink 与 PCIe 连接。
- 根据模型大小和硬件拓扑推荐合适的并行策略。
- 理解 GPU 互连与并行效率之间的关系。

<!-- PDF page 147 -->

<!-- 原 PDF 本页为空白页；已逐页渲染并目视确认。 -->


<a id="chapter-03"></a>

<!-- PDF page 148 -->

# 第 3 章 使用 PyTorch DDP 进行分布式训练

使用 DistributedDataParallel 将训练扩展到多张 GPU。

> 寻找终极算法，就是寻找规模。
>
> ——Richard Sutton

## DDP 的内部工作机制

在第 2 章中，我们探讨了使分布式训练成为可能的硬件基础和并行策略。现在转向具体实现：DistributedDataParallel（DDP），即 PyTorch 进行数据并行分布式训练的标准方式。DDP 使你能够真正把训练扩展到多张 GPU，无论这些 GPU 位于同一台机器，还是分布在整个集群中。

核心思想很简洁：在每张 GPU 上复制模型，将数据划分到各 GPU，并在每次反向传播之后同步梯度。每张 GPU 处理不同的数据 batch，独立计算梯度，然后所有 GPU 一起对梯度求平均。这样既能利用并行计算，也能确保各模型副本保持同步。

<!-- PDF page 149 -->

![图 3.1：DDP 工作流](assets/original/page-149-image-01.png)

**图 3.1：DDP 工作流。** 图中 Dataloader 为数据加载器，Model 为模型，Forward/Backward pass 为前向／反向传播，Synchronize gradients 为同步梯度，Update Model 为更新模型。数据分别进入 GPU0–GPU3，再经梯度同步更新各模型副本。

图 3.1 展示了完整的 DDP 训练工作流。数据从 DataLoader 流向各 GPU 的数据分片，经过前向和反向传播，然后在更新模型参数之前跨所有 GPU 同步梯度。关键操作发生在反向传播期间：DDP 使用高效的集合通信原语（例如 AllReduce），自动聚合所有进程的梯度，并确保每个进程获得相同的更新后参数。

### 基本流程

按照图 3.1 的工作流，DDP 的一个训练步骤包含以下过程：

1. **前向传播**：每个进程在自己的数据分片上执行前向计算。所有进程的模型相同，但由于使用了 DistributedSampler，各进程看到的数据不同。如图所示，数据从 DataLoader 流向各 GPU 的数据分片，再进入模型执行前向计算。
2. **反向传播**：每个进程在本地计算梯度。此时 DDP 开始介入：它收集所有梯度，而不是让各进程独立更新模型。反向传播在所有 GPU 上并行计算每个参数的梯度。
3. **梯度同步**：DDP 使用 AllReduce（在 GPU 上通过 NCCL 实现）对所有进程的梯度求和，再除以 `world_size`，使每个 rank 持有平均梯度，也就是在单张 GPU 上使用全局 batch 时得到的同样更新。

<!-- PDF page 150 -->

   这是图 3.1 中央展示的关键同步步骤：聚合所有 GPU 的梯度。
4. **参数更新**：每个进程使用同步后的梯度执行优化器更新。所有进程起始参数相同，使用的梯度也相同，因此最终得到相同参数。最后一步用同步梯度更新各模型副本，维持所有进程的一致性。

这就是数据并行：模型被复制，数据被分片。每张 GPU 处理不同 batch，并对梯度求平均。与之相比，后续章节介绍的模型并行会将模型本身拆分到不同 GPU 上。

### Data Parallel（DP）与 Distributed Data Parallel（DDP）

在 DDP 之前，PyTorch 提供了 DataParallel（DP）。它目前仍可使用，但已不推荐采用，应优先使用 DDP；官方文档即使对于单节点多 GPU 训练，也推荐 DistributedDataParallel。DP 使用单进程、多线程方式，只能在单台机器上运行。它有几个限制：Python 的 GIL 妨碍真正的并行；全部梯度同步集中在 GPU 0，形成瓶颈；并且无法扩展到多台机器。

Distributed Data Parallel（DDP）解决了这些限制。

DDP 使用多进程架构代替多线程。每张 GPU 在自己的进程中运行，避开 Python GIL 的限制，实现真正的并行。与 DP 不同，DDP 可以扩展到通过网络连接的多台机器。你不再局限于一台机器内的 GPU，而是可以在集群中使用数百乃至数千张 GPU 训练。

通信也更高效。DDP 使用 Ring AllReduce 和树形算法等经过优化的集合通信原语，将工作分摊到所有 GPU，而不是仅由 GPU 0 承担。每张 GPU 都参与梯度同步，无须某一张 GPU 完成全部工作。这消除了困扰 DP 的单 GPU 瓶颈。

DDP 还将梯度同步与计算重叠。一个梯度桶正在同步时，可以开始计算下一个桶。这隐藏了通信延迟，使整体训练更快。所有 GPU 平等参与梯度同步，整个系统的负载因此更加均衡。

出于这些原因，DDP 已成为分布式训练的标准方式，即使只在一台机器上，也应使用它。

<!-- PDF page 151 -->

### 梯度分桶：为什么重要

如果 DDP 对每个梯度张量分别同步，就会产生数千次小型 AllReduce 操作。每次 AllReduce 都有开销，包括网络延迟、kernel 启动开销和同步成本。解决方案是梯度分桶：DDP 将小梯度张量组成桶，并对整个桶执行 AllReduce。

其工作方式如下：DDP 分析模型的参数顺序，也就是参数在 `model.parameters()` 中出现的顺序。它根据大小将相邻参数组成桶。反向传播到达桶边界时，DDP 为该桶触发 AllReduce。默认桶大小是 25 MB，可以用 `bucket_cap_mb` 调整。

![图 3.2：按大小将参数分入梯度桶](assets/original/page-151-image-01.png)

**图 3.2：梯度分桶——按大小将参数放入桶。** 图中 P0–P6 是参数片段，横轴 Parameter size (MB) 表示参数大小，虚线表示桶边界（约 25 MB 和 50 MB 位置）。

图 3.2 展示了参数片段和桶边界。分桶能够减少通信开销，但存在取舍：桶越大，AllReduce 调用越少、开销越小，但同步开始得越晚，因为必须等整个桶就绪后才能使用其中的梯度。桶越小，同步开始得越早，但开销也越高。对大多数模型而言，默认的 25 MB 效果不错，不过对于特别大或特别小的模型，可以调整这一值。

### 通信与计算重叠

真正显著的性能收益来自通信与计算的重叠。DDP 对某个桶执行 AllReduce 时，反向传播可以继续计算下一个桶的梯度，从而将通信延迟隐藏在计算之后。

![图 3.3：反向计算与 AllReduce 重叠](assets/original/page-151-image-02.png)

**图 3.3：反向计算与 AllReduce 的重叠。** Compute 为计算，Comm 为通信，Backward 为反向计算，Time 为时间；两行任务在时间轴上交叠。

<!-- PDF page 152 -->

图 3.3 展示了这种重叠。DDP 通过以下方式实现它：

- 异步启动 AllReduce 操作。
- 使用 CUDA streams，使通信 kernel 与计算 kernel 重叠执行。
- 按桶就绪的顺序处理，而不一定按参数顺序处理。

要使重叠有效，桶边界之间需要有足够的计算量。如果模型参数很少，或层非常小，可能没有足够工作可供重叠。这时通信耗时会占主导，重叠带来的帮助不大。

可以通过性能分析检查重叠是否生效。如果 AllReduce 操作与反向计算同时发生，就说明正在重叠。如果 AllReduce 等所有梯度算完后才依次执行，就没有发生重叠，原因可能是模型太小，或某个同步点造成了阻塞。

### AllReduce 操作

AllReduce 是使 DDP 得以工作的核心集合通信操作。如第 1 章“集合通信操作”部分所述，AllReduce 接收所有进程的梯度、求和，再将结果分发回所有进程。在 GPU 上，DDP 通过 NCCL（NVIDIA Collective Communications Library）高效实现 AllReduce。NCCL 根据硬件拓扑自动选择 ring AllReduce、tree AllReduce 等算法。

![图 3.4：Ring AllReduce](assets/original/page-152-image-01.png)

**图 3.4：Ring AllReduce——四个 rank 之间按顺时针方向流动的数据。** 原图箭头依次连接 rank 0 → rank 1 → rank 2 → rank 3 → rank 0。

图 3.4 展示了环形拓扑：各 rank 排列成逻辑环，数据沿一个方向流动，例如顺时针。在 ring AllReduce 中，每个 rank 持有完整张量的一个数据块。

<!-- PDF page 153 -->

在第一阶段（reduce-scatter），每个 rank 将自己的块发给下一个 rank，同时接收前一个 rank 的块并累积部分和。经过 N−1 步（N 为 rank 数量），每个 rank 都拥有一个数据块的完整和。在第二阶段（all-gather），各 rank 交换这些已经归约的块，直到每个 rank 都拥有完整的归约结果。环形算法是带宽最优的：无论 N 为何，它只传输张量大小的 `2·(N−1)/N` 倍，并高效利用环中的每条链路。当检测到树形布局的延迟更低，或更符合物理互连（例如 NVLink、PCIe 或网络）时，NCCL 也可能选择 tree AllReduce 或其他变体。

理解正在使用哪种算法，有助于调试性能问题。如果梯度同步缓慢，可能的原因包括：（1）NCCL 选择的算法与拓扑不匹配，例如在物理结构不是环的网络上运行环形算法；（2）网络或互连带宽饱和；（3）消息过小，无法摊薄集合通信的固定成本。可以使用 `NCCL_DEBUG=INFO` 或 PyTorch profiler 查看 NCCL 的选择和耗时。将 AllReduce 时间与理论环形成本（张量大小除以单链路带宽）进行比较，可以判断瓶颈来自带宽还是延迟。

### 混合精度与梯度缩放

使用 FP16 混合精度时，梯度可能下溢而变为零，因为 FP16 的指数范围较窄。解决方法是梯度缩放：反向传播前将 loss 乘以一个缩放因子，再在优化器更新前将梯度还原。BF16 与 FP32 具有相同的指数范围，因此很少下溢，通常不需要 GradScaler；在支持的硬件上，`autocast(dtype=torch.bfloat16)` 往往已经足够。

![图 3.5：AMP 与 DDP](assets/original/page-153-image-01.png)

**图 3.5：AMP + DDP——缩放、反向传播、AllReduce、还原缩放、更新。** 图中 Scale loss 为缩放损失，Backward 为反向传播，Unscale 为还原缩放，Optimizer step 为优化器更新；原图保留各步骤的顺序和箭头。

图 3.5 展示了这条流水线。DDP 可以与 PyTorch 的 Automatic Mixed Precision（AMP，自动混合精度）配合工作。以下是 FP16 配合 GradScaler 的流程：

1. 缩放 loss：`loss = loss * scale`。
2. 反向传播：`loss.backward()`，梯度也会被缩放。
3. DDP AllReduce：同步缩放后的梯度。
4. 还原缩放：在优化器更新之前，将梯度除以 scale。
5. 更新缩放因子：根据梯度溢出检测结果调整缩放因子。

<!-- PDF page 154 -->

关键在于，DDP 同步的是已经缩放的梯度。每个进程先缩放自己的梯度，然后 DDP 对缩放后的梯度求和。AllReduce 结束后，所有进程都具有相同的缩放后梯度，再在优化器更新前还原缩放。

如果在 DDP 中使用 FP16 AMP，应使用 GradScaler：在用 DDP 包装模型之前创建它，并在每个进程上调用 `scaler.step()` 和 `scaler.update()`，而不是仅在 rank 0 上调用。BF16 训练通常可以省略 scaler。

### 缓冲区同步

DDP 不仅同步梯度，也会同步缓冲区。缓冲区是不需要梯度的模型参数，例如 BatchNorm 的运行均值和方差。前向传播期间，DDP 将 rank 0 的缓冲区广播到其他所有 rank，以确保一致性。

这一过程自动完成，但需要考虑性能：缓冲区同步增加了通信开销。如果模型具有很多缓冲区或很大的缓冲区，训练可能变慢。可以设置 `broadcast_buffers=False` 来禁用它，但前提是确定这些缓冲区不需要同步，例如未使用 BatchNorm，或已手动同步缓冲区。

对于大多数模型，保持默认的 `broadcast_buffers=True` 是正确选择。BatchNorm 及类似层需要同步统计量，才能在分布式训练中正确工作。

### DDP 前向传播的实现细节

理解 DDP 在前向传播期间如何维护模型一致性，有助于调试。在 PyTorch 中，所有模型都继承自 `torch.nn.Module`，其中维护两个关键字典：

- `_parameters`：需要梯度的网络参数。
- `_buffers`：持久保留的非参数数据，例如 BatchNorm 的运行均值和方差。

DDP 通过 `_sync_module_states` 保证模型一致性，在所有进程间同步 `_parameters` 和 `_buffers`。同步发生在两个位置：

1. **DDP 初始化期间**：创建 DDP 模型时，将 rank 0 的初始参数和缓冲区同步到其他所有 rank。
2. **每次前向传播之前**：若 `broadcast_buffers=True`（默认值），DDP 会在前向传播前同步缓冲区，使所有进程具有相同的缓冲区值。

<!-- PDF page 155 -->

这种同步使所有进程从相同的模型状态出发，对于在训练期间保持一致性至关重要。

### DDP 计算与通信重叠的实现

DDP 的重叠机制通过 autograd hooks、参数分桶和 reducer 组件实现，工作方式如下。

**Autograd hooks（自动微分钩子）**：DDP 在模型参数上注册钩子，反向传播计算出梯度时触发。钩子函数将该参数的梯度标记为可进行归约的“就绪”状态。

**参数分桶**：reducer 根据 `bucket_cap_mb` 设置将参数梯度组织成桶。参数大致按 `model.parameters()` 的逆序分配到桶中，因为反向传播按逆序计算梯度。这样，同一个桶内的梯度就能在相近时间就绪。

**Reducer**：桶内所有梯度就绪后，reducer 为这个桶启动异步 AllReduce。AllReduce 进行的同时，反向传播继续计算下一个桶的梯度，从而实现重叠。

**未使用的参数**：如果某个参数没有在前向传播中使用，例如在条件模型中，其梯度就永远不会就绪，使桶一直等待。设置 `find_unused_parameters=True`，会让 DDP 分析计算图，识别未使用的参数，并直接将其标记为就绪，无须等待其梯度。这会增加开销，但可以避免挂起。

核心在于：DDP 不会等全部梯度计算完成后才开始通信，而是桶一旦就绪就通信，使通信与尚在进行的计算相互重叠。

## 配置单节点 DDP

最简单的 DDP 配置是单节点多 GPU，即一台机器带有多张 GPU。大多数人从这里开始，也会在开发和较小规模训练时使用这种方式。

### 使用 torchrun（推荐）

现代的 DDP 训练启动方式是使用 `torchrun`（或较早 PyTorch 版本中的 `torch.distributed.run`）。`torchrun` 负责创建进程、设置环境变量和处理错误，是大多数场景下推荐的启动器。

<!-- PDF page 156 -->

以下是一个最小示例。可以将其保存为脚本，或使用本章目录中提供的 `code/train_ddp_single_mini.py`。示例跨原 PDF 第 156–157 页，下面完整合并。

<!-- PDF page 157 -->

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup():
    """初始化进程组并设置设备。"""
    # torchrun 自动设置这些环境变量
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    # 设置本进程使用的设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    # 初始化进程组
    dist.init_process_group(backend='nccl')
    return rank, local_rank, world_size, device

def cleanup():
    """清理进程组。"""
    dist.destroy_process_group()

def main():
    rank, local_rank, world_size, device = setup()
    # 创建模型并移到设备上
    model = nn.Linear(10, 1).to(device)
    model = DDP(model, device_ids=[local_rank])
    # 创建模拟数据
    data = torch.randn(64, 10).to(device)
    target = torch.randn(64, 1).to(device)
    # 训练步骤
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(10):
        # 对于真实数据，应在这里使用 DistributedSampler
        optimizer.zero_grad()
        output = model(data)
        loss = loss_fn(output, target)
        loss.backward()
        optimizer.step()
        if rank == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
    cleanup()

if __name__ == '__main__':
    main()
```

从本章目录启动它，或在命令中提供脚本路径：

```bash
torchrun --nproc_per_node=4 code/train_ddp_single_mini.py
```

这会启动四个进程，每张 GPU 对应一个进程（假设有四张 GPU）。`torchrun` 自动设置 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT` 环境变量。

示例输出如下：

```text
Epoch 0, Loss: 1.3706
Epoch 1, Loss: 1.3595
Epoch 2, Loss: 1.3488
Epoch 3, Loss: 1.3386
Epoch 4, Loss: 1.3287
Epoch 5, Loss: 1.3193
Epoch 6, Loss: 1.3103
Epoch 7, Loss: 1.3016
Epoch 8, Loss: 1.2932
Epoch 9, Loss: 1.2852
```

<!-- PDF page 158 -->

### 理解环境变量

使用 `torchrun` 时，以下环境变量会自动设置：

![图 3.6：单节点四 GPU 的 RANK、LOCAL_RANK 和 WORLD_SIZE](assets/original/page-158-image-01.png)

**图 3.6：单个四 GPU 节点上的 RANK、LOCAL_RANK、WORLD_SIZE。** 图中 Node 0 内的 GPU0–GPU3 分别对应 RANK=0–3、LOCAL_RANK=0–3；WORLD_SIZE=4。

图 3.6 展示了单节点四 GPU 情况下的 RANK 和 LOCAL_RANK，与前面的 `torchrun --nproc_per_node=4` 示例对应。各变量含义如下：

- `RANK`：本进程的全局 rank，范围从 0 到 `WORLD_SIZE-1`。
- `LOCAL_RANK`：本节点内的局部 rank，范围从 0 到每节点 GPU 数量减 1。
- `WORLD_SIZE`：进程总数。
- `MASTER_ADDR`：主节点 IP 地址，单节点情况下为 localhost。
- `MASTER_PORT`：进程组初始化使用的端口，由 `torchrun` 选择一个空闲端口。

单节点训练时，通常只需关注 `LOCAL_RANK`（设置当前进程使用哪张 GPU）和 `RANK`（识别负责日志、检查点的主进程）。

### 使用 DistributedSampler

数据并行的关键是确保每个进程看到不同数据。`DistributedSampler` 通过在进程间划分数据集来实现这一点。

![图 3.7：DistributedSampler 按 rank 划分数据集](assets/original/page-158-image-02.png)

**图 3.7：DistributedSampler 将数据集分片到各 rank。** 原图中 Dataset [0 .. N-1] 表示完整数据集，分为 Rank 0、Rank 1、Rank 2、Rank 3 四个区段。

<!-- PDF page 159 -->

图 3.7 展示了如何将完整数据集分成连续且互不重叠的分片。每个 rank 收到一段不同的索引，例如，四个 rank 处理 N 个样本时，rank 0 收到索引 0 到 `⌈N/4⌉−1`，rank 1 收到接下来的四分之一，以此类推。因此，没有样本会被多个进程看到，所有分片的并集覆盖整个数据集。

> 译注：上文按连续区段分片是原书图示的简化描述，不应当作 DistributedSampler 的具体索引分配算法；还需留意下文所述补齐样本时可能重复索引的问题。

下列代码跨原 PDF 第 159–160 页，合并保留全部 47 行逻辑内容（原书用于说明的行号不作为代码写入）：

<!-- PDF page 160 -->

```python
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

class MyDataset(Dataset):
    def __init__(self, size=1000):
        self.data = torch.randn(size, 10)
        self.labels = torch.randn(size, 1)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloader(rank, world_size, batch_size=32):
    dataset = MyDataset(size=1000)
    # 创建 DistributedSampler
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,  # 每个 epoch 打乱数据
        drop_last=True  # 避免 DDP 同步问题
    )
    # 创建带 sampler 的 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True  # 更快的 CPU->GPU 传输
    )
    return dataloader, sampler

def train():
    rank, local_rank, world_size, device = setup()
    dataloader, sampler = get_dataloader(rank, world_size)
    model = create_model().to(device)
    model = DDP(model, device_ids=[local_rank])
    for epoch in range(10):
        # 关键：为 DistributedSampler 设置 epoch
        # 确保每个 epoch 都有不同的打乱顺序
        sampler.set_epoch(epoch)
        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(device)
            target = target.to(device)
            # 训练步骤……
            pass
    cleanup()
```

这一模式的可运行版本位于 `code/train_ddp_sampler.py`。从本章目录运行：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
torchrun --nproc_per_node=4 code/train_ddp_sampler.py
```

示例输出：

```text
Epoch 0 avg loss: 1.2798
Epoch 1 avg loss: 1.2930
Epoch 2 avg loss: 1.2105
Epoch 3 avg loss: 1.2596
Epoch 4 avg loss: 1.0808
Epoch 5 avg loss: 1.0864
Epoch 6 avg loss: 1.0570
Epoch 7 avg loss: 1.0612
Epoch 8 avg loss: 1.0212
Epoch 9 avg loss: 0.9214
Done.
```

`DistributedSampler` 为每个进程分配互不重叠的数据集子集。例如，四个进程处理 1000 个样本时，每个进程收到 250 个样本。数据打乱由 sampler 控制：在 sampler 上设置 `shuffle=True`，而 DataLoader 的 `shuffle` 保持默认值或不设置，因为 sampler 已经决定了索引顺序。

每个 epoch 开始时，都必须调用 `sampler.set_epoch(epoch)`。它使用 epoch 索引为 sampler 的打乱操作设置种子，使每个 epoch 都有不同顺序。如果省略这一调用，每个 epoch 都会以相同顺序遍历数据。

<!-- PDF page 161 -->

drop_last 参数会影响同步。它为 True 时，sampler 丢弃最后一个不完整 batch，使所有 rank 执行相同数量的步骤，避免某个 rank 提前运行并阻塞在集合通信调用中。如果设置为 False，例如希望使用小数据集中的每个样本，有些 rank 可能多出一个 batch。这时训练循环应使用 DDP 的 join() 上下文，让提前结束的 rank 等待其他 rank，否则进程可能死锁。

> 译注：上段保留原书说法，但混淆了 sampler 与 DataLoader 的 drop_last。DistributedSampler 的 drop_last=False 会补齐索引，使各 rank 样本数相同，补齐时可能重复样本；它本身不会因此让部分 rank 多出一批。join() 针对实际不均衡的迭代次数。参见 [PyTorch 数据加载文档](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.distributed.DistributedSampler)。

### 分布式训练中的 DataLoader 内部机制

理解 DataLoader 的内部工作方式，有助于优化数据加载性能。创建 DataLoader 时，如果 num_workers > 0，PyTorch 会使用多进程数据加载。

**单进程与多进程：** DataLoader 根据 num_workers 参数选择 _SingleProcessDataLoaderIter（num_workers=0）或 _MultiProcessDataLoaderIter（num_workers > 0）。

![图3.8：DataLoader的worker、索引队列与结果队列](assets/original/page-161-image-01.png)

**图3.8：带 worker、索引队列与结果队列的 DataLoader。** Main process (training) 为训练主进程，while workers prefetch 表示同时由 worker 预取，Index queue (batch indices) 为 batch 索引队列，Result queue (batch tensors) 为 batch 张量结果队列，Worker 0–2 各自持有 Dataset copy（数据集副本）。

图3.8展示了 num_workers > 0 时的执行流程。主进程将 batch 索引加入索引队列。每个 worker 维护自己的数据集副本，从队列取出 batch 索引，加载并预处理对应数据，再将生成的 batch 张量放入结果队列。主进程随后从结果队列取出 batch 用于训练。“while workers prefetch”说明，训练当前 batch 的同时，worker 正在准备后续 batch，使数据加载与计算形成流水线并行。这种设计通过进程间队列将数据加载和模型计算解耦，减少输入流水线瓶颈。

<!-- PDF page 162 -->

多进程数据加载的流程如下：

1. **主进程**：创建索引队列和结果队列，并启动 worker 进程。
2. **Worker 进程**：每个 worker 从索引队列读取索引，从数据集获取对应数据，应用变换或预处理，再将处理后的数据放入结果队列。
3. **预取**：主进程使用当前 batch 训练时，worker 已经开始加载下一个 batch，使数据加载与计算重叠。
4. **锁页内存**：如果 pin_memory=True，一个独立线程会异步将数据从 CPU 内存复制到 GPU 内存，进一步将数据传输与计算重叠。

> 译注：上项“复制到 GPU 内存”是原书表述。pin_memory=True 将数据放入 CPU 锁页内存，不会自行完成 GPU 传输；参见 [PyTorch 锁页内存说明](https://docs.pytorch.org/docs/2.15/data.html#memory-pinning)。下文节点内 worker 总数的 world_size 也只适用于单节点；多节点时应按本节点进程数计算。

**与 DistributedSampler 集成**：使用 DistributedSampler 时，每个进程的 DataLoader 只看到分配给该进程的索引。sampler 确保进程之间没有数据重叠。

性能建议：

- 按 rank 设置 num_workers。每个进程启动自己的 worker，因此节点总共运行 num_workers × world_size 个 worker。一个实用起点是在每个 rank 上设置 min(8, cpu_cores_per_node / gpus_per_node / 2)。
- 使用 pin_memory=True 加快 CPU 到 GPU 的传输。
- 设置 prefetch_factor=2（默认值），提前预取 batch。
- 使用 persistent_workers=True，在 epoch 之间保持 worker 存活，减少启动开销。

### 设备选择的最佳实践

配置 DDP 时，需要将每个进程分配到一张 GPU。标准方式如下：

```python
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
device = torch.device(f'cuda:{local_rank}')
```

这确保进程0使用GPU0、进程1使用GPU1，以此类推。选择设备时始终使用 LOCAL_RANK，不要使用跨所有节点的全局 RANK。

<!-- PDF page 163 -->

也可以在启动前设置 CUDA_VISIBLE_DEVICES，限制可见的 GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 code/train_ddp_multi_mini.py
```

这样仅GPU0–3可见，LOCAL_RANK映射到这些GPU：LOCAL_RANK 0 → GPU0，LOCAL_RANK 1 → GPU1，依此类推。

### 完整的单节点示例

下面是使用 DDP 在 CIFAR-10 上训练小型 CNN 的完整示例。与前文一样，它使用 torchrun，因此 rank 和 world size 从环境变量获取。代码跨原PDF第163–165页，合并为连续脚本。

<!-- PDF page 164 -->
<!-- PDF page 165 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torchvision
import torchvision.transforms as transforms
import os

def setup():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size

def cleanup():
    dist.destroy_process_group()

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def get_dataloader(rank, world_size, batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    sampler = DistributedSampler(
        trainset, num_replicas=world_size, rank=rank, shuffle=True
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True
    )
    return trainloader, sampler

def main():
    rank, local_rank, world_size = setup()
    device = torch.device(f'cuda:{local_rank}')
    model = Net().to(device)
    model = DDP(model, device_ids=[local_rank])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    trainloader, sampler = get_dataloader(rank, world_size)
    for epoch in range(10):
        sampler.set_epoch(epoch)
        model.train()
        for batch_idx, (data, target) in enumerate(trainloader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            if rank == 0 and batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    if rank == 0:
        print('Training finished')
    cleanup()

if __name__ == '__main__':
    main()
```

可运行版本位于 code/train_ddp_cifar10.py。从本章目录运行：

```bash
torchrun --nproc_per_node=4 code/train_ddp_cifar10.py
```

用实际GPU数量替换4；要限制使用哪些设备，在命令前设置 CUDA_VISIBLE_DEVICES。首次运行时，CIFAR-10 下载到相对于当前工作目录的 ./data 中。只有 rank 0 打印 loss 和最终消息，其他 rank 静默运行。示例固定训练10个epoch；生产环境中应将epoch数及其他超参数设为可通过配置或命令行调整的选项。

这与最小示例采用相同模式：单一入口，环境变量由 torchrun 设置。

## 配置多节点 DDP

多节点 DDP 在多台机器上运行，每张GPU对应一个进程。你既获得规模扩展能力（用于单节点无法容纳的模型，或使用大量GPU加快训练），也得到清晰的布局：每台机器是一个节点，进程总数就是 world size。

> 译注：前段“单节点无法容纳的模型”沿用原文，但与本章末尾的 DDP 容量边界说明不一致。此处每 GPU 一份完整模型的 DDP 配置不会将模型状态分片，多节点不会自动解决单卡无法容纳模型的问题。

<!-- PDF page 166 -->

### 多节点架构

![图3.9：两个节点、每节点两张GPU的RANK与LOCAL_RANK](assets/original/page-166-image-01.png)

**图3.9：2个节点 × 每节点2张GPU的RANK与LOCAL_RANK（多节点）。** Node 0内RANK=0、1，Node 1内RANK=2、3；两个节点内LOCAL_RANK都分别为0、1，WORLD_SIZE=4。

图3.9展示了两个节点、每节点两张GPU的布局：WORLD_SIZE为4，RANK为0–3。节点0运行RANK 0、1的进程，LOCAL_RANK分别为0、1；节点1运行RANK 2、3，其LOCAL_RANK同样为0、1。这一模式可继续扩展，例如4个节点×每节点8张GPU，world size为32，每节点有8个进程。

通信成本与这种布局相对应。同节点GPU使用NVLink，带宽为数百GB/s；不同节点GPU使用InfiniBand或Ethernet，单链路较慢，为数十GB/s，但仍可获得较高聚合带宽。NCCL利用这一点，先在节点内归约，再跨节点归约，最后广播结果，减少跨节点流量。

### 启动多节点训练

多节点训练要求每个进程对会合位置和进程数量达成一致，因此需要指定主节点地址和端口、节点总数及每个节点的rank。一种方式是在每个节点运行torchrun，通过参数传入这些信息；torchrun随后设置MASTER_ADDR、MASTER_PORT、WORLD_SIZE、NODE_RANK、NNODES，以及各进程的RANK、LOCAL_RANK。另一种常见方式是使用SLURM等作业调度器（见下文），根据作业布局设置相同变量。

对于上述2个节点×每节点2张GPU的布局，在各节点运行以下命令。主节点（节点0）：

```bash
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=0 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
```

<!-- PDF page 167 -->

工作节点（节点1）：

```bash
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=1 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
```

将 `<master_ip>` 替换为主节点的实际IP地址，可用下列命令查找：

```bash
hostname -I
```

如果有多个网络接口，也可以运行：

```bash
ip addr show | grep inet
```

更大规模运行，例如4个节点×每节点8张GPU，仍使用相同模式，设置 --nnodes=4、--nproc_per_node=8，并在各节点分别设置 --node_rank=0,1,2,3。

### 使用 SLURM 启动多节点作业

大多数HPC集群使用SLURM调度作业。第8章详细介绍SLURM和多节点启动；下面是与前文相同的2个节点×每节点2张GPU布局的最小示例：

```bash
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# 获取节点列表
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
# 启动训练
srun python code/train_ddp_multi_mini.py
```

<!-- PDF page 168 -->

也可以将 torchrun 与 SLURM 配合使用：

```bash
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=2 \
  --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT code/train_ddp_multi_mini.py
```

> 译注：上面的 SLURM 示例按原书保留。每节点两个 srun task 各自启动一个含两个 worker 的 torchrun，可能重复启动；$SLURM_NODEID 在外层 shell 的展开位置也需核对。前页直接 srun python 示例同样需核对 RANK/LOCAL_RANK 的赋值时机。这些启动片段不能视为已验证的集群配置。

对于更大作业，例如4个节点×每节点8张GPU，在torchrun版本中设置 --nodes=4、--ntasks-per-node=8、--gres=gpu:8 和 --nproc_per_node=8。

### 网络配置

多节点训练中，网络带宽和延迟很重要。InfiniBand通常优于Ethernet，原因如下：

- 带宽更高：每条链路200–400 Gb/s，而Ethernet为10–100 Gb/s。
- 延迟更低：亚微秒级，而非微秒级。
- 支持RDMA：直接进行GPU到GPU的内存访问。

使用InfiniBand时，确保：

- 所有节点处于同一InfiniBand子网。
- NCCL能够检测到InfiniBand接口，必要时设置 NCCL_IB_DISABLE=0。
- 防火墙允许主端口通信，或者对集群网络禁用防火墙。

可通过以下方式测试连通性。原始InfiniBand带宽测试 ib_write_bw 是可选项；[nccl-tests](https://github.com/NVIDIA/nccl-tests)，例如 all_reduce_perf，更接近DDP的实际使用，因为它在互连网络上执行NCCL集合通信：

```bash
# 可选：原始IB带宽
ib_write_bw            # 在节点0上
ib_write_bw <node0_ip>  # 在节点1上
# 推荐：构建nccl-tests后进行NCCL集合通信基准测试
# ./build/all_reduce_perf -b 8 -e 128M -f 2 -g <gpus_per_node>
```

<!-- PDF page 169 -->

### 多节点环境变量

多节点使用与单节点相同的变量：`RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT`，全部由 `torchrun` 或作业启动器设置（见“理解环境变量”）。多节点情况下，`MASTER_ADDR` 必须是主节点的实际 IP 地址，不能是 localhost；所有节点必须使用相同的 `MASTER_PORT`。应在主节点选择空闲端口：连续作业反复使用 29500 时，如果 socket 仍处于 TIME_WAIT，可能出现“address already in use”。Torchrun 还设置 `NODE_RANK`（节点索引，从 0 到 num_nodes−1）和 `NNODES`。使用 SLURM 启动时，通常从 `$SLURM_NODEID` 和 `$SLURM_NNODES` 获取节点索引与节点数，再传给 torchrun。

首次运行多节点任务前，应确认几项集群基础条件，否则可能遇到挂起或难以解释的缓慢作业：

- **软件栈一致**：每个节点的 CUDA 驱动、NCCL 和 PyTorch 构建应一致。某个 rank 使用较旧驱动或不同的 PyTorch 构建，是 `init_process_group` 挂起和难以理解的 NCCL 错误的常见来源。
- **MASTER_ADDR 使用 IP，而不是主机名**：每个节点必须能通过集群网络访问同一个地址。如果主机名在不同节点上解析不同，或只能在主节点解析，即使启动命令看起来正确，也会破坏会合过程。
- **选择正确的网络接口**：机器具有多张网卡，例如管理以太网和 InfiniBand 时，NCCL 可能绑定到错误接口。将 `NCCL_SOCKET_IFNAME` 设置为集群互连接口，例如 ib0，可通过 `ip addr` 检查。后面的“性能问题”小节提供了调试跨节点 AllReduce 缓慢问题的例子。

### 完整的多节点示例

同一训练脚本可以用于单节点和多节点，变化的只是启动命令。可运行版本位于 `code/train_ddp_multi_mini.py`。其结构如下，代码跨原 PDF 第 169–170 页：

<!-- PDF page 170 -->

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def setup():
    """初始化进程组，适用于单节点和多节点（torchrun设置环境变量）。"""
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    return rank, local_rank, world_size

def main():
    rank, local_rank, world_size = setup()
    if rank == 0:
        print(f'Initialized process group: world_size={world_size}')
        print(f'Master: {os.environ.get("MASTER_ADDR")}:{os.environ.get("MASTER_PORT")}')
    # 创建模型
    model = nn.Linear(10, 1).to(local_rank)
    model = DDP(model, device_ids=[local_rank])
    # 训练循环……
    # （与单节点示例相同）
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
```

启动多节点训练（2×2 布局）：在每个节点上设置环境变量后运行 torchrun。节点 0 使用 `NODE_RANK=0`，节点 1 使用 `NODE_RANK=1`：

```bash
export MASTER_ADDR=<master_ip>   # 节点0的IP
export MASTER_PORT=29500
export NODE_RANK=0               # 主节点为0，工作节点为1
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT code/train_ddp_multi_mini.py
```

## 调试与故障排查

DDP 训练可能因各种原因失败。大多数故障属于几类：挂起、结果错误、内存不足或性能问题。下面逐类介绍常见原因和修复方法。

<!-- PDF page 171 -->

### 挂起：最常见的问题

DDP 挂起通常由不匹配的集合通信操作引起。每个进程必须以相同顺序调用相同的集合通信操作。如果某个进程调用 `all_reduce`，而另一个进程等待其他事情，整个系统就会挂起。

**症状**：训练已开始，却在某个特定位置挂起，常见于 `init_process_group` 或第一次反向传播期间。

常见原因：

1. **WORLD_SIZE 不一致**：不同进程的 WORLD_SIZE 值不同时，初始化会挂起。

```python
# 错误：不同进程看到不同的world_size
world_size = torch.cuda.device_count()  # 不同节点可能不同
# 正确：使用启动器设置的环境变量
world_size = int(os.environ['WORLD_SIZE'])
```

2. **有条件地调用集合通信**：如果某些进程跳过集合通信调用，其他进程就会一直等待。

```python
# 错误：只有rank 0调用all_reduce
if rank == 0:
    dist.all_reduce(tensor)
# 正确：所有进程调用all_reduce
dist.all_reduce(tensor)
```

3. **防火墙阻止端口通信**：如果 MASTER_PORT 被阻止，进程之间无法通信。

```bash
# 测试端口是否可访问
telnet <master_ip> <master_port>
# 或使用另一个端口
export MASTER_PORT=29501
```

4. **进程组／NCCL 超时**：PyTorch 进程组 watchdog 的超时在 Python 中设置，而不是通过 `NCCL_TIMEOUT` 环境变量设置，PyTorch 不读取这个名称。默认值是 30 分钟。对于慢速集群或大型作业，可以给 `init_process_group` 传入更大的 timeout。下列代码跨原 PDF 第 171–172 页：

<!-- PDF page 172 -->

```python
from datetime import timedelta
dist.init_process_group(
    backend='nccl',
    timeout=timedelta(minutes=60),  # 默认30分钟
)
```

对于 NCCL 后端，只有启用 blocking wait 时，这一超时才对集合通信生效。应在 `init_process_group` 之前设置下列变量。这些是 PyTorch 2.2+ 的名称；较早版本使用不带 `TORCH_` 前缀的 `NCCL_ASYNC_ERROR_HANDLING` 和 `NCCL_BLOCKING_WAIT`：

```bash
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
```

调试挂起时，添加有针对性的 NCCL 日志，内容较多但仍便于阅读：

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
```

**调试挂起：**

添加日志，观察每个进程卡在哪里：

```python
import logging
logging.basicConfig(level=logging.INFO)

def setup():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    logging.info(f'Rank {rank}: Starting setup')
    torch.cuda.set_device(local_rank)
    logging.info(f'Rank {rank}: Set device')
    dist.init_process_group(backend='nccl')
    logging.info(f'Rank {rank}: Initialized process group')
    return rank
```

先使用一个进程运行，测试基本正确性。命令跨原 PDF 第 172–173 页：

<!-- PDF page 173 -->

```bash
# 先测试单进程
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py  # 应能在不使用DDP时工作
# 再使用torchrun测试
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py  # 使用DDP的单进程
# 然后扩大规模
torchrun --nproc_per_node=2 code/train_ddp_multi_mini.py
```

> 译注：前面的直接 python 启动命令是原书给出的；本章展示的 setup() 却直接读取 RANK/LOCAL_RANK/WORLD_SIZE 并初始化 NCCL。若脚本没有额外的单进程分支或环境设置，该命令不能直接按“不使用 DDP”运行。后文重复命令亦有此限制。

### 结果错误或梯度不一致

两种问题经常被混淆。**Loss 不下降或发散**通常表明确有 bug，例如数据分片错误、扩大全局 batch 后学习率不合适、遗漏 `set_epoch()` 等。**使用相同命令分别运行时，loss 数值不同**则通常是正常现象：除非启用较慢的确定性模式，否则 CUDA 和 NCCL 并不完全确定。

症状：

- Loss 不下降或发散：作为 bug 处理，见下方“loss 停滞或发散时”。
- 使用相同种子分别运行，曲线却不同：通常属于预期情况；只在回归测试时追求比特级可复现性。

**Loss 停滞或发散时，检查以下项目：**

1. **遗漏 DistributedSampler.set_epoch()**：如果不调用它，所有 epoch 都按相同顺序访问数据。

```python
# 错误：每个epoch的数据顺序相同
for epoch in range(10):
    for data, target in dataloader:
        # 训练……
# 正确：每个epoch打乱数据
for epoch in range(10):
    sampler.set_epoch(epoch)  # 关键
    for data, target in dataloader:
        # 训练……
```

> 译注：这是原书的对照示意，循环体仅有注释，没有可执行语句；这里保留省略，不补写训练实现，不能将此代码块当作完整脚本运行。

2. **各 rank 的随机种子不同**：如果各进程以不同方式设置随机数生成器种子，rank 之间会不一致，训练也可能看起来有问题。为每个 rank 使用相同的种子设置：

```python
# 在所有进程中设置种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
```

<!-- PDF page 174 -->

```python
# 在setup()之后、创建模型之前调用
set_seed(42)
```

3. **数据泄漏**：DistributedSampler 使用不当时，进程可能看到重叠数据。

```python
# 错误：DataLoader中同时使用shuffle=True和DistributedSampler
dataloader = DataLoader(dataset, shuffle=True, sampler=sampler)  # 冲突！
# 正确：在sampler中打乱，不在DataLoader中打乱
sampler = DistributedSampler(dataset, shuffle=True)
dataloader = DataLoader(dataset, sampler=sampler)  # 这里没有shuffle=True
```

如果各次运行不同，但 loss 看起来仍然健康，通常是 CUDA/NCCL 的非确定性，而非 DDP 的 bug。要在回归测试中加强可复现性，可以使用以下设置，但训练会更慢：

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
```

**验证正确性：**

在相同全局 batch size 和学习率下，比较单 GPU 与多 GPU 的 loss 趋势。不需要每一步都完全相同；如果存在很大的系统性差距，例如四张 GPU 的 loss 比单 GPU 差四倍，就可能是配置错误，如每卡 batch size 不对，或者梯度求和后未取平均。

### CUDA 内存不足

扩展到多 GPU 时，OOM 错误很常见。原因在于 DDP 会在每张 GPU 上复制模型，所以内存使用量随 GPU 数量增长。

**症状**：训练期间出现 `RuntimeError: CUDA out of memory`。

常见原因：

1. **Batch size 过大**：即使使用 DDP，每张 GPU 的 batch size 也很重要。

```python
# 如果全局batch size为128，且有4张GPU
# 每卡batch size应为32，而不是128
global_batch_size = 128
per_gpu_batch_size = global_batch_size // world_size
```

<!-- PDF page 175 -->

2. **梯度累积**：如果使用梯度累积，务必清零梯度。

```python
# 错误：梯度跨累积步骤不断累积
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss.backward()  # 梯度累积！
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
# 正确：在累积开始时清零梯度
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss = loss / accumulation_steps  # 缩放loss
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

3. **激活值过大**：某些模型，例如处理长序列的 Transformer，会占用大量激活内存。

解决方法：

- **减小 batch size**：降低每张 GPU 的 batch size。
- **梯度检查点**：通过重新计算激活，以计算换内存。

```python
from torch.utils.checkpoint import checkpoint
# 将
output = model(x)
# 替换为
output = checkpoint(model, x)
```

- **混合精度**：使用 FP16/BF16，将内存使用量减半。以下代码跨原 PDF 第 175–176 页：

<!-- PDF page 176 -->

```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for data, target in dataloader:
    optimizer.zero_grad()
    with autocast():
        output = model(data)
        loss = criterion(output, target)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

- **清理缓存，仅在作业之间使用**：`torch.cuda.empty_cache()` 将已经保留但尚未使用的内存归还驱动；它不会降低活跃训练步骤中的内存峰值。在训练循环内调用会强制同步，使训练变慢。应在不同作业或进程之间使用，而不是每次迭代都使用。

### 性能问题

如果训练能运行但很慢，瓶颈通常在通信、数据加载或低效 kernel 上。

**症状**：GPU 利用率低，或者训练比预期慢。

常见原因：

1. **数据加载瓶颈**：CPU 跟不上 GPU 时，GPU 就会空闲。

```python
# 增加num_workers
dataloader = DataLoader(dataset, num_workers=8, pin_memory=True)
# 或使用预取
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, num_workers=8, prefetch_factor=2)
```

2. **Batch size 太小**：batch 太小时，GPU 未得到充分利用。

```python
# 如果内存允许，增大batch size
batch_size = 128  # 而不是32
```

3. **通信开销**：模型较小或通信缓慢时，AllReduce 会占主导。

```python
# 通过性能分析查看时间花在哪里
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    # 训练步骤
    pass
```

<!-- PDF page 177 -->

```python
print(prof.key_averages().table(sort_by="cuda_time_total"))
```

4. **NCCL 拓扑效率不佳**：NCCL 可能选择了次优算法或错误的网络接口，参见“配置多节点 DDP”中的多节点检查清单。

```bash
# 设置NCCL调试日志，查看使用的算法
export NCCL_DEBUG=INFO
# 强制指定算法（高级设置，通常不需要）
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0  # 集群互连网卡，而非管理以太网
```

**调试性能：**

使用 PyTorch profiler 识别瓶颈：

```python
from torch.profiler import profile, record_function, ProfilerActivity
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("training_step"):
        # 你的训练步骤
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
# 打印结果
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```

检查 GPU 利用率：

```bash
# 监测GPU利用率
watch -n 1 nvidia-smi
# 或使用dstat
dstat -cdngy
```

<!-- PDF page 178 -->

### 网络调试

多节点训练中，网络问题很常见。可以使用 NCCL 调试功能：

```bash
# 启用NCCL调试日志
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
# 测试NCCL连通性
python -c "import torch; torch.distributed.init_process_group('nccl'); print('OK')"
```

检查 InfiniBand 连通性：

```bash
# 列出InfiniBand设备
ibdev2netdev
# 可选：原始IB带宽
ib_write_bw  # 在一个节点上
ib_write_bw <other_node_ip>  # 在另一个节点上
# 对DDP推荐：NCCL集合通信测试（nccl-tests）
```

关于何时应优先选择 [nccl-tests](https://github.com/NVIDIA/nccl-tests)，而不是原始 `ib_write_bw` 测试，参见前面的“网络配置”部分。

## DDP 性能分析

优化 DDP 前，需要理解时间花在哪里。PyTorch profiler 可以深入揭示 DDP 的计算与通信重叠、梯度同步开销和数据加载瓶颈。

### 使用 torch.profiler.profile 分析 DDP

`torch.profiler.profile` 上下文管理器捕获 CPU 和 CUDA 操作的详细计时信息。对于 DDP，需要分析：

- 前向传播耗时。
- 反向传播耗时，即梯度计算耗时。
- AllReduce 通信耗时。
- 计算与通信之间的重叠。
- 数据加载耗时。

<!-- PDF page 179 -->

下面是分析 DDP 训练的完整示例。代码跨原 PDF 第 179–180 页：

<!-- PDF page 180 -->

```python
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, record_function, ProfilerActivity
import torch.distributed as dist

def train_with_profiling(model, dataloader, optimizer, criterion, num_iterations=10):
    """在训练时进行性能分析，以分析DDP性能。"""
    rank = dist.get_rank()
    # 创建profiler
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,  # 启用堆栈信息，进行更深入的分析
    ) as prof:
        with record_function("training_loop"):
            for i, (data, target) in enumerate(dataloader):
                if i >= num_iterations:
                    break
                data = data.cuda(rank, non_blocking=True)
                target = target.cuda(rank, non_blocking=True)
                # 前向传播
                with record_function("forward_pass"):
                    output = model(data)
                    loss = criterion(output, target)
                # 反向传播（DDP通信在此发生）
                with record_function("backward_pass"):
                    loss.backward()
                # 优化器更新
                with record_function("optimizer_step"):
                    optimizer.step()
                    optimizer.zero_grad()
    # 仅在rank 0打印性能结果，避免重复输出
    if rank == 0:
        # 按CUDA时间排序，打印主要操作的平均值
        print("=" * 20)
        print("DDP Performance Profile - Key Averages")
        print("=" * 20)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=30
        ))
        # 按self CUDA时间打印事件（不含子操作）
        print("\n" + "=" * 80)
        print("Top Operations by Self CUDA Time")
        print("=" * 20)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=20
        ))
        # 导出为Chrome trace格式以便可视化
        prof.export_chrome_trace("ddp_trace.json")
        print("\nChrome trace exported to ddp_trace.json")
        print("Open chrome://tracing or https://ui.perfetto.dev/ to visualize")
    return prof
```

> 译注：上述代码将全局 rank 传给 cuda()，只能在 rank 恰好对应本机设备编号的布局下使用；多节点设备选择应区分 LOCAL_RANK，见本章前文。第二张表的标题写 self CUDA time，实际 sort_by 仍为 cuda_time_total；这里保留原书的不一致。

可运行脚本位于 `code/profile_ddp.py`。从本章目录运行，使用至少两张 GPU；如果有多张 GPU，也可以不设置 `CUDA_VISIBLE_DEVICES`：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 code/profile_ddp.py
```

Rank 0 打印主要性能分析表，并在当前工作目录写入 `ddp_trace.json`。PyTorch 的 `export_chrome_trace()` 生成 Chrome trace JSON 文件，即 CPU 和 CUDA 事件的时间线。图 3.10 展示了一次典型 DDP 运行。使用这些查看器，足以识别 AllReduce 重叠和数据加载间隙；对于 kernel 级 NCCL 分析，或需要在多 GPU、多节点运行中跨 rank 观察的情况，应改用 NVIDIA Nsight Systems（nsys），参见第 10 章。

查看时间线的方法：

1. 在 Chrome 中打开 `chrome://tracing`，或在任意浏览器中打开 [Perfetto UI](https://ui.perfetto.dev/)。
2. 加载导出的 `.json` 文件；在 Perfetto 中，可将文件拖到页面上。

Chrome 和 Perfetto 按 stream 组织 CUDA 事件。DDP 在默认 stream 上执行反向计算，并在独立通信 stream 上启动 NCCL AllReduce，参见本章前面的重叠机制说明。

<!-- PDF page 181 -->

处于不同 stream 行、但在时间上相互重叠的条形，表明发生了重叠；同一 stream 上的事件则依次执行，无论水平方向如何对齐。

- **AllReduce 操作**：`nccl:all_reduce` 或类似的跨 rank 梯度同步操作。
- **重叠迹象**：反向计算 kernel，例如 `ConvolutionBackward0`、`LinearBackward`，与另一条 stream 上的 AllReduce 同时运行。
- **通信开销**：AllReduce 时间占完整训练步时间的比例。低于 20% 较好，20–40% 可以接受，超过 40% 则可能存在瓶颈。这些区间取决于模型大小和集群拓扑：NVLink 上的小模型可能约为 5%，而 Ethernet 上的大模型可能接近 50%，也仍属预期情况。
- **桶边界**：反向传播过程中出现多次 AllReduce，每个梯度桶对应一次。

![图3.10：DDP运行的Chrome Tracing视图](assets/original/page-181-image-01.png)

**图 3.10：一次 DDP 运行的 Chrome Tracing 视图。** 图中 `training_loop`、`forward_pass`、`backward_pass` 分别表示训练循环、前向传播和反向传播；CPU 线程行展示调用层次。下方所选事件的信息包括 Title（标题）、Category（类别）、Start（开始时间）、Wall Duration（墙钟持续时间）和 Self Time（自身时间）。原截图保留函数名、时间及线程标识。

<!-- PDF page 182 -->

### 分析计算与通信的重叠

DDP 性能的关键指标是通信是否与计算重叠。在 trace 中，应寻找通信 stream 上的 AllReduce 与计算 stream 上的反向 kernel 同时运行的情况，而不只是同一行上相邻的方框。

下面的例子只分析反向传播，以检查重叠。代码跨原 PDF 第 182–183 页：

<!-- PDF page 183 -->

```python
def analyze_ddp_overlap(model, loss):
    """分析DDP反向传播中的计算与通信重叠。"""
    rank = dist.get_rank()
    with profile(
        activities=[ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        with record_function("backward_with_ddp"):
            loss.backward()
    if rank == 0:
        # 查找AllReduce操作
        events = prof.key_averages()
        # 筛选NCCL AllReduce操作
        allreduce_ops = [e for e in events if 'nccl' in e.key.lower() and
                         'allreduce' in e.key.lower()]
        backward_ops = [e for e in events if 'backward' in e.key.lower() or
                        'gradient' in e.key.lower()]
        print("=" * 20)
        print("DDP Overlap Analysis")
        print("=" * 20)
        print(f"AllReduce operations found: {len(allreduce_ops)}")
        print(f"Backward operations found: {len(backward_ops)}")
        # 检查AllReduce是否与反向计算重叠
        total_allreduce_time = sum(e.cuda_time_total for e in allreduce_ops)
        total_backward_time = sum(e.cuda_time_total for e in backward_ops)
        print(f"\nTotal AllReduce time: {total_allreduce_time / 1000:.2f} ms")
        print(f"Total backward compute time: {total_backward_time / 1000:.2f} ms")
        # 若反向耗时远大于AllReduce耗时，则重叠有效
        if total_backward_time > total_allreduce_time * 1.5:
            print("✓ Good overlap: Computation time exceeds communication time")
            print("  This indicates AllReduce is happening concurrently with gradient computation")
        else:
            print("⚠ Limited overlap: Communication time is significant")
            print("  Consider: larger bucket size, faster interconnects, or larger models")
        # 导出trace，以便详细可视化
        prof.export_chrome_trace("ddp_overlap_trace.json")
```

> 译注：原书用汇总耗时之比判断重叠，这只能比较计算与通信的量级，不能证明二者在时间上并发；仍须按本节开头所述检查不同 stream 的时间线。代码及示例输出照录。

专门执行这一重叠分析的可运行脚本位于 `code/profile_ddp_overlap.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_overlap.py
```

Rank 0 打印 AllReduce 与反向传播的时间，并写入 `ddp_overlap_trace.json`。该脚本使用最小模型，即单个线性层，反向计算量可以忽略，因此通常会看到“Total backward compute time: 0.00 ms”和“Limited overlap”，这是预期情况。模型较大时，反向传播耗时占主导，就能看到重叠。

示例输出：

```text
DDP Overlap Analysis
=====================
AllReduce operations found: 1
Backward operations found: 1
Total AllReduce time: 1.06 ms
Total backward compute time: 0.00 ms
⚠ Limited overlap: Communication time is significant
  Consider: larger bucket size, faster interconnects, or larger models
...
```

### 多节点 DDP 性能分析

多节点训练中，需要将节点间通信与节点内通信分开分析。代码跨原 PDF 第 183–184 页：

<!-- PDF page 184 -->

```python
def profile_multi_node_ddp(model, dataloader, optimizer, criterion):
    """分析DDP，重点关注节点间与节点内通信。"""
    rank = dist.get_rank()
    local_rank = rank % torch.cuda.device_count()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        # 训练步骤
        for data, target in dataloader:
            data = data.cuda(local_rank)
            target = target.cuda(local_rank)
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            break  # 仅分析一次迭代
    if rank == 0:
        events = prof.key_averages()
        # 分析NCCL操作
        nccl_ops = [e for e in events if 'nccl' in e.key.lower()]
        print("=" * 20)
        print("Multi-Node DDP Communication Analysis")
        print("=" * 20)
        for op in nccl_ops[:10]:  # 前10个NCCL操作
            print(f"{op.key}: {op.cuda_time_total / 1000:.2f} ms")
        # 导出以便详细分析
        prof.export_chrome_trace(f"ddp_multinode_rank{rank}.json")
```

可运行脚本位于 `code/profile_ddp_multinode.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_multinode.py
```

Rank 0 打印前 10 个 NCCL 操作，并写入 `ddp_multinode_rank0.json`。

示例输出：

```text
Multi-Node DDP Communication Analysis
====================================
nccl:all_reduce: 0.18 ms
ncclKernel_AllReduce_Sum_f32_RING_LL: 0.18 ms
```

### 示例：在 CIFAR-10 上分析 ResNet50

<!-- PDF page 185 -->

要练习分析更大的模型，可以使用 `code/profile_ddp_resnet50.py`。它在 CIFAR-10 上以 DDP 运行 ResNet50，并使用 profiler 记录 5 次迭代。Rank 0 会打印一个表格，列出耗时最多的操作（按 CUDA 时间排序），并在当前工作目录导出 `resnet50_ddp_trace.json`。首次运行时，CIFAR-10 会下载到 `./data`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_resnet50.py
```

在 `chrome://tracing` 或 [Perfetto UI](https://ui.perfetto.dev/) 中打开 `resnet50_ddp_trace.json`，使用与前文相同的检查清单：寻找 AllReduce 操作，检查它们是否与反向计算重叠，以及通信时间占整个训练步的比例。相比前面脚本中的最小线性模型，ResNet50 应有更多反向计算，也更容易观察到重叠。

## 优化 DDP 性能

完成性能分析并确定瓶颈后，按以下顺序优化：如果限制来自内存或有效 batch size，先使用混合精度和梯度累积；然后调优 DataLoader 并改善重叠条件，例如使用 `no_sync()`、避免反向传播中的阻塞同步；最后，当性能分析表明反向传播受通信限制时，再调整 `bucket_cap_mb`。

### 混合精度训练

混合精度（FP16 或 BF16）减少内存使用，并可提高吞吐量。PyTorch 的 Automatic Mixed Precision（AMP）提供了简单的使用方式：

```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for epoch in range(10):
    for data, target in dataloader:
        optimizer.zero_grad()
        # 使用混合精度进行前向传播
        with autocast():
            output = model(data)
            loss = criterion(output, target)
        # 缩放后的反向传播
        scaler.scale(loss).backward()
        # 还原缩放并进行优化器更新
        scaler.step(optimizer)
        scaler.update()
```

GradScaler 在反向传播前缩放 loss，防止较小梯度下溢；它还检测溢出（inf 或 NaN），发现溢出时跳过优化器更新，并随时间调整缩放因子。FP16 使用 5 位指数和 10 位尾数，容易发生下溢。

<!-- PDF page 186 -->

BF16 使用与 FP32 相同的 8 位指数，以及 7 位尾数，因此更稳定，精度损失更少。训练通常优先使用 BF16；推理常用 FP16，而且可能更快。在硬件支持时，使用 BF16 的方式如下：

```python
# 使用BF16（如果支持）
with autocast(dtype=torch.bfloat16):
    output = model(data)
```

使用 DDP 时，应在用 DDP 包装模型之前创建 scaler，并在每个进程上调用 `scaler.step()` 和 `scaler.update()`。scaler 检测到溢出时，会跳过优化器更新。

### 梯度累积

梯度累积在不增加内存使用量的情况下模拟更大的 batch size：每隔若干步才更新参数，同时累积这些步骤中的梯度。模式如下：

```python
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps
    # 仅在每个窗口的最后一个micro-batch执行AllReduce
    if (i + 1) % accumulation_steps != 0:
        with model.no_sync():
            loss.backward()
    else:
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
# 若epoch结束时窗口未满，对剩余梯度更新一次
if (i + 1) % accumulation_steps != 0:
    optimizer.step()
    optimizer.zero_grad()
```

> 译注：原代码的 no_sync() 只包住 backward()，未包含前向传播；[DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync)明确要求前向传播也在上下文内，否则仍会同步梯度。末尾不足一个窗口时仍按完整 accumulation_steps 缩放，也需另行核对。这里保留原代码，不将其改写成新的训练实现。

当期望的 batch size 无法放入内存、需要更大的有效 batch size 以提升训练稳定性，或数据集大小不能被每步 batch size 整除时，梯度累积很有用。DDP 中，`backward()` 默认会触发 AllReduce，因此用 `model.no_sync()` 包住中间的 micro-batch，只在每个累积窗口最后一次反向传播时执行 AllReduce。

<!-- PDF page 187 -->

否则，每次优化器更新就要付出 `accumulation_steps` 次集合通信的成本，而不是一次。

### 优化通信重叠

DDP 旨在将通信（AllReduce）与反向计算重叠，使梯度同步的全部成本不必都增加到训练步耗时中。实际能获得多少重叠，取决于训练循环和数据流水线的配置。以下三个方面值得关注。

1. **避免在反向传播中使用阻塞操作**：不要在反向传播期间调用 `synchronize()` 或其他阻塞操作。

```python
# 错误：阻塞并妨碍重叠
loss.backward()
torch.cuda.synchronize()  # 阻塞！
optimizer.step()
# 正确：让DDP处理同步
loss.backward()
optimizer.step()  # DDP自动同步
```

2. **异步加载数据**：让数据加载流水线保持忙碌。

```python
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=8,  # 并行加载数据
    pin_memory=True,  # 更快的CPU->GPU传输
    prefetch_factor=2  # 预取batch
)
```

3. **通过性能分析验证重叠**：使用 profiler 查看 AllReduce 是否与计算重叠。

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    loss.backward()
# 检查AllReduce是否与反向计算重叠
print(prof.key_averages().table())
```

<!-- PDF page 188 -->

### 调整桶大小

DDP 将梯度分组为桶，用于 AllReduce。默认桶大小为 25 MB，也可以调整：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=50  # 从默认25 MB增大
)
```

桶越大，AllReduce 调用越少，通信开销越低，但梯度要到反向传播的较晚阶段才同步。桶越小，同步开始得越早，可以改善慢速互连上的重叠，代价是更多次 AllReduce 调用。较大的桶往往适合大型模型、NVLink 等快速互连，或性能分析显示通信占主导的场景。较小的桶更适合小模型、较慢或跨节点链路，以及通信缓冲区内存受限的情况。

可以测试几个取值，例如 10、25、50、100 MB，各运行一小段训练并比较吞吐量，以选择合适的值。默认的 25 MB 对大多数配置而言是合理起点。

```python
bucket_sizes = [10, 25, 50, 100]  # MB
for bucket_size in bucket_sizes:
    model = DDP(model, device_ids=[local_rank], bucket_cap_mb=bucket_size)
    # 训练若干次迭代
    # 测量吞吐量
    # 记录结果
```

### 查找未使用参数

默认情况下，DDP 假设所有参数都会获得梯度。如果某些参数没有梯度，例如条件模型中的参数，DDP 就会挂起，等待永远不会出现的梯度。

启用 `find_unused_parameters=True`：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    find_unused_parameters=True  # 较慢，但可处理未使用参数
)
```

<!-- PDF page 189 -->

设置 `find_unused_parameters=True` 会增加开销，因为 DDP 必须遍历计算图，确定哪些参数收到梯度。因此，最好只在模型确实存在未使用参数时启用。若能组织模型，使所有参数都获得梯度，就可以避免这种开销；对于条件模型，可能需要调整模型结构。

### 静态图优化

计算图在不同迭代间保持不变时，将 `static_graph` 设置为 `True`，可让 DDP 优化通信：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    static_graph=True  # 图结构固定
)
```

使用 `static_graph=True` 时，DDP 假设已使用和未使用的参数集合固定，并且每次迭代的图结构相同，从而可以相应地优化通信模式。这自然适用于没有条件逻辑的模型，也适用于已经验证计算图固定的其他模型。训练若干次迭代后，可以通过 DDP 的内部日志检查某个模型是否适合启用静态图：

```python
# 训练若干次迭代之后
ddp_logging_data = model._get_ddp_logging_data()
can_set_static_graph = ddp_logging_data.get("can_set_static_graph", False)
if can_set_static_graph:
    print("Can enable static_graph=True")
```

## 保存检查点并恢复分布式作业

优化 DDP 训练之后，还需要定期保存进度。长时间训练任务需要检查点；使用 DDP 时，必须正确保存和恢复模型状态、优化器状态及随机数生成器状态。下面的模式只在 rank 0 调用 `torch.save`，适合复制式 DDP 权重。规模进一步增大时，将完整状态汇集到一个 rank 会形成写入瓶颈。对于并行分片保存，PyTorch 提供 `torch.distributed.checkpoint`（DCP），由每个 rank 写入自己的分片，详见第 4 章。

<!-- PDF page 190 -->

### 保存检查点

只有 rank 0 应写入检查点，以避免竞态条件：

```python
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    rank = dist.get_rank()
    if rank == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),  # 注意.module
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
        }
        # 使用AMP时也保存scaler状态
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        torch.save(checkpoint, filepath)
        print(f'Checkpoint saved: {filepath}')
    # 所有进程等待rank 0完成
    dist.barrier()
```

保存 DDP 模型状态时，必须使用底层模块的 `model.module.state_dict()`，而不是 DDP 包装器本身的 `model.state_dict()`，因为 DDP 包装器通过 `.module` 属性暴露实际模型。

> 译注：上述 save_checkpoint 使用了函数参数中未提供的 scaler，依赖外部变量；后续加载示例以全局 rank 作为 CUDA 设备号，在多节点布局下与前文的 LOCAL_RANK 规则不一致。代码按原书保留。

### 加载检查点

每个进程加载相同的检查点文件，使所有副本从相同状态恢复。代码跨原 PDF 第 190–191 页：

<!-- PDF page 191 -->

```python
def load_checkpoint(model, optimizer, filepath, scaler=None):
    rank = dist.get_rank()
    # 所有进程从同一个文件加载
    checkpoint = torch.load(filepath, map_location=f'cuda:{rank}')
    # 加载模型状态
    model.module.load_state_dict(checkpoint['model_state_dict'])
    # 加载优化器状态
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    # 使用AMP时加载scaler状态
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint['loss']
    if rank == 0:
        print(f'Checkpoint loaded: {filepath}')
        print(f'Resuming from epoch {start_epoch}')
    return start_epoch, best_loss
```

### 保存 RNG 状态以实现可复现恢复

要实现完全可复现的恢复，需要保存和还原随机数生成器状态，包括 PyTorch、CUDA，以及可选的 Python 和 NumPy。下面将 RNG 状态存入检查点：

```python
def save_checkpoint_with_rng(model, optimizer, epoch, filepath):
    rank = dist.get_rank()
    if rank == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'rng_state': torch.get_rng_state(),
            'cuda_rng_state': torch.cuda.get_rng_state_all(),
        }
        # 如果使用Python和NumPy的RNG，也保存它们
        import random
        import numpy as np
        checkpoint['python_rng_state'] = random.getstate()
        checkpoint['numpy_rng_state'] = np.random.get_state()
        torch.save(checkpoint, filepath)

def load_checkpoint_with_rng(model, optimizer, filepath):
    rank = dist.get_rank()
    checkpoint = torch.load(filepath, map_location=f'cuda:{rank}')
    model.module.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    # 恢复RNG状态
    torch.set_rng_state(checkpoint['rng_state'])
    torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
    import random
    import numpy as np
    random.setstate(checkpoint['python_rng_state'])
    np.random.set_state(checkpoint['numpy_rng_state'])
    return checkpoint['epoch']
```

> 译注：上述 RNG 检查点只保存 rank 0 的状态，不能据此保证恢复每个 rank 原有的独立随机数序列。map_location 又将张量映射到 CUDA，CPU RNG 状态的恢复也需核对。此处保留原书示例，不代表已验证完全可复现的恢复。

<!-- PDF page 192 -->

### 原子检查点

如果进程在写入时崩溃，只写入部分内容的文件可能损坏检查点。原子写入先写临时文件，再重命名为最终路径，确保磁盘上的检查点要么完整，要么不存在：

```python
import os
import tempfile

def save_checkpoint_atomic(model, optimizer, epoch, filepath):
    rank = dist.get_rank()
    if rank == 0:
        # 先写临时文件
        temp_file = filepath + '.tmp'
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, temp_file)
        # 原子重命名
        os.rename(temp_file, filepath)
        print(f'Checkpoint saved: {filepath}')
    dist.barrier()
```

### 检查点最佳实践

应定期写入检查点，例如每 N 个 epoch 或每 N 次迭代保存一次，并保留多个检查点，而不是反复覆盖同一个文件。只有 rank 0 应写入存储，以避免竞态条件；完成后，通过 `dist.barrier()` 确保所有进程看到检查点，再继续训练。定期验证检查点可以正确加载，能够避免在恢复训练或故障恢复时遇到意外。

这些检查点模式——仅 rank 0 写入、barrier、原子保存和启动时加载——也会用于容错与弹性训练，在这些场景下 worker 可能因故障而重启，参见“弹性数据并行”。

至此，我们已介绍 DDP 配置、调试、性能分析、优化和检查点的基本内容。接下来探讨 DDP 为特殊使用场景提供的一些高级功能。

<!-- PDF page 193 -->

## DDP 高级功能

DDP 为特殊使用场景提供了多种高级功能：梯度钩子、通信钩子，以及用于不均衡输入的 `join()`。当需要自定义梯度同步或处理边界情况时，这些功能可以让你精细控制 DDP 的行为。

### 梯度钩子

可以在参数上注册钩子，在反向传播期间检查或修改梯度。钩子接收梯度张量，并且必须返回一个梯度，可以是原梯度，也可以是修改后的梯度。由于模型由 DDP 包装，应通过 `model.module.*` 访问参数：

```python
def gradient_hook(grad):
    # 检查或修改梯度
    print(f'Gradient norm: {grad.norm().item()}')
    return grad  # 必须返回梯度
# 在参数上注册钩子
model.module.fc.weight.register_hook(gradient_hook)
```

运行一个小示例：

```bash
torchrun --nproc_per_node=2 code/ddp_gradient_hook.py
```

会产生类似输出：

```text
  [rank 0] gradient norm: 5.7640
Gradient hook ran during backward.
```

这类钩子通常用于裁剪梯度、在训练期间记录或监控梯度范数，或在优化器更新权重之前，对各参数应用其他修改。

### 通信钩子

通信钩子用自定义逻辑替换 DDP 默认的梯度同步。每个桶调用一次钩子；钩子接收桶的缓冲区，执行所需的归约或变换，并且必须返回一个 future，该 future 完成后提供可能经过修改的张量，使 DDP 能够继续。注册一个执行普通 AllReduce 的钩子如下，代码跨原 PDF 第 193–194 页：

<!-- PDF page 194 -->

```python
def allreduce_hook(state, bucket):
    """对梯度桶执行AllReduce的自定义钩子。"""
    tensor = bucket.buffer()
    # 自定义AllReduce，例如结合压缩
    dist.all_reduce(tensor, async_op=False)
    # 返回future，这是DDP要求的返回形式
    fut = torch.futures.Future()
    fut.set_result(tensor)
    return fut
# 注册钩子
model.register_comm_hook(state=None, hook=allreduce_hook)
```

> 译注：该钩子只做 SUM，没有除以 world_size，结果不同于本章前文所述默认 DDP 的平均梯度。自定义通信钩子不会自动替使用者完成这一步，参见 [DDP 通信钩子说明](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.register_comm_hook)。原代码保持不变。

可运行示例位于 `code/ddp_comm_hook.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/ddp_comm_hook.py
```

每个桶被归约时，钩子内部会打印输出，例如：

```text
  [rank 0] comm hook: AllReduce on bucket (numel=2048)
  [rank 0] comm hook: AllReduce on bucket (numel=1024)
  [rank 0] comm hook: AllReduce on bucket (numel=64)
```

典型应用包括梯度压缩，例如量化或稀疏化、自定义归约操作，以及梯度过滤。通信钩子属于高级功能：错误实现可能破坏 DDP 或导致训练错误，因此最好在充分理解同步语义后再使用。

### 使用 join() 处理不均衡输入

不同进程拥有不同数量的数据，即输入不均衡时，某些 rank 会比其他 rank 提前完成迭代；剩余进程仍在集合通信中等待，导致 DDP 挂起。`join()` 上下文管理器通过让提前完成的进程参与占位 AllReduce 操作，保持它们与仍在训练的 rank 同步，从而避免这个问题。用 `model.join()` 包裹训练循环，代码跨原 PDF 第 194–195 页：

<!-- PDF page 195 -->

```python
from torch.nn.parallel import DistributedDataParallel as DDP
model = DDP(model, device_ids=[local_rank])
# 用join()包裹训练循环
with model.join():
    for data, target in dataloader:
        # 训练步骤
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
```

可运行示例位于 `code/ddp_join_demo.py`：rank 0 有两个 batch，rank 1 有三个，因此如果没有 `join()`，rank 0 提前完成时，运行就会挂起。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/ddp_join_demo.py
```

示例输出：

```text
Running with join(): rank 0 has 2 batches, rank 1 has 3 batches.
  [rank 0] step 1 done.
  [rank 0] step 2 done.
join() demo finished (no hang).
```

Rank 0 完成自己的两步后，会为 rank 1 的第三步参与占位 AllReduce，之后双方才退出。

当数据集大小无法被 `batch size × world_size` 整除、不同进程的数据集大小不同，或使用动态批处理时，适合使用 `join()`。

## 最佳实践与常见模式

以下实践有助于保持 DDP 训练的可靠性和效率：验证顺序、启动方式选择、可复现性、数据加载、性能分析及检查点。

**始终先验证单进程。** 扩展到多张 GPU 之前，应先验证单 GPU 训练：

```bash
# 先测试不使用DDP的情况
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py
# 再测试单进程DDP
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py
# 然后扩大规模
torchrun --nproc_per_node=4 code/train_ddp_multi_mini.py
```

**使用 torchrun 启动。** torchrun 是推荐的启动器：它负责进程创建和清理、设置必需的环境变量，例如 `RANK`、`LOCAL_RANK` 和 `WORLD_SIZE`；相较手动创建进程，能提供更清晰的错误消息，并在需要重启时支持弹性训练。

<!-- PDF page 196 -->

只有启动器无法满足特定部署或调度要求时，才需要手动创建进程。

**设置种子以实现可复现性。** 所有进程都应设置随机种子：

```python
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)  # setup()之后、创建模型之前
```

**先分析性能，再优化。** 猜测哪里慢并不可靠，性能分析能够识别瓶颈：

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    # 训练步骤
    pass
print(prof.key_averages().table(sort_by="cuda_time_total"))
```

**监测 GPU 利用率。** 可以使用 `watch -n 1 nvidia-smi` 或 dstat 等工具实时观察 GPU 利用率：

```bash
# 实时监测
watch -n 1 nvidia-smi
# 或使用dstat
dstat -cdngy
```

利用率低往往表明存在数据加载或通信瓶颈。

**使用混合精度。** 对大多数训练而言，混合精度（FP16/BF16）可以减少内存使用，且只需极少的代码修改，吞吐量就往往可以翻倍。除非有明确理由不使用，否则值得启用。

**保留检查点。** 长时间训练作业经常会失败；应定期保存检查点，并测试加载过程。

**尽早测试多节点。** 多节点训练与单节点有不同的故障模式，例如网络问题、硬件差异。如果计划使用多节点，应尽早测试。

<!-- PDF page 197 -->

## 弹性数据并行

弹性数据并行为数据并行训练增加了容错能力和可选的弹性能力。在标准 DDP 中，单个节点或进程发生故障，会使整个作业失败。对于在共享或可抢占集群上运行很长时间、乃至数天的训练，通常无法承受这样的结果：你希望运行能够从故障中恢复，在某些环境下，还希望随着节点加入或离开而增减 worker 数量。弹性数据并行通过在 DDP 原有的梯度同步逻辑外增加进程管理与容错层，满足这些需求。

在 PyTorch 中，这一进程层内置于 torchrun。它启动并监控 worker 进程、检测崩溃，并重新执行称为 rendezvous（会合）的协调步骤，使新的 worker 组得以形成，节点数可以与原来相同，也可以不同。梯度同步仍由各 worker 内的 DDP 执行；弹性层不实现 AllReduce，也不实现任何训练逻辑，它只管理进程生命周期和恢复。因此，实际上的弹性数据并行，是 DDP 的梯度同步加上启用后由 torchrun 提供的容错进程管理。

你仍使用之前的工具 torchrun 启动。不指定任何弹性或会合选项时，它作为静态启动器运行，作业就是普通 DDP。添加 `--max-restarts`、`--rdzv-id`、`--rdzv-backend`、`--rdzv-endpoint`，并可选地使用 `--nnodes=MIN:MAX` 这样的节点范围，就会启用容错或弹性能力。如果某个 rank 崩溃，启动器停止所有 worker，重新会合，重新创建 worker 组，再次调用训练脚本。如果脚本会加载和保存检查点，训练就能从上次保存的状态继续；DDP 本身并不知道发生了重启。

两种模式分别为：**容错模式**，节点数固定，worker 最多重启 `--max-restarts` 次，world size 不变；**弹性模式**，使用 `--nnodes=MIN:MAX`，允许节点离开或加入，world size 可在重新运行时变化。完整 API、启动选项和实现细节参见官方 Torch Distributed Elastic（TDE）文档。[1]

### 弹性训练如何工作

Worker 通过 rendezvous 组成组。各节点联系会合端点，例如运行 c10d 后端的主机和端口，并等待参与者达到要求数量；弹性作业允许数量处于 MIN 与 MAX 之间。会合完成后，各进程获得全局 `RANK` 和 `WORLD_SIZE`。这些值可能在重启或成员变化后改变，因此训练脚本不应将相关假设硬编码。World size 改变时，有效全局 batch size 也会改变，即每 rank 的 batch 乘以 world size，从而改变梯度噪声和按步数执行的学习率调度。调整规模后立即出现的 loss 尖峰，往往来自这种训练动态变化，而不是 DDP 的 bug。

<!-- PDF page 198 -->

每个节点运行一个 elastic agent，负责启动和监控本地 worker、参与会合，并在节点失败或离开时重启 worker 组。Agent 停止所有 worker，执行新一轮会合，再重新启动。各 agent 通过 rendezvous backend 协调。c10d 后端使用 TCP store，无须额外服务；传入 `--rdzv-backend=c10d` 和 `--rdzv-endpoint=host:port` 即可，默认端口为 29400。etcd 和 etcd-v2 后端使用 etcd server，且必须启用 v2 API。应优先使用 etcd-v2，因为 etcd 后端属于旧实现，将来可能移除。

### 启动弹性训练

在每个节点运行相同的 torchrun 命令，也可以交由作业调度器完成。在单节点上，将会合端点设置为 localhost，即可按下面的命令运行容错训练：

```bash
torchrun --nnodes=1 --nproc_per_node=2 --max_restarts=2 \
    --rdzv_id=elastic_one_node --rdzv_backend=c10d \
    --rdzv_endpoint=127.0.0.1:29400 \
    code/train_elastic_checkpoint.py
```

每张 GPU 启动一个进程。如果某个进程失败，启动器最多重启整个组 `--max_restarts` 次。`train_elastic_checkpoint.py` 会加载和保存检查点，使训练在重启后从上次保存的 epoch 继续。

多节点弹性训练配置为 2–4 个节点、每节点两张 GPU、最多重启三次时，在每个节点上运行相同命令，并将端点替换为主节点的主机名或 IP：

```bash
torchrun --nnodes=2:4 --nproc_per_node=2 --max_restarts=3 \
    --rdzv_id=my_job --rdzv_backend=c10d \
    --rdzv_endpoint=MASTER_HOST:29400 \
    code/train_elastic_checkpoint.py
```

所有节点的 `--rdzv_id` 必须相同；`--rdzv_endpoint` 是 c10d store 所在主节点的主机名和端口。如果需要固定节点数的容错模式，而不需要弹性，将 `--nnodes=2:4` 改为 `--nnodes=2`。

只有训练脚本保存检查点，才能在重启后保留进度：启动时加载已有的最新检查点，然后训练并定期保存，例如每个 epoch 保存一次。只有 rank 0 应写入；先写临时文件，再重命名，实现原子写入，参见本章前面的检查点部分。上述命令使用的 `code/train_elastic_checkpoint.py` 遵循这一模式。当 worker 失败时，为获得更清晰的错误摘要，包括 traceback，可以用 `torch.distributed.elastic.multiprocessing.errors` 中的 `@record` 装饰入口函数。[2]

<!-- PDF page 199 -->

### 何时使用弹性训练

弹性或容错训练适合以下情况：训练持续数天或数周，无法承受单节点故障导致全部进度丢失；集群不可靠或由多方共享，节点故障或抢占频繁；或者需要在运行期间增减节点数，最后一种情况仅适用于弹性模式。对于短作业，或稳定的专用集群，普通 torchrun 配合标准 DDP 更简单，而且通常足够。

## 完整示例：DDP 与 Transformer

`code/train_transformer_ddp.py` 将 DDP 配置、配合 `set_epoch()` 的 DistributedSampler、混合精度（autocast 与 GradScaler），以及由 rank 0 每个 epoch 保存检查点的逻辑组合起来，使用一个小型 GPT 风格 Transformer，包括 embedding、位置编码、Transformer block 和下一 token 预测。它使用随机 token ID 组成的模拟数据集，因此无须下载真实数据即可运行；换成真实数据集后，同样的连接方式依然适用。要尝试真实数据，可以接入已经 tokenization 的语料，例如 NanoGPT[3] 的数据流水线、C4 或 OpenWebText 等公开数据集的一小部分，或任何返回整数 token 序列的 Dataset。

从本章目录启动脚本：

```bash
torchrun --nproc_per_node=8 code/train_transformer_ddp.py
```

脚本中的模拟数据集或模型可以替换为真实数据或更大的模型架构，DDP、AMP 和检查点逻辑不变。这种模式——单一入口、torchrun 启动、训练循环加载和保存检查点——能够扩展到大量 GPU，并支持故障恢复，也可以直接应用于生产工作负载。

## 小结

DDP 是 PyTorch 分布式训练的基础。本章介绍了 DDP 的内部工作机制、单节点与多节点配置、常见问题调试、性能分析与优化，以及检查点、异步训练、弹性扩展等高级场景的处理方法。

<!-- PDF page 200 -->

理解 DDP 的工作方式——梯度同步、分桶和重叠——有助于编写高效的训练代码，并在出现问题时进行调试。本章探讨的核心概念包括：

- **梯度同步**：DDP 使用 AllReduce 聚合所有进程的梯度，确保模型一致性。
- **计算与通信重叠**：DDP 将梯度同步与计算重叠，以隐藏通信延迟。
- **进程管理**：使用 torchrun 启动并管理 DDP 进程。
- **数据分片**：使用 DistributedSampler，确保各进程看到不同的数据。
- **性能优化**：性能分析、混合精度、梯度累积、改善重叠条件和调节桶大小。
- **容错**：为长时间作业使用检查点和弹性训练。

DDP 成熟且经过充分优化，适合大多数分布式训练场景。不过，对于单张 GPU 无法容纳的超大模型，需要采用超越 DDP 的技术，例如下一章介绍的 FSDP（Fully Sharded Data Parallel）。FSDP 通过在 GPU 之间分片模型参数扩展 DDP，使超过任意单张 GPU 显存容量的模型也能够训练。

## 代码摘要

- `torch.distributed.init_process_group()`：初始化用于分布式通信的进程组。
- `DistributedDataParallel`：PyTorch 数据并行分布式训练包装器。
- `DistributedSampler`：在多个进程间划分数据集的采样器。
- `torch.distributed.all_reduce()`：对所有 rank 的张量求和的集合通信操作。
- `torch.distributed.barrier()`：同步组内所有进程。
- `torch.distributed.get_rank()`：获取当前进程的 rank。
- `torch.distributed.get_world_size()`：获取进程总数。
- `torchrun`：PyTorch 分布式训练启动器。
- `torch.nn.parallel.DistributedDataParallel`：DDP 包装类。
- `torch.distributed.destroy_process_group()`：清理进程组。

<!-- PDF page 201 -->

## 参考资料

1. <https://docs.pytorch.org/docs/stable/distributed.elastic.html>
2. PyTorch Elastic 错误处理文档：<https://pytorch.org/docs/stable/elastic/errors.html>
3. <https://github.com/karpathy/nanoGPT>

## 练习

### 实现手动梯度同步

使用 `torch.distributed` 原语手动实现梯度同步，以理解 DDP 内部的工作方式。

要求：

- 函数签名：

```python
def sync_gradients(model: nn.Module, world_size: int) -> None:
    """使用AllReduce在所有rank间同步梯度。"""
    pass
```

- 遍历模型中所有 `requires_grad=True` 的参数。
- 使用 `dist.all_reduce()` 和 `ReduceOp.SUM` 对梯度求和。
- 除以 `world_size` 得到平均值。
- 处理梯度为 `None` 的参数，跳过它们。

测试你的实现，代码跨原 PDF 第 201–202 页：

<!-- PDF page 202 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist

# 简单模型
model = nn.Linear(100, 10).cuda()
# 前向与反向传播
x = torch.randn(32, 100).cuda()
y = torch.randn(32, 10).cuda()
loss = nn.MSELoss()(model(x), y)
loss.backward()
# 手动同步梯度
sync_gradients(model, world_size=dist.get_world_size())
# 验证：所有rank上的梯度应相同
print(f"Rank {dist.get_rank()}: weight grad sum = {model.weight.grad.sum().item():.4f}")
```

### 比较 DP 与 DDP 的性能

编写基准测试脚本，比较 DataParallel（DP）与 DistributedDataParallel（DDP）的性能。

要求：

- 创建 ResNet-50 模型用于基准测试。
- 分别实现 DP 和 DDP 的训练循环。
- 测量吞吐量（样本／秒）、每个设备的 GPU 显存使用量，以及 GPU 利用率百分比。
- 在硬件可用时，分别使用 2、4、8 张 GPU 运行。
- 绘制扩展效率：`efficiency = (N_gpu * throughput_N) / (1 * throughput_1)`。

测试你的实现，代码跨原 PDF 第 202–203 页：

<!-- PDF page 203 -->

```python
import torch
import torch.nn as nn
from torchvision.models import resnet50
import time

def benchmark_dp(model, batch_size, num_iterations):
    """对DataParallel进行基准测试。"""
    model = nn.DataParallel(model)
    # ……训练循环
    return throughput

def benchmark_ddp(model, batch_size, num_iterations, rank, world_size):
    """对DistributedDataParallel进行基准测试。"""
    model = DDP(model, device_ids=[rank])
    # ……训练循环
    return throughput

# 比较结果
dp_throughput = benchmark_dp(resnet50().cuda(), batch_size=64, num_iterations=100)
ddp_throughput = benchmark_ddp(resnet50().cuda(), batch_size=64,
                             num_iterations=100, rank, world_size)
print(f"DP throughput: {dp_throughput:.1f} samples/sec")
print(f"DDP throughput: {ddp_throughput:.1f} samples/sec")
print(f"DDP speedup: {ddp_throughput/dp_throughput:.2f}x")
```

> 译注：原书 `benchmark_ddp` 调用在关键字参数之后又使用位置参数，存在 Python 语法错误；这里保留原式并标明。训练循环和 `throughput` 的计算也由原书省略，仍需读者完成。原题的扩展效率公式同样照录，不能未经核对就与前文的效率定义混用。

### 实现梯度分桶

实现 DDP 梯度分桶的简化版本，以理解通信优化。

要求：

- 类签名：

```python
class GradientBucketer:
    def __init__(self, model: nn.Module, bucket_size_mb: float = 25.0):
        """使用模型和桶大小初始化分桶器。"""
        pass

    def create_buckets(self) -> list[list[nn.Parameter]]:
        """按大小将参数分组到桶中。"""
        pass

    def sync_bucket(self, bucket: list[nn.Parameter]) -> None:
        """同步一个桶的梯度。"""
        pass

    def sync_all(self) -> None:
        """按逆序同步所有桶。"""
        pass
```

- 将参数分组到大小约为 `bucket_size_mb` MB 的桶中。
- 展平每个桶内的梯度，以便高效执行 AllReduce。

<!-- PDF page 204 -->

- 按逆序同步桶，即像 DDP 一样先处理最后一层。
- 测量并报告每个桶的通信时间。

测试你的实现：

```python
from torchvision.models import resnet50
model = resnet50().cuda()
bucketer = GradientBucketer(model, bucket_size_mb=25.0)
# 显示桶结构
buckets = bucketer.create_buckets()
for i, bucket in enumerate(buckets):
    size_mb = sum(p.numel() * 4 / 1e6 for p in bucket)
    print(f"Bucket {i}: {len(bucket)} params, {size_mb:.1f} MB")
# 前向/反向传播
x = torch.randn(32, 3, 224, 224).cuda()
loss = model(x).sum()
loss.backward()
# 同步并计时
import time
start = time.time()
bucketer.sync_all()
print(f"Total sync time: {(time.time() - start) * 1000:.1f} ms")
```

### 实现容错 DDP 训练

创建一个支持检查点和故障自动恢复的训练脚本。

要求：

- 定期保存检查点，每 N 步一次。
- 检查点应包含模型 state dict、优化器 state dict、学习率调度器状态、当前 epoch 和 step，以及 torch、NumPy、Python 的随机状态。
- 实现从最新检查点自动恢复。

<!-- PDF page 205 -->

- 由 rank 0 保存，并使用 barrier 同步。
- 通过终止并重新启动训练来测试恢复。

测试你的实现：

```python
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

class FaultTolerantTrainer:
    def __init__(self, model, optimizer, checkpoint_dir, save_every=100):
        self.model = model
        self.optimizer = optimizer
        self.checkpoint_dir = checkpoint_dir
        self.save_every = save_every
        self.step = 0
        self.epoch = 0

    def save_checkpoint(self):
        """保存检查点，仅由rank 0执行。"""
        pass

    def load_checkpoint(self) -> bool:
        """若有最新检查点则加载；已加载时返回True。"""
        pass

    def train_step(self, batch):
        """执行一个训练步骤，并定期保存检查点。"""
        pass

# 用法
trainer = FaultTolerantTrainer(model, optimizer, "./checkpoints")
if trainer.load_checkpoint():
    print(f"Resumed from step {trainer.step}")
for epoch in range(trainer.epoch, num_epochs):
    for batch in dataloader:
        trainer.train_step(batch)
```

### 使用 NCCL 分析通信模式

编写一个脚本，对 DDP 训练期间的 NCCL 通信模式进行性能分析。

<!-- PDF page 206 -->

要求：

- 使用 `torch.cuda.Event` 测量通信时间。
- 分析不同的集合通信操作：AllReduce（梯度同步）、Broadcast（参数同步），以及使用时的 AllGather。
- 测量带宽利用情况：`bandwidth = data_size / time`。
- 与理论峰值带宽比较。
- 生成展示通信瓶颈的报告。

测试你的实现，代码跨原 PDF 第 206–207 页：

<!-- PDF page 207 -->

```python
import torch
import torch.distributed as dist

def profile_allreduce(tensor_size_mb: float, num_iterations: int = 10):
    """分析AllReduce性能。"""
    tensor = torch.randn(int(tensor_size_mb * 1e6 / 4)).cuda()
    # 预热
    for _ in range(3):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    # 性能分析
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(num_iterations):
        dist.all_reduce(tensor)
    end.record()
    torch.cuda.synchronize()
    time_ms = start.elapsed_time(end) / num_iterations
    bandwidth_gbps = (tensor_size_mb * 2 / 1000) / (time_ms / 1000)  # Ring AllReduce：2倍数据量
    return time_ms, bandwidth_gbps

# 测试不同大小
for size_mb in [1, 10, 100, 500]:
    time_ms, bw = profile_allreduce(size_mb)
    print(f"Size: {size_mb:4d} MB, Time: {time_ms:6.2f} ms, Bandwidth: {bw:.1f} GB/s")
```

> 译注：上述带宽计算照录原书，使用了“2 倍数据量”近似；前文给出的 ring 传输系数为 2·(N−1)/N，两者不可在有限 rank 数时直接等同。变量名 bandwidth_gbps 与输出 GB/s 的大小写也有差异，阅读时应以实际计算单位为准。

## 预期学习成果

完成这些练习后，你应该能够：

- 从底层理解梯度同步的工作方式。
- 比较 DP 和 DDP 的性能特点。
- 实现梯度分桶，优化通信。
- 构建容错分布式训练系统。
- 分析 NCCL 的通信模式和性能。
- 识别并解决 DDP 训练中的通信瓶颈。

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按页面步骤操作。

![原书资源解锁二维码](assets/original/page-207-image-01.png)

![立即解锁（UNLOCK NOW）](assets/original/page-207-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。


<a id="chapter-04"></a>

<!-- source: PDF pages 208–253; chapter 04 -->

<!-- PDF page 208 -->

# 第 4 章 使用全分片数据并行（FSDP）扩展训练规模

*通过参数分片，训练超出单张 GPU 显存容量的模型*

> 数据中心是新的计算单元。
>
> ——NVIDIA 首席执行官黄仁勋

## 从 DDP 到 FSDP

全分片数据并行（Fully Sharded Data Parallel，FSDP）是一种训练策略：它将模型参数、梯度和优化器状态分片到多个设备上，使每个设备只持有完整模型的一部分。在第 3 章中，我们使用了 DDP，它在每张 GPU 上复制整个模型；当模型能够装入单张 GPU 的显存时，这种方法很有效。当模型（加上梯度和优化器状态）超过该显存容量时，DDP 就不再可行。FSDP 通过将模型及其训练状态分布到多张 GPU 上来解决这一问题，从而使你能够训练超过任一单独设备显存容量的模型。

PyTorch 为 GPU 训练提供了两种主要的 FSDP API，此外还为 TPU 提供了单独的实现：

- **FSDP1（`FullyShardedDataParallel`）**：最初的包装类，采用扁平参数方法。

<!-- PDF page 209 -->

- **FSDP2（`fully_shard()`）**：较新的逐参数分片设计，通过 `fully_shard()` 使用。它更简单、更灵活，也是 PyTorch 的发展方向。
- **通过 SPMD 实现的 FSDP（`SpmdFullyShardedDataParallel`）**：面向 XLA/TPU 设备，使用 GSPMD 进行自动并行化。

本章讨论参数分片、all-gather 和 reduce-scatter 等同时适用于这两种 API 的通用技术时，统一使用不带数字的 FSDP 名称。需要区分时，则明确写作 FSDP1 或 FSDP2。

本章重点介绍用于 GPU 训练的 FSDP2；对于 CUDA 设备上的新项目，这是推荐采用的方法。FSDP1 仍然可用，也仍用于生产代码库；例如，Wan2.2 将 PyTorch FSDP 与 DeepSpeed Ulysses 结合，用于多 GPU 推理。[1] 下文先概述 FSDP1，然后重点介绍 FSDP2。有关 TPU 训练，请参阅“通过 SPMD 为 TPU/XLA 实现 FSDP”一节。

## 为什么 FSDP 能支持超出显存容量的模型

基本思路很直接：不再让每张 GPU 都保存完整模型，而是将模型拆分。每张 GPU 持有一份参数分片。在前向传播期间，通过 all-gather 收集所需参数。在反向传播期间，计算本地分片上的梯度，然后通过 reduce-scatter 在 GPU 之间进行聚合。

> 译注（原书表述差异）：这里的“在本地分片上计算梯度”沿用原文措辞；原书随后在图 4.2 及其正文中明确描述为先基于临时收集的完整参数计算梯度，再将归约后的梯度分片。两处表述应结合阅读。

下面进一步分析其重要性。使用 DDP 训练大型模型时，每张 GPU 都需要存储：

1. **模型参数**：即权重本身。对于以 BF16 表示的 7B 参数模型，大小为 7B × 2 字节 = 14 GB。
2. **梯度**：与参数大小相同。BF16 梯度还需要 14 GB。
3. **优化器状态**：对于 Adam，以 FP32 存储的动量和方差占用相当于两份 FP32 参数的空间，即 7B × 4 字节 × 2 = 56 GB。
4. **激活值**：取决于批大小和序列长度，但对于大型模型，很容易达到数十 GB。

因此，对于使用 Adam 的 7B 模型，仅参数、梯度和优化器状态，每张 GPU 就需要 14 + 14 + 56 = 84 GB，已经超过一张 80 GB H100 的容量，而且这还没有计入激活值。混合精度 Adam 还会保留一份 FP32 主权重副本（7B 模型额外需要约 28 GB），因此实际的 DDP 占用更接近 112 GB。使用 FSDP 时，这些组成部分会分片到各张 GPU：每个设备持有每一部分的 1/N（N 为 GPU 数量）。使用 8 张 GPU 时，上述三项在每张 GPU 上的占用为 84 / 8 = 10.5 GB，从而为激活值留出空间。在实践中，这意味着同一个 7B 模型可以通过 FSDP 装入 8 张 GPU，而使用 DDP 时却无法装入单张 80 GB GPU。

<!-- PDF page 210 -->

![图 4.1：7B 模型的每 GPU 显存占用：DDP 与 FSDP](assets/original/page-210-image-01.png)

*图 4.1：7B 模型的每 GPU 显存占用：DDP 与 FSDP。*

图中文字对照：Number of GPUs＝GPU 数量；Memory per GPU (GB)＝每 GPU 显存占用（GB）；DDP (full model/opt per GPU)＝DDP（每张 GPU 保存完整模型／优化器状态）；FSDP (sharded per GPU)＝FSDP（每张 GPU 保存分片）；80 GB GPU (e.g. H100)＝80 GB GPU（例如 H100）；Memory (GB)＝显存占用（GB）；80 GB limit＝80 GB 容量上限；Parameters＝参数；Gradients＝梯度；Optimizer states＝优化器状态；FSDP (N=8)＝FSDP（N=8）。

图 4.1 展示了这一比较：使用 DDP 时，每张 GPU 都持有完整的 84 GB 数据（参数、梯度和优化器状态），超出 80 GB 设备的容量；使用 FSDP 时，每张 GPU 的显存占用按 84/N 下降，使用 8 张 GPU 时，每张仅占用 10.5 GB，能够为激活值留出空间。

> **注意：激活值不参与分片**
>
> FSDP 只对参数、梯度和优化器状态进行分片，不对激活值分片。在前向和反向传播期间，每张 GPU 仍然需要为自己处理的那部分批次存储激活值，因此激活值显存仍是每张 GPU 都要承担的开销。激活检查点等技术（在反向传播期间重新计算激活值，而不是存储它们）通常会与 FSDP 结合使用，为临时通过 all-gather 收集的参数腾出空间。

## FSDP 如何工作

FSDP 的核心思想源于微软研究院在 2019 年发表的 ZeRO（Zero Redundancy Optimizer，零冗余优化器）论文。[2] ZeRO 指出，在数据并行训练中，每张 GPU 都保存完整的模型、梯度和优化器状态副本，其中大部分是冗余的。将它们划分到各张 GPU，并仅在需要时进行收集，就可以在不改变底层数据并行算法的前提下，训练大得多的模型。第 5 章将详细介绍 ZeRO；这里重点介绍 PyTorch 对这些思想的原生实现。

PyTorch 的 FSDP 通过两种集合通信操作实现这一思想。前向传播期间，当某一层需要其参数时，FSDP 会从所有 GPU 通过 all-gather 收集这些参数，临时重建完整的参数张量（参见第 1 章）。该层完成计算后，收集得到的

<!-- PDF page 211 -->

参数便会被释放。反向传播期间，先在本地基于完整的（临时收集的）参数计算梯度，然后在 GPU 之间执行 reduce-scatter，使每张 GPU 最终持有聚合后梯度中属于自己的分片（参见第 1 章）。

![图 4.2：FSDP：前向传播中的 All-Gather 与反向传播中的 Reduce-Scatter](assets/original/page-211-image-01.png)

*图 4.2：FSDP：前向传播中的 All-Gather 与反向传播中的 Reduce-Scatter。*

图中文字对照：Forward Pass: All-Gather＝前向传播：全收集；Backward Pass: Reduce-Scatter＝反向传播：归约散播；1. Parameters are Sharded (1/N)＝1. 参数已分片（1/N）；2. Parameters Reconstructed for Forward＝2. 为前向传播重建参数；1. Gradients Computed for Full Layer＝1. 计算完整层的梯度；2. Gradients Reduced & Sharded (1/N)＝2. 梯度经归约后分片（1/N）；Collectives＝集合通信；Rank 0–3＝进程秩 0–3；Full P＝完整参数 P；P0–P3 为参数分片；∇Full 表示完整梯度；ΣG₀–ΣG₃ 表示归约后的各梯度分片。

图 4.2 展示了这两个步骤。在左图（前向传播）中，每个 rank 持有一份参数分片（1/N）；执行 All-Gather 后，每个 rank 都会临时拥有完整参数。在右图（反向传播）中，每个 rank 都有完整梯度；执行 Reduce-Scatter 后，每个 rank 只保留归约后梯度中属于自己的分片（1/N）。

关键在于，并不需要同时持有所有参数。神经网络按顺序处理各层：先前向计算第 1 层，再计算第 2 层，依此类推。FSDP 利用这一点，通过 all-gather 收集当前层的参数，使用后释放，再进入下一层。这也是激活检查点与 FSDP 很适合配合使用的原因：它降低了激活值占用的显存，为临时通过 all-gather 收集的参数留出空间。

## FSDP1 与 FSDP2：演进历程

PyTorch 最初的 FSDP（2021 年发布，通常称为 FSDP1）采用了借鉴 FairScale 实现的扁平参数设计。它将被包装模块中的所有参数展平为一个连续的 `FlatParameter` 张量，然后在 GPU 之间对该张量进行分片。这种方法有效，但存在局限：同一组中的所有参数必须具有相同的 dtype，冻结参数需要单独分组，而且展平操作使编译器更难优化通信模式。

<!-- PDF page 212 -->

FSDP2（于 2024 年通过 PyTorch RFC #114299 引入[3]）采用了不同的方法：使用带有 `Shard(0)` 的 `DTensor` 进行逐参数分片。它不再展平参数，而是独立地沿第 0 维对每个参数张量分片。在 4 张 GPU 上，形状为 `(4096, 1024)` 的线性层权重会变为 4 个形状为 `(1024, 1024)` 的分片，每个 rank 持有四分之一的行。不再需要展平，也不再有 `FlatParameter` 类。当第 0 维不能被 world size 整除时，FSDP2 会填充张量；对于非常小的参数，则可能采用复制而不是分片。

![图 4.3：FSDP1 与 FSDP2 的参数布局](assets/original/page-212-image-01.png)

*图 4.3：FSDP1 与 FSDP2 的参数布局。*

图中文字对照：FSDP1: FlatParameter＝FSDP1：扁平参数；FSDP2: Per-Parameter Sharding＝FSDP2：逐参数分片；Original Parameters＝原始参数；Flatten & Concatenate＝展平并拼接；Shard across N ranks＝跨 N 个 rank 分片；Sharded (N=4)＝分片后（N=4）；Each rank holds 1/N of FlatParameter＝每个 rank 持有 FlatParameter 的 1/N；Shard each on dim 0＝分别沿第 0 维分片；Per-Parameter Sharding (N=4)＝逐参数分片（N=4）；Each rank holds dim-0 shard of every parameter＝每个 rank 持有每个参数沿第 0 维切出的分片；Rank 0–3＝进程秩 0–3。原始参数形状为 W1 `(4096,1024)`、W2 `(1024,)`、W3 `(1024,4096)`；逐参数分片后依次为 `(1024,1024) ×4`、`(256,) ×4`、`(256,4096) ×4`。

图 4.3 展示了二者的区别。FSDP1（左）先将参数 W1、W2、W3 拼接为一个扁平张量，再跨 rank 分片。FSDP2（右）独立地沿第 0 维对每个参数进行分片，每个 rank 持有每个参数的一部分。

逐参数设计更简单（约 3 千行代码，而 FSDP1 约为 1.4 万行），也更灵活。你可以混用不同 dtype（部分参数为 fp8，其他参数为 bf16），将冻结参数和可训练参数放在同一组，不经过收集就保存分片检查点，并让编译器能够看到各个参数，从而更好地优化。集合通信操作仍然相同，即 All-Gather 和 Reduce-Scatter，但参数布局有了根本变化。

## 原始 FSDP（FSDP1）

原始 FSDP（通常称为 FSDP1）是 `torch.distributed.fsdp` 中的包装类 `FullyShardedDataParallel`。它将每个被包装模块的参数展平为单个 `FlatParameter` 对象（该类的一个实例），再跨 rank 对其进行分片；同样的 all-gather 和

<!-- PDF page 213 -->

reduce-scatter 思想也适用。使用方式类似于 DDP：先包装模型（或通过 `wrap()` 包装子模块），然后照常训练。

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 风格
    device_id=torch.cuda.current_device(),
)
```

可以使用 `FSDP.set_state_dict_type()` 以及 `StateDictConfig` / `OptimStateDictConfig` 处理检查点；混合精度通过 `MixedPrecision` 配置。

尽管 FSDP2 是新项目推荐采用的 API，但 FSDP1 仍然具有价值，其技术原因并不只是旧项目的惯性。以开源视频生成模型 Wan2.2 为例，它仍在使用 FSDP1。[1]

首先，Wan2.2 依靠 DeepSpeed Ulysses 实现序列并行，以处理高分辨率视频帧。Ulysses 使用特定的 all-to-all 模式分配注意力头，这些模式已围绕 FSDP1 接口经过充分打磨。虽然 FSDP2 的 `DeviceMesh` 面向多维并行设计，但在 FSDP + Ulysses 的混合配置中，FSDP1 接入 `distributed_c10d` 进程组调用的钩子往往更加稳定、可预测。

其次，混合专家架构（总参数量 27B／激活参数量 14B）要求对非均匀分片进行精确控制。当专家在不同时间步之间动态换入换出或卸载时，FSDP1 通过 `ModuleWrapPolicy` 提供的手动包装策略能让开发者进行细粒度控制；对于这种用例，它往往比 FSDP2 的 `fully_shard` 标注更容易调试。

第三，该模型使用 UMT5-XXL 进行文本编码，这是一个庞大的冻结参数块。Hugging Face 生态中的许多优化 T5 包装器都是为 FSDP1 的 `ShardedGradScaler` 和自动包装策略构建的。将整个流水线（编码器 + DiT + VAE）迁移到 FSDP2，需要重写 T5 集成，以避免混合版本带来的分布式错误。

当你接触或扩展这类项目时，理解 FSDP1 的包装类风格和扁平参数行为就十分必要。

<!-- PDF page 214 -->

## FSDP2：逐参数分片 API

对于新项目，FSDP2 提供了更清晰的设计。它不再通过一个类来包装模块，而是使用 `fully_shard()` 函数原地修改模块，因此更偏向函数式，也更易组合。这与最初采用类似 DDP 包装类的 FSDP 有显著区别。

以下展示了 API 的形式。完整可运行示例位于 `code/train_fsdp2.py`：

```bash
torchrun --nproc_per_node=2 code/train_fsdp2.py
```

核心模式如下：

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

# 初始化设备网格
mesh = init_device_mesh("cuda", (world_size,))

# 对模型应用 FSDP
fully_shard(
    model,
    mesh=mesh,
    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
)
```

与原始 FSDP 的关键区别在于，`fully_shard()` 原地修改模型。它不会返回一个经过包装的模型；你的模型本身就成为 FSDP 模型。这使其更容易与其他变换组合，也能更好地配合 `torch.compile`。

使用分层分片（每个块单独包装）的最简 Transformer 示例见 `code/fsdp2_basic.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_basic.py
```

<!-- PDF page 215 -->

## 设备网格：基础

`DeviceMesh` 是 PyTorch 中的一种新抽象，用于表示设备的逻辑排列。对于 FSDP，通常使用一维网格（所有 GPU 都在同一个维度上）：

```python
from torch.distributed.device_mesh import init_device_mesh

# 标准 FSDP 使用的一维网格（4 张 GPU）
mesh = init_device_mesh("cuda", (4,))
```

这样会创建一个将所有 GPU 排列在单个维度上的网格。对于 4 张 GPU，这个排列就是 `[0, 1, 2, 3]`。

在超大规模集群中，跨所有 GPU 进行完全分片可能产生过多的跨节点通信。混合分片数据并行（Hybrid Sharded Data Parallel，HSDP）通过仅在每个节点内对参数分片、在节点之间进行复制来解决这一问题，以部分显存换取节点间流量的减少。我们将在“混合分片”一节详细介绍 HSDP；这里先展示如何设置二维网格：

```python
# 用于混合分片的二维网格
# 2 个节点 × 每节点 4 张 GPU = 共 8 张 GPU
mesh = init_device_mesh("cuda", (2, 4))
```

这样会将 GPU 排列为二维网格，适用于希望在节点内分片、在节点间复制的超大规模训练。

![图 4.4：设备网格：一维（FSDP）与二维（HSDP）](assets/original/page-215-image-01.png)

*图 4.4：设备网格：一维（FSDP）与二维（HSDP）。*

图中文字对照：1D Mesh (FSDP)＝一维网格（FSDP）；2D Mesh (HSDP)＝二维网格（HSDP）；N0、N1＝节点 0、节点 1；R0–R7＝进程秩 0–7。

图 4.4 展示了这两种网格配置。在一维网格（左图）中，标记为 R0–R3 的四张 GPU 构成一个分片组，每张 GPU 持有每个参数的不同分片。在二维网格（右图）中，N0 和 N1 表示两个物理节点（例如，通过 InfiniBand 连接的两台服务器）。

<!-- PDF page 216 -->

在每个节点内，GPU 沿第 1 维（绿色箭头）进行分片，因此 N0 中的 R0–R3 各自持有不同的参数分片。在节点之间，位于相同位置的 GPU 沿第 0 维（红色箭头）共享相同的分片，即 N0 中的 R0 与 N1 中的 R4 持有相同数据。这种混合方法将大量 all-gather 流量保留在高速节点内互连（NVLink）上，只通过较慢的节点间网络交换梯度。

## 关键参数

`fully_shard()` 函数接受多个控制分片行为的参数。`mesh` 参数指定用于分片的 `DeviceMesh`，标准 FSDP 通常使用一维网格，混合分片（HSDP）则使用二维网格。

最重要的参数是 `reshard_after_forward`，它控制显存与通信之间的权衡。设置为 `True`（默认值）时，每层前向传播结束后立即重新对参数分片，以释放显存，但反向传播期间需要额外执行一次 all-gather。这对应 ZeRO-3 的行为。设置为 `False` 时，前向传播之后仍将参数保留在显存中，虽然占用更多显存，但省去了反向传播中的 all-gather，类似于 ZeRO-2。还可以传入整数，将参数重新分片到一个中间规模；例如，`reshard_after_forward=2` 只在 2 张 GPU 上分片，而非所有 GPU，其行为模仿了 ZeRO++ 的 hybrid parameter zero（hpZ）。

对于大多数显存受限场景，默认值 `True` 是合适的选择。如果显存仍有余量，而通信是瓶颈，可以尝试 `False`。

![图 4.5：reshard_after_forward：True 与 False](assets/original/page-216-image-01.png)

*图 4.5：`reshard_after_forward`：`True` 与 `False`。*

图中文字对照：Fwd＝前向传播；Bwd＝反向传播；AG＝All-Gather（全收集）；RS＝Reduce-Scatter（归约散播）；L1、L2＝第 1、2 层计算；free＝释放；keep＝保留。上下两幅分别对应 `reshard_after_forward=True` 和 `reshard_after_forward=False`。

<!-- PDF page 217 -->

图 4.5 比较了这两种模式。每行展示一个两层模型的前向（Fwd）或反向（Bwd）传播。彩色块的含义如下：AG（All-Gather，紫色）用于收集分片参数，L1/L2（Compute，黄色）表示层计算，RS（Reduce-Scatter，红色）用于分发梯度。当 `reshard_after_forward=True`（上图）时，每层前向传播后都会释放参数（标记为“free”），反向传播时必须再次通过 all-gather 收集参数；这能保持较低的显存占用，但会使 all-gather 通信量翻倍。当设置为 `False`（下图）时，前向传播之后参数仍保留在显存中（标记为“keep”），因此反向传播完全跳过 all-gather；峰值显存占用更高，但通信量更少。

混合精度通过 `mp_policy` 配置。需要指定参数存储使用的 `param_dtype`（例如 `torch.bfloat16`）、梯度归约使用的 `reduce_dtype`（为保证数值稳定性，通常使用 `torch.float32`），还可以选择指定层输出的 `output_dtype`：

```python
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
)
```

由于 FSDP2 对每个参数单独分片，而不是展平到单个缓冲区中，因此可以自由混用 dtype，例如某些层使用 fp8，另一些层使用 bf16。原始 FSDP 则要求同一组中的所有参数具有相同的 dtype。

最后，在 GPU 显存耗尽时，可以通过 `offload_policy` 启用 CPU 卸载：

```python
from torch.distributed.fsdp import CPUOffloadPolicy

fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
```

卸载会带来性能开销，因此应在其他显存优化方法都用尽之后，将它作为最后的手段。减速幅度因 PCIe 代际、CPU 内存带宽和优化器状态大小而异；CPU 卸载的粗略经验范围是降低 20%–50%。

<!-- PDF page 218 -->

## 分层分片

除了这些每次调用时的参数之外，FSDP2 还允许控制分片边界位于模型层级结构中的什么位置。你可以在不同层级应用 `fully_shard()`，例如，逐个包装 Transformer 块，同时让嵌入层保持不分片：

```python
# 分别对每个 Transformer 层进行分片
for layer in model.transformer.layers:
    fully_shard(layer, mesh=mesh)

# 不对嵌入层分片（它很小）
# fully_shard(model.embedding, mesh=mesh)  # 跳过此项
```

这样就可以细粒度控制哪些部分进行分片。小型层（例如嵌入层）可能无法从分片中获益，反而增加通信开销，因此可以让它们保持不分片。

图 4.6 对比了这两种方法。两幅图都展示了一个 Transformer 模型，其中包含嵌入层（Embed）、四个 Transformer 块（Block 0–3）和输出头（Head）。红色虚线框表示 FSDP 单元的边界。对于分层分片（左），通过在循环中调用 `fully_shard(block)`，将每个 Transformer 块包装为一个单独的 FSDP 单元，而嵌入层和输出头保持不分片。这意味着 all-gather 和 reduce-scatter 发生在块的边界，从而支持预取（在当前块计算时收集下一个块的参数）以及细粒度显存管理（任一时刻只需在显存中保留一个块的完整参数）。对于整体分片（右），只调用一次 `fully_shard(model)`，将整个模型包装成一个 FSDP 单元。这种方法更简单，但需要一次性收集所有参数，导致更高的峰值显存占用。

<!-- PDF page 219 -->

![图 4.6：分层分片与整体分片](assets/original/page-219-image-01.png)

*图 4.6：分层分片与整体分片。*

图中文字对照：Hierarchical Sharding＝分层分片；Flat Sharding＝整体分片；Embed＝嵌入层；Block 0–3＝第 0–3 个 Transformer 块；Head＝输出头。左图四个块各有独立的红色虚线边界；右图整个模型位于同一个红色虚线边界内。

## 完整工作示例：使用 FSDP 进行 T5 摘要训练

`code/FSDP/` 中的完整可运行示例使用 FSDP1 和 FSDP2 训练 T5（FLAN-T5）[4] 进行文本摘要，并包含检查点、混合精度和示例训练日志。

该示例提供三个入口，便于在相同任务和模型上比较单 GPU 训练、FSDP1 与 FSDP2：

- **FSDP1**：`T5_training_FSDP1.py` 使用 `FullyShardedDataParallel`、`ShardingStrategy.FULL_SHARD`、混合精度以及 FSDP1 风格的状态字典处理来包装 FLAN-T5。在处理仍然依赖原始 FSDP API 的代码库时，使用该脚本。
- **FSDP2**：`T5_training_FSDP2.py` 使用 `fully_shard()` 和分布式检查点（Distributed Checkpoint，DCP）API；这是新项目推荐使用的脚本。
- **单 GPU 基线**：`T5_training_Single.py` 在一张 GPU 上训练同一个模型（不使用 FSDP），可用于检查正确性，并比较显存占用与吞吐量。

所有脚本都位于 `code/FSDP/`。运行训练脚本之前，请在 `code/FSDP/` 目录下运行以下命令下载 WikiHow 数据集：

```bash
bash download_dataset.sh
```

<!-- PDF page 220 -->

将 CSV 文件下载到 `data/` 目录。该目录中的 README 介绍了可选模型（从 `flan-t5-small` 到 `flan-t5-xxl`）、显存要求以及命令行选项。

**运行示例。** 单 GPU 基线：

```bash
python code/FSDP/T5_training_Single.py
```

在 2 块 GPU 上运行 FSDP1：

```bash
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP1.py
```

在 2 块 GPU 上运行 FSDP2：

```bash
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP2.py
```

较大的模型（例如 `--model-name google/flan-t5-xl` 或 `google/flan-t5-xxl`）可能需要更小的批大小。

**比较。** 以下数据来自在 H200 GPU 上运行示例的结果。单 GPU 训练将完整模型保存在一块设备上；当模型能够放入显存时，它的每 GPU 迭代吞吐量（it/s）可能最高。不过，使用 2 块 GPU 时，批次会分布到两块 GPU 上，因此每轮训练的实际耗时更短（例如，XL 模型为 49 秒，而不是 91 秒）。单 GPU 训练无法扩展到超过单块 GPU 显存容量的模型，例如 FLAN-T5-XXL。FSDP1 和 FSDP2 将参数、梯度以及优化器状态分片到多块 GPU 上，从而降低每块 GPU 的显存占用，并支持训练更大的模型。

对于较小的 FLAN-T5-XL（3B）模型，单块 H200 的显存足以容纳单 GPU 训练；使用 2 块 GPU 时，FSDP1 将每 GPU 显存占用大致减半，并缩短了每轮训练的实际耗时（49 秒，而不是 91 秒）。这一加速主要来自将批次分摊到两块 GPU 上；每 GPU 的迭代速率（it/s）几乎没有变化，并不是 FSDP 让每一步运行得更快。表 4.1 给出了具体数据。

| 模式 | GPU 数量 | 每 GPU 显存占用 | 每 GPU 峰值显存占用 | 吞吐量 | 每轮耗时 |
| --- | --- | --- | --- | --- | --- |
| 单 GPU | 1 | 约 43 GB | 约 58 GB | 约 4.36 it/s | 约 91 s |
| FSDP1 | 2 | 约 22 GB | 约 33 GB | 约 4.09 it/s | 约 49 s |

表 4.1：FLAN-T5-XL（3B）的单 GPU 与 FSDP1（2 块 GPU）对比。数据来自 H200 GPU 上的示例运行。

<!-- PDF page 221 -->

对于 FLAN-T5-XXL（110 亿参数），即便使用 H200（140 GB），单 GPU 训练也会发生显存不足（OOM）。表 4.2 比较了在 2 块 GPU 上运行 FSDP1 和 FSDP2 的情况。

| 模式 | GPU 数量 | 每 GPU 显存占用 | 每 GPU 峰值显存占用 | 吞吐量 | 每轮耗时 |
| --- | --- | --- | --- | --- | --- |
| 单 GPU | 1 | OOM | OOM | — | — |
| FSDP1 | 2 | 约 84 GB | 约 105 GB | 约 1.96 it/s | 约 101 s |
| FSDP2 | 2 | 约 84 GB | 约 105 GB | 约 1.86 it/s | 约 106 s |

表 4.2：FLAN-T5-XXL（11B）上的单 GPU、FSDP1 和 FSDP2 对比。数据来自 H200 GPU 上的示例运行。

表中显示，在这一配置下，FSDP1 和 FSDP2 的显存占用与吞吐量几乎相同。这里选择 FSDP2 的理由并非单纯的速度，而是更简单的 API、与 `torch.compile` 更紧密的集成，以及通过 DCP 实现的分片检查点。随着作业和代码库规模扩大，这些因素会变得更加重要。

**代码分析：** 以下片段展示 T5 示例如何实现模型加载、分层分片以及混合精度。

**FSDP1：策略与包装器。** 在 FSDP1 中，策略是传给包装器的配置对象：混合精度策略指定参数和梯度的数据类型（例如 `bfloat16`），以节省显存并加速计算；包装策略则是一个可调用对象，用来告诉 FSDP 应将哪些子模块包装成独立的 FSDP 单元（此处为每个 `T5Block`）。这样，分片便具有层次结构，而 all-gather/reduce-scatter 会在块边界执行。脚本通过 `get_policies` 获取这两种策略，然后用 FSDP 包装器类包装已经加载的模型。以下代码片段来自 `T5_training_FSDP1.py` 和 `policies/wrapping.py`。

<!-- PDF page 222 -->

```python
# get_policies (T5_training_FSDP1.py): mixed precision + wrap policy
def get_policies(cfg, rank):
    mixed_precision_policy = None
    if cfg.mixed_precision:
        # e.g. policies.bfSixteen for bfloat16
        mixed_precision_policy = policies.bfSixteen
    wrapping_policy = policies.get_t5_wrapper()  # targets T5Block
    return mixed_precision_policy, wrapping_policy

# Wrap policy (policies/wrapping.py): wrap each T5Block as an FSDP unit
def get_t5_wrapper():
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    return functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={T5Block},
    )
# Apply FSDP (T5_training_FSDP1.py): model already from setup_model()
mixed_precision_policy, t5_auto_wrap_policy = get_policies(train_config, rank)
model = FSDP(model,
    auto_wrap_policy=t5_auto_wrap_policy,
    mixed_precision=mixed_precision_policy,
    sharding_strategy=fsdp_config.sharding_strategy,
    device_id=torch.cuda.current_device(),
    limit_all_gathers=fsdp_config.limit_all_gathers)
```

**FSDP2：混合精度策略。** FSDP2 使用 `MixedPrecisionPolicy`，而不是 FSDP1 的 `MixedPrecision` 对象。脚本调用 `get_policies(train_config, rank)`，根据配置构建策略；随后通过 `fsdp_kwargs["mp_policy"]` 将这一策略传入每次 `fully_shard(...)` 调用。以下代码片段来自 `T5_training_FSDP2.py`。

<!-- PDF page 223 -->

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
def get_policies(cfg, rank):
    """Establish mixed precision policy for FSDP2 (no wrap policy; sharding is explicit)."""
    mp_policy = None
    if cfg.mixed_precision:
        bfloat_available = bfloat_support()
        if bfloat_available and not cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )
            if rank == 0:
                print("bFloat16 enabled for mixed precision - using MixedPrecisionPolicy")
        elif cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
            )
    return mp_policy
# In fsdp_main: get policy once, then pass into every fully_shard call
mp_policy = get_policies(train_config, rank)
fsdp_kwargs = {}
if mp_policy is not None:
    fsdp_kwargs["mp_policy"] = mp_policy
# ... later: fully_shard(block, **fsdp_kwargs) and fully_shard(model, **fsdp_kwargs)
```

**FSDP2：加载模型，再对每个块和根模块进行分片。** 模型通过 `from_pretrained` 加载，然后移动到设备上。这里没有自动包装策略：脚本显式遍历 `model.encoder.block` 和 `model.decoder.block`（每个元素都是一个 `T5Block`），并调用 `fully_shard(block, **fsdp_kwargs)`，使每个块成为独立的分片单元；随后调用 `fully_shard(model, **fsdp_kwargs)` 包装根模块。顺序很重要：必须先对子模块分片，再对根模块分片。

注意，这个示例省略了 `mesh` 参数。使用单个进程组运行时（这是常见情况），`fully_shard()` 会根据 world size 推断默认网格。对于多维并行（例如 HSDP），则需要像前面章节所示那样显式传入 `mesh`。以下代码片段来自 `T5_training_FSDP2.py`。

```python
from torch.distributed.fsdp import fully_shard
model = T5ForConditionalGeneration.from_pretrained(model_name)
model = model.to(device)
# fsdp_kwargs already holds mp_policy from get_policies()
# Shard encoder blocks (each T5Block becomes one FSDP unit)
if hasattr(model, 'encoder') and hasattr(model.encoder, 'block'):
    for block in model.encoder.block:
        fully_shard(block, **fsdp_kwargs)
# Shard decoder blocks
if hasattr(model, 'decoder') and hasattr(model.decoder, 'block'):
    for block in model.decoder.block:
        fully_shard(block, **fsdp_kwargs)
# Shard the entire model (root); children must already be sharded
fully_shard(model, **fsdp_kwargs)
```

<!-- PDF page 224 -->

对于连加载时都无法放入内存的模型，请参阅“初始化最佳实践”（meta 设备、`to_empty` 和 `reset_parameters`）。

## 使用 FSDP2 保存检查点

模型完成分片并开始训练后，就需要保存检查点。长时间运行的训练可能因为硬件错误、抢占或程序缺陷而失败，丢失数天的进度会令人痛苦。FSDP2 让检查点处理比以前更简单：由于分片状态字典与训练时的表示形式一致，每个 rank 只需直接保存自己的分片。无需汇集到 rank 0，也无需在加载时重新分片。保存和加载都在本地进行，因此更快、占用的内存也更少。

> 译注（适用范围）：上文“无需在加载时重新分片”未明确加载时是否改变 world size。章节末尾练习另行要求支持不同 world size 的加载；不要把这里的简述理解为任意 world size 下均不需要重新分片。

有两种方法：使用 Distributed Checkpoint（DCP，分布式检查点）API，或手动处理分片状态字典。

### 使用 DCP API（推荐）

推荐使用 DCP API 保存和加载 FSDP2 检查点。它负责处理分片状态字典的全部复杂细节。完整的可运行示例位于 `code/fsdp2_checkpoint_dcp.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_checkpoint_dcp.py
```

关键函数是 `save_checkpoint_dcp` 和 `load_checkpoint_dcp`：

<!-- PDF page 225 -->

```python
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict, get_optimizer_state_dict,
    set_model_state_dict, set_optimizer_state_dict, StateDictOptions,
)
import torch.distributed.checkpoint as dcp
def save_checkpoint_dcp(model, optimizer, epoch, checkpoint_dir):
    """Save checkpoint using DCP API."""
    model_state_dict = get_model_state_dict(
        model=model,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True),
    )
    optim_state_dict = get_optimizer_state_dict(
        model=model, optimizers=optimizer,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True),
    )
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    dcp.save({"model": model_state_dict, "optimizer": optim_state_dict, "epoch": epoch},
             checkpoint_id=checkpoint_path)
def load_checkpoint_dcp(model, optimizer, checkpoint_dir, epoch):
    """Load checkpoint using DCP API."""
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    opt = get_optimizer_state_dict(model, optimizers=optimizer, options=StateDictOptions(full_state_dict=False))
    state_dict = {"model": get_model_state_dict(model, options=StateDictOptions(full_state_dict=False)),
                  "optimizer": opt,
                  "epoch": 0}
    dcp.load(state_dict, checkpoint_id=checkpoint_path)
    set_model_state_dict(model, state_dict["model"], options=StateDictOptions(full_state_dict=False))
    set_optimizer_state_dict(model, optimizers=optimizer, optim_state_dict=state_dict["optimizer"],
                             options=StateDictOptions(full_state_dict=False))
    return state_dict["epoch"]
```

保存流程很直接：每个 rank 使用 `dcp.save` 写入自己的分片。加载过程则没有那么直观：`dcp.load` 不会返回新的状态字典。你需要先在当前 rank 上已经初始化并完成分片的模型及其优化器上调用 `get_model_state_dict` 和 `get_optimizer_state_dict`，构建一个模板。将这个字典传给 `dcp.load`，DCP 就会根据检查点分片就地填充每个条目。模板告诉 DCP 预期的键、形状和分片布局；跳过这一步，也就是在各 rank 尚未构建模型并完成分片前就加载检查点，往往会导致形状不匹配或参数未初始化错误。最后的 `set_model_state_dict` 和 `set_optimizer_state_dict` 调用完成了 PyTorch 文档规定的加载流程；即便模型参数已经通过模板中的引用就地更新，这些调用对于优化器状态仍然尤其必要。整个过程无需汇集到 rank 0，也无需广播：每个 rank 只读取自己的分片。

### 手动保存分片检查点

如果需要更强的控制能力，可以手动处理分片状态字典。方法如下：

<!-- PDF page 226 -->

```python
def save_checkpoint_manual(model, optimizer, epoch, checkpoint_dir):
    """Manually save sharded checkpoint."""
    rank = torch.distributed.get_rank()
    # Get sharded state dict
    model_sd = model.state_dict()  # Already sharded
    # Get optimizer state dict (also sharded)
    optim_sd = optimizer.state_dict()
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    os.makedirs(checkpoint_path, exist_ok=True)
    # Each rank saves its shard
    model_path = os.path.join(checkpoint_path, f"model_rank_{rank}.pt")
    optim_path = os.path.join(checkpoint_path, f"optim_rank_{rank}.pt")
    torch.save(model_sd, model_path)
    torch.save(optim_sd, optim_path)
    # Save metadata on rank 0
    if rank == 0:
        metadata = {"epoch": epoch, "world_size": torch.distributed.get_world_size()}
        torch.save(metadata, os.path.join(checkpoint_path, "metadata.pt"))
        print(f"Checkpoint saved to {checkpoint_path}")

def load_checkpoint_manual(model, optimizer, checkpoint_dir, epoch):
    """Manually load sharded checkpoint."""
    rank = torch.distributed.get_rank()
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    # Each rank loads its shard
    model_path = os.path.join(checkpoint_path, f"model_rank_{rank}.pt")
    optim_path = os.path.join(checkpoint_path, f"optim_rank_{rank}.pt")
    model_sd = torch.load(model_path, map_location="cpu")
    optim_sd = torch.load(optim_path, map_location="cpu")
    model.load_state_dict(model_sd)
    optimizer.load_state_dict(optim_sd)
    if rank == 0:
        metadata = torch.load(os.path.join(checkpoint_path, "metadata.pt"))
        print(f"Checkpoint loaded from {checkpoint_path}, epoch {metadata['epoch']}")
    return epoch
```

手动方式提供了更强的控制能力，但需要谨慎处理分片状态字典。对于大多数使用场景，推荐使用 DCP API。

<!-- PDF page 227 -->

### 用于评估的完整状态字典

有时需要完整的（未分片的）状态字典，例如保存最终模型以供推理，或与他人共享。可以将所有分片汇集到 rank 0：

```python
def save_full_checkpoint(model, optimizer, epoch, checkpoint_path):
    """Save full (unsharded) checkpoint on rank 0."""
    rank = torch.distributed.get_rank()
    # Get full state dict (gathers all shards to rank 0)
    model_state_dict = get_model_state_dict(
        model=model,
        options=StateDictOptions(
            full_state_dict=True,  # Gather all shards
            cpu_offload=True,
        ),
    )
    optim_state_dict = get_optimizer_state_dict(
        model=model,
        optimizers=optimizer,
        options=StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
        ),
    )
    # Only rank 0 saves
    if rank == 0:
        checkpoint = {
            "model": model_state_dict,
            "optimizer": optim_state_dict,
            "epoch": epoch,
        }
        torch.save(checkpoint, checkpoint_path)
        print(f"Full checkpoint saved to {checkpoint_path}")
    torch.distributed.barrier()
```

这种方式将所有分片汇集到 rank 0，虽然占用更多内存，但会得到一个单独的检查点文件，可以在任意数量的 GPU 上加载。

<!-- PDF page 228 -->

## 预取：优化通信

解决检查点问题后，接下来要关注性能。FSDP 会引入通信开销：每次前向传播都需要通过 all-gather 重建参数，每次反向传播都需要对梯度执行 reduce-scatter。NVLink 等高速互连能够降低这种开销，却无法消除它。

隐藏这一延迟的方法之一是预取：在当前层仍在计算时，就开始获取下一层的参数。关键在于，现代 GPU 可以利用不同的硬件单元并发执行计算和通信（使用 CUDA 流进行计算，通过 NVLink/PCIe 传输）。如果计算耗时长于通信耗时，all-gather 就能在需要参数之前完成，不会带来延迟代价。

![图 4.7：不使用预取与使用预取的时间线对比](assets/original/page-228-image-01.png)

图 4.7：预取时间线：不使用预取与使用预取的对比。

图中文字：Without Prefetching＝不使用预取；With Prefetching＝使用预取；time＝时间；AG₀、AG₁、AG₂ 表示相应层的 all-gather；L₀、L₁、L₂ 表示相应层的计算。

图 4.7 展示了两者的差异。不使用预取时（上图），每一层都必须等待自己的 all-gather（AG）完成后才能计算，各操作依次执行。使用预取时（下图），在 L₀ 层计算的同时，L₁ 的 all-gather 会在另一个流上并行运行。到 L₀ 完成时，L₁ 的参数已经就绪。由于通信被计算所掩盖，总耗时也随之缩短。

### 前向预取

前向预取在处理当前层的同时，对后续层的参数执行 all-gather：

<!-- PDF page 229 -->

```python
def set_modules_to_forward_prefetch(model, num_to_forward_prefetch):
    """Set forward prefetching for transformer layers."""
    for i, layer in enumerate(model.layers):
        if i >= len(model.layers) - num_to_forward_prefetch:
            break
        layers_to_prefetch = [
            model.layers[i + j] for j in range(1, num_to_forward_prefetch + 1)
        ]
        layer.set_modules_to_forward_prefetch(layers_to_prefetch)
```

这会让每一层预取后续 `num_to_forward_prefetch` 层的参数。在第 `i` 层计算时，就已经在对第 `i+1`、`i+2` 等层的参数执行 all-gather。

### 反向预取

反向预取与前向预取类似，只是用于反向传播。它预取梯度计算所需的参数：

```python
def set_modules_to_backward_prefetch(model, num_to_backward_prefetch):
    """Set backward prefetching for transformer layers."""
    for i, layer in enumerate(model.layers):
        if i < num_to_backward_prefetch:
            continue
        layers_to_prefetch = [
            model.layers[i - j] for j in range(1, num_to_backward_prefetch + 1)
        ]
        layer.set_modules_to_backward_prefetch(layers_to_prefetch)
```

这样就能在计算当前层梯度的同时，预取前面各层的参数。

### 何时使用预取

当模型层数较多（10 层以上），而且每层的计算量足以掩盖通信延迟时，预取效果最好。如果层很小，或者互连已经很快（如 NVLink、高带宽 InfiniBand），收益就会减小，甚至可能因为额外的调度逻辑而增加开销。

实际建议是：先不启用预取，对训练循环进行性能分析；如果发现通信是瓶颈，再尝试设置 `num_to_forward_prefetch=2` 和 `num_to_backward_prefetch=2` 来启用预取，然后根据性能分析器提供的信息继续调整。

## 激活检查点与卸载

激活检查点几乎总是与 FSDP 配合使用。它不在前向传播时存储所有激活，而是在反向传播时重新计算这些激活。这可以将激活的显存占用降低 50%–80%，对于已经受到显存限制的场景至关重要。

<!-- PDF page 230 -->

### 为什么激活检查点对 FSDP 很重要

使用 FSDP 时，参数、梯度和优化器状态已经进行了分片。不过，激活仍可能成为显存瓶颈，尤其是在批大小较大或序列较长时。激活检查点用计算换取内存：在反向传播时重新计算激活，而不是保存它们。

激活的内存占用随模型架构和批大小而变化。对于 Transformer，可以用下面的公式粗略估算：

$$
\text{激活内存占用} \approx L \times B \times S \times H \times \text{每个元素的字节数} \times k
$$

其中，`L` 为层数，`B` 为批大小，`S` 为序列长度，`H` 为隐藏维度，`k` 是一个系数（通常为 10–20），用于计入注意力和 MLP 块中的中间张量。这不是精确公式：实际内存占用取决于是否显式存储注意力分数、MLP 扩展比例、框架开销等实现细节，但它能给出正确的数量级。对于一个采用 fp16 的 7B 模型（`L=32`、`H=4096`），若序列长度为 2048、批大小为 8，则：

$$
32 \times 8 \times 2048 \times 4096 \times 2 \times 12 \approx 52\ \text{GB}
$$

启用激活检查点后，只需保存每个应用了检查点的块的输入，而不必保存全部中间张量，因此可将内存占用降低 50%–80%。代价是在反向传播时重新计算激活（前向传播大约慢 30%，而反向传播耗时相近，因为无论如何都要计算梯度）。

> 译注（原书疑点）：上句括号中的性能描述按原文保留。原文一方面说重计算发生在反向传播阶段，另一方面却将约 30% 的减速归于前向传播，并称反向传播耗时相近；这一表述需要进一步核实，不能直接作为性能保证。

### 使用激活检查点

最简单的方法是对整个模型应用检查点：

```python
from torch.utils.checkpoint import checkpoint
# After applying FSDP
fully_shard(model, mesh=mesh)
# Wrap forward pass with checkpointing
def forward_with_checkpoint(x):
    return checkpoint(model, x)
```

也可以更有选择地使用检查点。对于 Transformer，通常针对单独的层应用检查点：

<!-- PDF page 231 -->

```python
class TransformerBlockWithCheckpoint(nn.Module):
    def __init__(self, args: ModelArgs, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.attention_norm = nn.LayerNorm(args.dim)
        self.attention = Attention(args)
        self.ffn_norm = nn.LayerNorm(args.dim)
        self.feed_forward = FeedForward(
            args.dim, hidden_dim=4 * args.dim, dropout_p=args.dropout_p
        )

    def forward(self, x):
        if self.use_checkpoint:
            # Checkpoint the entire block
            return checkpoint(self._forward_impl, x)
        else:
            return self._forward_impl(x)

    def _forward_impl(self, x):
        h = x + self.attention(self.attention_norm(x))
        out = h + self.feed_forward(self.ffn_norm(h))
        return out
```

然后，为部分层启用检查点：

```python
# Checkpoint every other layer to balance memory and speed
for i, layer in enumerate(model.layers):
    layer.use_checkpoint = (i % 2 == 0)
```

### CPU 卸载

CPU 卸载将参数、梯度和优化器状态移到 CPU 内存中，以训练速度下降为代价释放 GPU 显存。FSDP2 API 支持这一功能：

```python
from torch.distributed.fsdp import CPUOffloadPolicy
fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
```

<!-- PDF page 232 -->

每次执行 all-gather 之前，都会将分片参数复制到 GPU；梯度和优化器更新步骤则在 CPU 端处理。这会带来显著开销，但对非常大的模型而言，可能是必要的。实际减速程度取决于 PCIe 代际（3.0、4.0 或 5.0）、CPU 内存带宽、NUMA 拓扑以及优化器状态的大小。根据经验，减速 20%–50% 很常见，但具体情况会有所不同。如果 CPU 内存也已耗尽，可以使用 DeepSpeed ZeRO-Infinity 提供的 NVMe 卸载功能（第 5 章），FSDP2 本身并不原生提供这一功能。

> 译注（原书措辞）：本段原文称“gradients and the optimizer step run on the CPU”，未区分梯度的计算与卸载后的处理；不宜据此将整段反向传播理解为在 CPU 上执行。

### 何时使用卸载

CPU 卸载应放在优化流程的较后阶段。如果已经启用完全分片和激活检查点，尽可能减小了批大小和序列长度，却仍然遇到内存不足（OOM），那么使用卸载就有意义了。对大多数模型而言，完全分片加上激活检查点已经足够，无须使用卸载。

## 性能优化

让 FSDP 正常运行后，接下来就需要优化性能。主要瓶颈是通信（all-gather/reduce-scatter）和激活内存。下面介绍如何进行性能分析和优化。

### 分析 FSDP 训练性能

使用 PyTorch 的性能分析器了解时间花在了哪里。完整的可运行示例位于 `code/fsdp2_profile.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_profile.py
```

核心做法是用 `profile()` 包裹训练循环，并用 `record_function()` 标记不同阶段：

<!-- PDF page 233 -->

```python
from torch.profiler import profile, record_function, ProfilerActivity
rank = dist.get_rank()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    for i in range(num_iterations):
        with record_function("forward"):
            output = model(data)
            loss = criterion(output, target)
        with record_function("backward"):
            loss.backward()
        with record_function("optimizer"):
            optimizer.step()
            optimizer.zero_grad()
if rank == 0:
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
    prof.export_chrome_trace(f"fsdp_trace_rank{rank}.json")
```

只有 rank 0 会打印结果并导出跟踪记录。由于 FSDP 在所有 rank 上同步执行相同操作，各个 rank 的耗时模式几乎一致，因此通常只需检查一个 rank 的跟踪记录。如果怀疑存在负载不均衡或落后进程，可以去掉 `if rank == 0` 条件，导出所有 rank 的跟踪记录并进行比较。

跟踪文件 `fsdp_trace_rank0.json` 采用 Chrome trace 格式。有关如何打开和解读这些跟踪记录，请参阅第 3 章。简要步骤是：在 Chrome 中打开 `chrome://tracing`，点击“Load”，然后选择 `.json` 文件。在时间线上查找 all-gather 和 reduce-scatter 操作；理想情况下，它们应与计算重叠。如果发现它们阻塞了执行，预取可能会有所帮助。还应检查峰值内存占用（通过 `profile_memory=True` 启用），看看激活是否消耗了超出预期的内存。

### 优化通信

如果性能分析器显示通信是瓶颈，可以尝试几种方法。前面介绍过的预取可以让通信与计算重叠。如果还有内存余量，设置 `reshard_after_forward=False` 可以避免反向传播中的 all-gather：前向传播后，参数保持未分片状态，因此反向传播时无须再次获取它们：

```python
fully_shard(model, mesh=mesh, reshard_after_forward=False)
```

这是以内存换速度。只有在性能分析确认存在内存余量时才应使用。

硬件同样重要。节点内使用 NVLink、节点间使用 InfiniBand，会产生很大影响。请检查 NCCL 是否确实在使用它们：

```bash
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
```

调试输出会显示 NCCL 检测到了哪些互连。

<!-- PDF page 234 -->

### 优化激活内存

如果激活内存是瓶颈，最简单的办法是减小批大小或序列长度：输入越小，需要存储的激活就越少。但如果为了收敛而需要较大的有效批大小，梯度累积可以在不承担相应内存开销的情况下实现这一目标：

```python
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = criterion(model(data), target) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

这样得到的有效批大小为 `batch_size * accumulation_steps`，内存占用却只相当于一个大小为 `batch_size` 的批次。也可以尝试选择性检查点：只对部分层而非所有层使用检查点，通过实验找到内存占用与重计算开销之间的合适平衡。

### 内存分析

要了解内存用在了哪里，可以在代码的不同位置插入一些打印语句：

```python
def print_memory_usage(step_name):
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"{step_name}: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB")
print_memory_usage("Before model")
print_memory_usage("After FSDP")
print_memory_usage("After forward")
print_memory_usage("After backward")
```

这些语句会显示每个阶段使用了多少内存。如果“After forward”（前向传播后）的数值远高于“After FSDP”（应用 FSDP 后），问题就出在激活上。如果“After backward”（反向传播后）的数值仍然很高，可能是梯度或优化器状态导致的。要进一步查看明细，`nvidia-smi` 可以显示 GPU 总显存占用，而 PyTorch 的 `torch.cuda.memory_summary()` 可以提供完整的分配报告。

## 多节点 FSDP 训练

多节点 FSDP 的工作方式与多节点 DDP 相同：需要初始化进程组，并正确配置网络。主要区别在于检查点：使用 FSDP2 时，

<!-- PDF page 235 -->

分片状态字典的处理很直接：每个 rank 写入自己的分片，加载这些分片时也无须执行 all-gather。

### 设置多节点 FSDP

设置过程与多节点 DDP 类似。在每个节点上，需要：

1. 设置用于初始化进程组的环境变量。
2. 使用 `torchrun` 启动训练。
3. 确保节点间网络连通。

在主节点（节点 0）上：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
```

在工作节点（节点 1）上：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
```

将 `<master_ip>` 替换为主节点的实际 IP 地址。可以使用以下命令查找该地址：

```bash
hostname -I
```

### 多节点网络配置

对于多节点 FSDP，网络带宽和延迟至关重要。FSDP 的通信量比 DDP 更大（涉及 all-gather 和 reduce-scatter），因此高速互连也就更加重要。

相比以太网，更推荐 InfiniBand，原因如下：

- 带宽更高：每条链路为 200–400 Gb/s，而以太网为 10–100 Gb/s。
- 延迟更低：亚微秒级，而以太网为微秒级。
- 支持 RDMA：可直接进行 GPU 到 GPU 的内存访问。

确保 NCCL 正在使用 InfiniBand：

```bash
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
```

检查 NCCL 日志，确认其正在使用 InfiniBand。应当能看到类似以下内容的消息：

```text
NCCL INFO NET/IB: Using [device] for node [rank]
```

<!-- PDF page 236 -->

### 多节点检查点

使用 FSDP2 时，即便在多节点环境下，保存检查点也很直接。每个 rank 保存自己的分片，因此需要所有节点都能访问的共享存储。

**方案 1：共享文件系统（NFS、Lustre 等）**

如果所有节点都挂载了同一个文件系统，每个 rank 就可以直接写入：

```python
checkpoint_dir = "/shared/checkpoints"
# 已在所有节点上挂载
save_checkpoint_dcp(model, optimizer, epoch, checkpoint_dir)
```

**方案 2：并行写入本地存储**

每个节点先写入本地，之后再进行同步：

```python
# 每个节点写入本地存储
local_checkpoint_dir = f"/local/checkpoints/node_{node_rank}"
save_checkpoint_dcp(model, optimizer, epoch, local_checkpoint_dir)
```

随后在训练结束后同步到共享存储（或者使用分布式文件系统）。

**方案 3：对象存储（S3 等）**

使用 `s3fs` 之类的库直接写入 S3：

```python
import s3fs
fs = s3fs.S3FileSystem()
checkpoint_path = f"s3://bucket/checkpoints/epoch_{epoch}"
# 使用带 S3 后端的 DCP 保存
```

分片方式在这里很有帮助，因为每个 rank 只写入自己的分片，文件更小，所需带宽也更少。

### 集成 SLURM

大多数高性能计算（HPC）集群使用 SLURM 进行作业调度。下面是一个多节点 FSDP 的最小示例：

<!-- PDF page 237 -->

```bash
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# 获取节点列表
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
```

也可以直接将 `torchrun` 与 SLURM 配合使用：

```bash
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
```

第 8 章将详细介绍 SLURM。

### 扩展时的注意事项

扩展到更多节点时，通信开销也会增大。应确保模型足够大，使计算仍占主导地位，否则付费使用的 GPU 就会把大部分时间花在等待网络上。

检查点处理也会变得更加复杂。节点很多时，会产生大量分片文件。能够良好处理小文件的分布式文件系统或对象存储（例如 Lustre 或 S3）可以提供帮助。此外，硬件越多，故障也越多：应频繁保存检查点，并在集群支持的情况下考虑弹性训练。

网络拓扑同样重要。位于同一网段、通过 InfiniBand 连接的节点，其性能会优于分散在不同机架上、通过较慢链路连接的节点。

<!-- PDF page 238 -->

## 调试 FSDP 问题

FSDP 增加了复杂性，出错时的错误消息也并不总是有帮助。下面介绍常见问题的处理方法。

### 内存不足（OOM）

初次设置 FSDP 时，OOM 错误很常见。一个快速的基本检查是确认参数是否真的进行了分片。在 FSDP2 中，参数是 DTensor，`param.shape` 表示全局形状，因此应查看本地张量来了解自己的分片：

```python
for name, param in model.named_parameters():
    local = param.to_local() if hasattr(param, "to_local") else param
    print(f"{name}: local_shape={local.shape}, device={param.device}")
```

如果参数看起来没有问题，却仍然 OOM，那么很可能是激活导致的。使用前面介绍的内存分析方法进行确认，然后减小批大小、缩短序列长度，或者启用激活检查点。还应留意内存泄漏：如果忘记分离或删除张量，它们可能会在迭代之间不断累积。

### 挂起或死锁

进程失去同步时，FSDP 就会挂起。最常见的原因是只有部分 rank 执行了某些条件逻辑：

```python
# 错误：只有 rank 0 执行这段会触发集合通信的代码
if rank == 0:
    model.some_operation()
# 正确：所有 rank 执行相同的代码
model.some_operation()
```

其他原因包括数据不均衡（某个 rank 比其他 rank 更早用完批次）、部分 rank 加载检查点失败，或 NCCL 问题。遇到 NCCL 问题时，可通过 `export NCCL_DEBUG=INFO` 启用调试日志，并在输出中查找错误。

### 训练缓慢

如果训练速度低于预期，应先进行性能分析，凭空猜测只会浪费时间。检查通信是否与计算重叠；如果没有，就尝试预取。在多节点环境下，确认正在使用 InfiniBand（`NCCL_DEBUG=INFO` 会显示相关信息）。激活检查点会增加约 30% 的

<!-- PDF page 239 -->

开销，因此应确保节省的内存值得付出这部分代价。如果硬件支持混合精度，还应确认确实已经启用它。

### 结果不正确

结果不正确通常源于几个方面。首先，检查所有 rank 是否使用了相同的随机种子：

```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

其次，确认 `DistributedSampler` 设置正确，而且每个 epoch 都调用了 `sampler.set_epoch(epoch)`；忘记调用会使所有 epoch 使用同样的打乱顺序。第三，打印各个 rank 的梯度范数，检查梯度是否进行了同步。如果其他方法都无效，可以先在单个 GPU 上运行相同的模型建立基线，然后扩大规模并比较结果。

### 调试工具

有几种工具可以帮助调试 FSDP。对于 NCCL 问题，`export NCCL_DEBUG=INFO`（或者使用 `NCCL_DEBUG_SUBSYS=ALL` 获取更多细节）可以显示通信层正在发生什么。前面介绍过的 PyTorch 性能分析器可以揭示通信模式和瓶颈。对于内存问题，`torch.cuda.memory_summary()` 可以提供详细明细。而对于分布式运行特有的问题，`torch.distributed.set_debug_level(torch.distributed.DebugLevel.DETAIL)` 可以启用分布式运行时的详细日志。

## 比较 FSDP2、ZeRO 与 DDP

如何在 DDP、ZeRO（DeepSpeed）和 FSDP2 之间选择，取决于模型大小以及对生态系统的偏好。

DDP 是最简单的选择。每个 GPU 都保存模型、梯度和优化器状态的完整副本。通信仅用于梯度同步（AllReduce），而这一操作已经得到了良好的优化。如果模型可以放入单个 GPU，就使用 DDP；在采用混合精度的现代 GPU 上，这涵盖了大多数参数量不超过约 70 亿的模型。

DeepSpeed 的 ZeRO 采用分阶段分片：ZeRO-1 对优化器状态分片，ZeRO-2 进一步对梯度分片，ZeRO-3 则对包括参数在内的所有内容分片。它经过了生产环境验证，并能与 DeepSpeed 的其他功能集成，例如 ZeRO-Offload（CPU）和 ZeRO-Infinity（NVMe）。代价是需要增加 DeepSpeed 这一依赖，并学习其 API。

<!-- PDF page 240 -->

FSDP2 是 PyTorch 原生方案，与 ZeRO-3 一样执行完全分片。按参数处理的设计更简单（约 3,000 行代码，而 FSDP1 约为 14,000 行），能够很好地集成 `torch.compile`，而且无须外部依赖。它比 ZeRO 更新，因此经过实战检验的示例较少，但它代表了 PyTorch 的发展方向。

### 内存与性能

举一个具体例子：一个使用 Adam 优化器、拥有 70 亿参数的模型，在 DDP 下每个 GPU 需要约 84 GB 内存（参数、梯度和优化器状态全部复制）。如果在 8 个 GPU 上使用 FSDP2 或 ZeRO-3，每个 GPU 的需求会降至约 10.5 GB，因为所有内容都被分成了 8 份。

在性能方面，只要模型放得下，DDP 就是最快的，因为通信更少。对于放不下的模型，FSDP2 和 ZeRO-3 的性能相近：二者都会执行 all-gather 和 reduce-scatter，差异归根结底来自实现细节和网络拓扑，而非基本设计。应根据生态系统的适配程度进行选择，而不是根据性能。

### 何时选择哪种方案

如果模型能够放入单个 GPU，就使用 DDP，它更简单，也更快。如果放不下，先尝试优化（混合精度、激活检查点和梯度累积）。仍然 OOM？那就切换到 FSDP2；由于 API 相似，迁移过程很直接。如果需要 ZeRO-Offload 或 ZeRO-Infinity 等 DeepSpeed 专有功能，或者已经在使用 DeepSpeed 生态系统，则使用 ZeRO。

## 实用建议

实际使用 FSDP 的一些经验值得特别强调。

使用 FSDP2 保存检查点时，分片状态字典与训练时的表示方式一致，每个 rank 只保存自己的分片。前面介绍的 DCP API 可以高效地处理这一过程。除非推理时明确需要完整检查点，否则应避免将所有分片收集到 rank 0；这种收集操作很慢，而且大模型可能因此发生 OOM。

共享参数需要谨慎处理。如果同一个张量出现在模型的多个位置（例如权重绑定的嵌入），这些使用位置必须位于同一个 FSDP 组内。FSDP 的参数替换机制无法保留跨组的共享关系，因此应调整模型结构，将共享参数保留在同一个模块层级结构中，或者完全避免共享。

内存分析经常会揭示出人意料的问题，瓶颈并不总是在预想的位置。可以用 `torch.profiler` 或 `nvidia-smi` 进行调查。常见原因包括激活（通过检查点解决）、在迭代之间不断累积的临时张量（将其分离或显式删除），以及在内存受限系统上设置了 `pin_memory=True` 的 DataLoader。

<!-- PDF page 241 -->

最后，记住 `reshard_after_forward` 默认为 `True`：它通过在前向传播后重新分片来节省内存，但会要求在反向传播中额外执行一次 all-gather。如果还有内存余量，而且通信是瓶颈，可以尝试将其设为 `False`，让参数在前向传播与反向传播之间保持未分片状态。

### 初始化最佳实践

对于非常大的模型，先在 `meta` 设备上创建模型，应用 FSDP，再移到实际设备上并初始化：

```python
with torch.device("meta"):
    model = Transformer(args)
fully_shard(model, mesh=mesh)
model.to_empty(device=device)
model.reset_parameters()
```

这样可以避免在任何时刻都将完整模型物化到单个设备上。确保所有 rank 使用相同的随机种子，以便参数的初始化结果一致。

### 数据加载与梯度裁剪

使用 `DistributedSampler`，并在每个 epoch 调用 `sampler.set_epoch(epoch)`；忘记调用会使所有 epoch 使用相同的打乱顺序。梯度裁剪可以与 FSDP 配合使用，只需像平常一样调用 `torch.nn.utils.clip_grad_norm_`，FSDP 就会自动处理取消分片和重新分片。

### 混合精度

对于参数而言，BF16 通常优于 FP16，因为它的动态范围更大，溢出风险更低。为保证数值稳定性，应将梯度归约保持为 FP32（`reduce_dtype=torch.float32`）。先在不使用混合精度的情况下让 FSDP 正常运行，再加入混合精度。

### 渐进式优化

从简单方案开始：使用 FSDP2 加混合精度。如果遇到 OOM，就加入激活检查点。仍然 OOM？减小批大小或缩短序列长度。CPU 卸载是最后的手段：它确实有效，但减速十分明显。不要过早优化，先让系统运行起来。

<!-- PDF page 242 -->

## 高级主题

### 混合分片（HSDP）

在非常大的规模下，可以在节点内分片、在节点间复制。这能减少节点间通信，而节点间通信通常比节点内通信慢（InfiniBand 相对于 NVLink）。可以使用二维网格：

```python
mesh = init_device_mesh("cuda", (4, 8))  # 4 个节点，每个节点 8 个 GPU
fully_shard(model, mesh=mesh)  # 二维网格：沿第 0 维复制，沿第 1 维分片（HSDP）
```

这样会将参数分片到每个节点内的 8 个 GPU 上，同时在 4 个节点之间复制这些参数。其取舍是：内存占用更大（复制 4 份），但跨节点通信量更少。

### 编译器集成

FSDP2 能够很好地与 `torch.compile` 配合使用：先应用 FSDP，再编译：

```python
fully_shard(model, mesh=mesh)
model = torch.compile(model)
```

按参数处理的设计在这里很有帮助。编译器能看到各个独立参数，而不是一个展平的缓冲区，因此可以更有效地优化 all-gather 和 reduce-scatter 模式。

### 其他集成

FSDP2 可以自然地与梯度累积和学习率调度配合使用，无须特殊处理。对于混合精度，应使用 `MixedPrecisionPolicy`，而不是标准的 AMP 上下文管理器。此外，还可以使用自定义通信钩子进行细粒度控制，不过大多数用户都不需要它们。

### 面向 TPU/XLA、通过 SPMD 实现的 FSDP

本章主要介绍了在 CUDA 设备上使用 FSDP2 进行 GPU 训练。不过，PyTorch 也为 TPU/XLA 设备提供了通过 SPMD 实现的 FSDP。它采用不同的方法，基于 GSPMD（Generalized Single-Program Multiple-Data，广义单程序多数据）实现自动并行化。

它与 GPU FSDP2 的主要区别如下：

- 使用 SPMD 模式：XLA 编译器根据分片标注自动划分计算，而不是显式执行 all-gather/reduce-scatter 操作。

<!-- PDF page 243 -->

- 基于网格的分片：使用 PyTorch/XLA 的 `Mesh` 抽象，并为维度命名，例如 `('fsdp', 'model')`。
- 由编译器驱动：XLA 编译器负责通信优化，与 JAX 的 `pmap` 工作方式类似。

完整示例位于 `code/fsdp_spmd_tpu.py`。请注意，这需要 TPU 硬件，无法在 GPU 上运行：

```bash
# 在 TPU 虚拟机上：
python code/fsdp_spmd_tpu.py
```

核心模式如下：

```python
import torch_xla.runtime as xr
import torch_xla.distributed.spmd as xs
from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
    SpmdFullyShardedDataParallel as FSDPv2
)
xr.use_spmd()  # 启用 SPMD 模式
# 创建带有 'fsdp' 轴的网格
num_devices = xr.global_runtime_device_count()
mesh = xs.Mesh(np.array(range(num_devices)), (num_devices, 1), ('fsdp', 'model'))
# 对输入进行分片并包装模型
x = xs.mark_sharding(x, mesh, ('fsdp', None))
model = FSDPv2(model, mesh)
```

在 TPU 设备上训练，或者希望采用由编译器优化的通信模式时，可以使用通过 SPMD 实现的 FSDP。XLA 编译器会自动处理通信优化，与 JAX 的 `pmap` 类似。对于 GPU 训练，应使用本章介绍的 `fully_shard()` API；它能让你显式控制通信模式，而且不需要 XLA。

更多详情，请参阅 PyTorch/XLA SPMD 文档。[5]

<!-- PDF page 244 -->

## 小结

FSDP2 是 PyTorch 为单张 GPU 无法容纳的模型训练提供的方案。它将参数、梯度和优化器状态分片到多张 GPU，使你能训练比单张 GPU 容量大 8 倍、16 倍乃至更大的模型。

值得退一步理解 FSDP 改变了什么，以及没有改变什么。FSDP 将内存上限从单 GPU 约束转变为整个集群的约束。一个需要 160 GB 内存（参数、梯度和优化器状态）的模型，可以在 8 张各有 24 GB 显存的 GPU 上运行，因为每张 GPU 只持有总量的 1/8。这是根本性的转变：限制不再是你能买到的最大 GPU，而是能连接多少张 GPU。

不过，FSDP 的核心仍然是数据并行。每张 GPU 处理不同的数据 batch，模型计算本身并不在设备间拆分。所有 GPU 执行相同操作，只是针对不同分片，并在需要时通过 all-gather 汇集。这与模型并行（张量并行、流水线并行）不同，后者由不同 GPU 同时计算模型的不同部分。FSDP 扩展的是内存，而非单个样本的计算。要扩展计算，仍需像 DDP 一样，在更多 GPU 上使用更大的 batch size。

选择并行策略时，这种架构差别很重要。单独使用 FSDP 就能走得很远，例如在大型集群上训练数千亿参数模型。但对于最大的模型（万亿以上参数），或需要降低单样本延迟时，应将 FSDP 与张量并行或流水线并行结合。后续章节会介绍这些组合。

实用建议很简单：DDP 能满足需求，就使用 DDP，因为它更快、更简单。模型超出单 GPU 容量时，先尝试混合精度、激活检查点、梯度累积等优化。如果仍然 OOM，再切换到 FSDP2。从完全分片和 DCP 检查点 API 开始，通过性能分析寻找瓶颈；扩展到多节点前，先在 2–4 张 GPU 上测试。不要盲目优化，让 profiler 指引你。

本章代码示例完整且可运行。可以在自己的硬件上尝试，观察分片如何工作：每个 rank 只持有模型中属于自己的部分，all-gather/reduce-scatter 自动发生。

FSDP2 能很好地处理大多数大模型训练场景。但如果完全分片仍然不够呢？如果需要 CPU 或 NVMe 卸载以进一步突破内存限制，或需要针对多节点训练优化的通信模式呢？这时就轮到 DeepSpeed ZeRO。下一章将介绍 ZeRO-Offload、ZeRO-Infinity 和 ZeRO++，这些功能超出了 FSDP2 当前提供的范围。

<!-- PDF page 245 -->

我们还会讨论何时应选择 DeepSpeed，而不是 PyTorch 原生方案。

## 代码摘要

- `torch.distributed.fsdp.fully_shard(module, mesh=..., mp_policy=...)`：使用逐参数分片（DTensor）就地分片模块。
- `torch.distributed.fsdp.MixedPrecisionPolicy`：FSDP2 混合精度配置。
- `torch.distributed.device_mesh.init_device_mesh("cuda", (world_size,))`：为分片创建设备网格。
- `torch.distributed.checkpoint`：用于保存／加载分片 state dict 的 Distributed Checkpoint（DCP）API。
- `torch.distributed.fsdp.FullyShardedDataParallel(module, ...)`：使用 FlatParameter 进行分片的包装类。
- `torch.distributed.fsdp.wrap()`：使用 FSDP1 包装子模块。
- `torch.distributed.fsdp.MixedPrecision`：FSDP1 混合精度配置。
- `torch.distributed.fsdp.set_state_dict_type()`：为检查点配置 state dict 类型。
- `torch.distributed.fsdp.StateDictConfig / OptimStateDictConfig`：state dict 配置。

## 有用链接

### PyTorch FSDP 文档

- PyTorch FSDP 文档：<https://pytorch.org/docs/stable/fsdp.html>
- PyTorch FSDP 教程：<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
- Per-Parameter-Sharding FSDP RFC：<https://github.com/pytorch/pytorch/issues/114299>
- TorchTitan FSDP 指南：<https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md>
- PyTorch XLA SPMD：<https://docs.pytorch.org/xla/master/spmd.html>

<!-- PDF page 246 -->

### 教程与指南

- UvA Deep Learning - Data Parallel FSDP（JAX）：<https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/scaling/JAX/data_parallel_fsdp.html>
- Hugging Face - FSDP and DeepSpeed：<https://huggingface.co/docs/accelerate/concept_guides/fsdp_and_deepspeed>
- Hugging Face - FSDP1 vs FSDP2：<https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2>
- Introduction to Parallelism：<https://ggrigorev.me/posts/introduction-to-parallelism/>

### 研究

- PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel（2023）：<https://arxiv.org/abs/2304.11277>
- Distributed Training Optimization（2024）：<https://arxiv.org/abs/2411.00284>

### 项目

- Wan2.2（使用 FSDP + DeepSpeed Ulysses 进行多 GPU 推理）：<https://github.com/Wan-Video/Wan2.2>

## 注释与参考资料

1. <https://github.com/Wan-Video/Wan2.2>
2. Rajbhandari 等，"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"，SC 2020。<https://arxiv.org/abs/1910.02054>
3. <https://github.com/pytorch/pytorch/issues/114299>
4. T5（Text-to-Text Transfer Transformer）是 Google 的编码器—解码器模型，将 NLP 任务统一表述为文本到文本任务。FLAN-T5 是经过指令微调的 T5 模型系列，例如 flan-t5-small、flan-t5-xl、flan-t5-xxl，可用于摘要和问答等任务。
5. <https://docs.pytorch.org/xla/master/spmd.html>

<!-- PDF page 247 -->

## 练习

### 实现手动参数分片

实现 FSDP 参数分片的简化版本，理解它如何支持训练超过 GPU 显存容量的模型。

要求：

- 函数签名：

```python
def shard_parameters(model: nn.Module, world_size: int, rank: int) -> dict:
    """在rank之间分片模型参数，仅保留本地分片。"""
    pass

def gather_parameters(sharded_params: dict, world_size: int) -> dict:
    """收集全部参数分片，重建完整参数。"""
    pass
```

- 将所有参数展平为一个张量。
- 将展平张量分成 `world_size` 个相等分片。
- 每个 rank 仅保留自己的分片，即总参数量的 `1/world_size`。
- 实现 gather，为前向传播重建完整参数。

测试你的实现，代码跨原 PDF 第 247–248 页：

<!-- PDF page 248 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist
model = nn.Sequential(
    nn.Linear(1000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 100)
)
# 分片参数
sharded = shard_parameters(model, world_size=4, rank=dist.get_rank())
print(f"Rank {dist.get_rank()}: sharded size = {sharded['shard'].numel()} elements")
# 为前向传播汇集参数
full_params = gather_parameters(sharded, world_size=4)
print(f"Full params size: {sum(p.numel() for p in full_params.values())} elements")
```

### 比较 FSDP 分片策略

编写基准测试，比较不同 FSDP 分片策略在内存与性能之间的取舍。

要求：

- 测试三种分片策略：FULL_SHARD，分片参数、梯度和优化器状态；SHARD_GRAD_OP，只分片梯度和优化器状态；NO_SHARD，不分片，类似 DDP。
- 分别测量 GPU 显存峰值、训练吞吐量（样本／秒）和通信量。
- 使用在 NO_SHARD 模式下无法装入单张 GPU 显存的模型。
- 生成比较表和图表。

测试你的实现，代码跨原 PDF 第 248–249 页：

<!-- PDF page 249 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
strategies = [
    ShardingStrategy.FULL_SHARD,
    ShardingStrategy.SHARD_GRAD_OP,
    ShardingStrategy.NO_SHARD,
]
results = {}
for strategy in strategies:
    model = create_large_model()  # 例如7B参数模型
    fsdp_model = FSDP(model, sharding_strategy=strategy)
    memory, throughput = benchmark_training(fsdp_model, num_steps=100)
    results[strategy.name] = {"memory_gb": memory, "throughput": throughput}
# 打印比较表
print("Strategy | Memory (GB) | Throughput (samples/s)")
for name, metrics in results.items():
    print(f"{name:15} | {metrics['memory_gb']:10.1f} | {metrics['throughput']:10.1f}")
```

### 实现自定义 FSDP 包装策略

创建自定义 auto-wrap policy，分别包装各个 Transformer 层，以获得最佳内存效率。

要求：

- 类签名（原书此处展示的是函数签名）：

```python
def transformer_auto_wrap_policy(
    module: nn.Module,
    recurse: bool,
    nonwrapped_numel: int,
    min_num_params: int = 1e6
) -> bool:
    """Transformer模型的自定义包装策略。"""
    pass
```

- 将每个 Transformer block（attention + FFN）包装为一个 FSDP 单元。
- 不单独包装 embedding 层，它们应位于根 FSDP 中。
- 不包装最终输出投影。
- 允许配置最小参数量阈值。

测试你的实现，代码跨原 PDF 第 249–250 页：

<!-- PDF page 250 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import _module_wrap_policy
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
fsdp_model = FSDP(
    model,
    auto_wrap_policy=functools.partial(
        transformer_auto_wrap_policy,
        min_num_params=1e6
    )
)
# 验证包装
def count_fsdp_units(module, depth=0):
    count = 1 if isinstance(module, FSDP) else 0
    for child in module.children():
        count += count_fsdp_units(child, depth + 1)
    return count
print(f"Number of FSDP units: {count_fsdp_units(fsdp_model)}")
```

### 使用 FSDP 实现混合精度

配置 FSDP，并对不同混合精度策略进行基准测试。

要求：

- 测试三种精度配置：全 FP32（基线）；BF16 计算配合 FP32 参数；BF16 计算配合 BF16 参数和梯度。
- 测量相对于 FP32 的内存节省、训练 loss 收敛情况和吞吐量提升。
- 如适用，为 FP16 处理梯度缩放。

测试你的实现，代码跨原 PDF 第 250–251 页：

<!-- PDF page 251 -->

```python
from torch.distributed.fsdp import MixedPrecision
import torch
# 定义精度策略
fp32_policy = MixedPrecision()
bf16_compute_policy = MixedPrecision(
    param_dtype=torch.float32,
    reduce_dtype=torch.float32,
    buffer_dtype=torch.float32,
)
bf16_full_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)
policies = {
    "FP32": fp32_policy,
    "BF16 Compute": bf16_compute_policy,
    "BF16 Full": bf16_full_policy,
}
for name, policy in policies.items():
    model = FSDP(create_model(), mixed_precision=policy)
    memory, loss, throughput = train_and_measure(model, num_steps=100)
    print(f"{name}: Memory={memory:.1f}GB, Loss={loss:.4f}, Throughput={throughput:.1f}")
```

> 译注：原书名为 `bf16_compute_policy` 的配置，其三个 dtype 实际均设置为 `torch.float32`，与“BF16 Compute”名称和练习要求不一致。本译文保留原代码，不擅自替换配置。

### 实现 FSDP 检查点

为 FSDP 模型创建稳健的检查点系统，并支持重新分片。

要求：

- 保存能够以不同 world size 加载的检查点。
- 同时支持完整 state dict 和分片 state dict 格式。
- 实现检查点验证，确认保存与加载的内容相同。
- 处理优化器状态的保存与加载。
- 支持从检查点恢复训练。

测试你的实现，代码跨原 PDF 第 251–252 页：

<!-- PDF page 252 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

class FSDPCheckpointer:
    def __init__(self, model: FSDP, optimizer, checkpoint_dir: str):
        self.model = model
        self.optimizer = optimizer
        self.checkpoint_dir = checkpoint_dir

    def save(self, step: int, full_state: bool = True):
        """保存检查点。"""
        pass

    def load(self, step: int) -> dict:
        """加载检查点并返回元数据。"""
        pass

    def validate(self, step: int) -> bool:
        """验证检查点完整性。"""
        pass

# 测试保存和加载
checkpointer = FSDPCheckpointer(fsdp_model, optimizer, "./checkpoints")
# 训练若干步
train_steps(fsdp_model, optimizer, num_steps=10)
# 保存检查点
checkpointer.save(step=10)
# 验证
assert checkpointer.validate(step=10), "Checkpoint validation failed!"
# 加载并恢复
metadata = checkpointer.load(step=10)
print(f"Resumed from step {metadata['step']}")
```

## 预期学习成果

完成这些练习后，你应该能够：

- 理解 FSDP 如何在 GPU 之间分片参数。
- 比较并为自己的工作负载选择合适的分片策略。
- 为 Transformer 模型实现自定义包装策略。
- 配置 FSDP 混合精度训练。
- 为分布式训练构建稳健的检查点系统。
- 在保持训练吞吐量的同时优化内存使用。

<!-- PDF page 253 -->

<!-- 原PDF此页为空白，已实际查看源页渲染确认；保留物理页标。 -->


<a id="chapter-05"></a>

<!-- PDF page 254 -->

# 第 5 章 使用 DeepSpeed 与 Megatron：超越状态分片

*为超大模型扩展内存容量并对计算进行分片*

> 未来已来，只是分布得还不均匀。
>
> ——作家 William Gibson

## 超越状态分片

上一章，我们探讨了 FSDP——PyTorch 将参数、梯度和优化器状态分片到多张 GPU 上的方法。FSDP2 的完全分片在功能上等同于 DeepSpeed 的 ZeRO Stage 3[1]：两者都通过确保每张 GPU 只持有训练状态的 1/N 来消除内存冗余。

状态分片解决了内存问题，却没有改变计算的执行方式。每张 GPU 仍然在相同的模型架构上执行相同的运算，只是处理不同的数据批次。对于最大的模型（参数量超过 100B），这就会成为限制：单个层可能太大，无法在单张 GPU 上高效执行；或者模型太深，即使使用检查点技术，内存也容纳不下激活值。

这正是 Megatron 发挥作用的地方[2]。Megatron 的张量并行将大型矩阵运算拆分到多张 GPU 上，而流水线并行则沿深度维度对模型进行分片。这些技术对计算本身进行分片，而不仅仅是训练状态。它们对于训练前沿模型至关重要，至今仍是 NVIDIA、Meta 等机构大规模训练基础设施的骨干。

<!-- PDF page 255 -->

我们将首先介绍 DeepSpeed ZeRO。完整了解 ZeRO 家族（阶段 1–3、卸载、ZeRO++）很有必要，因为许多代码库仍在使用它。不过，本章真正的重点是 Megatron 风格的并行：张量并行、流水线并行，以及它们如何与状态分片结合，形成多维并行。

![图 5.1：ZeRO 各阶段对比：DDP 与 ZeRO-1/2/3](assets/original/page-255-image-01.png)

*图 5.1：ZeRO 各阶段对比：DDP 与 ZeRO-1/2/3。图中文字：DDP (Baseline)＝DDP（基线）；Params／P＝参数；Grads／G＝梯度；Optim／Optimizer／O＝优化器状态；smaller = sharded＝块越小，表示已分片。R0、R1 表示两个 rank。*

图 5.1 展示了 DDP 和各个 ZeRO 阶段在两个 rank（R0–R1）上的内存布局。每一行代表一张 GPU，三个彩色块表示该 GPU 存储的内容：P（参数，蓝色）、G（梯度，红色）和 O（优化器状态，绿色）。在 DDP 中，所有块都是完整宽度，因为每张 GPU 都持有所有内容的完整副本，这正是我们要消除的内存冗余。ZeRO-1 保留参数和梯度的副本，但对优化器状态进行分片（注意较小的 O 块）。ZeRO-2 进一步对梯度进行分片，因此 G 和 O 块都缩小了。ZeRO-3 则对全部三个组成部分进行分片：使用 2 张 GPU 时，每个块都变为原来的一半。从左到右的变化直观展示了每个阶段如何减少每张 GPU 的内存用量，代价是在需要时重建完整张量所需的通信增加。

## ZeRO 阶段 1：优化器状态分区

回顾上一章的内存构成：对于使用 Adam 的模型，优化器状态占据了内存用量的大头。每个参数需要将动量和方差存储为两个 FP32 副本，总计每个参数 8 字节。一个 7B 参数模型仅优化器状态就需要 56GB。混合精度训练还保留一份 FP32 主权重副本（每个参数再增加 4 字节），因此完整的优化器侧内存开销更接近 12 字节；本章后面的 70B 示例将采用这种计算口径。在 DDP 中，每张 GPU 都持有这些状态的完整副本，造成了巨大的浪费。

ZeRO-1 的思路很直接：既然每张 GPU 最终只更新分配给自己的那部分参数，为什么还要存储完整的优化器状态？使用 2 张 GPU 时，每张只存储一半的优化器状态。前向和反向传播照常进行；梯度同步之后，每张 GPU 只使用自己的本地优化器状态来更新相应的参数分片。56GB 的优化器状态分摊到 2 张 GPU 上，每张 GPU 的负担便降为 28GB。

<!-- PDF page 256 -->

PyTorch 原生 DDP 只需少量设置，而 DeepSpeed 使用配置字典（或 JSON 文件）控制所有训练设置，包括优化器、精度、ZeRO 阶段等。为了便于移植，示例启用了 FP16；在 Hopper 及更新的 GPU 上，BF16 通常是更好的默认选择（动态范围更大，无需损失缩放）。将配置传入 `deepspeed.initialize()`，它会返回一个包装后的模型引擎，自动处理分布式训练：

```python
import deepspeed

ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {"stage": 1}  # 启用 ZeRO-1
}

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=ds_config
)

# 训练循环使用 model_engine，而不是 model
for batch in dataloader:
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()
```

与 DDP 的关键区别在于：DeepSpeed 根据你的配置构建优化器，而不会使用你此前可能单独创建的 `torch.optim.Adam(...)`；那个外部优化器会被忽略。`model_engine` 包装你的模型，并提供 `backward()` 和 `step()` 方法。

ZeRO-1 适用于模型本身能装入 GPU 显存、但加上优化器状态就会超出容量的场景。它对训练循环的修改很少，也最容易调试，因此是从 DDP 迁移到 ZeRO 时很自然的第一步。

要体验 DeepSpeed API，可以运行这个最小示例：

```bash
pip install deepspeed
# 单张 GPU（用于熟悉 API）
deepspeed --num_gpus=1 code/zero_minimal.py --zero_stage 1
```

<!-- PDF page 257 -->

```bash
# 多张 GPU（观察实际的分片收益）
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
```

你应该看到类似以下的输出：

```text
ZeRO Stage 1 Demo
Model: 5,248,000 parameters
...
Step 1/10, Loss: 1.0342, Peak Memory: 1.06 GB
...
ZeRO Stage 1 training complete!
Final peak memory: 1.10 GB
```

只有一张 GPU 时，分片的效果有限（毕竟只有一个分区）。使用 2 张 GPU 时，每张 GPU 只存储一半的优化器状态，你会观察到单卡内存用量降低。

## ZeRO 阶段 2：优化器状态和梯度分区

ZeRO-1 对优化器状态进行分片，但梯度仍然完整复制。对于一个 7B 模型，这意味着每张 GPU 上仍驻留着 14GB 的梯度（FP16）。ZeRO-2 更进一步：也对梯度进行分片。

关键在于，梯度和优化器状态一样，只对每张 GPU 负责更新的那些参数才有必要。在反向传播期间，ZeRO-2 不使用 `all_reduce`（它让每张 GPU 都获得完整的平均梯度），而是使用 `reduce_scatter`：每张 GPU 只接收分配给自己的平均梯度切片。其余部分立即丢弃，随着计算进行释放内存。

使用 2 张 GPU 时，每张现在持有：完整参数 + 一半梯度 + 一半优化器状态。对于我们的 7B 模型，每张 GPU 的梯度内存从 14GB 降至 7GB。

配置中增加了桶大小参数，用来控制通信之前如何将梯度合并成批：

<!-- PDF page 258 -->

<!-- 以下代码或输出跨原 PDF 第 257–258 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "allgather_bucket_size": 5e8,
        "reduce_bucket_size": 5e8
    }
}
```

较大的桶可以摊薄每次集合通信操作的开销，从而提高通信效率，但会使用更多内存。默认的 5 亿个元素适合大多数情况。

要对比 ZeRO-1 和 ZeRO-2：

```bash
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 2
```

当梯度内存成为瓶颈，而你又希望保留参数副本以加快前向传播时，ZeRO-2 是一个不错的选择。

## ZeRO 阶段 3：完全分片（类似 FSDP）

ZeRO-2 仍在每张 GPU 上保留参数副本。对于一个 7B 模型，这意味着 14GB（FP16）的参数在所有 rank 上重复存储。ZeRO-3 通过进一步对参数进行分片，消除了最后这部分冗余：现在每个组成部分（参数、梯度、优化器状态）都被分布式存储。

这在功能上等同于 PyTorch FSDP。每张 GPU 只持有所有内容的 1/N。对于运行在 2 张 GPU 上的 7B 模型，每张 GPU 的内存为：7GB 参数 + 7GB 梯度 + 28GB 优化器状态 = 42GB，而 DDP 为 14GB + 14GB + 56GB = 84GB。

代价是通信。由于参数现在已经分片，每一层在前向计算之前都需要执行一次 `all_gather` 来重建完整权重，收集后的参数在使用完毕后立即释放。反向传播也要这样做，此外还要对梯度执行一次 `reduce_scatter`。这意味着每次迭代的通信量是模型大小的 3 倍（1 倍用于前向 all-gather，1 倍用于反向 all-gather，1 倍用于梯度 reduce-scatter）。

DeepSpeed 通过让通信与计算重叠来缓解这一开销：一层正在计算时，下一层的参数便在后台收集。`overlap_comm` 和 `stage3_prefetch_bucket_size` 参数控制这种行为：

<!-- PDF page 259 -->

<!-- 以下代码或输出跨原 PDF 第 258–259 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "stage3_prefetch_bucket_size": 5e8,
        "stage3_max_live_parameters": 1e9
    }
}
```

要观察从 ZeRO-1 到 ZeRO-3 的完整演进：

```bash
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 2
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 3
```

如果连参数副本本身都无法装入 GPU 显存，或者你希望获得最高的内存效率，并且能够容忍一些通信开销，那么 ZeRO-3 就是合适的选择。在具有 NVLink 的单个节点内，它与 ZeRO-2 的性能差距通常不大（10–20%）；扩展到多个节点时，all-gather 成本上升，差距也随之扩大。

## ZeRO-Offload：通过 CPU 扩展内存

即使使用 ZeRO-3，你仍然可能耗尽 GPU 显存，尤其是在 RTX 4090 这类只有 24GB 显存的消费级硬件上。ZeRO-Offload 将优化器状态（以及可选择卸载的参数）移至 CPU 内存，以此解决问题；CPU 内存通常容量更大、成本更低。

思路很简单：将前向和反向传播放在 GPU 上，利用其计算速度；将内存需求庞大的优化器状态卸载到 CPU RAM。梯度计算完成后，通过 PCIe 传到 CPU，在 CPU 上执行优化器步骤，再将更新后的参数传回 GPU。DeepSpeed 让这些传输与计算重叠：GPU 处理下一个批次的前向传播时，CPU 同时运行上一个批次的优化器步骤。

瓶颈在于 PCIe 带宽（PCIe 4.0 约为 32 GB/s，而 GPU HBM 约为 2 TB/s）。与纯 GPU 训练相比，预计吞吐量会下降 20–40%。这不是一种性能优化，而是一种可行性解决方案，使原本装不下的模型也能训练。

<!-- PDF page 260 -->

<!-- 以下代码或输出跨原 PDF 第 259–260 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True
        }
    }
}
```

`pin_memory: True` 设置使用固定（页锁定）内存，以加快 CPU–GPU 传输。要尝试 CPU 卸载：

```bash
deepspeed --num_gpus=1 code/zero_offload_example.py --offload_device cpu
```

你应该看到类似以下的输出：

```text
Model: 354.3M parameters (0.71 GB in FP16)
Offload device: cpu
...
Step 0, Loss: 11.0607, GPU Memory: 3.41 GB
Step 10, Loss: 11.0829, GPU Memory: 3.52 GB
...
Training complete with CPU offloading!
Peak GPU memory: 3.52 GB
```

请注意，尽管模型有这样的规模，GPU 内存用量仍保持在较低水平（3.5GB），因为优化器状态存放在 CPU 上。对于显存有限、但系统 RAM 充足的消费级 GPU，ZeRO-Offload 非常适合用来训练。

## ZeRO-Infinity：面向超大模型的 NVMe 卸载

ZeRO-Offload 将优化器状态移到 CPU，但 CPU RAM 也有上限，工作站通常为 256–512GB。对于真正庞大的模型（数千亿参数），即便 CPU 内存也不够。ZeRO-Infinity 进一步推进卸载，通过 NVMe SSD 增加一个内存层级。

<!-- PDF page 261 -->

![图 5.2：ZeRO-Infinity 内存层次结构](assets/original/page-261-image-01.png)

*图 5.2：ZeRO-Infinity 内存层次结构。图中文字：GPU HBM（80 GB）保存活跃参数和激活值（Active params + activations）；CPU RAM（512 GB）保存优化器状态和参数缓冲区（Optimizer states + param buffer）；NVMe SSD（4+ TB）保存冷参数和检查点（Cold params + checkpoints）。GPU 与 CPU 之间标注 PCIe 32 GB/s，CPU 与 SSD 之间标注 NVMe 7 GB/s。*

图 5.2 展示了三级层次结构：GPU HBM（最快、最小）、CPU RAM（居中）和 NVMe（最慢、最大）。Infinity Engine 管理各层之间的数据移动，在需要参数之前，沿 NVMe → CPU → GPU 的路径预取参数，并让传输与计算重叠。

现代 NVMe SSD 可提供 5–7 GB/s 的顺序读取速度（PCIe Gen4），虽然低于 CPU 内存带宽，却能以较低成本提供 TB 级容量。一种典型配置是将活跃层参数和激活值放在 GPU 上，将优化器状态和参数缓冲区放在 CPU 上，将冷参数放在 NVMe 上。

配置中增加了 NVMe 专用设置：

<!-- PDF page 262 -->

<!-- 以下代码或输出跨原 PDF 第 261–262 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu", "pin_memory": True},
        "offload_param": {
            "device": "nvme",
            "nvme_path": "/local_nvme",
            "buffer_count": 5,
            "buffer_size": 1e8
        }
    },
    "aio": {
        "block_size": 1048576,
        "queue_depth": 16,
        "thread_count": 2
    }
}
```

`aio` 部分为 NVMe 配置异步 I/O；`queue_depth` 和 `thread_count` 控制并行度，使读写能够与计算重叠。

要检查是否拥有 NVMe SSD，并查找其挂载位置：

```bash
# 列出 NVMe 设备、分区及挂载点
lsblk -o NAME,SIZE,MOUNTPOINT | grep nvme
# 示例输出：
# nvme0n1       1.9T
# └─nvme0n1p7   1.8T /home
```

`nvme_path` 必须是已挂载文件系统上的目录，不能是原始设备路径（例如 `/dev/nvme0n1p7`）。NVMe 卸载还需要 `libaio` 库来提供异步 I/O：

```bash
# 安装 libaio（NVMe 卸载所必需）
sudo apt install libaio-dev  # Ubuntu/Debian
# 或：sudo yum install libaio-devel  # CentOS/RHEL

# 提高打开文件数限制（NVMe 卸载会打开许多文件句柄）
ulimit -n 65535

# 使用目录路径，不要使用 /dev/nvme*
deepspeed --num_gpus=1 code/zero_offload_example.py \
    --offload_device nvme --nvme_path /home/$USER/nvme_offload
```

请将 `/home/$USER/nvme_offload` 替换为你的 NVMe 文件系统上的一个目录。示例默认训练一个 354M 参数模型；可以调整 `--hidden_size` 和 `--num_layers` 来试验更大的模型。确保所选路径具有足够的可用空间（优化器状态和参数缓冲区大约需要模型大小的 2–4 倍空间）。

NVMe 卸载比 CPU 卸载更慢（预计吞吐量下降 30–50%），而 CPU 卸载又比纯 GPU 训练慢。ZeRO-Infinity 的价值在于可行性，而不是性能：它让你能够训练原本根本装不下的模型。

<!-- PDF page 263 -->

## ZeRO++：优化通信的 ZeRO

ZeRO-3 消除了内存冗余，却引入了显著的通信开销[3]。

ZeRO++ 使用三种互补技术解决这一问题（命名沿用论文的记法：“q”代表量化，“hp”代表分层分区，“Z”代表 ZeRO）。第一种是量化权重（quantized weights，qwZ）：在传输参数时使用 INT8 代替 FP16，接收后再反量化，从而将 all-gather 通信量降低一半。INT8 仅用于 all-gather 期间传输中的参数；优化器步骤使用的主权重仍保持全精度，因此舍入误差不会跨迭代累积。

第二种技术是分层分区（hierarchical partitioning，hpZ），它利用了节点内通信（NVLink，约 600 GB/s）远快于节点间通信（InfiniBand，约 400 GB/s）这一事实。hpZ 不再将参数均匀分片到所有 GPU 上，而是在每个节点内复制参数，仅在节点之间分片。这意味着节点内 all-gather 使用高速 NVLink，而节点间流量则减少到每个节点只需一个代表参与。

![图 5.3：hpZ 分层分区：ZeRO-3 与 hpZ](assets/original/page-263-image-01.png)

*图 5.3：hpZ 分层分区：ZeRO-3 与 hpZ。图中文字：ZeRO-3 (Full Sharding)＝ZeRO-3（完全分片）；hpZ (Hierarchical)＝hpZ（分层分区）；Node 0／Node 1＝节点 0／节点 1；S0–S3 为分片编号。红色箭头表示 ZeRO-3 的跨节点通信，绿色箭头表示 hpZ 简化后的跨节点交换。*

图 5.3 对比了在 2 个节点、每节点 2 张 GPU（共 4 张 GPU）的配置中，ZeRO-3 与 hpZ 的差异。在左侧的 ZeRO-3 中，每张 GPU 持有一个独有的分片（S0–S3），因此重建完整参数需要在全部 4 张 GPU 之间执行 all-gather。红色箭头表示，每张 GPU 都必须跨越节点边界与另一节点的所有 GPU 通信：节点 0 中的 S0 和 S1 各自都需要从节点 1 获取 S2 和 S3，反过来也一样。这种跨节点流量使用速度较慢的 InfiniBand 互连。

在右侧的 hpZ 中，节点 0 内的两张 GPU 都持有相同的分片（S0），节点 1 内的两张 GPU 都持有分片 S1。单条绿色箭头表示简化后的通信模式：<!-- PDF page 264 -->只需在节点之间交换一次，就能共享 S0 和 S1。每个节点内部的 GPU 已经拥有相同的数据，因此复制的那部分不需要节点内通信。这大幅减少了慢速节点间流量。

第三种技术是量化梯度（quantized gradients，qgZ），它在 reduce-scatter 期间对梯度应用同样的 INT8 量化。

配置可以选择性地启用这些优化：

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "zero_quantized_weights": True,      # qwZ
        "zero_hpz_partition_size": 2,        # hpZ（每个节点的 GPU 数量）
        "zero_quantized_gradients": True     # qgZ
    }
}
```

`zero_hpz_partition_size` 应与集群中每个节点的 GPU 数量一致。要分别试验各项优化：

```bash
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_qwz
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_hpz
```

要同时启用全部三项优化：

```bash
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_qwz --enable_hpz --enable_qgz
```

你应该看到类似以下的输出：

<!-- PDF page 265 -->

<!-- 以下代码或输出跨原 PDF 第 264–265 页，合并列出。 -->

```text
Model: 124.0M parameters
World size: 2
ZeRO++ features:
  qwZ (Quantized Weights): True
  hpZ (Hierarchical Partitioning): True
  qgZ (Quantized Gradients): True
...
Using quantizer for weights: CUDAQuantizer
...
Step 0, Loss: 10.9776
...
ZeRO++ training complete!
Peak GPU memory: 4.00 GB
```

`CUDAQuantizer` 消息确认 INT8 量化已启用。注意，ZeRO++ 要求使用 FP16 精度：这些量化功能会反量化为 FP16，因此使用 BF16 会导致 dtype 不匹配。

对于节点间通信成为瓶颈的大规模多节点训练，ZeRO++ 最有价值。对于单节点训练或小型集群，由于节点内通信已经很快，收益相对有限。

## Megatron：作为第二个维度的计算并行

到目前为止，我们一直关注状态分片，即如何将参数、梯度和优化器状态分布到多张 GPU 上，以减少内存占用。FSDP2 和 DeepSpeed ZeRO 等技术从根本上解决的是内存冗余问题：消除重复的模型状态，让更大的模型能够装入 GPU 内存的总容量预算内。

然而，对于最大的模型，仅有状态分片还不够。随着模型规模不断增长，第二个与之正交的限制逐渐显现：即使内存已经完全分片，计算本身也大到无法在单张 GPU 上高效执行。这正是 Megatron 的用武之地。

Megatron-LM 于 2019 年诞生于 NVIDIA 的应用深度学习研究团队，并在论文《Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism》中提出[4]。当时，拥有 1.5B 参数的 GPT-2 已经算是大型模型，研究界才刚开始探索如何突破单张 GPU 的处理能力。NVIDIA 团队认识到，简单地增加 GPU 来进行数据并行，无法解决根本问题：有些层实在太大，无法在一台设备上计算。他们的解决方案是把单个矩阵运算拆分到多张 GPU 上，他们将其称为张量并行。最初的 Megatron 论文展示了一个 8.3B 参数模型的训练，在当时前所未有。此后，Megatron 的技术成为了训练 GPT-3（175B）、Llama（最高 405B）以及如今几乎所有前沿模型的基础设施。

### 状态分片与计算分片

要理解 Megatron 带来了什么，不妨退一步，想想 FSDP 和 ZeRO 实际上在做什么。这些技术解决的是存储问题：它们把<!-- PDF page 266 -->模型的参数、梯度和优化器状态分布到多张 GPU 上，使任何单个设备都不必容纳全部内容。需要计算某一层时，从其他 GPU all-gather 该层参数，执行前向和反向传播，然后丢弃收集到的参数。这里的关键假设是：一旦拿到了参数，计算本身就能够轻松地在一张 GPU 上完成。

对于参数量达到数百亿的模型，这一假设仍然非常有效。一个 7B 模型最大的层可能具有形状为 4096×16384 的权重矩阵，约为 2.7 亿个参数，采用 FP16 时约占 500MB。这完全处于现代 GPU 单次矩阵乘法的处理能力之内。

> 译注：上段的矩阵形状、参数量和内存数值均照录原文，但三者并不一致。4096×16384 实际为 67,108,864 个参数；若每个 FP16 参数占 2 字节，矩阵本身占 134,217,728 字节，约 134MB（128MiB），不含其他训练状态。

但当模型增长到数千亿参数时，会发生什么？考虑一个假想的 175B 模型，其隐藏维度为 12,288，MLP 中间维度为 49,152。MLP 中的单个权重矩阵可能达到 12,288×49,152，超过 6 亿个参数，仅这一矩阵就需要 1.2GB。激活值也会以类似方式增长。达到某个规模时，即使状态分片已经完美，单层计算仍会变得过大：矩阵乘法本身超出单张 GPU 高效执行的能力，或者中间激活值超出 GPU 显存容量。

这就是状态分片的极限。你可以随意细分存储，但如果计算本身容纳不下，再巧妙的内存管理也无济于事。Megatron 针对的恰恰是这种失效情况，它顺理成章地迈出了下一步：不仅对模型的存放位置分片，也对模型的计算方式分片。

### 张量并行：对层进行分片

Megatron 的核心贡献是张量并行（Tensor Parallelism，TP），这项技术将单个矩阵运算拆分到多张 GPU 上。其关键思路十分巧妙：矩阵乘法天然可以沿某些维度并行，我们可以利用这一点同时分散计算和内存占用。

考虑一个简单的线性层 $Y = XW$，其中 $X$ 是输入，$W$ 是权重矩阵。如果 $W$ 的形状为 $d \times 4d$（这是 MLP 第一次投影的典型形状），可以沿列将它分成两半：$W = [W_0 \mid W_1]$。此时 GPU 0 持有 $W_0$，GPU 1 持有 $W_1$。给两张 GPU 提供相同的输入 $X$，各自计算自己的部分：$Y_0 = XW_0$ 和 $Y_1 = XW_1$。完整输出就是 $Y = [Y_0 \mid Y_1]$，无需通信，只需在逻辑上拼接。这称为列并行线性层（column-parallel linear）。

那么下一层怎么办？它期望的是完整输入，而不是拆分后的输入。这时就要用到行并行线性层（row-parallel linear）。如果将第二层权重矩阵按行拆分为 $W' = [W'_0; W'_1]$（沿竖直方向堆叠），那么每张 GPU 就可以使用其本地的<!-- PDF page 267 -->那部分输入计算部分结果：GPU 0 计算 $Y'_0 = Y_0 W'_0$，GPU 1 计算 $Y'_1 = Y_1 W'_1$。最终输出为 $Y' = Y'_0 + Y'_1$，即通过一次 all-reduce 操作将部分结果相加。

图 5.4 展示了这种两步模式。列并行线性层（上）按列拆分权重矩阵，因此每张 GPU 无需通信就能计算输出的一个切片。行并行线性层（下）按行拆分权重矩阵，再通过一次 all-reduce 合并部分结果。将这两种操作配对，即先列并行、后行并行，一个完整的 MLP 块就只需要一次 all-reduce。这正是 Megatron 高效的关键：将通信压缩为每层一个同步点，而不是每个操作都同步。

![图 5.4：张量并行——列并行与行并行线性层](assets/original/page-267-image-01.png)

*图 5.4：张量并行——列并行与行并行线性层。*

图中，Column-Parallel Linear 表示列并行线性层，Row-Parallel Linear 表示行并行线性层；full 为完整张量，split 为拆分后的张量，columns/rows 分别为列/行，No comm 表示无需通信，All-Reduce 表示全归约。蓝色、红色分别表示 GPU 0、GPU 1 的部分。

同样的原则也适用于自注意力。Q、K、V 投影矩阵在 GPU 之间按列拆分，因此每张 GPU 计算一部分注意力头的注意力。由于注意力头彼此独立，注意力计算本身不需要通信。只有输出投影使用行并行线性层，需要一次 all-reduce 来合并结果。

这里有个重要的细节：与状态分片相比，张量并行从根本上改变了通信模式。在 FSDP 或 ZeRO 中，通信发生在层与层之间：先 all-gather 参数，再计算一层，然后继续下一层。而张量并行的通信发生在层内部：每个 MLP 块和注意力块都需要一次 all-reduce。这意味着张量并行对互连带宽敏感得多。实践中，应尽量把 TP 组放在同一节点内，通过快速的 NVLink（约 600 GB/s）连接，而不是通过较慢的 InfiniBand（约 400 GB/s）跨节点连接。

> 译注：本章的互连带宽数值、单位均照录原文；原文未给出具体硬件代际及带宽统计口径，不宜直接作为设备选型基准。

<!-- PDF page 268 -->

现代实现通过 Megatron 的 `--tp-comm-overlap` 等技术让通信与计算重叠。某一层的 all-reduce 尚在进行时，下一层的计算就可以开始，从而隐藏大部分延迟。

启用张量并行后，序列并行就成为一种自然的扩展。序列并行不会在所有 TP rank 上复制激活，而是沿序列维度拆分激活。这使激活内存占用降低为原来的 TP 并行度分之一，对于激活内存可能占据主导地位的长上下文训练至关重要。

典型配置如下：

```bash
--tensor-model-parallel-size 2    # 2 路张量并行
--sequence-parallel              # 启用序列并行（建议与 TP 一同使用）
--tp-comm-overlap                # 将 TP 通信与计算重叠
```

要从更底层观察张量并行的运行方式，可以运行代码示例中的纯 PyTorch 实现：

```bash
# 使用 2 张 GPU 演示张量并行
torchrun --nproc_per_node=2 code/tensor_parallel_mlp.py
```

该示例从零实现列并行和行并行线性层，准确展示如何拆分权重矩阵，以及 all-reduce 如何合并部分结果。运行它有助于直观理解 Megatron 内部的工作。示例日志位于 `code/tensor_parallel_mlp.log`。

### 流水线并行：沿深度进行分片

张量并行将单个层拆分到多张 GPU 上，但我们还可以利用另一个维度：模型深度。一个有 32 层的 Transformer，并不需要在每张 GPU 上都放置全部 32 层。可以将第 0–15 层分配给一张 GPU，将第 16–31 层分配给另一张 GPU。这就是流水线并行（Pipeline Parallelism，PP）。

这个思路很直观：数据流经模型，就像水流过管道一样。GPU 0 处理前一半层，然后把中间激活传给 GPU 1，由后者处理后一半层。但问题在于，如果简单地一次处理一个批次，那么 GPU 0 工作时 GPU 1 会闲置，反之亦然。这种“流水线气泡”最多会浪费 50% 的算力。

解决办法是将批次拆成更小的微批次，以流水线方式处理。当 GPU 1 在第 16–31 层处理微批次 1 时，GPU 0 可以开始在第 0–15 层处理微批次 2。只要同时在途的微批次足够多，就能让所有 GPU 在大部分<!-- PDF page 269 -->时间里保持忙碌。这种方式称为 **1F1B（One Forward One Backward，一次前向、一次反向）**：每张 GPU 交替执行前向传播与反向传播，维持所有阶段都处于活动状态的稳态。

![图 5.5：流水线并行——朴素调度与 1F1B 调度](assets/original/page-269-image-01.png)

*图 5.5：流水线并行——朴素调度与 1F1B 调度。*

图中上半部为“朴素流水线（大气泡）”，下半部为“1F1B 流水线（微批次）”；横轴为时间，纵轴为 GPU。GPU 0–3 分别对应第 0–7、8–15、16–23、24–31 层。绿色 F/Forward 表示前向传播，红色 B/Backward 表示反向传播；F1–F4 和 B1–B4 表示相应微批次的前向、反向计算。

图 5.5 对比了朴素方式与 1F1B 调度。在朴素流水线（上）中，单个批次依次流经全部 4 张 GPU：GPU 0 执行前向传播（F），传给 GPU 1，依此类推，直到 GPU 3 完成前向传播，然后再反向传播（B）。白色空白代表空闲时间，即气泡。在 1F1B 调度（下）中，我们将批次拆成 4 个微批次（F1–F4、B1–B4）。每张 GPU 以交错方式处理多个微批次，从而大幅减少空闲时间。

Megatron 支持多种流水线调度。上图所示的 1F1B 是最常见的一种。最初的 GPipe 调度[6]先执行全部前向传播，再执行全部反向传播，方式更简单，但气泡更大。交错流水线[5]（也称为虚拟流水线并行）更进一步，将多个不连续的层块分配给每张 GPU，以更多通信为代价来缩小气泡。

虚拟流水线并行值得特别说明。我们可以不再把第 0–15 层分配给 GPU 0、第 16–31 层分配给 GPU 1，而是将第 0–7 层和第 16–23 层分配给 GPU 0，将第 8–15 层和第 24–31 层分配给 GPU 1。此时每张 GPU 都运行两个“虚拟阶段”。这种交错方式让微批次更快地轮转经过各阶段，从而减少流水线气泡，代价是阶段间增加点对点通信。

> 译注：原图下半部虽标为 1F1B，但 GPU 0–2 的时间线画成先连续执行 F1–F4、再连续执行 B1–B4；GPU 3 的部分前向、反向色块还有重叠。这与正文所述“交替执行”的典型 1F1B 稳态并不完全一致。此处保留原图与原文，供复核。

<!-- PDF page 270 -->

典型配置如下：

```bash
--pipeline-model-parallel-size 4          # 4 个流水线阶段
--num-layers-per-virtual-pipeline-stage 2 # VPP：每个虚拟阶段包含 2 层
```

流水线并行在一个特定场景中表现突出：多节点训练。节点内的 GPU 通过快速 NVLink（约 600 GB/s）连接。跨节点时，则受限于 InfiniBand（约 400 GB/s）或更慢的互连。张量并行需要在每层内部频繁执行 all-reduce，在 NVLink 上尚可，在 InfiniBand 上则代价高昂。流水线并行仅需在阶段间通过点对点通信传输激活，对较慢互连的容忍度高得多。

实际指导原则是：在节点内部使用张量并行，利用 NVLink 保持快速通信；在节点之间使用流水线并行，其通信模式对互连要求更宽松。这种“节点内 TP、节点间 PP”的组合，是训练千亿参数以上模型的标准方式。

要通过一个简化实现观察流水线并行的运行方式：

```bash
# 演示包含 2 个阶段的流水线并行
torchrun --nproc_per_node=2 code/pipeline_parallel_simple.py
```

这个示例演示了模型划分、微批次调度，以及流水线阶段间前向传播与反向传播的协调。

### 序列并行与上下文并行：长上下文

到目前为止，我们讨论的并行策略都在解决模型规模问题，即对参数、梯度、优化器状态和计算进行分片。但还有一个日益重要的维度：序列长度。现代模型训练时使用的上下文窗口可达 8K、32K，甚至 128K 个 token。在这种长度下，激活内存，即前向传播时保存、供反向传播使用的中间值所占内存，可能超过模型本身所需的内存。

考虑一个隐藏维度为 4096 的 Transformer，正在处理一个含 32K 个 token 的序列。每层都要存储形状为 `(batch, 32K, 4096)` 的激活；当模型有 32 层时，每张 GPU 的激活内存很容易达到数十 GB。这正是序列并行和上下文并行发挥作用的地方。

<!-- PDF page 271 -->

序列并行[7]是两者中更简单的一种。启用张量并行时，LayerNorm 和 Dropout 等某些操作并不参与 TP 通信，而是在本地对完整的隐藏维度进行操作。序列并行沿序列维度拆分激活，将分片扩展到这些操作。若 TP=4，序列并行就意味着每张 GPU 仅需为这些操作存储序列激活的 1/4。它通常与张量并行一起启用，额外开销很小。

上下文并行（Context Parallelism，CP）[8]采取了更彻底的方式。序列并行仅对 LayerNorm 和 Dropout 的激活分片，而上下文并行沿序列维度划分所有内容，包括输入、全部中间激活，以及注意力计算本身。对于 8K 序列，若 CP=2，那么在整个前向传播和反向传播过程中，每张 GPU 都只处理 4K 个 token。

难点在于注意力。在标准自注意力中，每个 token 的查询都必须关注序列中的所有键和值。如果 GPU 0 持有 token 0–3999，而 GPU 1 持有 token 4000–7999，那么 GPU 0 上的查询如何关注 GPU 1 上的键？上下文并行通过一种称为环形注意力（ring attention）的技术解决这个问题。其思路很巧妙：不把所有 KV 对收集到每张 GPU 上，因为那样就失去了节省内存的意义，而是让 KV 块沿环传递。GPU 0 先针对本地 KV 计算其查询的注意力，然后把自己的 KV 发给 GPU 1，并接收 GPU 1 的 KV。接着，GPU 0 针对新的 KV 块计算注意力，并累积结果。沿环完整轮转一次后，每个查询都见过每个键值对，但没有任何 GPU 曾经持有完整序列。

通信模式经过了精心优化。现代实现会将 KV 传输与注意力计算重叠：针对当前 KV 块计算注意力时，下一个块已经在传输途中。再结合分组查询注意力（Grouped-Query Attention，GQA），让多个查询头共享 KV 头，可以显著减少通信量。

收益相当可观。不使用 CP 时，超长序列训练往往需要激活检查点，即在反向传播时重新计算激活，这会增加约 30% 的开销。使用 CP 后，只需把激活内存分散到更多 GPU，就能完全消除这部分重计算。代价是通信，但对于长序列，计算与通信之比仍然有利。

<!-- PDF page 272 -->

![图 5.6：序列并行与上下文并行（环形注意力）](assets/original/page-272-image-01.png)

*图 5.6：序列并行与上下文并行（环形注意力）。*

图左的完整序列为 8K 个 token，激活形状为 `(batch, 8K, hidden)`；沿序列维度拆分后，GPU 0 保存 token 0–4K，GPU 1 保存 token 4K–8K，各自的形状为 `(batch, 4K, hidden)`。图右是环形拓扑：GPU 0–3 各持有本地的 $Q_i,K_i,V_i$，红色箭头表示 K、V 块沿环传递。

图 5.6 展示了这两种技术。序列并行（左）沿序列维度拆分激活，每张 GPU 只为 LayerNorm 和 Dropout 操作存储自己那部分序列。上下文并行（右）使用环形注意力：每张 GPU 持有本地 Q、K、V 块，K、V 对沿环轮转，使每个查询都能关注所有键，而任何 GPU 都无需持有完整序列。

长上下文训练的典型配置如下：

```bash
--tensor-model-parallel-size 2
--context-parallel-size 4        # 将 32K 序列拆到 4 张 GPU 上，每张 GPU 为 8K
--sequence-parallel              # 同时启用序列并行
```

经验法则是：当序列长度超过 8K 个 token，且激活内存成为瓶颈时，使用上下文并行。对于较短序列，张量并行和序列并行通常已经足够。

配套的 `code/sp_demo.py` 展示了这些概念。`memory` 模式计算各种序列长度下的激活内存。你会看到，32 层模型处理 32K 序列时，激活内存可能超过 40GB，这说明了为什么需要并行。`sequence_parallel` 模式展示每张 GPU 如何只保存序列的一部分，并在本地应用 LayerNorm 而无需通信。`ring_attention` 模式演示环形注意力的核心<!-- PDF page 273 -->模式：每张 GPU 起初持有本地 Q、K、V 块，随后 K 和 V 沿环轮转。完整轮转一次后，每个查询都关注过全部键，但没有任何 GPU 曾持有完整序列。

```bash
# 展示激活内存的扩展趋势（单张 GPU）
python code/sp_demo.py --mode memory

# 序列并行：沿序列维度拆分激活（2 张 GPU）
torchrun --nproc_per_node=2 code/sp_demo.py --mode sequence_parallel

# 通过环形注意力实现上下文并行（2 张 GPU）
torchrun --nproc_per_node=2 code/sp_demo.py --mode ring_attention
```

这些运行的示例日志位于 `code/sequence_parallel.log` 和 `code/ring_attention.log`。

### DeepSpeed-Ulysses：环形注意力的另一种选择

环形注意力并非在长序列上并行化注意力的唯一方式。DeepSpeed 推出了 DeepSpeed-Ulysses[9]，它采用另一种方式，通过改变通信模式来换取实现上的简洁。

Ulysses 背后的关键思路很直接：与其让 KV 块沿环轮转，为什么不在注意力计算之前收集完整序列，计算之后再将其分散回去？在环形注意力中，每张 GPU 针对不同 KV 块计算部分注意力分数并加以累积，这要求仔细维护跨块的 softmax 归一化信息。Ulysses 完全避开了这种复杂性。

它的工作过程如下。在注意力计算之前，每张 GPU 持有形状为 `(batch, local_seq, num_heads, head_dim)` 的序列块。Ulysses 执行一次 all-to-all 通信，重新组织数据：原本每张 GPU 持有部分序列的全部注意力头，现在变成持有部分注意力头的全部序列位置。完成这种转置后，形状变为 `(batch, full_seq, local_heads, head_dim)`。此时每张 GPU 都能对自己的那部分注意力头计算标准自注意力：没有部分分数，也无需累积，就是常规注意力。计算结束后，再用一次 all-to-all 逆转该变换，恢复原来的划分方式。

<!-- PDF page 274 -->

![图 5.7：DeepSpeed-Ulysses——通过 all-to-all 完成二维转置](assets/original/page-274-image-01.png)

*图 5.7：DeepSpeed-Ulysses——通过 all-to-all 完成二维转置。*

图左为序列并行（Sequence-Parallel），GPU 0–3 分别保存 $S_0$–$S_3$ 与全部注意力头 $H_{all}$ 的组合，形状为 `(local_seq, all_heads)`。图右为头并行（Head-Parallel），各 GPU 保存完整序列 $S_{all}$ 与本地注意力头 $H_0$–$H_3$ 的组合，形状为 `(full_seq, local_heads)`。中间箭头表示 all-to-all 实现的二维转置。

图 5.7 展示了这种二维转置。在左侧（序列并行），每张 GPU 保存本地序列块 $S_i$ 的全部注意力头 $H_{all}$，张量形状为 `(local_seq, all_heads)`。all-to-all 协同地转置这些数据：在右侧（头并行），每张 GPU 保存完整序列 $S_{all}$，但只保存本地注意力头 $H_i$，形状变为 `(full_seq, local_heads)`。现在，每张 GPU 都能独立地在自己那部分头上计算标准自注意力。注意力计算之后，再通过一次 all-to-all 逆转该变换。

这里权衡的是通信量与通信模式。环形注意力让 KV 块在由 $P$ 张 GPU 构成的环上传送 $P$ 次，每次传输都与计算重叠。Ulysses 则执行两次 all-to-all 集合通信，分别位于注意力计算之前和之后，所有 GPU 同时参与。当并行度较小（$P \leq 8$）时，Ulysses 往往占优，因为 NVLink 等现代互连上的 all-to-all 已经过高度优化。当 $P$ 更大或互连带宽受限时，环形注意力的通信重叠可能更高效。

<!-- PDF page 275 -->

实践中，如果希望实现序列并行，又不想处理环形注意力中部分 softmax 的复杂性，DeepSpeed-Ulysses 很有优势。它能够与 ZeRO 及其他 DeepSpeed 优化顺畅集成。

配套的 `code/ulysses_demo.py` 从零实现了 Ulysses 的核心算法。它演示了两次 all-to-all 操作：`all_to_all_seq_to_head` 将形状从 `(batch, local_seq, num_heads, head_dim)` 转置为 `(batch, full_seq, local_heads, head_dim)`，`all_to_all_head_to_seq` 则逆转该变换。在这两个操作之间，每张 GPU 在自己的那部分注意力头上执行标准自注意力，无需进行部分 softmax 累积。

```bash
torchrun --nproc_per_node=2 code/ulysses_demo.py
```

示例运行记录位于 `code/ulysses_demo.log`。什么时候应该选择 Ulysses 而非环形注意力？如果你已经在 DeepSpeed 生态中，希望在适中的并行度下直接实现序列并行，Ulysses 是更简单的选择。如果要在较大的并行度下扩展到超长序列（100K 个 token 以上），环形注意力的通信重叠可能效率更高。

### 专家并行：扩展 MoE 模型

混合专家（Mixture-of-Experts，MoE）模型提供了一种独特的扩展机会：不必让每层都变得更宽，而是增加多个“专家”子网络，并将每个 token 仅路由到其中的一部分。Mixtral 8x7B 这样的模型，每个 MoE 层有 8 个专家，但每个 token 只激活其中 2 个。这意味着模型拥有大得多的网络容量，同时每个 token 的计算量仍然可控。但如何将这些专家分布到多张 GPU 上呢？

这就需要专家并行（Expert Parallelism，EP）。其思路很自然：如果有 8 个专家和 8 张 GPU，就在每张 GPU 上放一个专家。当某个 token 需要由专家 3 处理时，就将它路由到 GPU 3，处理后再把结果发回。通信模式是 all-to-all：来自所有 GPU 的 token 都可能需要发送到任意一个专家，结果再流回各自的来源。图 5.8 展示了这种分布模式。

<!-- PDF page 276 -->

![图 5.8：专家并行将专家分布到多张 GPU 上](assets/original/page-276-image-01.png)

*图 5.8：专家并行将专家分布到多张 GPU 上。*

图中输入 token $t_1$–$t_8$ 进入路由器（门控网络）。GPU 0 保存专家 1、2，GPU 1 保存专家 3、4，GPU 2 保存专家 5、6，GPU 3 保存专家 7、8。彩色箭头表示 token 的路由决策；all-to-all 通信之后得到合并的专家输出。图下注明 Top-2 路由：每个 token 由 2 个专家处理。

难点在于负载均衡。如果路由器将 80% 的 token 发给专家 0，却只将 2% 发给专家 7，那么 GPU 0 就会过载，而 GPU 7 则处于空闲。MoE 训练通常包含辅助损失，鼓励路由器更均匀地分配 token。Megatron 支持多种负载均衡策略：辅助损失（对不均衡路由施加惩罚）、Sinkhorn（通过迭代归一化强制均衡），以及通过架构约束实现均衡的无辅助损失方法。

专家并行可以自然地与其他并行维度结合。典型的大规模 MoE 训练可以对专家使用 EP=8，对流水线阶段使用 PP=4，再使用 DP 在节点之间进行数据并行。非专家层（注意力、LayerNorm）可以独立使用张量并行。这种灵活性对于 DeepSeek-V3 或 Qwen-MoE 等拥有数百个专家的模型至关重要。

<!-- PDF page 277 -->

Mixtral 8x7B 的训练配置可能如下：

```bash
--num-experts 8
--expert-model-parallel-size 8   # 每张 GPU 一个专家
--moe-router-topk 2              # 每个 token 激活 2 个专家
--moe-router-load-balancing-type aux_loss
--moe-grouped-gemm               # 将专家计算成批处理
--pipeline-model-parallel-size 4
```

`--moe-grouped-gemm` 标志值得关注：当一张 GPU 上放置多个专家（`EP < num_experts`）时，它会将各专家的计算合并为一次分组矩阵乘法，显著提升 GPU 利用率。对于极大的专家数量，DeepEP[10]等专用通信库使用低延迟 GPU 内核和高效的跨节点传输来优化 all-to-all token 分发。

配套的 `code/expert_parallel_demo.py` 是一个从零编写、不依赖 Megatron 的实现，用于展示 EP 的核心机制。它展示了路由器如何将 token 分配给专家，all-to-all 通信如何将 token 分发到目标 GPU，各张 GPU 如何用本地专家处理 token，以及另一次 all-to-all 如何返回结果。演示程序会打印 token 分布统计信息，便于观察路由决策如何影响负载均衡。

```bash
torchrun --nproc_per_node=2 code/expert_parallel_demo.py
```

示例运行记录位于 `code/expert_parallel_demo.log`。

### 为什么 FSDP2 无法替代 Megatron

一种常见误解是：FSDP2（或 ZeRO）与 Megatron 可以互相替代，只需按照偏好二选一。这误解了各系统实际承担的工作。

FSDP2 和 ZeRO 对状态分片：参数、梯度和优化器状态分布在各张 GPU 上，在计算需要时再收集起来。关键假设是，每一层的前向传播和反向传播都能放在单张 GPU 上执行。当 GPU 0 需要计算第 5 层时，它从所有 GPU 收集第 5 层的参数，在本地执行计算，然后释放内存。被分布的只是存储，计算本身并未被分布。

Megatron 对计算分片：单层的矩阵乘法拆分到多张 GPU 上，每张 GPU 计算部分结果。通信发生在层的内部，而非层的前后。这与计算前收集参数有着根本区别。

<!-- PDF page 278 -->

为什么这种区别很重要？考虑一个模型，其中单个注意力层具有一个 $16K \times 16K$ 的权重矩阵。即使通过 FSDP2 将参数分片到 8 张 GPU 上，到了计算时，仍然必须由一张 GPU 收集完整矩阵并完成乘法。如果这个矩阵放不进一张 GPU 的内存，或者单张 GPU 上的计算太慢，FSDP2 就帮不上忙，因为它只对存储分片，不对计算分片。

这时就需要 Megatron。通过张量并行，这个 $16K \times 16K$ 矩阵可以拆分到 8 张 GPU 上，每张 GPU 持有一个 $16K \times 2K$ 的切片。计算并行进行，只需通信传输结果。没有任何一张 GPU 需要持有完整矩阵，或用完整矩阵进行计算。

实际意义在于：FSDP2 与 Megatron 是互补的，而不是竞争关系。可以用 Megatron 的张量并行将大层拆分到节点内的多张 GPU 上，同时跨节点使用 FSDP2 风格的分片来提高内存效率。选择的重点不是“用哪一个”，而是“如何组合”。

### 混合并行：结合状态分片与计算分片

既然 FSDP2/ZeRO 与 Megatron 解决的是不同问题，一个自然的问题就是：能否同时使用两者？答案是可以，而大规模训练系统正是这样做的。

考虑在 8 个节点、共 64 张 GPU 上训练一个 700 亿参数的模型。在每个节点内部，8 张 GPU 通过 NVLink 连接，可以使用 Megatron 的张量并行，设置 TP=8，拆分大型矩阵乘法。节点之间通过较慢的 InfiniBand 连接，则使用 ZeRO-3 或 FSDP2 对优化器状态和梯度进行分片。这既能缓解内存压力，又不需要张量并行所要求的高带宽通信。如果模型很深，还可以加入流水线并行，将各层分布到不同节点组上。

这种分层方式发挥了各项技术的长处。张量并行需要高带宽，因此使用节点内 NVLink，但它能完成单张 GPU 容纳不下的计算。状态分片能容忍较高延迟，因此适合跨节点，同时能大幅减少每张 GPU 的内存占用。流水线并行则以相对适度的通信量增加了另一个扩展维度。

状态分片这一层选择 FSDP2 还是 ZeRO-3，取决于所处生态。FSDP2 与 PyTorch 的编译器技术栈（`torch.compile`）紧密集成，是 PyTorch 原生方案。ZeRO-3 通过 DeepSpeed 提供 CPU、NVMe 卸载等额外功能，适合内存受限的配置，并拥有成熟的优化生态。两者都可以与 Megatron 风格的计算分片顺畅结合，因为它们作用于相互正交的轴。如果已经在 Megatron Core 中运行张量并行或流水线并行，那么使用 Megatron 的分布式优化器或 Megatron-FSDP，通常比在同一个作业上再接入 DeepSpeed ZeRO-3 更容易；后一种方式要求各进程组严格<!-- PDF page 279 -->互不相交。不希望手动组装 Megatron 与 DeepSpeed 的团队，也可以评估 Colossal-AI[11]等集成框架。它将混合并行（DP + TP + PP）、ZeRO 风格的分片，以及 Gemini[12]异构内存管理（GPU、CPU 和 NVMe）整合在一起。

> 译注：“进程组严格互不相交”为原文表述。不同并行维度的组在 rank 成员上可能相交；这里保留原文，不将其改写为具体的组构造规则，使用时应另行核对框架的组语义及集成约束。

### Megatron Core：可用于生产的库

本章一直从概念上讨论 Megatron 的并行策略。但在实践中究竟如何使用它们？答案是 Megatron Core，这是从最初的 Megatron-LM 研究代码库中提取出来、并为生产使用而改进的库。

Megatron Core 提供针对 GPU 优化的构建模块：内置张量并行的注意力层、了解流水线边界的 MLP 块，以及处理词表并行的嵌入层。无需自己实现列并行和行并行模式，只需使用库中的 `ColumnParallelLinear` 和 `RowParallelLinear`，通信就会自动处理。

除了这些基本模块，Megatron Core 还提供大规模训练所需的基础设施：以计算换内存的激活重计算、高效保存和加载分片模型状态的分布式检查点，以及针对 NVIDIA 最新 GPU（Hopper、Ada、Blackwell）优化的 FP8 精度支持。分布式优化器在数据并行 rank 之间对优化器状态分片，与前面讨论的计算分片相互补充。

Megatron Core 需要 Python 包 `pybind11`，以及系统库 cuDNN 和 NCCL。先安装它们，然后执行：

```bash
pip install --no-build-isolation megatron-core[mlm,dev] pybind11

# 或者使用预装了 cuDNN 和 NCCL 的 NVIDIA 容器
docker run --gpus all -it nvcr.io/nvidia/pytorch:25.04-py3
```

本章代码目录中的 `code/megatron_gpt_pretrain.sh` 脚本展示了一套生产配置：跨 GPU 的张量并行、用于提高内存效率的分布式优化器、用于提速的 Flash Attention，以及本章讨论过的各种标志。

### Megatron-FSDP：优化的状态分片

我们已经说明，状态分片（FSDP/ZeRO）与计算分片（Megatron）是互补的。但将它们结合时，实现细节很重要。PyTorch 的 FSDP2 是一种通用方案，并不了解 Megatron 的张量并行，也不了解其中涉及的具体通信模式。这正是 Megatron-FSDP 发挥作用的地方。

<!-- PDF page 280 -->

Megatron-FSDP 是 NVIDIA 实现的全分片数据并行，旨在与 Megatron 的其他并行维度无缝协同。在 NVIDIA 公布的基准测试中，与 PyTorch FSDP2 相比，它的吞吐量约高 15–25%，内存占用约节省 23%。[13] 这些收益来自只有 FSDP 实现了解周围上下文时才能进行的优化：更合理的参数分桶、更智能的缓冲区管理，以及更充分的通信与计算重叠。

有一个技术细节值得注意：Megatron-FSDP 使用 NCCL 的 userbuffer 功能，减少通信过程中对 GPU 流式多处理器（SM）的占用。在大规模训练中，用于通信的 SM 就无法用于计算。这项优化为实际的矩阵乘法保留了更多空闲 SM。

在训练脚本中启用 Megatron-FSDP 如下所示：

```bash
--use-megatron-fsdp
--data-parallel-sharding-strategy optim_grads_params  # 等价于 ZeRO-3
--overlap-grad-reduce
--overlap-param-gather
```

什么时候应该选择 Megatron-FSDP 而非 PyTorch FSDP2？如果你已经在使用 Megatron 的张量并行、上下文并行或专家并行，Megatron-FSDP 能自然集成，并提供更好的性能。如果你需要使用 Transformer Engine 进行 FP8 训练，Megatron-FSDP 提供原生支持。另一方面，如果你希望采用支持 `torch.compile` 且没有外部依赖的纯 PyTorch 技术栈，PyTorch FSDP2 是更简洁的选择。

### 分布式优化器：节省内存的优化

即使使用张量并行和流水线并行来处理计算，优化器状态仍会带来显著的内存负担。例如，Adam 会为每个参数额外存储两个张量（动量和方差），也就是在参数和梯度本身之外，每个参数还需 8 字节。对于一个 70B 模型，仅优化器状态就可能占用超过 500GB。

Megatron 的分布式优化器通过在数据并行 rank 之间分片优化器状态来解决这一问题，在概念上类似于 ZeRO Stage 1。每个 GPU 只存储一部分参数的优化器状态。在优化器更新步骤中，先对梯度执行 reduce-scatter（每个 GPU 获得其分片归约后的梯度），再由本地优化器更新自己的分片，最后通过 all-gather 重新收集更新后的参数。

<!-- PDF page 281 -->

内存节省幅度随数据并行规模而变化。在采用 bf16 参数和 fp32 梯度的 8 路数据并行中，每个 GPU 的内存占用从每参数 18 字节降到约 7.5 字节，即降至原来的 1/2.4。确切公式取决于精度配置：

| 配置 | 不使用分布式优化器 | 使用分布式优化器（d 个 GPU） |
|---|---|---|
| fp16 参数、fp16 梯度 | 20 字节/参数 | 4 + 16/d 字节/参数 |
| bf16 参数、fp32 梯度 | 18 字节/参数 | 6 + 12/d 字节/参数 |
| fp32 参数、fp32 梯度 | 16 字节/参数 | 8 + 8/d 字节/参数 |

除基本分片外，该实现还包含多项优化。梯度在计算产生时被复制到连续缓冲区中，以便高效执行 reduce-scatter。通信可以与反向计算（`--overlap-grad-reduce`）以及下一次前向传播（`--overlap-param-gather`）重叠，从而隐藏大部分延迟。

```bash
--use-distributed-optimizer
--overlap-grad-reduce
--overlap-param-gather
```

### FP8 训练：下一代精度

从 FP32 演进到 FP16/BF16 带来了显著的加速和内存节省。NVIDIA 最新的 GPU（Hopper、Ada、Blackwell）通过原生 FP8 支持更进一步：与 FP16 相比，8 位浮点数使内存占用减半、吞吐量翻倍。

FP8 训练并不像更改 dtype 标志那样简单。8 位浮点数的动态范围远窄于 16 位，因此必须仔细缩放数值，避免上溢和下溢。Megatron 通过 Transformer Engine 处理这一问题；它跟踪张量的最大绝对值（amax），并动态调整缩放因子。`--fp8-amax-history-len` 参数控制计算缩放因子时要考虑多少个最近的 amax 值。

```bash
--fp8-format hybrid
--fp8-amax-history-len 1024
--fp8-amax-compute-algo max
--fp8-param-gather          # 以 FP8 格式收集参数，以节省通信量
```

<!-- PDF page 282 -->

`hybrid` 格式在前向传播中使用 E4M3（4 位指数、3 位尾数），在反向传播中使用 E5M2（5 位指数、2 位尾数），在范围与精度之间取得实践中表现良好的平衡。`--fp8-param-gather` 标志与分布式优化器配合时尤其有用：以 FP8 格式收集参数，可使 all-gather 的通信量减半。

FP8 需要硬件支持：NVIDIA H100、RTX 4090 或更新的 GPU，以及 Transformer Engine 1.1 或更高版本。如果具备这些硬件，加速效果相当可观：对大型矩阵乘法而言，速度通常是 BF16 的 1.5–2 倍。

### 什么时候需要 Megatron？

讨论了这么多张量并行、流水线并行、上下文并行和专家并行之后，一个自然的问题是：究竟什么时候才需要这些技术？答案取决于模型和硬件。

如果一个 Transformer 层能够轻松放进单个 GPU，而且计算速度足够快，就不需要 Megatron。状态分片（FSDP2 或 ZeRO）负责解决内存问题，数据并行负责扩展规模。在现代 GPU 上，大多数参数量低于 10B 的模型都属于这一类。

当遇到以下某个瓶颈时，就有必要使用 Megatron。第一，层的大小：如果隐藏维度为 16K 或更大，单个注意力层的权重矩阵可能无法放进一个 GPU，或者计算速度过慢。张量并行可以解决这个问题。第二，序列长度：如果训练使用 8K+ token 的上下文，激活内存会急剧增长，上下文并行或序列并行便不可或缺。第三，MoE 模型：专家并行是分布数百个专家的自然方式。第四，规模：当使用数百个 GPU 时，Megatron 优化后的通信模式所带来的效率收益会显著叠加。

如果这些情况都不适用——各层能放得下、序列长度适中、不使用 MoE，而且只在少量 GPU 上训练——单独使用状态分片就更简单，也已经足够。

### 实际训练配置

具体配置有助于巩固理解。以下示例基于真实的 Megatron 训练脚本。`pretrain_gpt.py` 脚本属于 Megatron-LM 仓库：

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git && cd Megatron-LM
```

该仓库在 `docs/` 中提供文档，在 `examples/` 中按模型组织示例脚本（例如 `examples/llama/`、`examples/gpt3/`、`examples/mixtral/`）。

**长上下文 LLaMA-3 8B（8 × 80GB GPU）：**

<!-- PDF page 283 -->

此配置在一个配备 8 个 GPU 的节点（A100-80GB、H100、H200 等）上，以 8K 上下文训练 LLaMA-3 8B 模型。

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 32 \
    --hidden-size 4096 \
    --ffn-hidden-size 14336 \
    --num-attention-heads 32 \
    --group-query-attention \
    --num-query-groups 8 \
    --seq-length 8192 \
    --tensor-model-parallel-size 1 \
    --context-parallel-size 2 \
    --sequence-parallel \
    --fp8-format hybrid \
    --fp8-param-gather \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --micro-batch-size 1 \
    --global-batch-size 128 \
    --max-position-embeddings 8192 \
    --mock-data \
    --bf16
```

模型架构标志定义了 LLaMA-3 8B 的结构。`--group-query-attention` 与 `--num-query-groups 8` 配合启用分组查询注意力（Grouped-Query Attention），让 32 个查询头共享 8 个 KV 头，显著减少 KV 缓存内存。对于并行配置，由于每一层都能放进一个 GPU，我们不使用张量并行（`--tensor-model-parallel-size 1`），而使用上下文并行（`--context-parallel-size 2`）将 8K 序列分布到 2 个 GPU 上。总共有 8 个 GPU，因此有效数据并行规模为 8 / (1 × 1 × 2) = 4；三个因子分别为张量、流水线（此处二者均为 1）和上下文并行度。这使得 `--global-batch-size 128` 对应每个数据并行副本 128 / 4 = 32 个样本，即每个梯度累积周期有 32 / `--micro-batch-size 1` = 32 个微批次。FP8 标志（`--fp8-format`、`--fp8-param-gather`）可在 Hopper 及更新的 GPU 上提供加速；对于 A100，应移除它们。对于 40GB GPU，可通过降低 `--num-layers`、`--hidden-size` 和 `--ffn-hidden-size` 来缩小模型。

**GPT-3 175B 规模（128 个 GPU）：**

<!-- PDF page 284 -->

此配置在 16 个节点（共 128 个 GPU）上扩展至 175B 参数，需要同时使用张量并行和流水线并行。

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 --nnodes=16 \
    pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 96 \
    --hidden-size 12288 \
    --num-attention-heads 96 \
    --seq-length 2048 \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 16 \
    --micro-batch-size 1 \
    --global-batch-size 1536 \
    --use-distributed-optimizer \
    --mock-data \
    --bf16
```

在这一规模下，隐藏维度为 12288 的单层可以受益于在节点内全部 8 个 GPU 上进行张量并行（`--tensor-model-parallel-size 8`）。96 层被分布到 16 个流水线阶段（`--pipeline-model-parallel-size 16`），每个阶段处理 6 层。有效数据并行度为 128 / (8 × 16) = 1，意味着所有 GPU 都专用于模型并行。较大的 `--global-batch-size 1536` 通过跨多个微批次的梯度累积实现。

**Mixtral 8x7B MoE（64 个 GPU）：**

此配置训练一个混合专家模型，将 8 个专家分布到 GPU 上。

<!-- PDF page 285 -->

<!-- 以下代码或输出跨原 PDF 第 284–285 页，合并列出。 -->

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 --nnodes=8 \
    pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 32 \
    --hidden-size 4096 \
    --num-experts 8 \
    --expert-model-parallel-size 8 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 4 \
    --moe-router-topk 2 \
    --moe-grouped-gemm \
    --moe-permute-fusion \
    --sequence-parallel \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --micro-batch-size 1 \
    --global-batch-size 256 \
    --mock-data \
    --bf16
```

MoE 专用标志定义了稀疏架构：`--num-experts 8` 在每个 MoE 层创建 8 个专家网络，`--expert-model-parallel-size 8` 将它们分布到专家并行组内的 GPU 上，每个 GPU 一个专家。`--moe-router-topk 2` 表示每个 token 被路由到 2 个专家。优化标志 `--moe-grouped-gemm` 和 `--moe-permute-fusion` 分别对专家计算进行批处理、融合 token 重排操作，以提高效率。流水线并行（`--pipeline-model-parallel-size 4`）将 32 层分布到 4 个阶段。由于专家并行已经分散了计算，张量并行度设置为 1。

### 使用 Megatron 的完整训练示例

为了将所有内容串联起来，我们来看如何实际运行一个 Megatron 训练作业。本章的 `code/train_megatron_mcore.py` 脚本展示了几个关键部分：初始化分布式状态、使用 `TransformerConfig` 创建模型、用 Megatron 的 `DistributedDataParallel` 封装模型，以及运行具有正确梯度同步的训练循环。

在配备 4 个 GPU 的单节点上运行：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 \
code/train_megatron_mcore.py
```

对于多节点训练，需要指定集群拓扑。在节点 0 上运行：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 --nnodes=2 \
    --node_rank=0 \
    --master_addr=node0 --master_port=29500 \
    code/train_megatron_mcore.py
```

在节点 1 上运行相同命令，但改为 `--node_rank=1`。脚本使用 Megatron Core 的 `GPTModel`，其中已经内置张量并行，因此不必手动实现列并行和行并行模式。Megatron 的 DDP 包装器通过优化后的通信重叠来处理梯度同步，分布式优化器则自动分片优化器状态。

<!-- PDF page 286 -->

对于既需要计算分片又需要充分进行状态分片的模型，可以添加以下标志，将 Megatron 的张量并行与 Megatron-FSDP 结合起来：

```bash
--use-megatron-fsdp \
--data-parallel-sharding-strategy optim_grads_params \
--tensor-model-parallel-size 4 \
--overlap-grad-reduce \
--overlap-param-gather
```

这种组合兼具二者的优点：张量并行将大型矩阵乘法拆分到多个 GPU，而 FSDP 沿数据并行维度对参数、梯度和优化器状态进行分片。重叠标志确保通信尽可能与计算并发进行。

还有一些优化值得在生产环境中启用。`--tp-comm-overlap` 使张量并行的 all-reduce 与计算重叠。`--sequence-parallel` 沿序列维度对 LayerNorm 和 Dropout 进行分片，以减少激活内存。`--calculate-per-token-loss` 优化变长序列的梯度缩放。

除这些标志外，Megatron 还提供多项高级功能。虚拟流水线并行（交错调度）让每个 GPU 处理多个不连续的阶段，从而减少流水线气泡。分布式检查点保存和加载分片模型状态的速度最高可达朴素 PyTorch 检查点的 50 倍，并支持重新分片：可以保存一次 64 GPU 运行的检查点，再在 128 个 GPU 上加载。CUDA graphs 捕获整个训练迭代，并以极低的 CPU 开销重放。激活重计算允许在需要时，于反向传播中选择性地重新计算激活，以计算换取内存。

## 混合并行实践

我们已经介绍了各项并行技术：ZeRO 的状态分片、Megatron 的张量并行和流水线并行、用于长序列的序列并行和上下文并行，以及用于 MoE 模型的专家并行。但真实训练系统很少只使用其中一种。一个 70B 模型可能同时在节点内使用张量并行、跨节点使用流水线并行，并使用 FSDP 对优化器状态进行分片。这些部分如何组合起来？

### 双轴视角

关键在于，状态分片与计算分片作用于两个正交的轴。状态分片（FSDP、ZeRO）解决内存冗余：每个 GPU 只存储一部分参数和优化器状态，而不是存储全部内容。计算分片（张量<!-- PDF page 287 -->并行、流水线并行）解决计算负载问题：由多个 GPU 分担工作，而不是让一个 GPU 计算整层。

这两个轴彼此独立。可以只进行状态分片而不进行计算分片（采用 ZeRO-3 的 7B 模型），也可以只进行计算分片而不进行状态分片（采用 TP=8 且完整复制参数的 70B 模型），或者二者兼用（采用 TP、PP 和 FSDP 的 405B 模型）。选择取决于所遇到的瓶颈。

### 构建混合配置

下面逐步说明如何配置一个在 8 个节点、共 64 个 GPU 上训练的 70B 模型。每个节点有 8 个通过 NVLink 连接的 GPU；节点之间通过 InfiniBand 连接。

首先是张量并行。模型的隐藏维度为 8192，每个注意力层都有大型权重矩阵。我们设置 TP=4，将每层计算拆分到节点内的 4 个 GPU。这需要高带宽通信（NVLink），因此将 TP 组限制在单个节点内。

接下来考虑流水线并行。模型有 80 层，即使采用 TP=4，存储所有层的激活仍然很困难。我们设置 PP=2，将模型拆分成两个流水线阶段，每个阶段 40 层。流水线通信（在阶段之间发送激活）的频率低于 TP 通信，因此能够容忍较慢的节点间 InfiniBand。

最后是数据并行。采用 TP=4、PP=2 时，每个“模型副本”使用 8 个 GPU。总共有 64 个 GPU，因此 DP=8：八个副本并行处理不同的微批次。我们启用 FSDP，将优化器状态分片到这 8 个副本，以减少每个 GPU 的内存占用。

计算关系为：GPU 总数 = TP × PP × DP = 4 × 2 × 8 = 64。从单个 GPU 的角度看，它存储 1/8 的优化器状态（FSDP），计算每层的 1/4（TP），并负责模型深度的 1/2（PP）。

### 为什么有效

这种分层方法之所以有效，是因为每项技术针对不同的约束。FSDP 消除了冗余的优化器状态存储，这对于 Adam 的动量和方差张量至关重要。张量并行使那些无法放入单个 GPU，或者在单个 GPU 上执行过慢的矩阵乘法成为可能。流水线并行通过限制同时活跃的层数，约束激活内存。每项技术都有代价（通信开销、流水线气泡），但只要针对正确的瓶颈应用，收益就会超过成本。

### 选择配置

决策过程应当循序渐进。从简单方案开始，仅在需要时增加复杂度。

<!-- PDF page 288 -->

如果模型的各层能放进单个 GPU 且计算高效，只使用状态分片（FSDP 或 ZeRO-3）。这是最简单的配置，适用于现代 GPU 上大多数参数量低于 10–15B 的模型。

如果各层对于单个 GPU 来说过大或过慢，就加入张量并行。将 TP 保持在节点内，以利用 NVLink。根据层的大小，TP=2、4 或 8 是常见选择。

如果模型很深，或者需要扩展到许多节点，就加入流水线并行。PP 会引入气泡，因此应在必要时使用，而不要默认启用。

如果序列长度是瓶颈（8K+ token），就启用序列并行或上下文并行。它们可按并行度成比例地降低激活内存。

如果训练的是 MoE 模型，专家并行能够自然地分布专家。对于专家层，EP 通常会取代 TP，因为各个专家本身就是独立的计算。

### 运维中的实际问题

混合并行增加了运维复杂度。张量并行组必须放置在具有高速互连的 GPU 上；把一个 TP 组跨节点放置会严重损害性能。流水线并行需要调节微批次数，以尽量减少气泡开销。检查点处理也更加复杂：TP=4、PP=2 配置产生的检查点，未经重新分片就无法直接加载到 TP=8、PP=1 的配置中。

调试也变得更加困难。某个缺陷可能只在特定并行配置下出现，因而难以复现。因此，应从满足需求的最简单配置起步，逐步增加并行维度。

### 性能优化最佳实践

有了能够运行的混合配置之后，还有几项优化可以显著提高吞吐量。

影响最大的是通信重叠。默认情况下，通信与计算按顺序发生：GPU 先计算，再通信，然后继续计算。启用重叠之后，后续计算进行的同时，通信在后台进行。Megatron 提供了多个重叠标志：

```bash
--overlap-grad-reduce          # 将梯度 all-reduce 与反向传播重叠
--overlap-param-gather         # 将参数收集与前向传播重叠
--tp-comm-overlap              # 重叠张量并行的 all-reduce
```

对于内存优化，序列并行沿序列维度对 LayerNorm 和 Dropout 进行分片，从而减少激活内存。分布式优化器将<!-- PDF page 289 -->优化器状态分片到数据并行 rank。激活重计算通过在反向传播时重新计算激活而非保存激活，以计算换取内存。

```bash
--sequence-parallel
--use-distributed-optimizer
--recompute-activations        # 内存受限时使用
```

根据通信特征，有几条拓扑配置原则：张量并行和专家并行的通信密集，应将其保持在 NVLink 域内（同一节点）。流水线并行能够容忍较高延迟，可以跨节点。长序列的上下文并行在节点内效果最佳，但必要时也可以扩展到节点之间。

### 配置模式

生产训练配置中呈现出几种模式。对于参数量低于 10B 的稠密模型，张量并行通常没有必要：各层能放进单个 GPU，因此状态分片（FSDP 或 ZeRO）处理内存问题，数据并行负责规模扩展。对于更大的稠密模型（70B+），张量并行对于大型矩阵乘法变得不可或缺，通常在节点内采用 TP=4 或 TP=8。当所需 GPU 数超过一个 TP 组所能容纳的数量时，流水线并行提供另一个扩展维度。

MoE 模型遵循不同的模式。专家并行自然地分布专家，对于专家层往往完全取代张量并行。Mixtral 风格的 8x7B 模型可以使用 EP=8（每个 GPU 一个专家），不使用张量并行，再通过流水线并行划分深度。

当序列长度主导内存用量时，就需要上下文并行。对于 8K+ token 序列，CP=2 或 CP=4 可将激活内存减半或减至四分之一，而不必引入完整模型并行的复杂度。

## 选择正确的策略

有这么多并行技术可供选择，应该如何决定使用哪一种？答案取决于具体约束：模型大小、层的大小、序列长度、可用硬件，以及训练的是稠密模型还是 MoE 模型。

<!-- PDF page 290 -->

### 决策框架

![图 5.9：并行策略决策树](assets/original/page-290-image-01.png)

*图 5.9：并行策略决策树。*

> 图中文字与分支说明：首先判断“模型大小 < 10B？”：是 → “DDP 或 ZeRO-1（最简单、最快）”；否 → 判断“模型大小 < 50B？”。此处是 → “ZeRO-2 或 FSDP2（对梯度分片）”；否 → 判断“单层能放进一个 GPU 吗？”。单层能放入时 → “ZeRO-3 或 FSDP2（完整状态分片）”；不能放入时 → 判断“序列长度 >= 8K？”。长序列分支是 → “FSDP2 + TP + CP（长序列）”；否 → 判断“模型大小 < 200B？”。此处是 → “FSDP2 + TP（50B–200B 模型）”；否 → 判断“多个节点？”。多节点分支是 → “FSDP2 + TP + PP（多节点扩展）”；否 → 判断“MoE 模型？”。MoE 分支是 → “FSDP2 + TP + EP（MoE 模型）”；否 → “FSDP2 + TP + PP（单节点，>200B）”。

图 5.9 提供了可视化指南。决策过程从最简单的问题开始：使用标准数据并行时，模型能否放入单个 GPU？如果可以，就使用 DDP，它最简单、也最高效。如果不行，下一个问题是单层能否放进单个 GPU。如果各层能放下而整个模型放不下，状态分片（FSDP2 或 ZeRO-3）就是答案。如果单个<!-- PDF page 291 -->层过大，就需要计算分片（张量并行）。在此基础上，流水线并行、上下文并行和专家并行等额外维度用于解决特定瓶颈。

### 理解权衡

各项技术在内存节省与通信开销之间采取不同的权衡。DDP 复制所有内容，通信效率最高，但不节省内存。ZeRO-1 只分片优化器状态，以极小的开销将内存占用大致减半。ZeRO-2 增加梯度分片，ZeRO-3 则分片所有内容，使内存占用随 GPU 数量增加而近乎线性缩减，但需要在每层计算之前执行 all-gather。

张量并行分片的是计算，而不只是存储。它按 TP 并行度成比例地减少每个 GPU 的内存占用和计算量，但要求每层内部进行高带宽通信（all-reduce）。因此，TP 最适合在节点内运行，利用 NVLink 提供带宽。

流水线并行按深度而非宽度分片。它会引入流水线气泡（空闲时间），但能够容忍延迟更高的通信，因此适合跨节点扩展。

### 具体的内存示例

为了更具体地说明，考虑一个使用 Adam 优化器、参数量为 70B 的模型。在 FP16 下，参数占用 140GB，梯度再占用 140GB，Adam 的优化器状态（FP32 主权重、动量、方差）占用 840GB，总计超过 1TB。

在 8 个 GPU 上使用 DDP 时，每个 GPU 都存储全部 1TB+ 内容。采用 ZeRO-1 时，优化器状态被分片：每个 GPU 存储 140GB 参数 + 140GB 梯度 + 105GB 优化器状态 = 385GB。采用 ZeRO-3 时，所有内容都被分片：每个 GPU 总共存储约 140GB（每种组成部分的 1/8）。内存随 GPU 数量线性缩放：增加 GPU，就能降低每个 GPU 的内存占用。

代价在于通信。ZeRO-3 必须在每层计算前对参数执行 all-gather，并在之后对梯度执行 reduce-scatter。对于层计算量相对于通信延迟较小的模型，这种开销可能很大。对于每层计算量可观的大模型，开销得到摊薄，ZeRO-3 的效果就很好。

## 总结

本章介绍了两种互补的方法，用于将模型训练扩展到超出单个 GPU 容量的规模。

状态分片（ZeRO、FSDP2）通过将参数、梯度和优化器状态分布到多个 GPU，消除内存冗余。ZeRO 的逐级阶段——从只对优化器分片（Stage 1），到完整参数分片（Stage 3）——允许你用通信<!-- PDF page 292 -->开销换取内存节省。ZeRO-Offload 和 ZeRO-Infinity 等扩展，在 GPU 显存耗尽时将数据转移到 CPU 内存和 NVMe，但会牺牲吞吐量。ZeRO++ 通过量化和分层分区优化多节点通信。

计算分片（Megatron）解决的是另一个问题：单层对单张 GPU 而言过大或过慢。张量并行将层内矩阵乘法拆分到多个 GPU；流水线并行将模型深度分布到不同流水线阶段；上下文并行和序列并行通过分片激活处理长序列；专家并行则自然地分布 MoE 专家。

关键在于这些方法彼此正交。状态分片减少内存冗余，计算分片减少每张 GPU 的计算负担。现代大规模训练会结合两者：节点内使用张量并行，利用 NVLink 提供的带宽；节点间使用流水线并行，容忍通信延迟；通过状态分片高效利用优化器内存。

决策框架是逐步增加复杂度。从能满足需求的最简单方案开始：对于低于 30B 参数的模型，通常仅状态分片即可。当层成为瓶颈时，加入张量并行；模型很深或需要多节点扩展时，加入流水线并行；序列很长时，加入上下文并行；MoE 模型则加入专家并行。每个维度都会增加复杂度，所以仅在需要时才添加。

至此，我们一直聚焦分布式训练，但训练只是问题的一半。模型训练完成后，还需要高效提供服务。本书下一部分转向分布式推理：如何大规模运行大模型、处理高吞吐工作负载，以及在生产环境中提供模型服务。

## 代码摘要

- `deepspeed.initialize()`：使用 ZeRO 配置初始化 DeepSpeed engine。
- `deepspeed.DeepSpeedEngine`：用于模型训练的 DeepSpeed engine 包装器。
- `megatron.core.parallel_state`：Megatron 并行状态管理。
- `megatron.core.tensor_parallel`：Megatron 张量并行工具。
- `megatron.core.pipeline_parallel`：Megatron 流水线并行工具。
- `deepspeed.zero.Init()`：DeepSpeed ZeRO 初始化上下文管理器。
- `deepspeed.zero.OffloadOptimizerConfig`：ZeRO-Offload 配置。
- `deepspeed.zero.OffloadParamConfig`：ZeRO-Infinity 参数卸载配置。

<!-- PDF page 293 -->

- `megatron.model.parallel.layers.ColumnParallelLinear`：用于张量并行的列并行线性层。
- `megatron.model.parallel.layers.RowParallelLinear`：用于张量并行的行并行线性层。

## 有用链接

### DeepSpeed 与 ZeRO

- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（2020）：<https://arxiv.org/abs/1910.02054>
- ZeRO-Offload: Democratizing Billion-Scale Model Training（2021）：<https://arxiv.org/abs/2101.06840>
- ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning（2021）：<https://arxiv.org/abs/2104.07857>
- ZeRO++: Extremely Efficient Collective Communication for Giant Model Training（2023）：<https://arxiv.org/abs/2306.10209>
- DeepSpeed 文档：<https://www.deepspeed.ai/>
- DeepSpeed GitHub：<https://github.com/microsoft/DeepSpeed>

### Megatron-LM

- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism（2019）：<https://arxiv.org/abs/1909.08053>
- Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM（2021）：<https://arxiv.org/abs/2104.04473>
- Reducing Activation Recomputation in Large Transformer Models（2023）：<https://arxiv.org/abs/2205.05198>
- Megatron-LM GitHub：<https://github.com/NVIDIA/Megatron-LM>
- Megatron Core 文档：<https://docs.nvidia.com/megatron-core/>

### 集成框架

- Colossal-AI：<https://colossalai.org/>
- NVIDIA NeMo：<https://docs.nvidia.com/nemo-framework/>

<!-- PDF page 294 -->

### 研究

- Arctic Long Sequence Training: Scalable Training for Multi-Million Token Sequences（2025）：<https://arxiv.org/abs/2507.19845>
- SuperOffload: Large-Scale LLM Training on Superchips（2025）：<https://arxiv.org/abs/2502.19811>
- ZenFlow: Stall-Free Offloading Engine（2025）：<https://arxiv.org/abs/2502.07846>
- DeepCompile: Compiler Optimization for Distributed Training（2025）：<https://arxiv.org/abs/2505.11432>
- Universal Checkpointing for Large-Scale Training（2024）：<https://arxiv.org/abs/2503.15758>
- Ring Attention with Blockwise Transformers for Near-Infinite Context（2024）：<https://arxiv.org/abs/2310.01889>
- DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models（2023）：<https://arxiv.org/abs/2309.14509>

## 参考资料

1. Rajbhandari 等，"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"（2020）。<https://arxiv.org/abs/1910.02054>
2. Shoeybi 等，"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"（2019）。<https://arxiv.org/abs/1909.08053>
3. Wang 等，"ZeRO++: Extremely Efficient Collective Communication for Giant Model Training"（2023）。<https://arxiv.org/abs/2306.10209>。每次前向传播都需要 all-gather 来重建参数；每次反向传播也一样，并额外使用 reduce-scatter 处理梯度。对于多节点集群上的大模型，这些通信可能占据训练耗时的主要部分。
4. Shoeybi 等，"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"，arXiv:1909.08053，2019。<https://arxiv.org/abs/1909.08053>
5. Narayanan 等，"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"，SC 2021。<https://arxiv.org/abs/2104.04473>
6. Huang 等，"GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism"，NeurIPS 2019。<https://arxiv.org/abs/1811.06965>

<!-- PDF page 295 -->

7. Korthikanti 等，"Reducing Activation Recomputation in Large Transformer Models"，MLSys 2023。<https://arxiv.org/abs/2205.05198>
8. Liu 等，"Ring Attention with Blockwise Transformers for Near-Infinite Context"，ICLR 2024。<https://arxiv.org/abs/2310.01889>
9. Jacobs 等，"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"，arXiv 2023。<https://arxiv.org/abs/2309.14509>
10. DeepEP 是 DeepSeek 开源的专家并行通信库。<https://github.com/deepseek-ai/DeepEP>
11. Colossal-AI：<https://colossalai.org/>
12. Colossal-AI 的 Gemini 异构内存管理器，不是 Google 的 Gemini：<https://colossalai.org/docs/advanced_tutorials/meet_gemini/>
13. NVIDIA Megatron Core，"Megatron-FSDP"。<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/megatron_fsdp.html>

## 练习

### 比较 ZeRO 各阶段

实现基准测试，在相同模型上比较 DeepSpeed ZeRO 阶段 1、2 和 3。

要求：

- 训练一个 7B 参数模型，GPU 受限时可使用更小模型。
- 测试 ZeRO Stage 1，即优化器状态分区。
- 测试 ZeRO Stage 2，进一步加入梯度分区。
- 测试 ZeRO Stage 3，再加入参数分区。
- 对每个阶段测量每个设备的 GPU 显存峰值、训练吞吐量（token／秒）和通信开销。
- 生成比较表和内存用量分解。

测试你的实现，代码跨原 PDF 第 295–296 页：

<!-- PDF page 296 -->

```python
import deepspeed
import torch

def benchmark_zero_stage(model, stage: int, num_steps: int = 100):
    """对指定ZeRO阶段进行基准测试。"""
    ds_config = {
        "train_batch_size": 32,
        "zero_optimization": {
            "stage": stage,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
        },
        "bf16": {"enabled": True},
    }
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config=ds_config,
    )
    # 对训练进行基准测试
    memory, throughput = run_training(model_engine, num_steps)
    return memory, throughput

# 比较各阶段
results = {}
for stage in [1, 2, 3]:
    model = create_model()  # 每个阶段创建新模型
    memory, throughput = benchmark_zero_stage(model, stage)
    results[f"ZeRO-{stage}"] = {"memory_gb": memory, "throughput": throughput}
print("Stage | Memory (GB) | Throughput (tok/s)")
for name, metrics in results.items():
    print(f"{name} | {metrics['memory_gb']:.1f} | {metrics['throughput']:.1f}")
```

### 实现 CPU 卸载

配置并测试 DeepSpeed ZeRO-Offload，用于训练超过 GPU 显存容量的模型。

要求：

- 配置带 CPU 卸载的 ZeRO Stage 3。
- 测试优化器状态卸载。

<!-- PDF page 297 -->

- 测试参数卸载。
- 测量最大可训练模型大小、相对于纯 GPU 方案的训练吞吐量、CPU 内存使用量和 PCIe 带宽利用率。

测试你的实现，代码跨原 PDF 第 297–298 页：

<!-- PDF page 298 -->

```python
import deepspeed
# 带完整CPU卸载的ZeRO-3
offload_config = {
    "train_batch_size": 8,
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True,
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": True,
        },
        "overlap_comm": True,
        "contiguous_gradients": True,
    },
    "bf16": {"enabled": True},
}
# 测试逐渐增大的模型
model_sizes = ["1B", "3B", "7B", "13B"]
for size in model_sizes:
    try:
        model = create_model(size)
        engine, _, _, _ = deepspeed.initialize(model=model, config=offload_config)
        # 测量内存与吞吐量
        gpu_mem = torch.cuda.max_memory_allocated() / 1e9
        cpu_mem = get_cpu_memory_usage()
        throughput = benchmark_throughput(engine, num_steps=10)
        print(f"{size}: GPU={gpu_mem:.1f}GB, CPU={cpu_mem:.1f}GB, {throughput:.1f} tok/s")
    except RuntimeError as e:
        print(f"{size}: OOM - {e}")
        break
```

### 实现张量并行

实现简化的张量并行线性层，理解 Megatron 风格的并行方式。

要求：

- 类签名：

```python
class ColumnParallelLinear(nn.Module):
    """采用列并行的线性层。"""
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

class RowParallelLinear(nn.Module):
    """采用行并行的线性层。"""
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
```

- 列并行：在 rank 之间切分输出特征。
- 行并行：在 rank 之间切分输入特征。
- 为行并行输出实现 AllReduce。
- 与标准线性层比较，验证正确性。

<!-- PDF page 299 -->

测试你的实现：

```python
import torch
import torch.distributed as dist
# 创建并行层
world_size = dist.get_world_size()
rank = dist.get_rank()
col_linear = ColumnParallelLinear(1024, 4096, world_size, rank).cuda()
row_linear = RowParallelLinear(4096, 1024, world_size, rank).cuda()
# 测试前向传播
x = torch.randn(32, 1024).cuda()
y = col_linear(x)  # 形状：(32, 4096 // world_size)
z = row_linear(y)  # AllReduce后形状：(32, 1024)
print(f"Rank {rank}: input={x.shape}, after col={y.shape}, after row={z.shape}")
# 验证正确性：收集输出并与标准线性层比较
```

### 实现流水线并行

创建一个使用 micro-batch 的简单流水线并行训练循环。

要求：

- 将模型拆分为 N 个流水线阶段。
- 实现 1F1B（一次前向、一次反向）调度。
- 处理 micro-batch 累积。
- 测量流水线气泡开销。
- 与数据并行基线比较。

测试你的实现，代码跨原 PDF 第 299–300 页：

<!-- PDF page 300 -->

```python
class PipelineStage(nn.Module):
    """一个流水线阶段。"""
    def __init__(self, layers: nn.ModuleList, stage_id: int):
        super().__init__()
        self.layers = layers
        self.stage_id = stage_id

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class PipelineParallel:
    def __init__(self, model: nn.Module, num_stages: int, num_microbatches: int):
        self.stages = self.split_model(model, num_stages)
        self.num_microbatches = num_microbatches

    def split_model(self, model, num_stages) -> list:
        """将模型拆分为流水线阶段。"""
        pass

    def forward_backward(self, batch):
        """执行1F1B调度。"""
        pass

# 测试流水线并行
model = create_transformer(num_layers=24)
pp = PipelineParallel(model, num_stages=4, num_microbatches=8)
batch = torch.randn(64, 512, 1024).cuda()
loss = pp.forward_backward(batch)
print(f"Pipeline loss: {loss.item():.4f}")
```

### 配置混合并行

设置结合数据并行、张量并行和流水线并行的训练配置。

要求：

- 配置 3D 并行，即 DP × TP × PP。
- 示例：8 张 GPU，DP=2、TP=2、PP=2。
- 验证进程组设置正确。
- 测量相对于单一维度并行的扩展效率。
- 记录各个维度的通信模式。

测试你的实现，代码跨原 PDF 第 300–301 页：

<!-- PDF page 301 -->

```python
import torch.distributed as dist

def setup_3d_parallelism(world_size: int, dp: int, tp: int, pp: int):
    """设置3D并行的进程组。"""
    assert dp * tp * pp == world_size, "DP × TP × PP must equal world_size"
    rank = dist.get_rank()
    # 计算在三维网格中的位置
    dp_rank = rank // (tp * pp)
    tp_rank = (rank // pp) % tp
    pp_rank = rank % pp
    # 创建进程组
    # 数据并行组：TP和PP位置相同
    # 张量并行组：DP和PP位置相同
    # 流水线并行组：DP和TP位置相同
    return dp_rank, tp_rank, pp_rank, dp_group, tp_group, pp_group

# 使用8张GPU测试：DP=2、TP=2、PP=2
dp_rank, tp_rank, pp_rank, dp_group, tp_group, pp_group = setup_3d_parallelism(
    world_size=8, dp=2, tp=2, pp=2
)
print(f"Rank {dist.get_rank()}: DP={dp_rank}, TP={tp_rank}, PP={pp_rank}")
print(f"DP group size: {dist.get_world_size(dp_group)}")
print(f"TP group size: {dist.get_world_size(tp_group)}")
print(f"PP group size: {dist.get_world_size(pp_group)}")
```

> 译注：原书仅以注释提示创建进程组，并未定义返回的 `dp_group`、`tp_group`、`pp_group`；这里保留练习的不完整实现，不代为补全。

## 预期学习成果

完成这些练习后，你应该能够：

- 比较并选择适合自己工作负载的 ZeRO 阶段。
- 配置 CPU 卸载，在 GPU 显存有限时训练大模型。
- 理解张量并行并实现并行线性层。
- 实现具有高效调度的流水线并行。
- 配置混合 3D 并行，尽可能扩大规模。
- 分析不同并行策略的通信模式。

<!-- PDF page 302 -->

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按照页面步骤操作。

![原书资源解锁二维码](assets/original/page-302-image-01.png)

![立即解锁（UNLOCK NOW）](assets/original/page-302-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

<!-- PDF page 303 -->

<!-- 原PDF此页为空白，已实际查看源页渲染确认，保留物理页标。 -->


<a id="chapter-06"></a>

<!-- Status: PASS (source-fidelity review; no GPU execution) -->
<!-- PDF page 304 -->

# 第6章 分布式推理与 vLLM

以高吞吐量、低延迟大规模提供大语言模型服务

> 推理就是新的 Web 应用。
>
> Clayton Coleman，Google 杰出工程师

## 从训练到推理

前几章介绍了如何跨多个 GPU 训练大型模型：使用 ZeRO 和 FSDP 对状态进行分片，以及使用 Megatron 的张量并行和流水线并行对计算进行分片。但训练只是问题的一半。模型训练完成后，还需要将它作为服务提供给用户，而提供服务会带来一组截然不同的挑战。

训练以吞吐量为优化目标：在长时间训练运行中摊销开销，让每秒处理的 token 尽可能多。推理则要同时优化延迟和吞吐量：用户期望在毫秒级时间内获得响应，同时系统必须处理数千个并发请求。训练使用固定的批大小；推理必须处理在不可预测的时刻到达、长度各不相同的请求。训练可以保存检查点并重新启动；推理则必须始终可用。

两者的内存特性也有根本区别。训练期间，内存主要由优化器状态（动量、方差）和激活检查点占用。推理期间没有优化器状态，内存主要由模型权重和 KV 缓存占用。KV 缓存存储先前 token 的键值对，以避免在自回归生成时重复计算。对于长序列，KV 缓存的大小可能超过模型权重。

本章介绍 vLLM，这款推理引擎让 PagedAttention 和连续批处理成为生产环境 LLM 服务的标准做法。我们将探讨 PagedAttention 如何

<!-- PDF page 305 -->

彻底改变 KV 缓存管理方式，连续批处理如何在请求陆续到达和完成时保持 GPU 忙碌，以及分布式推理模式如何让你提供超出单个 GPU 显存容量的模型服务。

## vLLM 简介

2023 年，加州大学伯克利分校的研究人员着手构建更好的 LLM 服务系统时，面对一个根本问题：为什么现有系统会浪费如此多的 GPU 显存？对这个问题的回答促使他们创建了 vLLM（virtual Large Language Model，虚拟大语言模型），这款推理引擎彻底改变了我们看待 KV 缓存管理的方式。

其关键洞见是：传统服务系统把 KV 缓存当作一个整体大块，为每个请求分配连续内存，然后寄希望于一切顺利。这种借鉴自训练框架的方法并不适合推理，因为推理请求的到达时间不可预测，长度差异极大，完成时间也各不相同。vLLM 的突破在于把操作系统概念，具体来说是虚拟内存和分页，应用于 KV 缓存管理。由此诞生的 PagedAttention 将在本章后文详细讨论。

如今，vLLM 已成为 LLM 服务事实上的标准，为从初创企业到超大规模云服务商的各类公司的生产部署提供支持。它兼具高吞吐量、内存效率和易用性，是理解分布式推理的良好起点。

### 前提条件

vLLM 运行于 Linux，需要 Python 3.10 或更高版本。你需要一块支持 CUDA 的 NVIDIA GPU；虽然 vLLM 也支持 AMD GPU 和其他加速器，但 NVIDIA 仍是最常见的部署目标。请确保安装了兼容的 CUDA 版本；vLLM 的 pip 包通常会捆绑所需的 CUDA 运行时，但匹配的驱动程序必不可少。

### 安装

vLLM 可以通过多种方式安装。Docker 是无需在本地安装依赖即可试用 vLLM 的最快方式。

#### Docker 设置

Docker 提供了最快的 vLLM 入门方式，无需在本地安装依赖。预构建镜像可从 [vLLM 的 Docker Hub 页面](https://hub.docker.com/r/vllm/vllm-openai) 获取。

<!-- PDF page 306 -->

vLLM 支持广泛的模型架构。对于文本生成，可以使用 `facebook/opt-125m` 等基础模型搭配 `/v1/completions` 端点，也可以使用 `Qwen/Qwen2.5-0.5B-Instruct` 等经过指令微调的聊天模型搭配 `/v1/chat/completions` 端点。vLLM 还支持嵌入模型和多模态模型；支持的架构完整列表见官方文档。[1]

vLLM 服务器公开与 OpenAI 兼容的 API，提供文本补全、聊天补全、嵌入等端点。包含详细说明和用法示例的完整端点列表见附录“与 OpenAI 兼容的 API 端点”一节。

#### 拉取最新镜像

拉取最新的 Docker 镜像。该镜像约需 8GB 磁盘空间。

```bash
docker pull vllm/vllm-openai:latest
```

#### 运行 Docker 容器

Docker 镜像会运行一个与 OpenAI 兼容的服务器。要提供 `facebook/opt-125m` 这样的基础模型服务，请运行：

```bash
docker run --runtime nvidia --gpus all \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface --env "HF_TOKEN=$HF_TOKEN" \
  -p 8000:8000 --ipc=host vllm/vllm-openai:latest \
  facebook/opt-125m
```

以下是一些适合学习使用的小型模型：

| HF 中的模型名称 | 模型类型 | 参数量 |
| --- | --- | --- |
| `facebook/opt-125m` | 基础模型 | 125M |
| `Qwen/Qwen2.5-0.5B-Instruct` | 聊天／指令模型 | 0.5B |
| `meta-llama/Llama-3.2-1B-Instruct` | 聊天／指令模型 | 1B |
| `meta-llama/Llama-3.2-1B` | 基础模型 | 1B |
| `microsoft/Phi-tiny-MoE-instruct` | MoE／指令模型 | 约 500M（激活参数） |

<!-- PDF page 307 -->

（续表）

| HF 中的模型名称 | 模型类型 | 参数量 |
| --- | --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | 嵌入模型 | 22M |

要使用其中任一模型，请替换 Docker 命令中的模型名称：

```bash
... vllm/vllm-openai:latest <MODEL_NAME>
```

例如：

```bash
... vllm/vllm-openai:latest meta-llama/Llama-3.2-1B-Instruct
```

`--runtime nvidia --gpus all` 标志用于启用 GPU 访问。要使用特定 GPU，可将 `--gpus all` 替换为 `--gpus '"device=0"'`（单个 GPU）或 `--gpus '"device=0,1"'`（多个 GPU）。也可以设置 `--env "CUDA_VISIBLE_DEVICES=0,1"`，限制可见的 GPU。

`-v $HOME/.cache/huggingface:/root/.cache/huggingface` 卷挂载将本地 Hugging Face 缓存与容器共享，避免重复下载模型。容器路径 `/root/.cache/huggingface` 假定容器以 root 身份运行。如果容器使用其他用户，请调整此路径，或设置 `HF_HOME` 环境变量来自定义缓存位置。

`--ipc=host` 标志允许容器访问宿主机的共享内存，PyTorch 在张量并行推理期间利用它高效共享数据。

模型名称作为位置参数放在镜像标签之后。还可以在模型名称后追加其他 vLLM 引擎参数。

#### 验证设置

容器运行后，可以通过一系列 API 调用验证其是否正常工作。vLLM 服务器公开与 OpenAI 兼容的 REST API，因此可以使用熟悉的端点和请求格式。首先检查服务器是否健康且能够响应：

```bash
curl http://localhost:8000/health
```

也可以列出可用模型，确认服务器正在提供哪个模型的服务：

```bash
curl http://localhost:8000/v1/models
```

<!-- PDF page 308 -->

要测试实际推理，请尝试一个简单的文本补全请求。`/v1/completions` 端点接受提示词并生成续写文本：

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "facebook/opt-125m", "prompt": "The result of 1+1 is", "max_tokens": 3}'
```

对于聊天类模型（为对话交互设计的指令微调模型），应改用 `/v1/chat/completions` 端点。该端点接受包含角色（`system`、`user`、`assistant`）的消息列表，而不是原始提示词：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'
```

如果需要确定性输出（对于相同输入，每次得到相同结果），请设置 `"temperature": 0` 以启用贪心采样，这种方法始终选择概率最高的 token：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0
  }'
```

<!-- PDF page 309 -->

> **注意（原书）**：设置 `temperature=0` 会启用贪心采样，但由于调度和批处理优化，vLLM 默认不保证完全可复现。要获得完全确定的结果，可能需要设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，或启用批次不变性（参见 vLLM 的可复现性文档）。

vLLM 还通过 `/v1/embeddings` 端点支持嵌入模型，将文本转换为稠密向量表示，可用于语义搜索和检索应用：

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "input": "This is a test sentence"
  }'
```

### 通过包管理器安装和运行（uv、conda、pip）

如果不想使用 Docker，可以直接在 Python 环境中安装 vLLM。有多种包管理器可供选择，各有优势。

#### 方法1：使用 uv（推荐）

uv 包管理器是现代、快速的 pip 替代方案，能更高效地处理依赖解析。如果尚未安装，可通过一条命令获取：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

安装后，创建新的 Python 环境并安装 vLLM：

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
```

`--torch-backend=auto` 标志尤其有用，因为它会自动检测 CUDA 驱动版本并选择合适的 PyTorch 软件包索引。如果需要特定 CUDA 版本，可以显式指定，例如用 `--torch-backend=cu126` 指定 CUDA 12.6。对于无需创建永久环境的快速

<!-- PDF page 310 -->

一次性命令，`uv run` 提供了一种方便的替代方式：

```bash
uv run --with vllm vllm --help
```

#### 方法2：使用 conda

如果已经使用 conda 管理环境，可以为 vLLM 创建专用环境：

```bash
conda create -n vllm-env python=3.12 -y
conda activate vllm-env
pip install --upgrade uv
uv pip install vllm --torch-backend=auto
```

请注意，即使在 conda 环境中，我们仍建议使用 uv 完成实际的软件包安装，因为它能更可靠地处理 vLLM 的复杂依赖。

#### 方法3：直接使用 pip

对于传统的 Python 配置，可以使用 pip 和标准虚拟环境：

```bash
python3.12 -m venv vllm-env
source vllm-env/bin/activate
pip install vllm
```

> **注意（原书）**：直接使用 pip 时，请确保安装的 PyTorch 版本与 CUDA 版本正确匹配。版本不匹配可能导致难以理解的运行时错误。

#### 验证安装

无论选择哪种安装方式，都应检查版本并测试命令行接口，验证 vLLM 是否已正确安装：

```bash
python -c "import vllm; print(vllm.__version__)"
vllm --help
```

<!-- PDF page 311 -->

### 从本地源码编译、安装和运行

对于希望修改 vLLM 源码或需要尚未发布的最新功能的开发者，从源码构建是合适的方式。克隆仓库并以可编辑模式安装：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
```

要配置包含测试和代码检查工具的完整开发环境，请使用 `dev` 附加依赖：

```bash
pip install -e ".[dev]"
```

> **注意（原书）**：从源码构建需要具备全部构建依赖（包括 CUDA 工具包和 C++ 编译器），耗时明显长于通过包管理器安装。这种方式主要面向贡献者和高级用户。

### 离线推理

安装 vLLM 后，可以通过简单的离线推理示例进行测试。下面的脚本（`code/offline_inference.py`）展示了基本用法：指定模型名称创建 `LLM` 实例，配置采样参数，再将提示词传入 `generate()`：

```python
from vllm import LLM, SamplingParams

# 初始化模型
llm = LLM(model="facebook/opt-125m")

# 定义提示词和采样参数
prompts = ["Hello, my name is", "The capital of France is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# 生成输出
outputs = llm.generate(prompts, sampling_params)

# 打印结果
for output in outputs:
    print(f"Prompt: {output.prompt!r}")
    print(f"Generated: {output.outputs[0].text!r}")
```

<!-- PDF page 312 -->

<!-- 上一代码块的最后两行原位于PDF第312页页首；为保持完整、可复制的Python代码，合并于同一代码块。 -->

使用以下命令运行脚本：

```bash
python code/offline_inference.py
```

### 在线推理

启动与 OpenAI 兼容的 API 服务器：

```bash
# 使用聊天模型启动服务器
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

在另一个终端中测试服务器：

```bash
# 列出可用模型
curl http://localhost:8000/v1/models

# 测试聊天补全（适用于指令微调模型）
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ]
    }'

# 测试文本补全（适用于基础模型）
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
        "prompt": "The result of 1+1 is",
        "max_tokens": 3
    }'
```

> **译注（原书示例前提）**：这里启动的是 Qwen 聊天模型，而最后一个请求指定了 `facebook/opt-125m`；原书在同一测试块中列举两种模型的请求，没有在两者之间给出切换所服务模型的命令。上文 Docker 验证示例也分别指定了不同类型的模型。此处保留原命令，不表示单个已启动的 Qwen 服务会同时提供这些其他模型。

<!-- PDF page 313 -->

## KV 缓存

上一节展示了 vLLM 如何提供运行推理的高级接口。但是，LLM 推理与其他深度学习工作负载的根本区别是什么？答案在于文本生成的自回归特性，以及一种称为 KV 缓存的关键优化。

语言模型生成文本时，不会一次性产生全部输出。它每次生成一个 token，每个新 token 都依赖于此前的所有 token。这种顺序依赖带来了独特的计算挑战：如果不进行精心优化，模型每生成一个 token 都需要重新处理整个序列历史。KV 缓存正是解决这一问题的方法：它存储中间计算结果，以便复用，而不必重新计算。

对于从事大规模 LLM 推理的任何人而言，理解 KV 缓存都至关重要。它解释了为什么生成过程中的瓶颈往往是内存，而不是计算；解释了为什么 PagedAttention 等技术（后文将介绍）能够大幅提升吞吐量；也是理解张量并行等分布式推理策略如何影响内存需求的基础。

首先，让我们考察使 KV 缓存既必要又可行的模型架构。

<!-- PDF page 314 -->

### 仅解码器 Transformer 架构

![图6.1：仅解码器 Transformer](assets/original/page-314-image-01.png)

图6.1：仅解码器 Transformer。

图中标签：Input (prompt)＝输入（提示词）；Input Embedding＝输入嵌入；Positional Encoding＝位置编码；Block 1＝第1个模块；Masked Multi-Head Attention＝掩码多头注意力；Add & Norm＝相加与归一化；Feed Forward＝前馈网络；Block 2 ... N＝第2至第N个模块；Linear＝线性层；Softmax＝Softmax；Output Probability (next token)＝输出概率（下一个 token）。图中的加号表示将位置编码与输入嵌入相加，跨越子层的箭头表示残差连接。

在深入 KV 缓存之前，先明确我们讨论的架构。现代大语言模型，如 GPT、LLaMA、Qwen 及其变体，都共享一种设计：仅解码器 Transformer。这种架构在自回归语言建模中表现出色；其目标是给定此前的所有 token，预测下一个 token。

仅解码器 Transformer 由一叠相同的层组成，7B 模型通常有32层，更大的模型则有80层以上。每层包含两个主要组件：具有因果掩码的自注意力子层

<!-- PDF page 315 -->

和前馈网络（FFN）。残差连接和层归一化将这些组件串联起来，确保训练与推理的稳定性。

自注意力机制是发挥关键作用的地方，也正是 KV 缓存必不可少的地方。注意力通过三个学习得到的线性投影变换输入：查询（Query，Q）、键（Key，K）和值（Value，V）。对于位置 $i$ 处的每个 token，模型计算：

$$
Q_i = x_i \times W_Q,\quad K_i = x_i \times W_K,\quad V_i = x_i \times W_V
$$

其中，$x_i$ 是 token 嵌入（或上一层的隐藏状态），$W_Q$、$W_K$、$W_V$ 是学习得到的权重矩阵。直观地说，Query 表示“我在寻找什么？”，Key 表示“我包含什么？”，Value 表示“我提供什么信息？”。随后，注意力机制计算：

![原书注意力公式：Q与K转置的乘积除以根号dk，经softmax后乘以V](assets/original/page-315-image-01.png)

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{Q\times K^T}{\sqrt{d_k}}\right)\times V
$$

上式中，Attention 为注意力，softmax 为归一化指数函数，$K^T$ 为 $K$ 的转置，$d_k$ 为键向量的维度。

$Q\times K^T$ 项计算所有 token 对之间的相似度分数，即此前的每个 token 与当前 token 有多大关联。softmax 将这些分数归一化为概率分布，再用所得结果对 Value 向量加权。缩放因子 $\sqrt{d_k}$ 防止点积过大，否则会将 softmax 推入梯度消失的区域。

![原书行内缩放因子：根号dk](assets/original/page-315-image-02.png)

行内公式中文说明：根号 $d_k$，在上述注意力公式中作为除数。

对于自回归生成，我们在 softmax 之前应用因果掩码，将未来位置的注意力分数设为 $-\infty$。这样，在预测第 $i$ 个 token 时，模型只能关注 token $0,1,\ldots,i-1$，无法“偷看”生成过程中尚不存在的未来 token。

图6.1展示了一种典型的仅解码器架构。每层包含两个子层：带掩码的多头自注意力机制，以及逐位置前馈网络（FFN）。掩码注意力确保位置 $i$ 只能关注位置 $\le i$，从而保证自回归特性。FFN 通常将隐藏维度扩展为4倍（或像 LLaMA 等现代架构那样使用 SwiGLU，扩展约2.7倍），应用非线性变换，再投影回原维度。残差连接和层归一化使训练更稳定。请注意，此图沿用原始 Transformer 的“Add & Norm”顺序；GPT 和 LLaMA 等现代 LLM 使用“Pre-Norm”（在注意力／FFN 之前进行归一化）来获得更好的训练稳定性。

> **译注（原书表述）**：本页先说“预测第 $i$ 个 token”只能看到 $i-1$ 及以前的位置，后又说“位置 $i$”可关注 $i$ 及以前的位置。两处分别涉及预测目标编号与输入位置编号，原书未明确说明编号的对应关系，译文保留其写法。原文末段的 “projects ack” 为明显缺字，按上下文译为“投影回原维度”。

<!-- PDF page 316 -->

#### 符号约定

本节使用以下符号：

- $B$：批大小。
- $L_1$：发起注意力计算的序列（query）的长度。
- $l_1$：该序列中的位置索引。
- $L_2$：被关注的序列（key/value）的长度。
- $l_2$：该序列中的位置索引。
- $D$：模型隐藏维度（隐藏状态／token 的维度）。
- $H$：注意力头的数量。
- $D_{qk}$：query/key 向量的维度。
- $D_v$：value 向量的维度，且 $D=D_v\times H$。
- $L$：当 $L_1=L_2$ 时使用的符号。

### 文本生成过程：预填充与解码

![图6.2：输入形状](assets/original/page-316-image-01.png)

图6.2：输入形状。图中 $L$ 表示序列长度，$D$ 表示隐藏维度，$B$ 表示批大小；网格中的数值示意嵌入张量的元素，省略号表示未画出的元素。

图6.2说明了输入张量的结构。为生成请求提供服务时，我们通常会把多个提示词组成批次，以提高吞吐量。输入形状为 $B\times L_2\times D$，其中 $B$ 是批大小，$L_2$ 是提示词长度（token 数量），$D$ 是隐藏维度（例如 LLaMA-7B 为4096）。每个 token 表示为一个 $D$ 维嵌入向量，整个提示词则成为一个流经各 Transformer 层的矩阵。

文本生成分为两个不同阶段，两者的计算特性有根本区别。理解这些阶段对于优化推理性能至关重要。


<!-- PDF page 317 -->

### Prefill 阶段

第一阶段称为 **prefill（预填充）**，也称为“提示词处理”或“上下文编码”阶段，它并行处理整个提示词序列。模型正是在这个阶段“阅读”和“理解”输入，然后才开始生成输出。在 prefill 期间，全部 $L_2$ 个提示词 token 同时经过每一层 Transformer。

图 6.3 详细展示了 prefill 阶段。输入 $X_0$（经过嵌入的提示词 token，形状为 $B\times L_2\times D$）经过所有 Transformer 层。在每一层，自注意力机制使每个 token 都能关注提示词中的其他所有 token，从而建立上下文表示。模型为每个位置产生 logits，构成形状为 $B\times L_2\times V$ 的张量，其中 $V$ 是词表大小（例如 LLaMA 为 32,000）。不过，我们只关心最后一个位置的 logits（$B\times1\times V$），因为它们给出了第一个生成 token $Y_0$ 在整个词表上的概率分布。

关键在于，prefill 期间还会计算并保存每一层所有提示词 token 的 Key 和 Value 投影。对于一个具有 $N$ 层的模型，我们缓存 $2N$ 个张量（每层一个 K 和一个 V），每个张量的形状为 $B\times L_2\times D_{qk}$（Value 的最后一维则是 $D_v$）。此 **KV cache（键值缓存）** 将在后续解码步骤中重复使用，避免重复计算这些投影。prefill 阶段受计算能力限制：我们并行处理 $L_2$ 个 token，每层执行 $O(L_2^2)$ 的注意力运算（每个 token 都关注全部 $L_2$ 个 token）。

prefill 阶段具有较高的算术强度——计算操作次数与内存访问次数的比值较高，因为我们会对大量 token 执行稠密矩阵乘法。对于一批较长的提示词，大规模矩阵运算能让 GPU 的 Tensor Core 持续忙碌，达到较高的利用率。这类似于训练期间的前向传播，后者同样并行处理序列。

> 译注（原书表述）：本段“关注其他所有 token”的说法未说明因果掩码的限制；缓存形状也未显式列出注意力头维度。此处按原文保留，结合前页符号定义及原图阅读。

<!-- PDF page 318 -->

![图 6.3：Prefill 阶段](assets/original/page-318-image-01.png)

图 6.3：Prefill 阶段。

图中中文说明：输入 $X_0$ 的形状为 $B\times L_2\times D$，经 $W_q$、$W_k$、$W_v$ 三个投影得到 Q、K、V；在“第 1 个头——自注意力”区域，Q 与 K 的转置计算注意力，得到形状为 $B\times L_2\times L_2$ 的 A，再经 $A\times V$ 得到 Z。图上方标出 $Y_0$，形状为 $B\times1\times D$。图中注意力框原样写为 $\operatorname{softmax}(Q\times K^T/\sqrt{d_k})+MASK$。

补充图内标签：$W_q:D\times D_q$，$W_k:D\times D_k$，$W_v:D\times D_v$；$Q:B\times L_2\times D_q$，$K:B\times L_2\times D_k$，$V:B\times L_2\times D_v$；$Z:B\times L_2\times D_v$。MASK＝掩码，softmax＝归一化指数函数；省略号表示后续处理。

> 译注（原图疑点）：图 6.3、6.4 和 6.6 均把 `+ MASK` 画在 softmax 括号之外；保留原图及其表达，不在译文中默改。

### Decode 阶段及其低效之处

prefill 完成后，模型进入 **decode（解码）** 阶段。此时以自回归循环逐个生成 token：生成 token $Y_0$，将其作为输入反馈给模型，生成 $Y_1$，以此类推，直到遇到序列结束 token 或达到最大长度。

<!-- PDF page 319 -->

考虑在提示词之后生成第一个新 token 的情形。查询投影的输入是 $X_1=Y_0$（新生成的 token），但要让注意力正确工作，Key 和 Value 投影需要完整上下文——把原提示词 $X_0$ 与新 token $X_1$ 拼接起来，得到形状为 $B\times(L_2+1)\times D$ 的输入。

![图 6.4：不使用 KV cache 的解码](assets/original/page-319-image-01.png)

图 6.4：不使用 KV cache 的解码。

图中中文说明：左侧仅将新 token $X_1$ 输入查询投影，得到 $B\times1\times D_q$ 的 Q；中间和右侧则用拼接后的 $\hat X=[X_0,X_1]$ 重新计算全部 K、V。注意力 A 的形状为 $B\times1\times(L_2+1)$，经 $A\times V$ 得到 Z，并在上方输出 $Y_1$。

补充图内标签：Head 1 - Self-Attention＝第 1 个头——自注意力；$W_q:D\times D_q$、$W_k:D\times D_k$、$W_v:D\times D_v$；$X_1:B\times1\times D$；$\hat X:B\times(L_2+1)\times D$；$K:B\times(L_2+1)\times D_k$、$V:B\times(L_2+1)\times D_v$；$Z:B\times1\times D_v$，$Y_1:B\times1\times D$。注意力框为 $\operatorname{softmax}(Q\times K^T/\sqrt{d_k})+MASK$，MASK＝掩码；省略号表示后续处理。

<!-- PDF page 320 -->

图 6.4 展示了这种朴素方法。查询需要关注截至当前的完整上下文。例如，假设提示词 $X_0$ 是“Time flies”，$Y_0$ 是“like”，我们就用“like”查询上下文“Time flies like”，预测下一个 token，可能是“an”。接下来，用“an”查询“Time flies like an”，得到“arrow”。该过程不断继续：每一个新生成的 token 都必须关注此前所有 token（包括原提示词和此前生成的全部 token），以保持上下文并生成连贯文本。然而，每一步都需要重新计算整个序列历史的 Key 和 Value 向量，尽管其中大部分计算已在先前步骤中完成。

从上图很容易看出，低效之处在于我们需要构造 $\hat X=[X_0,X_1]$ 并将它与 $W_K$ 和 $W_V$ 相乘，尽管 $X_0$ 部分早已在 prefill 阶段与这些权重矩阵相乘。每一步生成都会发生这种重复，需要在整个 Transformer 层堆栈中重新计算此前所有 token 的 Key 和 Value 向量。

不使用缓存时，这种朴素方法每一步的时间复杂度为 $O(L_{\text{total}}^2)$，其中 $L_{\text{total}}$ 是包含提示词和生成 token 的总序列长度 $L_2+L_t$。对于长序列，其计算开销将难以承受。

### KV cache 解决方案

KV cache 保存此前已处理 token 的预计算 Key 和 Value 向量，从而解决这一低效问题。只要缓存此前的结果，就可以直接使用 $X_1$ 作为计算 K 和 V 的输入，而无需拼接后重新计算。以 Key 向量为例，我们只计算形状为 $B\times1\times D_{qk}$ 的 $K_{\text{new}}$，时间复杂度便会大幅降低。

![图 6.5：KV cache 随每一步解码而增长](assets/original/page-320-image-01.png)

图 6.5：KV cache 随每一步解码而增长。

图中中文说明：已有的 $K_{\text{cache}}$（$B\times L_2\times D_k$）与新计算的 $K_{\text{new}}$（$B\times1\times D_k$）沿序列维拼接，得到新的 K（$B\times(L_2+1)\times D_k$）；图中用加号表示这种追加。

图 6.5 展示了 KV cache 如何随着每个生成的 token 而增长。有了 KV cache，解码阶段变得高效得多。

输入形状为 $B\times1\times D$，输出形状也为 $B\times1\times D$。关键思想是：只有新 token 需要进行注意力计算，而此前所有 token 都复用已经缓存的 K 和 V 向量。

<!-- PDF page 321 -->

### 时间复杂度分析

使用 KV cache 后，计算复杂度发生显著变化：

- **Prefill 阶段**：并行处理全部 $L_2$ 个提示词 token。提示词序列上的自注意力计算复杂度为 $O(L_2^2\cdot D)$。这是一项一次性开销。
- **Decode 阶段（每个 token）**：
  - **不使用 KV cache**：每一步为 $O(L_{\text{total}}^2\cdot D)$，其中 $L_{\text{total}}=L_2+L_t$ 随每个生成的 token 而增长。生成 $T$ 个 token 的总复杂度为 $O(T\cdot L_{\text{total}}^2\cdot D)$；当 $L_t\gg L_2$ 时，变为 $O(T^3\cdot D)$。
  - **使用 KV cache**：只计算新 token 的 K 和 V（形状为 $B\times1\times D_{qk}$），然后与缓存的键和值进行注意力计算。每一步注意力计算的复杂度为 $O(L_{\text{total}}\cdot D)$，其中 $L_{\text{total}}$ 是当前序列长度。生成 $T$ 个 token 的总复杂度为 $O(T\cdot L_{\text{total}}\cdot D)\approx O(T^2\cdot D)$（当 $L_t\gg L_2$ 时）。

关键改进是把解码阶段对序列长度的二次依赖降为线性依赖，使长序列生成变得可行。但代价是内存占用：KV cache 需要 $O(L_{\text{total}}\cdot D)$ 的内存来保存所有缓存的 Key 和 Value 向量。

> 译注（原书分析前提）：以上复杂度按原文保留。原文没有明确区分“对完整前缀重新进行前向计算”与图 6.4 中“只为新 token 计算查询、重算历史 K/V”的具体计算范围；其平方复杂度结论应结合这一前提复核。另外，原文在此以 $D_{qk}$ 同时表示新 K、V 的形状，与前面单列 $D_v$ 的记号并不完全一致。

<!-- PDF page 322 -->

![图 6.6：使用 KV cache 的解码](assets/original/page-322-image-01.png)

图 6.6：使用 KV cache 的解码。

图中中文说明：单 token 输入 $X_1$ 经过三个投影；新计算的键和值与已有缓存组合，供新查询计算注意力 A 和输出 Z。黄色张量表示使用缓存后的完整上下文，注意力形状为 $B\times1\times(L_2+1)$，最后输出 $Y_1$。

补充图内标签：Head 1 - Self-Attention＝第 1 个头——自注意力；$X_1:B\times1\times D$；$W_q:D\times D_q$、$W_k:D\times D_k$、$W_v:D\times D_v$；$Q:B\times1\times D_q$；两处黄色张量原样均标为 $K:B\times(L_2+1)\times D_k$；$Z:B\times1\times D_v$，$Y_1:B\times1\times D$。注意力框为 $\operatorname{softmax}(Q\times K^T/\sqrt{d_k})+MASK$，随后执行 $A\times V$；MASK＝掩码；省略号表示后续处理。

> 译注（原图疑点）：图中右侧连接 $W_v$ 与 $A\times V$ 的黄色张量仍标为 `K, B(L₂+1)Dₖ`，与该分支的 Value 含义不一致；原图照录，未改成 V。

图 6.6 展示了启用 KV cache 的解码阶段。解码与 prefill 的计算特征有根本区别。由于只处理一个 token，矩阵乘法实际上相当于矩阵与向量运算。算术强度较低——此时受内存带宽限制，大部分时间花在从 GPU 内存加载模型权重上，而非计算上。这就是为什么将多个解码请求组成批次（后文介绍的连续批处理）对效率至关重要。

<!-- PDF page 323 -->

### 推理阶段总结

下表总结了 prefill 和解码阶段的张量形状及操作：

| 阶段 | 形状 | 说明 |
| --- | --- | --- |
| **Prefill 阶段** | | |
| 输入 $X_{\text{prompt}}$ | $B\times L_2\times D$ | 提示词序列 |
| 处理所有 token | 并行 | 与训练相同 |
| 缓存 K、V | $B\times L_2\times D_{qk/v}$ | 用于复用 |
| **解码阶段** | | |
| 输入 $x_t$ | $B\times1\times D$ | 单个新 token |
| $Q_t=x_tW^Q$ | $B\times1\times D_{qk}$ | 新 token 的查询 |
| $K_{\text{cached}}$ | $B\times(L_2+t)\times D_{qk}$ | 此前所有键 |
| $V_{\text{cached}}$ | $B\times(L_2+t)\times D_v$ | 此前所有值 |
| 注意力分数 | $B\times1\times(L_2+t)$ | 新 token 关注此前所有 token |
| 注意力 $A_t$ | $B\times1\times(L_2+t)$ | 上三角 |
| 输出 $Z_t$ | $B\times1\times D_v$ | |
| 拼接各个头 | $B\times1\times(H\cdot D_v)$ | |
| 最终输出 | $B\times1\times D$ | 单个生成的 token |

> 译注（原表疑点）：原表缓存项显示为 `Ktextcached`、`Vtextcached`，此处用 cached 下标排版；“注意力 $A_t$”一行的“上三角”按原表保留，但所列单查询张量并非方阵，原表没有说明“上三角”具体指何种结构。

## PagedAttention：解决 KV cache 碎片化

虽然 KV cache 大幅提升了计算效率，但它也给生产服务系统带来一个关键挑战：内存碎片化。当同时处理多个并发请求，且每个请求的序列长度各异并动态增长时，传统内存分配策略会产生大量浪费，限制吞吐量。

<!-- PDF page 324 -->

vLLM 的突破性创新是 **PagedAttention**，这是一种受操作系统虚拟内存分页启发的内存管理算法。PagedAttention 主要通过以固定大小的块分配缓存，解决大规模 LLM 服务中的 KV cache 碎片化问题。这种分块设计的一个关键结果是：注意力计算不再遍历经过填充的序列范围，而只遍历每个请求实际拥有的块，从而消除与填充有关的注意力 FLOPs。

### KV cache 碎片化问题

在生产环境中，服务系统必须同时处理多个并发请求。每个请求都维护自己的 KV cache，它随着自回归解码中 token 的生成而动态增长。不同的提示词和生成长度导致缓存大小不同，由此产生了根本性的分配难题。

传统系统为每个请求分配连续内存块。当序列结束或者序列长度不同时，这种做法会造成无法高效复用的空间浪费。

![图 6.7：KV cache 内存碎片化](assets/original/page-324-image-01.png)

图 6.7：KV cache 内存碎片化。

图中中文说明：横轴表示内存地址，左侧标注 GPU 内存。请求 1 有 8 个 token，已完成，灰色块表示该请求原先占用的区域，右侧白色虚线区域标为“浪费（无法复用）”；请求 2 有 4 个 token，请求 3 有 10 个 token，它们仍各自占有额外的预留空间。红色箭头标注“内存碎片化：请求 1 的空间无法由其他请求复用”。Reserved＝预留。

图 6.7 展示了这一问题。请求 1 在生成 8 个 token 后已结束，而请求 2（4 个 token）和请求 3（10 个 token）仍然活跃。原本分配给请求 1 的内存此时闲置——为什么不能复用呢？问题在于，请求 2 和请求 3 都要求 KV cache 存储在连续内存中，以便高效计算注意力。请求 1 释放的 8-token 块，对于需要 12 个 token 的新请求可能太小，对于只需 3 个 token 的请求又可能太大。即使大小合适，释放的块也可能不与现有请求的缓存相邻，因而不能用于扩展该请求的序列。同时，请求 2 和请求 3 还分别为可能永远不会生成的 token 预留了空间。

已完成请求释放的块往往没有得到使用；活跃请求则占有可能永远填不满的内存。在高并发服务中，两者合计浪费可达 GPU 内存的 60%～80%——这是 PagedAttention 论文所报告的范围。[2]

除内存浪费之外，传统批处理还引入一种不那么明显、但同样关键的低效：填充造成的注意力计算浪费。在批量解码时，不同请求的有效上下文长度通常各不相同。设批大小为 $B$，请求 $i$ 的缓存上下文长度为 $(L_2^{(i)}+t^{(i)})$。为了把这些请求组成批次，

<!-- PDF page 325 -->

常规注意力实现必须把所有序列填充到同一个最大长度：

$$
(L_2+t)_{\max}=\max_i\left(L_2^{(i)}+t^{(i)}\right)
$$

因此，注意力中使用的缓存键和值具有如下形状：

![缓存 K、V 的形状原式](assets/original/page-325-image-01.png)

$$
K_{\mathrm{cached}},V_{\mathrm{cached}}\in\mathbb{R}^{B\times(L_2+t)_{\max}\times D_{qk/v}}
$$

公式说明：批内各请求的缓存都按最大上下文长度表示，最后一维分别对应键或值的向量维数。

解码步骤的注意力分数计算如下：

![解码注意力原式](assets/original/page-325-image-02.png)

$$
A_t=\operatorname{softmax}(Q_tK_{\mathrm{cached}}^T+mask),\qquad A_t\in\mathbb{R}^{B\times1\times(L_2+t)_{\max}}
$$

公式说明：新 token 的查询与缓存键的转置相乘，加上掩码后做 softmax；注意力张量仍覆盖批次的最大上下文长度。原式没有写缩放因子，译文照录。

虽然掩码能防止填充位置影响输出，但涉及填充 token 的点积仍会完整执行。因此，相当一部分注意力 FLOPs 花在不携带任何语义信息的 token 上，尤其是在批内上下文长度差异较大时。

### PagedAttention 的工作原理

要解决碎片化问题，PagedAttention 必须使用固定大小的块。当序列长度各异、结束时间不同时，连续内存分配不可避免地导致碎片化。唯一可行的方法是把 KV cache 划分为能够独立分配和释放的固定大小块。

PagedAttention 将 KV cache 划分为固定大小的块，通常每块包含 16 个 token（记为 $B_{\text{size}}$），类似于操作系统虚拟内存中的内存页。每块包含一个连续 token 片段的 Key 和 Value 向量。对于请求 $i$，缓存的 KV 表示为 $N_i=\lceil(L_2^{(i)}+t^{(i)})/B_{\text{size}}\rceil$ 个块，每块保存的键和值具有形状 $\mathrm{Block}\in\mathbb{R}^{B_{\text{size}}\times D_{qk/v}}$。

每个请求都维护一张块表，将逻辑序列位置映射到物理块地址，类似于操作系统虚拟内存中的页表。这样，序列在逻辑上连续，物理上却可以存储在散布于 GPU 内存的离散块中。随着序列增长或结束，系统分配或释放块。请求完成时，其块立即归还共享块池。释放的块可以立即被新请求复用，从而消除碎片化，实现接近 100% 的内存利用率。

> 译注（原书措辞）：本节“唯一可行”“消除碎片化”“接近 100%”均为原文表述；固定块末尾未填满等边界情况没有在此展开，不将这些表述改写成经过验证的无条件保证。

<!-- PDF page 326 -->

![图 6.8：PagedAttention 的分块内存](assets/original/page-326-image-01.png)

图 6.8：PagedAttention 的分块内存。

图中中文说明：上方为块池，黄色的块 0、1、5 表示空闲块；蓝色块 2 由活跃的请求 2 使用；绿色块 3、4 由活跃的请求 3 使用。已完成的请求 1 以灰色虚线表示，其块 0、1 沿箭头归还块池。右侧文字为“无碎片化：释放的块立即返回池中”；finished, blocks returned＝已完成，块已归还；active＝活跃。

图 6.8 展示了这种分块方法。顶部的块池包含所有可用块。请求 1 已完成，其块（块 0、块 1）归还池中，显示为空闲状态（黄色）。请求 2 使用块 2，请求 3 使用块 3 和块 4。与连续分配不同，请求 1 完成后，其块立即可供任何新请求使用，与请求大小无关。需要 3 个块的新请求可以获取块 0、块 1 和块 5，无需这些块相邻。

### 消除填充 FLOPs

一旦采用块，注意力计算的遍历语义就发生根本变化。这是分块设计的关键结果，并非另一项额外优化。使用分块存储后，注意力计算不再假定 KV cache 是从位置 1 到 $(L_2+t)_{\max}$ 的连续序列，而是遍历块表；不存在的 token 根本没有对应的块。

<!-- PDF page 327 -->

![图 6.9：填充与 PagedAttention 对比](assets/original/page-327-image-01.png)

图 6.9：填充与 PagedAttention 对比。

图中中文说明：左侧传统批处理将长度为 4、7、3 的三个请求全部补齐到 7，灰色 PAD 是填充位置，红色标注为“浪费：7/21 个位置（33%）”；右侧 PagedAttention 仅显示实际 token，绿色标注为“无浪费：14/14 个位置（效率 100%）”。Traditional Batching＝传统批处理；Req 1/2/3＝请求 1/2/3；Compute＝计算；14 actual tokens＝14 个实际 token；4/7/3 tokens＝4/7/3 个 token。

图 6.9 对比了这两种方法。在传统批处理（左侧）中，长度分别为 4、7、3 个 token 的三个请求都必须填充到最大长度 7。注意力内核计算全部 21 个位置（$7\times3$），但只有 14 个位置包含实际 token——7 个位置（33%）浪费在填充上。使用 PagedAttention（右侧）时，每个请求的注意力计算只访问实际 token。没有填充，因此全部 FLOPs 都用于有意义的计算。

解码期间，请求 $i$ 的注意力计算只遍历其块表列出的块。

![PagedAttention 按块计算注意力原式](assets/original/page-327-image-02.png)

$$
A_t^{(i)}=\operatorname{softmax}\left(Q_t^{(i)}\cdot\bigcup_{b\in\mathcal{B}_i}K_b^T\right)
$$

公式说明：原式以并集符号表示从请求块集合中汇集各块的键，使用该请求的查询计算注意力；保留原图记号，不另行补入缩放项、掩码或 Value 聚合步骤。

其中 $\mathcal{B}_i$ 表示请求 $i$ 拥有的块集合。关键在于，这一计算只依赖 $(L_2^{(i)}+t^{(i)})$，而不依赖 $(L_2+t)_{\max}$。对于某个请求而言，不存在的 token 永远不会被注意力内核访问，因为块表中没有对应的块。

使用 PagedAttention 时，填充 token 并不是在计算后被掩盖——它们从来不参与计算。注意力内核不会为填充位置发起点积。因此，每个请求的注意力 FLOPs 与其真实上下文长度成正比，而非与批内最大上下文长度成正比。这一特性完全消除了填充相关 FLOPs，是大规模 LLM 服务能够高效进行连续批处理的关键。

vLLM 的性能提升来自这两种效应共同作用。减少碎片化使系统能够同时服务更多并发请求，而零填充 FLOPs 提高了解码注意力的有效计算利用率。这是同一个分块设计决策的两个方面。

> 译注（原书论断）：本页把“避免按批次最大长度填充”的效果表述为“完全消除填充 FLOPs”，且将不存在的 token 与不存在的块等同。固定块内部的有效长度、尾块及内核执行细节并未在此说明；此处忠实保留原文，不扩大其适用范围。

<!-- PDF page 328 -->

与侧重地址映射和访问正确性的操作系统页管理不同，PagedAttention 针对高效注意力计算进行了优化。定制 CUDA 内核从非连续块中读取 KV cache，同时保持合并内存访问模式，确保较高的 GPU 利用率。这种感知注意力访问方式的设计，意味着系统了解注意力操作如何访问内存，并据此优化。

其收益相当显著。由于消除了变长序列造成的碎片浪费，内存效率大幅提高，实现接近 100% 的内存利用率。与传统方法相比，生产部署在相同 GPU 内存下可以同时服务 2～4 倍的并发请求。更重要的是，填充开销被完全消除，也就是说，没有任何 FLOPs 浪费在填充上。这显著提高了实际服务场景中的吞吐量。

由于不同序列长度的请求无需填充就能高效组成批次，灵活批处理成为可能。系统支持动态批处理，每一步都可以改变批次组成，从而高效服务变化很大的工作负载。长上下文支持也得到增强，因为系统无需预先分配最大内存，即可高效处理变长上下文。通过按需分配块，可以服务超过 100K token 的超长序列。这种设计天然适于高并发，面向请求频繁到达和完成的高周转工作负载。

### 与分布式推理的联系

PagedAttention 解决了单 GPU 内部的内存效率问题，但如果即使高效管理单张 GPU 也不够用，该怎么办？这时分布式推理就变得至关重要。当模型超过单 GPU 的内存容量、吞吐量要求超过单 GPU 所能提供的水平，或者模型过大、单节点无法容纳时，就需要把工作负载分摊到多个设备。

将提高内存效率的 PagedAttention 与提升扩展能力的分布式并行相结合，使 vLLM 能够在生产环境中服务规模最大的模型。PagedAttention 确保内存不因碎片化而浪费，而张量并行、数据并行和流水线并行让我们突破单 GPU 的限制。

### 动机：“内存不足”问题

随着语言模型规模增大，一个根本限制随之出现：单张 GPU 根本放不下它们。DeepSeek R1 拥有 6710 亿参数。LLaMA 3.1 405B 顾名思义，拥有 4050 亿参数。即使 H100 配有 80GB HBM，以 FP16（每参数 2 字节）存储 405B 参数也需要 810GB——是单 GPU 所提供容量的十倍。

一种办法是量化：把精度从 FP16 降为 FP8，甚至 INT4。这有所帮助，但也存在局限。FP8 将内存需求减半，因此这个 405B 模型现在“只”需要 405GB

<!-- PDF page 329 -->

——仍相当于五张 H100 的内存容量。INT4 可降到约 200GB，但会引入精度取舍，未必为所有应用所接受。我们甚至还没有计入 KV cache，而在长上下文推理中，它的大小可能超过模型权重本身。

更具扩展性的解决方案是将模型分布到多张 GPU 上。我们把模型分摊到多个设备，各设备持有部分权重并参与计算，而不是通过压缩让模型装进一台设备。这就是分布式推理的范畴，vLLM 提供了三种基本策略：张量并行、数据并行和流水线并行。

> 译注（原书数值疑点）：原文“405GB 仍相当于五张 H100”是近似描述；五张 80GB GPU 的容量合计为 400GB。译文保留原书说法，不据此推导实际部署所需 GPU 数。

## vLLM 架构概览

vLLM 的架构以 **scheduler-executor-worker（调度器—执行器—工作进程）** 模式为中心，如图 6.10 所示。这种分层设计清晰地区分了请求管理、分布式协调和实际计算等职责。

![图 6.10：vLLM 的调度器—执行器—工作进程架构](assets/original/page-329-image-01.png)

图 6.10：vLLM 的调度器—执行器—工作进程架构。

图中中文说明：顶部 Scheduler（调度器）向中间的 Executor（执行器）下达任务；Executor 再连接底部的 Worker 0（工作进程 0，GPU 0）、Worker 1（工作进程 1，GPU 1）直至 Worker N（工作进程 N，GPU N）。箭头展示从调度到协调再到设备计算的层级关系。

**Scheduler** 位于层级顶端。它接收传入请求，依据可用内存和调度策略将请求组成批次，并决定每次迭代处理哪些请求。调度器实现了连续批处理——一种 Orca 风格的模式：在同一批次中接纳新请求、移除已完成请求，而不必等所有序列全部完成。这种动态调度最大化 GPU 利用率。

**Executor** 是调度器与实际计算资源之间的协调层。它管理工作进程池，将高层调度决策转换为分布式命令。vLLM 根据部署场景支持多种执行器后端：针对小模型的简单单 GPU 执行器，以及多进程

<!-- PDF page 330 -->

执行器用于单节点多 GPU 推理，另有基于 Ray 的执行器用于跨多个节点的分布式推理。执行器向所有工作进程广播命令，并收集它们的结果。

工作进程（Worker）是计算单元，每个工作进程都关联一块 GPU（或其他加速器）。工作进程持有一份模型权重分片，管理其本地 KV 缓存，并执行实际的前向传播。在张量并行配置下，工作进程通过 NCCL 协调，执行 all-reduce 等集合操作。每个工作进程运行相同的模型代码，但会根据并行策略处理不同的数据或模型分片。

这种架构使 vLLM 能够从单块 GPU 扩展到分布在多个节点上的数百块 GPU，同时保持相同的编程模型。

### vLLM 并行策略概览

![图 6.11：vLLM 中的并行策略](assets/original/page-330-image-01.png)

图 6.11：vLLM 中的并行策略

图中文字对照：Single GPU＝单 GPU；Data Parallelism＝数据并行；Tensor Parallelism＝张量并行；Pipeline Parallelism＝流水线并行；Model＝模型；Batch (size 8)＝批次（大小为 8）；GPU 0–GPU 3＝GPU 0–GPU 3。图中数据并行的各 GPU 持有完整模型并处理各自的数据，张量并行将模型按列切分，流水线并行则将不同层分配给不同 GPU。

vLLM 提供三种基本并行策略，将计算与内存需求分散到多块 GPU 上。张量并行（Tensor Parallelism，TP）将单个层分片到节点内的多块 GPU 上，每块 GPU 处理每层的一部分，并通过集合通信同步结果。数据并行（Data Parallelism，DP）创建模型的多个完整副本，各自独立处理不同的请求，以提高吞吐量。流水线并行（Pipeline Parallelism，PP）将模型的各层划分到多块 GPU 或多个节点上，数据像在装配流水线上一样，依次流经各个阶段。

此外，vLLM 还为混合专家（Mixture-of-Experts，MoE）模型提供专家并行（Expert Parallelism，EP），其形式是一个特殊的修饰标志。EP 并非独立策略，而是改变 MoE 层的分布方式，必须与 TP 或 DP 结合使用。`--enable-expert-parallel` 标志会改变 MoE 模型的通信模式和专家分布。

下面各节将详细介绍每种策略，然后讨论如何将它们组合起来，以获得最佳性能。

<!-- PDF page 331 -->

### 张量并行（TP）

张量并行（TP）在单个节点内，将模型权重沿水平方向分片到多块 GPU 上，让所有 GPU 同时计算。它不同于后文将介绍的流水线并行：流水线并行中的 GPU 依次处理不同层，而张量并行中的每块 GPU 都同时处理同一层，只是各自负责不同的计算切片。这遵循 SPMD（Single Program, Multiple Data，单程序多数据）范式：所有 GPU 运行相同的代码，但处理数据的不同部分。

#### 线性代数基础

要理解张量并行，需要先理解如何将矩阵乘法拆分到多个设备上。这里有两种基本模式：列并行和行并行。

列并行沿权重矩阵的列进行切分。考虑矩阵乘法 $Y = X \times A$。如果将 $A$ 划分为两个列块 $[A_1 \mid A_2]$，输出自然就被划分为 $Y = [X \times A_1 \mid X \times A_2]$。每块 GPU 独立计算结果的一部分。要重新组装完整输出，可以使用 all-gather 操作，将来自所有 GPU 的各部分拼接起来。

行并行采取另一种方式。将输入 $X$ 和权重矩阵 $A$ 都沿行切分：$X = [X_1; X_2]$，$A = [A_1; A_2]$。输出变为 $Y = X_1 \times A_1 + X_2 \times A_2$：每块 GPU 计算一个部分和，再通过 all-reduce 对所有 GPU 上的这些部分结果求和。

> 译注（原文疑点）：上段忠实保留原文“二者都沿行切分”的叙述及分块公式。按通常矩阵乘法的维度约定，要使所写的部分积相加成立，输入 $X$ 应沿列（收缩维度）切分，权重 $A$ 沿行切分；原文的文字与分块表示存在维度不一致。

关键在于，可以巧妙地串联这两种模式，尽量减少通信。在典型的 Transformer MLP（前馈网络）中，“上投影”之后依次是激活函数和“下投影”。如果对上投影采用列并行，输出自然会分片到各块 GPU 上。随后可以应用激活函数（逐元素操作，因此无需通信），并将分片结果直接送入行并行的下投影。唯一需要的通信是最后的一次 all-reduce，中间不需要 all-gather。

这一模式也适用于注意力。Q、K、V 投影可以采用列并行（每块 GPU 负责一部分注意力头），输出投影则采用行并行。同样，每个注意力层只需要一次 all-reduce。

#### 张量并行的优势

张量并行最明显的优势是减少内存占用：每块 GPU 只存储一部分权重。一个单块 GPU 无法容纳的 140B 参数模型，可以拆分

<!-- PDF page 332 -->

到两块 GPU 上，每块持有约 70B 参数。但其好处不仅仅是容纳更大的模型。

考虑 KV 缓存容量会发生什么变化。假设一个 140B 模型在一块 141 GB 的 H200 上加载权重后，只剩约 20 GB 空间。采用 TP=2 后，每块 GPU 持有一半权重，可腾出约 70 GB 空间用于 KV 缓存。即便模型从技术上说能勉强挤进更少的 GPU，这也往往才是采用张量并行的真正原因。

> 译注（原文疑点）：这里保留了原文的 140B、141 GB、20 GB 和 70 GB 数值。原文未说明权重精度或量化方式，不能仅凭参数量推导这些显存容量；这些近似值之间也缺少完整的计算条件。

张量并行还可以通过有效提高内存带宽来降低延迟。推理期间，尤其是在解码阶段，系统往往受内存限制：等待的是从 HBM 加载权重，而不是等待计算。采用 TP=2 后，可以同时从两块 GPU 的 HBM 加载数据，使有效带宽翻倍。

代价是通信开销。每一层都需要执行一次 all-reduce 操作，传输的数据大小为 `batch_size × sequence_length × hidden_size`。在配备 NVLink（GPU 间带宽达 600+ GB/s）的系统上，这种开销可以控制。但在仅有 PCIe（32 GB/s）的系统上，对于预填充占比较高的工作负载，通信可能主导运行时间，有时占总时间的 60% 甚至更多。

还有一个需要记住的约束：注意力头数必须能被张量并行规模整除。对于分组查询和多查询模型中的 KV 头，也适用同样的规则；如果不能整除，vLLM 可能会在内部复制 KV 头。如果模型有 32 个头，而你希望使用 TP=6，就需要填充或选择其他 TP 规模。大多数现代模型特意将头数设计为 2 的幂，以支持灵活的 TP 配置。

#### 何时使用张量并行

当模型无法放入单块 GPU，且你有良好的互连（NVLink）可用时，张量并行是合适的选择。对于延迟敏感、希望所有 GPU 都参与每个请求的工作负载，它尤其有效。在仅有 PCIe 的系统上处理预填充占比较高的工作负载时要谨慎：在确定 TP 配置之前，应对实际工作负载进行性能分析，了解通信与计算的比例。

### 用数据并行（DP）扩展吞吐量

张量并行将单个模型拆分到多块 GPU 上，以处理更大的模型或降低延迟。但如果模型已经能放入单块 GPU（或一个较小的 TP 组），瓶颈只是需要服务更多并发请求，又该怎么办？这就是数据并行（DP）发挥作用的地方。

其概念很直接：不是将一个模型拆到多块 GPU 上，而是创建模型的多个完整副本，各自在自己的 GPU（或 TP 组）上独立运行。每个副本处理不同的请求，负载均衡器则将传入的

<!-- PDF page 333 -->

流量分配给各个副本。推理期间，副本之间没有通信；它们完全独立，就像运行多个彼此分离的 vLLM 服务器。

这种独立性既是 DP 最大的优势，也是它的局限。由于副本之间不通信，因此没有通信开销，吞吐量随副本数线性增长。增加到四个副本，就能得到四倍吞吐量。但这也意味着，每个副本都需要足够的内存来存放完整的模型副本，因此当模型本身过大时，DP 无济于事。

#### 将数据并行与其他策略结合

在实践中，DP 通常与 TP 结合使用。考虑在一个拥有 8 块 GPU 的系统上服务一个 70B 模型。该模型需要 TP=2 才能放下，因此可以组成 4 个 TP 组。可以采用 DP=4 创建四个副本，每个副本通过张量并行使用两块 GPU。GPU 总数为 `DP_size × TP_size = 4 × 2 = 8`。

```bash
vllm serve $MODEL --data-parallel-size 4 --tensor-parallel-size 2
```

对于 MoE 模型，DP 与专家并行之间的关系更为复杂。注意力层可以在纯数据并行模式下运行（每个副本都有完整的注意力权重），而专家层使用专家并行，将专家分布到整个 DP 组。这要求同步：即便某个 DP rank 在某一步没有请求，它也必须参与专家路由所需的 all-to-all 通信。vLLM 会自动处理这些事情，但应当理解，MoE + DP 并不像稠密模型的 DP 那样“独立”。

#### 部署模式

vLLM 为数据并行支持两种部署模式：

##### 内部负载均衡（自包含）

使用带有内部负载均衡的单一 API 端点：

```bash
# 单节点：DP=4，TP=2（总计 8 块 GPU）
vllm serve $MODEL --data-parallel-size 4 --tensor-parallel-size 2
```

多节点示例：

```bash
# 节点 0（带 API 服务器的头节点）
vllm serve $MODEL --data-parallel-size 4 --data-parallel-size-local 2 \
                  --data-parallel-address 10.99.48.128 --data-parallel-rpc-port 13345
```

<!-- PDF page 334 -->

```bash
# 节点 1（工作节点）
vllm serve $MODEL --headless --data-parallel-size 4 --data-parallel-size-local 2 \
                  --data-parallel-start-rank 2 \
                  --data-parallel-address 10.99.48.128 --data-parallel-rpc-port 13345
```

这种模式提供单一 HTTP 端点，并根据队列长度自动进行负载均衡，简化了部署。其局限在于，当 DP 规模很大时，API 服务器可能成为瓶颈；必要时可以使用 `--api-server-count` 扩展 API 服务器数量。

##### 外部负载均衡

每个 DP rank 部署为独立的 vLLM 实例，并拥有自己的端点：

```bash
# Rank 0
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --data-parallel-size 2 --data-parallel-rank 0 --port 8000
# Rank 1
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL --data-parallel-size 2 --data-parallel-rank 1 --port 8001
```

外部负载均衡器（例如 nginx、HAProxy）根据实时遥测数据（队列长度、KV 缓存使用情况）、请求特征（前缀缓存的利用机会）和健康状态，将请求路由到不同的 rank。对于大规模 DP 部署，这种模式具有更好的可扩展性，支持更精细的 KV 缓存感知负载均衡，并允许独立扩展每个 rank。

#### 优势与权衡

数据并行的吸引力在于简单而有效。吞吐量线性增长：副本数翻倍，吞吐量就翻倍。每个副本维护自己的 KV 缓存，因此缓存总容量也线性增长。如果一个副本故障，其他副本仍可继续提供服务，从而形成天然的容错能力。而且由于推理期间副本之间不通信，也就没有通信开销消耗计算预算。

代价同样清晰。由于每个副本存储完整的模型权重，内存效率会降低。对于一个 70B 模型，四个 DP 副本意味着整个系统需要存储相当于 280B 参数的权重，而张量并行只需存储 70B。负载均衡也变得重要：简单的轮询方式忽略了不同副本可能具有不同 KV 缓存利用率这一事实，导致性能不佳。对于 MoE 模型，DP 的“独立性”也不再成立，因为专家路由需要跨副本通信。

<!-- PDF page 335 -->

决策框架很直接：首先使用 TP/PP 让模型放得下，然后加入 DP 扩展吞吐量。如果模型可以放入单块 GPU，而你需要更高吞吐量，DP 就是最简单的方案。如果主要关注延迟，TP（通过并行计算降低每个请求的延迟）可能比 DP（完全不影响单个请求的延迟）更合适。

### 流水线并行（PP）

当模型大到超出单节点的容纳能力时，例如 671B 参数的 DeepSeek R1 或 LLaMA 405B，就需要将各层分布到多台机器上。这正是流水线并行（PP）的用途。

张量并行沿水平方向切分每层（所有 GPU 同时处理同一层），流水线并行则沿层将模型纵向切分。GPU 0 可能持有第 0–19 层，GPU 1 持有第 20–39 层，依此类推。数据依次流过流水线：GPU 0 处理它负责的各层，将输出发送给 GPU 1；GPU 1 处理自己的各层，再将输出发给 GPU 2，以此类推。

其通信模式与 TP 有根本差异。在张量并行中，每层都需要在所有 GPU 之间执行一次 all-reduce，频率很高，但数据留在节点内部，可利用 NVLink 的高速互连。在流水线并行中，通信只发生在阶段边界，频率低得多，但数据通常跨越节点边界，而此处网络带宽有限。因此，PP 很适合节点间带宽成为瓶颈的多节点部署。

#### 流水线气泡问题

流水线并行的顺序特性带来了效率挑战。当 GPU 0 处理一个批次时，GPU 1 和 GPU 2 闲置，等待输入。当 GPU 2 处理时，GPU 0 和 GPU 1 又处于空闲状态，等待下一个批次。在简单实现中，每块 GPU 只有一小部分时间在工作，大量昂贵硬件资源由此浪费。

![图 6.12：流水线气泡](assets/original/page-335-image-01.png)

图 6.12：流水线气泡

图中文字对照：GPU 0、GPU 1、GPU 2 表示三个流水线阶段所在的 GPU；B1、B2、B3 表示批次 1、批次 2、批次 3；idle＝空闲。横向表示时间推进，绿色、蓝色和橙色方块分别表示三个批次在各 GPU 上的处理时段，红色双向箭头标出 GPU 2 的一段空闲期。

<!-- PDF page 336 -->

图 6.12 展示了这一问题。时间从左向右推进，每一行代表流水线中的一块 GPU。彩色块表示各 GPU 正在处理某个批次的时段：GPU 0（第一阶段）先处理，然后将数据传给 GPU 1；GPU 1 处理后再传给 GPU 2。彩色块之间的白色空隙就是“流水线气泡”：GPU 因为等待上一阶段的数据，或等待下一个批次到达而处于空闲的时段。在处理单个批次的三级流水线中，每块 GPU 有 2/3 的时间处于空闲状态。对于像 H100 这样每小时成本高达数千美元的昂贵硬件，空闲时间会直接转化为金钱浪费。

> 译注（原文疑点）：原文确为“像 H100 这样每小时成本高达数千美元的昂贵硬件”，未明确这是何种集群规模或计费口径；此处保留原意，不应将其直接视为单卡小时价格。

vLLM 通过请求组（也称虚拟引擎）应对这个问题。系统不再一次只处理一个批次，而是维护多条相互独立的请求流。当 GPU 2 处理第 1 组时，GPU 1 可以处理第 2 组，GPU 0 则可以处理第 3 组。这样，流水线保持充满，所有 GPU 都持续工作。

代价是 KV 缓存必须在请求组之间分配。如果有 4 个流水线阶段，每组大约只能获得 KV 缓存总容量的 1/4。这会限制每组的最大批大小，进而降低那些受内存限制、可从更大批次中获益的解码操作的效率。

#### 用分块预填充让流水线更平稳

预填充与解码的不匹配也是流水线气泡的来源。预填充并行处理许多 token，属于计算密集型操作；解码一次处理一个 token，受内存限制。较长预填充的耗时可能是一个解码步骤的 10 倍，较快的解码操作等待较慢的预填充时，就会形成气泡。

分块预填充将长预填充拆成更小的块，与解码操作交错执行，以解决这一问题。系统不再一次处理完 4096 个 token 的提示，而是可能每次迭代处理 512 个 token，将预填充成本分摊到多个步骤。这能让流水线运行更加平稳，避免某个长预填充阻塞其他请求。

vLLM v1 默认启用分块预填充，但分块大小可能仍需针对工作负载调优。块太大，会产生气泡；块太小，则会因额外迭代而增加开销。应对实际的预填充与解码比例进行性能分析，以找到最佳折中点。

### 专家并行（EP）：MoE 模型的修饰标志

Mixtral、DeepSeek 和 Phi-MoE 等混合专家（MoE）模型带来了独特的并行挑战。与每个 token 都使用所有参数的稠密模型不同，MoE 模型只将每个 token 路由到一部分“专家”，通常从总共 8、16，甚至 256 个专家中选取 2 个。这种稀疏激活模式意味着，模型的参数数量远多于

<!-- PDF page 337 -->

计算成本相当的稠密模型，但这些参数分布在许多专家中，并非所有专家都会同时激活。

专家并行（EP）是 vLLM 将这些专家分布到各块 GPU 上的机制。与作为独立策略的 TP、DP 和 PP 不同，EP 是一个修饰标志（`--enable-expert-parallel`），它在与 TP 或 DP 结合时改变 MoE 层的行为。不能单独使用 EP：只有 `TP_SIZE × DP_SIZE > 1` 时，它才会生效。

要理解 EP 为什么重要，需要先理解 MoE 模型如何工作。我们以 Phi-tiny-MoE-instruct 为具体例子。

#### 理解 MoE 架构

在标准 Transformer 中，注意力之后的前馈网络（FFN）是一个简单的两层 MLP。在 MoE 模型中，这个 FFN 被多个专家网络取代，每个专家本身都是一个完整的 MLP；此外还有一个路由机制，决定由哪些专家处理每个 token。

![图 6.13：MoE 架构](assets/original/page-337-image-01.png)

图 6.13：MoE 架构

图中文字对照：Attention＝注意力；FFN＝前馈网络；Router＝路由器；FFN expert 1、2、3、4＝前馈网络专家 1、2、3、4。左侧是注意力接单个 FFN，右侧是注意力接路由器，再由路由器分派给多个 FFN 专家。

图 6.13 对比了这两种架构。左侧是标准稠密 Transformer 层：注意力之后跟一个 FFN。右侧是 MoE 层：注意力之后跟一个路由器和多个 FFN 专家（本例中为 4 个）。路由器检查每个 token，并决定由哪些专家处理，通常依据学到的路由权重选取 top-k 个专家（例如 top-2）。每个选中的专家独立处理该 token，然后将它们的输出合并。这种稀疏激活意味着，即使模型的 FFN 参数是原来的 4 倍，每个 token 也只激活其中一部分，从而在提高模型容量的同时，使计算成本保持与稠密模型相近。

<!-- PDF page 338 -->

#### 解码器层结构

在 Phi-tiny 中，每个解码器层都遵循标准 Transformer 架构，包含注意力和 MoE 组件：

```python
class PhiMoEDecoderLayer(nn.Module):
    def __init__(self, config: PhiMoEConfig, layer_idx: int):
        super().__init__()
        self.self_attn = PHIMOE_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
        self.block_sparse_moe = PhiMoESparseMoeBlock(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False,
                output_router_logits=False, use_cache=False, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states, attention_mask=attention_mask,
            position_ids=position_ids, past_key_value=past_key_value,
            output_attentions=output_attentions, use_cache=use_cache)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, router_logits = self.block_sparse_moe(hidden_states)
        hidden_states = residual + hidden_states

        return (hidden_states, self_attn_weights if output_attentions else None,
                present_key_value if use_cache else None, router_logits if
                output_router_logits else None)
```

MoE 层（`block_sparse_moe`）在注意力之后的层归一化完成后调用，以一个选择并合并多个专家输出的路由机制，取代标准 FFN。

<!-- PDF page 339 -->

#### 专家结构

Phi-tiny 中的每个专家都是一个完整的 MLP，具有三个线性投影：

```python
class PhiMoEBlockSparseTop2MLP(nn.Module):
    def __init__(self, config: PhiMoEConfig):
        super().__init__()
        self.ffn_dim = config.intermediate_size
        self.hidden_dim = config.hidden_size
        self.w1 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)
        self.w2 = nn.Linear(self.ffn_dim, self.hidden_dim, bias=False)
        self.w3 = nn.Linear(self.hidden_dim, self.ffn_dim, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        current_hidden_states = self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states)
        current_hidden_states = self.w2(current_hidden_states)
        return current_hidden_states
```

专家采用门控激活模式：`w1` 投影到中间维度并应用激活，`w3` 提供门控信号，`w2` 则投影回隐藏维度。这种结构与标准 Transformer FFN 类似，只是存在多个专门化的专家。

#### 路由机制

`PhiMoESparseMoeBlock` 实现路由逻辑，选择由哪些专家处理每个 token：

```python
class PhiMoESparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_dim = config.hidden_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)
        self.router_jitter_noise = config.router_jitter_noise
        self.experts = nn.ModuleList([
            PhiMoEBlockSparseTop2MLP(config) for _ in range(self.num_experts)
        ])

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(hidden_states)
        routing_weights, selected_experts = sparsemixer(
            router_logits, top_k=2, jitter_eps=self.router_jitter_noise,
            training=self.training)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim),
            dtype=hidden_states.dtype, device=hidden_states.device)

        expert_mask = torch.nn.functional.one_hot(
            selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.shape[0] == 0:
                continue

            current_state = hidden_states[None, top_x.tolist()].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * \
                routing_weights[top_x.tolist(), idx.tolist(), None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim), router_logits
```

<!-- PDF page 340 -->

<!-- 上一代码块跨原PDF第339–340页，已合并以保留完整可复制代码。 -->

路由过程有四步。首先，门控层为每个 token 计算它相对于所有专家的路由 logits，本质上是在问：“哪些专家应该处理这个 token？”其次，根据这些 logits 选择 top-k 个专家（通常 k=2），并计算路由权重，决定每个专家的输出应贡献多少。第三，每个选中的专家处理分配给自己的 token。最后，将专家输出按照路由分数加权汇总，得到每个 token 的最终输出。

#### 专家并行如何改变行为

如果没有 EP 标志，vLLM 会使用张量并行，将每个专家的权重分片到各块 GPU 上来处理 MoE 模型，即每块 GPU 都持有每个专家的一部分。启用 EP 后，

<!-- PDF page 341 -->

分布方式发生变化：每块 GPU 持有完整的专家，但只持有其中一部分专家。公式很直接：`EP_SIZE = TP_SIZE × DP_SIZE`，每块 GPU 持有 `Total_Experts / EP_SIZE` 个完整专家。

以拥有 256 个路由专家的 DeepSeek-R1 为例。采用 TP=8、DP=1 并启用 EP 后，8 块 GPU 中的每块都持有 32 个完整专家。采用 TP=1、DP=8 并启用 EP 后，分布方式相同，每块 GPU 仍是 32 个专家，但通信模式改变了。TP+EP 使用 all-reduce（与不启用 EP 时的 TP 相同），而 DP+EP 使用 all-to-all 通信，将 token 路由到持有其所选专家的 GPU。

TP+EP 与 DP+EP 的选择也会影响 KV 缓存的布局。在标准多头注意力或分组查询注意力下，张量并行按头对 KV 缓存分片，每个 TP rank 只存储自己的切片。DP+EP 则按请求划分缓存。MLA 和 MQA 模型有所不同：张量并行可能在每个 rank 上复制压缩的潜在表示缓存，因此，对于 DeepSeek 这类内存需求较高的 MoE 部署，DP+EP 往往更合适。

什么时候应该使用 EP？当专家激活密度足够高（>3%），使分布专家带来的内存带宽收益能够抵消 all-to-all 通信开销时，这个标志就能带来好处。对于超稀疏模型（激活比例 <1%），EP 反而可能损害性能。EP 标志还需要额外依赖项（DeepEP、pplx-kernels、DeepGEMM），并且可能并非在所有模型、量化与硬件组合上都稳定，应查阅适用于具体配置的 vLLM 文档。

> 译注（原文适用范围）：本节保留原文关于通信模式、激活比例阈值及依赖项的表述。原文未在此给出这些阈值的测试条件，也未标明上述行为对应的精确版本；不能将其当作所有部署配置的通用保证。MLA 的压缩潜在表示缓存与 MQA 的共享 KV 头也不宜视为完全相同的机制。

### 组合并行策略

实际部署很少只孤立地使用一种并行策略。一个 405B 模型可能在每个节点内部使用 TP=8（利用 NVLink 的 600+ GB/s 带宽），在节点之间使用 PP=4（节点间网络带宽降到 100–400 Gb/s）。MoE 模型则可能结合 DP=4 来扩展吞吐量，并启用 EP 来高效分布专家。理解这些策略如何相互作用，以及哪些组合是合理的，对于优化部署至关重要。

#### TP + PP：标准多节点配置

张量并行和流水线并行沿正交轴发挥作用：TP 水平切分每一层，PP 则沿层纵向切分模型。这种正交性使它们天然互补。标准模式是在节点内使用 TP，在节点间使用 PP，让每种策略匹配最适合它的互连。

这种组合还可以减少节点间通信。每个节点内采用 TP=4 时，流水线阶段之间传输的数据量只有 `batch_size × sequence_length ×`

<!-- PDF page 342 -->

`hidden_size / 4`，即每块 GPU 只发送自己的分片，而不是整个张量。对于 `hidden_size=8192` 的模型，这意味着每个 token 传输 2048 个元素，而非 8192 个。

```bash
--tensor-parallel-size 4 --pipeline-parallel-size 8
```

#### 专家并行组合

对于 MoE 模型，选择 TP+EP 还是 DP+EP，取决于优化目标是延迟还是吞吐量。

TP+EP 使用 all-reduce 通信，将专家分布到各个 TP rank。每块 GPU 都参与每个请求，因此适合低至中等并发下的延迟敏感工作负载。对于 MLA/MQA 模型，上文讨论的 KV 缓存权衡通常更有利于 DP+EP。

DP+EP 采用不同的方式：它启用“DP Attention”，使 KV 缓存在各块 GPU 间划分，而不是重复存储。每块 GPU 只持有分配给自己的请求的缓存，专家则通过 all-to-all 通信分布到各个 DP rank。这对 MLA/MQA 模型至关重要，也适合高并发、以吞吐量为重点的工作负载。

```bash
# TP+EP：延迟敏感，低并发
--tensor-parallel-size 8 --enable-expert-parallel
# DP+EP：侧重吞吐量，高并发
--data-parallel-size 8 --enable-expert-parallel
```

一个重要细节是：对于 MoE 模型，只使用 `--data-parallel-size`（不使用 `--enable-expert-parallel`）时，采用的是专家分片的传统 DP，而非 DP Attention。必须使用 EP 标志，才能启用划分 KV 缓存的行为。

> 译注（原文疑点）：上段按原文保留。这里把按请求划分 KV 缓存与 EP 标志作了直接绑定，而前文又描述了普通 DP 副本各自维护 KV 缓存；二者的适用条件未被完整说明。此处不替作者补充实现结论，也未按新版 API 改写。

#### TP + DP：同时沿两个方向扩展

当模型既需要分片（以便放下），又需要复制（以提高吞吐量）时，可以结合 TP 和 DP。每个 DP rank 包含一个完整的 TP 组，因此 GPU 总数为 `DP_size × TP_size`。例如，`--tensor-parallel-size 4 --data-parallel-size 2` 使用 8 块 GPU：两个副本，每个副本分片到 4 块 GPU 上。

对于 MoE 模型，可以在这一组合中加入 EP。专家并行规模变为 `EP_SIZE = TP_SIZE × DP_SIZE`，专家分布到组合组内的所有 GPU 上。使用 `--tensor-parallel-size 4 --data-parallel-size 2 --enable-expert-parallel` 时，专家会分布到全部 8 块 GPU 上。

<!-- PDF page 343 -->

### EP 的生效约束

有一个值得理解的细节：只有在 TP_SIZE × DP_SIZE > 1 时，EP 标志才会生效。如果在 TP=1 且 DP=1 的情况下指定 `--enable-expert-parallel`，该标志会被静默忽略。此外，通信模式取决于 DP 大小：当 DP=1（仅使用 TP 的配置）时，即使启用了 EP，vLLM 仍使用 all-reduce；当 DP>1 时，则切换为 all-to-all 通信，以实现分区 KV 缓存行为。

## 实践示例

本节针对常见部署场景提供实际示例。每个示例都包含关键配置选项，并说明何时适合采用该配置。

### 使用张量并行的基本 vLLM 配置

最简单的分布式配置使用张量并行，将模型分布到单个节点内的多块 GPU 上。如果模型无法装入单块 GPU，却能装入单个节点的 GPU 显存，这就是首选配置。

```bash
# 使用 4 块 GPU 上的张量并行提供模型服务
python -m vllm.entrypoints.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --port 8000
```

使用 `--tensor-parallel-size 4` 时，vLLM 将模型权重分片到 4 块 GPU。每块 GPU 持有约 17.5B 个参数（70B / 4），以及相应份额的 KV 缓存。GPU 在每一层通过 all-reduce 操作进行通信，因此，当 GPU 之间具有 NVLink 之类的高速互连时，这种配置效果最好。

### 使用 TP 和 PP 的多节点配置

对于超出单节点容量的超大模型，可以在节点内部使用张量并行，在节点之间使用流水线并行。本例展示如何跨多个节点为 DeepSeek R1（671B 个参数）提供服务。

```bash
# 使用组合并行为 DeepSeek R1 提供服务
python -m vllm.entrypoints.api_server \
    --model deepseek-ai/DeepSeek-R1 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 8 \
    --enable-chunked-prefill \
    --max-num-batched-tokens 2048 \
    --port 8000
```

<!-- PDF page 344 -->

<!-- 上一代码块跨原PDF第343–344页，已合并以保留完整可复制代码。 -->

此配置总共使用 32 块 GPU（4 TP × 8 PP）。每个流水线阶段持有约 84B 个参数（671B / 8），并在该阶段的 4 块 GPU 上分片。分块预填充（`--enable-chunked-prefill`）将长提示词与解码工作交错执行；`--max-num-batched-tokens 2048` 限制每一步处理的提示词 token 数量。没有这一限制，一个长提示词就可能阻塞流水线，使其他请求等待。

### 自定义分块预填充配置

对于离线批量推理，或需要精细控制引擎配置的场景，可以直接使用 Python API。本例展示如何以编程方式配置分块预填充。

```python
# 针对分块预填充优化的 vLLM 配置
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
    enable_chunked_prefill=True,
    max_num_seqs=256,  # 根据 KV 缓存调整
    max_num_batched_tokens=1024,  # 每个调度步骤的最大 token 数；根据预填充/解码比例调优
)

# 生成文本
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
outputs = llm.generate(["Hello, how are you?"], sampling_params)
```

`max_num_seqs` 参数限制并发序列数，直接影响 KV 缓存的显存用量。当有 256 条序列、上下文长度为 4K 时，每一层需要容纳 256 × 4K × (key_size + value_size) 的内存。设置 `max_num_batched_tokens=1024` 会限制调度器一次预填充的提示词 token 数，从而使长提示词与其他请求的解码步骤交错执行。

<!-- PDF page 345 -->

### 使用 Nsight Systems 进行性能分析

在确定并行配置之前，应对工作负载进行性能分析，了解时间花在何处。Nsight Systems 会捕获 GPU 活动、CUDA 内核和 NCCL 通信，揭示瓶颈在计算还是通信。

```bash
# 分析 vLLM 以了解通信开销
nsys profile \
    --trace=cuda,nvtx \
    --output=profile.qdrep \
    python -m vllm.entrypoints.api_server \
        --model meta-llama/Llama-2-70b-hf \
        --tensor-parallel-size 4

# 分析结果
nsys-ui profile.qdrep
```

在 Nsight Systems 界面中，查找 NCCL 操作（all-reduce、all-gather），并将其耗时与计算内核比较。如果通信占主导，考虑减小 TP 大小或改用 PP。如果计算占主导，则可以增大 TP 来降低延迟。性能分析也会揭示流水线气泡，即 GPU 空闲的间隙；这表明可以通过调整分块预填充或请求组大小来改进性能。

### 最佳实践

部署之前，使用 Nsight Systems 分析工作负载，了解通信与计算的比例。根据预填充与解码的比例调整 `max_num_batched_tokens`：较大的值对预填充密集型工作负载更高效，较小的值则能降低解码密集型工作负载的延迟。还要考虑硬件：NVLink 使 TP 很有吸引力，而仅使用 PCIe 的系统即使在单个节点内也可能受益于 PP。计算可用 KV 缓存空间，以确定最优 TP 大小；有时更多并行意味着更大的缓存容量，进而带来更高吞吐量。还要记住，适合一种部署的配置不一定适合另一种部署。不断实验、测量和迭代。

## 小结

本章介绍了使用 vLLM 进行分布式推理的基础知识，从实现高效服务的内存管理创新，到支持扩展至多块 GPU 的并行策略。

我们首先介绍了 PagedAttention，这是 vLLM 对 LLM 服务的突破性贡献。它像管理虚拟内存一样管理 KV 缓存：分配固定大小的块，这些块可以分散在

<!-- PDF page 346 -->

GPU 显存中，并在请求完成后回收。PagedAttention 由此消除了困扰早期服务系统的碎片问题。基于块的设计还消除了填充带来的 FLOPs：注意力内核仅遍历实际存在的块，不会在填充位置浪费计算。这些创新共同使吞吐量达到传统方法的 2–4 倍。

随后，我们探讨了三种基本并行策略。张量并行将每一层水平拆分到多块 GPU 上，降低单 GPU 显存需求和延迟，代价是每层都需要 all-reduce 通信。数据并行在多块 GPU 上复制模型，以零通信开销线性扩展吞吐量，但每个副本都必须存储完整权重。流水线并行沿层的方向纵向拆分模型，适用于节点间带宽有限的多节点部署，但会引入流水线气泡，需要通过请求组和分块预填充来缓解。

对于 MoE 模型，专家并行改变了专家的分布方式和 token 的路由方式。如果希望所有 GPU 都参与每个请求，以获得较低延迟，应选择 TP+EP；如果希望按请求划分 KV 缓存并获得更高吞吐量，应选择 DP+EP，尤其是对于 MLA/MQA 模型。

决策框架很直接：从让模型能够装入显存所需的最小并行度开始（先用 TP，再在多节点场景中使用 PP），随后增加 DP 来扩展吞吐量。分析工作负载，了解通信与计算的比例，并根据预填充与解码的比例调整 `max_num_batched_tokens`。不要随意设置参数；应当针对具体部署进行测量、迭代和优化。

展望未来，vLLM 将继续演进，包括预填充/解码分离（将计算受限的预填充和内存受限的解码分配到不同硬件）、提高不同模型/量化/硬件组合下的 EP 稳定性，以及更紧密地集成 AMD MI300X 和 Intel Gaudi 等新兴硬件。

vLLM 的模型并行方法擅长处理大型模型和高吞吐量工作负载。但如果交互式应用需要极低延迟，或者希望通过复杂的路由和会话持久化来处理数千个并发请求，该怎么办？下一章将介绍 SGLang，它采用不同的方法：SGLang 着重于请求级路由、前缀缓存和工作负载分离，以实现不同的性能特征，而非主要关注模型分片。

### 代码汇总

- `vllm.LLM`：用于模型加载和推理的 vLLM LLM 类。
- `vllm.SamplingParams`：文本生成采样配置。

<!-- PDF page 347 -->

- `vllm.engine.LLMEngine`：vLLM 核心推理引擎。
- `vllm.worker.worker.Worker`：用于分布式推理的 vLLM 工作进程。
- `vllm.engine.arg_utils`：vLLM 命令行参数工具。
- `vllm.distributed.parallel_state`：vLLM 并行状态管理。
- `vllm.engine.async_llm_engine.AsyncLLMEngine`：用于提供服务的异步推理引擎。

### 实用链接

**vLLM 与 PagedAttention**

- [Efficient Memory Management for Large Language Model Serving with PagedAttention（2023）](https://arxiv.org/abs/2309.06180)
- [vLLM 文档](https://docs.vllm.ai/)
- [vLLM GitHub](https://github.com/vllm-project/vllm)
- [vLLM 路线图](https://roadmap.vllm.ai)

**分布式推理**

- [vLLM 文档——并行与扩展](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
- [vLLM 文档——数据并行部署](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment.html)
- [vLLM 文档——分布式服务](https://docs.vllm.ai/en/stable/serving/distributed_serving.html)
- [NVIDIA Dynamo KV 缓存管理器](https://docs.nvidia.com/dynamo/archive/0.2.0/architecture/kv_cache_manager.html)

**研究**

- [When to Reason: Semantic Router for vLLM（2025）](https://arxiv.org/abs/2510.08731)
- [Distributed Inference with vLLM（Red Hat，2025）](https://developers.redhat.com/articles/2025/02/06/distributed-inference-with-vllm)

<!-- PDF page 348 -->

### 参考文献

1. [https://docs.vllm.ai/en/latest/models/supported_models.html](https://docs.vllm.ai/en/latest/models/supported_models.html)
2. Kwon 等，*Efficient Memory Management for Large Language Model Serving with PagedAttention*，2023。[https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

## 练习

### 实现 KV 缓存管理

实现一个简化的 KV 缓存管理器，以理解 vLLM 在推理期间如何管理内存。

**要求：**

- 类签名：

```python
class KVCacheManager:
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 block_size: int, num_blocks: int):
        """初始化采用分块分配的 KV 缓存。"""
        pass

    def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
        """为序列分配块，返回块索引。"""
        pass

    def free(self, seq_id: int):
        """释放序列的所有块。"""
        pass

    def get_cache(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """获取序列的 K 和 V 张量。"""
        pass
```

- 使用基于块的分配方式（类似 PagedAttention）。
- 跟踪空闲块和已分配块。
- 支持随着序列生成 token 而动态增长。
- 实现碎片整理（可选）。

<!-- PDF page 349 -->

**测试你的实现：**

```python
import torch

# 初始化缓存管理器
cache_mgr = KVCacheManager(
    num_layers=32,
    num_heads=32,
    head_dim=128,
    block_size=16,
    num_blocks=1000
)

# 为多个序列分配缓存
seq1_blocks = cache_mgr.allocate(seq_id=1, num_tokens=100)
seq2_blocks = cache_mgr.allocate(seq_id=2, num_tokens=50)

print(f"Seq 1: {len(seq1_blocks)} blocks")
print(f"Seq 2: {len(seq2_blocks)} blocks")
print(f"Free blocks: {cache_mgr.num_free_blocks}")

# 释放序列 1
cache_mgr.free(seq_id=1)
print(f"After free: {cache_mgr.num_free_blocks} free blocks")
```

### 实现连续批处理

创建一个简单的连续批处理调度器，在请求到达时处理请求。

**要求：**

- 类签名：

```python
class ContinuousBatchingScheduler:
    def __init__(self, max_batch_size: int, max_seq_len: int):
        pass

    def add_request(self, request_id: int, prompt_tokens: list[int]):
        """将新请求加入队列。"""
        pass

    def step(self) -> dict:
        """执行一个生成步骤，返回已完成的请求。"""
        pass

    def get_batch(self) -> list[int]:
        """获取当前批次中的请求 ID。"""
        pass
```

<!-- PDF page 350 -->

<!-- 上一代码块跨原PDF第349–350页，已合并以保留完整可复制代码。 -->

- 维护待处理请求队列。
- 出现空位时，将新请求加入正在运行的批次。
- 立即移除已完成的请求。
- 优先对新请求进行预填充。

**测试你的实现：**

```python
scheduler = ContinuousBatchingScheduler(max_batch_size=8, max_seq_len=2048)

# 模拟请求到达
import time
import random

for i in range(20):
    # 添加具有随机提示词长度的请求
    prompt_len = random.randint(10, 100)
    scheduler.add_request(request_id=i, prompt_tokens=list(range(prompt_len)))

    # 执行生成步骤
    for _ in range(5):
        completed = scheduler.step()
        if completed:
            print(f"Completed: {completed}")

    print(f"Step {i}: batch size = {len(scheduler.get_batch())}")
```

### 对 vLLM 吞吐量进行基准测试

编写一个全面的基准测试，测试不同配置下的 vLLM 推理吞吐量。

**要求：**

- 测试变量：
  - 批大小：1、4、8、16、32。

<!-- PDF page 351 -->

  - 输入长度：128、512、1024、2048。
  - 输出长度：64、128、256、512。
  - 张量并行：1、2、4 块 GPU。
- 测量：
  - 吞吐量（token/秒）。
  - 首 token 时间（TTFT）。
  - 每个输出 token 的时间（TPOT）。
  - GPU 显存利用率。
- 生成图表并进行分析。

**测试你的实现：**

```python
from vllm import LLM, SamplingParams

def benchmark_vllm(
    model_name: str,
    batch_size: int,
    input_len: int,
    output_len: int,
    tp_size: int = 1
) -> dict:
    """针对指定配置对 vLLM 进行基准测试。"""
    llm = LLM(model=model_name, tensor_parallel_size=tp_size)

    # 生成测试提示词
    prompts = ["Hello " * (input_len // 2)] * batch_size
    sampling_params = SamplingParams(max_tokens=output_len)

    # 预热
    _ = llm.generate(prompts[:1], sampling_params)

    # 基准测试
    import time
    start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.time() - start

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / elapsed
    return {
        "throughput": throughput,
        "latency": elapsed / batch_size,
        "ttft": outputs[0].metrics.first_token_time,
    }

# 运行基准测试
results = []
for batch_size in [1, 4, 8, 16]:
    for input_len in [128, 512, 1024]:
        metrics = benchmark_vllm(
            "Qwen/Qwen2.5-0.5B-Instruct",
            batch_size, input_len, output_len=128
        )
        results.append({"batch": batch_size, "input": input_len, **metrics})
        print(f"Batch={batch_size}, Input={input_len}: {metrics['throughput']:.1f} tok/s")
```

<!-- PDF page 352 -->

<!-- 上一代码块跨原PDF第351–352页，已合并以保留完整可复制代码。 -->

> **译注（原书测试范围）**：上面的基准测试示例只遍历部分批大小和输入长度，固定输出长度，未遍历要求中的 TP 规模，也未给出 TPOT、GPU 显存利用率和图表。`ttft` 原样返回 `first_token_time` 字段，没有展示起始时间差的计算。示例按原文保留，不视为完成了全部练习要求。

### 实现推测解码

创建一个简单的推测解码实现，以理解这项技术。

**要求：**

- 使用小型草稿模型生成候选 token。
- 使用目标模型验证候选 token。
- 实现拒绝采样以保证正确性。
- 测量相对于标准解码的加速比。
- 处理可变的接受率。

**测试你的实现：**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class SpeculativeDecoder:
    def __init__(self, target_model, draft_model, tokenizer, num_speculative: int = 4):
        self.target = target_model
        self.draft = draft_model
        self.tokenizer = tokenizer
        self.num_speculative = num_speculative

    def generate(self, prompt: str, max_tokens: int) -> str:
        """使用推测解码进行生成。"""
        pass

    def _draft_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """使用草稿模型生成推测 token。"""
        pass

    def _verify_tokens(self, input_ids: torch.Tensor,
                       draft_tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
        """使用目标模型验证草稿 token，返回被接受的 token。"""
        pass

# 测试推测解码
target = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B").cuda()
draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B").cuda()
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

decoder = SpeculativeDecoder(target, draft, tokenizer, num_speculative=4)

# 与标准解码比较
prompt = "The capital of France is"
speculative_output = decoder.generate(prompt, max_tokens=50)
print(f"Speculative: {speculative_output}")
```

<!-- PDF page 353 -->

<!-- 上一代码块跨原PDF第352–353页，已合并以保留完整可复制代码。 -->

> **译注（原书示例前提）**：上例目标模型与草稿模型来自不同模型系列，却只加载目标模型的 tokenizer；原书没有给出二者词表或 token ID 的对齐处理，也没有实现与标准解码的计时比较。这里保留原有练习骨架和模型名称，不补写解答。

### 部署带有 OpenAI 兼容 API 的 vLLM

搭建一个使用 OpenAI 兼容 API 的 vLLM 服务器，并编写与其交互的客户端。

**要求：**

- 启动带有 OpenAI API 的 vLLM 服务器。
- 实现聊天补全客户端。
- 支持流式响应。
- 添加请求超时和重试逻辑。
- 测量延迟分布。

<!-- PDF page 354 -->

**测试你的实现：**

```bash
# 启动服务器（在终端中）
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --port 8000
```

```python
import httpx
import asyncio
from typing import AsyncIterator

class VLLMClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.client = httpx.AsyncClient(timeout=60.0)

    async def chat(self, messages: list[dict], stream: bool = False) -> str | AsyncIterator[str]:
        """发送聊天补全请求。"""
        pass

    async def list_models(self) -> list[str]:
        """列出可用模型。"""
        pass

async def main():
    client = VLLMClient()

    # 列出模型
    models = await client.list_models()
    print(f"Available models: {models}")

    # 聊天补全
    messages = [{"role": "user", "content": "What is machine learning?"}]
    response = await client.chat(messages)
    print(f"Response: {response}")

    # 流式输出
    print("Streaming: ", end="")
    async for chunk in await client.chat(messages, stream=True):
        print(chunk, end="", flush=True)
    print()

asyncio.run(main())
```

<!-- PDF page 355 -->

<!-- 上一代码块跨原PDF第354–355页，已合并以保留完整可复制代码。 -->

### 预期学习成果

完成这些练习后，你应该能够：

- 理解 KV 缓存管理和基于块的分配。
- 实现连续批处理以提高推理效率。
- 对 vLLM 吞吐量进行基准测试和优化。
- 理解推测解码及其权衡。
- 部署 vLLM 的 OpenAI 兼容 API 并与之交互。
- 分析推理性能瓶颈。

## 订阅 Deep Engineering

加入数千名开发者和架构师的行列，了解软件如何变化，深化专业知识，构建经得起时间考验的系统。

Deep Engineering 是一份由专家主导、面向经验丰富的实践者的每周通讯，提供原创分析、技术访谈，以及有关架构、系统设计和现代编程实践的精选见解。

扫描二维码或访问链接，即可免费订阅。

![Deep Engineering 通讯免费订阅二维码](assets/original/page-355-image-01.png)

[https://packt.link/deep-engineering-newsletter](https://packt.link/deep-engineering-newsletter)


<a id="chapter-07"></a>

# 第 7 章 使用 SGLang 进行跨请求优化

> 对照范围：原 PDF 第 356–401 页（正文书内第 319–363 页；PDF 第 401 页为空白）。已逐页核对正文、示例、练习、表格、链接及原图。跨页代码保留为连续代码块；移至块前的页标表示该代码块包含相应源页内容，不代表块内所有行都来自该页。原书技术疑点以译注说明，代码接口和参数按原文保留。

<!-- PDF page 356 -->

RadixAttention、结构化生成与面向低延迟推理的请求级路由。

> 预测未来的最好方式，就是创造未来。
>
> Alan Kay，计算机科学家

## 分布式推理的另一种思路

上一章介绍了 vLLM 进行分布式推理的方式：模型并行。当模型太大、无法装入单张 GPU 时，vLLM 使用张量并行（Tensor Parallelism，TP）或流水线并行（Pipeline Parallelism，PP）将模型权重分布到多张 GPU 上。Worker 之间必须同步：TP 使用 all-reduce 操作，PP 则通过流水线阶段协作；系统通过尽可能多地把请求组成 batch 来优化吞吐量。

SGLang 采取了另一种思路。它与 vLLM 一样支持 TP、PP 和专家并行（Expert Parallelism，EP），但将跨请求优化置于核心位置。vLLM 主要关注请求内部的执行效率，即一个请求能够被多高效地处理；SGLang 还会优化请求之间的执行效率，即请求如何交互和共享资源。

支撑这种方式的核心创新是 RadixAttention[1](#chapter-07-reference-1) 和零开销调度器（zero-overhead scheduler）。RadixAttention 将 KV cache 组织为 radix tree（基数树），让拥有共同前缀的请求共享已缓存的计算结果。调度器则将 CPU 工作与 GPU 计算重叠，从而消除空闲时间。

<!-- PDF page 357 -->

这些优化发生在 kernel 和调度器层面，构成了 SGLang 性能的基础。

在这一执行引擎之上，SGLang 将请求级路由作为扩展系统的基本手段。它不仅能通过模型并行（切分权重）扩展，也能通过请求路由（把请求分配给独立 worker）扩展。Router 根据缓存局部性、会话亲和性和负载均衡情况分流请求。当模型能够装入单张 GPU 或一个较小的 TP 组时，这种方式尤其有效。

这一组合对特定工作负载很有价值。对于共享 system prompt 的多轮对话，RadixAttention 的前缀缓存结合会话亲和性，可以使后续请求的延迟降低到原来的约二分之一至三分之一。但这种收益有条件：需要前缀复用、对话式负载，以及并非以批处理为主的场景。对于以批处理吞吐量为目标的负载，或需要大规模模型并行的超大模型，vLLM 的方式可能更合适。

SGLang（Structured Generation Language）源于加州大学伯克利分校的 LMSYS 团队，该团队也开发了 Chatbot Arena 排行榜。vLLM 通过 PagedAttention 关注内存效率时，SGLang 的创建者提出了另一个问题：怎样跨请求优化，让请求共享计算并相互受益？这一探索产生了用于跨请求共享 KV cache 的 RadixAttention、用于受约束结构化输出的 XGrammar，以及最大化 GPU 利用率的零开销调度器。请求级路由则在后来成为生产扩展层，与这些核心创新形成互补。

## 前置条件

SGLang 在 Linux 上运行，需要 Python 3.10 或更新版本。要进行 GPU 加速推理，需要支持 CUDA 的 NVIDIA GPU。虽然 SGLang 也支持其他加速器，但 NVIDIA 仍是最常见的部署目标。

## 安装

SGLang 提供多种安装方式。如果不想在本地安装依赖，Docker 是最快的试用方式。

### Docker 环境

可以从 [SGLang 的 Docker Hub 页面](https://hub.docker.com/r/lmsysorg/sglang) 获取预构建镜像。镜像包含所有依赖，便于快速开始。

SGLang 支持多种模型类型，分别针对不同用途进行优化。`meta-llama/Llama-3.2-1B` 等基础模型是预训练语言模型，使用 `/v1/completions` 端点完成文本补全。

<!-- PDF page 358 -->

`Qwen/Qwen2.5-0.5B-Instruct` 等 chat 模型经过对话微调，使用 `/v1/chat/completions`。`Qwen/Qwen3-Embedding-0.6B` 等 embedding 模型通过 `/v1/embeddings` 生成向量表示。对于更专门的任务，SGLang 还支持用于非自回归生成的 diffusion language model、同时接收文本和图像或视频的多模态模型、用于搜索结果排序的 rerank 模型，以及用于强化学习的 reward 模型。SGLang 也能加速用于图像和视频生成的 diffusion model。

SGLang server 提供兼容 OpenAI 的 API，因此采用 OpenAI API 格式的现有应用可以直接替换后端。完整端点列表、详细说明和使用示例见原书附录中的“OpenAI-Compatible API Endpoints”一节。

#### 拉取最新镜像

拉取最新的 Docker 镜像。runtime 镜像大约需要 16 GB 磁盘空间。

```bash
docker pull lmsysorg/sglang:latest-runtime
```

`latest-runtime` 标签提供可用于生产、仅含必要依赖的镜像。另有 `latest` 标签，包含开发工具和构建依赖，但体积约为 35 GB，明显更大。大多数场景使用 runtime 镜像就足够了。

#### 运行 Docker 容器

Docker 镜像会运行一个兼容 OpenAI 的 server。为避免把模型名称直接写死在命令中，先将其设置为环境变量：

```bash
export SGLANG_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
```

随后运行容器：

```bash
docker run --runtime nvidia --gpus all \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  --env "SGLANG_MODEL=$SGLANG_MODEL" \
  -p 30000:30000 --ipc=host --shm-size 32g \
  lmsysorg/sglang:latest-runtime \
  python3 -m sglang.launch_server \
    --model-path $SGLANG_MODEL \
    --host 0.0.0.0 \
    --port 30000
```

<!-- PDF page 359 -->

SGLang 支持 Llama、Mistral、Qwen、Gemma、Phi 以及其他 Hugging Face 架构；`facebook/opt-125m` 等较早的 causal LM 也能运行，不过 chat 端点要求使用经过指令微调的 checkpoint。有些模型需要加上 `--trust-remote-code`。完整列表见 [SGLang 文档](https://docs.sglang.io)。

以下小模型适合学习使用：

| 模型名称 | 类型 | 参数量 |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Chat/Instruct | 0.5B |
| `meta-llama/Llama-3.2-1B-Instruct` | Chat/Instruct | 1B |
| `meta-llama/Llama-3.2-1B` | Base | 1B |
| `microsoft/Phi-tiny-MoE-instruct` | MoE/Instruct | 总计 3.8B，激活约 1.1B |
| `Qwen/Qwen3-Embedding-0.6B` | Embedding | 0.6B |
| `Qwen/Qwen2-VL-2B-Instruct` | VLM/Multimodal | 2B |
| `BAAI/bge-reranker-v2-m3` | Rerank | 0.6B |
| `jason9693/Qwen2.5-1.5B-apeach` | Reward/Classify | 1.5B |

要使用其中任意一个模型，只需替换 Docker 命令中的模型名称。例如，要服务 `meta-llama/Llama-3.2-1B-Instruct`，可以将 `--model-path $SGLANG_MODEL` 改为 `--model-path meta-llama/Llama-3.2-1B-Instruct`。

这些 Docker 参数值得分别说明。`--runtime nvidia --gpus all` 启用 GPU 访问；若只使用单张 GPU，可以把 `--gpus all` 替换为 `--gpus '"device=0"'`；若指定多张 GPU，则使用 `--gpus '"device=0,1"'`。卷挂载 `-v $HOME/.cache/huggingface:/root/.cache/huggingface` 将本地 Hugging Face cache 与容器共享，避免重复下载模型。`--ipc=host` 允许容器访问主机共享内存，PyTorch 在张量并行推理中利用它高效共享数据。最后，`--shm-size 32g` 设置共享内存大小，原文认为这对 SGLang 的 KV cache 管理和 RadixAttention 功能很重要。

#### 验证环境

<!-- PDF page 360 -->

容器运行后，需要确认它工作正常。首先检查 server 是否响应：

```bash
curl -w "HTTP Status: %{http_code}\n" http://localhost:30000/health
```

列出可用模型：

```bash
curl http://localhost:30000/v1/models
```

测试基础模型的文本补全：

```bash
curl http://localhost:30000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "prompt": "The result of 1+1 is",
    "max_tokens": 3
  }'
```

测试 chat 模型：

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'
```

要获得确定性输出，即每次返回相同结果，可以添加 `"temperature": 0`：

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0
  }'
```

<!-- PDF page 361 -->

其他安装方式（pip、uv 或从源码安装）参见 [SGLang 安装指南](https://docs.sglang.io/get_started/install.html)。文档还介绍了特定模型的要求和高级配置选项。

## SGLang 架构概览

SGLang 采用 frontend-backend 架构。Frontend（API Server）处理客户端请求，backend（SGLang Runtime，简称 SRT）执行推理。这种分离让系统可以独立优化每一层。

![图 7.1（保留原图英文标注）](assets/original/page-361-image-01.png)

**图 7.1：SGLang 架构。**

图 7.1 展示了请求流经 SGLang 的过程。客户端可以是使用原生解释器的 SGLang 程序，也可以是标准 HTTP 客户端；它们先将请求发送到作为入口的 API Server。随后 SGLang Runtime（SRT）通过一系列组件处理请求。Tokenizer 将输入文本转换成模型可处理的数字 token。Request Queue 缓冲这些已经 token 化的请求，管理并发，并为组成 batch 做准备。

<!-- PDF page 362 -->

Scheduler 是 SGLang 智能调度的核心：它合理地组织 batch，优先处理可以通过 RadixAttention 复用 KV cache 的任务，并通过将 CPU 工作与 GPU 计算重叠，实现零开销调度。GPU Workers 执行真正的模型推理；既可以组成张量并行组，让多个 worker 协同处理一个请求，也可以作为独立 worker 进行数据并行。最后，Detokenizer 将生成的 token 转换为人类可读文本，响应经 API Server 返回客户端。

对于分布式部署，SGLang 在 API Server 之上增加 Router 层，也称为 Model Gateway。Router 将请求分发到多个 SRT 实例，并保持会话亲和性：同一对话的请求被发送到同一个 worker，以保留 KV cache 的局部性。Router 包含负责 worker 管理、负载监测和健康检查的 control plane，以及实现各种负载均衡策略的 data plane。

它与 vLLM 的架构差异在于优化重点。vLLM 使用 scheduler-executor-worker 模式优化请求内部效率：通过 PagedAttention 管理内存，通过模型并行处理大型模型。SGLang 还通过 RadixAttention 和感知缓存的调度来优化请求之间的效率。两个系统都支持用于模型并行的 TP、PP 和 EP；当模型能够装入单个 worker 时，SGLang 还把请求级路由作为补充的扩展手段。

![图 7.2（保留原图英文标注）](assets/original/page-362-image-01.png)

**图 7.2：vLLM 与 SGLang 的架构比较。**

图 7.2 对比了两种架构。左侧的 vLLM 模型并行要求 worker 在每层计算中通过 all-reduce 同步；这对拆分大模型是必要的，但会增加通信开销。右侧基于 Router 的 SGLang 架构则把请求分发给独立 worker，每个 worker 都持有完整模型。Worker 处理请求时不需要相互同步，Router 负责负载均衡和感知缓存的路由。

<!-- PDF page 363 -->

这种独立性支持不需要 worker 间通信的横向扩展，但要求每个 worker 能容纳完整模型，或者由一个较小的 TP 组共同承载模型。

## SGLang 的核心原理

SGLang 的性能优势主要来自执行引擎层面的创新。核心技术包括：用于跨请求复用 KV cache 的 RadixAttention、消除 CPU/GPU 空闲时间的零开销调度器、用于结构化输出解码的 XGrammar，以及减少 kernel 启动开销的算子融合。这些 kernel 层和 scheduler 层优化构成基础，无论采用何种部署拓扑都可以发挥作用。

vLLM 关注单个请求内部的内存效率（PagedAttention），而 SGLang 强调跨多个请求的优化。因此，当大量请求共享某些模式时，例如 system prompt、few-shot 示例或多轮对话，SGLang 尤其有效。

### RadixAttention：复用前缀缓存

RadixAttention 可能是 SGLang 最有特色的创新。vLLM 的 PagedAttention 优化单个请求的 KV cache 内存管理，而 RadixAttention 则通过为共同前缀共享 KV cache 来优化多个请求。vLLM 的 prefix caching（近期版本默认开启）也能通过对共享 token block 进行哈希实现类似复用；RadixAttention 则维护显式的 radix tree，并将前缀查找直接与 batch 调度关联。大量请求共享较长且完全相同的前缀时，就能体现收益，例如 system prompt、few-shot 模板或多轮对话的早期轮次。

以典型 AI 助手部署为例。每个请求都以相同的 system prompt 开头：“You are a helpful assistant. You provide accurate, helpful responses...”。该 system prompt 可能长达 500 个 token。传统系统中，若 100 名用户同时发送请求，系统就会为这段 500-token 前缀计算 100 次 KV cache，造成大量计算和内存浪费。

RadixAttention 将 KV cache 组织成 radix tree（也称 prefix tree）以解决这一问题。在这种数据结构中，共同前缀只存储一次，并由所有使用该前缀的请求共享。新请求到达时，系统在树中找到最长匹配前缀，复用这部分已有 KV cache，只计算新 token 的 KV cache。请求完成后，共享前缀保留在树中供后续复用，独有后缀则可被淘汰。

<!-- PDF page 364 -->

![图 7.3（保留原图英文标注）](assets/original/page-364-image-01.png)

**图 7.3：RadixAttention 的前缀共享。**

图 7.3 展示 RadixAttention 如何跨请求共享 KV cache。假设三个请求使用共同的 system prompt：`You are helpful. What is Python?`、`You are helpful. Explain ML.` 和 `You are helpful. Write code.`。Radix tree 只存储一份共同前缀 `You are helpful. `（绿色节点），每个请求独有的后缀分别存储（黄色节点）。

前缀 `You are helpful. ` 的 KV cache 只计算一次，供三个请求共享；各个独有后缀则分别计算。共享同一前缀的请求越多，节省的资源就越多。

性能收益显著，但取决于工作负载特征。对于有较长共享前缀的负载，例如 system prompt、few-shot 示例和多轮对话，RadixAttention 最多可减少 90% 的 prefill 计算。对于不共享前缀的负载，例如独有 prompt 或单轮交互，收益很小。因为共享前缀只存一份、而非每个请求各存一份，内存效率也会提高。缓存命中请求的延迟可降低到原来的约二分之一至三分之一。每个请求占用的内存减少后，还能使用更大的 batch，从而提高吞吐量。

SGLang 的调度器能够感知 radix cache，并据此优化 batch 的组织方式。在选择下一个要运行的 batch 时，调度器根据请求的最长匹配前缀长度排序，优先处理共享前缀更长的请求，以尽可能提高缓存命中率和 GPU 利用率。

<!-- PDF page 365 -->

缓存也与会话亲和性结合使用。当同一个会话的请求被路由到同一个 worker 时，该 worker 上的 radix tree 会积累对话历史。后续消息可以复用先前轮次缓存的 KV，从而大幅降低多轮交互的延迟。不过，当对话越来越长、内存被填满时，会发生什么？

![图 7.4（保留原图英文标注）](assets/original/page-365-image-01.png)

**图 7.4：RadixAttention 树的演化与 LRU 淘汰（1）。来源：Zheng 等，2023 年。**

图 7.4、7.5 和 7.6 展示一棵 radix tree 从初始到成熟的生命周期。面板（1）中树为空，还没有请求到达。面板（2）显示第一个聊天会话：`You are a helpful assistant. User: Hello! Assistant: Hi!` 成为一个节点。面板（3）中，后续消息延长这一对话时，树会重组：原有内容拆分为共享前缀节点和承载后续 `User: Solve this problem...` 的新分支。

更多用户到来后，树的作用才真正显现。面板（4）显示多个聊天会话都以 `You are a helpful assistant.` 开头，并从同一个共享前缀节点分支。一个用户问 `Hello!`，另一个问 `What can you do?`，第三个则提出其他问题。System prompt 只保存一次，由所有会话共享。

![图 7.5（保留原图英文标注）](assets/original/page-365-image-02.png)

**图 7.5：RadixAttention 树的演化与 LRU 淘汰（2）。来源：Zheng 等，2023 年。**

但内存是有限的。面板（5）、（8）和（9）展示了内存压力下的情况。当新请求需要空间时，SGLang 的 LRU（Least Recently Used，最近最少使用）策略开始发挥作用。面板（5）中，较旧且不活跃的对话节点（c）被淘汰，以橙色虚线框和 `X` 标记，为 `Write a story...` 腾出空间。

<!-- PDF page 366 -->

![图 7.6（保留原图英文标注）](assets/original/page-366-image-01.png)

**图 7.6：RadixAttention 树的演化与 LRU 淘汰（3）。来源：Zheng 等，2023 年。**

面板（8）和（9）中，随着内存压力增加，整条对话分支都会消失，但频繁访问的 system prompt 和活跃会话会保留下来。这棵树会自行剪枝，保留重要内容、丢弃不再需要的内容。

截至 SGLang v0.5，RadixAttention 的底层实现采用两级内存池。第一级将每个请求映射到其 token 对应的 KV cache 索引；第二级存储真正的 KV cache 数据，其组织形式为 `[num_layers, max_tokens, num_heads, head_dim]`。Radix tree 位于这些内存池之上，跟踪已经缓存的前缀，并支持高效查找和共享。

### 使用 XGrammar 进行结构化输出解码

许多应用要求 LLM 生成特定格式的输出：例如 API 响应所需的 JSON、数据库查询所需的 SQL，或特定领域任务的自定义 schema。最直接的约束解码方式是在每一步根据语法规则检查 token，并屏蔽无效 token。但对于 Llama-3 这样的 128K token 词表，每一步都检查所有 token 的计算开销过高。

SGLang 默认通过 XGrammar 处理结构化输出，也可以使用 Outlines 和 llguidance 作为其他 grammar backend。XGrammar 针对上下文无关规则（context-free rules）将有效 token 集预编译为有限状态机。例如，生成布尔值时，仅 `true` 和 `false` token 保持有效。这种预编译覆盖典型 JSON 或 schema 约束中的大多数 token。对于括号平衡等上下文相关规则（context-sensitive rules），原文称其使用 pushdown automata（下推自动机）和基于树的栈管理，避免开销较大的栈快照。

> 译注（原书表述疑点）：上段保留原书对语法类别的表述。一般的括号平衡语言属于上下文无关语言；有限状态机不能完整识别任意上下文无关语法。因此，不宜将这里对预编译和下推自动机的概述当作严格的形式语言分类。

这样便能以很小的开销生成满足格式约束的结构化输出。针对已运行的 server，可以发起以下兼容 OpenAI 的调用：

<!-- PDF page 367 -->

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Extract: John is 30 years old, lives in NYC"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "age": {"type": "number"},
            "city": {"type": "string"}
          },
          "required": ["name", "age"]
        }
      }
    }
  }'
```

对于离线批处理作业，可以通过 Python Engine 的 `sampling_params` 传入相同的 schema：

```python
import json
from sglang import Engine

llm = Engine(model_path="Qwen/Qwen2.5-0.5B-Instruct")
schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
    "required": ["name", "age"],
}
outputs = llm.generate(
    ["Extract: John is 30 years old, lives in NYC"],
    {"max_new_tokens": 100, "json_schema": json.dumps(schema)},
)
print(outputs[0]["text"])
```

XGrammar 广泛支持上下文无关语法，包括 JSON、SQL、领域特定语言以及应用需要的其他结构化格式。

<!-- PDF page 368 -->

### 算子融合

现代 GPU 的计算速度很快，但每次 kernel 启动都有开销。如果层归一化、线性投影和激活分别使用独立 kernel，就会发生多次启动及额外的内存传输。SGLang 为常见 Transformer 模式提供融合 CUDA kernel，包括层归一化加线性运算加激活、attention 输出投影，以及把 MoE 路由与 expert GEMM 融合的 kernel。这样，中间结果可以留在寄存器中，而不必经由全局内存往返。对于 MoE 模型，专用 kernel 将专家路由与计算结合起来，以减少 all-to-all 开销。

### 零开销调度器

传统推理系统串行执行调度与计算：CPU 调度下一批次，然后 GPU 计算，再由 CPU 处理结果并再次调度。CPU 工作时 GPU 处于空闲状态，调度器的开销可能占总耗时的 50% 甚至更多。

SGLang 的零开销调度器通过将 CPU 调度与 GPU 计算重叠来消除这种空闲时间。关键在于：GPU 处理批次 N 时，CPU 可以准备批次 N+1，并处理批次 N−1 的结果。GPU 无须等待 CPU。

![图 7.7：串行调度器与零开销调度器](assets/original/page-368-image-01.png)

**图 7.7：串行调度器与零开销调度器。**

图 7.7 展示了两者的差别。串行调度器（上方）中，CPU 与 GPU 交替工作：调度时 GPU 空闲，计算时 CPU 空闲。零开销调度器（下方）中，CPU 工作（预调度、启动、后处理）与 GPU 计算相互重叠。GPU 处理一个批次时，CPU 准备下一批次并处理上一批次的结果。GPU 无须等待。

<!-- PDF page 369 -->

调度器将 CPU 工作分成两个逻辑部分。“Scheduler CPU”负责预调度（收集请求、在 radix tree 中匹配前缀、分配内存）和后调度（检查完成条件、移除已完成请求、更新缓存）。“Launch CPU”负责 kernel 启动和结果处理。它们操作的是不同批次，因此可以重叠执行。

为了实现这种重叠，SGLang 使用 token 占位符机制。调度器向 GPU 派发批次后不会等待结果，而是分配占位 token，并继续调度下一批次。后台线程监视 GPU 是否完成，结果就绪后用实际 token 替换占位符。

性能收益十分明显：相较串行调度，吞吐量最高可以提高到 2 倍；由于 GPU 始终保持忙碌，端到端延迟也更低。

## 基于路由器的分布式架构

除了核心执行引擎，SGLang 还将请求级路由作为一种扩展手段，补充传统模型并行。这并不替代 TP/PP——SGLang 与 vLLM 一样支持它们。对于模型能够放入单个 worker 的工作负载，路由提供了另一种扩展维度。

关键区别在于：使用 TP/PP 时，不可能消除层内同步——TP 仍需要 all-reduce，PP 仍需要流水线交接。基于路由器的扩展消除的是请求间同步。每个 worker 独立处理请求，worker 之间没有协调开销。路由器依据负载、缓存局部性和会话亲和性分配流量。

准确地说，这种架构消除的是跨请求同步，即处理不同请求的 worker 之间不需要协调；它没有消除层内集合通信操作：TP 仍需要 all-reduce，PP 仍需要流水线交接，EP 仍需要 all-to-all。如果每个 worker 内部使用 TP=8，那么这 8 张 GPU 在每一层仍需同步，路由器不会改变这一点。路由器消除的是不同 worker 之间相互协调的需要。

当模型能放入单张 GPU 或较小的 TP 组（2–8 张 GPU）时，这一点最有价值。对于必须在大量 GPU 上广泛使用 TP/PP 的超大模型，路由器增益不大，因为限制依然来自模型并行。但对于承载高 QPS 的较小模型，路由能够实现水平扩展，而无须承担传统数据并行的通信开销。

<!-- PDF page 370 -->

### SGLang Model Gateway 架构

SGLang Model Gateway（原名 SGLang Router）是实现请求级路由的组件。它位于多个 SRT 实例之前，依据复杂策略分发流量，同时提供企业级可靠性功能。

网关架构有两个主要层次：控制平面和数据平面。控制平面管理 worker 生命周期，包括发现 worker、跟踪其负载、监测健康状况，以及处理注册和移除。数据平面负责通过多种协议（HTTP、gRPC）进行实际请求路由，并内置重试、熔断器和限流等可靠性功能。

控制平面由多个协作组件组成。Worker Manager 发现 worker 的能力，并跟踪实时负载统计。Health Checker 持续探测 worker 以确认可用性，在 worker 故障时更新熔断器状态。Load Monitor 为路由策略提供有关待处理请求、活跃会话和资源利用率的实时统计。在 Kubernetes 部署中，Service Discovery 自动使 worker 注册表与 Pod 生命周期保持一致。

数据平面实现了多种路由器。HTTP Router 处理标准 OpenAI-compatible 端点（`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings` 等），支持流式与非流式模式。Prefill/Decode Router 协调分离部署的工作负载，合并 prefill 和 decode 阶段的元数据。gRPC Router 为性能关键部署提供更高吞吐量，并内置原生 tokenization 和推理解析器支持。

在可靠性方面，网关使用带抖动的指数退避重试、以 worker 为作用范围且在 worker 不健康时自动故障转移的熔断器，以及带排队功能的 token bucket 限流。可观测性由 Prometheus 指标（延迟、吞吐量、缓存命中率）、OpenTelemetry tracing 和结构化日志提供。

### 基于路由器的架构适用的场景

当架构优势与工作负载特征相符时，基于路由器的扩展尤其有效。高 QPS 交互式工作负载，例如聊天机器人平台、企业多租户部署，以及处理超过 100K 并发会话的系统，最能受益于路由器的缓存感知策略；这些策略能充分利用 RadixAttention 的前缀共享。

多轮对话也是适合的场景。会话亲和性将一次对话的所有轮次保留在同一 worker 上，而前面消息的 KV cache 已在该 worker 上准备好。当用户追问“What about Python?”时，worker 无须重新计算 system prompt 或上一轮交互，因为这些内容都已缓存。再结合 RadixAttention 在用户之间共享前缀的能力，后续请求的延迟可以降至原来的约 1/2–1/3。

<!-- PDF page 371 -->

不过，这种收益有条件：工作负载必须是实际存在前缀复用的对话。一次性 prompt 不会获得这些收益。

PD disaggregation 允许独立扩展 prefill worker（受计算能力限制）和 decode worker（受内存带宽限制）。SGLang 路由器协调这两个 worker 池，并在它们之间传输 KV cache。某个 worker 故障时，路由器会绕开它，无须重新分片模型权重或重启分布式进程组。

但基于路由器的架构并非在所有情况下都更好。对于批量推理，多经过路由器这一跳会增加延迟，却没有缓存局部性的收益，此时直接使用模型并行更合适。对于需要在大量 GPU 上广泛使用 TP/PP 的超大模型（70B+），由于瓶颈仍然在模型并行，路由器增益很小。对于只关心吞吐量而不关心延迟的工作负载，vLLM 的 continuous batching 可能因不承担路由开销而获得更高效率。

## Prefill/Decode 分离

SGLang 最强大的分布式模式之一是 prefill/decode（PD）disaggregation。现代服务技术栈中也存在同样的拆分方式：DistServe 和 Mooncake 较早介绍了这一设计；vLLM 和 NVIDIA Dynamo 也提供类似模式。背后的动机是共通的。回顾[第 6 章](#chapter-06)：prefill 并行处理整个 prompt，受计算能力限制；decode 一次生成一个 token，受内存带宽限制。这两个阶段的资源需求根本不同。

![图 7.8：Prefill 与 decode 的资源利用率](assets/original/page-371-image-01.png)

**图 7.8：Prefill 与 decode 的资源利用率。**

图 7.8 说明了分离为何合理。Prefill 并行处理大量 token，计算利用率很高（85%），但内存带宽利用率中等（40%）。Decode 一次生成一个 token，计算利用率较低（25%），却因反复加载 KV cache 而具有很高的内存带宽利用率（90%）。

<!-- PDF page 372 -->

这两种相反的资源使用特征意味着：在同一硬件上混合运行两个阶段，会导致利用率不理想——任何时刻，总有计算能力或内存带宽未得到充分利用。

统一系统中，prefill 与 decode 争用相同资源。耗时很长的 prefill 可能阻塞 decode worker，导致等待 token 的用户遇到延迟尖峰。在数据并行部署中，一个 worker 可能执行 prefill，而另一个执行 decode，从而使延迟不一致。

PD disaggregation 通过完全分离工作负载来解决这个问题。专门的 prefill worker 负责初始 prompt 处理，并针对计算吞吐量优化；专门的 decode worker 负责 token 生成，并针对低延迟优化。路由器先将新请求发给 prefill worker，再把 KV cache 传给 decode worker 进行生成。

这与 vLLM 的 pipeline parallelism（PP）有本质区别。PP 将模型层拆分到不同 stage，要求 stage 之间严格同步——每个 stage 都必须等待前一个 stage。PD disaggregation 拆分的是工作负载类型，而不是模型层，因此可独立扩展而不产生同步开销。

### PD disaggregation 架构

PD disaggregation 的数据流涉及控制平面和数据平面，两者均由路由器编排。

![图 7.9：PD disaggregation 架构](assets/original/page-372-image-01.png)

**图 7.9：PD disaggregation 架构。**

图 7.9 展示了完整流程。一个路由器同时处理入口和出口。在阶段 1，请求到达，路由器将其派发给 prefill worker（受计算能力限制）。路由器还选择将由哪个 decode worker 执行生成；这是控制平面（虚线箭头）。在阶段 2，prefill worker 通过 RDMA 或 Mooncake，将 KV cache block 直接传给选定的 decode worker；这是数据平面，即绕过路由器的 worker 间传输。

<!-- PDF page 373 -->

随后，decode worker（受内存带宽限制）生成 token，经由路由器流式返回客户端。注意，原始 prompt 从不发送给 decode worker；它们只接收来自 prefill worker 的 KV cache block。

这种架构收益显著。Prefill 和 decode worker 可以独立扩展：prompt 处理成为瓶颈时，增加 prefill worker；更关注生成延迟时，增加 decode worker。不同工作负载还可以使用不同硬件：prefill 使用高计算能力 GPU，decode 使用针对内存优化的 GPU。故障隔离也有所改善，因为 prefill worker 故障不会影响正在进行的 decode 操作。

### 传输引擎

PD disaggregation 的关键挑战是将 KV cache 从 prefill worker 传给 decode worker。对于长上下文，这些缓存可能达到数 GB，因此高效传输对于维持低延迟至关重要。

SGLang 支持针对不同网络结构优化的多种传输引擎。Mooncake 使用 RDMA（Remote Direct Memory Access，远程直接内存访问），实现无须 CPU 参与的内存到内存直接传输，在 InfiniBand 网络上获得最低延迟。NIXL 提供基于 UCX 的接口，适用于不同网络结构（InfiniBand、Ethernet），以部分性能为代价换取灵活性。ASCEND 专用于 Huawei Ascend NPU 部署。

### PD disaggregation 设置

设置 PD disaggregation 需要启动 prefill worker、decode worker，以及配置为协调二者的路由器。以下是使用 Mooncake 传输引擎的完整示例。

首先安装传输引擎：

```bash
uv pip install mooncake-transfer-engine
```

启动 prefill worker。`--disaggregation-mode prefill` 将 worker 配置为仅执行 prefill；`--disaggregation-ib-device` 指定 RDMA 传输使用的 InfiniBand 设备：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode prefill \
    --port 30000 \
    --disaggregation-ib-device mlx5_roce0
```

<!-- PDF page 374 -->

在另一张 GPU 上启动 decode worker：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode decode \
    --port 30001 \
    --base-gpu-id 1 \
    --disaggregation-ib-device mlx5_roce0
```

最后，启动启用 PD disaggregation 的路由器：

```bash
python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://127.0.0.1:30000 \
    --decode http://127.0.0.1:30001 \
    --host 0.0.0.0 \
    --port 30000
```

> 译注（原书示例冲突）：这里路由器的 `--port 30000` 与前页 prefill worker 的端口相同，且 worker 地址使用本机回环地址。若按此示例在同一主机启动，监听端口会冲突。代码按原书保留；本章后面的 Mooncake 完整示例使用路由器端口 `8080`。

若使用支持不同网络结构的 NIXL 后端，将 `--disaggregation-ib-device mlx5_roce0` 替换为 `--disaggregation-transfer-backend nixl`。

## 分布式推理架构与并行策略

SGLang 的核心创新（RadixAttention、零开销调度器）作用于执行引擎层面。在扩展方面，SGLang 既支持传统并行策略（TP/PP/EP），也支持基于路由器的请求分发。理解何时采用各类方法，以及如何将它们组合起来，对于构建可扩展推理系统至关重要。

SGLang 支持四个可按需组合的并行维度。Tensor Parallelism（TP）在节点内的 GPU 之间拆分模型权重，使用 all-reduce 同步。Pipeline Parallelism（PP）在 GPU 或节点之间拆分模型层，stage 之间采用点对点通信。Data Parallelism（DP）在多个 worker 上复制模型，各 worker 独立处理不同请求。Expert Parallelism（EP）将 MoE 专家分布在不同设备上，使用 all-to-all 通信进行 token 路由。

这些维度相乘：TP=8、PP=2、DP=4、EP=2 时，将使用 8 × 2 × 4 × 2 = 128 张 GPU。但关键在于，SGLang 的路由器架构提供了传统 DP 之外的选择：可以在路由器后运行相互独立的 worker，无须同步开销，而不必采用训练中那种带同步的数据并行方式复制模型。

<!-- PDF page 375 -->

### Tensor Parallelism：权重分片

模型过大、无法放入单张 GPU 时，tensor parallelism（TP）会将模型权重拆分到多张 GPU。SGLang 的 TP 实现采用与 vLLM 相同的 Megatron 风格算法：列并行与行并行线性层配合 all-reduce 通信，但针对 SGLang 调度器与 RadixAttention 进行了适配。

核心思路很直接：每层权重按 TP rank 分区，每张 GPU 存储 1/TP 的权重，每层后的 all-reduce 将部分结果合并。对于 attention 层，QKV 投影按列拆分到不同 rank。对于 MLP 层，up projection 使用列并行，down projection 使用行并行。

通信开销相当大：每个 attention 层和 MLP 层之后都要执行 all-reduce。因此，TP 对网络拓扑非常敏感；同一 TP 组内所有 GPU 通过单节点内的 NVLink 互连时，效果最好。跨节点 TP 也可以实现，但需要 InfiniBand 等高带宽互连。

以下是在单个 8 GPU 节点上配置 TP 的方法：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 8
```

对于多节点 TP（模型过大、单节点无法容纳时），需要指定分布式初始化地址和节点 rank：

```bash
# 节点 0
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
# 节点 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 1
```

<!-- PDF page 376 -->

### Pipeline Parallelism：层分片

Pipeline parallelism（PP）沿模型深度在 GPU 或节点之间拆分模型。TP 水平拆分每一层，而 PP 将连续的层分配到不同 stage。例如，Stage 0 负责第 0–7 层，Stage 1 负责第 8–15 层，以此类推。

其通信模式比 TP 简单：相邻 stage 之间进行点对点传输，而不是所有 rank 之间执行 all-reduce。因此，PP 更适合带宽有限的跨节点部署。

PP 面临的挑战是流水线气泡，即开始和结束处理时流水线尚未填满所产生的空闲时间。启动期间，后续 stage 等待前面 stage 产生输出；排空期间，较早的 stage 先于后续 stage 完成。多种技术（micro-batching、virtual pipeline parallelism）有助于尽可能缩小气泡，但无法彻底消除。

PP 通常与 TP 结合：节点内部使用 TP（利用 NVLink 的高带宽），节点之间使用 PP（可以接受带宽较低的互连）：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 8 \
    --pp 4 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
```

### Data Parallelism：请求级复制

Data parallelism（DP）在多个 worker 上复制模型，每个 worker 处理不同请求。与 TP 和 PP 不同，推理过程中 worker 之间没有通信，每个 worker 都独立运行。

这正是 SGLang 路由器架构的优势所在。传统 DP（训练中使用的方式）需要梯度同步，而推理 worker 实际上彼此独立。SGLang 路由器提供智能请求分发，不引入同步开销。

DP 和 TP 之间的取舍很明确：

<!-- PDF page 377 -->

| 方面 | 数据并行 | 张量并行 |
| --- | --- | --- |
| 内存 | 每个 worker 保存完整模型 | 每个 worker 保存 1/TP 的模型 |
| 通信 | 无（推理时） | 每层执行 all-reduce |
| 延迟 | 较低（无需同步） | 较高（有同步开销） |
| 吞吐量 | 小批次时更高 | 大批次时更高 |
| 可扩展性 | 受模型大小限制 | 可扩展到非常大的模型 |

对于能放入单张 GPU 的模型，结合路由器进行分发的 DP 几乎总是优于 TP。它能提供更低的延迟（无需同步）、更好的容错性（worker 相互独立），以及 TP 无法提供的会话亲和性等特性。

下面是带路由器的最简单 DP 配置：

```bash
# 工作进程 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# 工作进程 2
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30001
# 路由器
python -m sglang_router.launch_router \
    --worker-urls http://worker1:30000 http://worker2:30001 \
    --policy cache_aware
```

<!-- PDF page 378 -->

### 混合并行：组合多种策略

实际部署通常会组合多种并行策略。最常见的模式是在节点内部使用 TP（利用 NVLink），再结合跨节点 PP 或基于路由器的 DP。

对于需要多个节点的大模型，通常采用 TP+PP。假设 4 个节点共有 32 张 GPU，可以使用 TP=8（每个节点内部）和 PP=4（跨节点）。每个流水线 stage 都有一个由 8 张 GPU 组成的 TP 组，各 stage 通过点对点传输进行通信。

对于模型能放入较小 GPU 组的高吞吐量部署，TP+DP（通过路由器实现）通常更好。例如，有 16 张 GPU 时，可以运行 4 个独立 worker，每个使用 TP=4。路由器在 worker 之间分配请求，不会产生同步开销。

对于 MoE 模型，专家并行（EP）又增加了一个维度。大型 MoE 部署可以在节点内部使用 TP=4，在成对节点之间使用 PP=2，并以 EP=16 分布专家。通信模式会变得复杂：TP 使用 all-reduce，PP 使用点对点通信，EP 使用 all-to-all，但各并行维度彼此正交，可以独立配置。

### 通信模式

每种并行策略都有典型的通信模式。理解这些模式有助于选择合适的策略并优化性能。

**张量并行**在每层之后使用 all-reduce。每张 GPU 将自己的部分结果发送给其他所有 GPU，然后所有 GPU 都计算总和。每层的通信量为 O(hidden_size × batch_size)，而且通信十分频繁，每个注意力层和 MLP 层之后都会发生。因此，TP 对互连带宽高度敏感。

**流水线并行**在相邻 stage 之间使用点对点通信。只有相邻 stage 需要通信，而且只发送激活值（不发送梯度，因为这里是推理）。通信量与 TP 类似，但频率较低：每个 micro-batch 通信一次，而不是每层一次。

**专家并行**使用 all-to-all 通信进行 token 路由。每张 GPU 发送应交给远程专家的 token，并接收应交给本地专家的 token。这种通信模式比 TP 或 PP 更复杂，因为路由依赖数据：不同 token 会发往不同专家。

**基于路由器的 DP** 在推理过程中没有通信。每个 worker 独立运行，路由器负责请求分发。这就是基于路由器的架构在合适的工作负载下能够实现更低延迟的原因。

为了优化通信，SGLang 支持通信与计算重叠（通过 `--tp-comm-overlap` 启用）、拓扑感知的放置策略（将 TP 组保持在 NVLink 域内），

<!-- PDF page 379 -->

以及多种通信后端（用于一般场景的 NCCL、用于 MoE 的 DeepEP、用于 RDMA 的 Mooncake）。

### 多节点 SGLang 部署

SGLang 支持两种根本不同的多节点部署方式。对于单个节点容纳不下的大模型，可以跨节点使用张量并行（TP）和/或流水线并行（PP），这与 vLLM 类似。对于较小的模型，则使用基于路由器的架构，在每个节点上运行 worker 副本，这是 SGLang 的独特方式。

具体选择取决于模型大小和工作负载特征。基于路由器的部署避免了通信开销，还支持会话亲和性等功能，但要求每个节点都能保存完整模型。TP/PP 部署能够服务单个节点无法容纳的大模型，但会引入同步开销。

#### 使用张量并行的多节点部署

对于需要跨节点 TP 的模型，需要配置分布式初始化。`--dist-init-addr` 参数指定用于 NCCL 初始化的主节点地址。每个节点需要唯一的 `--node-rank`（主节点为 0；worker 为 1、2、……），`--nnodes` 则指定节点总数。

下面的示例将模型部署到 2 个节点上，采用 TP=16（每个节点 8 张 GPU）：

```bash
# 节点 0（主节点）
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
# 节点 1（工作节点）
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 1
```

将 `172.16.4.52:20000` 替换为主节点的 IP 地址和一个可用端口。两个节点都必须能够访问该地址，以完成 NCCL 初始化。

<!-- PDF page 380 -->

#### 基于路由器的多节点部署

对于能够放入单个节点（或较小 TP 组）的模型，基于路由器的部署通常更好。每个节点运行一个持有完整模型的独立 worker，路由器在它们之间分配请求。

![图 7.10：基于路由器的多节点部署](assets/original/page-380-image-01.png)

*图 7.10：基于路由器的多节点部署*

图 7.10 展示了基于路由器的架构。缓存感知路由器将请求分发到各 worker 节点，每个节点都保存完整模型。worker 独立处理请求，彼此之间不进行同步。这是该架构相对于模型并行的关键优势：在模型并行中，worker 每一层都必须相互协调。

配置很简单。在每个节点上启动一个 worker：

<!-- PDF page 381 -->

```bash
# 节点 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# 节点 2
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# 节点 3
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
```

然后配置路由器，在各 worker 之间分发请求：

```bash
python -m sglang_router.launch_router \
    --worker-urls \
        http://node1:30000 \
        http://node2:30000 \
        http://node3:30000 \
    --policy cache_aware \
    --port 8080
```

`cache_aware` 策略根据前缀匹配来路由请求，从而尽可能提高 RadixAttention 缓存命中率。对于基于会话的工作负载，具有相同 `session_id` 的请求会路由到同一个 worker，使多轮对话之间保持 KV 缓存局部性。

#### 路由策略与负载均衡

路由器的策略决定请求如何分配到各 worker。SGLang 提供了多种针对不同场景优化的策略。

对于大多数工作负载，推荐采用**缓存感知策略**。它为每个 worker 维护一棵近似的基数树，跟踪可能已经缓存的前缀。请求到来时，路由器会找到前缀匹配最好的 worker。如果匹配程度超过阈值，请求就会发给该 worker（缓存命中）；否则，回退到负载均衡。这种策略能够最大限度地发挥 RadixAttention 的优势，同时防止任何单个 worker 过载。

```bash
python -m sglang_router.launch_router \
    --worker-urls http://node1:30000 http://node2:30000 \
    --policy cache_aware \
    --cache-threshold 0.5 \
    --balance-abs-threshold 10 \
    --balance-rel-threshold 1.5
```

**轮询策略**将请求均匀分配给各 worker，不考虑缓存状态。它简单且可预测，适用于请求不共享前缀，或希望负载均匀分布的场景。

<!-- PDF page 382 -->

**最短队列策略**将请求路由到待处理请求最少的 worker。这种方式能够适应请求长度的变化：正在处理长请求的 worker 自然会收到更少的新请求。

**二选一策略**随机抽取两个 worker，并选择负载较低的那个。它能实现良好的负载分布，同时比检查所有 worker 的开销更低，是负载均衡文献中的一种经典技术。

#### 会话亲和性与缓存局部性

会话亲和性是 SGLang 面向对话工作负载最强大的功能之一。其思路很简单：同一段对话的请求应该发送到同一个 worker，因为前几轮对话的 KV 缓存已经在那里预热。

当带有 `session_id` 的请求到达时，路由器会检查该会话是否已有映射。如果有，而且映射到的 worker 健康，请求就发送给该 worker。否则，路由器根据策略选择一个 worker，并创建新的映射。

延迟方面的收益非常显著。对话中的第一条消息需要完整的 prefill，即为整个提示计算 KV 缓存。但后续消息可以复用前几轮缓存的 KV，跳过大部分 prefill 计算。实际应用中，这意味着对话后续请求的延迟可降低至原来的 1/2–1/3。

这是 vLLM 的模型并行难以轻松提供的能力。在 TP/PP 部署中，没有天然可以路由到的“worker”，因为模型分布在所有 GPU 上。需要显式管理会话状态，而且可能需要在请求之间转移状态。SGLang 基于路由器的架构使会话亲和性自然地成为设计的一部分。

#### 容错

基于路由器的架构天然具备容错能力。路由器通过定期探测每个 worker 的 `/health` 端点，持续监测 worker 的健康状态。当某个 worker 故障或无响应时，路由器会自动将其移出活跃池，并将流量重新分配给健康的 worker。

熔断器可以防止级联故障。如果某个 worker 连续失败（通常为连续 5 次），路由器会将其熔断，在一段超时时间内停止向该 worker 发送请求。超时后，路由器会发送一个探测请求：如果成功，worker 重新加入池中；否则，继续保持熔断状态。

会话迁移用于处理持有活跃会话的 worker 发生故障的情况。路由器将受影响的会话重新映射到健康的 worker。代价是必须在新 worker 上重新计算 KV 缓存，因此迁移后的首个请求会产生完整的 prefill 延迟。但后续请求可以受益于新 worker 上已经预热的缓存。

<!-- PDF page 383 -->

这种容错能力自然源于架构本身。相比之下，TP/PP 部署要求所有 rank 都可用，单张 GPU 的故障就可能导致整个服务组停止工作。

### MoE 模型的专家并行

第 5 章和第 6 章介绍了 MoE 架构与专家并行的基础：token 如何路由到专家、专家如何分布在各 GPU 上，以及由此需要的 all-to-all 通信模式。这里重点介绍 SGLang 针对 MoE 推理的具体优化。

MoE 推理的挑战在于 all-to-all 通信可能占据运行时间的主要部分，尤其是在大批次下。SGLang 通过专用后端和通信重叠技术应对这一问题。

对于 all-to-all 通信，SGLang 提供多种后端。DeepEP 针对跨节点 MoE 部署进行了优化，是多节点配置的推荐选择。Mooncake 在 DeepEP 的基础上增加了 RDMA 支持，可在 InfiniBand 网络上实现更低延迟。对于希望使用 all-reduce 而非 all-to-all 的混合 EP+TP 配置，可以选择 `"none"` 后端。

对于实际的专家计算（每个专家内部的矩阵乘法），SGLang 提供 DeepGEMM（专门针对 MoE 模式优化）、Triton（灵活且可移植）和 CUTLASS（NVIDIA 的高性能 GEMM 库）。`"auto"` 设置会根据硬件选择最佳选项。

基本的 MoE 部署如下：

```bash
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --ep 8 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm
```

对于 Qwen3-235B 这样更大的模型，需要将 EP 与其他并行维度结合：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-235B-A22B \
    --tp 4 --ep 16 --pp 2 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm \
    --enable-dp-attention
```

<!-- PDF page 384 -->

`--enable-dp-attention` 标志对于 KV 头较少的模型（例如使用 MLA 的模型）尤其重要。它避免在各 TP rank 之间重复保存 KV 缓存，否则会浪费内存。

SGLang 最具特色的 MoE 优化是通信重叠。双批次重叠（Two-Batch Overlap，TBO）将批次拆成多个 micro-batch，并以流水线方式执行：当一个 micro-batch 进行 all-to-all 通信时，另一个进行注意力计算。通过将通信延迟隐藏在计算之后，这种方法几乎可以使吞吐量翻倍。单批次重叠（Single-Batch Overlap，SBO）使用多个 CUDA stream，在单个批次内部实现类似收益。可以通过 `--enable-two-batch-overlap` 或 `--enable-single-batch-overlap` 启用它们。

为了获得最佳效果，应尽可能将 EP 组保持在 NVLink 域内。all-to-all 是带宽密集型操作，而 NVLink 的 600+ GB/s 带宽远超跨节点互连。

### 推测解码

推测解码是一种能够显著加速推理的优化技术。核心思路是使用更小、更快的“草稿”模型预测多个 token，再由更大的“目标”模型并行验证它们。

传统解码一次生成一个 token，每一步都需要对整个模型执行完整的前向传播。这是受内存带宽限制的过程：GPU 的大部分时间都用来加载模型权重，而不是计算。推测解码通过将多个验证步骤合并成批次来改变这一点。

其工作方式如下。草稿模型（通常为目标模型大小的 1/2–1/4）快速生成 N 个草稿 token。然后，目标模型在一次前向传播中验证全部 N 个 token。如果所有草稿 token 都与目标模型原本会生成的结果一致，就能以一次前向传播的成本获得 N 个 token，即 N 倍加速。如果某些 token 不匹配，则从第一个不匹配的位置开始使用目标模型的输出，并驱逐被拒绝 token 的 KV 缓存。

实际的接受率取决于草稿模型对目标模型的近似程度。对于匹配良好的模型组合（同一系列、相同训练数据），70–90% 的接受率很常见，可带来 2–4 倍加速。

SGLang 支持使用可配置草稿模型的推测解码：

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-7B-Instruct \
    --speculative-draft-model-path Qwen/Qwen2.5-0.5B-Instruct \
    --speculative-num-draft-tokens 4
```

<!-- PDF page 385 -->

草稿模型和目标模型应共享相同的 tokenizer 和词表。使用同一系列的模型（例如使用 Qwen2.5-0.5B 作为 Qwen2.5-7B 的草稿模型）通常能获得最佳效果。

推测解码与 RadixAttention 能够很好地叠加。RadixAttention 通过复用共享前缀的 KV 缓存减少 prefill 时间，改善首 token 延迟（TTFT）。随后，推测解码通过每次前向传播生成多个 token，加速 decode 阶段。二者结合能够显著降低对话工作负载的端到端延迟：RadixAttention 处理前缀，推测解码处理生成。

### 数据并行注意力

数据并行注意力（Data Parallel Attention，DP Attention）是 SGLang 针对 KV 头较少的模型进行的优化，例如采用多头潜在注意力（Multi-Head Latent Attention，MLA）的模型。它解决的问题较为隐蔽，却很重要。

在传统张量并行中，QKV 投影会在各 GPU 之间拆分。但当 KV 头数少于 TP 大小时，KV 头必须在 GPU 之间复制。对于只有 1 个 KV 头、TP=8 的模型，8 张 GPU 中的每一张都保存一份完整的 KV 缓存，造成 8 倍的内存浪费。

DP Attention 采取另一种方式。它不使用 TP 拆分注意力计算，而是使用数据并行：每张 GPU 独立处理不同的请求，不重复保存 KV 缓存。在 MLP 层之前，通过 all-gather 汇集所有 GPU 的注意力输出。然后，MLP 采用张量并行运行（因为 MLP 没有 KV 缓存问题），再将输出切分回各 GPU。

对于 KV 头较少的模型，由于不再因重复的 KV 缓存而浪费内存，解码吞吐量最高可提升至 1.9 倍。启用方式如下：

```bash
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --enable-dp-attention \
    --dp-size 8 \
    --tp-size 8
```

DP Attention 最有利于注重内存效率的大批次场景。对于低延迟、小批次场景，all-gather 开销可能超过收益。

### 生产部署模式

合适的部署模式主要取决于模型大小。对于参数少于 10B、能够放入单张 GPU 的模型，基于路由器的数据并行几乎总是最佳

<!-- PDF page 386 -->

选择：每个节点运行完整模型，路由器通过缓存感知路由和会话亲和性分配请求。对于对话工作负载，这种配置通常可实现 50–100 ms 的 TTFT、1000+ QPS，以及 60–80% 的缓存命中率。

对于参数在 10B 到 100B 之间、需要 2–8 张 GPU 的模型，在每个节点内使用张量并行，在节点之间使用基于路由器的分发。每个节点运行一个 TP 组，路由器将每个 TP 组视为一个 worker。对于参数超过 100B 的模型，需要跨节点使用 TP+PP，与 vLLM 的方式类似：模型太大，无法采用基于路由器的复制方式。

MoE 模型将专家并行与张量并行结合。如果模型的 KV 头较少，应启用 DP Attention，并使用 TBO/SBO 实现通信重叠。当 prefill 和 decode 的特征差异很大时（长提示搭配短生成，或者相反），PD 分离可以分别独立扩展两个阶段。

几项实用优化适用于各种部署模式。通信方面，将张量并行保持在 NVLink 域内，并根据网络正确配置 NCCL（`NCCL_IB_DISABLE=0`、`NCCL_IB_GID_INDEX=3`、`NCCL_SOCKET_IFNAME=ib0`）。内存效率方面，对长上下文工作负载启用分块 prefill（`--enable-chunked-prefill` 配合 `--max-num-batched-tokens`）：将长提示拆成较小的块，与 decode 操作交错执行，避免内存峰值和流水线气泡（参见[第 6 章](#chapter-06)“通过分块 prefill 使流水线更平稳”一节）。使用 FP8 或 INT4/AWQ 量化可以减少内存占用，并可能提升吞吐量。对于延迟敏感的工作负载，使用缓存感知路由和推测解码；对于吞吐量敏感的工作负载，扩展数据并行，并启用所有重叠选项（`--tp-comm-overlap`、`--enable-two-batch-overlap`）。

### 动手实践示例

了解架构概念和优化策略后，下面逐一介绍常见场景的完整部署配置。

#### 基本多节点部署

最简单的 SGLang 部署在多个节点上运行 worker，并通过一个路由器实现负载均衡。这种模式实现了“基于路由器的分布式架构”一节描述的基于路由器的数据并行架构，其中每个 worker 保存完整模型，独立处理请求。

<!-- PDF page 387 -->

```bash
# 在每个节点上启动 worker
for i in {1..4}; do
    ssh node$i "python -m sglang.launch_server \
        --model Qwen/Qwen2.5-0.5B-Instruct \
        --port 30000"
done
# 启动路由器
python -m sglang_router.launch_router \
    --worker-urls http://node1:30000 http://node2:30000 http://node3:30000 http://node4:30000 \
    --policy cache_aware \
    --port 8080
```

`--policy cache_aware` 标志启用路由器基于前缀缓存局部性的智能请求分发。请求到来时，路由器检查其前缀，将它路由到最有可能拥有相关 KV 缓存条目的 worker。这就是 RadixAttention 的跨请求优化扩展到分布式部署的方式。如果没有这个标志，路由器会回退到轮询分发，虽然仍能实现负载均衡，但失去了缓存局部性的收益。

对于生产部署，还应添加健康检查（`--health-check-interval`）、连接超时，并根据需要在路由器层终止 TLS。路由器通过 `/metrics` 暴露 Prometheus 指标，用于监控请求延迟、缓存命中率以及各 worker 的负载分布。

#### 使用 Mooncake 进行 PD 分离

对于 prefill 和 decode 特征明显不同的工作负载，例如长提示配合短生成，或上下文很长但回复简短的 RAG 应用，PD 分离将这两个阶段放在专门的 worker 上。“Prefill/Decode 分离”一节详细介绍了这种架构，它允许分别独立扩展计算受限的 prefill 资源和内存带宽受限的 decode 资源。

<!-- PDF page 388 -->

```bash
# 安装传输引擎
uv pip install mooncake-transfer-engine
# Prefill worker（针对计算优化）
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode prefill \
    --port 30000 \
    --disaggregation-ib-device mlx5_roce0
# Decode worker（针对内存优化）
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode decode \
    --port 30001 \
    --base-gpu-id 1 \
    --disaggregation-ib-device mlx5_roce0
# 启用 PD 感知调度的路由器
python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://127.0.0.1:30000 \
    --decode http://127.0.0.1:30001 \
    --port 8080
```

`--disaggregation-ib-device mlx5_roce0` 标志指定用于在 prefill 和 decode worker 之间传输 KV 缓存的 RDMA 设备。这对性能至关重要：没有 RDMA，KV 缓存块必须经过网络协议栈，会增加显著的延迟。“传输引擎”一节介绍的 Mooncake 传输引擎负责零拷贝数据移动。

生产环境通常运行多个 prefill 和 decode worker，其比例取决于工作负载中 prefill 与 decode 的计算量之比。对于长上下文工作负载（prefill 较重），可以使用 2:1 或 3:1 的 prefill 与 decode 配比；对于聊天机器人工作负载（decode 较重），1:2 的配比可能更合适。

#### 测试会话亲和性

会话亲和性将同一段对话的连续请求路由到同一个 worker，以尽可能复用 KV 缓存。下面的示例演示如何使用会话 ID 并测量由此获得的加速效果；其机制已在“会话亲和性与缓存局部性”一节介绍。

<!-- PDF page 389 -->

```python
import requests
router_url = "http://router:8080/v1/chat/completions"
session_id = "test-session-123"
model = "Qwen/Qwen2.5-0.5B-Instruct"
# 第一次请求创建会话并计算 KV 缓存
response1 = requests.post(router_url, json={
    "model": model,
    "messages": [{"role": "user", "content": "Hello!"}],
    "session_id": session_id
})
print(f"First request: {response1.elapsed.total_seconds()}s")
# 第二次请求复用第一次请求的 KV 缓存
response2 = requests.post(router_url, json={
    "model": model,
    "messages": [{"role": "user", "content": "What did I say?"}],
    "session_id": session_id
})
print(f"Second request: {response2.elapsed.total_seconds()}s")
print(f"Speedup: {response1.elapsed / response2.elapsed:.2f}x")
```

> 译注（原书示例局限）：上述第二次请求只发送了新的用户消息，没有包含首轮对话历史或共享系统提示词。因此，代码本身没有展示下文所要求的完整前缀重叠；不能仅凭相同的 `session_id`，就据此认定已验证对话历史复用或获得所述加速。原书代码保持不变。

你观察到的加速幅度取决于请求之间的重叠程度。如果第二次请求的前缀与第一次请求的完整上下文（系统提示词 + 对话历史）相匹配，RadixAttention 就可以完全跳过共享部分的预填充。在系统提示词较长的多轮对话中，这可以将首 token 延迟（TTFT）降低 50%–90%。路由器的会话亲和性确保这些请求被分配到存有相应 KV 缓存的同一个工作进程。

对于没有自然会话边界的应用（例如批处理），仍然可以对请求排序，将具有共同前缀的请求归到一起，再使用缓存感知路由策略，从而受益于前缀共享。

#### 使用 EP+TP 的 MoE 模型

MoE（混合专家）模型需要专家并行，将专家分布到多个 GPU 上，同时对稠密层采用张量并行。“MoE 模型的专家并行”一节详细介绍了这一配置，它展示了 SGLang 对混合并行策略的支持。

```bash
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --tp 8 --ep 16 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm \
    --enable-dp-attention \
    --enable-two-batch-overlap
```

各参数的含义如下：`--tp 8` 使用张量并行，将稠密层分片到 8 个 GPU 上；`--ep 16` 将专家分布到 16 个 GPU 上（在这个例子中，每个专家组有 2 个 GPU）。`--moe-a2a-backend deepep` 参数选择 DeepEP 后端，用于专家路由期间的 all-to-all

<!-- PDF page 390 -->

通信——该后端针对 MoE 的稀疏激活模式进行了优化。`--moe-runner-backend deep_gemm` 参数使用融合 GEMM 内核执行专家计算。

这里还启用了另外两项优化：`--enable-dp-attention` 激活数据并行注意力（见“数据并行注意力”一节），这对于 KV 头较少的模型很有帮助，例如采用 MLA 或 GQA 的模型。`--enable-two-batch-overlap` 参数启用双批次重叠（Two-Batch Overlap，TBO），将 all-to-all 通信与相邻批次的计算重叠，从而隐藏通信延迟。

## 小结

在本章中，我们探讨了 SGLang 在 LLM 推理方面独特的处理方式。关键认识是：SGLang 并不排斥模型并行——它与 vLLM 一样支持 TP、PP 和 EP。SGLang 的独特之处在于，它把跨请求优化提升为首要设计考量。vLLM 主要关注单个请求内部的效率（我们处理一个请求能有多快？），而 SGLang 还会进一步追问：多个请求如何共享工作，并相互受益？

对这一问题的回答催生了 SGLang 的核心技术创新。RadixAttention 将 KV 缓存组织为基数树，使具有共同前缀的请求可以共享缓存的计算结果。当大量用户发送具有相同系统提示词的请求时，该提示词的 KV 缓存只需计算一次，随后即可复用——对于共享前缀较长的工作负载，这可能节省高达 90% 的预填充计算。对于没有前缀共享的工作负载，这种收益会减小，因此，在系统之间做选择时，理解工作负载的特征十分重要。

零开销调度器解决的是另一个瓶颈：传统串行模式下，CPU 调度下一个批次时，GPU 处于空闲状态。通过将 CPU 调度与 GPU 计算重叠——在 GPU 处理批次 N 时准备批次 N+1——SGLang 让 GPU 持续忙碌。这是一项内核级优化，无论采用何种系统部署方式都能发挥作用。

XGrammar 处理结构化输出生成，这是需要 JSON、SQL 或其他格式化输出的应用的一项常见需求。它并非在运行时验证每个 token——对于包含 128K 个 token 的词表而言，这样的开销过于高昂——而是将有效 token 集合预编译成有限状态机。因此，它能够以极低的开销保证结构化输出有效。

基于这一执行引擎，SGLang 引入了以路由器为中心的架构，作为扩展系统规模的基本机制。路由器将请求分配给独立的工作进程，每个工作进程持有一个完整模型（或一个小型 TP 组）。这消除了请求之间的同步——工作进程彼此不协调，只与路由器协调。结合会话亲和性（将同一对话的各轮请求路由到同一工作进程）与缓存感知负载均衡，这种架构

<!-- PDF page 391 -->

非常适合高 QPS 的交互式工作负载，在这类负载中，大量并发会话具有共同模式。

PD 分离进一步将预填充（计算受限）与解码（内存带宽受限）分配给专门的工作进程。路由器将新请求派发给预填充工作进程，后者通过 RDMA 将 KV 缓存块直接传输给解码工作进程。每类工作进程都可以独立扩缩容，并针对其特定的资源需求进行调优。

什么时候应该选择 SGLang 而不是 vLLM？决定因素不是哪个系统“更好”，而是哪种优化重点与你的工作负载相匹配。当跨请求优化很重要时，SGLang 表现突出：具有共享系统提示词的聊天机器人平台、通过会话亲和性保留 KV 缓存的多轮对话、通过基于路由器的扩展避开模型并行开销的高 QPS 部署，以及需要结构化输出的应用。当你要服务的超大模型需要在大量 GPU 上采用广泛的 TP/PP，或者批处理吞吐量比延迟更重要，又或者流量主要由不复用前缀的一次性提示词组成时，vLLM 表现出色。

需要指出，vLLM 也支持前缀缓存和会话固定——这两个系统的能力并非彼此排斥。它们代表不同的设计取舍，是对“应该优化什么”这一问题的不同回答。许多生产部署同时使用两者：vLLM 用于批处理与大模型服务，SGLang 用于交互式 API，在这些场景中，RadixAttention 和会话亲和性可以带来延迟收益。路由层根据工作负载特征，将流量导向适当的后端。

至此，我们已经介绍了分布式 AI 的两个方面：训练系统（DDP、FSDP、DeepSpeed、Megatron）在模型开发期间优化吞吐量和内存效率；推理系统（vLLM、SGLang）在提供已训练模型的服务时优化延迟和吞吐量。下一章将提供一份实践指南，介绍如何使用 Slurm 在 HPC 集群上运行这些工作负载。Slurm 是大多数研究集群和云 GPU 提供商所使用的作业调度器。

## 代码汇总

- `sglang.Engine`：高级离线推理 API
- `sglang.srt.server.LaunchEngine`：启动 SGLang 推理引擎
- `sglang.srt.hf_transformers_utils`：HuggingFace transformers 集成
- `sglang.srt.engine`：用于请求处理的 SGLang 引擎
- `sglang.srt.server`：用于分布式服务的 SGLang 服务器
- `sglang.srt.model_config`：SGLang 的模型配置
- `sglang.srt.tokenizer`：SGLang 的分词器工具

<!-- PDF page 392 -->

- `sglang.srt.router`：分布式 SGLang 的请求路由器
- `sglang.srt.sampling_params`：SGLang 生成过程的采样参数
- `sglang.srt.server_runner`：用于 SGLang 部署的服务器运行器

## 实用链接

### SGLang 与 RadixAttention

- SGLang：结构化语言模型程序的高效执行（2023）：[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- SGLang v0.4：更快、更长且可扩展的 LLM 服务（2025）：[SGLang v0.4: Faster, Longer, and Scalable LLM Serving](https://arxiv.org/abs/2506.21901)
- [SGLang 文档](https://docs.sglang.io/)
- [SGLang GitHub 仓库](https://github.com/sgl-project/sglang)

### 分布式推理

- [SGLang 模型网关（路由器）](https://docs.sglang.io/advanced_features/router.html)
- [PD 分离](https://docs.sglang.io/advanced_features/pd_disaggregation.html)
- [专家并行](https://docs.sglang.io/advanced_features/expert_parallelism.html)
- [多节点部署](https://docs.sglang.io/references/multi_node_deployment/multi_node.html)

### 结构化输出与约束解码

- XGrammar：面向大语言模型的灵活高效结构化生成引擎（2024）：[XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100)
- [SGLang 中的约束解码](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main/sglang/constraint-decoding)
- [理解约束解码](https://www.aidancooper.co.uk/constrained-decoding/)

### 教程与讲解

- [SGLang 代码讲解](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/code-walk-through/readme.md)

<!-- PDF page 393 -->

- [SGLang 调度器的演进](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/scheduler-evolution/SGLang%20Scheduler%20Evolution.md)
- [为什么 SGLang 能够改变 LLM 工作流（Hugging Face，2025）](https://huggingface.co/blog/paresh2806/sglang-efficient-llm-workflows)
- [更适合 vLLM 或 SGLang 的使用场景（2025）](https://kanerika.com/blogs/sglang-vs-vllm/)

## 参考文献

<a id="chapter-07-reference-1"></a>

1. SGLang：结构化语言模型程序的高效执行。[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)

## 练习

### 实现 RadixAttention 缓存

实现一个简化的 RadixAttention 缓存，理解 SGLang 的前缀缓存机制。

> 译注：下列类是原书要求读者补全的练习骨架，四个方法中的 `pass` 均按原文保留。类签名引用了 `torch.Tensor`，而原书将 `import torch` 放在后面的测试块；合并到脚本运行时应先导入 `torch`。

要求：

1. 类签名：

<!-- PDF page 394 -->

```python
class RadixCache:
    def __init__(self, max_size: int):
        """初始化基数树缓存。"""
        pass

    def insert(self, token_ids: list[int], kv_cache: torch.Tensor) -> int:
        """插入 token 序列的 KV 缓存，返回缓存 ID。"""
        pass

    def lookup(self, token_ids: list[int]) -> tuple[int, torch.Tensor | None]:
        """查找最长匹配前缀，返回 (match_length, kv_cache)。"""
        pass

    def evict(self, num_entries: int):
        """淘汰最近最少使用的条目。"""
        pass
```

- 使用 trie（前缀树）结构。
- 在每个节点存储 KV 缓存。
- 实现 LRU 淘汰策略。
- 跟踪缓存命中率。

测试你的实现：

```python
import torch

cache = RadixCache(max_size=1000)

# 插入一些序列
seq1 = [1, 2, 3, 4, 5]
seq2 = [1, 2, 3, 6, 7]
seq3 = [1, 2, 8, 9]
kv1 = torch.randn(5, 32, 128)  # 5 个 token、32 个头、128 维
kv2 = torch.randn(5, 32, 128)
kv3 = torch.randn(4, 32, 128)

cache.insert(seq1, kv1)
cache.insert(seq2, kv2)
cache.insert(seq3, kv3)

# 测试查找
test_seq = [1, 2, 3, 4, 10, 11]
match_len, kv = cache.lookup(test_seq)
print(f"Query: {test_seq}")
print(f"Match length: {match_len}")  # 应为 4（前缀 [1,2,3,4]）
print(f"KV cache shape: {kv.shape if kv is not None else None}")
```

### 对前缀缓存进行基准测试

针对具有共享前缀的工作负载，将 SGLang 的前缀缓存性能与 vLLM 进行比较。

<!-- PDF page 395 -->

要求：

- 创建前缀共享程度不同的测试工作负载：
  - 无共享（随机提示词）。
  - 中等共享（相同的系统提示词）。
  - 高度共享（少样本示例）。
- 测量：
  - 首 token 延迟（TTFT）。
  - 缓存命中率。
  - 内存使用量。
  - 总体吞吐量。
- 生成对比图。

测试你的实现：

<!-- PDF page 396 -->

```python
import sglang as sgl
from vllm import LLM

def create_shared_prefix_workload(num_requests: int, prefix_len: int, unique_len: int):
    """创建具有共享前缀的工作负载。"""
    shared_prefix = "You are a helpful assistant. " * (prefix_len // 30)
    prompts = [
        shared_prefix + f"Question {i}: What is {i}?"
        for i in range(num_requests)
    ]
    return prompts

def benchmark_sglang(prompts: list[str]) -> dict:
    """对启用前缀缓存的 SGLang 进行基准测试。"""
    # 初始化 SGLang 运行时
    runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
    import time
    start = time.time()
    # 处理请求
    for prompt in prompts:
        response = runtime.generate(prompt, max_new_tokens=50)
    elapsed = time.time() - start
    return {
        "total_time": elapsed,
        "cache_hit_rate": runtime.get_cache_stats()["hit_rate"],
    }

# 比较不同的前缀共享程度
for prefix_len in [0, 100, 500, 1000]:
    prompts = create_shared_prefix_workload(100, prefix_len, unique_len=50)
    sglang_results = benchmark_sglang(prompts)
    print(f"Prefix={prefix_len}: SGLang time={sglang_results['total_time']:.2f}s, "
          f"hit_rate={sglang_results['cache_hit_rate']:.2%}")
```

> 译注（原书练习范围）：上述基准测试片段没有使用 `unique_len`，虽然导入了 vLLM 的 `LLM`，也未执行 vLLM 对照；没有实现练习要求中的全部指标和绘图。这里完整保留原书片段，这些部分仍需读者在完成练习时补充。

### 实现约束解码

创建一个强制输出符合 JSON schema 的约束解码实现。

要求：

- 支持 JSON schema 约束。
- 实现基于语法的 token 过滤。
- 处理嵌套结构（对象、数组）。
- 测量相对于无约束解码的开销。

测试你的实现：

<!-- PDF page 397 -->

```python
import sglang as sgl
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int
    occupation: str

@sgl.function
def extract_person(s, text: str):
    s += "Extract person information from: " + text + "\n"
    s += "Output JSON:\n"
    s += sgl.gen("json_output", max_tokens=200, regex=Person.model_json_schema())

# 测试约束解码
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
text = "John Smith is a 35-year-old software engineer."
state = extract_person.run(text=text)
print(f"Output: {state['json_output']}")

# 验证输出
try:
    person = Person.model_validate_json(state['json_output'])
    print(f"Parsed: name={person.name}, age={person.age}, occupation={person.occupation}")
except Exception as e:
    print(f"Validation failed: {e}")
```

> 译注（原书接口疑点）：上例将 `Person.model_json_schema()` 直接传给名为 `regex` 的参数。JSON schema 与正则表达式不是同一种约束表示；原书也没有在这些 `sgl.Runtime` / `@sgl.function` 练习中显式展示运行时绑定步骤。译稿保留原接口和调用，不将其改写为新版本 API，也不宣称这些示例已通过运行验证。

### 实现有状态的多轮对话

使用 SGLang 的状态管理构建多轮对话系统。

要求：

- 高效维护对话历史。
- 在各轮之间复用 KV 缓存。
- 支持分支对话（探索多个回答）。
- 测量相对于朴素方法的内存效率。

测试你的实现：

<!-- PDF page 398 -->

```python
import sglang as sgl

@sgl.function
def multi_turn_chat(s, system_prompt: str):
    s += sgl.system(system_prompt)
    # 第一轮
    s += sgl.user("What is machine learning?")
    s += sgl.assistant(sgl.gen("response1", max_tokens=200))
    # 第二轮（复用第一轮的 KV 缓存）
    s += sgl.user("Can you give me a simple example?")
    s += sgl.assistant(sgl.gen("response2", max_tokens=200))
    # 第三轮
    s += sgl.user("How is it different from traditional programming?")
    s += sgl.assistant(sgl.gen("response3", max_tokens=200))

# 运行多轮对话
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
state = multi_turn_chat.run(
    system_prompt="You are a helpful AI assistant that explains concepts clearly."
)
print("Turn 1:", state["response1"][:100], "...")
print("Turn 2:", state["response2"][:100], "...")
print("Turn 3:", state["response3"][:100], "...")

# 检查缓存效率
print(f"Cache stats: {runtime.get_cache_stats()}")
```

### 使用 fork 实现并行生成

使用 SGLang 的 fork 机制并行生成多个回答。

要求：

- 对对话状态进行分叉，探索多条路径。
- 使用不同参数生成多样化回答。
- 实现 best-of-N 选择。
- 测量相对于串行生成的加速比。

测试你的实现：

<!-- PDF page 399 -->

<!-- PDF page 400 -->

```python
import sglang as sgl

@sgl.function
def parallel_generation(s, prompt: str, num_samples: int = 4):
    s += sgl.user(prompt)
    # 分叉以生成多个回答
    forks = s.fork(num_samples)
    for i, fork in enumerate(forks):
        fork += sgl.assistant(
            sgl.gen(f"response_{i}", max_tokens=200, temperature=0.8)
        )
    # 合并分支
    s += sgl.join(forks)

@sgl.function
def best_of_n(s, prompt: str, n: int = 4):
    """生成 N 个回答并选择最佳回答。"""
    s += sgl.user(prompt)
    # 生成 N 个候选回答
    forks = s.fork(n)
    responses = []
    for i, fork in enumerate(forks):
        fork += sgl.assistant(sgl.gen(f"candidate_{i}", max_tokens=200))
        responses.append(fork[f"candidate_{i}"])
    # 评分并选择最佳回答（简化为：选择最长的回答）
    best_idx = max(range(n), key=lambda i: len(responses[i]))
    s += sgl.select("best", responses[best_idx])

# 测试并行生成
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
import time

# 串行基线
start = time.time()
for i in range(4):
    state = runtime.generate("Explain quantum computing", max_new_tokens=200)
sequential_time = time.time() - start

# 通过 fork 并行生成
start = time.time()
state = parallel_generation.run(prompt="Explain quantum computing", num_samples=4)
parallel_time = time.time() - start
print(f"Sequential: {sequential_time:.2f}s")
print(f"Parallel: {parallel_time:.2f}s")
print(f"Speedup: {sequential_time / parallel_time:.2f}x")
```

### 预期学习成果

完成这些练习后，你应该能够：

- 理解 RadixAttention 和前缀缓存机制。
- 对前缀缓存性能进行基准测试和比较。
- 使用 JSON schema 实现约束解码。
- 构建高效的多轮对话系统。
- 使用 SGLang 的 fork 机制进行并行生成。
- 优化具有共享前缀的推理工作负载。

## 获取本书 PDF 版本及更多资源

扫描二维码（或访问 [packtpub.com/unlock](https://packtpub.com/unlock)）。按书名搜索本书，确认版本，然后按照页面上的步骤操作。

![获取本书 PDF 版本及更多资源的二维码](assets/original/page-400-image-01.png)

![立即解锁（UNLOCK NOW）按钮](assets/original/page-400-image-02.png)

注意：请准备好发票。直接从 Packt 购买的读者无需提供发票。

<!-- PDF page 401 -->

<!-- 原 PDF 第 401 页为空白页，无正文、图表或练习内容。 -->


<a id="chapter-08"></a>

<!-- PDF page 402 -->

# 第 8 章 使用 SLURM 运行分布式训练

管理 GPU 资源，并使用 SLURM 协调多节点作业

> 在一屋子顶尖软件设计师中，如果有两个人对同一件事意见一致，那就算多数了。
>
> ——Bill Curtis

## HPC 与 AI 训练集群简介

前面的章节介绍了分布式训练的理论与实现：用于梯度同步的 DDP、提高内存效率的 FSDP、提供 ZeRO 优化的 DeepSpeed，以及用于模型并行的 Megatron。但理解这些框架只是挑战的一半。另一半是让它们真正运行在实际硬件上：跨节点分配 GPU、协调进程、管理作业队列，以及应对规模扩大时不可避免的故障。

现代 AI 训练是在集群上进行的。集群由相互连接的机器组成，将各台机器的计算资源汇集起来。典型的 GPU 集群包含计算节点（每个节点具有多个 GPU、CPU 和内存）、连接节点的高速互连网络（InfiniBand 或高带宽以太网）、所有节点都能访问的共享存储，以及管理作业提交和调度的头节点。集群可能拥有数十乃至数千个节点，硬件价值达数百万美元，需要在许多用户和项目之间高效共享。

<!-- PDF page 403 -->

这种共享特性带来了一项根本性挑战：如何公平地分配资源、确保作业之间互不干扰，并最大限度地利用昂贵的硬件？在计算技术发展的早期，用户会登记预约共享机器的使用时段。现代集群则使用作业调度器：这类软件接收作业请求，依据优先级和资源可用情况将其排队，在资源可用时进行分配，监控运行中的作业，并在作业完成或失败后执行清理。

HPC 生态中有多种作业调度器。PBS（Portable Batch System，可移植批处理系统）及其衍生产品（Torque、PBS Pro）曾在传统 HPC 中占据主导地位。[1] LSF（Load Sharing Facility，负载共享工具）在企业环境中很受欢迎。[2] HTCondor 擅长处理高吞吐量计算工作负载，这类负载需要将大量独立作业分发到可用机器上。[3] Kubernetes 已成为云原生工作负载的标准。[4] 但对于运行 AI 训练工作负载的 GPU 集群，SLURM 已成为主流选择，大多数学术机构、国家实验室，以及越来越多提供 HPC 实例的云服务商都在使用它。

## 为什么 AI 训练要用 SLURM？

SLURM（Simple Linux Utility for Resource Management，简易 Linux 资源管理工具）最初是劳伦斯利弗莫尔国家实验室于 2002 年启动的一个项目，如今已发展成能够支持数百万核集群的成熟资源管理器。[5] 以下几个因素使它尤其适合 AI 训练工作负载。

首先，SLURM 通过通用资源（Generic Resource，GRES）系统为 GPU 提供原生支持。你可以请求特定类型的 GPU（`--gres=gpu:a100:4`），SLURM 会保证独占分配：作业运行期间，其他作业无法访问你的 GPU。这对训练至关重要，因为共享访问造成的 GPU 显存碎片可能导致内存不足错误。

其次，SLURM 与 PyTorch 分布式训练无缝集成。当 SLURM 跨多个节点启动作业时，会自动设置能够直接映射到分布式训练概念的环境变量：`SLURM_PROCID` 成为全局 rank，`SLURM_LOCALID` 成为节点内的本地 rank，`SLURM_NTASKS` 成为 world size，而 `SLURM_JOB_NODELIST` 则提供建立通信所需的节点列表。PyTorch 的 `torchrun` 启动器读取这些变量并自动初始化进程组。

第三，SLURM 提供了可靠的作业管理功能，对长时间运行的训练作业必不可少：用于超参数扫描的作业数组、用于多阶段流水线的作业依赖关系、用于应对时间限制的抢占与检查点支持，以及用于跟踪资源使用情况的详细记账功能。当训练持续数天或数周时，这些功能就变得不可或缺。

<!-- PDF page 404 -->

第四，SLURM 能够高效扩展。无论是在 4 节点的实验室集群，还是在拥有 10,000 个节点的超级计算机上，相同的命令和脚本都能使用。这种可移植性意味着相关技能可以在不同机构和云服务商之间通用。

一旦理解了映射关系，SLURM 与 PyTorch 分布式训练的集成就会非常顺畅。你的训练代码不必知道自己运行在配备 2 块 GPU 的笔记本电脑上，还是在拥有 256 块 GPU 的集群上，这些细节由抽象层处理。作业脚本指定资源需求（`--nodes=4 --gres=gpu:8`），SLURM 分配这些资源并设置环境，然后训练脚本利用 SLURM 提供的环境变量初始化分布式通信。

## SLURM 架构概览

在深入介绍使用方法之前，先从整体上了解 SLURM 的架构会很有帮助。SLURM 由多个协同管理集群的守护进程组成：

- **slurmctld（控制器守护进程）**：运行在头节点上的中央大脑。它管理作业队列、作出调度决策、分配资源并监控作业状态。在生产集群中，slurmctld 通常采用配有备用控制器的高可用配置。
- **slurmd（计算守护进程）**：运行在每个计算节点上。它从 slurmctld 接收作业资源分配，启动并监控任务，向控制器报告节点状态，并使用 Linux cgroups 强制执行资源限制。
- **slurmdbd（数据库守护进程）**：可选，但在生产中很常见。它将记账数据（作业历史、资源使用情况、用户／项目配额）存入 MySQL 或 MariaDB 数据库，以支持公平份额调度和使用情况报告。

当你用 `sbatch` 提交作业时，请求会发送到 slurmctld；后者将其放入队列，最终依据调度策略（优先级、公平份额、回填）分配资源。资源一旦可用，slurmctld 就会通知相应的 slurmd 守护进程，由它们创建作业进程，并设置训练脚本读取的环境变量。

SLURM 的调度算法、分区配置、QOS（Quality of Service，服务质量）策略以及插件架构涵盖丰富的内容，集群管理员会针对具体工作负载进行调优。本章关注面向用户的部分，即如何提交作业、请求资源以及与分布式训练框架集成，而不是集群管理。关于 SLURM 的内部机制和管理，官方文档[5]与 SchedMD 培训材料提供了全面介绍。

<!-- PDF page 405 -->

![图 8.1：SLURM 架构：slurmctld、slurmd 和 slurmdbd 守护进程](assets/original/page-405-image-01.png)

*图 8.1：SLURM 架构：slurmctld、slurmd 和 slurmdbd 守护进程*

图中文字：User＝用户；submit＝提交；Head Node＝头节点；Job Queue＝作业队列；Scheduler＝调度器；Resource Mgr＝资源管理器；allocate & launch＝分配并启动；Compute Node＝计算节点；Tasks＝任务；Accounting＝记账。

图 8.1 展示了整体架构。用户通过 `sbatch`（提交批处理作业）、`srun`（运行交互式命令）和 `squeue`（查询作业状态）等命令与头节点交互。提交新作业或启动交互式资源分配需要经过 slurmctld；取得资源分配后，在其中运行的 `srun` 会直接与已分配节点上的本地 slurmd 守护进程通信。控制器维护作业队列、跟踪节点状态并作出调度决策；资源可用时，它会通知相应的 slurmd 守护进程启动作业进程。每个 slurmd 管理自己的本地节点：创建任务、通过 cgroups 强制执行资源限制、监控进程健康状况，并将状态报告给控制器。可选的 slurmdbd 守护进程将记账数据（作业历史、资源消耗、用户配额）持久化到数据库，使公平份额调度策略能够在一段时间内平衡不同用户和项目的资源使用。

## 为多 GPU 训练配置 SLURM

大多数用户不必自己安装 SLURM，这由集群管理员负责。但了解配置有助于在作业行为不符合预期时排查问题；而且，在将分布式训练脚本提交到生产集群之前，建立本地测试环境对脚本的开发和调试极有价值。

<!-- PDF page 406 -->

### 模拟多节点集群

在开发和测试时，你可以在一台物理机器上运行多个 SLURM 计算守护进程（slurmd），将每个守护进程映射到不同的 GPU，从而模拟多节点集群。这样即使没有实际集群，也能测试多节点分布式训练代码。

关键在于，SLURM 的架构将“节点”的概念与物理机器分离。每个 slurmd 守护进程代表一个节点，通过在不同端口运行多个守护进程，就能创建被 SLURM 视为独立机器的虚拟节点。`slurm.conf` 中的配置定义了这些虚拟节点：

```conf
# Enable multiple slurmd support
# Use $HOSTNAME or $(hostname) to get the actual hostname
NodeName=node6 NodeHostname=$HOSTNAME Port=17016 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
NodeName=node7 NodeHostname=$HOSTNAME Port=17017 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
```

每个虚拟节点监听不同的端口（17016、17017），但共用同一个主机名。`Gres=gpu:1` 声明告知 SLURM，每个节点有一块可用的 GPU。相应的 `gres.conf` 文件将这些虚拟 GPU 映射到物理设备。下面的路径（`/dev/nvidiaN`）为 NVIDIA 所专用；其他厂商使用不同的设备文件，请查阅 [SLURM GRES 文档](https://slurm.schedmd.com/gres.html)，了解与你的硬件对应的信息。在本例中，我们使用一台 8 GPU 机器，将最后两块 GPU（索引为 6 和 7）专门用于虚拟集群：

```conf
NodeName=node6 Name=gpu File=/dev/nvidia6
NodeName=node7 Name=gpu File=/dev/nvidia7
```

这种映射保证了当作业在 node6 上请求 `--gres=gpu:1` 时，SLURM 会设置 `CUDA_VISIBLE_DEVICES`，只向该作业暴露 `/dev/nvidia6`。你可以调整 GPU 索引，使用机器上任何可用的 GPU；例如，如果想使用前两块 GPU，就改为 `/dev/nvidia0` 和 `/dev/nvidia1`。在真实集群中，每个物理节点都有自己的 `gres.conf` 条目，映射到该节点的本地 GPU。

<!-- PDF page 407 -->

![图 8.2：单台物理机器上的虚拟多节点集群](assets/original/page-407-image-01.png)

*图 8.2：单台物理机器上的虚拟多节点集群*

图中文字：Physical Machine (8 GPUs)＝物理机器（8 块 GPU）；Virtual Node＝虚拟节点；Port＝端口；gres.conf mapping＝gres.conf 映射。node6 的端口为 17016，映射到 GPU 6（/dev/nvidia6）；node7 的端口为 17017，映射到 GPU 7（/dev/nvidia7）。

图 8.2 展示了虚拟节点的配置。两个 slurmd 守护进程（node6 和 node7）运行在同一台物理机器上，但监听不同的端口。每个虚拟节点通过 `gres.conf` 映射到特定的 GPU，让你能够在本地测试多节点分布式训练代码。

### 快速配置与验证

提供的配置脚本会自动完成配置过程：创建 SLURM 配置目录，为虚拟节点编写 `slurm.conf` 和 `gres.conf`，初始化状态目录，并启动 slurmctld，以及每个虚拟节点各自的一个 slurmd：

```bash
cd code
bash slurm_setup.sh
```

守护进程运行起来后，验证集群是否正常工作。首先，将 SLURM 添加到 `PATH`（将 `$SLURM_PREFIX` 替换为你的安装前缀，通常是 `/opt/slurm` 或 `$HOME/slurm`）：

```bash
export PATH=$SLURM_PREFIX/bin:$PATH
```

`sinfo` 命令显示集群的分区和节点状态：

```bash
sinfo
# Example output:
# PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
# gpu*         up   infinite      2   idle node[6-7]
```

<!-- PDF page 408 -->

示例输出显示了一个名为“gpu”的分区（星号表示它是默认分区），其中有 2 个空闲节点。要查看更详细的节点信息，请使用 `scontrol show nodes`。为了确认作业确实能够运行，提交一个简单测试：

```bash
srun -N 1 hostname
srun -N 2 hostname
```

第一条命令在一个节点上运行 `hostname`；第二条命令同时在两个节点上运行。如果两条命令都成功完成，并输出预期的节点名，你的 SLURM 环境就已准备好，可以开展分布式训练实验了。

## 提交分布式训练作业

完成 SLURM 的配置和验证后，下一步就是提交实际的训练作业。SLURM 提供了两种主要提交方式：用于交互式执行的 `srun`，以及用于批处理提交的 `sbatch`。了解何时使用哪一种方式，以及如何组织作业脚本，是高效使用集群的关键。

### 使用 srun 交互式执行

对于快速测试和调试，`srun` 会在分配到的资源上立即执行命令。你指定所需资源后，SLURM 要么立即运行命令（如果资源可用），要么等待资源空闲。`code/train.py` 脚本是一个自包含示例，会自动检测 SLURM 环境变量，初始化分布式训练，并在合成数据（`SimpleDataset`）上运行一个简单的 3 层神经网络（`SimpleModel`），适合用来验证集群配置：

```bash
# Two nodes, 1 GPU each
srun -N 2 --gres=gpu:1 --cpus-per-task=4 python code/train.py
```

这些标志精确地告知 SLURM 作业需要哪些资源：`-N 2` 请求两个节点，`--gres=gpu:1` 请求每个节点一块 GPU，`--cpus-per-task=4` 为数据加载和预处理分配四个 CPU 核心，这个适中的数量适合快速冒烟测试。当 DataLoader 工作进程和预处理需要更充裕的资源时，本章后面的生产批处理脚本会请求更多核心（例如 28 个）。SLURM 会寻找满足这些要求的节点，设置环境，并同时在所有已分配资源上运行你的命令。

<!-- PDF page 409 -->

交互式执行方便开发，但会占用终端，并要求你始终保持连接。对于可能持续数小时或数天的生产训练运行，批处理提交才是标准做法。

### 使用 sbatch 提交批处理作业

批处理作业定义在 shell 脚本中，通过特殊的 `#SBATCH` 指令指定资源需求。你将脚本提交到 SLURM 队列，资源可用时脚本就会运行，即便你已经退出登录也没有影响。下面是一个典型的分布式训练批处理脚本（可运行版本位于 `code/train_ddp.sh`）：

```bash
#!/bin/bash
#SBATCH --job-name=ddp-training
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
# Get node list and master address
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "World size: $WORLD_SIZE, Rank: $RANK, Local rank: $LOCAL_RANK"
# Run training
srun python code/train_ddp.py
```

顶部的 `#SBATCH` 指令定义作业的资源范围：2 个节点，每个节点 1 块 GPU，每项任务 28 个 CPU 核心，200 GB 内存，以及 24 小时的时限。输出文件名中的 `%j` 会展开为作业 ID，因此每次运行都有独立的日志文件。对 shell 来说，这些指令是注释，但 `sbatch` 会在执行之前解析它们。

<!-- PDF page 410 -->

中间部分用于设置分布式训练环境。最关键的是 `MASTER_ADDR`：它是 rank 0 所在主机的主机名，其他所有 rank 都连接到这里来建立进程组。`scontrol show hostnames` 命令将 SLURM 的压缩节点列表格式（例如 `node[6-7]`）转换为逐个列出的主机名，`head -n 1` 则提取第一个主机名作为主节点。相应的 Python 训练脚本位于 `code/train_ddp.py`。

使用 `sbatch` 提交作业，SLURM 会立即返回一个作业 ID：

```bash
sbatch code/train_ddp.sh
```

随后，你可以通过队列监控作业进度：

```bash
squeue                    # List all jobs
squeue -u $USER          # List your jobs
scontrol show job <job_id>  # Detailed job info
```

![图 8.3：SLURM 作业状态生命周期](assets/original/page-410-image-01.png)

*图 8.3：SLURM 作业状态生命周期*

图中文字：SLURM Job State Lifecycle＝SLURM 作业状态生命周期；Waiting for resources＝等待资源；Executing on nodes＝在节点上执行；Cleaning up processes＝清理进程；Finished successfully＝成功完成；Time limit hit＝达到时间限制；Error occurred＝发生错误；User cancelled＝用户取消。

图 8.3 展示了作业状态的转换。作业首先处于 PENDING（等待中）状态，等待资源；分配到资源后进入 RUNNING（运行中）状态；随后在清理阶段进入 COMPLETING（正在完成）状态；最终成功时进入 COMPLETED（已完成）状态。作业也可能转入 FAILED（失败，发生错误时）、CANCELLED（已取消，用户干预时）或 TIMEOUT（超时，超过时间限制时）状态。使用 `squeue` 查看当前状态，使用 `sacct` 查看历史作业信息。

## 理解 SLURM 环境变量

SLURM 启动作业时，会自动填充环境变量，训练脚本可读取这些变量来配置分布式通信。理解这些

<!-- PDF page 411 -->

变量，对于编写能在不同集群配置中工作的可移植代码至关重要。

在作业层面，SLURM 提供描述整体资源分配的变量。`SLURM_JOB_ID` 给出唯一标识符，可用于为日志文件和检查点命名。`SLURM_JOB_NAME` 包含通过 `--job-name` 指定的名称（默认是脚本名称）。`SLURM_JOB_NODELIST` 以压缩格式列出已分配的节点，例如 `node[6-7]` 或 `gpu-node-[001-004]`，而 `SLURM_JOB_NUM_NODES` 给出节点数量。`SLURM_SUBMIT_DIR` 记录提交作业时所在的目录，有助于根据提交位置定位相对路径下的配置文件或数据。

对于分布式训练，进程级变量最为关键。SLURM 启动的每项任务都会获得 `SLURM_PROCID`，这是从 0 到 `NTASKS-1` 的全局唯一 rank，用于在作业的所有进程中标识当前进程。`SLURM_LOCALID` 给出当前节点内的本地 rank（从 0 到 `tasks-per-node-1`），通常用于绑定 GPU：`SLURM_LOCALID=0` 的进程使用该节点上的 GPU 0，以此类推。`SLURM_NODEID` 标识当前进程运行在哪个节点上（从 0 到 `NUM_NODES-1`），而 `SLURM_NTASKS` 提供总任务数，相当于分布式训练术语中的 world size。`SLURM_TASKS_PER_NODE` 表示每个节点上运行多少项任务，但在异构资源分配中，不同节点的任务数量可能不同。

资源相关变量有助于调优性能。`SLURM_CPUS_PER_TASK` 告知每项任务可使用的 CPU 核心数，可用于设置 DataLoader 中的 `num_workers`。`SLURM_GPUS_ON_NODE` 报告当前节点上的 GPU 数量，`SLURM_MEM_PER_NODE` 给出以 MB 为单位的内存分配量。当你使用 `--gres=gpu:N` 请求 GPU 时，SLURM 的 GRES 插件会设置 `CUDA_VISIBLE_DEVICES`，使每项任务只能看到分配给它的 GPU；这些 GPU 通常会在任务内部重新映射为 `cuda:0`、`cuda:1`、……。通常应使用 `LOCAL_RANK` 进行绑定，而不是根据全局 rank 猜测；这样可以避免多个作业共享节点时发生冲突。

<!-- PDF page 412 -->

在建立网络通信时，`SLURM_LAUNCH_NODE_IPADDR` 提供启动节点的 IP 地址；在已分配的资源中使用 `srun` 时，`SLURM_STEP_NODELIST` 列出参与当前作业步骤的节点。

从 SLURM 到 PyTorch 分布式训练的映射非常直接：`SLURM_PROCID` 对应 `RANK`，`SLURM_LOCALID` 对应 `LOCAL_RANK`，`SLURM_NTASKS` 对应 `WORLD_SIZE`。`MASTER_ADDR` 是 rank 0 监听连接的地址，通常通过提取 `SLURM_JOB_NODELIST` 中第一个节点的主机名得到。典型的设置脚本会导出这些转换后的变量：

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
```

设置这些变量后，`torchrun` 或 `torch.distributed.init_process_group(init_method='env://')` 会读取它们，并自动配置进程组。在共享集群上，29500 这样的固定端口可能与另一个作业发生冲突，导致难以理解的 NCCL 错误；如上所示随机选择 `MASTER_PORT` 可以避免大多数冲突。这层抽象十分强大：训练代码无须知道自己是在 SLURM 下运行、由 `torchrun` 在单机上启动，还是由云提供商编排。同一个脚本能在各处运行，因为它依赖标准环境变量，而非 SLURM 专属 API。

图 8.4 直观展示了这一映射。训练脚本既可以直接读取 SLURM 变量，也可以使用导出的 PyTorch 标准变量（`RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`）。与 SLURM 配合使用时，`torchrun` 启动器会自动处理这种转换。请注意，SLURM 还提供了许多用于特殊场景的环境变量；完整参考资料请查阅 `srun` 的 man 手册页或 SLURM 官方文档。[5]

<!-- PDF page 413 -->

![图 8.4：SLURM 到 PyTorch 的环境变量映射](assets/original/page-413-image-01.png)

图 8.4：SLURM 到 PyTorch 的环境变量映射

图中文字：SLURM Variables／PyTorch Variables＝SLURM／PyTorch 变量；Global process ID＝全局进程 ID；Local ID within node＝节点内本地 ID；Total number of tasks＝任务总数；Node index (0 to N-1)＝节点索引（0 到 N−1）；List of allocated nodes＝已分配节点列表；Global rank＝全局 rank；Rank within node＝节点内 rank；Total processes＝总进程数；derived from above＝从上方信息推导；Master node address＝主节点地址；export or torchrun＝通过 export 或 torchrun。示例：SLURM_PROCID=3、SLURM_NTASKS=8 → RANK=3、WORLD_SIZE=8。

## 使用 SLURM 启动分布式训练框架

介绍完 SLURM 基础知识后，现在转向一个实际问题：如何在 SLURM 集群上启动不同的分布式训练框架？每个框架都有自己的启动器和初始化模式，但它们都依赖上文讨论过的同一组 SLURM 环境变量。

![图 8.5：使用 SLURM 进行多节点分布式训练](assets/original/page-413-image-02.png)

图 8.5：使用 SLURM 进行多节点分布式训练

图中文字：Node＝节点；Process＝进程；AllReduce＝全归约；WORLD_SIZE=4（2 nodes × 2 GPUs）＝world size 为 4（2 个节点，每节点 2 块 GPU）。节点 0 的全局 rank 为 0、1，节点 1 的全局 rank 为 2、3；两节点各自的本地 rank 均为 0、1。

<!-- PDF page 414 -->

图 8.5 展示了共同的模式：SLURM 分配节点和 GPU，在集群中启动进程，并设置环境变量，供各框架读取以建立分布式通信。不同之处在于每个框架如何封装这一过程。

下表概述了集成 SLURM 时的主要差异：

| 框架 | 启动器 | 分布式初始化 | SLURM 环境变量处理方式 |
| --- | --- | --- | --- |
| DDP | `torchrun` 或 `srun` | 手动 | 导出为 `RANK`、`WORLD_SIZE` 等 |
| FSDP | `torchrun` | 手动 | 与 DDP 相同 |
| DeepSpeed | `python` | 自动 | 直接读取 SLURM 变量 |
| Megatron-LM | `torchrun` | 自动 | 直接读取 SLURM 变量 |

“手动”初始化意味着在训练脚本中显式调用 `dist.init_process_group()`，并在 SLURM 批处理脚本中处理环境变量设置。“自动”意味着框架在内部处理分布式初始化：DeepSpeed 通过 `deepspeed.init_distributed()`，Megatron-LM 通过自身的启动器基础设施读取 SLURM 环境变量，无须显式编写设置代码。

有关各框架概念和内部机制的详细说明，请参阅前面的章节：第 3 章介绍 DDP，第 4 章介绍 FSDP，第 5 章介绍 DeepSpeed。这里专门关注 SLURM 启动模式，并提供完整的可运行示例。

### DDP 与 SLURM

正如第 3 章所述，PyTorch DDP 在每个 GPU 上复制整个模型，将数据分配到不同进程，并在反向传播期间通过 AllReduce 同步梯度。由于每个 GPU 都保存一份完整的模型副本，当模型能轻松放入单个 GPU 的显存时，DDP 最为适用。这里重点介绍 SLURM 特有的启动模式。

训练脚本的结构很直观（完整版本见 `code/train_ddp.py`）：

<!-- PDF page 415 -->

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f'cuda:{local_rank}')
    model = nn.Linear(10, 1).to(device)
    model = DDP(model, device_ids=[local_rank])
    for epoch in range(10):
        # ... training code ...
        if rank == 0:
            print(f"Epoch {epoch} completed")
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
```

SLURM 批处理脚本设置环境，并通过 `torchrun` 启动训练（完整版本见 `code/train_ddp.sh`）：

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
srun torchrun \
    --nproc_per_node=1 \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    code/train_ddp.py
```

<!-- PDF page 416 -->

也可以使用 SLURM 内置的 MPI 支持，而不使用 `torchrun`：

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
srun python code/train_ddp.py
```

这种方式要求 Python 代码使用 `init_method='env://'`，它会从环境变量读取 `RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT`。

### FSDP 与 SLURM {#sec:slurm-fsdp-example}

正如第 4 章所述，FSDP 将模型参数、梯度和优化器状态分片存放在多个 GPU 上，显著降低大模型对单个 GPU 显存的需求。其 SLURM 启动模式与 DDP 完全相同：以相同方式使用 `torchrun`。区别在 Python 代码中：使用 `FullyShardedDataParallel` 包装模型，而不是 `DistributedDataParallel`。下面的示例使用 FSDP1 的 `CPUOffload` 辅助类；在 PyTorch 2.4+ 中使用 FSDP2 时，改用 `fully_shard()` 和 `CPUOffloadPolicy`。与第 4 章一样，只需更改 Python 包装方式，无须更改 SLURM 脚本。

训练脚本结构如下（完整版本见 `code/train_fsdp.py`）：

<!-- PDF page 417 -->

```python
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    model = MyLargeModel()
    model = FSDP(
        model,
        auto_wrap_policy=size_based_auto_wrap_policy,
        cpu_offload=CPUOffload(offload_params=True),
    )
    # Training loop...

if __name__ == '__main__':
    main()
```

SLURM 批处理脚本如下（完整版本见 `code/train_fsdp.sh`）：

```bash
#!/bin/bash
#SBATCH --job-name=fsdp-training
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
srun torchrun \
    --nproc_per_node=1 \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    code/train_fsdp.py
```

### DeepSpeed 与 SLURM

正如第 5 章所述，DeepSpeed 的 ZeRO 优化器提供三个阶段的显存优化：ZeRO-1 对优化器状态进行分片，ZeRO-2 在此基础上增加梯度分片，ZeRO-3 进一步对模型参数本身进行分片。ZeRO-3 在概念上与 FSDP 相似，两者都将参数分片存放在多个 GPU 上；不过，DeepSpeed 还提供 CPU 和 NVMe 卸载等额外功能，可进一步突破显存限制。这里的示例使用 ZeRO-3 配合 CPU 卸载；如果不需要完整的参数分片，只需将配置文件中的 `"stage": 3` 改为 1 或 2，即可轻松切换到 ZeRO-1 或 ZeRO-2。

<!-- PDF page 418 -->

DDP 和 FSDP 需要显式调用 `dist.init_process_group()`，并使用 `torchrun` 作为启动器；DeepSpeed 则采取不同的方式。它通过 `deepspeed.init_distributed()` 在内部处理分布式初始化，直接读取 SLURM 环境变量，无须单独的启动器。这种设计简化了使用体验：只需设置适当的环境变量并运行 `python train.py`，DeepSpeed 就会自动确定分布式拓扑。

训练脚本的结构体现了这种简洁性（完整版本见 `code/deepspeed/train.py`）：

```python
import torch
import deepspeed
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    deepspeed.init_distributed()
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config="ds_zero3_offload.json"
    )
    for epoch in range(10):
        # ... training code ...
        model_engine.backward(loss)
        model_engine.step()

if __name__ == "__main__":
    main()
```

请注意，脚本没有导入 `torch.distributed`，也没有调用 `init_process_group()`；DeepSpeed 在内部处理了这一切。调用 `deepspeed.initialize()` 会返回一个 `model_engine`，它使用 ZeRO 优化包装模型；你使用的是 `model_engine.backward()` 和 `model_engine.step()`，而非标准 PyTorch 优化器方法。

<!-- PDF page 419 -->

配置文件控制 ZeRO 的行为（`code/deepspeed/ds_zero3_offload.json`）：

```json
{
  "train_batch_size": 2,
  "gradient_accumulation_steps": 1,
  "train_micro_batch_size_per_gpu": 1,
  "fp16": { "enabled": true },
  "zero_optimization": {
    "stage": 3,
    "offload_param": { "device": "cpu", "pin_memory": true },
    "offload_optimizer": { "device": "cpu", "pin_memory": true }
  },
  "optimizer": {
    "type": "AdamW",
    "params": { "lr": 5e-5, "weight_decay": 0.01 }
  }
}
```

`stage: 3` 设置启用完整的参数分片；当模型超过 GPU 显存总容量时，`offload_param` 和 `offload_optimizer` 部分用于配置 CPU 卸载。`pin_memory: true` 选项使用固定（页锁定）的 CPU 内存，加快 CPU 与 GPU 之间的数据传输。应将这份 JSON 视为面向生产规模的模板：先用 ZeRO 阶段 1 或 2 验证 NCCL 与 SLURM 的连接配置，待作业正常运行后，再启用阶段 3 和 CPU 卸载。

SLURM 批处理脚本比 DDP 需要更多设置，因为必须手动导出 DeepSpeed 所需的环境变量（`code/deepspeed/run.slurm`）：

<!-- PDF page 420 -->

```bash
#!/bin/bash
#SBATCH --job-name=deepspeed-zero3
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
# Replace with your conda path and environment name
source ~/miniconda3/etc/profile.d/conda.sh
conda activate research
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=^docker,lo
export GLOO_SOCKET_IFNAME=eth0
srun --chdir="$SLURM_SUBMIT_DIR" --label \
    bash -c "
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate research
        export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
        export LOCAL_RANK=\$SLURM_LOCALID
        export RANK=\$SLURM_PROCID
        cd \"$SLURM_SUBMIT_DIR\"
        python train.py --deepspeed --deepspeed_config ds_zero3_offload.json
    "
```

脚本在作业层面设置 `MASTER_ADDR`、`MASTER_PORT` 和 `WORLD_SIZE`。应使用 `scontrol` 获取主节点主机名，不要使用 `127.0.0.1`，否则每个节点都会形成各自的单节点进程组，梯度永远不会在节点之间同步。在本章前面介绍的虚拟双节点配置中，这种故障可能被掩盖，因为两个 `slurmd` 守护进程共享同一台物理主机。随后，`srun` 在每个节点上启动一个 bash 子 shell；在其中，从 SLURM 的任务环境导出各进程自己的变量（`CUDA_VISIBLE_DEVICES`、`LOCAL_RANK`、`RANK`）。`--label` 标志会在每行输出前加上任务 ID，有助于调试多节点问题。

在 SLURM 集群上运行 DeepSpeed 时，还需注意几个实际问题。DeepSpeed 需要 `LOCAL_RANK` 环境变量，必须显式从 `SLURM_LOCALID` 导出；而 `torchrun` 会自动设置这个变量。如果按照前文所述使用虚拟节点进行测试，记得正确映射节点名称与 GPU 索引，例如 `node6` 应使用 GPU 6。IPv6 可能在某些集群上引起连接问题；设置 `NCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME` 以排除有问题的接口（如 `^docker,lo`），通常可以解决这类问题。最后，记得将脚本中的 conda 路径和环境名称替换为你自己的配置。

### Megatron-LM 与 SLURM

正如第 5 章介绍的，Megatron-LM 是 NVIDIA 提供的生产级框架，将张量并行、流水线并行、序列/上下文并行以及数据并行结合在一起，这些方式都可以在同一次训练运行中组合使用。训练最大的语言模型时，任何单一并行策略都不足以满足需求，因此这种多维并行至关重要。

<!-- PDF page 421 -->

深入 SLURM 脚本之前，有一项重要的安装注意事项（第 5 章也介绍过）。与 PyTorch 内置的 DDP 和 FSDP 不同，Megatron-LM 需要从源码安装，才能获得完整的训练基础设施。PyPI 上的 `megatron-core` 包仅包含 `megatron.core`（模型构建模块），而 `pretrain_gpt.py` 等训练脚本需要 `megatron.training`，后者只有从 GitHub 仓库安装时才能获得：

```bash
conda activate research  # Replace with your environment name
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
pip install --no-build-isolation '.[mlm,dev]'
```

还需要将训练脚本（`pretrain_gpt.py`、`gpt_builders.py`、`model_provider.py`）复制到工作目录，因为安装包时不会安装这些脚本。

完成这些准备后，我们来看 SLURM 批处理脚本（`code/megatron/run.slurm`）：

<!-- PDF page 422 -->

```bash
#!/bin/bash
#SBATCH --job-name=megatron-gpt
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=logs/train_%j_%N.out
#SBATCH --error=logs/train_%j_%N.err
# Replace with your conda path and environment name
source ~/miniconda3/etc/profile.d/conda.sh
conda activate research
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
cd "$SCRIPT_DIR"
mkdir -p logs
PRETRAIN_SCRIPT="${SCRIPT_DIR}/pretrain_gpt.py"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-6000}
export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=^docker,lo
export NCCL_IB_DISABLE=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# 模型和训练配置
NUM_LAYERS=32; HIDDEN_SIZE=4096; NUM_ATTENTION_HEADS=32
TP_SIZE=1; CP_SIZE=1; PP_SIZE=1
MICRO_BATCH_SIZE=1; GLOBAL_BATCH_SIZE=128
srun --chdir="$SCRIPT_DIR" --label \
    bash -c "
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate research
        export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
        export LOCAL_RANK=\$SLURM_LOCALID
        export RANK=\$SLURM_PROCID
        torchrun --nproc_per_node=1 --nnodes=\$SLURM_JOB_NUM_NODES \\
            --node_rank=\$SLURM_NODEID --master_addr=\"$MASTER_ADDR\" \\
            --master_port=\"$MASTER_PORT\" \"$PRETRAIN_SCRIPT\" \\
            --use-mcore-models --num-layers $NUM_LAYERS \\
            --hidden-size $HIDDEN_SIZE --num-attention-heads $NUM_ATTENTION_HEADS \\
            --tensor-model-parallel-size $TP_SIZE --pipeline-model-parallel-size $PP_SIZE \\
            --micro-batch-size $MICRO_BATCH_SIZE --global-batch-size $GLOBAL_BATCH_SIZE \\
            --bf16 --mock-data --tokenizer-type NullTokenizer --vocab-size 128256
    "
```

该脚本的结构遵循与 DeepSpeed 相同的模式：先设置作业级环境变量，再使用 `srun` 启动一个 bash 子 shell，由其设置每个进程的变量并调用 `torchrun`。模型配置变量（`NUM_LAYERS`、`HIDDEN_SIZE` 等）定义了一个拥有 8B 参数的 GPT 模型，而并行配置变量（`TP_SIZE`、`PP_SIZE`、`CP_SIZE`）则控制模型如何分布到各个设备上——应根据硬件和模型规模调整这些变量。

<!-- PDF page 423 -->

示例使用模拟数据（`--mock-data`）进行演示；实际训练时，需要提供真实的数据路径和合适的分词器。提交之前，记得将脚本中的 conda 路径和环境名称替换为你自己的配置：

```bash
cd code/megatron
sbatch run.slurm
```

使用 Megatron-LM 训练时，你会注意到检查点文件可能相当大。对于一个 8B 参数的模型，检查点目录可能如下所示：

```text
code/megatron/checkpoints/gpt_8b/iter_0000010/
27G     __0_0.distcp
27G     __0_1.distcp
27G     __1_0.distcp
27G     __1_1.distcp
24K     common.pt
4.0K    metadata.json
```

为什么会这么大？计算很直接：以 bf16 存储的模型参数占用 8.03B × 2 字节 = 16.06 GB，而以 fp32 存储的 Adam 优化器状态需要 8.03B × 8 字节 = 64.24 GB（动量和方差各占 4 字节）。理论上，这就已经约有 80 GB；实际大小约为 108 GB，还包含分布式优化器分片、文件格式元数据，以及为实现高效并行 I/O 而使用的对齐填充等额外开销。每个 rank 都保存自己的分片（`__0_0.distcp`、`__0_1.distcp` 等），以便在整个集群上并行执行保存和加载操作。管理检查点存储时，可以考虑使用 `--save-interval` 控制检查点的保存频率，实施检查点轮换以仅保留近期检查点，并使用能够承受相应 I/O 负载的分布式文件系统。

另一个实际问题是检查点格式转换。Megatron-LM 以分布式格式（`.distcp` 文件）保存检查点，加载时需要使用 Megatron-LM。如果希望通过 vLLM 或 SGLang 等其他框架使用训练后的模型进行推理，或者只是希望使用原生 PyTorch 加载模型，就需要转换检查点。提供的转换脚本（`code/megatron/convert_megatron_checkpoint.py`）可以完成这项工作：

<!-- PDF page 424 -->

```bash
python code/megatron/convert_megatron_checkpoint.py \
    --checkpoint-dir code/megatron/checkpoints/gpt_8b/iter_0000010 \
    --output-dir exported_checkpoint \
    --format pytorch \
    --num-layers 32 --hidden-size 4096 --num-attention-heads 32 \
    --vocab-size 128256 --max-position-embeddings 2048 \
    --use-mcore-models --bf16
```

导出的检查点完全独立，加载时不需要 Megatron-LM：

```python
import torch
checkpoint = torch.load('exported_checkpoint/model.pt', map_location='cpu')
print(checkpoint['model_config'])
state_dict = checkpoint['model_state_dict']
```

转换后的检查点只包含模型权重（不包含优化器状态），因此体积显著缩小，并且兼容任何基于 PyTorch 的推理框架。如果要在生产环境中转换为 HuggingFace 格式，并正确处理层名称映射与张量形状变换，可以考虑使用 [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)。

## 用于训练的 SLURM 高级功能

除了基本的作业提交之外，SLURM 还提供了若干高级功能，它们对于正式的训练工作流极为有用。本节介绍其中对 AI 从业者最有帮助的功能。

### 用于超参数调优的作业数组

当你需要使用不同的超参数运行同一个训练脚本时——这是超参数搜索中的常见场景——逐个提交作业很快就会变得繁琐。SLURM 的作业数组允许你提交一个脚本，由它产生多个独立作业，每个作业都有唯一的任务 ID，可用于选择不同的配置。

`#SBATCH --array=0-9` 指令告诉 SLURM 创建 10 个作业（索引为 0 到 9）。每个作业通过 `SLURM_ARRAY_TASK_ID` 环境变量接收自己的索引，你可以用这个索引计算超参数。可运行的版本位于 `code/train_array.sh`：

<!-- PDF page 425 -->

```bash
#!/bin/bash
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# 每个数组任务使用不同的超参数
LRS=(0.001 0.0001 0.00001 0.000001)
LR=${LRS[$((SLURM_ARRAY_TASK_ID % 4))]}
BATCH_SIZE=$((32 * (SLURM_ARRAY_TASK_ID / 4 + 1)))
python code/train.py --lr $LR --batch_size $BATCH_SIZE
```

本例对 4 个学习率和 3 个批次大小进行网格搜索（不过 12 种组合中只运行了 10 种）。使用 `sbatch code/train_array.sh` 提交，SLURM 就会调度全部 10 个作业：资源可用时，它们可能并行运行；资源不足时，则会排队等待。

### 使用 salloc 运行交互式作业

虽然 `sbatch` 非常适合正式训练任务，但调试分布式代码往往需要交互式访问。`salloc` 命令会分配资源，并提供一个 shell，让你可以直接运行命令：

```bash
# 分配 2 个节点，每个节点 1 块 GPU，时限为 1 小时
salloc -N 2 --gres=gpu:1 --time=1:00:00
# 分配完成后，交互式运行命令
srun hostname
srun nvidia-smi
srun python code/train.py
# 完成后释放资源
exit
```

这种工作流对于调试极为有用：你可以运行训练脚本，看到失败后修复代码，然后立即重试，无须再次排队等待。只需记住，分配的资源有时间限制，而且空闲时间仍然会计入你的配额。

### 作业依赖关系

实际的训练流水线通常包含多个阶段：数据预处理、训练、评估和检查点转换。你可以通过依赖关系将作业串联起来，而无须手动监控每个作业，再提交下一个作业：

```bash
# 提交第一个作业并获取其 ID
JOB1=$(sbatch --parsable train_stage1.sh)
# 提交第二个作业，仅在第一个作业成功后启动
sbatch --dependency=afterok:$JOB1 train_stage2.sh
```

`--dependency=afterok:$JOB1` 标志告诉 SLURM 暂缓第二个作业，直到第一个作业成功完成。其他依赖类型包括 `afterany`（无论退出

<!-- PDF page 426 -->

状态如何都运行）、`afternotok`（仅在第一个作业失败时运行），以及 `singleton`（同一时间只运行一个使用该名称的作业）。

### 检查点保存与作业恢复

长时间训练不可避免地会遇到中断，例如达到时间限制、节点故障，或被更高优先级的作业抢占。可靠的检查点机制至关重要，而 SLURM 提供了一种能够妥善处理时间限制的机制。

`--signal=SIGUSR1@90` 指令告诉 SLURM，在时限到期前 90 秒向作业发送 `SIGUSR1` 信号。脚本可以捕获这一信号，并触发检查点保存。这与 `SIGTERM` 不同，后者由 SLURM 在立即取消或抢占作业时（`scancel`、节点 drain）发送——生产环境的检查点代码应处理这两种信号。完整示例位于 `code/train_distributed.sh`：

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=SIGUSR1@90  # 在时限到期前 90 秒发送信号
# 处理检查点信号
trap 'echo "Checkpointing..."; python code/checkpoint.py' SIGUSR1
python code/train.py --resume --checkpoint_dir=/path/to/checkpoints
```

信号到达时，trap 处理程序会运行检查点脚本，让训练进程有时间在 SLURM 终止作业之前保存状态。结合训练脚本中的 `--resume` 标志，就可以在多次作业提交之间无缝继续训练。

## 监控与调试

当训练作业跨多个节点运行数小时甚至数天时，有效的监控就变得必不可少。你需要知道作业是否确实正在运行、资源使用情况如何，以及出现问题时应从哪里查起。

<!-- PDF page 427 -->

### 作业监控

最基本的监控从 `squeue` 开始，它会显示队列中作业的状态。配合 `watch` 使用，就能得到一个实时监控面板：

```bash
# 监视作业队列，每秒刷新一次
watch -n 1 squeue -u $USER
# 获取特定作业的详细信息
scontrol show job <job_id>
# 监视特定作业的状态变化
watch -n 1 scontrol show job <job_id>
```

`scontrol show job` 的输出包含已分配节点、开始时间、时间限制和当前状态等有用信息。对于正在运行的作业，可以检查全部已分配节点上的 GPU 利用率：

```bash
# 检查分配给你的所有节点上的 GPU 使用情况
srun -N 2 nvidia-smi
# 对于正在运行的批处理作业，连接到其作业步，而不使用 SSH
srun --jobid=<job_id> nvidia-smi
```

要实时监控作业输出，可对输出文件使用 `tail -f`。默认情况下，SLURM 将输出写入提交目录中的 `slurm-<job_id>.out`：

```bash
tail -f slurm-<job_id>.out
```

对于长时间运行的作业，`sacct` 命令可以提供历史信息，包括资源使用情况：

```bash
# 显示已完成作业及其资源使用情况
sacct -j <job_id> --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# 显示你最近的所有作业
sacct -u $USER --starttime=2024-01-01
```

<!-- PDF page 428 -->

### 日志与输出

SLURM 会捕获作业的 stdout 和 stderr，并将其写入文件。可以使用特殊格式代码自定义文件名：

```bash
#SBATCH --output=train_%j.out    # %j = 作业 ID
#SBATCH --error=train_%j.err     # stderr 使用单独的文件
#SBATCH --output=train_%j_%N.out # %N = 节点名称（适用于多节点场景）
```

分布式训练的一个难点在于，默认情况下所有 rank 都会写入同一个输出文件，使输出相互交错、难以阅读。有几种策略可以处理这个问题。

最简单的办法是在使用 `srun` 时加上 `--label` 标志，在每一行前面添加任务 ID：

```bash
srun --label python train.py
```

要获得更精细的控制，可以在 Python 代码中实现按 rank 区分的日志记录：

```python
import logging
import torch.distributed as dist

def setup_logging():
    rank = dist.get_rank() if dist.is_initialized() else 0
    # 每个 rank 将日志写入自己的文件
    logging.basicConfig(
        filename=f'train_rank_{rank}.log',
        level=logging.INFO,
        format=f'[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s'
    )
    # 可选：仅让 rank 0 向控制台输出日志
    if rank == 0:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger().addHandler(console)
```

这样每个 rank 都有独立的日志文件，调试特定 rank 的问题会容易得多。

<!-- PDF page 429 -->

### 分布式训练的性能剖析

当训练速度慢于预期时，性能剖析有助于确定时间都花在了哪里。PyTorch 内置的 profiler 可以与 SLURM 作业无缝集成，只需注意多个 rank 会同时运行。

基本方法是使用 profiler 上下文管理器包裹几个训练步骤：

```python
from torch.profiler import profile, record_function, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    # 对几个训练步骤进行性能剖析
    for step in range(5):
        with record_function("forward"):
            output = model(input)
        with record_function("backward"):
            loss.backward()
        with record_function("optimizer"):
            optimizer.step()
# 保存跟踪记录（仅在 rank 0 上执行，以避免文件冲突）
if dist.get_rank() == 0:
    prof.export_chrome_trace("trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

`record_function` 上下文管理器会在跟踪记录中添加命名区域，便于识别训练的哪个阶段构成瓶颈。`with_stack=True` 选项会捕获 Python 调用栈，有助于将性能问题追溯到具体的代码行。

导出的跟踪文件可以在 Chrome 的 `chrome://tracing` 或 TensorBoard 中查看。对于分布式训练，应特别关注跟踪记录中的通信操作。如果发现 `ncclAllReduce` 或类似的集合通信操作占据了性能剖析结果的大部分时间，就很可能存在通信瓶颈。常见的解决办法包括增大批次大小，以提高计算与通信的比例；使用梯度累积，减少同步频率；或者在框架支持的情况下，启用通信与计算重叠。

<!-- PDF page 430 -->

当 profiler 无法提供足够的通信问题信息时，可以使用 NCCL 自身提供的调试输出。将以下环境变量添加到 SLURM 脚本中：

```bash
export NCCL_DEBUG=INFO        # 详细的 NCCL 日志
export NCCL_DEBUG_SUBSYS=ALL  # 所有子系统
export TORCH_DISTRIBUTED_DEBUG=DETAIL  # PyTorch 分布式调试
```

它们会生成详细输出，准确显示 NCCL 正在做什么，包括连接建立、环形拓扑、带宽测量以及任何错误。调试卡住或意外变慢的问题时，这种详细信息极为有用，但输出量很大，不适合在正式运行中使用。调查具体问题时，应有选择地启用这些标志。

## 最佳实践

通过前面的示例，可以总结出几种值得特别强调的做法。

### 资源分配

一个常见错误是依赖集群的默认资源分配设置。不同集群有不同的默认值，在实验室集群上能正常工作的配置，到了共享 HPC 系统上可能会悄无声息地失败。始终在批处理脚本中显式指定资源：`--nodes`、`--gres`、`--cpus-per-task`、`--mem` 和 `--time`。这样可以提高脚本的可移植性，也能让脚本本身清楚地说明其资源需求。

当你需要确保独占节点时——大规模训练中经常需要这样做，以避免其他作业的干扰——请使用 `--exclusive` 标志。即使没有使用节点的全部资源，这也能确保其他作业不会共享分配给你的节点。

内存分配尤其值得关注。GPU 显存不足的错误很明显，但 CPU 内存耗尽可能导致静默失败或莫名其妙的崩溃。使用 `--mem`（按节点）或 `--mem-per-cpu` 申请足够的内存，并记住数据加载工作进程也会消耗 CPU 内存。

### 检查点策略

对于长时间训练，检查点策略可能决定了你是损失数天的工作成果，还是在中断后无缝恢复。应按固定的训练步数间隔保存检查点，而不是只在 epoch 结束时保存——如果一个 epoch 很长，那么基于 epoch 的策略意味着发生故障时会丢失大量进度。

<!-- PDF page 431 -->

使用 FSDP 时，可以利用 `torch.distributed.checkpoint` 高效地进行分布式保存，无须将完整模型汇集到单个 rank。对于 DeepSpeed 和 Megatron-LM，应使用它们内置的检查点机制，这些机制能够正确处理分片状态。

最重要的是，在开始长时间运行之前，一定要测试恢复逻辑。提交一个短作业，让它保存检查点，再取消作业，并验证恢复后是否保持相同的训练动态。在损失一周的训练成果之后才发现检查点加载存在 bug，会令人痛苦。

### 处理故障

在大规模运行时，故障不可避免。节点会崩溃，网络连接会中断，作业会被抢占。设计训练流水线时，应把这些情况考虑在内。

实现健康检查，检测卡住的进程——一种常见的故障模式是某个 rank 崩溃，而其他 rank 一直在集合通信操作处等待。PyTorch 的 `init_process_group` 接受 `timeout` 参数；应将其设置为合理的值（例如 30 分钟），使卡住的作业最终以失败结束，而不是无限期地消耗资源。

确保数据加载能够稳健地应对暂时性的文件系统问题。共享文件系统在重负载下偶尔会返回错误；为数据加载加入采用指数退避的重试逻辑，可以避免这些暂时性问题导致作业终止。

最后，可以考虑为可抢占队列实现自动重新提交作业。许多集群提供优先级较低的队列，等待时间较短，但有可能被抢占。使用包装脚本检测抢占并重新提交作业（通过 `--dependency=singleton` 防止重复），可以显著提高你在繁忙集群上的有效吞吐量。

## 常见问题排查

即使经过仔细配置，仍然可能出现问题。本节介绍最常见的问题及其诊断方法。

### 节点不可用

有时，作业以 PD（pending，等待中）状态停留在队列中的时间会超出预期。第一步是检查所申请的节点是否确实可用：

```bash
sinfo -N -l
```

这会显示每个节点的状态。常见状态包括 `idle`（可用）、`alloc`（使用中）、`down`（不可用）和 `drain`（由管理员禁用）。如果节点处于 down 或 drain 状态，就需要等待其恢复，或调整作业以使用其他节点。

<!-- PDF page 432 -->

如果你运行的是本地测试集群（如虚拟节点设置一节所述），可能需要在重启后手动恢复节点：

```bash
scontrol update NodeName=node[6-7] State=RESUME
```

### GPU 分配问题

当作业因 GPU 相关错误而失败时，首先确认 SLURM 能否正确识别 GPU：

```bash
scontrol show nodes | grep Gres
```

这会显示为每个节点配置的通用资源（包括 GPU）。如果未显示 GPU，请检查 SLURM 配置目录中的 `gres.conf` 文件。你也可以直接测试 GPU 分配：

```bash
srun -N 1 --gres=gpu:1 nvidia-smi -L
```

如果此命令失败，问题很可能出在 SLURM 的 GPU 配置上，而不是训练脚本中。

### 通信错误

分布式训练失败通常表现为 NCCL 错误或集合通信操作超时。首先验证节点之间的基本网络连通性：

```bash
srun -N 2 bash -c 'echo "$(hostname): $(ping -c 1 node6 | grep time=)"'
```

如果节点之间无法相互访问，请检查防火墙规则和网络配置。对于 NCCL 特有的问题，可使用 `NCCL_DEBUG=INFO` 启用详细日志，以查看通信究竟在何处失败。常见原因包括网络接口选择不正确（通过 `NCCL_SOCKET_IFNAME` 修正）、InfiniBand 配置问题（尝试设置 `NCCL_IB_DISABLE=1` 以回退到以太网），以及端口冲突（如果默认端口已被占用，则修改 `MASTER_PORT`）。

### 作业挂起

最令人沮丧的问题可能是作业启动后却无限期挂起。这通常发生在某个 rank 崩溃或卡住，而其他 rank 在集合通信操作处等待的时候。

首先，检查作业的输出文件，并使用 `squeue -j <job_id>` 查看作业状态，以确认所有进程是否确实在运行。如果作业显示为运行中却没有任何输出，可以尝试通过 SSH 登录到已分配的节点，使用 `ps aux | grep python` 检查进程状态。

挂起的常见原因包括 world size 不匹配（某个 rank 认为进程数多于实际启动的数量）、数据加载问题（某个 rank 无法访问其他 rank 能够访问的文件），

<!-- PDF page 433 -->

以及自定义代码中不正确的同步引发的死锁。设置 `TORCH_DISTRIBUTED_DEBUG=DETAIL`，并为 `init_process_group` 设置合理的超时时间，有助于诊断这些问题——至少作业会在失败时给出错误消息，而不是永远挂起。

## 代码摘要

- `sbatch`：用于提交批处理作业的 SLURM 命令。
- `srun`：用于运行交互式作业的 SLURM 命令。
- `squeue`：用于查看作业队列的 SLURM 命令。
- `scancel`：用于取消作业的 SLURM 命令。
- `sinfo`：用于查看集群信息的 SLURM 命令。
- `sacct`：用于查看作业记账信息的 SLURM 命令。
- `scontrol`：用于集群控制和配置的 SLURM 命令。
- `torchrun`：与 SLURM 兼容的 PyTorch 启动器。
- `SLURM_PROCID`：表示进程 ID 的 SLURM 环境变量。
- `SLURM_NTASKS`：表示任务数量的 SLURM 环境变量。

## 实用链接

### SLURM 文档和工具

- [SLURM 工作负载管理器文档](https://slurm.schedmd.com/)
- [SLURM GitHub 仓库](https://github.com/SchedMD/slurm)
- [单节点 SLURM 集群 Docker](https://github.com/minyang-chen/single-node-slurm-cluster-docker)
- [DeepOps（GPU 集群部署）](https://github.com/NVIDIA/deepops)

### PyTorch 分布式训练

- [PyTorch 分布式概述](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [PyTorch FSDP 教程](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [PyTorch 分布式检查点](https://pytorch.org/docs/stable/distributed.checkpoint.html)

<!-- PDF page 434 -->

### DeepSpeed 和 Megatron-LM

- [DeepSpeed 文档](https://www.deepspeed.ai/)
- [DeepSpeed GitHub](https://github.com/microsoft/DeepSpeed)
- [Megatron-LM GitHub](https://github.com/NVIDIA/Megatron-LM)
- [Megatron-Bridge（检查点转换）](https://github.com/NVIDIA-NeMo/Megatron-Bridge)

### 教程和指南

- [使用 SLURM 优化语言模型训练（Medium，2024）](https://medium.com/@viktorciroski/optimizing-language-model-training-a-practical-guide-to-slurm-a6621d3c1bf2)
- [在 GCP 上部署使用 SLURM 的自动伸缩 HPC 集群](https://codelabs.developers.google.com/codelabs/hpc-slurm-on-gcp)

### 研究

- [ZenFlow：通过异步更新实现无停顿的卸载训练（2025）](https://arxiv.org/abs/2505.12242)
- [Domino：通过通用张量切片与重叠消除 LLM 训练中的通信（2024）](https://arxiv.org/abs/2409.15241)

## 参考资料

1. PBS Professional 目前由 Altair 维护。商业版本请参见 [PBS Professional](https://www.altair.com/pbs-professional/)，开源 OpenPBS 请参见 [OpenPBS GitHub 仓库](https://github.com/openpbs/openpbs)。
2. IBM Spectrum LSF 广泛应用于金融服务和生命科学领域。参见 [IBM HPC 工作负载管理](https://www.ibm.com/products/hpc-workload-management)。
3. HTCondor 由威斯康星大学麦迪逊分校的高吞吐计算中心开发。官方网站请参见 [HTCondor](https://htcondor.org/)，得克萨斯大学奥斯汀分校的部署示例请参见 [Condor 文档](https://www.cs.utexas.edu/facilities/documentation/condor)。
4. 可以利用 [Volcano](https://volcano.sh/) 等项目，或结合 GPU 调度插件的 Kubernetes Job API，扩展 Kubernetes 以支持 HPC 工作负载。
5. SLURM 由 SchedMD 维护。官方文档和下载资源位于 [SLURM 官网](https://slurm.schedmd.com/)。

<!-- PDF page 435 -->

## 练习

### 编写基本的 SLURM 作业脚本

创建一个用于分布式 PyTorch 训练的 SLURM 作业脚本，并合理分配资源。

要求：

- 申请 2 个节点，每个节点配备 4 块 GPU。
- 设置合适的时间限制和内存。
- 配置分布式训练的环境变量。
- 处理 NCCL 初始化。
- 添加日志记录和错误处理。

测试你的实现：

```bash
#!/bin/bash
#SBATCH --job-name=ddp-training
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# 在此编写你的实现：
# 1. 加载模块（CUDA、Python 等）
# 2. 设置 MASTER_ADDR 和 MASTER_PORT
# 3. 设置 NCCL 环境变量
# 4. 使用 srun 启动分布式训练

# 验证你的脚本：
# sbatch train.slurm
# squeue -u $USER
# cat logs/<job_id>.out
```

### 使用 SLURM 实现自动检查点保存

创建一个训练脚本，妥善处理 SLURM 抢占和时间限制。

<!-- PDF page 436 -->

要求：

- 检测 SLURM 检查点信号：由 `#SBATCH --signal=SIGUSR1@90` 发出的 `SIGUSR1`（到达时间限制前的宽限期），以及由 `scancel` 或抢占发出的 `SIGTERM`。
- 在作业结束前保存检查点。
- 实现作业自动重新提交。
- 从最新检查点恢复。
- 跟踪多次重启累计的总训练时间。

测试你的实现：

<!-- PDF page 437 -->

```python
import signal
import os
import torch
import torch.distributed as dist

class SLURMCheckpointer:
    def __init__(self, checkpoint_dir: str, model, optimizer):
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.optimizer = optimizer
        self.step = 0
        self.should_stop = False

        # 注册信号处理函数
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGUSR1, self._handle_signal)

    def _handle_signal(self, signum, frame):
        """处理 SLURM 检查点或取消信号。"""
        print(f"Received signal {signum}, saving checkpoint...")
        self.should_stop = True

    def save(self):
        """保存检查点（仅 rank 0）。"""
        pass

    def load(self) -> bool:
        """加载最新检查点。加载成功时返回 True。"""
        pass
    def should_checkpoint(self) -> bool:
        """检查是否应该保存并退出。"""
        return self.should_stop

# 在训练循环中使用
checkpointer = SLURMCheckpointer("./checkpoints", model, optimizer)
checkpointer.load()  # 如果存在检查点，则恢复

for step in range(checkpointer.step, max_steps):
    # 训练步骤
    loss = train_step(model, batch)

    if checkpointer.should_checkpoint():
        checkpointer.save()
        # 重新提交作业
        if int(os.environ.get("SLURM_PROCID", 0)) == 0:
            os.system("sbatch train.slurm")
        break
```

### 配置多节点 NCCL 通信

编写一个诊断脚本，验证 SLURM 节点之间的 NCCL 通信。

要求：

- 验证所有节点都能通信。
- 测量节点间带宽。
- 测试不同的 NCCL 算法（Ring、Tree）。
- 识别通信瓶颈。
- 生成诊断报告。

测试你的实现：

<!-- PDF page 438 -->

<!-- PDF page 439 -->

```python
import torch
import torch.distributed as dist
import os
import time

def diagnose_nccl():
    """诊断 SLURM 环境中的 NCCL 通信。"""
    # 初始化分布式环境
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    # 获取节点信息
    node_name = os.environ.get("SLURMD_NODENAME", "unknown")
    print(f"Rank {rank}/{world_size} on {node_name}, GPU {local_rank}")

    # 测试 AllReduce 带宽
    sizes_mb = [1, 10, 100, 500]
    results = []

    for size_mb in sizes_mb:
        tensor = torch.randn(int(size_mb * 1e6 / 4)).cuda()

        # 预热
        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()

        # 基准测试
        start = time.time()
        for _ in range(10):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        bandwidth = (size_mb * 2 * 10) / elapsed  # Ring AllReduce 搬运的数据量约为 2 倍；NCCL 可能选择 Tree 或其他算法
        results.append((size_mb, bandwidth))

        if rank == 0:
            print(f"Size: {size_mb:4d} MB, Bandwidth: {bandwidth:.1f} GB/s")

    # 测试点对点通信（rank 0 与所有其他 rank）
    if rank == 0:
        print("\nPoint-to-point latency:")
        for target in range(1, world_size):
            tensor = torch.zeros(1).cuda()
            start = time.time()
            for _ in range(100):
                dist.send(tensor, dst=target)
                dist.recv(tensor, src=target)
            elapsed = time.time() - start
            latency_us = (elapsed / 200) * 1e6
            print(f"  Rank 0 <-> Rank {target}: {latency_us:.1f} us")
    else:
        tensor = torch.zeros(1).cuda()
        for _ in range(100):
            dist.recv(tensor, src=0)
            dist.send(tensor, dst=0)

    dist.destroy_process_group()

if __name__ == "__main__":
    diagnose_nccl()
```

> 译注（原书单位问题）：上例的 `size_mb` 以 MB 为单位，`elapsed` 以秒为单位，因此 `bandwidth` 的计算结果单位是 MB/s；原书输出字符串却标为 GB/s。这里保留原式和原输出，未静默改写。

### 实现用于超参数搜索的作业数组

创建一个 SLURM 作业数组，以并行执行超参数搜索。

要求：

- 定义超参数网格。
- 将数组任务 ID 映射到超参数。
- 运行独立的训练作业。
- 收集并比较结果。
- 找出最佳超参数。

测试你的实现：

<!-- PDF page 440 -->

```bash
#!/bin/bash
#SBATCH --job-name=hp-search
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/hp_%A_%a.out

# 超参数网格
LEARNING_RATES=(1e-4 3e-4 1e-3 3e-3)
BATCH_SIZES=(16 32 64)

# 计算索引
NUM_LR=${#LEARNING_RATES[@]}
LR_IDX=$((SLURM_ARRAY_TASK_ID % NUM_LR))
BS_IDX=$((SLURM_ARRAY_TASK_ID / NUM_LR))

LR=${LEARNING_RATES[$LR_IDX]}
BS=${BATCH_SIZES[$BS_IDX]}

echo "Task $SLURM_ARRAY_TASK_ID: LR=$LR, BS=$BS"

python train.py --lr $LR --batch-size $BS --output-dir results/hp_$SLURM_ARRAY_TASK_ID
```

<!-- PDF page 441 -->

```python
# collect_results.py
import os
import json
import glob

def collect_hp_results(results_dir: str):
    """收集并比较超参数搜索结果。"""
    results = []

    for result_file in glob.glob(f"{results_dir}/hp_*/metrics.json"):
        with open(result_file) as f:
            metrics = json.load(f)
        results.append(metrics)

    # 按验证损失排序
    results.sort(key=lambda x: x["val_loss"])

    print("Top 5 configurations:")
    for i, r in enumerate(results[:5]):
        print(f"{i+1}. LR={r['lr']}, BS={r['batch_size']}, "
              f"Val Loss={r['val_loss']:.4f}")
    return results[0]  # 最佳配置

best = collect_hp_results("results")
print(f"\nBest: LR={best['lr']}, BS={best['batch_size']}")
```

### 监控 SLURM 作业并进行性能剖析

创建用于跟踪 SLURM 上分布式训练作业的监控工具。

要求：

- 监控各节点的 GPU 利用率。
- 跟踪训练进度（损失、吞吐量）。
- 检测慢进程和通信问题。
- 生成实时仪表盘。
- 在出现异常时告警。

测试你的实现：

<!-- PDF page 442 -->

<!-- PDF page 443 -->

```python
import subprocess
import time
import json
from datetime import datetime

class SLURMJobMonitor:
    def __init__(self, job_id: int):
        self.job_id = job_id
        self.metrics_history = []

    def get_node_list(self) -> list[str]:
        """获取该作业的节点列表。"""
        result = subprocess.run(
            ["squeue", "-j", str(self.job_id), "-o", "%N", "-h"],
            capture_output=True, text=True
        )
        return self._expand_nodelist(result.stdout.strip())

    def get_gpu_utilization(self, node: str) -> dict:
        """通过 srun 获取节点的 GPU 利用率（无需 SSH 访问权限）。"""
        result = subprocess.run(
            ["srun", "-w", node, "nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )

        # 解析输出
        lines = result.stdout.strip().split("\n")
        gpus = []
        for line in lines:
            util, mem_used, mem_total = map(float, line.split(", "))
            gpus.append({
                "utilization": util,
                "memory_used_gb": mem_used / 1024,
                "memory_total_gb": mem_total / 1024,
            })
        return gpus

    def collect_metrics(self) -> dict:
        """收集所有节点的指标。"""
        nodes = self.get_node_list()
        metrics = {
            "timestamp": datetime.now().isoformat(),
            "nodes": {}
        }

        for node in nodes:
            metrics["nodes"][node] = self.get_gpu_utilization(node)

        self.metrics_history.append(metrics)
        return metrics

    def detect_anomalies(self) -> list[str]:
        """检测潜在问题。"""
        anomalies = []
        if not self.metrics_history:
            return anomalies

        latest = self.metrics_history[-1]
        for node, gpus in latest["nodes"].items():
            for i, gpu in enumerate(gpus):
                if gpu["utilization"] < 50:
                    anomalies.append(f"{node} GPU {i}: Low utilization ({gpu['utilization']:.0f}%)")
                if gpu["memory_used_gb"] / gpu["memory_total_gb"] > 0.95:
                    anomalies.append(f"{node} GPU {i}: High memory usage")

        return anomalies

# 使用示例
monitor = SLURMJobMonitor(job_id=12345)
while True:
    metrics = monitor.collect_metrics()
    anomalies = monitor.detect_anomalies()

    print(f"\n[{metrics['timestamp']}]")
    for node, gpus in metrics["nodes"].items():
        avg_util = sum(g["utilization"] for g in gpus) / len(gpus)
        print(f"  {node}: {avg_util:.0f}% GPU util")

    if anomalies:
        print("  Anomalies:", anomalies)

    time.sleep(30)
```

> 译注（原书练习骨架）：`SLURMJobMonitor` 调用了 `_expand_nodelist()`，但原书未给出该辅助方法；`get_gpu_utilization()` 标注返回 `dict`，实际返回的是 GPU 列表。这里按原书保留，读者完成练习时需补充实现并核对返回类型。

### 预期学习成果

完成这些练习后，你应该能够：

- 为分布式训练编写有效的 SLURM 作业脚本。
- 处理作业抢占，并实现自动检查点保存。
- 诊断并优化 NCCL 通信。
- 使用 SLURM 作业数组执行超参数搜索。
- 监控分布式训练作业并进行性能剖析。
- 排查 SLURM 环境中的常见问题。


<a id="chapter-09"></a>

<!-- PDF page 444 -->

# 第 9 章：生产环境 LLM 服务栈

构建端到端生产系统，提供可靠的 LLM 服务

> 一切都会出故障，而且一直如此。
>
> Werner Vogels，Amazon 首席技术官

## 生产环境 LLM 服务系统剖析

在前面的章节中，我们探讨了如何使用 DDP、FSDP、DeepSpeed 和 Megatron-LM 等分布式技术，大规模训练大型模型。我们还研究了 vLLM 和 SGLang 等推理引擎，它们能够优化单节点和多节点推理。现在，是时候把这些部分组合成一个完整的生产系统了。

AI 模型服务涵盖广泛的工作负载。传统机器学习模型——梯度提升树、线性模型和小型神经网络——通常通过 TensorFlow Serving 或 Triton Inference Server 等框架在 CPU 上提供服务。用于图像分类或目标检测的计算机视觉模型，也可以借助 ONNX Runtime 等优化运行时在 CPU 上高效运行；ONNX Runtime 多年来一直支撑着生产环境中的计算机视觉工作负载。只有模型更大或吞吐量要求更高时，才需要 GPU。由于输入大小固定，这些工作负载的延迟相对容易预测。用于图像生成的扩散模型（Stable Diffusion、DALL-E）采用迭代去噪过程，带来了独特的挑战，需要精心设计批处理策略，而且通常能从无分类器引导缓存等技术中获益。

然而，LLM 服务具有自身独特的特征，与这些其他工作负载有所不同。文本生成的自回归特性意味着输出长度不可预测：一个只需回答“是”或“否”的简单问题可能生成 2 个 token，而一个代码

<!-- PDF page 445 -->

生成请求可能生成 2,000 个 token。这种变化使批处理和资源分配从根本上不同于输出固定的模型。KV cache 随序列长度线性增长，带来了传统机器学习服务中不存在的内存压力。此外，聊天应用的流式特性意味着用户希望在 token 生成时就看到它们，而不只是看到最终响应。

本章专门讨论 LLM 服务，以第 6 章和第 7 章介绍的推理引擎为基础。我们讨论的架构模式——路由、负载均衡和可观测性——广泛适用于 AI 服务，但具体实现及其权衡是针对大语言模型的独特需求设计的。

生产环境 LLM 服务系统不只是一个运行在 GPU 上的模型。它是一个复杂的分布式系统，由多个组件协同工作，提供可靠、可扩展且经济高效的推理服务。在深入具体部署策略之前，理解这一架构至关重要。

典型的生产服务栈包括以下组件：

- **API 网关（API Gateway）**。网关位于客户端与后端服务之间，负责请求路由、身份验证、限流和负载均衡。它是统一入口，屏蔽多个模型运行器及路由决策的复杂性。
- **模型运行器（Model Runner）**。这是系统的核心：一个有状态、由 GPU 支撑的推理引擎，负责管理模型加载、KV cache 和连续批处理。在生产环境中，通常会使用 vLLM 或 SGLang（第 6 章和第 7 章介绍过）作为模型运行器，但无论选择哪个引擎，这些架构原则都适用。
- **监控与可观测性（Monitoring and Observability）**。生产系统需要能够看清内部发生了什么。可观测性通常通过观测埋点库集成到各个组件中，而不是作为一个独立服务存在。它包括指标采集（通常导出到 Prometheus）、分布式追踪（OpenTelemetry）和结构化日志。没有可观测性，调试生产问题几乎不可能。
- **分词器服务（Tokenizer Service，可选）**。这是一个无状态的轻量级服务，负责文本分词和反分词。vLLM 等现代推理引擎在内部处理分词，因此单独的分词器服务已经不太常见。它可用于在推理之前统计 token 数量（用于计费或限流）、校验输入长度，或配合自定义推理后端使用。

<!-- PDF page 446 -->

![图 9.1：生产环境 LLM 服务架构](assets/original/page-446-image-01.png)

图 9.1：生产环境 LLM 服务架构。

图中标注：Clients 为客户端；API Gateway 为 API 网关；Routing, Auth, Rate Limiting 为路由、身份验证和限流；Tokenizer Service 为分词器服务；Model Runner 为模型运行器；Monitoring & Observability 为监控与可观测性；Logging 为日志记录；Request Routing 为请求路由；Request Flow 为请求流；Inference Engines 为推理引擎；Metrics & Tracing 为指标与追踪。底部图例依次为客户端层（Client Layer）、网关层（Gateway Layer）、服务层（Service Layer）和推理层（Inference Layer）。

图 9.1 展示了这些组件如何组合在一起。客户端向 API 网关发送请求，网关根据所请求的模型和当前负载，将请求路由到合适的模型运行器。所有组件都向可观测性栈报告指标和追踪信息。

`code/basic/` 中提供了一个简化实现。示例默认使用 Qwen2.5-1.5B-Instruct 模型，它能在大多数显存为 8GB 或以上的 GPU 上轻松运行。如果希望进一步减小资源占用，可以修改代码中的模型名称，替换成 Qwen2.5-0.5B-Instruct 或 TinyLlama-1.1B-Chat。

要试用这些示例，首先安装依赖。我们在 conda 环境中使用以下版本进行了测试：

<!-- PDF page 447 -->

```bash
conda create -n usao python=3.12
conda activate usao
pip install fastapi==0.133.1 uvicorn==0.35.0 httpx==0.28.1 \
    pydantic==2.12.5 transformers==4.57.3 vllm==0.15.1
```

你的环境可能需要不同版本；请根据需要调整，使其兼容你的 CUDA 和 PyTorch 环境。

如果下载模型时遇到 `401 Client Error` 或 `403 Forbidden`，需要设置 Hugging Face token：

```bash
export HF_TOKEN=your_huggingface_token
```

可以从 [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 获取 token。有些模型要求先在模型页面接受许可协议，才能获得访问权限。

在一个终端中启动模型运行器（这会下载并加载模型）：

```bash
cd code/basic
uvicorn model_runner:app --host 0.0.0.0 --port 8002
```

模型运行器（`code/basic/model_runner.py`）是一个封装 vLLM 以执行推理的 FastAPI 服务。它在启动时加载模型，并提供 `/generate` 端点。首次运行时需要下载权重并编译 CUDA graph，因此模型加载需要一两分钟。

在另一个终端中启动 API 网关：

```bash
uvicorn api_gateway:app --host 0.0.0.0 --port 8000
```

API 网关（`code/basic/api_gateway.py`）是面向外部的入口。在这个简化示例中，它提供限流功能，并将请求路由到模型运行器。生产环境的网关还会添加身份验证、跨副本负载均衡和请求排队功能。

随后就可以向网关发送请求：

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is machine learning?", "max_tokens": 100}'
```

<!-- PDF page 448 -->

`code/basic/` 目录还包含一个独立的分词器服务（`tokenizer_service.py`），演示如何构建单独的分词层。尽管 vLLM 在内部处理分词，但独立服务仍然适用于扩散模型（需要 CLIP 分词）、用于计费的 token 计数或自定义后端。该服务启动时会加载两个分词器：用于 LLM 的 Qwen2.5-1.5B 分词器，以及用于 Stable Diffusion 等扩散模型的 `openai/clip-vit-large-patch14` 分词器。要试用它，启动服务：

```bash
uvicorn tokenizer_service:app --host 0.0.0.0 --port 8001
```

分词器仅在 CPU 上加载词表文件，不需要 GPU，因此该服务可以在任何机器上运行。服务启动后，可以对供 LLM 使用的文本进行分词：

```bash
curl -X POST http://localhost:8001/tokenize \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-1.5b", "text": "Hello world"}'
```

对于 Stable Diffusion 等扩散模型，文本提示词需要先经过 CLIP 分词，文本编码器才能处理它。同一个服务可以通过不同的模型名称处理这种情况：

```bash
curl -X POST http://localhost:8001/tokenize \
  -H "Content-Type: application/json" \
  -d '{"model": "stable-diffusion", "text": "a photo of a cat"}'
```

如果只需要 token 数量，例如用于计费或强制执行输入长度限制，`/count` 端点只返回数量，而不返回完整的 token 列表：

```bash
curl -X POST http://localhost:8001/count \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-1.5b", "text": "How many tokens is this?"}'
```

这个基本示例没有包含监控层；我们将在“在 Kubernetes 上部署 LLM 服务”一节中介绍可观测性模式。

## 请求路由与流量管理

在生产系统中，通常需要同时服务多个模型、智能地路由请求，并在实例之间均衡负载。除基本路由之外，还需要安全发布新模型版本和开展实验的策略。本节将介绍

<!-- PDF page 449 -->

完整的流量管理体系：路由、负载均衡、金丝雀部署和 A/B 测试。

### 路由策略

在多模型部署中，常见的请求路由方法有三种：

- **基于特征的路由**检查请求内容，确定最合适的模型。例如，与代码有关的提示词可能被路由到 Code Llama，而一般聊天则交给对话模型。当不同模型各有所长时，这种方法效果很好，但需要仔细设计关键词匹配或分类逻辑。
- **A/B 流量划分**使用一致性哈希将用户分配到不同模型变体。关键是使用用户 ID（或会话 ID）作为哈希输入，确保同一用户总是获得同一个模型。这种一致性对于有意义的 A/B 比较至关重要：如果用户在模型之间随机跳转，就无法把性能差异归因于模型本身。
- **动态模型选择**考虑当前负载、延迟预算和成本约束等运行时因素。对成本敏感的请求可以路由到更小、更便宜的模型，而对延迟要求严格的请求则交给当前最快的选项。这种方法需要实时跟踪模型性能指标。

这三种策略的实现都位于 `code/basic/routing.py` 中。`FeatureBasedRouter`、`ABRouter` 和 `DynamicRouter` 类演示了这些模式。

### 负载均衡

确定由哪个模型处理请求之后，还需要选择该模型的哪个实例来接收请求。三种标准方法如下：

**轮询（Round-robin）**按顺序循环选择实例，将请求均匀分配到各个实例。它很简单，在实例容量相近、请求成本相似时效果很好。

**最少连接（Least connections）**将请求路由到活动请求最少的实例。这能自然地应对请求耗时不同的情况，避免慢请求使某个实例落后，而其他实例却处于空闲状态。

**加权均衡（Weighted balancing）**为不同实例分配不同的容量权重，适合使用异构硬件的情况，例如某些实例运行在 A100 上，另一些运行在 H100 上。

这三种负载均衡器以及与之集成的健康检查器，都在 `code/basic/load_balancer.py` 和 `code/basic/health_check.py` 中实现。

<!-- PDF page 450 -->

### 金丝雀部署与 A/B 测试

除了将请求路由到现有模型，还需要安全引入新模型版本的策略。金丝雀部署允许在监控问题的同时逐步发布新模型。A/B 测试则支持在生产环境中比较模型性能。这两种技术对于安全、数据驱动的模型更新都至关重要。

**金丝雀部署（Canary Deployment）**。其思想很简单：不一次性将所有流量切换到新模型，而是先将一小部分流量（例如 10%）发送给新的“金丝雀”模型，其余流量继续由稳定版本处理。对两个版本进行监控，比较错误率和延迟。如果金丝雀表现良好，就逐步增加其流量份额。如果表现不佳，就立即回滚，将对用户的影响降至最低。需要跟踪的关键指标是错误率和延迟。一种合理的晋级策略可以允许金丝雀的错误率比稳定版本高出最多 10%、延迟高出最多 20%；如果金丝雀的错误率超过稳定版本的两倍，则触发回滚。

**流量迁移（Traffic Shifting）**。这是将用户逐步从稳定版本迁移到金丝雀版本的机制。典型的推进过程可能是：10% → 25% → 50% → 75% → 100%。每一步都要等待积累足够多的请求（达到统计显著性），然后再决定继续推进还是回滚。

**A/B 测试**。A/B 测试与金丝雀部署的目标不同：金丝雀侧重安全发布，而 A/B 测试侧重比较不同方案，以便依据数据作出决策。A/B 测试可以比较两个不同的模型、两个不同的提示词模板，或两种不同的推理配置。关键要求是分配必须保持一致：同一用户必须始终看到同一个变体，这通过对用户 ID 进行一致性哈希来实现。

示例实现位于 `code/basic/canary.py`。以下导入语句假定当前工作目录为 `code/basic/`：

<!-- PDF page 451 -->

```python
from canary import CanaryDeployment, TrafficShifter, ABTestFramework, ABTestConfig

# 示例 1：针对新模型版本的金丝雀部署
canary = CanaryDeployment(
    stable_model="llama-2-7b-v1",
    canary_model="llama-2-7b-v2",
    traffic_percent=0.1  # 初始向金丝雀分配 10% 流量
)

# 路由一个请求
model = canary.route({"prompt": "Hello"})  # 返回稳定模型或金丝雀模型

# 获得响应后，记录指标
canary.record_metrics(model, latency=0.15, error=False)

# 检查金丝雀是否应该晋级或回滚
if canary.should_promote():
    print("Canary performing well, increase traffic")
elif canary.should_rollback():
    print("Canary failing, rolling back")

# 示例 2：逐步迁移流量
shifter = TrafficShifter("model-v1", "model-v2")
shifter.increase_traffic()  # 0% -> 10%
shifter.increase_traffic()  # 10% -> 25%
# ……根据指标继续推进

# 示例 3：对两个模型进行 A/B 测试
ab = ABTestFramework()
ab.register_test(ABTestConfig(
    test_name="model_comparison",
    variants={"llama-7b": 0.5, "mistral-7b": 0.5},
    metrics=["latency", "quality_score"]
))

# 将用户分配给一个变体（在各次请求之间保持一致）
variant = ab.assign_variant("model_comparison", user_id="user123")

# 服务完成后记录指标
ab.record_metric("model_comparison", variant, "latency", 0.12)

# 获取聚合结果
results = ab.get_results("model_comparison")
```

这些模式与 API 网关集成：在生产环境中，需要将路由逻辑接入请求处理流水线。

## 运维：可观测性、可靠性与成本

除了流量管理，生产系统还需要运维能力：监控系统健康状况、优雅地处理故障，以及优化成本。这些贯穿全局的关注点适用于服务栈中的每个组件。

<!-- PDF page 452 -->

### 可观测性

在分布式 LLM 服务系统中，单个请求可能经过 API 网关、分词器服务和模型运行器；如果没有适当的可观测性，调试问题几乎不可能。生产环境 LLM 服务需要三类可观测性：

**使用 OpenTelemetry 进行分布式追踪**，跟踪请求在多个服务之间的流转。每个服务创建记录耗时和元数据的“跨度”（span），并通过在 HTTP 头中传播的 trace ID 将它们关联起来。当请求很慢时，可以准确看到延迟来自哪个服务。

**使用 Prometheus 采集指标**，跟踪聚合统计信息：请求数量、延迟直方图、错误率和资源利用率。与会进行采样的追踪不同，指标覆盖每个请求，因此对于告警和 SLO 监控至关重要。LLM 服务的关键指标包括按模型统计的每秒请求数、延迟百分位数（p50、p95、p99）、活动请求数和 GPU 利用率。

**结构化日志**以机器可解析的格式（通常为 JSON）记录单个请求的详细信息。与传统日志不同，结构化日志可以查询和聚合，例如查找某个用户所有耗时超过 5 秒的请求。

这三种机制的示例实现位于 `code/basic/observability.py` 中。

### 可靠性与容错

**缓解冷启动**。LLM 推理存在显著的冷启动延迟：加载模型并预热 GPU 可能需要 30–60 秒。有两种策略可以缓解这一问题：启动时预热（加载完成后立即向模型发送模拟请求），以及保活请求（周期性发送模拟请求，防止模型在空闲期间变冷）。

**自动伸缩**。基于请求的自动伸缩根据流量调整副本数。关键参数包括目标 RPS、扩容阈值（通常为目标值的 120%）、缩容阈值（通常为目标值的 50%）和冷却期。对于 LLM 服务，应谨慎缩容：启动一个新的 GPU 实例需要数分钟，因此稍微保留一些富余容量，比容量不足时措手不及更好。

**背压**。当流量超过容量时，有界请求队列提供背压：队列满时，新请求立即被拒绝并返回 503 错误，而不是在长时间等待后才超时。这向客户端发出明确的信号，告知其稍后重试或路由到其他后端。

<!-- PDF page 453 -->

### 成本优化

GPU 实例价格昂贵，因此成本优化十分重要。竞价实例（Spot instances，或可抢占虚拟机）比按需实例便宜 60%–90%，但可能在短暂通知后就被终止。一种典型策略是使用 50% 的竞价实例提供基线容量，并在竞价实例被抢占时，让按需实例承接流量。模型选择会将对成本敏感的请求路由到更小、更便宜的模型；7B 模型的单 token 成本可能只有 13B 模型的一半，而在许多用例中，质量差异并不足以抵消这笔成本。

预热、自动伸缩、请求排队和成本优化路由的示例实现位于 `code/basic/fault_tolerance.py` 中。

## 在 Kubernetes 上部署 LLM 服务

到目前为止讨论的概念——路由、负载均衡、金丝雀部署、可观测性和容错——都是与平台无关的模式。你可以在裸机服务器上、使用 Docker Compose，或者在任何云平台上实现它们。不过，Kubernetes（K8s）已成为生产环境 LLM 服务的主流平台。

Kubernetes（[Kubernetes 官方网站](https://kubernetes.io/)）是一个开源容器编排系统，最初由 Google 开发，现在由云原生计算基金会（Cloud Native Computing Foundation，CNCF）维护。Kubernetes 的核心职责是在机器集群上管理容器化工作负载，处理调度、伸缩、网络和存储。你在 YAML 清单中描述期望状态：一个服务需要多少个副本、每个副本需要多少 CPU 和内存，以及它们应该如何暴露到网络中。Kubernetes 会持续工作，使实际状态与期望状态一致。这种声明式模型，加上自愈能力（自动重启失败的容器、在节点故障时重新调度工作负载），使 Kubernetes 非常适合需要高可用性的生产系统。

<!-- PDF page 454 -->

具体到 LLM 服务，Kubernetes 为我们已经讨论过的许多模式提供了原生基础机制：

| 概念 | Kubernetes 原语 | 实际用途 |
| --- | --- | --- |
| 负载均衡 | Service、Ingress | 通过网关进行感知模型的路由 |
| 自动伸缩 | [HPA（Horizontal Pod Autoscaler，Pod 水平自动伸缩器）](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)、[KEDA（Kubernetes Event-driven Autoscaling，Kubernetes 事件驱动自动伸缩）](https://keda.sh/) | 根据每秒请求数或队列深度进行伸缩 |
| 健康检查 | 存活性／就绪性探针（Liveness/Readiness Probes） | `/health`、`/ready` 端点 |
| 金丝雀部署 | Ingress 流量划分 | 模型版本之间的加权路由 |
| 可观测性 | Prometheus、OpenTelemetry | 延迟、吞吐量、GPU 指标 |
| 容错 | Pod 重启（[PodDisruptionBudget](https://kubernetes.io/docs/tasks/run-application/configure-pdb/)） | 排空请求后优雅关闭 |
| GPU 调度 | 设备插件、requests/limits | Pod 规格中的 `nvidia.com/gpu: 1` |

表 9.1：Kubernetes 原语。

<!-- 分段边界：本段止于 PDF 第 454 页表 9.1；后续第 455 页继续 Kubernetes 部署讨论，无未完句或未闭合代码。 -->

<!-- PDF page 455 -->

![图 9.2：面向 LLM 服务的 Kubernetes 原语](assets/original/page-455-image-01.png)

图 9.2：面向 LLM 服务的 Kubernetes 原语

图中标注：External Traffic 为外部流量；Ingress 负责 TLS 和路由规则；Service 负责负载均衡；Deployment 为部署，Pod 运行 vLLM；HPA 为 Horizontal Pod Autoscaler（Pod 水平自动扩缩器）；GPU Nodes 为 GPU 节点，使用 `nvidia.com/gpu` 进行调度；Node 1–4 为节点 1–4。两个部署分别接收 90% 和 10% 的流量。

图 9.2 展示了这些原语在典型配置中如何配合。外部流量通过 Ingress 进入，由它路由到 Service，再由 Service 在各个 Deployment 之间执行负载均衡。每个 Deployment 管理多个运行 vLLM 的 Pod，Horizontal Pod Autoscaler（HPA）根据需求调整副本数量。两个 Deployment（model-v1 和 model-v2）通过加权流量分配（90%/10%）实现金丝雀部署。在底层，GPU 节点使用 NVIDIA 设备插件调度工作负载。

Kubernetes 让你声明期望状态，并负责实现细节，无需从零实现这些模式。这种声明式方法，加上丰富的 Operator 和工具生态，使 vLLM Production Stack、llm-d 等生产级 LLM 服务栈选择以 Kubernetes 为基础构建。

我们将分两步探索基于 Kubernetes 的 LLM 服务。首先，使用 [k3d](https://k3d.io/) 搭建本地开发环境。k3d 用于在 Docker 中运行 k3s（Rancher Labs 的精简 Kubernetes 发行版），是一种完全运行在 Docker 中的轻量级 Kubernetes 方案。这为我们提供了安全的试验环境，可以在部署到生产环境之前尝试各种配置。然后，我们将部署 [llm-d（Kubernetes 上的生产级 LLM 服务）](https://llm-d.ai/)，这是一个达到生产就绪水平的服务栈，它将我们已经讨论过的所有模式——

<!-- PDF page 456 -->

路由、自动扩缩容、可观测性和容错——实现为 Kubernetes 原生资源。

### 使用 k3d 进行本地开发

k3d 将轻量级 Kubernetes 发行版 [k3s（轻量级 Kubernetes）](https://k3s.io/) 封装在 Docker 容器中，让你在几分钟内获得功能完整的 Kubernetes 集群。它很轻量（不需要虚拟机），支持 GPU 透传，并且所生成的清单可以原封不动地用于生产集群。因此，它非常适合在部署到生产环境之前开发和测试 LLM 服务配置。

完整的 k3d 配置脚本位于 `code/k3d/`。配置包含三个主要步骤：安装前置依赖、构建支持 GPU 的自定义 k3s 镜像，以及创建集群。

```bash
cd code/k3d
# 步骤 1：安装前置依赖（NVIDIA Container Toolkit、k3d）
./install-prerequisites.sh
# 步骤 2：构建自定义 k3s-cuda 镜像
./build.sh
# 步骤 3：创建支持 GPU 的集群
./create-cluster.sh
```

`install-prerequisites.sh` 脚本检查 NVIDIA 驱动，安装 NVIDIA Container Toolkit，并安装 k3d。`build.sh` 脚本创建支持 CUDA 和 NVIDIA 运行时的自定义 k3s 镜像；之所以需要它，是因为默认 k3s 镜像不包含 GPU 支持。

这个自定义镜像将 k3s、CUDA 和 NVIDIA Container Toolkit 组合在一起。关键文件是 `code/k3d/Dockerfile` 和 `code/k3d/device-plugin-daemonset.yaml`。Dockerfile 使用多阶段构建，将 k3s 二进制文件复制到 NVIDIA CUDA 基础镜像中，随后安装容器工具包，并将 containerd 配置为使用 NVIDIA 运行时。设备插件清单会在集群启动时自动部署，以 `nvidia.com/gpu` 资源的形式让 Kubernetes 看到 GPU。

`build.sh` 脚本会自动检测本地 CUDA 版本，并获取最新的 k3s 发行版，因此大多数情况下直接运行即可，无需传入参数。如果需要指定版本，可以通过环境变量覆盖：

```bash
# 使用指定版本（查看 hub.docker.com/r/rancher/k3s 和 hub.docker.com/r/nvidia/cuda）
K3S_TAG=v1.32.0-k3s1 CUDA_TAG=13.0.0-base-ubuntu24.04 ./build.sh
```

<!-- PDF page 457 -->

CUDA 版本必须与 NVIDIA 驱动兼容。运行 `nvidia-smi` 查看驱动支持的最高 CUDA 版本；你可以使用不高于该版本的任意版本。

图 9.3 展示了所创建的 k3d GPU 集群架构。宿主机运行 Docker Engine，其中的 k3d 网络包含两个节点：运行 Kubernetes 控制平面服务的控制平面节点（server-0），以及运行 vLLM Pod 等应用工作负载的工作节点（agent-0）。两个节点都使用自定义 k3s-cuda 镜像，并通过 `--gpus=all` 透传 GPU。NVIDIA 设备插件以 DaemonSet 运行，将物理 GPU 作为 `nvidia.com/gpu` 资源提供给 Kubernetes。

![图 9.3：k3d GPU 集群架构](assets/original/page-457-image-01.png)

图 9.3：k3d GPU 集群架构

图中标注：Host Machine (Linux) 为 Linux 宿主机；Docker Engine 为 Docker 引擎；k3d Network 为 k3d 网络；Control Plane 为控制平面；Worker Node 为工作节点；Workloads 为工作负载（vLLM 和 SGLang Pod）；Physical GPU Resources 为物理 GPU 资源；Host Access 为宿主机访问入口，包括 `~/.kube/config`、模型目录以及 kubectl、docker。图例分别表示 k3d 节点、GPU 资源和 Kubernetes 工作负载。两个节点的镜像标签均为 `k3s-cuda:v1.35.1-cuda-13.0.0`；`/models` 表示模型挂载路径。

运行三个配置脚本后，检查集群是否正常工作：

```bash
kubectl get nodes
# NAME                         STATUS   ROLES           AGE   VERSION
# k3d-mycluster-gpu-server-0   Ready    control-plane   41s   v1.35.1+k3s1
# k3d-mycluster-gpu-agent-0    Ready    <none>          37s   v1.35.1+k3s1
```

<!-- PDF page 458 -->

然后验证集群能否访问 GPU：

```bash
kubectl describe nodes | grep nvidia.com/gpu
```

![图 9.4：kubectl describe nodes](assets/original/page-458-image-01.png)

图 9.4：kubectl describe nodes

图 9.4 展示了一台配备 8 块 A100 GPU 的节点的示例输出（完整输出见 `code/k3d/kubectl_describe_node.txt`）。在输出中，Capacity 表示检测到的 GPU 总数，Allocatable 表示可供 Pod 调度使用的 GPU 数量，而 Allocated 以 requests/limits 的形式显示当前用量（零表示还没有 Pod 使用 GPU）。由于 k3d 会将宿主机的所有 GPU 传入每个容器，因此每个节点报告的 GPU 数量都相同；对于本地开发，这是预期行为。

有关挂载模型目录、选择特定 GPU 等集群自定义选项，请参阅 `code/k3d/README.md`。

### 在 k3d 上部署 vLLM

GPU 集群运行起来后，现在可以部署 vLLM，提供 LLM 推理服务。`code/k3d/vllm/` 目录包含多个模型可直接使用的 Kubernetes 清单，因此无需从头编写 YAML。

Hugging Face 上的许多热门模型都是“受限访问”（gated）的，也就是说，你必须接受它们的许可条款并通过身份认证才能下载。Llama 模型就属于这一类。如果要部署受限模型，首先使用前面设置的 `HF_TOKEN` 环境变量创建 Kubernetes Secret：

```bash
kubectl create secret generic hf-token-secret --from-literal=token="$HF_TOKEN"
```

现在可以部署模型了。在生产环境中，模型选择既取决于可用 GPU 显存，也取决于延迟、吞吐量和输出质量等业务要求。本次演示使用较小的模型。Phi-tiny-MoE 是一个轻量级选项，很适合在较小的 GPU 上进行测试，

<!-- PDF page 459 -->

而 Llama-3.2-1B 的质量更好，但需要大约 8GB GPU 显存：

```bash
cd code/k3d/vllm
kubectl apply -f llama-3.2-1b.yaml
# 或者，在较小的 GPU 上使用 ./deploy-phi-tiny-moe.sh
```

部署清单处理了原本需要手动配置的细节：请求 GPU 资源，让 Kubernetes 将 Pod 调度到具有可用 GPU 的节点上；为健康探针设置适合模型加载的超时时间；挂载卷以缓存下载的权重；以及通过 Kubernetes Service 提供网络访问。使用以下命令观察部署进度：

```bash
kubectl get pods -l app=vllm -w
# NAME                       READY   STATUS              RESTARTS   AGE
# vllm-llama-32-1b-pod-xxx   0/1     ContainerCreating   0          2m40s
```

Kubernetes 拉取 vLLM 容器镜像时，Pod 最初会显示 ContainerCreating。根据网络速度，这可能需要几分钟。状态变成 Running 后，就可以查看日志：

```bash
kubectl logs -l app=vllm --follow
```

![图 9.5：vLLM Pod 日志](assets/original/page-459-image-01.png)

图 9.5：vLLM Pod 日志

图中 `Started server process` 表示服务器进程已启动，`Waiting for application startup` 表示等待应用启动，`Application startup complete` 表示应用启动完成，`GET /health ... 200 OK` 表示健康检查成功。

图 9.5 展示了模型启动期间的典型日志输出。如果需要从 Hugging Face 获取模型，日志会显示下载进度，随后显示模型加载到 GPU 显存的过程。模型加载通常需要 2–5 分钟，具体取决于模型大小以及权重是否已经缓存在本地。当日志显示“Application startup complete.”时，服务器便已准备好接受请求。

要测试 API，将服务端口转发到本机并发送请求：

<!-- PDF page 460 -->

```bash
kubectl port-forward svc/vllm-llama-32-1b-service 8000:8000 &
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.2-1B-Instruct",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50
  }'
```

![图 9.6：Kubernetes 部署返回的 vLLM 响应](assets/original/page-460-image-01.png)

图 9.6：Kubernetes 部署返回的 vLLM 响应

图中 `content` 的回复意为“你好！今天有什么可以帮你？”；`usage` 中的 `prompt_tokens`、`completion_tokens`、`total_tokens` 分别表示提示 token 数、生成 token 数和总 token 数。

图 9.6 展示了运行在 Kubernetes 中的 vLLM 服务器返回的成功响应。这个 JSON 响应遵循 OpenAI chat completions 格式，包括模型名称、生成内容和 token 用量统计。

查看部署清单（`code/k3d/vllm/llama-3.2-1b.yaml` 和 `code/k3d/vllm/phi-tiny-moe.yaml`），可以发现几种值得理解的配置模式。`--gpu-memory-utilization 0.2` 参数告诉 vLLM 仅预留 20% 的 GPU 显存，远低于约 0.85 的默认值。这一保守设置适合共享 GPU 或多模型集群；如果只运行一个模型并希望获得最大吞吐量，则应使用 0.8–0.9。

健康探针尤其值得注意。Kubernetes 使用存活探针和就绪探针判断 Pod 是否健康，但将 LLM 模型加载到 GPU 显存中需要相当长的时间，较大的模型往往需要数分钟。清单将 `initialDelaySeconds` 设为 120–180 秒，给模型留出加载时间；如果没有这一延迟，Kubernetes 就会陷入不断重启 Pod 的循环。应允许连续失败数次（`failureThreshold` 为 3 或更大），避免将 GC 期间单次缓慢的探测误认为崩溃。

挂载在 `/models` 的卷让下载的模型权重能够跨 Pod 重启持久保存。这一点很重要，因为从 Hugging Face 下载一个 7B 参数模型会消耗相当多的时间和带宽。缓存之后，后续 Pod 重启就可以直接从磁盘加载模型。

`/dev/shm` 中的共享内存很容易被忽略。Docker 的默认共享内存段只有 64MB，而进行张量并行的 vLLM 工作进程会通过它传递 NCCL 和 IPC 缓冲区；空间过小会导致

<!-- PDF page 461 -->

集合通信挂起，而且几乎没有诊断输出。清单会挂载一个更大的卷（使用 `medium: Memory` 的 `emptyDir`，或在容器上设置等效的 `--shm-size`），其大小应适合你的张量并行宽度。

对于单块 GPU 放不下的较大模型，可以将 `--tensor-parallel-size` 设为 GPU 数量，并相应更新资源限制，从而对模型进行分片。`code/k3d/README.md` 文件提供了多 GPU 配置和常见问题排查的详细指南。

### 清理

试验结束后，清理集群以释放资源：

```bash
k3d cluster delete mycluster-gpu
docker rmi k3s-cuda:<your-tag>  # 可选，删除自定义镜像
```

### 多模型与多引擎服务

单个 vLLM 部署成功运行之后，我们可以进一步探索更复杂的服务模式。生产部署很少只为一个模型提供服务：你可能为不同任务使用不同模型（简单查询使用小模型，复杂推理使用大模型），也可能希望对不同模型或推理引擎进行 A/B 测试。

`code/k3d/` 目录提供了两个管理脚本，用于自动完成这些部署模式：

- `manage-cluster-multi-models.sh`：使用单个引擎（vLLM）部署多个模型（Llama-3.2-1B + Phi-tiny-MoE）。
- `manage-cluster-multi-engines.sh`：在多个引擎（vLLM + SGLang）上部署同一个模型（Llama-3.2-1B）。

#### 多模型路由

关键在于，API 网关可以根据 OpenAI 兼容请求体中的 `model` 字段来路由请求。当客户端发送指定了 `"model": "meta-llama/Llama-3.2-1B-Instruct"` 的请求时，网关会查找由哪个 Kubernetes Service 托管该模型，并将请求转发过去。这就形成了一个统一端点，客户端不必知道哪个后端服务器处理哪个模型。

图 9.7 展示了这一架构。客户端应用将请求发送到 API 网关，网关解析 `model` 字段，并将请求转发到适当的 vLLM Service。每个模型都在独立的 Pod 中运行，并有专属的 Kubernetes Service。

<!-- PDF page 462 -->

![图 9.7：多模型路由架构](assets/original/page-462-image-01.png)

图 9.7：多模型路由架构

图中标注：Client、Gateway、Model Server 分别为客户端、网关、模型服务器；Client Applications 为客户端应用；HTTP Request with 'model' field 为带有 `model` 字段的 HTTP 请求。API Gateway (Unified Entry Point) 为 API 网关（统一入口），负责从请求体解析 `model` 字段、路由到适当的 vLLM Service，并将响应返回客户端。两个 vLLM 服务分别运行 Llama-3.2-1B 和 Phi-tiny-MoE，图中列出了各自的 Pod 和服务端口。

现在来部署这一架构。管理脚本会处理所有复杂工作：创建命名空间、部署两个模型，以及设置网关：

```bash
cd code/k3d
./manage-cluster-multi-models.sh start
```

可以用以下命令检查部署状态：

```bash
./manage-cluster-multi-models.sh status
```

`status` 命令显示当前运行的内容。你应该看到两个 vLLM Pod（每个模型一个），以及各自对应的 Service：

<!-- PDF page 463 -->

```text
==========================================
k3d Cluster Status: mycluster-gpu
==========================================
📊 Cluster list:
NAME            SERVERS   AGENTS   LOADBALANCER
mycluster-gpu   1/1       1/1      true
Switched to context "k3d-mycluster-gpu".
📊 Kubernetes nodes:
NAME                         STATUS   ROLES           AGE     VERSION
k3d-mycluster-gpu-agent-0    Ready    <none>          5h32m   v1.35.1+k3s1
k3d-mycluster-gpu-server-0   Ready    control-plane   5h32m   v1.35.1+k3s1
📊 Namespaces:
NAME              STATUS   AGE
multi-models      Active   20m
📊 Pods in namespace multi-models:
NAME                                     READY   STATUS    RESTARTS   AGE
vllm-llama-32-1b-pod-76895c5cfb-vkz7w    1/1     Running   0          20m
vllm-phi-tiny-moe-pod-55b8c8c959-nvxjh   1/1     Running   0          2m33s
📊 Services in namespace multi-models:
NAME                        TYPE        CLUSTER-IP      EXTERNAL-IP   PORT(S)    AGE
vllm-llama-32-1b-service    ClusterIP   10.43.178.154   <none>        8000/TCP   20m
vllm-phi-tiny-moe-service   ClusterIP   10.43.55.228    <none>        8000/TCP   20m
```

此脚本创建 `multi-models` 命名空间，部署两个 vLLM 模型（Llama-3.2-1B 和 Phi-tiny-MoE），并设置 API 网关。

路由配置（`gateway/routing-config.yaml`）将模型名称映射到 Kubernetes Service：

```yaml
routing:
  - model: "meta-llama/Llama-3.2-1B-Instruct"
    service_name: "vllm-llama-32-1b-service.multi-models.svc.cluster.local"
  - model: "microsoft/Phi-tiny-MoE-instruct"
    service_name: "vllm-phi-tiny-moe-service.multi-models.svc.cluster.local"
```

当网关收到带有 `"model": "meta-llama/Llama-3.2-1B-Instruct"` 的请求时，会在此表中查找服务名称——这里是 `vllm-llama-32-1b-service.multi-models.svc.cluster.local`，也就是 `<service>.<namespace>.svc.cluster.local`——然后转发请求，而不向客户端暴露后端布局。

<!-- PDF page 464 -->

现在来测试它。首先设置端口转发，以便从本机访问网关：

```bash
kubectl port-forward svc/vllm-api-gateway 8080:8000 &
```

然后向 Llama 发送请求并获取响应：

```text
$ curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct", 
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-8d9100935563642c","object":"chat.completion","created":...,
"model":"meta-llama/Llama-3.2-1B-Instruct","choices":[{"index":0,"message":{
"role":"assistant","content":"Hello! How can I assist you today?"...
prompt_logprobs":null,"prompt_token_ids":null,"kv_transfer_params":null}
```

现在向 Phi 模型发送请求：端点相同，`model` 字段不同：

```text
$ curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "microsoft/Phi-tiny-MoE-instruct", 
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-a59b963764eb8f41","object":"chat.completion","created":...,
"model":"microsoft/Phi-tiny-MoE-instruct","choices":[{"index":0,"message":
{"role":"assistant","content":" Hello! How can I assist you today?"...
"prompt_logprobs":null,"prompt_token_ids":null,"kv_transfer_params":null}
```

注意，这两个请求都发往 `localhost:8080`，但网关根据 `model` 字段将它们路由到不同的后端。这就是多模型路由的能力：客户端与单一端点交互，而基础设施负责模型的部署位置。

在转向多引擎路由之前，清理此部署以释放 GPU 资源：

```bash
./manage-cluster-multi-models.sh stop
```

此命令停止端口转发进程，并删除 `multi-models` 命名空间内的全部资源。

#### 多引擎路由

再进一步，我们可以在不同推理引擎（vLLM 和 SGLang）上部署同一模型，并根据 `inference_server` 字段路由。这适用于对引擎进行基准测试，或逐步在引擎之间迁移。

<!-- PDF page 465 -->

如图 9.8 所示，网关同时解析 `model` 和 `inference_server` 字段以确定路由。使用多引擎管理脚本：

```bash
cd code/k3d
./manage-cluster-multi-engines.sh start
```

这会创建 `multi-engines` 命名空间，并分别在 vLLM 和 SGLang 上部署 Llama-3.2-1B。

可以运行以下命令检查部署状态：

```text
$ ./manage-cluster-multi-engines.sh status
==========================================
k3d Cluster Status: mycluster-gpu
==========================================
📊 Cluster list:
NAME            SERVERS   AGENTS   LOADBALANCER
mycluster-gpu   1/1       1/1      true
Switched to context "k3d-mycluster-gpu".
📊 Kubernetes nodes:
NAME                         STATUS   ROLES           AGE     VERSION
k3d-mycluster-gpu-agent-0    Ready    <none>          6h16m   v1.35.1+k3s1
k3d-mycluster-gpu-server-0   Ready    control-plane   6h16m   v1.35.1+k3s1
📊 Namespaces:
NAME              STATUS   AGE
multi-engines     Active   21m
multi-models      Active   64m
📊 Pods in namespace multi-engines:
NAME                                      READY   STATUS    RESTARTS   AGE
sglang-llama-32-1b-pod-7dc599696d-67f9r   1/1     Running   0          21m
vllm-llama-32-1b-pod-76895c5cfb-m9bbw     1/1     Running   0          21m
📊 Services in namespace multi-engines:
NAME                         TYPE        CLUSTER-IP      EXTERNAL-IP   PORT(S)    AGE
sglang-llama-32-1b-service   ClusterIP   10.43.249.196   <none>        8000/TCP   21m
vllm-llama-32-1b-service     ClusterIP   10.43.89.85     <none>        8000/TCP   21m
```

<!-- PDF page 466 -->

![图 9.8：多引擎路由架构](assets/original/page-466-image-01.png)

**图 9.8：多引擎路由架构**

图中标注：Client/Client Applications：客户端/客户端应用；Gateway：网关；API Gateway (Unified Entry Point)：API 网关（统一入口）。HTTP 请求携带 `model` 和 `owned_by` 字段；网关解析请求体中的 `model` 字段，解析 `owned_by` 字段以选择引擎，根据两个字段路由到相应服务，再将响应返回客户端。Service：服务；Image：镜像；其余模型名、Pod 名、服务地址和镜像标识保留在原图中。

> 译注：原图在上半部分使用 `owned_by`，正文与下方引擎标注使用 `inference_server`。此处保留原图与原文差异。

路由配置（`code/k3d/gateway/routing-config.yaml`）包含特定于引擎的路由，使客户端能够选择首选的推理引擎：

```yaml
routing:
  - model: "meta-llama/Llama-3.2-1B-Instruct"
    inference_server: "vllm"
    service_name: "vllm-llama-32-1b-service.multi-engines.svc.cluster.local"
  - model: "meta-llama/Llama-3.2-1B-Instruct"
    inference_server: "sglang"
    service_name: "sglang-llama-32-1b-service.multi-engines.svc.cluster.local"
  - model: "meta-llama/Llama-3.2-1B-Instruct"
    inference_server: null    # 默认使用 vLLM
    service_name: "vllm-llama-32-1b-service.multi-engines.svc.cluster.local"
```

<!-- PDF page 467 -->

第三个条目中 `inference_server: null` 充当回退项——未指定引擎的请求默认发送到 vLLM。

设置端口转发并测试两个引擎：

```bash
kubectl port-forward svc/vllm-api-gateway 8080:8000 &
```

首先发送不指定引擎的请求（默认路由到 vLLM）：

```bash
$ curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-9583dfa06c9b9669","object":"chat.completion","created":...,
"model":"meta-llama/Llama-3.2-1B-Instruct","choices":[{"index":0,"message":{
"role":"assistant","content":"Hello! How can I assist you today?"...
"prompt_logprobs":null,"prompt_token_ids":null,"kv_transfer_params":null}
```

现在通过添加 `inference_server` 字段，显式路由到 SGLang：

```bash
$ curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct",
       "inference_server": "sglang",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"e02f545aca204f...3b20","object":"chat.completion","created":...,
"model":"meta-llama/Llama-3.2-1B-Instruct","choices":[{"index":0,"message":{
"role":"assistant","content":"Hello! How can I assist you today?"...
"usage":{"prompt_tokens":37,"total_tokens":47,"completion_tokens":10...}
```

网关还会聚合 `/v1/models` 端点，返回所有后端可用模型的合并列表。在生产部署中，你还需要添加身份验证（API 密钥或 OAuth 令牌）、速率限制（每个客户端的请求配额）和可观测性（请求日志、延迟指标、错误跟踪）。`code/k3d/gateway/api-gateway.py` 包含这些关注点的中间件示例。

## 使用 llm-d 进行 Kubernetes 部署

上一节中，我们构建了一个本地 k3d 集群来试验 vLLM 部署。尽管这种方法很灵活，并能让我们深入理解底层组件，

<!-- PDF page 468 -->

但大规模生产部署通常会受益于标准化解决方案，因为这类方案能够处理分布式推理的运维复杂性。

目前有多个 Kubernetes 原生的 LLM 服务框架。KServe[1] 提供企业级模型服务，支持流量治理（金丝雀发布、A/B 测试）和多模型托管，但需要 Istio 或 Knative 作为依赖。KubeAI[2] 提供轻量级 operator，支持从零扩展（scale-from-zero）和感知前缀的负载均衡，不需要外部依赖，非常适合更简单的部署。vLLM production-stack[3] 是官方 vLLM 部署方案，集成 LMCache 以便在实例之间共享 KV cache。

本章重点介绍 llm-d[4]，因为它提供了一个“开箱即用”的部署框架，将经过充分测试的组件（vLLM、Envoy、NIXL）组装成一个协调的系统，提供只需极少配置的生产级 Helm chart，并支持预填充/解码分离以及通过 InfiniBand RDMA 进行高速数据传输等高级功能。应根据具体需求选择框架：KServe 适用于企业流量治理，KubeAI 适用于轻量且零外部依赖的部署，vLLM production-stack 适用于需要官方 vLLM 支持和 KV cache 共享的场景，而 llm-d 适用于需要分离式推理或高速互连的部署。表 9.2 给出了手动 k3d 方案与 llm-d 的详细比较。

### 什么是 llm-d？

可以把 llm-d 看作一个“开箱即用”的部署框架，它将一流的开源组件组装成一个协调系统。llm-d 的核心使用 vLLM[5] 作为模型服务器，也就是我们在 k3d 部分手动部署的同一个引擎。但 llm-d 在其上增加了多个智能层：Inference Gateway（IGW）[6] 充当智能请求调度器，Envoy Proxy[7] 负责负载均衡和路由，而 NIXL[8] 则通过 InfiniBand RDMA 或 TPU ICI 等高速互连实现高速数据传输。Kubernetes 编排全部组件，确保它们平滑扩展并能够恢复。

### 关键功能

**智能推理调度。** llm-d 最有价值的能力之一是智能请求路由。传统负载均衡器按轮询或连接数等简单指标分发请求。但 LLM 推理具有独特特征：包含 10,000 个 token 的提示请求与包含 100 个 token 的请求，其行为完全不同。llm-d 的 IGW 能够理解这一点。它可以预测请求延迟并据此路由，确保长请求不会阻塞短请求。它还实现感知前缀缓存的路由：如果某个 vLLM 实例已经拥有特定系统提示的 KV cache，后续具有相同前缀的请求就会路由到该实例，从而大幅降低首 token 时间。对于企业部署，感知 SLA 的调度可确保高级客户优先获得

<!-- PDF page 469 -->

计算资源，而感知负载的均衡则根据各实例当前容量（而不仅仅是连接数）分配工作。

**预填充/解码分离。** llm-d 最具创新性的功能或许是支持分离式推理。在传统 LLM 服务中，一块 GPU 同时处理预填充阶段（处理输入提示）和解码阶段（逐个生成输出 token）。这两个阶段的计算特征差异很大：预填充受计算限制且可并行，解码受内存带宽限制且是顺序的。将它们分离到不同的服务器池后，llm-d 可以分别优化。预填充服务器可以使用更大的批次和更高的 GPU 利用率，而解码服务器可以调优以获得低延迟。挑战在于需要在两者之间传输 KV cache——这正是 NIXL 发挥作用的地方，它使用 RDMA 在毫秒级时间内移动数 GB 的 cache 数据。sidecar 容器负责协调这些传输，确保解码服务器在准确需要时收到 KV cache。

**分离式前缀缓存。** llm-d 基于 vLLM 的 KVConnector 抽象实现了复杂的缓存层次结构。独立缓存（有时称为 N/S，即 North/South）将 KV cache 卸载到本地内存和 NVMe 存储，使单个实例能够服务比其 GPU 内存通常允许的更多并发请求。共享缓存（E/W，即 East/West）支持实例之间传输 KV cache：如果一台服务器已经计算了公共系统提示的 cache，其他服务器可以获取它而无需重新计算。对于要求最高的部署，全局索引提供缓存前缀的集群级视图，从而实现最佳路由决策，但会带来额外的协调开销。

**变体自动扩缩容。** 传统 Kubernetes 自动扩缩容（HPA）根据 CPU 或内存利用率扩缩容，但 LLM 工作负载需要更智能的扩缩容。llm-d 的变体自动扩缩容器测量每个模型服务器实例的实际容量，即在当前内存压力下每秒能够生成多少 token。随后它分析近期流量模式：请求大小的组合、服务质量要求以及到达率。根据分析结果，它计算预填充服务器、解码服务器以及为延迟不敏感的批处理请求预留的实例的最佳组合。这使效率真正达到 SLO 级别：在延迟恶化之前扩容，而不是恶化之后才扩容。

**硬件支持。** llm-d 的优势之一是广泛的硬件兼容性。该项目直接测试并验证了在 NVIDIA GPU（A100、L4 及更新型号）、AMD GPU（MI250 及更新型号）、Google TPU（v5e 及更新型号）以及 Intel Data Center GPU Max 系列（Ponte Vecchio）上的部署。在组织希望避免厂商锁定并在不同云提供商之间优化成本的情况下，多厂商支持日益重要。

<!-- PDF page 470 -->

### 部署架构

介绍了 llm-d 的关键功能——智能调度、预填充/解码分离、分布式缓存和变体自动扩缩容——之后，让我们看看这些组件如何组合成生产部署。

图 9.9 展示了完整架构。为理解其工作方式，我们跟踪一个请求在系统中的路径。

每个生产 API 都需要一个前门，用于处理互联网流量的复杂现实：TLS 加密、身份验证、速率限制，以及对行为异常客户端的优雅处理。在 llm-d 中，这一角色由 Envoy Proxy[7] 承担。Envoy 是云原生部署中广泛使用的高性能边缘代理。你可能已经在基础设施中使用 Envoy（它为 Istio[9] 服务网格和许多 API 网关提供支持）；llm-d 只是在所有推理请求的入口处使用它。

![图 9.9：Kubernetes 上的 llm-d 部署架构](assets/original/page-470-image-01.png)

**图 9.9：Kubernetes 上的 llm-d 部署架构**

图中标注：Kubernetes Cluster：Kubernetes 集群；Entry Point：入口；Scheduler：调度器；Model Servers：模型服务器；Storage：存储；Requests：请求；Inference Gateway (IGW Scheduler)：推理网关（IGW 调度器）；Prefill Server/Prompt Processing：预填充服务器/提示处理；Decode Server/Token Generation：解码服务器/token 生成；KV Cache Storage：KV cache 存储。

请求从 Envoy 流向 Inference Gateway（IGW）[6]，即 llm-d 的“大脑”。Envoy 处理通用 HTTP 事务，而 IGW 理解 LLM 推理。它会检查每个请求的特征：提示有多长？请求的是哪个模型？是否有任何

<!-- PDF page 471 -->

后端已经缓存了相关前缀？基于这些分析，IGW 将请求路由到最佳模型服务器。这与按轮询或连接数分发请求的传统负载均衡器有本质区别——IGW 根据每个请求的实际计算成本做出路由决策。

IGW 后方是执行推理的模型服务器。在标准模式下，每台服务器处理完整的推理流水线。但 llm-d 也支持分离式模式，此时服务器各司其职：预填充服务器处理输入提示（计算密集且可并行），解码服务器生成输出 token（受内存带宽限制且对延迟敏感）。预填充服务器完成提示处理后，NIXL[8] sidecar 使用 RDMA[10] 将 KV cache 传输给指定的解码服务器；即使 cache 很大，也通常能在数毫秒内完成。这样的分离使每类服务器都可以独立优化——预填充服务器可以积极批处理以获得吞吐量，而解码服务器则调优到最低延迟。

对于服务大量共享前缀请求的部署（例如公共系统提示和少样本示例），llm-d 可以选择将 KV cache 存储在共享 NVMe[11] 存储上。这实现了集群范围的前缀缓存：当一台服务器计算出热门前缀的 cache 后，其他服务器可以获取它，而无需重新计算，从而显著减少整个服务器群中的重复工作。

### 开始使用 llm-d

部署 llm-d 需要运行 Kubernetes 1.29 或更高版本的生产级集群。与本地 k3d 实验不同，llm-d 面向具备强大硬件的环境：你需要能够运行大模型的加速器（对于 70B 及以上参数的模型，可考虑 A100 或更新型号），并且最好在节点内使用 NVLink、节点之间使用 InfiniBand 或 RoCE RDMA 等高速互连。对于 Google Cloud 部署，TPU ICI 和 DCN 提供类似的高带宽连接。

安装过程使用 Kubernetes 的包管理器 Helm。添加 llm-d 仓库后，只需一个 `helm install` 命令就能部署整个栈——vLLM 模型服务器、Inference Gateway、Envoy proxy 以及所有支持基础设施。Helm 的优点在于，复杂配置可以变成简单的键值对：启用 Inference Gateway，指定要服务的模型，为多 GPU 推理设置 tensor parallelism。

配置通过 `values.yaml` 文件完成，该文件几乎像规格说明一样易读。你可以声明所需内容——两个启用感知缓存路由的 IGW 副本；在四块 GPU 上以 90% 内存利用率服务 Llama 3.1 70B；具有各自副本数和 GPU 分配的独立预填充与解码服务器池——然后 Helm 将其转换为实现这些目标所需的数十个 Kubernetes 资源。自动扩缩容部分尤其优雅：不再依据对 GPU

<!-- PDF page 472 -->

工作负载意义不大的 CPU 利用率进行扩缩容，而是指定目标每秒查询数（QPS），由 llm-d 的变体自动扩缩容器处理其余工作。

随附的代码目录（`code/llmd/`）包含完整且经过测试的部署配置。`llm-d-multi-engine/` 子目录演示使用 vLLM 和 SGLang 后端部署同一模型（Qwen2.5-0.5B-Instruct），展示 llm-d 与引擎无关的路由。`llm-d-multi-model/` 子目录展示使用不同 Llama 变体的多模型部署。每个目录都包含部署脚本、Helm values 文件和故障排除指南——复制这些设置到你自己的环境所需的一切内容。

### Well-Lit 路径

llm-d 项目使用“well-lit paths”一词来描述经过充分测试和基准测试的部署模式。这些路径不是让用户通过反复试错来摸索最佳配置，而是为常见场景准备的经过实战检验的方案。

**智能推理调度**是大多数部署的起点。将 vLLM 置于 Inference Gateway 后面后，你立即可以获得比轮询更智能的负载均衡。IGW 根据提示长度预测请求延迟并据此路由，防止长请求阻塞短请求。它还会跟踪哪些 vLLM 实例缓存了哪些前缀，把重复请求路由到能够更快服务的实例。对于刚开始生产 LLM 之旅的团队，这条路径在简单性与性能提升之间提供了最佳平衡。

**预填充/解码分离**在服务包含长提示的大模型时尤其有价值。考虑一个处理 10,000 token 文档的 70B 参数模型：预填充阶段（计算所有输入 token 的注意力）计算密集且可并行；解码阶段（逐个生成输出 token）受内存带宽限制且是顺序的。将两者分到不同服务器池后，可以分别优化。预填充服务器可积极批处理以提高吞吐量；解码服务器可调优到最低延迟。结果是首 token 时间（TTFT）降低，每个输出 token 的时间（TPOT）更加可预测。需要注意的是，KV cache 必须在服务器之间传输，这要求高速互连——这条路径在 InfiniBand 或 NVLink 上表现突出，但在较慢网络上可能不值得引入其复杂性。

**大规模专家并行（Wide Expert-Parallelism）**面向 Mixtral 或 DeepSeek 等 Mixture-of-Experts（MoE）模型。这些模型对每个 token 只激活一部分参数，因此推理效率高，但部署具有挑战性。专家并行将不同专家分布到不同 GPU，而数据并行同时处理多个请求。llm-d 协调这一复杂过程，将 token 路由到正确专家，同时最大化

<!-- PDF page 473 -->

加速器利用率。对于大规模部署 MoE 模型的组织，这条路径可以显著降低延迟并提高吞吐量。

### 监控与可观测性

生产 LLM 服务要求能够了解系统行为。llm-d 集成标准 Kubernetes 监控栈：使用 Prometheus 收集指标，使用 Grafana 进行可视化。除了 CPU 和内存等通用指标外，llm-d 还暴露 LLM 特有的遥测数据：请求延迟分布、每秒 token 吞吐量、整个服务器群的 GPU 利用率，尤其是 KV cache 命中率。最后一个指标尤其有说明性：命中率高表示感知前缀的路由工作有效；命中率低则表明可能需要缓存预热策略或调整路由策略。

### 选择你的路径

对于刚接触生产 LLM 服务的团队，智能推理调度路径提供了最平缓的学习曲线，并能立即带来收益。只需对基础 vLLM 设置进行极少配置更改，就能通过更智能的路由获得有意义的延迟和吞吐量改善。

随着部署成熟并遇到特定瓶颈，其他路径会变得相关。如果用户抱怨长文档的首 token 时间过慢，预填充/解码分离可能有所帮助——但前提是你拥有足够的网络带宽来高效传输 KV cache。如果部署 MoE 模型时 GPU 利用率不理想，专家并行可能就是答案。

关键是监控指标，让指标指导演进。观察 KV cache 命中率以评估路由效果。分别跟踪 TTFT 和 TPOT，以了解延迟来源。监控 GPU 利用率，找出未充分利用的容量。并根据实际流量模式调优自动扩缩容参数，而不是根据理论估计：将最小副本数设得足够高，以在没有冷启动的情况下处理基线负载；将最大副本数设为能够容纳峰值；并根据观察到的每实例容量设置目标 QPS。

### 多模型服务

正如我们使用 k3d 部署多个模型一样，llm-d 也支持带生产级基础设施的多模型服务。`code/llmd/llm-d-multi-model/` 目录包含在 vLLM 上服务 Llama-3.2-1B 和 Qwen2.5-0.5B 的部署配置。

图 9.10 展示了 llm-d 的多模型架构。每个模型都有自己的 ModelService，InferencePool 会根据 `model` 字段自动发现并路由请求，无需手动映射服务。这是它与 k3d 设置的关键差异：无需手动配置路由规则，llm-d 会发现 ModelService 实例并自动构建路由表。

<!-- PDF page 474 -->

![图 9.10：llm-d 多模型服务架构](assets/original/page-474-image-01.png)

**图 9.10：llm-d 多模型服务架构**

图中标注：Client/Client Applications：客户端/客户端应用；Gateway：网关；Pool：池；Service：服务；HTTP Request with 'model' field：携带 `model` 字段的 HTTP 请求。Inference Gateway 的职责为感知前缀缓存的负载均衡、智能请求调度以及将流量路由到 InferencePool；InferencePool (Routing Layer) 即推理池（路由层），将请求路由到合适的 ModelService，按模型分发请求，并进行健康检查与负载均衡。两个 ModelService 各有两个 vLLM Pod，均提供智能负载均衡与感知前缀缓存的路由。

`llm-d-multi-model/` 目录提供一个管理脚本来处理全部复杂性。使用以下命令部署两个模型：

```bash
cd code/llmd/llm-d-multi-model
./manage-cluster-multi-models.sh start
```

该脚本将 vLLM 固定为 v0.14.1，以匹配 llm-d v0.5.0——由于 llm-d 针对自己的镜像矩阵进行测试，这通常比独立的 `code/basic/` 栈（上文安装命令中的 0.15.1）落后一两个版本。它还需要自定义的 k3s-cuda 镜像（默认 k3s 缺少 NVIDIA container toolkit 支持）。请针对你的 CUDA 版本构建镜像——运行 `nvidia-smi`，然后运行 `cd code/k3d && ./build.sh`。vLLM 和 llm-d 迭代很快；请根据需要更新部署文件中的镜像标签（参见 README）。使用 `./manage-cluster-multi-models.sh status` 检查集群状态。

> 译注：原页将 `cdcode/k3d&&./build.sh.vLLMandllm-dmovequickly;` 连排在一起。这里依据句意分隔命令与后续说明，并补出命令空格；未改变命令操作或版本。

<!-- PDF page 475 -->

该脚本创建集群、安装 NVIDIA device plugin、设置 llm-d 并部署两个模型。检查部署状态：

```text
$ kubectl get pods
NAME                                    READY   STATUS    AGE
vllm-llama-32-1b                        1/1     Running   5m
vllm-qwen2-5-0-5b                       1/1     Running   3m
```

每个模型都通过 Helm values 文件（`llama-3.2-1b-values.yaml`、`qwen2.5-0.5b-values.yaml`）进行配置，其中指定模型工件位置、GPU 要求和副本数。关键配置是 `modelArtifacts` 部分，它告诉 llm-d 从哪里获取模型：

```yaml
modelArtifacts:
  uri: "hf://meta-llama/Llama-3.2-1B-Instruct"
  name: "meta-llama/Llama-3.2-1B-Instruct"
```

通过向每个服务进行端口转发来测试部署：

```bash
kubectl port-forward svc/vllm-llama-32-1b 8001:8000 &
kubectl port-forward svc/vllm-qwen2-5-0-5b 8002:8000 &

# 请求 Llama 模型
$ curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-...","object":"chat.completion","created":...,
"model":"meta-llama/Llama-3.2-1B-Instruct","choices":[{"index":0,
"message":{"role":"assistant","content":"Hello! How can I help you today?"}...

# 请求 Qwen 模型
$ curl http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-...","object":"chat.completion","created":...,
"model":"Qwen/Qwen2.5-0.5B-Instruct","choices":[{"index":0,
"message":{"role":"assistant","content":"Hello! How can I assist you?"}...
```

<!-- PDF page 476 -->

上面的示例使用最简单的设置——不经过 Inference Gateway，直接访问服务。这需要为每个模型分别进行端口转发，类似于访问原始 vLLM pod。对于生产部署，llm-d 提供 Inference Gateway，可根据请求体中的 `model` 字段将请求路由到正确的模型。添加网关：

```bash
./manage-cluster-multi-models.sh start --with-gateway
```

这会部署 Gateway API CRD 和基于 Envoy 的网关，根据请求体中的 `model` 字段路由请求。现在可以通过单一端点访问两个模型：

```bash
$ kubectl port-forward svc/llm-gateway 8000:8000 &
Forwarding from 127.0.0.1:8000 -> 8000

# 请求 Llama 模型
$ curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-...","model":"meta-llama/Llama-3.2-1B-Instruct",
"choices":[{"message":{"role":"assistant",
"content":"Hello! How can I assist you today?"}...

# 请求 Qwen 模型（相同端口，不同模型）
$ curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct",
       "messages": [{"role": "user", "content": "Hello!"}]}'
{"id":"chatcmpl-...","model":"Qwen/Qwen2.5-0.5B-Instruct",
"choices":[{"message":{"role":"assistant",
"content":"Hello! How can I assist you today?"}...
```

网关从请求体中提取模型名称，并将其路由到相应的 vLLM 服务。完整的部署和测试示例日志位于 `code/llmd/llm-d-multi-model/example.log`。

与我们手动构建自定义 API 网关的 k3d 设置不同，llm-d 的 Inference Gateway 使用 Kubernetes Gateway API Inference Extension 自动处理路由。它还增加了智能能力：跟踪各实例之间的前缀缓存状态，并将重复请求路由到能够更快提供服务的服务器。

<!-- PDF page 477 -->

### 比较 k3d 与 llm-d 方案

表 9.2 总结了我们手动搭建的 k3d 环境与 llm-d 生产技术栈的主要差异。最显著的差异在路由和负载均衡方面：k3d 环境使用自定义 API 网关，通过基本轮询方式分发请求；llm-d 的 Inference Gateway 则是 Kubernetes 原生组件，能够感知前缀缓存，将请求路由到已有相关 KV cache 条目的 Pod，从而减少重复计算。对于多模型部署，k3d 需要在网关配置中手动映射服务，而 llm-d 会自动发现 ModelService 实例并构建路由表。监控方面也类似：k3d 需要手动配置 Prometheus/Grafana，llm-d 则开箱即用地提供预配置仪表盘。

| 功能 | k3d（手动） | llm-d（生产） |
| --- | --- | --- |
| 安装配置 | 手动编写 YAML 文件 | Helm chart（自动化） |
| 路由 | 自定义 API Gateway | Inference Gateway（K8s 原生） |
| 负载均衡 | 基本轮询 | 智能分配（感知前缀缓存） |
| 监控 | 手动配置 | 内置 Prometheus/Grafana |
| 扩缩容 | 手动管理 Pod | 可接入 HPA，支持自动扩缩容 |
| 多模型 | 手动服务映射 | 自动发现 |
| 生产功能 | 有限 | 完整生产技术栈 |

**表 9.2：k3d 与 llm-d 部署方案比较。**

> **注意**：llm-d 遵循“vLLM-first”的设计理念。Inference Gateway 的智能功能——前缀缓存感知路由、基于 NIXL 的 KV cache 传输以及推理调度器——与 vLLM 内部机制紧密集成。SGLang 支持正在积极开发中（由 GitHub issue #403[12] 跟踪），但在本书写作时，llm-d 的原生路由尚不支持选择引擎。对于希望进行多引擎部署的读者，`code/llmd/llm-d-multi-engine/` 目录提供了使用自定义 API 网关层的变通方案，详情参见其中的 README。

<!-- PDF page 478 -->

前面探讨的 k3d 方案对学习和本地开发很有价值：由于各组件是自己搭建的，你能够确切理解每个组件的作用。但对于承载真实流量的生产部署，llm-d 经过实战检验的配置和智能路由提供了更稳健的基础。从前者迁移到后者并不复杂：概念相同，变化的只是实现细节。

## 小结

在生产环境中提供 LLM 服务，远不止加载权重和接收请求。我们探讨了推理内部机制——tokenization、attention、KV caching——以理解 vLLM 和 SGLang 等框架为什么要为我们处理批处理及内存管理的复杂编排。

我们使用 k3d 从零构建了多模型技术栈，在实践中了解了服务、路由和 API 网关。随后将其与 llm-d 对比：在 llm-d 中，同样的概念——InferencePool、模型感知路由、健康检查——被封装为可用于生产的 Helm chart，并支持自动模型发现。

生产系统不仅要求正确性，还需要用于调试的可观测性、用于安全发布的金丝雀部署，以及通过自动扩缩容实现的成本优化。从笔记本电脑上的系统到处理数百万请求的系统，这一跨越很大，但遵循的模式始终一致：理解工作负载、测量一切，并尽可能自动化。

服务基础设施就绪之后，一个自然的问题是：它的性能究竟如何？下一章将直接回答这一问题，使用 genai-bench 和 PyTorch profiler 等工具，对吞吐量、延迟和扩展效率进行基准测试。

## 代码摘要

- `fastapi.responses.StreamingResponse`：通过 SSE 向客户端流式发送生成的 token。
- `fastapi.FastAPI`：为推理网关和模型运行服务提供 HTTP 层。
- `uvicorn`：用于启动网关、模型运行服务及 tokenizer 服务的 ASGI server。
- `httpx.AsyncClient`：将 API 网关请求异步转发给模型运行服务。
- `pydantic.BaseModel`：为推理 API 提供经过验证的请求和响应 schema。
- `transformers.AutoTokenizer`：为计费、验证和自定义后端执行独立 tokenization。
- `prometheus_client`：提供 TTFT、延迟百分位数和吞吐量指标。
- `opentelemetry.trace`：在各服务组件间创建分布式追踪 span。
- `kubectl`：在 Kubernetes 上部署、检查和调试 vLLM 与 SGLang 工作负载。

<!-- PDF page 479 -->

## 有用链接

### LLM 服务框架

- vLLM GitHub：<https://github.com/vllm-project/vllm>
- vLLM Production Stack：<https://github.com/vllm-project/production-stack>
- SGLang GitHub：<https://github.com/sgl-project/sglang>

### Kubernetes 与 llm-d

- llm-d GitHub：<https://github.com/llm-d/llm-d>
- llm-d 文档：<https://www.llm-d.ai/>
- Inference Gateway：<https://github.com/kserve/inference-gateway>
- k3d（Docker 中的 k3s）：<https://k3d.io/>
- NVIDIA Device Plugin for Kubernetes：<https://github.com/NVIDIA/k8s-device-plugin>

### 可观测性与监控

- OpenTelemetry：<https://opentelemetry.io/>
- Prometheus：<https://prometheus.io/>
- Grafana：<https://grafana.com/>

### API 网关与路由

- Envoy Proxy：<https://www.envoyproxy.io/>
- FastAPI：<https://fastapi.tiangolo.com/>
- Kubernetes Gateway API：<https://gateway-api.sigs.k8s.io/>

### 教程与指南

- vLLM Kubernetes Deployment：<https://docs.vllm.ai/en/stable/deployment/k8s/>
- NVIDIA Container Toolkit：<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/>

## 参考资料

1. KServe：<https://kserve.github.io/website/>
2. KubeAI：<https://www.kubeai.org/>

<!-- PDF page 480 -->

3. vLLM production-stack：<https://docs.vllm.ai/en/stable/deployment/integrations/production-stack.html>
4. llm-d 项目：<https://github.com/llm-d/llm-d>
5. vLLM 推理引擎：<https://github.com/vllm-project/vllm>
6. Inference Gateway（IGW）：<https://github.com/kubernetes-sigs/gateway-api-inference-extension>
7. Envoy Proxy：<https://www.envoyproxy.io/>
8. NIXL（NVIDIA Inference Xfer Library）：<https://github.com/ai-dynamo/nixl>
9. Istio service mesh：<https://istio.io/>
10. Remote Direct Memory Access（RDMA，远程直接内存访问）允许计算机之间直接访问内存，无须 CPU 或操作系统参与。
11. Non-Volatile Memory Express（NVMe，非易失性内存快速访问）是一种为 SSD 设计的高速存储接口协议。
12. <https://github.com/llm-d/llm-d/issues/403>

## 练习

### 构建支持模型路由的 API 网关

实现一个 API 网关，根据请求体中的 `model` 字段，将请求路由到不同模型后端。

要求如下：

- 函数签名：

```python
class ModelRouter:
    def __init__(self, model_endpoints: dict[str, str]):
        """使用模型名称到后端 URL 的映射进行初始化。"""
        pass

    async def route_request(self, request: dict) -> dict:
        """根据 model 字段将请求路由到相应后端。"""
        pass
```

- 解析传入请求的 `model` 字段。
- 将请求转发到正确的后端 URL。
- 处理请求模型不可用的情况（返回 404）。

<!-- PDF page 481 -->

- 为后端添加基本健康检查。
- 同时支持 `/v1/chat/completions` 和 `/v1/completions` 端点。

测试你的实现：

```python
import asyncio
import httpx

# 使用模型端点初始化路由器
router = ModelRouter({
    "llama-3.2-1b": "http://localhost:8001",
    "qwen-0.5b": "http://localhost:8002",
})

# 测试路由
request = {
    "model": "llama-3.2-1b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50
}
response = asyncio.run(router.route_request(request))
print(f"Response from {request['model']}: {response}")

# 测试未知模型
unknown_request = {"model": "unknown-model", "messages": []}
try:
    asyncio.run(router.route_request(unknown_request))
except Exception as e:
    print(f"Expected error: {e}")
```

### 实现限流中间件

创建一个限流中间件，为每个客户端执行请求配额限制。

要求如下：

- 类签名如下。该代码跨原 PDF 第 481–482 页，合并为一个连续代码块。

<!-- PDF page 482 -->

```python
class RateLimiter:
    def __init__(self, requests_per_minute: int, burst_size: int = 5):
        """使用指定限额初始化限流器。"""
        pass

    async def check_rate_limit(self, client_id: str) -> bool:
        """允许请求时返回 True，被限流时返回 False。"""
        pass

    def get_remaining_requests(self, client_id: str) -> int:
        """返回客户端剩余的请求数。"""
        pass
```

- 使用 token bucket（令牌桶）算法限流。
- 按客户端跟踪请求（使用 API key 或 IP 标识客户端）。
- 支持突发容量以应对流量尖峰。
- 返回适当的响应头（`X-RateLimit-Remaining`、`X-RateLimit-Reset`）。
- 清理过期客户端条目，防止内存泄漏。

测试你的实现：

```python
import asyncio
import time

limiter = RateLimiter(requests_per_minute=10, burst_size=5)

async def test_rate_limiting():
    client_id = "test-client-123"
    # 应允许突发的一批请求
    for i in range(5):
        allowed = await limiter.check_rate_limit(client_id)
        remaining = limiter.get_remaining_requests(client_id)
        print(f"Request {i+1}: allowed={allowed}, remaining={remaining}")
    # 应开始限流
    for i in range(10):
        allowed = await limiter.check_rate_limit(client_id)
        if not allowed:
            print(f"Rate limited after {i+5} requests")
            break

asyncio.run(test_rate_limiting())
```

<!-- PDF page 483 -->

### 实现带自动回滚的金丝雀部署

创建一个金丝雀部署系统，逐步转移流量，并在出错时自动回滚。

要求如下：

- 类签名：

```python
class CanaryDeployment:
    def __init__(self, stable_endpoint: str, canary_endpoint: str):
        """使用稳定版和金丝雀版本的端点进行初始化。"""
        pass

    def set_canary_percentage(self, percentage: float):
        """设置路由到金丝雀版本的流量百分比（0–100）。"""
        pass

    @property
    def canary_percentage(self) -> float:
        """当前金丝雀流量百分比（0–100）。"""
        pass

    async def route_request(self, request: dict) -> dict:
        """根据百分比将请求路由到稳定版或金丝雀版本。"""
        pass

    def record_result(self, is_canary: bool, success: bool, latency_ms: float):
        """记录请求结果，用于监控。"""
        pass

    def should_rollback(self, error_threshold: float = 0.05) -> bool:
        """金丝雀版本的错误率超过阈值时返回 True。"""
        pass
```

- 根据配置的百分比路由流量。
- 跟踪稳定版和金丝雀版本的成功率、失败率。
- 计算金丝雀版本与稳定版的错误率差异。
- 金丝雀版本错误率超过阈值时触发回滚。
- 支持逐步增加流量（10% → 25% → 50% → 100%）。

<!-- PDF page 484 -->

测试你的实现：

```python
import asyncio
import random

canary = CanaryDeployment(
    stable_endpoint="http://localhost:8001",
    canary_endpoint="http://localhost:8002"
)
# 从 10% 的金丝雀流量开始
canary.set_canary_percentage(10)
# 模拟请求
for i in range(100):
    request = {"model": "test", "messages": []}
    # 模拟响应（金丝雀版本的错误率较高）
    is_canary = random.random() < 0.1
    success = random.random() > (0.1 if is_canary else 0.02)
    latency = random.uniform(50, 200)
    canary.record_result(is_canary, success, latency)
    if canary.should_rollback(error_threshold=0.05):
        print(f"Rollback triggered after {i+1} requests!")
        canary.set_canary_percentage(0)
        break
print(f"Final canary percentage: {canary.canary_percentage}%")
```

> 译注（原书排版）：原 PDF 中 `is_canary` 和 `success` 两行显示在行首，与周围的循环体缩进不一致。此处将这两行缩进到 `for` 循环中，保持示例所表达的逐请求模拟流程；未改变表达式或补充实现。

### 使用 OpenTelemetry 添加分布式追踪

使用 OpenTelemetry 为多服务 LLM 服务系统添加埋点，实现请求的端到端追踪。

要求如下：

- 为请求处理的每个阶段创建 span：
  - `gateway.receive`：网关收到请求。
  - `gateway.route`：作出路由决策。

<!-- PDF page 485 -->

  - `tokenizer.encode`：分词。
  - `model.inference`：模型推理。
  - `tokenizer.decode`：反分词。
  - `gateway.respond`：发送响应。
- 为 span 添加属性：
  - `model.name`：模型名称。
  - `request.tokens`：输入 token 数。
  - `response.tokens`：输出 token 数。
  - `latency.ttft_ms`：首 token 延迟。
  - `latency.total_ms`：总延迟。
- 跨服务边界传播 trace context。
- 将 trace 导出到控制台或 Jaeger。

测试你的实现。下列代码跨原 PDF 第 485–486 页：

<!-- PDF page 486 -->

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

# 配置追踪
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("llm-serving")

async def process_request(request: dict):
    with tracer.start_as_current_span("gateway.receive") as span:
        span.set_attribute("model.name", request.get("model", "unknown"))
        with tracer.start_as_current_span("tokenizer.encode"):
            tokens = tokenize(request["messages"])
            span.set_attribute("request.tokens", len(tokens))
        with tracer.start_as_current_span("model.inference"):
            output = await model.generate(tokens)
        with tracer.start_as_current_span("tokenizer.decode"):
            response = detokenize(output)
            span.set_attribute("response.tokens", len(output))
        return response

# 使用示例请求测试
request = {
    "model": "llama-3.2-1b",
    "messages": [{"role": "user", "content": "What is machine learning?"}]
}
response = asyncio.run(process_request(request))
```

> 译注（原书示例边界）：原书片段依赖外部的 `tokenize`、`detokenize` 和 `model`，且片段本身未导入所使用的 `asyncio`（此前其他练习中有此导入）；并未实现要求中的全部 span、延迟指标及跨服务上下文传播。这里保留原示例，不替读者补全练习。

### 在 k3d 上部署多模型服务

在支持 GPU 的本地 k3d 集群上部署多模型 LLM 服务系统。

要求如下：

1. 创建启用 GPU 透传的 k3d 集群：

```bash
k3d cluster create llm-serving \
  --gpus=all \
  --volume /path/to/models:/models \
  --port "8080:80@loadbalancer"
```

2. 部署两个 vLLM 实例，分别服务不同模型：
   - 模型 1：端口 8001 上的 `Qwen/Qwen2.5-0.5B-Instruct`。
   - 模型 2：端口 8002 上的 `meta-llama/Llama-3.2-1B-Instruct`。
3. 创建一个根据模型名称进行路由的 API 网关 Deployment。
4. 验证部署：

<!-- PDF page 487 -->

```bash
# 列出可用模型
curl http://localhost:8080/v1/models
# 测试模型 1
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "messages": [{"role": "user", "content": "Hello!"}]}'
# 测试模型 2
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-1B-Instruct", "messages": [{"role": "user", "content": "Hello!"}]}'
```

交付物：

- 用于 vLLM 部署的 Kubernetes YAML 文件。
- API 网关的 Deployment 和 Service YAML。
- 用于模型到服务路由的 ConfigMap。
- 用于部署和测试系统的 shell 脚本。

## 预期学习成果

完成这些练习后，你应该能够：

- 构建将请求路由到多个模型后端的 API 网关。
- 实现限流，防止服务过载。
- 部署具备自动回滚能力的金丝雀版本。
- 使用 OpenTelemetry 为分布式系统添加可观测性埋点。
- 在 Kubernetes 上部署和管理 LLM 服务基础设施。
- 设计具有适当监控和容错能力、可用于生产的服务系统。

## 获取本书 PDF 版及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按照页面步骤操作。

![本书资源解锁二维码](assets/original/page-487-image-01.png)

![原书资源解锁按钮：立即解锁（UNLOCK NOW）](assets/original/page-487-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。


<a id="chapter-10"></a>

<!-- PDF page 488 -->

# 第 10 章 分布式基准测试与性能优化

*衡量并优化分布式 AI 系统的性能*

> 如果无法衡量，就无法改进。
>
> ——Peter Drucker，管理顾问、作家

## 分布式系统中的性能差距

你已经搭建好了分布式 AI 系统。DDP 在你的 8 GPU 集群中同步梯度。FSDP 将拥有 700 亿参数的模型分片到多个节点。vLLM 通过连续批处理处理推理请求。[第 9 章](#chapter-09)介绍的生产技术栈会将流量路由到正确的模型实例。一切都能运行——但运行得好吗？

这个问题区分了功能正常的系统与经过优化的系统。训练任务能够完成，并不等于它高效利用了价值 100,000 美元的 GPU。推理端点能够返回响应，也不等于它满足了 P99 延迟为 200 ms 的 SLA。“能运行”和“运行得好”之间的差别，可能意味着浪费数天训练时间、违反服务协议以及支付不必要的云费用。

考虑这样一个场景：你的团队在 8 个节点上的 64 块 GPU 上训练模型。训练完成了，模型在基准测试中表现不错，大家都很高兴。但日志里隐藏着一个令人不安的现象：GPU 利用率徘徊在 45% 左右，从 8 块 GPU 扩展到 64 块时的扩展效率只有 52%。你支付了 64 块 GPU 的费用，实际获得的有效算力却相当于 33 块。在为期两周的运行中（每块 GPU 运行 336 小时），这批设备闲置的 48% 相当于约 31 块 GPU 的运行时间被浪费，

<!-- PDF page 489 -->

按通常每 GPU 小时 4–5 美元的云价格计算，损失大约为 50,000 美元。

本章将教你发现并修复这些隐性低效问题。我们会覆盖完整的基准测试生命周期：对分布式系统真正重要的指标、揭示时间花在何处的性能剖析工具、确保优化不损害模型质量的准确率评估、定位通信瓶颈的网络诊断，以及帮助理解系统极限的扩展分析。学完本章，你将能够系统地识别性能瓶颈、依据数据作出优化决策，并验证分布式系统是否以最佳效率运行。

## 为什么基准测试很重要

对单 GPU 训练循环进行基准测试很直接：测量前向传播、反向传播和优化器步骤的耗时即可。数值可复现，方法简单，结果也能指导行动。然而，分布式系统带来了本质上不同的挑战。

从一块 GPU 扩展到八块，并不是简单地运行八份相同的工作负载。这八块 GPU 必须在每次反向传播后同步梯度，协调内存分配以避免碎片化，并通过带宽和延迟各异的网络通信。每个协调环节都会引入单设备训练中不存在的开销。梯度同步中 10% 的效率损失，在单个训练步骤里可能看似微不足道，但在两周的训练运行中，累计起来就会浪费数天的 GPU 时间。

更棘手的是，分布式系统性能取决于一些简单计时无法揭示的因素。网络拓扑影响 AllReduce 性能；内存碎片影响批大小；数据加载吞吐量影响 GPU 利用率。如果没有考虑这些因素的系统化基准测试，优化就会沦为猜测。

基准测试不充分会带来多种后果：

- **技术选型不理想：**团队用固定长度提示词进行基准测试，评估 vLLM 和 SGLang，vLLM 略胜一筹。然而，在生产环境中，请求长度差异很大，有些提示词只有 50 个 token，有些则有 5,000 个。对于这种工作负载，SGLang 的 radix attention 可提供高出 40% 的吞吐量。基准测试方法未能反映生产环境的实际情况。
- **资源过量配置：**缺少准确的扩展效率测量时，容量规划只能依赖保守估计。团队为了“保险起见”，配置所需硬件两倍的资源，

<!-- PDF page 490 -->

  使基础设施成本翻倍，却没有改善性能。
- **瓶颈未被识别：**某训练任务在 64 块 GPU 上运行了两周。事后分析发现，GPU 平均利用率只有 45%，瓶颈是数据加载而不是计算。花 50 美元升级 SSD，本可节省 10,000 的 GPU 时间浪费成本。
- **生产环境违反 SLA：**某推理服务使用平均 100 个 token 的合成提示词，通过了负载测试。在生产环境中，真实用户查询包含长文档，会触发不同的代码路径。P99 延迟飙升到 500 ms，是承诺 SLA 的 2.5 倍。

本章将建立系统化、可复现的测量实践，以应对这些挑战。我们先介绍对分布式系统重要的指标，再依次讲解性能剖析工具、准确率评估、网络诊断和扩展分析。

## 基准测试基础

在深入具体工具之前，我们先明确适用于所有分布式 AI 基准测试的基础概念，无论测试对象是训练还是推理。

### 理解延迟百分位数

对于任何性能测量，延迟百分位数都比平均值更重要。P50（中位数）代表典型表现，P95 往往是 SLA 的目标，而 P99 则反映影响用户体验的最差情况性能。一个平均延迟为 80 ms、但 P99 为 500 ms 的系统会让用户感到沮丧，那些慢请求同样重要。

> **注意：为什么 P99 比平均值更重要**
>
> 平均延迟可能具有误导性。考虑两个系统：系统 A 的平均延迟为 100 ms，所有请求都在 90–110 ms 之间。系统 B 的平均延迟为 80 ms，但 5% 的请求需要 500 ms。系统 B 的平均延迟更好，用户体验却更差：那 5% 的慢请求会让用户感到沮丧，还可能导致超时。报告平均值时，始终同时报告 P95 和 P99。

### 效率指标

原始性能数值只能说明部分情况。每秒处理 10,000 个样本听起来很出色，直到你发现它需要 64 块 GPU 才能达到这样的吞吐量。效率指标弥补了这一不足。

<!-- PDF page 491 -->

**扩展效率（Scaling Efficiency）**回答一个基本问题：硬件翻倍时，性能也会翻倍吗？如果 8 块 GPU 只提供 6.5 倍而非 8 倍吞吐量，扩展效率就是 81.25%，意味着新增硬件投资的近 20% 消耗在了协调开销上。

**内存效率（Memory Efficiency）**衡量 GPU 内存的利用效果。内存碎片可能使你虽然还有 20 GB“空闲”内存，却无法分配一个 10 GB 张量，因为这些空闲空间分散在不连续的区域中。

**每 token／样本成本（Cost per Token/Sample）**将技术指标转化为业务层面的实际成本。该指标把性能测量与实际基础设施成本结合起来，包括云实例价格、耗电量和冷却需求，从而回答最终重要的问题：完成每单位有效工作需要花多少钱？

### 基准测试方法

严谨的方法才能将有意义的基准测试结果与噪声区分开来。以下三个关键实践同时适用于训练和推理：

**测量前先预热。**CUDA 操作采用延迟编译，首次执行会触发 JIT 编译、内存分配和缓存填充。应运行足够多的预热迭代，直到耗时稳定：标准的 PyTorch eager 模式大约需要 5–10 次；如果使用 `torch.compile` 或 CUDA graphs，前几个步骤需要捕获和编译，则大约需要 20–50 次。仅在预热之后开始计时，并在记录开始时间之前等待 `torch.cuda.synchronize()` 完成。

**测量多次迭代并提供统计数据。**单次测量几乎说明不了什么。性能会因温度过高降频、后台进程、内存碎片和网络拥塞而变化。至少运行 100 次迭代，并报告均值、标准差和百分位数。

**隔离测量对象。**预先加载数据，在开始计时之前调用 `torch.cuda.synchronize()`，并在停止计时之前再次调用。同步能确保所有 GPU 操作都已完成，而不仅仅是进入队列。

完整实现请参见 `code/benchmark_warmup.py`，其中演示了正确的预热、同步和统计结果报告方法。

## 训练基准测试

训练分布式模型涉及一条复杂的流水线：数据加载、前向传播、反向传播、梯度同步和优化器更新。每个组成部分都会影响总训练时间，瓶颈也可能隐藏在其中任何一个环节。有效的训练

<!-- PDF page 492 -->

基准测试需要分别测量每个阶段，以确定优化应集中在哪些地方。

### 关键训练指标

**每秒样本数（Samples per Second）**是训练吞吐量的主要指标，表示所有 GPU 每秒处理的训练样本数。它直接决定训练需要多长时间：如果每秒处理 1,000 个样本，每轮有 100 万个样本，那么每轮大约需要 17 分钟。

**GPU 利用率（GPU Utilization）**衡量 GPU 主动计算而非等待的时间占比。利用率较低（低于 80%）通常意味着其他地方存在瓶颈，例如数据加载过慢、通信阻塞计算，或者 CPU 预处理造成停顿。

**通信开销（Communication Overhead）**量化了分布式训练的隐性成本。每次梯度同步都会占用原本可以用于计算的时间。在优化良好的系统中，通信与反向传播计算重叠，从而隐藏大部分开销。在配置欠佳的系统中，GPU 会闲置，等待 AllReduce 操作完成。

![图 10.1：按阶段和 GPU 数量划分的训练迭代耗时](assets/original/page-492-image-01.png)

*图 10.1：按阶段和 GPU 数量划分的训练迭代耗时。*

图中文字：左图标题为“训练迭代耗时分解”，横轴为“配置”，纵轴为“每次迭代耗时（ms）”；图例依次为“前向传播”“反向传播”“通信”“优化器”“数据加载”。1、4、8、16 块 GPU 的总耗时分别为 155、54、38、33 ms。右图标题为“按类别划分的时间分布”，横轴为“占迭代时间的百分比（%）”，纵轴为“配置”；图例为“计算”“通信”“其他”。1、4、8、16 块 GPU 的计算占比分别为 84%、63%、47%、27%，4、8、16 块 GPU 的通信占比分别为 15%、32%、55%。

上图展示了分布式训练中的常见模式。左图中，随着 GPU 数量增加，迭代绝对耗时从单 GPU 的 155 ms 降至 16 GPU 的 33 ms。但右图揭示了隐藏成本：通信开销从 0%（单块 GPU 无须同步）增至 16 GPU 时的 55%。此时，每次迭代超过一半的时间都花在梯度同步上，而非实际计算。这正是扩展效率下降的原因：你支付了 16 块 GPU 的费用，但通信开销意味着

<!-- PDF page 493 -->

你并没有获得 16 倍吞吐量。理解这种耗时分解是优化的第一步。如果通信占主导，可以考虑梯度压缩、增大批大小以摊薄同步成本，或者让通信与计算重叠。

### PyTorch profiler

PyTorch 内置的 profiler 是理解训练性能的首选工具。它能捕获 CPU 和 CUDA 操作、内存分配，并导出 trace 进行可视化。

**基本用法：**

PyTorch profiler 同时捕获 CPU 和 CUDA 操作，完整呈现时间花在何处。关键是用 `record_function` 标记代码区域，这样就能按阶段识别瓶颈。关键配置选项包括：

- `activities`：指定 CPU 和 CUDA，以捕获主机和设备操作。
- `record_shapes`：记录张量形状，有助于理解内存使用模式。
- `profile_memory`：跟踪内存分配与释放。
- `with_stack`：捕获 Python 调用栈，以开展更深入的调试。

输出表按 CUDA 总耗时对操作排序。注意那些耗时占比异常高的操作，它们就是优化目标。导出的 `trace.json` 可在 `chrome://tracing` 中查看，以开展详细的时间线分析。

**使用调度进行高级性能剖析：**

要分析多次迭代，可以使用自动处理预热的性能剖析调度。调度参数控制整个剖析生命周期：`wait` 跳过冷启动迭代，`warmup` 执行迭代但不记录，`active` 对指定数量的迭代进行剖析，`repeat` 则多次重复这一模式。`tensorboard_trace_handler` 会自动保存 trace，以便使用 TensorBoard 可视化。

基本性能剖析和带调度的性能剖析的完整实现，请参见 `code/pytorch_profiler.py`。

### NVIDIA Nsight Systems

如需更深入的分析，尤其是分析 CUDA 内核和 NCCL 通信，NVIDIA Nsight Systems 能提供 PyTorch profiler 无法比拟的系统级性能剖析能力。

**命令行用法：**

<!-- PDF page 494 -->
<!-- 下列代码跨源 PDF 第 493–494 页，合并以保留完整命令；python train.py 起为第 494 页。 -->

```bash
# 对训练脚本进行性能剖析
nsys profile --trace=cuda,nvtx,osrt \
    --output=training_profile.nsys-rep \
    python train.py
# 生成报告
nsys stats --report gputrace training_profile.nsys-rep
```

Nsight 会捕获 GPU 内核执行时间、内存传输时间（H2D、D2H）、CUDA API 调用、同步点以及 NCCL 通信操作。要诊断内核启动开销、次优内存访问模式等细微性能问题，这种程度的细节至关重要。

> **注意：什么时候使用 Nsight，什么时候使用 PyTorch Profiler**
>
> 先使用 PyTorch Profiler 进行高层分析，它更容易使用，而且与 TensorBoard 集成。当你需要理解 CUDA 内核行为、NCCL 通信模式或系统级交互时，再使用 Nsight Systems。在剖析自定义 CUDA 内核，或调试 PyTorch 视图中未体现的性能问题时，Nsight 也不可或缺。

### 自定义训练基准测试

要系统地对不同配置进行基准测试，自定义基准测试类比临时性的性能剖析提供更多控制能力。该类分别测量数据加载、前向传播、反向传播和优化器步骤等训练阶段，让你能准确定位时间花在何处。

**为什么分别对各阶段计时很重要：**如果反向传播耗时是前向传播的 3 倍，可能存在梯度计算效率低下或内存碎片问题。如果数据加载占主导，就需要更多 DataLoader worker 或更快的存储。没有阶段级耗时分解，优化就是盲目的。

**解读结果：**返回的 `stats` 字典包含每个阶段的 `mean`、`std` 和百分位数。如果 `data_loading` 超过总时间的 10%，就增加 DataLoader worker 数量。如果 `backward` 超过 `forward` 的 2 倍，就检查是否有采用梯度检查点的机会，或者是否存在内存碎片。方差较高（均值与 P99 差距大）表明系统不稳定，应排查温度过高降频或争用资源的进程。

完整的 `TrainingBenchmark` 类实现，请参见 `code/training_benchmark.py`。

<!-- PDF page 495 -->

### 测量扩展效率

扩展效率量化系统利用新增资源的效果。完美的线性扩展（100% 效率）意味着 GPU 翻倍时吞吐量也翻倍，但通信开销使其在实践中无法实现。测量扩展效率有助于判断：增加 GPU 何时具有成本效益，何时又已经进入收益递减阶段。

![图 10.2：扩展效率——理想吞吐量、实际吞吐量及效率百分比](assets/original/page-495-image-01.png)

*图 10.2：扩展效率——理想吞吐量、实际吞吐量及效率百分比。*

图中文字：左图标题为“吞吐量扩展”，横轴为“GPU 数量”，纵轴为“吞吐量（样本／秒）”；图例为“理想值（线性）”“实际值”“通信开销”。右图标题为“不同 GPU 数量下的扩展效率”，横轴为“GPU 数量”，纵轴为“扩展效率（%）”。1、2、4、8、16、32 块 GPU 对应的效率分别为 100%、95%、88%、81%、72%、62%；虚线图例为“优秀（>90%）”“良好（>70%）”“中等（>50%）”。右上角标注为“Amdahl 定律：加速比 = 1 / (S + P/N)”，即：

$$
\text{Speedup} = \frac{1}{S + P/N}
$$

**解读扩展效率：**

- **>90%：**扩展表现优秀，系统优化良好。
- **70–90%：**扩展表现良好，是调优良好的分布式训练的典型水平。
- **50–70%：**扩展表现中等，通信开销明显，应排查网络。
- **<50%：**扩展表现较差，存在重大瓶颈，可能是通信或数据加载。

了解扩展效率有助于容量规划。如果使用 8 块 GPU 时效率为 81%，可以预测 16 块 GPU 将提供约 13 倍吞吐量（而非 16 倍），从而作出有依据的硬件决策。

计算扩展效率并对其进行基准测试的函数，请参见 `code/scaling_efficiency.py`。

### 验证分布式训练的准确率

性能基准测试衡量速度，而准确率基准测试衡量正确性，两者都很重要。分布式训练有一个关键问题：分布式配置是否能产生与单 GPU 训练相同的模型质量？

<!-- PDF page 496 -->

这并非理论上的担忧。梯度同步中的缺陷、不同的有效批大小或数值精度问题，都可能使分布式训练收敛到更差的解。损失曲线可能看起来相似，但下游任务准确率却可能低 8%。如果不系统比较准确率，你根本不会发现。

验证方法很直接：采用相同的超参数，分别在单 GPU 和分布式配置下训练同一个模型，然后比较它们在留出的测试集上的准确率。使用统计显著性检验：准确率下降 0.5%、且 p=0.3，可能只是噪声；但下降 0.5%、且 p=0.001，则说明存在需要调查的真实问题。

比较集中式与分布式训练准确率、并检验统计显著性的函数，请参见 `code/accuracy_benchmark.py`。

### 网络与通信性能剖析

在分布式训练中，网络往往是瓶颈。节点间一条缓慢的链路就可能限制整个系统的性能。要实现高效扩展，理解通信模式并诊断网络问题至关重要。

![图 10.3：Ring AllReduce 模式与多节点带宽层级](assets/original/page-496-image-01.png)

*图 10.3：Ring AllReduce 模式与多节点带宽层级。*

图中文字：左图标题为“Ring AllReduce 通信”，GPU 0–7 构成环；说明为“每块 GPU 向环中的下一块 GPU 发送梯度；完成 AllReduce 需要 N−1 步”。右图标题为“识别通信瓶颈”；节点 0 包含 GPU 0–3，节点 1 包含 GPU 4–7。节点内部标为 NVLink（600 GB/s），节点之间标为 InfiniBand（200 GB/s）和“网络瓶颈”。底部“带宽层级”标注为：NVLink（600 GB/s）≫ InfiniBand（200 GB/s）≫ Ethernet（100 Gbps = 12.5 GB/s）。

带宽层级的影响极大：同一节点上的 GPU 之间，NVLink 提供约 600 GB/s；节点间的 InfiniBand 提供约 200 GB/s；而 Ethernet 仅提供约 12.5 GB/s（100 Gbps）。跨越这些边界的通信模式会付出显著的延迟代价。

<!-- PDF page 497 -->

在深入 NCCL 专项性能剖析之前，先用标准网络工具建立连接基线。`iftop` 显示每条连接的实时流量，`nload` 显示带宽图，`iperf3` 测量节点间的原始 TCP 带宽。如果 `iperf3` 显示 100 Gbps，但训练只达到 20 Gbps 的有效带宽，那么瓶颈在通信模式，而不在网络硬件。

AllReduce 是分布式训练中最主要的通信操作，用于在所有 GPU 之间同步梯度。将 AllReduce 带宽测试与训练分开进行，有助于将网络问题和计算问题隔离开来。小消息的开销较高（受延迟限制），大消息则接近峰值带宽（受带宽限制）。如果大消息带宽明显低于硬件规格，应检查拓扑问题或 NCCL 配置问题。

AllReduce 带宽测试及通信开销分析函数，请参见 `code/network_diagnostics.py`。

### 扩展瓶颈分析

确定扩展效率较差之后，下一步就是识别原因。Amdahl 定律给出了理论极限：即使处理器数量无限，加速比仍受工作负载串行部分的约束。如果串行工作占 10%，即使有无限块 GPU，也只能提供 10 倍加速。

常见的瓶颈模式包括：

- **数据加载未随规模扩展：**DataLoader 跟不上多块 GPU 的处理速度。增加 `num_workers`，或使用更快的存储。
- **通信开销高：**网络是瓶颈。考虑梯度压缩、更大的批大小，或更好的互连。
- **GPU 利用率低：**GPU 正在等待某些事情，通常是数据或同步。

识别问题后，就采用相应的修复方法。DDP 使用梯度分桶，让反向计算与梯度同步重叠：从 25 MB 的桶开始，再依据性能剖析调优。对于数据加载，将 `num_workers` 设为每块 GPU 对应 CPU 核心数的 2–4 倍，并设置 `pin_memory=True`。如果通信开销较高，梯度累积可以通过在多个微批次上累积梯度，降低同步频率。

Amdahl 定律计算、瓶颈分析函数和优化策略实现，请参见 `code/scaling_bottlenecks.py`。

<!-- PDF page 498 -->

> **注意：优化多节点训练集群**
>
> 要提高扩展效率（例如从 52% 提高到 80%），应遵循系统化的诊断流程：（1）剖析通信与计算的耗时；（2）检查数据加载吞吐量；（3）测量 GPU 利用率；（4）测试节点间的网络带宽。常见修复方法对应具体瓶颈：通信瓶颈 → 启用梯度压缩并优化桶大小；数据加载瓶颈 → 增加 `num_workers` 并使用 `pin_memory=True`；计算瓶颈 → 检查使执行串行化的 CPU–GPU 同步点。

## 推理基准测试

推理基准测试面临的挑战与训练不同。请求模式多变，缓存效应很重要，尾延迟要求也很严格。训练任务慢 10% 会令人烦恼；推理端点违反 P99 SLA 则会流失客户。

### 关键推理指标

LLM 推理有一套专门的指标术语，用于描述自回归生成的独有特征。理解这些指标及其关系，是开展有效基准测试的必要条件。

![图 10.4：LLM 推理性能指标概览](assets/original/page-498-image-01.png)

*图 10.4：LLM 推理性能指标概览。*

图中文字：顶部为“推理服务”，底部为“用户”；用户发送“查询（Query）”，服务依次返回 Token 1、Token 2、Token 3、Token 4。“首 token 时间（Time to First Token，TTFT）”标在查询与首个 token 之间；相邻 token 之间标有 ITL（token 间延迟）；从 Token 1 到 Token 4 的底部括线标为“生成时间（Generation time）”。

<!-- 以下为译者标出的原书疑点，不属于原文正文。 -->

> **译注（原书疑点，保留原文）：**第 490 页原文的 10,000 未标币种。第 495 页按 8 GPU 的 81% 效率推算 16 GPU 约 13 倍吞吐量，隐含效率不变的假设，与同页图中 16 GPU 为 72% 的示例不同。图 10.3 原标注“完成 AllReduce 需要 N−1 步”，没有区分环式归约的阶段；图与正文给出的 InfiniBand 200 GB/s 未说明硬件及聚合口径。第 494 页以反向传播耗时超过前向两倍建议检查梯度检查点、第 497 页建议 worker 数量取每 GPU 对应 CPU 核心数的 2–4 倍，均按原文译出；这些表述未经运行验证，不能视作译者新增的优化结论。

<!-- PDF page 499 -->

**每秒 token 数（Tokens per Second，TPS）**衡量生成吞吐量。系统的总 TPS 统计所有并发请求：并发量增加时，总 TPS 会持续上升，直到 GPU 计算能力饱和；随后可能因内存压力而下降。

![图 10.5：展示并发请求吞吐量的 TPS 时间线](assets/original/page-499-image-01.png)

图 10.5：展示并发请求吞吐量的 TPS 时间线。图中标题为“每秒 token 数（TPS）时间线”，`T_start`、`T_end` 表示起止时刻；`Tx`、`Ty` 以及 `L1`、`L2`、…、`Ln-1`、`Ln` 保留原图标识。

**每秒请求数（Requests per Second，RPS）**涵盖请求的完整生命周期，包括排队和路由。与 TPS 不同，该指标反映实际的 API 容量。

**端到端请求延迟（End-to-End Request Latency，`e2e_latency`）**指从提交查询到收到完整响应的总时间，涵盖分词、预填充、全部 token 的生成以及反分词。

![图 10.6：端到端请求延迟流水线](assets/original/page-499-image-02.png)

图 10.6：端到端请求延迟流水线。图中标题为“端到端请求延迟（e2e_latency）”。图中文字：Tokenization＝分词；Initial Prompt Processing (Prefill)＝初始提示词处理（预填充）；decode/generation＝解码／生成；De-Tokenization＝反分词。

**首 token 延迟（Time to First Token，TTFT）**衡量第一个 token 出现前需要等待多久。用户将其感知为“响应时间”。TTFT 包括分词、预填充阶段（处理完整的输入提示词）、第一个 token 的生成以及反分词。

<!-- PDF page 500 -->

![图 10.7：从输入到第一个输出 token 的 TTFT 流水线](assets/original/page-500-image-01.png)

图 10.7：从输入到第一个输出 token 的 TTFT 流水线。图中文字：Time to First Token＝首 token 延迟；Tokenization＝分词；Initial Prompt Processing (Prefill)＝初始提示词处理（预填充）；decode/generation＝解码／生成；De-Tokenization＝反分词；First Output Token＝第一个输出 token。

**token 间延迟（Inter-token Latency，ITL）**也称为**每个输出 token 的耗时（Time per Output Token，TPOT）**，是连续两个 token 之间的平均时间。这决定了用户感知到的流式响应“打字速度”：

![ITL 计算公式原图](assets/original/page-500-image-02.png)

原图公式转写如下，`Total_output_tokens` 表示输出 token 总数：

$$
ITL = \frac{e2e\_latency - TTFT}{Total\_output\_tokens - 1}
$$

![图 10.8：展示输出 token 生成过程的 ITL 流水线](assets/original/page-500-image-03.png)

图 10.8：展示输出 token 生成过程的 ITL 流水线。图中文字：Inter-token Latency＝token 间延迟；Tokenization＝分词；Initial Prompt Processing (Prefill)＝初始提示词处理（预填充）；decode/generation＝解码／生成；De-Tokenization＝反分词；Output Tokens＝输出 token。

这些指标之间的关系决定了你应该优化什么：

```text
e2e_latency = TTFT + (output_tokens - 1) × ITL
```

对于较短的输出（10–20 个 token），TTFT 占主导，因此优化预填充和 KV 缓存初始化最重要。对于较长的输出（数百个 token），ITL 占主导，因此内存带宽和解码效率变得至关重要。对于流式应用，用户把 TTFT 感知为“响应时间”，把 ITL 感知为“打字速度”，所以两者都需要关注。

<!-- PDF page 501 -->

了解延迟的分布对于制定切实可行的 SLA 至关重要。图 10.9 使用直方图和累积分布函数（CDF）展示了典型的延迟分布。CDF 便于直接读取百分位数：曲线到达 50% 时对应 P50，到达 95% 时对应 P95，到达 99% 时对应 P99。

![图 10.9：带百分位标记的延迟分布直方图和 CDF](assets/original/page-501-image-01.png)

图 10.9：带百分位标记的延迟分布直方图和 CDF。左图为“带百分位数的延迟分布”，横轴为延迟（毫秒），纵轴为密度；右图为“累积分布函数（CDF）”，横轴为延迟（毫秒），纵轴为百分位（%）。P50＝12.3 毫秒，P95＝31.0 毫秒，P99＝73.4 毫秒；Mean＝平均值，为 15.0 毫秒；Tail Latency (P99+)＝尾延迟（P99 及以上）。

### 基准测试工具：genai-bench

最简单的推理基准测试方法是在循环中发送相同请求，但这样会遗漏真实流量的复杂性。生产环境用户发送的提示词长度可能从 10 个 token 到 10,000 个 token 不等。负载会从只有单个请求的平静期，波动到数百名用户并发访问的突发高峰。如果基准测试只在固定并发量下测试固定长度的提示词，就很难说明系统在最关键时刻会有什么表现。

genai-bench[1] 通过支持可配置的流量模式来弥补这一不足，这些模式可以模拟生产工作负载。它不会只发送相同请求，而是生成符合实际情况的提示词长度分布。

> **注意：性能基准测试与准确性基准测试**
>
> 本节介绍使用 genai-bench 等工具开展性能基准测试，衡量吞吐量、延迟、扩展性等工程指标。这与衡量模型输出质量的准确性基准测试工具不同，例如用于文本到视觉内容评估的 [GenAI-Bench](https://linzhiqiu.github.io/papers/genai_bench/)。我们将在下一节介绍准确性基准测试。

<!-- PDF page 502 -->

该工具通过流量场景定义请求分布。`D(100,100)` 发送确定性的请求，每个请求恰好包含 100 个输入 token 和 100 个输出 token，适用于受控比较。`D(512,512)` 用于测试较长的上下文。为了进行贴近实际的基准测试，应测试一组场景矩阵：低并发、短上下文用于确立不受批处理效应影响的基线延迟；高并发、短上下文揭示系统批处理请求的能力；任意并发量配合长上下文则会暴露内存压力和 KV 缓存行为。当上下文长度增加时，延迟呈非线性上升，就说明发现了内存带宽瓶颈。

安装很简单：

```bash
pip install genai-bench
```

通过程序运行 genai-bench 的完整示例见 `code/genai_bench_example.py`，其中包括单次基准测试、测试矩阵以及结果分析。

### 自定义推理基准测试

对于 genai-bench 不适用的场景，例如自定义模型、非标准 API 或应用特有指标，构建自定义基准测试可以提供所需的控制能力。关键是衡量对你的使用场景真正重要的内容，同时遵循同样严谨的方法：预热、多次迭代、正确同步以及统计报告。

自定义基准测试对 CI/CD 集成尤其有价值。你可以定义性能门槛，让构建在延迟退化时失败；也可以长期跟踪指标，在性能逐渐劣化影响用户之前发现问题。

### 冷启动与预热后的性能

模型加载后的第一个请求与后续请求的行为差异很大。CUDA 内核必须经过 JIT 编译，内存必须完成分配，缓存也必须填充。对于小模型（1–3B），冷启动延迟通常是预热后解码延迟的 3–5 倍；对于内核编译和缓存填充占主导的中等规模 LLM，这一倍数约为 16；对于需要数分钟才能从磁盘加载的 70B 及以上检查点，这一倍数可能达到 50 或更高。

这对自动扩缩容影响极大。如果冷启动需要 30 秒，而预热后的请求只需 100 毫秒即可完成，那么激进的缩容策略就会形成陷阱：终止空闲实例虽然节省了费用，但当流量恢复时，用户会在新实例预热期间经历 30 秒的延迟。解决办法是同时对冷启动和预热后的性能进行基准测试，再根据这些数据配置自动扩缩容器的最小实例数。保持足够数量的预热实例运行，以便处理基线流量而不触发冷启动。

<!-- PDF page 503 -->

### 推理与多步骤模型

传统基准测试衡量的是单次请求与响应周期，但推理模型——思维链系统、工具增强型 LLM、多步骤智能体——需要另一种方法。一次用户交互可能涉及多次模型调用、外部 API 请求、数据库查询和检索操作。如果仅衡量模型推理时间，就会遗漏大部分情况。

对推理系统进行有效的基准测试，需要将延迟分解为各个组成部分。逐步骤延迟（每个推理步骤的 TTFT 和 ITL）可以识别哪些步骤较慢。端到端会话延迟反映用户感知到的总等待时间。最重要的是，将本地生成时间与外部调用时间分开，可以揭示应该把优化精力放在哪里。

在智能体工作流中，经常会出现一种令人意外的情况：总延迟的 60% 或更多来自外部调用——工具调用、API 请求、数据库查询——而非模型推理。当用户实际上是在等待缓慢的 API 响应时，优化模型的收益很小。基准测试数据可以告诉你，应该优化模型、并行执行工具调用，还是缓存外部结果。

自定义推理基准测试、冷启动测量和推理会话分析的完整实现见 `code/inference_benchmark.py`。

### 验证推理准确性

如果输出是错误的，速度就毫无意义。量化、不同的服务引擎、批处理策略等推理优化，可能以不易察觉的方式降低输出质量；不进行系统评估，就很难发现这些问题。

以量化为例：INT8 量化可能使吞吐量提高到 2 倍，但如果数学问题的准确率下降 15%，这样的权衡就不划算。不同服务引擎由于采样实现或数值精度存在差异，对相同提示词也可能生成不同的输出。其中一个可能是正确的，另一个则可能存在缺陷。如果没有准确性基准测试，这些退化就会在未被察觉的情况下进入生产环境。

标准做法是使用成熟的基准和指标。对于文本生成，BLEU 和 ROUGE 衡量与参考文本之间的 n-gram 重合程度，而 BERTScore 则衡量语义相似度。对于特定任务的评估，可以使用分类准确率、F1 分数、精确匹配（用于问答）或 Pass@k（用于代码生成）。GLUE/SuperGLUE、MMLU、HumanEval 和 HELM 等标准基准，可以对不同模型和配置提供一致的评估。

无论是将量化模型与全精度基线比较，还是比较不同服务引擎的输出，统计显著性都很重要。准确率下降 0.5%、`p=0.3`，很可能只是噪声；同样下降 0.5%，若 `p=0.001`，则表明存在需要关注的真实退化。

<!-- PDF page 504 -->

评估量化影响以及检验统计显著性的函数见 `code/accuracy_benchmark.py`。

> **注意：比较推理引擎**
>
> 在 vLLM、SGLang 和 TensorRT-LLM 等推理引擎之间做选择时，首先定义指标：吞吐量、延迟百分位数（P50/P95/P99）以及内存使用量。根据生产请求模式创建真实的工作负载，使用 genai-bench 运行基准测试以保证一致性，再分析各项权衡。更高的吞吐量往往伴随着更大的内存占用；更低的延迟则可能牺牲批处理效率。“最佳”引擎取决于你的具体约束。

## 小结

本章介绍了对分布式 AI 系统进行系统性基准测试与优化所需的工具和技术。主要要点如下：

1. **方法很重要：**正确预热、多次运行和方差分析，能够区分有意义的基准测试结果与噪声。
2. **针对任务选择合适的工具：**训练使用 PyTorch Profiler 和 Nsight；推理使用 genai-bench；准确性评估使用 GLUE、MMLU 和 HumanEval。
3. **双重基准测试：**必须同时衡量性能（速度、吞吐量）和准确性（质量、正确性）；降低准确性的优化不能算优化。
4. **网络往往是瓶颈：**通信开销会随规模增长。要剖析它、理解它并优化它。
5. **扩展有其极限：**Amdahl 定律给出了理论上限。测量扩展效率，了解当前所处的位置。
6. **可复现性推动进步：**记录一切，对基准测试脚本进行版本控制，并固定随机种子。

你已经获得的技能包括：

- 设计可复现的基准测试实验，正确进行预热和测量。
- 使用 PyTorch Profiler 和 Nsight Systems 剖析训练工作负载。
- 使用 genai-bench 和真实流量模式，对推理系统进行基准测试。
- 使用标准基准评估模型准确性。

<!-- PDF page 505 -->

- 使用通信性能剖析诊断网络瓶颈。
- 计算并解读扩展效率。

有效的基准测试是性能优化的基础。没有准确的测量，优化只能是盲目猜测。本章介绍的技术为你提供了必要的可见性，帮助你针对分布式 AI 系统作出以数据为依据的决策。

本书至此已经介绍了分布式 AI 的现状：用于训练的 DDP 和 FSDP、用于推理的 vLLM 和 SGLang、用于作业调度的 Slurm，以及生产服务栈。但这一领域正在迅速发展。最后一章将探讨新兴趋势与未来方向：MoE 扩展、边缘与云混合架构、先进的并行策略，以及成本优化技术。理解这一领域的发展方向，将帮助你为下一波分布式 AI 创新浪潮做好准备。

## 代码摘要

- `torch.profiler`：用于性能分析的 PyTorch 性能剖析器。
- `torch.utils.benchmark`：PyTorch 基准测试实用工具。
- `nvidia-ml-py`：用于 GPU 监控的 Python 库。
- `psutil`：用于资源监控的系统与进程实用工具。
- `mlperf_logging`：用于标准化基准测试的 MLPerf 日志工具。
- `tensorboard`：用于训练指标可视化的 TensorBoard。
- `wandb`：用于实验跟踪的 Weights & Biases。
- `py-spy`：用于 Python 应用程序的采样性能剖析器。
- `nsys`：用于系统级性能剖析的 NVIDIA Nsight Systems。
- `ncu`：用于内核级性能剖析的 NVIDIA Nsight Compute。

## 实用链接

### 性能基准测试工具

- [genai-bench](https://github.com/sgl-project/genai-bench)
- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)
- [NVIDIA GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html)

<!-- PDF page 506 -->

- [NVIDIA NIM 基准测试](https://docs.nvidia.com/nim/benchmarking/llm/latest/index.html)
- [IBM FMWork](https://github.com/IBM/fmwork)

### 准确性基准测试

- [GLUE 基准](https://gluebenchmark.com/)
- [MMLU 基准](https://github.com/hendrycks/test)
- [HumanEval（代码生成）](https://github.com/openai/human-eval)
- [HELM（全面评估）](https://crfm.stanford.edu/helm/)
- [Hugging Face Evaluate](https://huggingface.co/docs/evaluate/)
- [GenAI-Bench（文本到视觉内容）](https://linzhiqiu.github.io/papers/genai_bench/)
- [NVIDIA NeMo Evaluator](https://github.com/NVIDIA-NeMo/Evaluator)

### 论文与标准

- [MLPerf 推理基准](https://arxiv.org/abs/1911.02549)
- [LLM-Inference-Bench](https://arxiv.org/abs/2411.00136)
- [MLCommons](https://mlcommons.org/)

## 参考文献

1. genai-bench：SGLang 项目的 LLM 推理基准测试工具，支持配置输入／输出长度分布。[项目地址](https://github.com/sgl-project/genai-bench)。

## 练习

### 选择题

**1. 基准测试中预热迭代的主要目的是什么？**

A) 增加基准测试总运行时间。B) 消除 JIT 编译和缓存预热等冷启动效应。C) 降低 GPU 内存使用量。D) 测试错误处理代码路径。

**2. 测量首 token 延迟（TTFT）时，包含哪些阶段？**

A) 仅包含模型前向传播。B) 分词、预填充计算和第一个 token 的生成。C) 包含最后一个 token 在内的全部 token 生成过程。D) 仅包含网络延迟。

**3. 一个分布式训练作业在 8 块 GPU 上的扩展效率为 85%。这意味着什么？**

<!-- PDF page 507 -->

A) 使用了 85% 的 GPU 内存。B) 作业达到了理想线性加速的 85%（6.8 倍，而非 8 倍）。C) 85% 的时间用于计算。D) 丢弃了 15% 的梯度。

**4. 哪个指标最能体现流式 LLM 应用中用户感知到的响应能力？**

A) 每秒 token 数（TPS）。B) 端到端延迟（E2E）。C) 首 token 延迟（TTFT）。D) GPU 利用率。

**5. 在 PyTorch Profiler 输出中，哪些操作代表通信开销？**

A) `aten::matmul` 和 `aten::linear`。B) `nccl:all_reduce` 和 `nccl:all_gather`。C) `aten::relu` 和 `aten::gelu`。D) 只有 `cuda::memcpy`。

**6. Amdahl 定律对扩展效率作出了什么预测？**

A) 增加 GPU 总能实现线性扩展。B) 无论怎样并行化，代码中的串行部分都会限制最大加速比。C) 通信开销会随着 GPU 数量增加而降低。D) 内存使用量随 GPU 数量线性增长。

**7. 对推理吞吐量进行基准测试时，为什么要测试不同的并发水平？**

A) 为了找到最大批大小。B) 为了识别增加请求也无法继续提高吞吐量的饱和点。C) 为了测量冷启动延迟。D) 为了测试模型准确性。

**8. 哪种方法可以在 DDP 训练中，将通信时间与计算时间分开并正确测量？**

A) 测量总训练时间，再除以 GPU 数量。B) 在梯度同步前后使用 `torch.cuda.synchronize()`。C) 统计模型参数数量。D) 仅测量前向传播时间。

**9. token 间延迟（ITL）与每个输出 token 的耗时（TPOT）之间是什么关系？**

A) ITL 测量第一个 token，TPOT 测量后续 token。B) 二者衡量同一件事，即连续两个输出 token 之间的时间。C) ITL 用于训练，TPOT 用于推理。D) TPOT 包括网络延迟，而 ITL 不包括。

**10. 比较分布式训练与单 GPU 训练的模型准确性时，什么现象意味着存在问题？**

A) 损失曲线相同。B) 准确性下降超出预期波动范围，且具有统计显著性。C) 使用更多 GPU 时收敛更快。D) 每块 GPU 的内存使用量更低。

<!-- PDF page 508 -->

**11. 对于生产推理中的 SLA 达标，哪个百分位指标最重要？**

A) P50（中位数）延迟。B) P95 或 P99 延迟。C) 平均延迟。D) 最小延迟。

**12. 扩展效率的正确公式是什么？**

A) `efficiency = throughput_N / throughput_1`

B) `efficiency = (throughput_N × N) / throughput_1`

C) `efficiency = throughput_N / (throughput_1 × N)`

D) `efficiency = N / throughput_N`

**13. 剖析网络通信时，`nvidia-smi topo -m` 显示什么？**

A) GPU 内存使用情况。B) GPU 互连拓扑（NVLink、PCIe 连接）。C) 网络带宽使用情况。D) CUDA 内核执行时间。

**14. 为什么基准测试应多次运行并进行统计分析？**

A) 为了增加总运行时间。B) 为了考虑波动，确保结果可复现且具有统计显著性。C) 为了预热 GPU。D) 为了测试不同的模型配置。

### 简答题

1. 解释为什么在分布式训练中，扩展到更多 GPU 时通信开销通常会增加。
2. 某项基准测试的 P50 延迟为 50 毫秒，P99 延迟为 500 毫秒。这样的分布反映了怎样的系统行为？
3. 描述两种无需改变模型架构即可降低分布式训练通信开销的方法。
4. 为什么同一个量化模型（INT8）即使使用相同权重，在不同推理引擎（vLLM 与 SGLang）上也可能表现出不同的准确性？
5. 训练基准测试中的“每秒样本数”与推理基准测试中的“每秒 token 数”有何区别？

### 参考答案

<!-- 以下答案与指导均为原书内容的翻译，不是新增解答。 -->

1. B：预热可以消除冷启动效应。
2. B：TTFT 包含从分词到生成第一个 token 的过程。
3. B：达到理想线性加速的 85%。
4. C：TTFT 反映初始响应能力。
5. B：NCCL 操作代表通信。
6. B：串行代码限制了最大加速比。

<!-- PDF page 509 -->

7. B：找到吞吐量饱和点。
8. B：使用同步屏障以准确计时。
9. B：二者都衡量连续两个 token 之间的时间。
10. B：具有统计显著性的准确性下降。
11. B：使用 P95/P99 判断是否满足 SLA。
12. C：`efficiency = throughput_N / (throughput_1 × N)`。
13. B：GPU 互连拓扑。
14. B：统计显著性与可复现性。

**简答题作答指导：**

1. GPU 越多，就意味着需要跨更多节点进行更多梯度同步，从而增加 AllReduce 通信量，并且可能经过更慢的互连（PCIe 相对于 NVLink）。
2. 较高的 P99/P50 比值（10 倍）表明存在尾延迟问题：大多数请求很快，但有些请求会遇到明显延迟，原因可能是垃圾回收、资源争用或冷缓存效应。
3. 梯度累积（减少同步点）、梯度压缩（减少数据量）、让通信与计算重叠，以及使用更快的互连。
4. 即使权重相同，量化实现、内核优化和数值精度处理方面的差异，也可能造成细微的准确性差异。
5. 每秒样本数衡量每秒处理的完整训练样本数量；每秒 token 数衡量单个 token 的生成速率，会随序列长度和批处理而变化。

### 预期学习成果

完成这些练习后，你应该能够：

- 理解基准测试的关键概念及其实际影响。
- 正确解读基准测试指标（TTFT、ITL、TPS、扩展效率）。
- 识别分布式系统基准测试中的常见陷阱。
- 分析性能剖析输出，诊断性能瓶颈。
- 将统计思维应用于基准测试结果。


<a id="chapter-11"></a>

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

我们在[第 5 章](#chapter-05)介绍了 MoE 基础（用于训练的专家并行，见图 5.8），并在[第 6 章](#chapter-06)讨论了使用 vLLM 进行 MoE 推理。这里重点关注进一步推动 MoE 能力发展的前沿研究。

研究仍在持续推进 MoE 的能力，超越前几章所介绍的范围：

**LatentMoE[2]** 通过软硬件协同设计，针对不同推理场景优化每 FLOP 对应的准确率。NVIDIA 的 Nemotron-3 模型采用了这一技术，表明恰当的协同设计可以在不牺牲能力的前提下显著提高效率。

**MoSE（Mixture of Slimmable Experts）[3]** 支持可变宽度的专家执行。专家不再具有固定大小，MoSE 可以在推理时动态调整专家宽度，从而实现准确率与计算量之间的连续权衡。这对于延迟要求会发生变化的部署场景尤其有价值。

**Elastic MoE[4]** 可以让激活专家的数量超过训练时的数值。使用 top-2 路由训练的模型，可以在推理时使用 top-4 或 top-6，将专家数增加到训练时的 2–3 倍，同时改善性能。这使训练配置与推理配置得以解耦。

**ReMoE[5]** 用基于 ReLU 的完全可微路由，替代不可微的 TopK+Softmax 路由。这能够更高效地动态分配计算，并简化训练动态。

`code/moe_layer.py` 中的代码提供了对[第 5 章](#chapter-05)概念的扩展实现，包括采用无辅助损失方法的负载均衡路由。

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

最有意思的系统不会将边缘与云视为两个独立的世界，而是设法让两者协作。还记得[第 7 章](#chapter-07)的推测解码吗？我们让一个小型草稿模型提出 token，再由更大的模型验证，从而加快单服务器推理。同样的思路跨越边云边界也能发挥出色作用。

想象一下，手机上运行着一个很小但很快的模型。它生成一串候选 token，比如 “The cat sat on the”，然后将它们发送给强大的云端模型。云端不生成内容，只检查每个 token 是否与它本来会生成的 token 一致。验证的成本很低：云端模型可以在一次前向传播中评估全部五个 token，而逐个生成则需要五次。当草稿大多正确时（对于可预测的文本，这种情况很常见），你就能以接近边缘计算的速度获得云端质量的输出。收益取决于任务：代码或 JSON 等结构化输出往往能达到 3–4 倍的端到端加速，而开放式创意文本由于经常被拒绝，可能只有 1.2–1.5 倍的提升[8]。

![图 11.1：边云推测解码工作流程](assets/original/page-514-image-01.png)

图 11.1：边云推测解码工作流程。

图中文字：Edge Device＝边缘设备；Cloud＝云端；Draft Model (Small, Fast)＝草稿模型（小、快）；Verifier Model (Large, Accurate)＝验证模型（大、准确）；Send draft tokens＝发送草稿 token；Return accepted tokens＝返回接受的 token；Draft Tokens＝草稿 token；Verified Tokens＝已验证 token；Draft＝草稿；Accepted＝接受；Rejected＝拒绝。示例 token 保留为 “The cat sat on the”。

图 11.1 展示了这一配合过程。边缘设备提出 token（黄色圆圈），将其发送到云端，验证器将每一个标为接受（绿色）或拒绝（红色）。在这个例子中，“on” 被拒绝了，也许云端模型更偏好另一个介词，因此边缘端需要从那里重新生成。但五个 token 中有四个顺利通过，节省了大量延迟。

> 译注：原图将被拒绝的 “on” 后面的 “the” 仍标为接受，正文同时说应从拒绝处重新生成。此处保留原图和原文表述，未对示意流程作修改。

智能路由让这种协同更进一步。并不是每个请求都真的需要云端。设计良好的系统会估计每个请求的难度，检查

<!-- PDF page 515 -->

边缘模型的置信程度，再查看网络状况，然后决定：在本地处理，还是发送到云端？“东京现在几点？”之类的简单查询留在设备上。复杂的推理任务交给云端。路由逻辑甚至可以从过去的决策中学习，越来越准确地预测哪些请求能在本地成功处理。

`code/edge_cloud.py` 文件实现了这些模式：`EdgeCloudSpeculativeDecoding` 实现草稿—验证循环，`IntelligentOffloading` 实现基于复杂度的路由，`AdaptiveRouter` 则会随时间不断改进。

## 大规模并行

前面介绍的并行策略——数据并行（[第 3 章](#chapter-03)的 DDP、[第 4 章](#chapter-04)的 FSDP）、张量并行和流水线并行（[第 5 章](#chapter-05)）——仍是基础。但在超过 10 万块 GPU 的规模上，会出现需要新方案解决的新挑战。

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

我们在[第 5 章](#chapter-05)中将环形注意力作为上下文并行的一部分进行了介绍（见图 5.6）。这里从扩展到百万 token 序列的角度重新讨论它。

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

![图 11.2：联邦学习——数据留在客户端](assets/original/page-520-image-01.png)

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

![图 11.3：三种常见的多智能体协调模式](assets/original/page-524-image-01.png)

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

![原书资源解锁二维码](assets/original/page-534-image-01.png)

![立即解锁（UNLOCK NOW）](assets/original/page-534-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

<!-- PDF page 535 -->

<!-- 原 PDF 此页为空白，保留页标以对应原书。 -->


<a id="chapter-12"></a>

<!-- PDF page 536 -->

# 第 12 章 解锁你的专属权益

你购买的本书包含以下专属权益：

![原书专属权益一览](assets/original/page-536-image-01.png)

图中内容译文：

| 权益 | 说明 |
| --- | --- |
| 无 DRM 的 PDF 版本（DRM-Free PDF Version） | 下载本书不受 DRM 限制的 PDF 和 ePub 副本。 |
| Packt Library 的 7 天访问权限（7-Day Packt Library Access） | 在 7 天内不限量访问 8,000 多本图书及视频，无须信用卡。仅适用于首次试用 Packt+ 的用户。 |
| 新一代阅读器访问权限（Next-Gen Reader Access） | 在 Packt Reader 中阅读本书，支持阅读进度同步、深色模式和笔记功能。 |

按照下方指南解锁这些权益。整个过程只需几分钟，而且只需完成一次。

<!-- PDF page 537 -->

## 三个简单步骤，解锁本书免费权益

### 第 1 步

备好购买发票，以便在第 3 步使用。如果发票是纸质的，请用手机扫描，并保存为 PDF、JPG 或 PNG。

有关查找发票的更多帮助，请访问 <https://www.packtpub.com/en-us/unlock?step=1>。

> **注意**：如果你直接从 Packt 购买本书，则无须提供发票。完成第 2 步后，即可立即访问专属内容。

### 第 2 步

扫描二维码，或访问 <https://packtpub.com/unlock>。

![原书权益解锁二维码](assets/original/page-537-image-01.png)

在打开的页面上（桌面端页面类似于图 12.1），按书名搜索本书并选择正确的版本。

<!-- PDF page 538 -->

![图 12.1：桌面端 Packt 权益解锁首页](assets/original/page-538-image-01.png)

**图 12.1：桌面端 Packt 权益解锁首页。**

图中界面文字对照：

| 英文 | 中文 |
| --- | --- |
| Unlock Your Book's Free Benefits | 解锁图书的免费权益 |
| Bought a Packt book from Amazon or one of our channel partners? Unlock your free benefits in 3 easy steps. | 从 Amazon 或我们的渠道合作伙伴购买了 Packt 图书？三个简单步骤即可解锁免费权益。 |
| Find Your Book | 查找你的图书 |
| Sign Up or Sign In | 注册或登录 |
| Upload Purchase Proof | 上传购买凭证 |
| Need Help? | 需要帮助？ |
| Search for your book here | 在此搜索你的图书 |
| Search by title or ISBN | 按书名或 ISBN 搜索 |
| Sign up (Free) or Sign In | 免费注册或登录 |

### 第 3 步

选中本书后，登录 Packt 账号，或免费创建一个账号。然后上传发票（PDF、PNG 或 JPG，最大 10 MB），按照屏幕上的指示完成操作。

### 需要帮助

如果遇到困难需要帮助，请访问 <https://www.packtpub.com/unlock-benefits/help>，查看有关查找发票等事项的详细常见问题解答。下面的二维码也会带你进入帮助页面。

![原书权益解锁帮助二维码](assets/original/page-538-image-02.png)

> **注意**：如果仍然遇到问题，请联系 `customercare@packt.com`。


<a id="appendix"></a>

<!-- PDF page 539 -->

# 附录

## OpenAI 兼容 API 端点

vLLM 和 SGLang 都提供与 OpenAI 兼容的 API。

下表列出了常用端点及其用法：

| 端点 | 方法 | 说明 | 用法 |
| --- | --- | --- | --- |
| `/v1/models` | GET | 列出可用模型 | `curl http://localhost:8000/v1/models` |
| `/v1/completions` | POST | 为基础模型提供文本补全 | 用于基础模型，配合 `prompt` 参数使用 |
| `/v1/chat/completions` | POST | 为指令微调模型提供聊天补全 | 用于聊天模型，配合 `messages` 参数使用 |
| `/v1/embeddings` | POST | 根据文本生成嵌入 | 用于嵌入模型，配合 `input` 参数使用 |
| `/v1/rerank` | POST | 按照与查询的相关性对文档重新排序 | 配合 `query` 和 `documents` 参数使用（仅限 SGLang） |
| `/v1/classify` | POST | 对文本输入进行分类 | 用于分类模型，配合 `input` 参数使用 |
| `/generate` | POST | 使用扩散模型生成文本 | 用于扩散语言模型，配合 `text` 参数使用（仅限 SGLang） |

<!-- PDF page 540 -->

| 端点 | 方法 | 说明 | 用法 |
| --- | --- | --- | --- |
| `/health` | GET | 健康检查端点 | `curl http://localhost:8000/health` |
| `/metrics` | GET | Prometheus 指标 | `curl http://localhost:8000/metrics` |
| `/docs` | GET | API 文档（Swagger UI） | 在浏览器中打开：`http://localhost:8000/docs` |

**注意**：vLLM 的默认端口是 8000，SGLang 的默认端口是 30000。请相应调整上述示例中的端口。有关详细的 API 文档及各模型的特定要求，请参阅相应文档：

- vLLM API 参考
- SGLang 文档

<!-- PDF page 541 -->

![原书书法：人工智能之分布式系统](assets/original/page-541-image-01.png)

图中文字说明：书法主体为“人工智能之分布式系统”（原图“系统”写作“系統”）。右侧有书法落款，图中另有印章；原图予以完整保留。

> **译注**：落款及印章中的部分字形无法可靠辨认，未作推测性转写。

2026


<a id="backmatter"></a>

<!-- PDF page 542 -->

# 书后资料

## packtpub.com

![Packt 标志](assets/original/page-542-image-01.png)

订阅我们的在线数字图书馆，即可完整访问 7,000 多本图书和视频，并使用行业领先的工具规划个人成长、推进职业发展。更多信息请访问我们的网站：<https://packtpub.com>。

### 为什么订阅？

- 通过来自 4,000 多位行业专业人士的实用电子书和视频，减少学习耗时，将更多时间用于编程。
- 使用专门为你制定的 Skill Plans（技能学习计划）改善学习效果。
- 每月获得一本免费电子书或一部免费视频。
- 支持全文搜索，方便查找关键信息。
- 可以复制粘贴、打印内容并添加书签。

在 <https://www.packtpub.com>，你还可以阅读一系列免费技术文章、订阅多种免费电子简报，并获得 Packt 图书和电子书的专属折扣及优惠。

<!-- PDF page 543 -->

## 你可能喜欢的其他图书

如果你喜欢本书，可能也会对 Packt 的以下图书感兴趣：

### GPU Programming with C++ and CUDA

作者：Paulo Motta

ISBN：9781805124542

![GPU Programming with C++ and CUDA 原书封面](assets/original/page-543-image-01.png)

封面文字对照：《使用 C++ 与 CUDA 进行 GPU 编程》，第 1 版；副标题为“探索编写高效 GPU 并行 C++ 应用程序的实用技术”。作者为 Paulo Motta，出版方为 Packt。

- 管理 GPU 设备并加速应用程序。
- 使用 CUDA 和 C++ 有效应用并行技术。
- 在现有库与自定义 GPU 方案之间作出选择。
- 将 GPU 代码封装为可供 Python 使用的库。
- 探索 CUDA streams 等高级主题。
- 实施优化策略，实现资源高效利用的执行方式。

<!-- PDF page 544 -->

### Hands-On Software Engineering with Python

作者：Brian Allbee

ISBN：9781835888018

![Hands-On Software Engineering with Python 原书封面](assets/original/page-544-image-01.png)

封面文字对照：《Python 软件工程实战》，第 2 版；副标题为“超越基础编程，设计、维护和部署可扩展的 Python 系统”。作者为 Brian Allbee，出版方为 Packt。

- 区分软件工程与一般编程。
- 将软件开发生命周期（SDLC）的各阶段拆解并应用于 Python 系统。
- 编写代码前创建系统模型，规划架构。
- 应用 Agile、Scrum 及其他现代开发方法。
- 使用 dataclasses、pydantic 和 schema 进行稳健的数据建模。
- 使用 GitHub Actions 和云端构建工具搭建 CI/CD 流水线。
- 编写和组织单元测试、集成测试与端到端测试。
- 评估并集成 Poetry、pytest 和 Docker 等工具。

<!-- PDF page 545 -->

### Python Illustrated

作者：Maaike van Putten、Imke van Putten

ISBN：9781836646334

![Python Illustrated 原书封面](assets/original/page-545-image-01.png)

封面文字对照：《图解 Python》；副标题为“不是又一本枯燥的 Python 图书，以有趣的方式学习编程”。封面另有“Expert Insight（专家见解）”、Python 与 Packt 标志，以及两位作者的姓名。

- 配置 Python，并编写你的第一个程序。
- 理解变量、数据类型和条件语句。
- 使用循环、列表、字典和元组高效处理数据。
- 编写并使用函数，创建可复用代码。
- 管理文件，理解面向对象编程和继承。
- 调试 Python 代码，确保其正确运行。
- 了解在本书之外继续学习与构建项目的途径。

<!-- PDF page 546 -->

## Packt 正在寻找像你这样的作者

如果你有兴趣成为 Packt 作者，请访问 <https://authors.packt.com> 并提交申请。我们已经与数千位像你一样的开发者和技术专业人士合作，帮助他们与全球技术社区分享见解。你可以提交一般申请，申请撰写我们正在招募作者的某个特定热门主题，也可以提交自己的选题。

## 分享你的看法

现在你已读完《Distributed AI Systems》，我们希望听到你的看法！扫描下方二维码，直接前往本书的 Amazon 评论页面分享反馈；也可以在购买本书的网站上发表评论。

![原书 Amazon 评价页面二维码](assets/original/page-546-image-01.png)

<https://packt.link/r/1807301710>

你的评论对我们和技术社区都很重要，有助于我们确保提供优质内容。

<!-- PDF page 547 -->

## 订阅 Deep Engineering

加入数千名开发者和架构师的行列，与他们一起理解软件如何变化、深化专业知识，并构建经得起时间考验的系统。

Deep Engineering 是面向经验丰富的实践者、由专家主导的每周电子简报，提供原创分析、技术访谈，以及关于架构、系统设计和现代编程实践的精选见解。

扫描二维码或访问下方链接，即可免费订阅。

![原书 Deep Engineering 订阅二维码](assets/original/page-547-image-01.png)

<https://packt.link/deep-engineering-newsletter>

<!-- PDF page 548 -->

# 索引

以下保留原书的英文索引顺序、条目与**原书页码**，并提供中文释义；这些数字不是本译本未来 PDF 的页码。表中“／”用于呈现主条目与子条目的关系。

## 符号与数字

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| 1F1B (One Forward One Backward) | 一次前向、一次反向 | 232 |
| 2D torus | 二维环面 | 73 |
| 3D torus | 三维环面 | 73, 74 |

## A

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| A/B testing | A/B 测试 | 413 |
| A/B traffic splits | A/B 流量划分 | 412 |
| AI Cores | AI 核心 | 76 |
| AI clusters | AI 集群 | 60 |
| AI clusters ／ inference requirements | AI 集群／推理需求 | 60 |
| AI clusters ／ metrics | AI 集群／指标 | 61–63 |
| AI clusters ／ training requirements | AI 集群／训练需求 | 60 |
| AMD GPUs | AMD GPU | 85 |
| ASCEND | ASCEND | 336 |
| AWS Trainium | AWS Trainium | 76 |
| AllGather | 全收集 | 37, 38, 86 |
| AllReduce | 全归约 | 36, 37, 85, 115, 116, 460 |
| AlltoAll | 全互换通信 | 46, 47 |
| Ascend SuperPoD | Ascend SuperPoD | 79 |
| accuracy benchmarking | 准确性基准测试 | 464 |
| activation checkpointing | 激活检查点 | 193 |
| activation checkpointing ／ using | 激活检查点／使用 | 193, 194 |
| activation memory ／ optimizing | 激活内存／优化 | 197 |
| activation output | 激活输出 | 8–13 |
| activation table ／ conventions | 激活函数表／约定 | 11 |
| advanced DDP features ／ communication hooks | DDP 高级功能／通信钩子 | 156, 157 |
| advanced DDP features ／ gradient hooks | DDP 高级功能／梯度钩子 | 156 |
| advanced DDP features ／ uneven inputs, handling with join() | DDP 高级功能／用 join() 处理不均衡输入 | 157, 158 |
| advanced SLURM features ／ checkpointing | SLURM 高级功能／检查点 | 389 |
| advanced SLURM features ／ job arrays, for hyperparameter tuning | SLURM 高级功能／用于超参数调优的作业数组 | 387, 388 |
| advanced SLURM features ／ job dependencies | SLURM 高级功能／作业依赖 | 388 |
| advanced SLURM features ／ job resumption | SLURM 高级功能／恢复作业 | 389 |
| advanced SLURM features ／ salloc, for interactive jobs | SLURM 高级功能／用于交互式作业的 salloc | 388 |
| agentic AI | 智能体式 AI | 486 |
| agentic AI ／ distributed tool execution | 智能体式 AI／分布式工具执行 | 487 |
| agentic AI ／ reasoning agents | 智能体式 AI／推理型智能体 | 488 |
| agents ／ need for distribution | 智能体／对分布式的需求 | 486 |
| aggregate sequential read | 聚合顺序读取 | 66 |
| algorithm bandwidth | 算法带宽 | 101 |
| all-gather | 全收集 | 172, 173, 294 |
| all-reduce | 全归约 | 294 |
| all-to-all communication | 全互换通信 | 236 |
| atomic checkpointing | 原子检查点 | 155 |
| autoscaling | 自动扩缩容 | 415 |
| availability | 可用性 | 63, 71 |

## B

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| B200 | B200 | 71 |
| BF16 throughout | 全程 BF16 | 15 |
| Blackwell (2024) | Blackwell（2024） | 69 |
| Broadcast | 广播 | 39 |
| backpressure | 背压 | 415 |
| backward prefetching | 反向预取 | 192 |
| bandwidth testing | 带宽测试 | 97 |
| bandwidth-optimal | 带宽最优 | 116 |
| benchmarking | 基准测试 | 452–454 |
| benchmarking ／ consequences, of inadequate benchmarking | 基准测试／测试不充分的后果 | 452 |
| benchmarking ／ efficiency | 基准测试／效率 | 453 |
| benchmarking ／ inference benchmarking | 基准测试／推理基准测试 | 461 |
| benchmarking ／ percentile latencies | 基准测试／延迟百分位数 | 453 |
| benchmarking ／ training benchmarking | 基准测试／训练基准测试 | 454 |
| block | 线程块 | 82 |
| buffers | 缓冲区 | 117 |

<!-- PDF page 549 -->

| 原索引条目（B 续） | 中文释义 | 原书页码 |
| --- | --- | --- |
| bus bandwidth | 总线带宽 | 101 |

## C

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| CPU cores | CPU 核心 | 66 |
| CPU offloading | CPU 卸载 | 194, 195 |
| CPU-GPU interaction | CPU 与 GPU 交互 | 65 |
| CUDA ／ memory hierarchy | CUDA／内存层次 | 84 |
| CUDA ／ thread indexing | CUDA／线程索引 | 83 |
| CUDA ／ using | CUDA／使用 | 84, 85 |
| Cambricon MLU | 寒武纪 MLU | 77 |
| Central Processing Unit (CPU) | 中央处理器（CPU） | 64 |
| Central Processing Unit (CPU) ／ architecture | CPU／架构 | 64 |
| Central Processing Unit (CPU) ／ NUMA topology | CPU／NUMA 拓扑 | 65 |
| Central Processing Unit (CPU) ／ requirements, for distributed training | CPU／分布式训练需求 | 66 |
| Colossal-AI | Colossal-AI | 242 |
| Context Parallelism | 上下文并行 | 89, 95, 233, 234 |
| c10d backend | c10d 后端 | 161 |
| cache-aware policy | 缓存感知策略 | 344 |
| canary deployments | 金丝雀部署 | 413 |
| checkpointing ／ best practices | 检查点／最佳实践 | 155 |
| checkpointing ／ challenge | 检查点／挑战 | 480 |
| checkpoints ／ loading | 检查点／加载 | 153 |
| checkpoints ／ saving | 检查点／保存 | 153 |
| chip programming systems | 芯片编程系统 | 81 |
| chunked prefill | 分块 prefill | 299 |
| cluster throughput | 集群吞吐量 | 62 |
| clusters | 集群 | 59, 60 |
| clusters ／ for HPC and AI training | 集群／用于 HPC 和 AI 训练 | 365 |
| cold start mitigation | 缓解冷启动 | 415 |
| collective operations | 集合通信操作 | 36 |
| collective operations ／ AllGather | 集合通信操作／AllGather | 37, 38 |
| collective operations ／ AllReduce | 集合通信操作／AllReduce | 36, 37 |
| collective operations ／ AlltoAll | 集合通信操作／AlltoAll | 46, 47 |
| collective operations ／ Broadcast | 集合通信操作／Broadcast | 39 |
| collective operations ／ Gather | 集合通信操作／Gather | 42 |
| collective operations ／ Reduce | 集合通信操作／Reduce | 40, 41 |
| collective operations ／ ReduceScatter | 集合通信操作／ReduceScatter | 45 |
| collective operations ／ Scatter | 集合通信操作／Scatter | 43 |
| collective operations ／ selecting | 集合通信操作／选择 | 48 |
| column parallelism | 列并行 | 294 |
| column-parallel linear | 列并行线性层 | 229 |
| communication ／ optimizing | 通信／优化 | 196 |
| communication efficiency | 通信效率 | 62 |
| communication hooks | 通信钩子 | 156, 157 |
| communication latency | 通信延迟 | 63 |
| computation sharding ／ versus state sharding | 计算分片／与状态分片比较 | 228, 229 |
| computational power | 算力 | 57, 58 |
| continuous batching | 连续批处理 | 292 |
| cost optimization | 成本优化 | 416 |
| cost per token/sample | 每个 token／样本的成本 | 454 |
| cross-modal | 跨模态 | 481 |

## D

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| DCP API | DCP API | 187 |
| DDP performance ／ bucket sizes, tuning | DDP 性能／调整桶大小 | 151 |
| DDP performance ／ communication overlap optimization | DDP 性能／通信重叠优化 | 150 |
| DDP performance ／ computation-communication overlap, analyzing | DDP 性能／分析计算与通信重叠 | 145, 146 |
| DDP performance ／ gradient accumulation | DDP 性能／梯度累积 | 149 |
| DDP performance ／ mixed precision training | DDP 性能／混合精度训练 | 148, 149 |
| DDP performance ／ optimizing | DDP 性能／优化 | 148 |
| DDP performance ／ profiling | DDP 性能／性能分析 | 141 |
| DDP performance ／ static graph optimization | DDP 性能／静态图优化 | 152 |
| DDP performance ／ torch.profiler.profile, using | DDP 性能／使用 torch.profiler.profile | 141–143 |
| DDP performance ／ unused parameters, finding | DDP 性能／查找未使用参数 | 151 |
| DDP training ／ debugging and troubleshooting | DDP 训练／调试与故障排查 | 133–141 |
| DGX (Deep GPU Xceleration) | DGX（Deep GPU Xceleration） | 70 |
| Data Parallel (DP) ／ versus Distributed Data Parallel (DDP) | 数据并行（DP）／与分布式数据并行（DDP）比较 | 113 |
| Data Parallel Attention (DP Attention) | 数据并行 attention（DP Attention） | 348 |
| Data Parallelism | 数据并行 | 339, 340 |
| Data Parallelism (DP) | 数据并行（DP） | 85, 113, 295, 337 |
| Data Parallelism (DP) ／ benefits | 数据并行／优势 | 297 |
| Data Parallelism (DP) ／ combining, with other strategies | 数据并行／与其他策略结合 | 296 |

<!-- PDF page 550 -->

| 原索引条目（D 续） | 中文释义 | 原书页码 |
| --- | --- | --- |
| Data Parallelism (DP) ／ Replicated Data Parallelism (DDP) | 数据并行／复制式数据并行（DDP） | 89 |
| Data Parallelism (DP) ／ Sharded Data Parallelism (FSDP/ZeRO) | 数据并行／分片式数据并行（FSDP/ZeRO） | 89 |
| Data Parallelism (DP) ／ trade-offs | 数据并行／取舍 | 297 |
| DataLoader ／ single-process, versus multi-process | DataLoader／单进程与多进程比较 | 124 |
| Decoder-only transformer architecture | 仅解码器的 Transformer 架构 | 277, 278 |
| DeepSpeed | DeepSpeed | 218 |
| DeepSpeed ／ with SLURM | DeepSpeed／与 SLURM 配合使用 | 380–383 |
| DeepSpeed-Ulysses | DeepSpeed-Ulysses | 236–238 |
| Detokenizer | 反分词器 | 325 |
| Differential Privacy | 差分隐私 | 484 |
| DistributedDataParallel (DDP) | DistributedDataParallel（DDP） | 48, 49, 202 |
| DistributedDataParallel (DDP) ／ AllReduce operation | DDP／AllReduce 操作 | 115, 116 |
| DistributedDataParallel (DDP) ／ best practices | DDP／最佳实践 | 158, 159 |
| DistributedDataParallel (DDP) ／ buffer synchronization | DDP／缓冲区同步 | 117 |
| DistributedDataParallel (DDP) ／ common patterns | DDP／常见模式 | 158, 159 |
| DistributedDataParallel (DDP) ／ communication-computation overlap | DDP／通信与计算重叠 | 114, 115 |
| DistributedDataParallel (DDP) ／ computation-communication overlap implementation | DDP／计算与通信重叠的实现 | 118 |
| DistributedDataParallel (DDP) ／ device selection, best practices | DDP／设备选择最佳实践 | 125 |
| DistributedDataParallel (DDP) ／ forward pass implementation | DDP／前向传播的实现 | 117 |
| DistributedDataParallel (DDP) ／ gradient bucketing | DDP／梯度分桶 | 114 |
| DistributedDataParallel (DDP) ／ gradient scaling | DDP／梯度缩放 | 116 |
| DistributedDataParallel (DDP) ／ internal working | DDP／内部工作机制 | 111, 112 |
| DistributedDataParallel (DDP) ／ mixed precision | DDP／混合精度 | 116 |
| DistributedDataParallel (DDP) ／ single node example | DDP／单节点示例 | 126–128 |
| DistributedDataParallel (DDP) ／ with SLURM | DDP／与 SLURM 配合使用 | 377–379 |
| DistributedDataParallel (DDP) ／ with transformer | DDP／与 Transformer 配合使用 | 162 |
| DistributedDataParallel (DDP) workflow ／ backward pass | DDP 工作流／反向传播 | 112 |
| DistributedDataParallel (DDP) workflow ／ forward pass | DDP 工作流／前向传播 | 112 |
| DistributedDataParallel (DDP) workflow ／ gradient synchronization | DDP 工作流／梯度同步 | 112 |
| DistributedDataParallel (DDP) workflow ／ parameter update | DDP 工作流／参数更新 | 113 |
| DistributedSampler | DistributedSampler | 49, 125 |
| DistributedSampler ／ using | DistributedSampler／使用 | 121–123 |
| decision tree | 决策树 | 22 |
| distributed AI ／ bottlenecks | 分布式 AI／瓶颈 | 474 |
| distributed AI ／ current situation | 分布式 AI／现状 | 473 |
| distributed AI ／ emerging trends | 分布式 AI／新兴趋势 | 474 |
| distributed AI ／ evolution | 分布式 AI／演进 | 473 |
| distributed AI stack | 分布式 AI 技术栈 | 31–33 |
| distributed communication | 分布式通信 | 85, 86 |
| distributed inference | 分布式推理 | 319 |
| distributed jobs ／ launching | 分布式作业／启动 | 50 |
| distributed optimizer | 分布式优化器 | 243 |
| distributed systems | 分布式系统 | 1 |
| distributed systems ／ performance gap | 分布式系统／性能差距 | 451 |
| distributed tracing | 分布式追踪 | 415 |
| distributed training ／ environment setup | 分布式训练／环境配置 | 24, 25 |
| distributed training ／ extended training | 分布式训练／扩展训练 | 28, 29 |
| distributed training ／ multi-GPU distributed training | 分布式训练／多 GPU 分布式训练 | 26 |
| distributed training ／ single-GPU baseline | 分布式训练／单 GPU 基线 | 25 |
| distributed training ／ throughput scaling | 分布式训练／吞吐量扩展 | 30 |
| distributed training frameworks ／ with SLURM | 分布式训练框架／与 SLURM 配合使用 | 376 |
| dynamic model selection | 动态模型选择 | 412 |

## E

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| Edge TPU | Edge TPU | 77–79 |
| Elastic MoE | 弹性 MoE | 475 |
| End-to-End Request Latency (e2e_latency) | 端到端请求延迟 | 462 |
| Ethernet | 以太网 | 80 |
| Executor | 执行器 | 292 |
| Expert Parallelism (EP) | 专家并行（EP） | 90–92, 95, 238–240, 293, 299, 337, 341 |
| Expert Parallelism (EP) ／ behavior, modifying | 专家并行／行为修改 | 303 |
| edge AI | 边缘 AI | 476 |
| edge-capable models | 可在边缘运行的模型 | 476 |
| edge-cloud | 边缘与云协同 | 477 |
| efficiency | 效率 | 453 |
| elastic | 弹性 | 160 |
| elastic agent | 弹性代理 | 161 |
| elastic data parallelism | 弹性数据并行 | 160 |
| elastic training | 弹性训练 | 480 |
| elastic training ／ launching | 弹性训练／启动 | 161 |
| elastic training ／ using | 弹性训练／使用 | 162 |
| elastic training ／ working | 弹性训练／工作机制 | 160 |

<!-- PDF page 551 -->


## E（续）

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| energy efficiency | 能效 | 63 |
| environment variables | 环境变量 | 121 |
| etcd backend | etcd 后端 | 161 |
| etcd-v2 backend | etcd-v2 后端 | 161 |
| execution models | 执行模型 | 81 |

## F

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| FLOPS per Watt | 每瓦 FLOPS | 63 |
| FP8 training | FP8 训练 | 244 |
| FSDP issues ／ deadlocked | FSDP 问题／死锁 | 201 |
| FSDP issues ／ debugging | FSDP 问题／调试 | 201 |
| FSDP issues ／ incorrect results | FSDP 问题／结果不正确 | 202 |
| FSDP issues ／ Out of Memory (OOM) | FSDP 问题／内存不足（OOM） | 201 |
| FSDP issues ／ slow training | FSDP 问题／训练缓慢 | 201 |
| FSDP training ／ profiling | FSDP 训练／性能分析 | 195, 196 |
| FSDP via SPMD | 通过 SPMD 实现 FSDP | 172 |
| FSDP1 | FSDP1 | 171, 176, 182 |
| FSDP1 ／ policies | FSDP1／策略 | 184 |
| FSDP1 ／ versus FSDP2 | FSDP1／与 FSDP2 比较 | 174, 175 |
| FSDP1 ／ wrapper | FSDP1／包装器 | 184 |
| FSDP2 | FSDP2 | 172, 175–177, 182, 203, 240 |
| FSDP2 ／ compiler integration | FSDP2／编译器集成 | 205 |
| FSDP2 ／ device mesh | FSDP2／设备网格 | 178 |
| FSDP2 ／ hierarchical sharding | FSDP2／分层分片 | 181 |
| FSDP2 ／ mixed precision policy | FSDP2／混合精度策略 | 185 |
| FSDP2 ／ other integrations | FSDP2／其他集成 | 205 |
| FSDP2 ／ parameters | FSDP2／参数 | 179, 180 |
| FashionMNIST | FashionMNIST | 26 |
| FedProx | FedProx | 484 |
| Fully Sharded Data Parallel (FSDP) | 全分片数据并行（FSDP） | 171 |
| Fully Sharded Data Parallel (FSDP) ／ data loading | 全分片数据并行／数据加载 | 204 |
| Fully Sharded Data Parallel (FSDP) ／ debugging tools | 全分片数据并行／调试工具 | 202 |
| Fully Sharded Data Parallel (FSDP) ／ gradient clipping | 全分片数据并行／梯度裁剪 | 204 |
| Fully Sharded Data Parallel (FSDP) ／ initialization best practices | 全分片数据并行／初始化最佳实践 | 204 |
| Fully Sharded Data Parallel (FSDP) ／ mixed precision | 全分片数据并行／混合精度 | 204 |
| Fully Sharded Data Parallel (FSDP) ／ practical tips | 全分片数据并行／实用建议 | 203 |
| Fully Sharded Data Parallel (FSDP) ／ progressive optimization | 全分片数据并行／渐进优化 | 204 |
| Fully Sharded Data Parallel (FSDP) ／ via SPMD for TPU/XLA | 全分片数据并行／通过 SPMD 用于 TPU/XLA | 205 |
| Fully Sharded Data Parallel (FSDP) ／ with SLURM | 全分片数据并行／与 SLURM 配合使用 | 379, 380 |
| Fully Sharded Data Parallel (FSDP) ／ working | 全分片数据并行／工作机制 | 173 |
| failure detection | 故障检测 | 480 |
| fault tolerance | 容错 | 415 |
| fault-tolerant | 具备容错能力 | 160 |
| feature-based routing | 基于特征的路由 | 412 |
| federated learning | 联邦学习 | 482, 483, 486 |
| federated learning ／ for LLMs | 联邦学习／用于 LLM | 485 |
| federated techniques | 联邦技术 | 484 |
| fine-grained multithreading (FGMT) | 细粒度多线程（FGMT） | 83 |
| flat-parameter design | 扁平参数设计 | 174 |
| floating-point operations per second (FLOPS) | 每秒浮点运算次数（FLOPS） | 57, 58 |
| flower framework | Flower 框架 | 485 |
| forward prefetching | 前向预取 | 191 |
| foundation models | 基础模型 | 18 |
| full state dict | 完整 state dict | 190 |

## G

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| GCP/Google channels | GCP/Google 渠道 | 75 |
| GPU Workers | GPU 工作进程 | 325 |
| GPU hardware ／ inspecting | GPU 硬件／检查 | 97, 98 |
| GPU utilization | GPU 利用率 | 62 |
| GPUDirect RDMA | GPUDirect RDMA | 80 |
| GPipe schedule | GPipe 调度 | 232 |
| Gather | 收集 | 42 |
| Gemini | Gemini | 242 |
| GenAI-Bench | GenAI-Bench | 464 |
| Graphics Processing Unit (GPU) | 图形处理器（GPU） | 66 |
| Graphics Processing Unit (GPU) ／ architecture features | 图形处理器／架构特性 | 71, 72 |
| Graphics Processing Unit (GPU) ／ architecture milestones | 图形处理器／架构里程碑 | 69 |
| Graphics Processing Unit (GPU) ／ compute architecture | 图形处理器／计算架构 | 66–68 |
| Graphics Processing Unit (GPU) ／ distributed training, considerations | 图形处理器／分布式训练的考虑因素 | 69 |
| Graphics Processing Unit (GPU) ／ memory architecture | 图形处理器／内存架构 | 66–68 |
| Graphics Processing Unit (GPU) ／ product families | 图形处理器／产品系列 | 70 |
| Graphics Processing Unit (GPU) ／ selecting | 图形处理器／选择 | 71 |
| Graphics Processing Unit (GPU) ／ versus Neural Processing Unit (NPU) | 图形处理器／与神经网络处理器（NPU）比较 | 78 |
| Graphics Processing Unit (GPU) ／ versus Tensor Processing Unit (TPU) | 图形处理器／与张量处理器（TPU）比较 | 74, 75 |
| gradient accumulation | 梯度累积 | 16 |
| gradient bucketing | 梯度分桶 | 114 |
| gradient compression | 梯度压缩 | 490 |
| gradient hooks | 梯度钩子 | 156 |
| gradient scaling | 梯度缩放 | 116 |

<!-- PDF page 552 -->


## G（续）

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| grid | 网格 | 82 |

## H

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| H100 | H100 | 71 |
| H200 | H200 | 71 |
| HGX (Hyperscale GPU eXchange) | HGX（Hyperscale GPU eXchange） | 70 |
| Hopper (2022) | Hopper（2022） | 69 |
| Huawei Ascend | 华为昇腾 | 76 |
| Hybrid Parallelism | 混合并行 | 241, 249, 341 |
| Hybrid Parallelism ／ configuration patterns | 混合并行／配置模式 | 252 |
| Hybrid Parallelism ／ configuration, selecting | 混合并行／选择配置 | 250, 251 |
| Hybrid Parallelism ／ hybrid configuration, building | 混合并行／构建混合配置 | 250 |
| Hybrid Parallelism ／ operational realities | 混合并行／实际运维问题 | 251 |
| Hybrid Parallelism ／ performance optimization best practices | 混合并行／性能优化最佳实践 | 251 |
| Hybrid Parallelism ／ two-axis view | 混合并行／双轴视角 | 249, 250 |
| hardware inspection | 硬件检查 | 97 |
| hardware topology ／ inspecting | 硬件拓扑／检查 | 98 |
| heterogeneity ／ challenges | 异构性／挑战 | 484 |
| hierarchical parallelism | 分层并行 | 478 |
| hierarchical partitioning (hpZ) | 分层分区（hpZ） | 226 |
| high-speed interconnects | 高速互连 | 79–81 |
| hybrid sharding (HSDP) | 混合分片（HSDP） | 205 |
| hyperscaler stacks | 超大规模云服务商技术栈 | 79 |

## I

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| InfiniBand | InfiniBand | 80, 198 |
| Intelligent Inference Scheduling | 智能推理调度 | 431, 435 |
| Inter-node (InfiniBand) | 节点间互连（InfiniBand） | 63 |
| Inter-token Latency (ITL) | token 间延迟（ITL） | 463 |
| Intra-node (NVLink) | 节点内互连（NVLink） | 63 |
| inference | 推理 | 20, 267 |
| inference NPUs ／ versus training NPUs | 推理 NPU／与训练 NPU 比较 | 77 |
| inference benchmarking | 推理基准测试 | 461 |
| inference benchmarking ／ cold start, versus warm performance | 推理基准测试／冷启动与预热后性能比较 | 465 |
| inference benchmarking ／ custom inference benchmarks | 推理基准测试／自定义推理基准测试 | 465 |
| inference benchmarking ／ inference accuracy, validating | 推理基准测试／验证推理准确性 | 466, 467 |
| inference benchmarking ／ key inference metrics | 推理基准测试／关键推理指标 | 461–464 |
| inference benchmarking ／ multi-step models | 推理基准测试／多步骤模型 | 466 |
| inference benchmarking ／ reasoning | 推理基准测试／推理过程 | 466 |
| inference benchmarking ／ tools | 推理基准测试／工具 | 464 |
| inference strategy decision tree | 推理策略决策树 | 94, 95 |
| inference strategy decision tree ／ considerations | 推理策略决策树／考虑因素 | 96 |
| inter-GPU communication ／ benchmarking | GPU 间通信／基准测试 | 100–102 |
| interleaved pipelines | 交错流水线 | 232 |

## J

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| JAX | JAX | 73 |

## K

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| KServe | KServe | 431 |
| KV cache | KV 缓存 | 267, 276 |
| KV cache ／ solution | KV 缓存／解决方案 | 283–285 |
| KV cache fragmentation problem | KV 缓存碎片问题 | 287, 288 |
| KubeAI | KubeAI | 431 |
| Kubernetes | Kubernetes | 416 |
| Kubernetes ／ LLM serving, deploying | Kubernetes／部署 LLM 服务 | 417, 418 |
| Kubernetes ／ URL | Kubernetes／网址 | 416 |
| k3d | k3d | 419 |
| k3d ／ for local development | k3d／用于本地开发 | 419–421 |
| k3d ／ URL | k3d／网址 | 419 |
| k3d ／ versus llm-d | k3d／与 llm-d 比较 | 440, 441 |
| k3d ／ vLLM, deploying on | k3d／在其上部署 vLLM | 421–423 |

## L

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| LLM serving ／ deploying, on Kubernetes | LLM 服务／在 Kubernetes 上部署 | 417, 418 |
| LatentMoE | LatentMoE | 475 |
| learning phase | 学习阶段 | 20 |
| least connections | 最少连接 | 412 |
| linear scaling | 线性扩展 | 61 |
| llm-d | llm-d | 431, 434 |
| llm-d ／ deployment architecture | llm-d／部署架构 | 433, 434 |
| llm-d ／ Disaggregated Prefix Caching | llm-d／分离式前缀缓存 | 432 |
| llm-d ／ Hardware Support | llm-d／硬件支持 | 432 |

<!-- PDF page 553 -->

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| llm-d ／ Intelligent Inference Scheduling | llm-d／智能推理调度 | 431 |
| llm-d ／ monitoring and observability | llm-d／监控与可观测性 | 436 |
| llm-d ／ Multi-Model serving | llm-d／多模型服务 | 436–439 |
| llm-d ／ path selection | llm-d／路径选择 | 436 |
| llm-d ／ Prefill/Decode Disaggregation | llm-d／Prefill/Decode 分离 | 432, 435 |
| llm-d ／ Variant Autoscaling | llm-d／变体自动扩缩容 | 432 |
| llm-d ／ versus k3d | llm-d／与 k3d 比较 | 440, 441 |
| llm-d ／ well-lit paths | llm-d／经过验证的部署路径 | 435 |
| llm-d ／ Wide Expert-Parallelism | llm-d／大规模专家并行 | 435 |
| load balancing | 负载均衡 | 412 |
| load balancing ／ least connections | 负载均衡／最少连接 | 412 |
| load balancing ／ round-robin | 负载均衡／轮询 | 412 |
| load balancing ／ weighted balancing | 负载均衡／加权均衡 | 412 |

## M

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| MIG (Multi-Instance GPU) | 多实例 GPU（MIG） | 72 |
| MTBF (Mean Time Between Failures) | 平均故障间隔时间（MTBF） | 63 |
| MTTR (Mean Time To Recovery) | 平均恢复时间（MTTR） | 63 |
| MXFP8 | MXFP8 | 5 |
| Matrix Multiply Unit (MXU) | 矩阵乘法单元（MXU） | 73 |
| Megatron | Megatron | 217, 228 |
| Megatron ／ complete training example | Megatron／完整训练示例 | 248 |
| Megatron ／ context parallelism | Megatron／上下文并行 | 234 |
| Megatron ／ distributed optimizer | Megatron／分布式优化器 | 243 |
| Megatron ／ Pipeline Parallelism | Megatron／流水线并行 | 231, 232 |
| Megatron ／ real-world training configurations | Megatron／实际训练配置 | 245–248 |
| Megatron ／ sequence parallelism | Megatron／序列并行 | 233 |
| Megatron ／ Tensor Parallelism (TP | Megatron／张量并行（TP，原索引缺右括号） | 229, 230 |
| Megatron Core | Megatron Core | 242 |
| Megatron-FSDP | Megatron-FSDP | 242 |
| Megatron-LM ／ with SLURM | Megatron-LM／与 SLURM 配合使用 | 383–387 |
| MoE architecture | MoE 架构 | 300 |
| MoE architecture ／ decoder layer structure | MoE 架构／解码器层结构 | 301 |
| MoE architecture ／ expert structure | MoE 架构／专家结构 | 302 |
| MoE architecture ／ routing mechanism | MoE 架构／路由机制 | 302, 303 |
| MoSE (Mixture of Slimmable Experts) | 可瘦身专家混合（MoSE） | 475 |
| Model FLOPS Utilization (MFU) | 模型 FLOPS 利用率（MFU） | 61 |
| Mooncake | Mooncake | 336 |
| Mooncake ／ PD disaggregation | Mooncake／PD 分离 | 350, 351 |
| Multi-Engine routing | 多引擎路由 | 427–430 |
| Multi-Model routing | 多模型路由 | 424–427 |
| Multi-Node FSDP ／ checkpointing | 多节点 FSDP／检查点 | 199 |
| Multi-Node FSDP ／ network configuration | 多节点 FSDP／网络配置 | 198 |
| Multi-Node FSDP ／ scaling considerations | 多节点 FSDP／扩展考虑因素 | 200 |
| Multi-Node FSDP ／ setting up | 多节点 FSDP／配置 | 198 |
| Multi-Node FSDP ／ SLURM integration | 多节点 FSDP／SLURM 集成 | 199, 200 |
| manual sharded checkpointing | 手动分片检查点 | 188, 189 |
| memory | 内存 | 66 |
| memory efficiency | 内存效率 | 454 |
| memory fragmentation | 内存碎片 | 286 |
| memory profiling | 内存分析 | 197 |
| metrics collection | 指标收集 | 415 |
| micro-batches | 微批次 | 231 |
| mixed precision | 混合精度 | 15, 116, 184 |
| mixture of experts | 混合专家 | 475 |
| modalities | 模态 | 482 |
| model parallelism | 模型并行 | 85, 89, 113 |
| model parallelism ／ Context Parallelism | 模型并行／上下文并行 | 89 |
| model parallelism ／ Expert Parallelism (EP) | 模型并行／专家并行（EP） | 90 |
| model parallelism ／ Pipeline Parallelism (PP) | 模型并行／流水线并行（PP） | 90 |
| model parallelism ／ Sequence Parallelism | 模型并行／序列并行 | 89 |
| model parallelism ／ Tensor Parallelism (TP) | 模型并行／张量并行（TP） | 89 |
| model resource requirements ／ estimating | 模型资源需求／估算 | 5 |
| model resource requirements ／ GPU | 模型资源需求／GPU | 17 |
| model resource requirements ／ inference | 模型资源需求／推理 | 16, 17 |
| model resource requirements ／ memory | 模型资源需求／内存 | 6–16 |
| model resource requirements ／ real-world considerations | 模型资源需求／实际部署考虑因素 | 17 |
| model selection | 模型选择 | 416 |
| modern AI ／ distribution | 现代 AI／分布式 | 2 |
| modern AI ／ scale challenge | 现代 AI／规模挑战 | 4 |
| modern AI model lifecycle | 现代 AI 模型生命周期 | 19, 20 |
| modern AI model lifecycle ／ inference | 现代 AI 模型生命周期／推理 | 20 |
| modern AI model lifecycle ／ serving | 现代 AI 模型生命周期／服务 | 21 |
| modern AI model lifecycle ／ training | 现代 AI 模型生命周期／训练 | 20 |
| multi-agent patterns | 多智能体模式 | 487 |
| multi-agent patterns ／ hierarchical processing | 多智能体模式／层级处理 | 487 |
| multi-agent patterns ／ parallel processing | 多智能体模式／并行处理 | 487 |
| multi-agent patterns ／ sequential processing | 多智能体模式／顺序处理 | 487 |

<!-- PDF page 554 -->

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| multi-node DDP | 多节点 DDP | 128 |
| multi-node DDP ／ architecture | 多节点 DDP／架构 | 129 |
| multi-node DDP ／ environment variables | 多节点 DDP／环境变量 | 132 |
| multi-node DDP ／ example | 多节点 DDP／示例 | 132 |
| multi-node DDP ／ network configuration | 多节点 DDP／网络配置 | 131 |
| multi-node DDP ／ profiling | 多节点 DDP／性能分析 | 146–148 |
| multi-node DDP ／ SLURM, using | 多节点 DDP／使用 SLURM | 130 |
| multi-node DDP ／ training | 多节点 DDP／训练 | 129, 130 |
| multi-node SGLang deployment | 多节点 SGLang 部署 | 342 |
| multi-node SGLang deployment ／ cache locality | 多节点 SGLang 部署／缓存局部性 | 345 |
| multi-node SGLang deployment ／ fault tolerance | 多节点 SGLang 部署／容错 | 345 |
| multi-node SGLang deployment ／ load balancing | 多节点 SGLang 部署／负载均衡 | 344 |
| multi-node SGLang deployment ／ router policies | 多节点 SGLang 部署／路由器策略 | 344 |
| multi-node SGLang deployment ／ router-based multi-node deployment | 多节点 SGLang 部署／基于路由器的多节点部署 | 343, 344 |
| multi-node SGLang deployment ／ session affinity | 多节点 SGLang 部署／会话亲和性 | 345 |
| multi-node SGLang deployment ／ with tensor parallelism | 多节点 SGLang 部署／配合张量并行 | 342 |
| multi-node training | 多节点训练 | 233 |
| multi-process data loading ／ working | 多进程数据加载／工作机制 | 125 |
| multi-tenant GPU sharing | 多租户 GPU 共享 | 489 |

## N

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| NCCL | NCCL | 85 |
| NIXL | NIXL | 336 |
| NVFP4 | NVFP4 | 5 |
| NVIDIA Nsight Systems | NVIDIA Nsight Systems | 456 |
| NVLink | NVLink | 79 |
| NVLink-C2C | NVLink-C2C | 72 |
| NVMe storage | NVMe 存储 | 66 |
| NVSwitch | NVSwitch | 80 |
| Neural Processing Unit (NPU) | 神经网络处理器（NPU） | 76 |
| Neural Processing Unit (NPU) ／ architecture | 神经网络处理器／架构 | 77 |
| Neural Processing Unit (NPU) ／ inference | 神经网络处理器／推理 | 77 |
| Neural Processing Unit (NPU) ／ interconnects | 神经网络处理器／互连 | 78 |
| Neural Processing Unit (NPU) ／ landscape | 神经网络处理器／产业格局 | 79 |
| Neural Processing Unit (NPU) ／ scaling | 神经网络处理器／扩展 | 78 |
| Neural Processing Unit (NPU) ／ significance | 神经网络处理器／意义 | 76 |
| Neural Processing Unit (NPU) ／ software stack | 神经网络处理器／软件栈 | 78 |
| Neural Processing Unit (NPU) ／ training | 神经网络处理器／训练 | 77 |
| Neural Processing Unit (NPU) ／ versus Graphics Processing Unit (GPU) | 神经网络处理器／与图形处理器（GPU）比较 | 78 |

## O

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| observability | 可观测性 | 415 |
| observability ／ distributed tracing | 可观测性／分布式追踪 | 415 |
| observability ／ metrics collection | 可观测性／指标收集 | 415 |
| observability ／ structured logging | 可观测性／结构化日志 | 415 |
| opaque XLA compilation errors | 难以理解的 XLA 编译错误 | 75 |
| operator fusion | 算子融合 | 326, 331 |
| optical circuit switching (OCS) | 光电路交换（OCS） | 73, 74 |
| optimizer state | 优化器状态 | 6, 7 |
| original FSDP | 原始 FSDP | 175 |
| out of memory problem | 内存不足问题 | 291 |

## P

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| P99 latency | P99 延迟 | 63 |
| PCIe | PCIe | 79 |
| PCIe lanes | PCIe 通道 | 66 |
| PUE (Power Usage Effectiveness) | 电能使用效率（PUE） | 63 |
| PagedAttention | PagedAttention | 287 |
| PagedAttention ／ connection, to distributed inference | PagedAttention／与分布式推理的联系 | 291 |
| PagedAttention ／ padding FLOPs, eliminating | PagedAttention／消除填充产生的 FLOPs | 289–291 |
| PagedAttention ／ working | PagedAttention／工作机制 | 288, 289 |
| Pipeline Parallelism (PP) | 流水线并行（PP） | 90–92, 95, 231, 232, 293, 298, 337–341 |
| PyTorch profiler | PyTorch 性能分析器 | 456 |
| parallelism | 并行 | 86, 478 |
| parallelism ／ communication revolution | 并行／通信变革 | 478 |
| parallelism ／ composition patterns | 并行／组合模式 | 90, 91 |
| parallelism ／ data parallelism | 并行／数据并行 | 89 |
| parallelism ／ determination | 并行／确定并行方式 | 88 |
| parallelism ／ hierarchical parallelism | 并行／分层并行 | 478 |
| parallelism ／ model parallelism | 并行／模型并行 | 89 |
| parallelism ／ right strategy, selecting | 并行／选择合适策略 | 252–254 |
| parallelism ／ ring attention | 并行／环形 attention | 479 |
| parallelism ／ sequence parallelism | 并行／序列并行 | 479 |
| parallelism ／ strategies, combining | 并行／组合策略 | 90, 304–306 |
| parallelism ／ taxonomy table | 并行／分类表 | 87 |
| per-GPU throughput | 单 GPU 吞吐量 | 62 |
| per-parameter sharding | 逐参数分片 | 175 |
| percentile latencies | 延迟百分位数 | 453 |

<!-- PDF page 555 -->

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| performance benchmarking | 性能基准测试 | 464 |
| pipeline bubble problem | 流水线气泡问题 | 298 |
| policy | 策略 | 184 |
| power-of-two-choices policy | 二选一策略 | 345 |
| prediction/generation phase | 预测／生成阶段 | 20 |
| prefetching | 预取 | 191, 192 |
| prefetching ／ backward prefetching | 预取／反向预取 | 192 |
| prefetching ／ forward prefetching | 预取／前向预取 | 191 |
| prefill/decode (PD) disaggregation | Prefill/Decode（PD）分离 | 334, 335 |
| prefill/decode (PD) disaggregation ／ architecture | PD 分离／架构 | 335 |
| prefill/decode (PD) disaggregation ／ setup | PD 分离／设置 | 336 |
| prefill/decode (PD) disaggregation ／ transfer engines | PD 分离／传输引擎 | 336 |
| process group | 进程组 | 34 |
| process group ／ initializing | 进程组／初始化 | 34, 35 |
| production LLM serving system ／ anatomy | 生产环境 LLM 服务系统／组成结构 | 407–411 |
| production deployment patterns | 生产部署模式 | 348 |
| production serving stack ／ API gateway | 生产服务栈／API 网关 | 408 |
| production serving stack ／ Model Runner | 生产服务栈／模型运行服务 | 408 |
| production serving stack ／ monitoring and observability | 生产服务栈／监控与可观测性 | 408 |
| production serving stack ／ Tokenizer Service (optional) | 生产服务栈／分词器服务（可选） | 408 |
| production system | 生产系统 | 21 |
| programming models | 编程模型 | 81 |

## Q

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| quantization | 量化 | 291, 490 |
| quantized gradients (qgZ) | 量化梯度（qgZ） | 227 |
| quantized weights (qwZ) | 量化权重（qwZ） | 226 |

## R

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| RDMA (Remote Direct Memory Access) | 远程直接内存访问（RDMA） | 80 |
| RNG state ／ saving | 随机数生成器状态／保存 | 154 |
| ROCm | ROCm | 85 |
| RadixAttention | RadixAttention | 319, 326–328 |
| ReMoE | ReMoE | 475 |
| Reduce | 归约 | 40, 41 |
| ReduceScatter | 归约分发 | 45, 85 |
| Replicated Data Parallelism (DDP) | 复制式数据并行（DDP） | 89–91 |
| Request Queue | 请求队列 | 324 |
| Requests per Second (RPS) | 每秒请求数（RPS） | 462 |
| ResNet18 | ResNet18 | 26 |
| RoCE (RDMA over Converged Ethernet) | 融合以太网上的 RDMA（RoCE） | 80 |
| Router | 路由器 | 325 |
| ranks | 秩／进程编号 | 34 |
| reduce-scatter | 归约分发 | 172, 173 |
| reliability metrics | 可靠性指标 | 63, 415 |
| rendezvous | 会合 | 160 |
| rendezvous backend | 会合后端 | 161 |
| request-level parallelism | 请求级并行 | 94 |
| request-level routing | 请求级路由 | 320 |
| resource management | 资源管理 | 489 |
| resource utilization | 资源利用率 | 62 |
| ring AllReduce | 环形 AllReduce | 115 |
| ring attention | 环形 attention | 234, 479 |
| ring topology | 环形拓扑 | 115 |
| round-robin | 轮询 | 344, 412 |
| router-based DP | 基于路由器的 DP | 341 |
| routing ／ A/B traffic splits | 路由／A/B 流量划分 | 412 |
| routing ／ dynamic model selection | 路由／动态模型选择 | 412 |
| routing ／ feature-based routing | 路由／基于特征的路由 | 412 |
| row parallelism | 行并行 | 294 |
| row-parallel linear | 行并行线性层 | 229 |

## S

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| SGLang | SGLang | 319, 320 |
| SGLang ／ architecture | SGLang／架构 | 324, 325 |
| SGLang ／ basic multi-node deployment | SGLang／基本多节点部署 | 349 |
| SGLang ／ Data Parallel Attention (DP Attention) | SGLang／数据并行 attention（DP Attention） | 348 |
| SGLang ／ Data Parallelism | SGLang／数据并行 | 339, 340 |
| SGLang ／ Docker setup | SGLang／Docker 配置 | 320–323 |
| SGLang ／ expert for MoE models | SGLang／面向 MoE 模型的专家 | 346, 347 |
| SGLang ／ Hybrid Parallelism | SGLang／混合并行 | 341 |
| SGLang ／ installation | SGLang／安装 | 320 |
| SGLang ／ MoE model, with EP+TP | SGLang／使用 EP+TP 的 MoE 模型 | 352 |

<!-- PDF page 556 -->

| 原索引条目（S 续） | 中文释义 | 原书页码 |
| --- | --- | --- |
| SGLang ／ operator fusion | SGLang／算子融合 | 331 |
| SGLang ／ parallelism strategies | SGLang／并行策略 | 337 |
| SGLang ／ PD disaggregation, with Mooncake | SGLang／使用 Mooncake 的 PD 分离 | 350, 351 |
| SGLang ／ Pipeline Parallelism | SGLang／流水线并行 | 339 |
| SGLang ／ prefill/decode (PD) disaggregation | SGLang／prefill/decode（PD）分离 | 334, 335 |
| SGLang ／ prerequisites | SGLang／前置条件 | 320 |
| SGLang ／ RadixAttention | SGLang／RadixAttention | 326–328 |
| SGLang ／ router-based distributed architecture | SGLang／基于路由器的分布式架构 | 332, 333 |
| SGLang ／ session affinity, testing | SGLang／测试会话亲和性 | 351, 352 |
| SGLang ／ speculative decoding | SGLang／推测解码 | 347 |
| SGLang ／ Tensor Parallelism | SGLang／张量并行 | 338 |
| SGLang ／ XGrammar | SGLang／XGrammar | 329, 330 |
| SGLang ／ zero-overhead scheduler | SGLang／零开销调度器 | 331, 332 |
| SGLang Runtime (SRT) | SGLang 运行时（SRT） | 324 |
| SGLang model gateway ／ architecture | SGLang 模型网关／架构 | 333 |
| SIMD execution units | SIMD 执行单元 | 85 |
| SIMT (Single Instruction, Multiple Thread | SIMT（单指令、多线程；原索引缺右括号） | 82 |
| SIMT, over SIMD ／ branch divergence | SIMT 相较 SIMD／分支分歧 | 83 |
| SIMT, over SIMD ／ data alignment | SIMT 相较 SIMD／数据对齐 | 83 |
| SIMT, over SIMD ／ dynamic grouping | SIMT 相较 SIMD／动态分组 | 83 |
| SIMT, over SIMD ／ programming model | SIMT 相较 SIMD／编程模型 | 83 |
| SLURM ／ architecture | SLURM／架构 | 367 |
| SLURM ／ common issues, troubleshooting | SLURM／常见问题排查 | 394, 395 |
| SLURM ／ distributed training, profiling | SLURM／分布式训练性能分析 | 392, 393 |
| SLURM ／ environment variables | SLURM／环境变量 | 373–375 |
| SLURM ／ for AI training | SLURM／用于 AI 训练 | 366 |
| SLURM ／ job monitoring | SLURM／作业监控 | 390 |
| SLURM ／ logging and output | SLURM／日志记录与输出 | 391 |
| SLURM ／ multi-node cluster, simulating | SLURM／模拟多节点集群 | 369 |
| SLURM ／ setting up, for multi-GPU training | SLURM／配置多 GPU 训练 | 368 |
| SLURM ／ setup and verification | SLURM／配置与验证 | 370 |
| SLURM ／ useful links | SLURM／有用链接 | 396 |
| SLURM ／ with DDP | SLURM／与 DDP 配合使用 | 377–379 |
| SLURM ／ with DeepSpeed | SLURM／与 DeepSpeed 配合使用 | 380–383 |
| SLURM ／ with FSDP | SLURM／与 FSDP 配合使用 | 379, 380 |
| SLURM ／ with Megatron-LM | SLURM／与 Megatron-LM 配合使用 | 383–387 |
| SLURM, best practices ／ checkpointing strategy | SLURM 最佳实践／检查点策略 | 393 |
| SLURM, best practices ／ failures, handling | SLURM 最佳实践／处理故障 | 394 |
| SLURM, best practices ／ resource allocation | SLURM 最佳实践／资源分配 | 393 |
| SPMD (Single Program, Multiple Data) | SPMD（单程序、多数据） | 81, 82, 294 |
| SPMD (Single Program, Multiple Data) ／ in distributed training | SPMD／用于分布式训练 | 85 |
| Scaffold | Scaffold | 484 |
| Scatter | 分发 | 43 |
| Scheduler | 调度器 | 292, 325 |
| Sequence Parallelism | 序列并行 | 89, 92, 231–233, 479 |
| Sharded Data Parallelism (FSDP/ZeRO) | 分片数据并行（FSDP/ZeRO） | 89–91 |
| Sparse Core | 稀疏核心 | 73–75 |
| SuperPOD | SuperPOD | 70, 76 |
| salloc command | salloc 命令 | 388 |
| sbatch ／ for batch submission | sbatch／用于批处理提交 | 372, 373 |
| scale compute | 扩展计算能力 | 59 |
| scale memory | 扩展内存 | 59 |
| scale storage | 扩展存储 | 59 |
| scaling efficiency | 扩展效率 | 454 |
| scheduler-executor-worker pattern | 调度器—执行器—工作进程模式 | 292 |
| sequence length | 序列长度 | 233 |
| serving | 模型服务 | 21 |
| shortest-queue policy | 最短队列策略 | 345 |
| single-GPU baseline | 单 GPU 基线 | 182 |
| single-GPU memory bandwidth ／ measuring | 单 GPU 显存带宽／测量 | 99, 100 |
| single-node DDP ／ setting up | 单节点 DDP／配置 | 118 |
| slurmctld | slurmctld | 367 |
| slurmd | slurmd | 367 |
| slurmdbd | slurmdbd | 367 |
| speculative decoding | 推测解码 | 347 |
| spot instances | 竞价实例 | 416 |
| squeue | squeue | 390 |
| srun ／ for interactive execution | srun／用于交互式执行 | 371, 372 |
| state sharding | 状态分片 | 217, 228 |
| state sharding ／ versus computation sharding | 状态分片／与计算分片比较 | 228, 229 |
| structured logging | 结构化日志 | 415 |
| systolic arrays | 脉动阵列 | 73 |

<!-- PDF page 557 -->

## T

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| T5 (FLAN-T5) | T5（FLAN-T5） | 182 |
| TPU 8t workloads | TPU 8t 工作负载 | 75 |
| TPU 8t/8i | TPU 8t/8i | 73 |
| TPU Pod ／ architecture | TPU Pod／架构 | 73 |
| TPU7x/Ironwood | TPU7x/Ironwood | 73 |
| Tensor Cores | 张量核心 | 71 |
| Tensor Parallelism (TP) | 张量并行（TP） | 89, 92, 95, 228–230, 293, 294, 337, 338, 341 |
| Tensor Parallelism (TP) ／ benefits | 张量并行／优势 | 294 |
| Tensor Parallelism (TP) ／ usage | 张量并行／用法 | 295 |
| Tensor Processing Unit (TPU) | 张量处理器（TPU） | 72 |
| Tensor Processing Unit (TPU) ／ architecture | TPU／架构 | 73 |
| Tensor Processing Unit (TPU) ／ generations | TPU／代际 | 73 |
| Tensor Processing Unit (TPU) ／ programming model | TPU／编程模型 | 75 |
| Tensor Processing Unit (TPU) ／ significance | TPU／意义 | 72 |
| Tensor Processing Unit (TPU) ／ Sparse Core | TPU／稀疏核心 | 75 |
| Tensor Processing Unit (TPU) ／ versus Graphics Processing Unit (GPU) | TPU／与图形处理器（GPU）比较 | 74, 75 |
| TensorFlow through XLA | 通过 XLA 使用 TensorFlow | 73 |
| Through Pascal (2016) | 直至 Pascal（2016） | 69 |
| Time to First Token (TTFT) | 首 token 延迟（TTFT） | 462 |
| Tokenizer | 分词器 | 324 |
| Tokens per Second (TPS) | 每秒 token 数（TPS） | 462 |
| Torch Distributed Elastic (TDE) | Torch Distributed Elastic（TDE） | 160 |
| Torchcomms | Torchcomms | 478 |
| Trainium | Trainium | 79 |
| Trainium2 | Trainium2 | 76 |
| Transformer Engine | Transformer Engine | 71 |
| Trillium | Trillium | 73 |
| text generation process | 文本生成过程 | 279 |
| text generation process ／ decode | 文本生成过程／decode | 281–283 |
| text generation process ／ prefill | 文本生成过程／prefill | 280 |
| thread | 线程 | 82 |
| throughput | 吞吐量 | 62 |
| top-k sparsification | top-k 稀疏化 | 490 |
| torch.profiler.profile ／ using, for DDP analysis | torch.profiler.profile／用于 DDP 分析 | 141–143 |
| torchrun | torchrun | 126 |
| torchrun ／ using | torchrun／使用 | 118–120 |
| traffic shifting | 流量转移 | 413 |
| training | 训练 | 20, 267 |
| training NPUs ／ versus inference NPUs | 训练 NPU／与推理 NPU 比较 | 77 |
| training benchmarking | 训练基准测试 | 454 |
| training benchmarking ／ bottleneck analysis, scaling | 训练基准测试／扩展中的瓶颈分析 | 460 |
| training benchmarking ／ custom training benchmark | 训练基准测试／自定义训练基准测试 | 457 |
| training benchmarking ／ distributed training accuracy, validating | 训练基准测试／验证分布式训练准确性 | 458, 459 |
| training benchmarking ／ key training metrics | 训练基准测试／关键训练指标 | 455 |
| training benchmarking ／ network and communication profiling | 训练基准测试／网络与通信性能分析 | 459, 460 |
| training benchmarking ／ scaling efficiency, measuring | 训练基准测试／测量扩展效率 | 458 |
| training stage | 训练阶段 | 13–16 |
| training strategy decision tree | 训练策略决策树 | 91, 92 |
| training strategy decision tree ／ considerations | 训练策略决策树／考量因素 | 94 |
| tree AllReduce | 树形 AllReduce | 115, 116 |

## V

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| Volta and Ampere (2017-2020) | Volta 与 Ampere（2017–2020） | 69 |
| v5e/v5p | v5e/v5p | 73 |
| vLLM | vLLM | 268 |
| vLLM ／ architecture | vLLM／架构 | 292, 293 |
| vLLM ／ basic setup, with Tensor Parallelism | vLLM／使用张量并行的基本配置 | 306 |
| vLLM ／ conda, used for installation | vLLM／使用 conda 安装 | 273 |
| vLLM ／ custom chunked prefill configuration | vLLM／自定义分块 prefill 配置 | 307 |
| vLLM ／ deploying, on k3d | vLLM／部署到 k3d | 421–423 |
| vLLM ／ deployment modes, for data parallelism | vLLM／数据并行部署模式 | 296, 297 |
| vLLM ／ Docker setup | vLLM／Docker 配置 | 268–272 |
| vLLM ／ installation | vLLM／安装 | 268 |
| vLLM ／ multi-node, with TP and PP | vLLM／使用 TP 与 PP 的多节点部署 | 306 |
| vLLM ／ offline inference | vLLM／离线推理 | 274 |
| vLLM ／ online inference | vLLM／在线推理 | 275 |
| vLLM ／ parallelism strategies | vLLM／并行策略 | 293 |
| vLLM ／ pip, used for installation | vLLM／使用 pip 安装 | 273 |
| vLLM ／ prerequisites | vLLM／前置条件 | 268 |
| vLLM ／ profiling, with Nsight Systems | vLLM／使用 Nsight Systems 分析性能 | 308 |
| vLLM ／ uv, used for installation | vLLM／使用 uv 安装 | 272 |
| vLLM production-stack | vLLM production-stack | 431 |

<!-- PDF page 558 -->

| 原索引条目（V 续） | 中文释义 | 原书页码 |
| --- | --- | --- |
| von Neumann architecture | 冯·诺依曼架构 | 64 |

## W

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| Wan2.2 | Wan2.2 | 176 |
| warp | 线程束 | 82 |
| warp execution | 线程束执行 | 82 |
| weighted balancing | 加权均衡 | 412 |
| well-lit paths | 成熟部署路径（well-lit paths） | 435 |
| workers | 工作进程 | 293 |
| workload distribution | 工作负载分布 | 489 |
| wrap policy | 包装策略 | 184 |

## X

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| XGrammar | XGrammar | 326, 329 |
| XGrammar ／ structured output decoding | XGrammar／结构化输出解码 | 329, 330 |
| XLA (Accelerated Linear Algebra) | XLA（加速线性代数） | 75 |

## Z

| 原索引条目 | 中文释义 | 原书页码 |
| --- | --- | --- |
| ZeRO | ZeRO | 202 |
| ZeRO++ | ZeRO++ | 226–228 |
| ZeRO-1 | ZeRO-1 | 218–220 |
| ZeRO-2 | ZeRO-2 | 220, 221 |
| ZeRO-3 | ZeRO-3 | 221 |
| ZeRO-Infinity | ZeRO-Infinity | 223–225 |
| ZeRO-Offload | ZeRO-Offload | 222 |
| zero-overhead scheduler | 零开销调度器 | 319, 326, 331 |

<!-- PDF page 559 -->

<!-- 原 PDF 此页为空白；已渲染并实际目视确认。 -->

<!-- PDF page 560 -->

<!-- 原 PDF 此页为空白；已渲染并实际目视确认。 -->

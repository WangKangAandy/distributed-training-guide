<!-- PDF page 32 -->

# 前言

大型 AI 模型如今已达到数十亿甚至数万亿参数。训练并为这些模型提供服务，已不再是单张 GPU 的任务，而是一个分布式系统问题。你往往需要在同一周内同时考虑 GPU 内存、高速互连、集合通信、作业调度器、推理批处理和生产环境可观测性。很多资料能把其中某一层讲清楚：这里介绍训练框架，那里介绍推理引擎，另一处则提供 Kubernetes 指南。一直缺少的是一条贯穿分布式训练、推理和生产服务的完整路径，并配有能在你自己的硬件上执行的代码。

本书提供的就是这条路径。通过完整的动手代码示例，它带你从零构建分布式 AI 系统，涵盖分布式训练、推理和生产服务。目标不是记住 API，而是建立直觉：为什么梯度同步会挂起，什么时候 FSDP 优于 DDP，PagedAttention 如何改变服务的成本效益，以及调优前应该进行哪些性能分析。如果按章节完成示例，你将能够把工作负载从单张 GPU 扩展到多节点集群，并部署速度更快、更节省内存、更易于运维的推理系统。框架会不断演进，而本书介绍的系统模式会长期适用。

## 本书面向哪些读者

本书面向需要大规模训练或服务大型 AI 模型的 ML 工程师、AI 研究人员和 DevOps 工程师。平台工程师、HPC 集群管理员和云架构师也可以通过本书提升技能。开始学习前，需要具备 Python 和 PyTorch 基础知识。了解分布式系统、集群调度器或容器编排会有帮助，但不是必需条件；本书会从资源估算、数据准备和硬件基础开始，循序渐进地介绍这些概念。

## 本书涵盖哪些内容

[第 1 章《现代分布式 AI 简介》](chapter-01.zh-CN.md)介绍资源估算、数据准备，以及你的第一个 PyTorch 分布式训练示例。

[第 2 章《GPU 硬件、网络与并行策略》](chapter-02.zh-CN.md)介绍 GPU 架构、高速互连，以及本书后续章节使用的并行策略。

<!-- PDF page 33 -->

[第 3 章《使用 PyTorch DDP 进行分布式训练》](chapter-03.zh-CN.md)介绍单节点和多节点集群上的数据并行，包括调试和性能调优。

[第 4 章《使用 Fully Sharded Data Parallel（FSDP）进行扩展》](chapter-04.zh-CN.md)介绍参数分片、混合分片和检查点，以实现节省内存的训练。

[第 5 章《超越状态分片：DeepSpeed 与 Megatron》](chapter-05.zh-CN.md)介绍 DeepSpeed ZeRO 优化、Megatron 风格的张量并行、流水线并行和专家并行，以及何时选择各个框架。

[第 6 章《分布式推理与 vLLM》](chapter-06.zh-CN.md)介绍推理基础、PagedAttention、连续批处理，以及服务中的张量并行和专家并行。

[第 7 章《使用 SGLang 进行跨请求优化》](chapter-07.zh-CN.md)探讨结构化生成、RadixAttention，以及基于路由器的服务优化。

[第 8 章《使用 SLURM 运行分布式训练》](chapter-08.zh-CN.md)展示如何在 HPC 集群上启动和管理多节点训练作业。

[第 9 章《生产环境 LLM 服务栈》](chapter-09.zh-CN.md)利用 Kubernetes、GPU 调度、路由和可观测性构建完整的服务栈。

[第 10 章《分布式基准测试与性能优化》](chapter-10.zh-CN.md)介绍基准测试方法、性能分析工具和系统化性能调优。

[第 11 章《分布式 AI 的演进》](chapter-11.zh-CN.md)概览 MoE 架构、边缘与云协同以及未来方向等新趋势。

## 如何充分利用本书

运行大多数示例需要一台至少配有一张 NVIDIA GPU 的机器；后续分布式训练和推理章节会使用多 GPU 和多节点配置。全书主要使用 Linux 环境，所有代码示例均使用 Python 和 PyTorch。熟悉命令行、虚拟环境和基本深度学习概念（模型、优化器、损失函数）将帮助你更快上手。

我们建议克隆示例代码仓库，并按顺序完成各章练习。前面章节建立的硬件和并行概念，是后续章节的基础。如果无法使用本地 GPU，可以用提供多张 GPU 的云端 Notebook（例如 Kaggle）完成部分练习，具体说明见[第 1 章](chapter-01.zh-CN.md)。对于集群相关章节，理想条件是具备 SLURM 环境或带 GPU 节点的本地 Kubernetes 集群，但理解启动模式和配置并不严格要求具备这些环境。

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

![原书随书权益图](../assets/original/page-036-image-01.png)

图中文字对照：

| 权益 | 说明 |
| --- | --- |
| 无 DRM 的 PDF 版本（DRM-Free PDF Version） | 下载本书不受 DRM 限制的 PDF 和 ePub 副本。 |
| Packt Library 的 7 天访问权限（7-Day Packt Library Access） | 7 天内不限量访问 8,000 多本图书和视频，无须信用卡。仅适用于首次试用 Packt+ 的用户。 |
| 新一代阅读器访问权限（Next-Gen Reader Access） | 在 Packt Reader 上阅读本书，支持进度同步、深色模式和笔记功能。 |

### 如何解锁

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按页面步骤操作。

<!-- PDF page 37 -->

![原书权益解锁二维码](../assets/original/page-037-image-01.png)

![立即解锁（UNLOCK NOW）](../assets/original/page-037-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

## 分享你的看法

读完《Distributed AI Systems》后，我们希望听到你的看法！扫描下方二维码，直接进入本书的 Amazon 评论页面并分享反馈。

![原书 Amazon 评价页面二维码](../assets/original/page-037-image-03.png)

<https://packt.link/r/1807301710>

你的评论对我们和技术社区都很重要，有助于我们确保提供优质内容。

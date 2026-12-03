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

![图 9.1：生产环境 LLM 服务架构](../assets/original/page-446-image-01.png)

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

![图 9.2：面向 LLM 服务的 Kubernetes 原语](../assets/original/page-455-image-01.png)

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

![图 9.3：k3d GPU 集群架构](../assets/original/page-457-image-01.png)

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

![图 9.4：kubectl describe nodes](../assets/original/page-458-image-01.png)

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

![图 9.5：vLLM Pod 日志](../assets/original/page-459-image-01.png)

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

![图 9.6：Kubernetes 部署返回的 vLLM 响应](../assets/original/page-460-image-01.png)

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

![图 9.7：多模型路由架构](../assets/original/page-462-image-01.png)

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

![图 9.8：多引擎路由架构](../assets/original/page-466-image-01.png)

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

![图 9.9：Kubernetes 上的 llm-d 部署架构](../assets/original/page-470-image-01.png)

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

![图 9.10：llm-d 多模型服务架构](../assets/original/page-474-image-01.png)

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

![本书资源解锁二维码](../assets/original/page-487-image-01.png)

![原书资源解锁按钮：立即解锁（UNLOCK NOW）](../assets/original/page-487-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

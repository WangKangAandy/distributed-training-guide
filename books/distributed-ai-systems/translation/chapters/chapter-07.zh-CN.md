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

![图 7.1（保留原图英文标注）](../assets/original/page-361-image-01.png)

**图 7.1：SGLang 架构。**

图 7.1 展示了请求流经 SGLang 的过程。客户端可以是使用原生解释器的 SGLang 程序，也可以是标准 HTTP 客户端；它们先将请求发送到作为入口的 API Server。随后 SGLang Runtime（SRT）通过一系列组件处理请求。Tokenizer 将输入文本转换成模型可处理的数字 token。Request Queue 缓冲这些已经 token 化的请求，管理并发，并为组成 batch 做准备。

<!-- PDF page 362 -->

Scheduler 是 SGLang 智能调度的核心：它合理地组织 batch，优先处理可以通过 RadixAttention 复用 KV cache 的任务，并通过将 CPU 工作与 GPU 计算重叠，实现零开销调度。GPU Workers 执行真正的模型推理；既可以组成张量并行组，让多个 worker 协同处理一个请求，也可以作为独立 worker 进行数据并行。最后，Detokenizer 将生成的 token 转换为人类可读文本，响应经 API Server 返回客户端。

对于分布式部署，SGLang 在 API Server 之上增加 Router 层，也称为 Model Gateway。Router 将请求分发到多个 SRT 实例，并保持会话亲和性：同一对话的请求被发送到同一个 worker，以保留 KV cache 的局部性。Router 包含负责 worker 管理、负载监测和健康检查的 control plane，以及实现各种负载均衡策略的 data plane。

它与 vLLM 的架构差异在于优化重点。vLLM 使用 scheduler-executor-worker 模式优化请求内部效率：通过 PagedAttention 管理内存，通过模型并行处理大型模型。SGLang 还通过 RadixAttention 和感知缓存的调度来优化请求之间的效率。两个系统都支持用于模型并行的 TP、PP 和 EP；当模型能够装入单个 worker 时，SGLang 还把请求级路由作为补充的扩展手段。

![图 7.2（保留原图英文标注）](../assets/original/page-362-image-01.png)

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

![图 7.3（保留原图英文标注）](../assets/original/page-364-image-01.png)

**图 7.3：RadixAttention 的前缀共享。**

图 7.3 展示 RadixAttention 如何跨请求共享 KV cache。假设三个请求使用共同的 system prompt：`You are helpful. What is Python?`、`You are helpful. Explain ML.` 和 `You are helpful. Write code.`。Radix tree 只存储一份共同前缀 `You are helpful. `（绿色节点），每个请求独有的后缀分别存储（黄色节点）。

前缀 `You are helpful. ` 的 KV cache 只计算一次，供三个请求共享；各个独有后缀则分别计算。共享同一前缀的请求越多，节省的资源就越多。

性能收益显著，但取决于工作负载特征。对于有较长共享前缀的负载，例如 system prompt、few-shot 示例和多轮对话，RadixAttention 最多可减少 90% 的 prefill 计算。对于不共享前缀的负载，例如独有 prompt 或单轮交互，收益很小。因为共享前缀只存一份、而非每个请求各存一份，内存效率也会提高。缓存命中请求的延迟可降低到原来的约二分之一至三分之一。每个请求占用的内存减少后，还能使用更大的 batch，从而提高吞吐量。

SGLang 的调度器能够感知 radix cache，并据此优化 batch 的组织方式。在选择下一个要运行的 batch 时，调度器根据请求的最长匹配前缀长度排序，优先处理共享前缀更长的请求，以尽可能提高缓存命中率和 GPU 利用率。

<!-- PDF page 365 -->

缓存也与会话亲和性结合使用。当同一个会话的请求被路由到同一个 worker 时，该 worker 上的 radix tree 会积累对话历史。后续消息可以复用先前轮次缓存的 KV，从而大幅降低多轮交互的延迟。不过，当对话越来越长、内存被填满时，会发生什么？

![图 7.4（保留原图英文标注）](../assets/original/page-365-image-01.png)

**图 7.4：RadixAttention 树的演化与 LRU 淘汰（1）。来源：Zheng 等，2023 年。**

图 7.4、7.5 和 7.6 展示一棵 radix tree 从初始到成熟的生命周期。面板（1）中树为空，还没有请求到达。面板（2）显示第一个聊天会话：`You are a helpful assistant. User: Hello! Assistant: Hi!` 成为一个节点。面板（3）中，后续消息延长这一对话时，树会重组：原有内容拆分为共享前缀节点和承载后续 `User: Solve this problem...` 的新分支。

更多用户到来后，树的作用才真正显现。面板（4）显示多个聊天会话都以 `You are a helpful assistant.` 开头，并从同一个共享前缀节点分支。一个用户问 `Hello!`，另一个问 `What can you do?`，第三个则提出其他问题。System prompt 只保存一次，由所有会话共享。

![图 7.5（保留原图英文标注）](../assets/original/page-365-image-02.png)

**图 7.5：RadixAttention 树的演化与 LRU 淘汰（2）。来源：Zheng 等，2023 年。**

但内存是有限的。面板（5）、（8）和（9）展示了内存压力下的情况。当新请求需要空间时，SGLang 的 LRU（Least Recently Used，最近最少使用）策略开始发挥作用。面板（5）中，较旧且不活跃的对话节点（c）被淘汰，以橙色虚线框和 `X` 标记，为 `Write a story...` 腾出空间。

<!-- PDF page 366 -->

![图 7.6（保留原图英文标注）](../assets/original/page-366-image-01.png)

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

![图 7.7：串行调度器与零开销调度器](../assets/original/page-368-image-01.png)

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

SGLang 最强大的分布式模式之一是 prefill/decode（PD）disaggregation。现代服务技术栈中也存在同样的拆分方式：DistServe 和 Mooncake 较早介绍了这一设计；vLLM 和 NVIDIA Dynamo 也提供类似模式。背后的动机是共通的。回顾[第 6 章](chapter-06.zh-CN.md)：prefill 并行处理整个 prompt，受计算能力限制；decode 一次生成一个 token，受内存带宽限制。这两个阶段的资源需求根本不同。

![图 7.8：Prefill 与 decode 的资源利用率](../assets/original/page-371-image-01.png)

**图 7.8：Prefill 与 decode 的资源利用率。**

图 7.8 说明了分离为何合理。Prefill 并行处理大量 token，计算利用率很高（85%），但内存带宽利用率中等（40%）。Decode 一次生成一个 token，计算利用率较低（25%），却因反复加载 KV cache 而具有很高的内存带宽利用率（90%）。

<!-- PDF page 372 -->

这两种相反的资源使用特征意味着：在同一硬件上混合运行两个阶段，会导致利用率不理想——任何时刻，总有计算能力或内存带宽未得到充分利用。

统一系统中，prefill 与 decode 争用相同资源。耗时很长的 prefill 可能阻塞 decode worker，导致等待 token 的用户遇到延迟尖峰。在数据并行部署中，一个 worker 可能执行 prefill，而另一个执行 decode，从而使延迟不一致。

PD disaggregation 通过完全分离工作负载来解决这个问题。专门的 prefill worker 负责初始 prompt 处理，并针对计算吞吐量优化；专门的 decode worker 负责 token 生成，并针对低延迟优化。路由器先将新请求发给 prefill worker，再把 KV cache 传给 decode worker 进行生成。

这与 vLLM 的 pipeline parallelism（PP）有本质区别。PP 将模型层拆分到不同 stage，要求 stage 之间严格同步——每个 stage 都必须等待前一个 stage。PD disaggregation 拆分的是工作负载类型，而不是模型层，因此可独立扩展而不产生同步开销。

### PD disaggregation 架构

PD disaggregation 的数据流涉及控制平面和数据平面，两者均由路由器编排。

![图 7.9：PD disaggregation 架构](../assets/original/page-372-image-01.png)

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

![图 7.10：基于路由器的多节点部署](../assets/original/page-380-image-01.png)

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

几项实用优化适用于各种部署模式。通信方面，将张量并行保持在 NVLink 域内，并根据网络正确配置 NCCL（`NCCL_IB_DISABLE=0`、`NCCL_IB_GID_INDEX=3`、`NCCL_SOCKET_IFNAME=ib0`）。内存效率方面，对长上下文工作负载启用分块 prefill（`--enable-chunked-prefill` 配合 `--max-num-batched-tokens`）：将长提示拆成较小的块，与 decode 操作交错执行，避免内存峰值和流水线气泡（参见[第 6 章](chapter-06.zh-CN.md)“通过分块 prefill 使流水线更平稳”一节）。使用 FP8 或 INT4/AWQ 量化可以减少内存占用，并可能提升吞吐量。对于延迟敏感的工作负载，使用缓存感知路由和推测解码；对于吞吐量敏感的工作负载，扩展数据并行，并启用所有重叠选项（`--tp-comm-overlap`、`--enable-two-batch-overlap`）。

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

![获取本书 PDF 版本及更多资源的二维码](../assets/original/page-400-image-01.png)

![立即解锁（UNLOCK NOW）按钮](../assets/original/page-400-image-02.png)

注意：请准备好发票。直接从 Packt 购买的读者无需提供发票。

<!-- PDF page 401 -->

<!-- 原 PDF 第 401 页为空白页，无正文、图表或练习内容。 -->



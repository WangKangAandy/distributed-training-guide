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

![图6.1：仅解码器 Transformer](../assets/original/page-314-image-01.png)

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

![原书注意力公式：Q与K转置的乘积除以根号dk，经softmax后乘以V](../assets/original/page-315-image-01.png)

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{Q\times K^T}{\sqrt{d_k}}\right)\times V
$$

上式中，Attention 为注意力，softmax 为归一化指数函数，$K^T$ 为 $K$ 的转置，$d_k$ 为键向量的维度。

$Q\times K^T$ 项计算所有 token 对之间的相似度分数，即此前的每个 token 与当前 token 有多大关联。softmax 将这些分数归一化为概率分布，再用所得结果对 Value 向量加权。缩放因子 $\sqrt{d_k}$ 防止点积过大，否则会将 softmax 推入梯度消失的区域。

![原书行内缩放因子：根号dk](../assets/original/page-315-image-02.png)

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

![图6.2：输入形状](../assets/original/page-316-image-01.png)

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

![图 6.3：Prefill 阶段](../assets/original/page-318-image-01.png)

图 6.3：Prefill 阶段。

图中中文说明：输入 $X_0$ 的形状为 $B\times L_2\times D$，经 $W_q$、$W_k$、$W_v$ 三个投影得到 Q、K、V；在“第 1 个头——自注意力”区域，Q 与 K 的转置计算注意力，得到形状为 $B\times L_2\times L_2$ 的 A，再经 $A\times V$ 得到 Z。图上方标出 $Y_0$，形状为 $B\times1\times D$。图中注意力框原样写为 $\operatorname{softmax}(Q\times K^T/\sqrt{d_k})+MASK$。

补充图内标签：$W_q:D\times D_q$，$W_k:D\times D_k$，$W_v:D\times D_v$；$Q:B\times L_2\times D_q$，$K:B\times L_2\times D_k$，$V:B\times L_2\times D_v$；$Z:B\times L_2\times D_v$。MASK＝掩码，softmax＝归一化指数函数；省略号表示后续处理。

> 译注（原图疑点）：图 6.3、6.4 和 6.6 均把 `+ MASK` 画在 softmax 括号之外；保留原图及其表达，不在译文中默改。

### Decode 阶段及其低效之处

prefill 完成后，模型进入 **decode（解码）** 阶段。此时以自回归循环逐个生成 token：生成 token $Y_0$，将其作为输入反馈给模型，生成 $Y_1$，以此类推，直到遇到序列结束 token 或达到最大长度。

<!-- PDF page 319 -->

考虑在提示词之后生成第一个新 token 的情形。查询投影的输入是 $X_1=Y_0$（新生成的 token），但要让注意力正确工作，Key 和 Value 投影需要完整上下文——把原提示词 $X_0$ 与新 token $X_1$ 拼接起来，得到形状为 $B\times(L_2+1)\times D$ 的输入。

![图 6.4：不使用 KV cache 的解码](../assets/original/page-319-image-01.png)

图 6.4：不使用 KV cache 的解码。

图中中文说明：左侧仅将新 token $X_1$ 输入查询投影，得到 $B\times1\times D_q$ 的 Q；中间和右侧则用拼接后的 $\hat X=[X_0,X_1]$ 重新计算全部 K、V。注意力 A 的形状为 $B\times1\times(L_2+1)$，经 $A\times V$ 得到 Z，并在上方输出 $Y_1$。

补充图内标签：Head 1 - Self-Attention＝第 1 个头——自注意力；$W_q:D\times D_q$、$W_k:D\times D_k$、$W_v:D\times D_v$；$X_1:B\times1\times D$；$\hat X:B\times(L_2+1)\times D$；$K:B\times(L_2+1)\times D_k$、$V:B\times(L_2+1)\times D_v$；$Z:B\times1\times D_v$，$Y_1:B\times1\times D$。注意力框为 $\operatorname{softmax}(Q\times K^T/\sqrt{d_k})+MASK$，MASK＝掩码；省略号表示后续处理。

<!-- PDF page 320 -->

图 6.4 展示了这种朴素方法。查询需要关注截至当前的完整上下文。例如，假设提示词 $X_0$ 是“Time flies”，$Y_0$ 是“like”，我们就用“like”查询上下文“Time flies like”，预测下一个 token，可能是“an”。接下来，用“an”查询“Time flies like an”，得到“arrow”。该过程不断继续：每一个新生成的 token 都必须关注此前所有 token（包括原提示词和此前生成的全部 token），以保持上下文并生成连贯文本。然而，每一步都需要重新计算整个序列历史的 Key 和 Value 向量，尽管其中大部分计算已在先前步骤中完成。

从上图很容易看出，低效之处在于我们需要构造 $\hat X=[X_0,X_1]$ 并将它与 $W_K$ 和 $W_V$ 相乘，尽管 $X_0$ 部分早已在 prefill 阶段与这些权重矩阵相乘。每一步生成都会发生这种重复，需要在整个 Transformer 层堆栈中重新计算此前所有 token 的 Key 和 Value 向量。

不使用缓存时，这种朴素方法每一步的时间复杂度为 $O(L_{\text{total}}^2)$，其中 $L_{\text{total}}$ 是包含提示词和生成 token 的总序列长度 $L_2+L_t$。对于长序列，其计算开销将难以承受。

### KV cache 解决方案

KV cache 保存此前已处理 token 的预计算 Key 和 Value 向量，从而解决这一低效问题。只要缓存此前的结果，就可以直接使用 $X_1$ 作为计算 K 和 V 的输入，而无需拼接后重新计算。以 Key 向量为例，我们只计算形状为 $B\times1\times D_{qk}$ 的 $K_{\text{new}}$，时间复杂度便会大幅降低。

![图 6.5：KV cache 随每一步解码而增长](../assets/original/page-320-image-01.png)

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

![图 6.6：使用 KV cache 的解码](../assets/original/page-322-image-01.png)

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

![图 6.7：KV cache 内存碎片化](../assets/original/page-324-image-01.png)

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

![缓存 K、V 的形状原式](../assets/original/page-325-image-01.png)

$$
K_{\mathrm{cached}},V_{\mathrm{cached}}\in\mathbb{R}^{B\times(L_2+t)_{\max}\times D_{qk/v}}
$$

公式说明：批内各请求的缓存都按最大上下文长度表示，最后一维分别对应键或值的向量维数。

解码步骤的注意力分数计算如下：

![解码注意力原式](../assets/original/page-325-image-02.png)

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

![图 6.8：PagedAttention 的分块内存](../assets/original/page-326-image-01.png)

图 6.8：PagedAttention 的分块内存。

图中中文说明：上方为块池，黄色的块 0、1、5 表示空闲块；蓝色块 2 由活跃的请求 2 使用；绿色块 3、4 由活跃的请求 3 使用。已完成的请求 1 以灰色虚线表示，其块 0、1 沿箭头归还块池。右侧文字为“无碎片化：释放的块立即返回池中”；finished, blocks returned＝已完成，块已归还；active＝活跃。

图 6.8 展示了这种分块方法。顶部的块池包含所有可用块。请求 1 已完成，其块（块 0、块 1）归还池中，显示为空闲状态（黄色）。请求 2 使用块 2，请求 3 使用块 3 和块 4。与连续分配不同，请求 1 完成后，其块立即可供任何新请求使用，与请求大小无关。需要 3 个块的新请求可以获取块 0、块 1 和块 5，无需这些块相邻。

### 消除填充 FLOPs

一旦采用块，注意力计算的遍历语义就发生根本变化。这是分块设计的关键结果，并非另一项额外优化。使用分块存储后，注意力计算不再假定 KV cache 是从位置 1 到 $(L_2+t)_{\max}$ 的连续序列，而是遍历块表；不存在的 token 根本没有对应的块。

<!-- PDF page 327 -->

![图 6.9：填充与 PagedAttention 对比](../assets/original/page-327-image-01.png)

图 6.9：填充与 PagedAttention 对比。

图中中文说明：左侧传统批处理将长度为 4、7、3 的三个请求全部补齐到 7，灰色 PAD 是填充位置，红色标注为“浪费：7/21 个位置（33%）”；右侧 PagedAttention 仅显示实际 token，绿色标注为“无浪费：14/14 个位置（效率 100%）”。Traditional Batching＝传统批处理；Req 1/2/3＝请求 1/2/3；Compute＝计算；14 actual tokens＝14 个实际 token；4/7/3 tokens＝4/7/3 个 token。

图 6.9 对比了这两种方法。在传统批处理（左侧）中，长度分别为 4、7、3 个 token 的三个请求都必须填充到最大长度 7。注意力内核计算全部 21 个位置（$7\times3$），但只有 14 个位置包含实际 token——7 个位置（33%）浪费在填充上。使用 PagedAttention（右侧）时，每个请求的注意力计算只访问实际 token。没有填充，因此全部 FLOPs 都用于有意义的计算。

解码期间，请求 $i$ 的注意力计算只遍历其块表列出的块。

![PagedAttention 按块计算注意力原式](../assets/original/page-327-image-02.png)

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

![图 6.10：vLLM 的调度器—执行器—工作进程架构](../assets/original/page-329-image-01.png)

图 6.10：vLLM 的调度器—执行器—工作进程架构。

图中中文说明：顶部 Scheduler（调度器）向中间的 Executor（执行器）下达任务；Executor 再连接底部的 Worker 0（工作进程 0，GPU 0）、Worker 1（工作进程 1，GPU 1）直至 Worker N（工作进程 N，GPU N）。箭头展示从调度到协调再到设备计算的层级关系。

**Scheduler** 位于层级顶端。它接收传入请求，依据可用内存和调度策略将请求组成批次，并决定每次迭代处理哪些请求。调度器实现了连续批处理——一种 Orca 风格的模式：在同一批次中接纳新请求、移除已完成请求，而不必等所有序列全部完成。这种动态调度最大化 GPU 利用率。

**Executor** 是调度器与实际计算资源之间的协调层。它管理工作进程池，将高层调度决策转换为分布式命令。vLLM 根据部署场景支持多种执行器后端：针对小模型的简单单 GPU 执行器，以及多进程

<!-- PDF page 330 -->

执行器用于单节点多 GPU 推理，另有基于 Ray 的执行器用于跨多个节点的分布式推理。执行器向所有工作进程广播命令，并收集它们的结果。

工作进程（Worker）是计算单元，每个工作进程都关联一块 GPU（或其他加速器）。工作进程持有一份模型权重分片，管理其本地 KV 缓存，并执行实际的前向传播。在张量并行配置下，工作进程通过 NCCL 协调，执行 all-reduce 等集合操作。每个工作进程运行相同的模型代码，但会根据并行策略处理不同的数据或模型分片。

这种架构使 vLLM 能够从单块 GPU 扩展到分布在多个节点上的数百块 GPU，同时保持相同的编程模型。

### vLLM 并行策略概览

![图 6.11：vLLM 中的并行策略](../assets/original/page-330-image-01.png)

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

![图 6.12：流水线气泡](../assets/original/page-335-image-01.png)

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

![图 6.13：MoE 架构](../assets/original/page-337-image-01.png)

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

![Deep Engineering 通讯免费订阅二维码](../assets/original/page-355-image-01.png)

[https://packt.link/deep-engineering-newsletter](https://packt.link/deep-engineering-newsletter)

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

![图1.1：模型参数量与年份](../assets/original/page-039-image-01.png)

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

![图1.2：模型指数增长与GPU线性增长之间的不匹配](../assets/original/page-041-image-01.png)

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

![SGD权重更新原式](../assets/original/page-043-image-01.png)

其中：

- $w_t$：第 $t$ 次迭代时的模型参数。
- $w_{t+1}$：更新后的参数。
- $g_t$：第 $t$ 次迭代时损失对参数的梯度，$g_t=\nabla_w L(w_t)$。
- $\eta$：学习率，SGD 和自适应矩估计（Adaptive Moment Estimation，Adam）都会使用。

方框标出的变量是我们需要保存在内存中的量。SGD 只需要学习率 $\eta$（一个标量）就能更新参数。从公式可见，在反向传播中计算出 $g_t$，然后从 $w_t$ 中减去 $\eta g_t$。优化器状态只有 $\eta$，内存占用可以忽略。你需要存储 $w_t$（模型权重）和 $g_t$（梯度），但不需要额外的优化器张量。

Adam 的公式更复杂：

<!-- PDF page 44 -->
![Adam权重更新原式](../assets/original/page-044-image-01.png)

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

![图1.3：SimpleDNN](../assets/original/page-046-image-01.png)

图1.3：SimpleDNN。图中依次显示输入 $x$、权重为 $W_1$ 的线性层、激活前的值 $z$、sigmoid 激活层、激活输出 $h$、权重为 $W_2$ 的线性层、预测值 $\hat y$，以及损失 $\mathcal L$。

数据流如下：

![数据流：x到z到h到预测值](../assets/original/page-046-image-02.png)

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

![前向传播与平方损失原式](../assets/original/page-046-image-03.png)

$$
z=W_1x,\qquad h=\sigma(z),\qquad \hat y=W_2h,\qquad L=\frac12(y-\hat y)^2.
$$

为了通过反向传播计算梯度，我们应用链式法则。

对于以下梯度：

![损失对W2的偏导](../assets/original/page-046-image-04.png)

有：

![W2的梯度链式法则](../assets/original/page-046-image-05.png)

$$
\frac{\partial L}{\partial W_2}=\frac{\partial L}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial W_2}=(\hat y-y)\cdot h.
$$

> 译注：原书用简化的标量记法演示链式法则。推广到一般向量／矩阵维度时，需要考虑相应的转置、外积及批维度归约；此处保留原式，不替换为另一组公式。

<!-- PDF page 47 -->
这个梯度依赖于 $h$，即 sigmoid 层的激活输出。要计算该梯度，就需要将 $h$ 保存在内存中。

对于以下梯度，链式展开更长：

![损失对W1的偏导](../assets/original/page-047-image-01.png)

![W1的梯度链式展开](../assets/original/page-047-image-02.png)

$$
\frac{\partial L}{\partial W_1}=\frac{\partial L}{\partial\hat y}\cdot\frac{\partial\hat y}{\partial h}\cdot\frac{\partial h}{\partial z}\cdot\frac{\partial z}{\partial W_1}.
$$

逐项展开：

![损失对预测值的导数](../assets/original/page-047-image-03.png)

此项需要 $\hat y$。

![预测值对h的导数](../assets/original/page-047-image-04.png)

此项需要 $W_2$。

![h对z的导数](../assets/original/page-047-image-05.png)

此项需要 $h$。

![z对W1的导数](../assets/original/page-047-image-06.png)

此项需要输入 $x$。

因此：

![W1的最终梯度表达式](../assets/original/page-047-image-07.png)

$$
\frac{\partial L}{\partial W_1}=(\hat y-y)\cdot W_2\cdot h(1-h)\cdot x.
$$

这个梯度同时需要 $h$（sigmoid 层的激活输出）和 $x$（输入数据）。这就是为什么在前向传播期间，必须将激活输出和输入数据保存在内存中，直到反向传播计算出相应的梯度。

一个有趣的观察是：不需要 $z$。从梯度计算中可见，需要下面这一项：

![sigmoid导数](../assets/original/page-047-image-08.png)

来计算：

![损失对W1的偏导](../assets/original/page-047-image-09.png)

对 sigmoid 而言，导数为 $\sigma'(z)=\sigma(z)(1-\sigma(z))=h(1-h)$。由于前向传播时已经保存了 $h$，我们可以直接利用 $h$ 计算导数，不需要原始的 $z$ 值。这是 sigmoid 和某些其他激活函数的一个性质：它们的导数可以用输出表示，因此不必存储激活前的值。

不过，并非所有激活函数都如此。一些激活函数的导数显式依赖于输入值 $z$，而不仅仅依赖输出 $h$。这意味着，不能只根据 $h$ 计算导数，而必须保存原始的 $z$ 值。

为了理解哪些激活函数需要保存激活前的值 $z$，哪些只根据激活后的值 $h$ 就能计算导数，下面考察常见激活函数的导数：

<!-- PDF page 48 -->
![常见激活函数、公式及导数原表](../assets/original/page-048-image-01.png)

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

![GELU精确形式原式](../assets/original/page-049-image-01.png)

其中，$\Phi$ 是标准正态分布的累积分布函数。其导数为：

![GELU导数原式](../assets/original/page-049-image-02.png)

其中，$\phi$ 是标准正态分布的概率密度函数（PDF）。这个导数在下述项中显式包含 $z$：

![GELU导数中的z乘概率密度项](../assets/original/page-049-image-03.png)

> 译注：本页首个公式原图写作 $h=z\cdot\phi(z)$（小写 $\phi$），但紧随其后的文字将其解释为累积分布函数 $\Phi$，且前页表格也写作 $z\Phi(z)$。此处保留公式原图，明确记录大小写符号不一致；导数原图为 $\frac{\partial h}{\partial z}=\Phi(z)+z\cdot\phi(z)$。

实践中，为提高计算效率，常使用 tanh 来近似 GELU。

![GELU的tanh近似原式](../assets/original/page-049-image-04.png)

$$
h=0.5\cdot z\cdot\left(1+\tanh\left(\sqrt{\frac2\pi}\cdot(z+c\cdot z^3)\right)\right).
$$

其中 $c\approx0.044715$ 是常数。这个近似式的导数为：

![GELU近似导数第一行](../assets/original/page-049-image-05.png)

![GELU近似导数续行](../assets/original/page-049-image-06.png)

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

![Swish函数原式](../assets/original/page-050-image-01.png)

其导数为：

![Swish导数原式](../assets/original/page-050-image-02.png)

同样，这个导数显式包含 $z$，无法完全用 $h$ 表示。计算以下导数时：

![h对z的偏导](../assets/original/page-050-image-03.png)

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

![图 1.4：训练内存占用时间线](../assets/original/page-052-image-01.png)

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

![图 1.5：现代 AI 模型生命周期](../assets/original/page-056-image-01.png)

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

![图 1.6：决策框架——何时需要分布式系统？](../assets/original/page-060-image-01.png)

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

![图 1.7：创建 Kaggle Notebook](../assets/original/page-061-image-01.png)

*图 1.7：创建 Kaggle Notebook*

图内中文说明：Kaggle 侧栏的“Create”为“创建”；展开菜单包括“Notebook（笔记本）”“Dataset（数据集）”“Competition（竞赛）”“Hackathon（黑客马拉松）”“Benchmark（基准测试）”；下方“More”表示“更多”。这里选择“Notebook”。

创建 Jupyter Notebook 后，进入 **Settings（设置）→ Accelerator（加速器）**，选择 **GPU T4x2**。

![图 1.8：Kaggle GPU 设置](../assets/original/page-061-image-02.png)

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

![图 1.9：GPU 配置——2 张 Tesla T4 GPU](../assets/original/page-062-image-01.png)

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

![图 1.10：FashionMNIST 训练时间与 GPU 数量](../assets/original/page-064-image-01.png)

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

![图 1.11：CIFAR-10 训练时间与 GPU 数量](../assets/original/page-066-image-01.png)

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

![图 1.12：分布式 AI 技术栈](../assets/original/page-069-image-01.png)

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

![图 1.13：AllReduce 操作](../assets/original/page-073-image-01.png)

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

![图 1.14：AllGather 操作](../assets/original/page-074-image-01.png)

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

![图 1.15：Broadcast 操作](../assets/original/page-076-image-01.png)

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

![图 1.16：Reduce 操作](../assets/original/page-078-image-01.png)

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

![图 1.17：Gather 操作](../assets/original/page-079-image-01.png)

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

![图 1.18：Scatter 操作](../assets/original/page-080-image-01.png)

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

![图 1.19：ReduceScatter 操作](../assets/original/page-082-image-01.png)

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

![图 1.20：AlltoAll 操作](../assets/original/page-083-image-01.png)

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

在各种分布式训练策略中，DDP 最容易理解和使用。它只需要对单 GPU 训练代码做少量修改，是开始使用分布式训练时最常见的选择。本节简要概述 DDP；[第 3 章](chapter-03.zh-CN.md)会深入介绍其具体实现、优化技术和最佳实践。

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

![原书资源解锁二维码](../assets/original/page-093-image-01.png)

![立即解锁（UNLOCK NOW）](../assets/original/page-093-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

# Chapter 1: Introduction to Modern Distributed AI

> English source extracted from PDF pages 38-93.

<!-- PDF page 38 -->

1
Introduction to Modern
Distributed AI
Building scalable AI systems from a single GPU to distributed clusters
A distributed system is one in which the failure of a computer you didn't even know
existed can render your own computer unusable.
Leslie Lamport, 1987
Overview
Modern AI models have 
idx_8049aa50grown beyond what single GPUs can handle. Large language models
now range from several billion to over a trillion parameters. Training models with tens of
billions of parameters on a single GPU would take months, if they even fit in memory. Serving
these models at scale requires distributed architectures.
This chapter walks through resource estimation, decision frameworks for choosing between
distributed training, fine-tuning, or inference, and practical examples to get you started.

<!-- PDF page 39 -->

Why modern AI requires distribution
Figure 1.1: Model Parameters vs. Year
A idx_54e688f5few years ago, you could train most models on a single GPU. ResNet-50 on ImageNet took a
couple of days. Today, training a 70B parameter language model on a single GPU would take
months, if it even fits in memory. The models got bigger, the datasets got bigger, and single-
GPU training became impractical.
As shown in Figure 1.1, the exponential growth in model parameters over recent years is
evident. Looking at recent models detailed in Table 1.1, the scale is clear[1]. GPT-4 has over 1
trillion parameters, and frontier models continue to push well beyond that scale[2]. Training
them requires thousands of GPUs working together[3]. Even smaller models like Llama 2 (70B
parameters) need multiple GPUs just to fit in memory, let alone train efficiently.
Chapter 1
2

<!-- PDF page 40 -->

This isn't just a training problem—serving these models at scale for production workloads
demands distributed inference architectures that can handle thousands of concurrent
requests.
The era of single-machine AI is over; modern AI systems are inherently distributed by design.
According to PyTorch's distributed training documentation, distributed training involves
spreading the training workload across multiple worker nodes, which is particularly beneficial
for large models and compute-intensive tasks in deep learning. Additionally, industry reports
indicate that training trillion-parameter models requires infrastructure investments of tens of
millions of dollars[4], making distributed computing not just a technical necessity but an
economic imperative for modern AI development.
Model
Parameters
Company
Year
ViT-22B
22B
Google
2023
Grok-1
314B
xAI
2023
Gemini-1
1.6T
Google
2023
LLaMA-2
70B
Meta
2023
PanGu-Σ
1.085T
Huawei
2023
DeepSeek-V1
6.7B
DeepSeek
2023
GPT-4V
~1.8T
OpenAI
2024
DeepSeek-V2
236B
DeepSeek
2024
Qwen-Max
~1.2T
Alibaba
2025
GPT-5
~2–5T
OpenAI
2025
DeepSeek-V3
671B
DeepSeek
2025
Gemini 3.1 Pro
~2–3T
Google
2026
Grok 4.3
~3–6T
xAI
2026
Claude Opus 4.7
~1T+
Anthropic
2026
GPT-5.5
~2–5T
OpenAI
2026
3
Introduction to Modern Distributed AI

<!-- PDF page 41 -->

Model
Parameters
Company
Year
Kimi K2.6
1T
Moonshot AI
2026
DeepSeek-V4-Pro
1.6T
DeepSeek
2026
Grok V9 Medium
1.5T
xAI
2026
Claude Mythos 5
~10T
Anthropic
2026
Table 1.1: Comparison of Large AI Models
The scale challenge
Take a 70B parameter model
idx_c5e08d91 as an example. In full precision (FP32), the model weights alone
need 280GB of memory. No mainstream datacenter GPU holds that much today—even H200
(141 GB) and B200 (192 GB) fall short (Chapter 2 discusses GPU generations and memory
trends). You need multiple GPUs just to load the model, let alone train it.
Training these models takes thousands of GPU-hours. A single GPU training run would take
months. The datasets are massive too—trillions of tokens. Loading and preprocessing this data
efficiently requires distributed pipelines.
The mismatch is clear: model size and compute requirements have grown exponentially, while
single-GPU memory and compute have grown linearly at best.
Figure 1.2: Growth Mismatch: Exponential Model Growth vs. Linear GPU Growth
Chapter 1
4

<!-- PDF page 42 -->

Estimating model resource requirements
Before you start 
idx_69004308training or deploying, you need to know how much memory and compute
you'll need. Get this wrong, and you'll hit out-of-memory errors or waste money on over-
provisioned infrastructure.
The memory footprint depends on what you're storing. For model weights alone, the
calculation is straightforward. Each parameter in FP32 takes 4 bytes, FP16/BF16 takes 2 bytes,
Int8 takes 1 byte, and Int4 takes 0.5 bytes. For a 7B parameter model, that's 28GB in FP32, 14GB
in BF16 (or FP16), 7GB in Int8, and 3.5GB in Int4.
Here's a quick reference for common precision formats:
Format
Bytes
Format Details
Primary Usage
FP32
4
32-bit floating point (1 sign, 8
exponent, 23 mantissa)
Training, high-precision
inference
BF16
2
16-bit bfloat (1 sign, 8
exponent, 7 mantissa)
Training (preferred),
inference
FP16
2
16-bit float (1 sign, 5 exponent,
10 mantissa)
Inference
FP8 E4M3
1
8-bit float (1 sign, 4 exponent,
3 mantissa)
Inference (activations,
weights)
FP8 E5M2
1
8-bit float (1 sign, 5 exponent,
2 mantissa)
Training (gradient storage)
MXFP8
~1
E4M3 + 32-value block scale
Blackwell training
NVFP4
~0.5
E2M1 + 16-value block scale
Blackwell inference
Int8
1
8-bit integer
Quantized inference
Int4
0.5
4-bit integer
Quantized inference
(extreme compression)
Note that FP8 has
idx_1755f305 two formats: E4M3 (higher precision, used for inference activations and
weights) and E5M2 (wider dynamic range, used for storage). Both use 1 byte per parameter but
serve different purposes. On NVIDIA Blackwell, MXFP8 refines idx_71eb2c40 Hopper-style per-tensor FP8
with finer block scaling; NVFP4 pushesidx_695a5e58 below 8-bit for inference (and some training stacks).
5
Introduction to Modern Distributed AI

<!-- PDF page 43 -->

Both use microscaling—effective memory is slightly above the nominal bits per value. See 
Chapter 2 for hardware context and Chapter 5 for FP8 training.
For training, BF16 (bfloat16) is preferred over FP16 (float16). BF16 has the same exponent range
as FP32 (8 bits) but reduced mantissa (7 bits), giving it the same dynamic range as FP32. This
makes training more stable—less likely to overflow or underflow. FP16 has a smaller exponent
range (5 bits), which can cause numerical issues during training. Modern GPUs (A100, H100)
have Tensor Cores optimized for BF16. For inference, both FP16 and BF16 work, but BF16 is still
preferred for consistency with training.
But model weights are just the start. During training, you also need space for gradients,
optimizer states, and activations. For inference, you need KV cache for attention mechanisms.
The KV cache is crucial for LLM inference—it stores the key-value pairs from previous tokens in
the sequence, allowing the model to avoid recomputing attention over the entire sequence for
each new token. This dramatically speeds up autoregressive generation, but it requires
significant memory that scales with batch size and sequence length. The total memory
requirement can be several times larger than just the model weights.
Training memory requirements
Training needs way 
idx_b3602df8more memory than inference. You need to store model weights, gradients
(one per parameter), optimizer states, and activations from the forward pass.
Optimizer State
The optimizer state
idx_86db28a5 size depends on which optimizer you use. Take Stochastic Gradient
Descent (SGD) as an example: the model weights are updated according to this formula:
where:
wt: model parameters at iteration t
wt+1: updated parameters
gt: gradient of loss w.r.t. parameters at iteration t (gt = ∇w L(wt))
η: learning rate (used for both SGD and Adaptive Moment Estimation (Adam))
The boxed variables are what we need to keep in memory. SGD only needs the learning rate η
(a scalar) to update parameters. Looking at the formula, you compute gt during backprop, then
subtract η gt from wt. The optimizer state is justη —negligible memory. You need to store wt
(model weights) and gt (gradients), but no additional optimizer tensors.
Adaptive Moment Estimation (Adam)'s formula is more complex:
• 
• 
• 
• 
Chapter 1
6

<!-- PDF page 44 -->

Variable definitions are as follows:
β1: decay rate for the first moment (mean)
β2: decay rate for the second moment (uncentered variance)
mt-1: first-moment estimate from the previous step
vt-1: second-moment estimate from the previous step
ε : small constant for numerical stability
t: iteration index used for bias correction
Adam needs more. The formula shows it maintains two per-parameter tensors: mt-1 (first-
moment estimate) and vt-1 (second-moment estimate). Both mt-1 and vt-1 have the same shape
as wt—one value per parameter. So Adam stores mt-1 (1× model size) and vt-1 (1× model size),
totaling 2× model size for optimizer states.
β1 and β2 are hyperparameters - scalar constants (typically β1=0.9, β2=0.999). You store them
once as configuration, not per parameter. Same with η (learning rate) and ε - they're scalars,
negligible memory. Only tensors with the same shape as wt (one value per parameter) need
significant memory: wt, gt, mt-1, and vt-1.
That's why Adam needs 2× the model size for optimizer states compared to SGD's near-zero
overhead. AdamW (Adam with decoupled weight decay) has the same memory requirements
as Adam—both maintain mt-1 and vt-1, totaling 2× model size. The only difference is how
weight decay is applied (AdamW applies it directly to parameters, while Adam adds it to
gradients).
Here's a summary of 
idx_91299158optimizer state memory requirements
idx_8fdab0b7 for common optimizers:
Optimizer
Optimizer States
Memory
SGD
Learning rate η (scalar)
~0×
SGD+Momentum
vt-1 (velocity/momentum)
1×
Nesterov
vt-1 (velocity/momentum)
1×
• 
• 
• 
• 
• 
• 
7
Introduction to Modern Distributed AI

<!-- PDF page 45 -->

Optimizer
Optimizer States
Memory
Adagrad
Accumulated gradient squares
1×
RMSProp
vt-1 (second moment)
1×
Adam
mt-1 (first moment) + vt-1 (second moment)
2×
AdamW
mt-1 (first moment) + vt-1 (second moment)
2×
Adafactor
Row and column statistics (factorized)
~0.5×
LAMB
mt-1 (first moment) + vt-1 (second moment)
2×
Lion
mt-1 (first moment only)
1×
Nadam
mt-1 (first moment) + vt-1 (second moment)
2×
AMSGrad
mt-1 (first moment) + vt-1 (second moment) + vmax
3×
SparseAdam
mt-1 (first moment) + vt-1 (second moment, sparse)
2×
Shampoo
Left and right preconditioner matrices per
parameter
>2× (varies)
AdaBelief
mt-1 (first moment) + st-1 (belief term)
2×
The table shows optimizer states only. You still need to store model weights (1×) and gradients
(1×) regardless of which optimizer you use.
Activation Output
Activation
idx_b85c55db layers (like ReLU, GELU, sigmoid) don't have parameters—they're just functions
applied element-wise. But their idx_3192621foutputs (activation outputs, often shortened to "activations")
need to be stored in memory during training.
Chapter 1
8

<!-- PDF page 46 -->

Consider a simple 3-layer DNN SimpleDNN as below:
Figure 1.3: SimpleDNN
The data flow is 
 with Linear → Sigmoid → Linear layers, where input x passes
through the first linear layer to produce z, then through the sigmoid activation to produce h,
and finally through the second linear layer to produce the prediction ŷ. The code in PyTorch
would be as follows:
class SimpleDNN(nn.Module):
def __init__(self, input_dim, output_dim, hidden_dim=1, bias=False):
super(SimpleDNN, self).__init__()
self.linear1 = nn.Linear(input_dim, hidden_dim, bias=bias)  # x -> z
self.activation = nn.Sigmoid()                              # z -> h
self.linear2 = nn.Linear(hidden_dim, output_dim, bias=bias) # h -> y_hat
def forward(self, x):
        z = self.linear1(x)      # z = W_1 * x
        h = self.activation(z)   # h = sigmoid(z)
        y_hat = self.linear2(h)  # y_hat = W_2 * h
return y_hat
The forward pass is:
To compute gradients using backpropagation, we apply the chain rule.
For 
:
9
Introduction to Modern Distributed AI

<!-- PDF page 47 -->

The gradient depends on h—the activation output from the sigmoid layer. You need h stored in
memory to compute this gradient.
For 
, the chain is longer:
Expanding each term: 
 (needs ŷ), 
 (needs W2), 
(needs h), and 
 (needs input x).
So:
This gradient requires both h (the activation output from the sigmoid layer) and x (the input
data). That's why activation outputs and input data must be kept in memory during the
forward pass until their gradients are computed during backpropagation.
An interesting observation is that z is not needed. Looking at the gradient computation, we
need 
 to compute 
. For sigmoid, the derivative is σ'(z) = σ(z)(1-σ(z)) = h(1-h). Since
we already have h stored from the forward pass, we can compute the derivative directly from h
without needing the original z value. This is a property of sigmoid and some other activation
functions—their derivatives can be expressed in terms of their outputs, so you don't need to
store the pre-activation values.
However, this isn't true for
idx_d3c42951 all activation functions. Some activation functions 
idx_35149f3chave derivatives
that explicitly depend on the input value z, not just the output h. This means you cannot
compute the derivative from h alone—you need to store the original z value.
To understand which activation functions require storing the pre-activation value z versus
those that can compute derivatives from the post-activation value h alone, let's examine the
derivatives of common activation functions:
Chapter 1
10

<!-- PDF page 48 -->

Activation table conventions
All activations above are 
idx_825f3f0belement-wise (each output depends only on its corresponding
input), except Softmax which is vector-valued (takes a vector input and produces a
probability distribution that sums to 1). The derivative of Softmax is a Jacobian matrix,
denoted by ∇z. The parameter α in Leaky ReLU and ELU is a constant hyperparameter
(typically α = 0.01 for Leaky ReLU and α = 1.0 for ELU). The GLU (Gated Linear Unit)
family (GEGLU, ReGLU, SwiGLU) are gated activations that use element-wise
multiplication ⊙ ) to combine two branches: one branch passes through unchanged (z)
and the other branch applies an activation function. In practice, GLU variants are often
implemented with separate linear projections for the two branches, but the simplified
form shown here uses the same input z for both branches.
Note
11
Introduction to Modern Distributed AI

<!-- PDF page 49 -->

Looking at the derivatives, we
idx_ab356dd1 can categorize activation functions based on whether their
idx_ff39de63
derivatives can be expressed purely in terms of the output h:
Derivatives expressible in terms of output only: Sigmoid, Tanh, and Softplus fall into
this category. As we saw with sigmoid, σ'(z) = h(1-h) depends only on h. Similarly,
tanh'(z) = 1 - h2 and Softplus'(z) = σ(z) can be computed from the output. For these
functions, you only need to store h during the forward pass.
Derivatives requiring the input z: ReLU, Leaky ReLU, ELU, GELU, Swish, Mish, and
the GLU family (GEGLU, ReGLU, SwiGLU) require storing z because their derivatives
explicitly contain z or depend on the sign of z. For ReLU, you need to know whether z >
0 or z ≤ 0 to compute the derivative. For GELU, Swish, Mish, and GLU variants, the
derivative formulas contain z explicitly, making it impossible to recover z from h alone.
Let's examine GELU and Swish in detail to illustrate why they require storing z. For GELU
(Gaussian Error Linear Unit), the exact form uses the cumulative distribution function:
where Φ is the cumulative distribution function of the standard normal distribution. The
derivative is:
where ϕ is the probability density function (PDF) of the standard normal. This derivative
explicitly contains z in the term 
.
In practice, GELU is often approximated using tanh for computational efficiency.
where c ≈ 0.044715 is a constant. The derivative of this approximation is:
• 
• 
Chapter 1
12

<!-- PDF page 50 -->

Even with the tanh approximation, the derivative still explicitly contains z in multiple terms,
including z itself and z2 and z3 inside the tanh arguments. Since tanh is not easily invertible
and the expression involves z in multiple places, you cannot recover z from h alone. Therefore,
you need to store the original z value to compute the derivative during backpropagation,
regardless of whether you use the exact GELU form or the tanh approximation.
Similarly, Swish (also known as SiLU, Sigmoid Linear Unit) has:
with derivative:
Again, the derivative contains z explicitly, and you cannot express it purely in terms of h. To
compute , you need both z and σ(z), which means storing the original z value.
In practice, frameworks like PyTorch store whatever intermediate values are needed to
compute gradients during backpropagation. For activation functions whose derivatives can be
expressed in terms of their outputs (like sigmoid), the framework may only store the post-
activation values. For functions whose derivatives require the input (like GELU or Swish), the
framework stores the pre-activation values. The autograd system automatically determines
what needs to be saved based on the operations in the computation graph, ensuring gradients
can be computed correctly while minimizing memory usage where possible.
During the forward pass, you compute and store all layer activation outputs (we call these
"activations" for short). During backpropagation, you compute gradients layer by layer from
the last layer backward. For each layer, you need its activation outputs to compute gradients.
Once you've computed a layer's gradient and updated its parameters, you can free that layer's
activation outputs—they're no longer needed. However, during the backward pass, there's
overlap: while computing gradients for one layer, you still have activation outputs from earlier
layers in memory. The peak memory occurs when you have both activations (from forward
pass) and gradients (from backward pass) simultaneously.
The activation memory scales with
idx_83b9291b batch size and sequence length—larger batches or longer 
idx_bb02aa1esequences mean more activation outputs to store. Techniques like gradient checkpointing
trade compute for memory by recomputing activations instead of storing them all.
Training Stage
During training, memory usage varies across 
idx_58781629different stages of the training loop.
Understanding when each component is needed helps you estimate peak memory
requirements and identify optimization opportunities.
13
Introduction to Modern Distributed AI

<!-- PDF page 51 -->

for epoch in range(num_epochs):
    model.train()                         # set to training mode
for x_batch, y_batch in dataloader:   # iterate over batches
        optimizer.zero_grad()             # 1. clear gradients
        y_hat = model(x_batch)            # 2. forward pass
        loss = criterion(y_hat, y_batch)  # 3. compute loss
        loss.backward()                   # 4. backward pass
        optimizer.step()                  # 5. update parameters
Let's break down what happens in each step and what's stored in memory:
Step 2 (Forward pass): The model computes predictions y_hat from inputs x_batch. During
this process, it stores intermediate activations (like h in our earlier example) that will be
needed for backpropagation. At this point, memory contains: model weights wt, activations,
and optimizer states (like mt-1 and vt-1 for Adam) from previous iterations.
Step 4 (Backward pass): loss.backward() computes gradients gt = ∇w L(wt) for all
parameters. This requires the activations stored during the forward pass. Memory now
contains: wt, activations (still needed), gradients gt, and optimizer states.
Step 5 (Optimizer step): optimizer.step() updates parameters from wt to wt+1 using the
gradients gt and the optimizer's internal state. For Adam, this means using mt-1 and vt-1 along
with gt to compute the update. After this step, the optimizer states are updated (e.g., mt-1
becomes mt, vt-1 becomes vt) and stored for the next iteration. Activations can now be freed
since they're no longer needed.
Activations, gradients, and optimizer states don't all exist in memory at the same time. During
the forward pass, only activations are actively used—gradients don't exist yet, and optimizer
states persist from previous iterations but aren't accessed. During the backward pass,
activations, and gradients overlap because you need activations to compute gradients. During
the optimizer step, gradients, and optimizer states overlap as the optimizer uses both to
update parameters. Activations are typically freed after the backward pass completes, so they
don't overlap with optimizer states.
The peak memory idx_6e40a355 usage occurs 
idx_9fea01b7during the backward pass when both activations and gradients
are in memory simultaneously. After the backward pass, activations can be freed, so the
optimizer step only needs gradients and optimizer states.
Chapter 1
14

<!-- PDF page 52 -->

Figure 1.4: Training Memory Timeline
As illustrated in Figure 1.4, the timeline 
idx_decc8bddshows memory usage across the training loop for a 7B
model with Adam, assuming BF16 throughout—weights, gradients, and optimizer states (m,
v) all stored at 2 bytes per parameter. This is a clean teaching example. Many production
setups use mixed precision differently: forward and backward in BF16 (via torch.autocast),
but optimizer states—and 
idx_4b4e88b9sometimes a master copy of weights—in FP32, which pushes
optimizer memory toward 56 GB (4 bytes × 2 states × 7B parameters) rather than 28 GB.
Here's how each stage maps to the code. On line 2 (y_hat = model(x_batch)), the forward
pass computes and stores activations. Memory usage is weights (14 GB) plus optimizer states
(28 GB) plus activations (12 GB), totaling 54 GB. Gradients don't exist yet.
On line 4 (loss.backward()), the backward pass is where peak memory occurs. During
backpropagation, you need both activations to compute gradients and the gradients being
computed. Memory usage is weights (14 GB) plus optimizer states (28 GB) plus activations (12
GB) plus gradients (14 GB), totaling 68 GB. This is the peak because activations and gradients
overlap in memory.
On line 5 (optimizer.step()), after the backward pass completes, activations can be freed.
The optimizer uses gradients and its internal states to update parameters. Memory usage is
15
Introduction to Modern Distributed AI

<!-- PDF page 53 -->

weights (14 GB) plus optimizer states (28 GB) plus gradients (14 GB), totaling 56 GB.
Activations are no longer needed.
The peak memory idx_4b5a3f8dof 68 GB occurs during loss.backward() (line 4) when both activations and
gradients are simultaneously in memory. This is why reducing batch size, using gradient
accumulation (run several smaller micro-batches and call optimizer.step() only after the
last one—same
idx_60e88e6e effective batch size, lower peak activation memory), or using gradient
checkpointing helps when you hit out-of-memory errors: the first two shrink activation
memory during the backward pass; checkpointing trades extra compute for less activation
storage.
Memory breakdown:
For the same 7B Adam setup (BF16 throughout): model weights (14 GB) + gradients (14 GB) +
optimizer states (28 GB) = 56 GB fixed before activations. Activations add 8–16 GB depending
on batch size and sequence length—the timeline uses 12 GB, giving a peak of 68 GB (56 + 12)
during backward. The full range is therefore 64–72 GB per GPU (56 GB + 8–16 GB activations),
not a separate estimate from the figure. With SGD you'd save 28 GB on optimizer states, but
Adam's adaptive learning rates usually converge faster, so the trade-off is worth it in most
cases. That's why a 7B model needs at least an A100 (80 GB) for training with Adam under this
idx_c5841331
footprint; FP32 optimizer states or master weights push requirements higher. Smaller GPUs
won't cut it without sharding (FSDP, DeepSpeed) or other techniques covered later in the
book.
Inference memory requirements
Inferenceidx_7068b0fc memory requirements differ from training in that they primarily consist of model
weights and the key-value (KV) cache used for attention computation. The KV cache stores
precomputed key-value pairs from previous tokens in the sequence, enabling efficient
autoregressive generation by avoiding redundant attention computations over the entire
sequence history. While this optimization significantly accelerates inference, the KV cache
introduces a memory overhead that scales linearly with batch size, sequence length, and
model depth—Chapter 6 covers sizing it in detail.
The memory footprint of inference scales with three primary factors: model size, batch size,
and sequence length. For a 70B parameter model using BF16 precision, the model weights
consume approximately 140 GB. With a batch size of 32 and sequence length of 2048, the KV
cache adds an additional 20-40 GB, resulting in a total memory requirement of 160-180 GB.
This exceeds the capacity of a single A100 GPU (80 GB), necessitating multi-GPU
configurations or model parallelism strategies for inference workloads.
The memory requirements become substantially more demanding for models with ultra-long
context windows. The meta‑llama/Llama‑4‑Scout‑17B‑16E‑Instruct model, for instance,
Chapter 1
16

<!-- PDF page 54 -->

supports a 10 million token context window. Despite being a 17B parameter Mixture of Experts
(MoE) model with 16 experts—where only a subset of experts are activated per token—the KV
cache alone can exceed 1 TB of memory for a single sequence at full context length[5]. This
scale of memory requirement renders single-node inference architectures infeasible, making
distributed inference systems with dozens of GPUs not merely beneficial but fundamentally 
idx_8a6b0e18necessary. The computational and memory demands of ultra-long context models establish
distributed systems as the only viable deployment architecture.
GPU requirements estimation
Estimating GPU
idx_960b8ab9 requirements requires accounting for both model memory and operational
overhead. For training workloads, the calculation begins with the model's memory footprint,
to which a 10-20% safety margin must be added to accommodate communication buffers and
framework overhead. Consider a 13B parameter model using BF16 precision: the base memory
requirement is approximately 72 GB per GPU. With the safety margin applied, this increases to
85 GB. Since an A100 GPU provides 80 GB of memory, this configuration necessitates 2 GPUs
using model parallelism or Fully Sharded Data Parallel (FSDP) strategies.
Inference requirements follow a similar calculation methodology, combining model weights
with KV cache memory. A 70B parameter model in BF16 requires 140 GB for weights alone.
When accounting for KV cache overhead, the total memory requirement reaches 160-180 GB.
This necessitates a minimum of 2 A100 GPUs, or alternatively, Int8 quantization can reduce
weight memory to approximately 70 GB, potentially enabling single-GPU deployment with
careful KV cache management.
Real-World considerations
Practical deploymentidx_6f2435e2 introduces additional memory overhead beyond the base model
requirements. The PyTorch framework typically consumes 1-2 GB, while the operating system
requires 5-10 GB. Distributed training architectures allocate an additional 2-5 GB per GPU for
communication buffers. Checkpointing operations create temporary memory spikes that must
be accounted for in capacity planning. A conservative approach adds a 20-30% buffer to base
estimates to accommodate these overheads and operational variations.
Memory optimization strategies play a critical role in practical deployments. Mixed precision
training using BF16 (or FP16/BF16 for inference) reduces memory consumption by
approximately 50% compared to FP32, with minimal impact on model accuracy. For inference
workloads, Int8 quantization can further halve memory requirements while maintaining
acceptable accuracy degradation. Monitoring actual memory usage through tools such as 
nvidia‑smi provides empirical validation of theoretical estimates. It is important to recognize
that activation memory scales linearly with batch size; when encountering out-of-memory
(OOM) errors, reducing batch size represents the most immediate mitigation strategy.
17
Introduction to Modern Distributed AI

<!-- PDF page 55 -->

Quick Reference Table[6]:
Model Size
FP32 Weights
BF16 Weights
Training
(BF16+Adam)
Inference
(BF16)
1B
4 GB
2 GB
~8 GB
2–4 GB
7B
28 GB
14 GB
~60–70 GB
14–20 GB
13B
52 GB
26 GB
~110–130 GB
26–35 GB
70B
280 GB
140 GB
~600–700 GB
140–180 GB
The evolution from classic ML to foundation models
The progression from classic machine learning to modern 
idx_f69114d7foundation models represents a
fundamental shift in computational requirements and architectural paradigms. Classic
machine learning models were designed to operate on single machines, with traditional
algorithms—including linear regression, logistic regression, decision trees, random forests,
support vector machines (SVM), and gradient boosting methods (XGBoost, LightGBM)—
typically comprising thousands to millions of parameters and training on datasets that fit
entirely in system memory.
The deep learning era introduced models with hundreds of millions of parameters, exemplified
by architectures such as ResNet and BERT. While these models necessitated GPU acceleration,
they remained manageable on single-device configurations. The contemporary foundation
model era has fundamentally altered this landscape: models now span billions to trillions of
parameters (e.g., GPT-4, Gemini, LLaMA), requiring distributed systems as an architectural
prerequisite rather than an optimization.
This transition to distributed AI 
idx_0521f77dhas enabled breakthrough capabilities, including models
capable of understanding and generating human-like text, code, and multimodal content. The
shift has also catalyzed enterprise adoption, with organizations deploying AI systems at scale
for production workloads. Furthermore, distributed architectures have accelerated research
progress through faster iteration cycles enabled by parallel experimentation across multiple
compute nodes.
Chapter 1
18

<!-- PDF page 56 -->

The modern AI model lifecycle
Building AI models isn't a
idx_296622ed one-shot process. It's a cycle: you collect data, train a model, deploy
it, see how it performs, then go back and improve the data or model. Each stage feeds into the
next.
Figure 1.5: Modern AI Model Lifecycle
As shown in Figure 1.5, the lifecycle begins with data engineering, where terabytes of data are
collected, curated, transformed, validated, cleaned, and prepared for training. Training follows,
involving forward passes, backpropagation, gradient descent, hyperparameter tuning, and
even fine-tuning. Once trained, models undergo inference optimization through quantization,
ONNX conversion, operator fusion, and CUDA kernel optimization. Before deployment,
comprehensive benchmarking evaluates model performance through precision and recall
metrics, engineering performance profiling, bottleneck analysis, and stress testing, with
distributed evaluation accelerating testing on large datasets. Production deployment requires
autoscaling, scheduling, load balancing, observability, API gateways, and monitoring
infrastructure to handle thousands of requests per second. Production feedback identifies data
collection priorities and model failure modes, completing the cycle by informing subsequent
data engineering efforts and model improvements.
19
Introduction to Modern Distributed AI

<!-- PDF page 57 -->

This book focuses on the 
idx_99351ff2distributed technologies you need for training, inference,
benchmarking, and deployment. Data engineering gets a brief overview but isn't the main
focus. Distributed data processing is important, but it's a well-established topic. Spark, Dask,
and Ray have been around for years. This book's main focus is on AI-specific distributed
challenges: training large models, optimizing inference, and serving them at scale.
Training: the learning phase
Trainingidx_e2320a89 is about 
idx_dc4a6547learning model parameters from data. The process follows a pattern: forward 
idx_39b690fdpass through the model, loss computation, backward pass to compute gradients, and gradient
update to adjust parameters. This happens iteratively over multiple epochs until the model
converges.
Training requires storing activations, gradients, and optimizer states in memory. The compute
is intensive and iterative. In distributed training, you need frequent gradient synchronization
across devices to keep all model copies consistent. The challenges include gradient
synchronization overhead, memory constraints for large models, long training times that can
span days to weeks, and the need for fault tolerance and checkpointing.
Training a 7B parameter model on 1 trillion tokens typically requires 8 A100 GPUs (80GB each)
and about 2 weeks of continuous training. You need careful gradient synchronization to
maintain training stability across all GPUs.
Inference: the prediction/generation phase
Inferenceidx_deae23bd is about generating predictions from a trained model. Unlike training, you 
idx_71a9773donly need
a forward pass—no gradients, no backward pass, no optimizer states. Memory requirements
are lower because you only need model weights and KV cache for attention mechanisms. The
compute per idx_21a30eef request is lower, but you need high throughput to serve many requests at once.
Communication is minimal, mostly only for distributed inference.
The challenges include latency (sub-second for interactive apps), throughput (thousands of
requests per second), efficient memory usage through KV cache management, and effective
batching and scheduling. Serving a 70B parameter model for chat requires optimized inference
engines like vLLM or SGLang, continuous batching to maximize GPU utilization, and careful
KV cache management for variable-length sequences.
Chapter 1
20

<!-- PDF page 58 -->

Serving: the production system
Serving
idx_234681f3 is about 
idx_116deaf5providing reliable, scalable access to models. It's not just
idx_08678663 running inference—
it's building a production system with a model runner, API gateway, load balancer, and
monitoring. The requirements include high availability, fault tolerance, and observability. At
scale, you're dealing with multi-model, multi-tenant systems.
The challenges include system reliability and uptime, multi-model routing and load balancing,
cost optimization through GPU utilization and autoscaling, and observability for debugging. A
production LLM serving platform might include multiple model variants (different sizes, fine-
tuned versions), A/B testing infrastructure, canary deployment pipelines, and distributed
tracing and monitoring.
Here is a table of Training vs Inference vs Serving:
Aspect
Training
Inference
Serving
Goal
Learn parameters
Generate
predictions
Provide access
Memory
High (activations +
gradients)
Medium (weights +
KV cache)
Variable
Computation
Iterative, intensive
Single forward pass
Request-driven
Communication
Frequent
(gradients)
Medium
API-level
Latency
Hours to days
Milliseconds to
seconds
Milliseconds
Throughput
Samples per second
Tokens per second
Requests per second
Decision framework: when do you need distributed
systems?
Distributed systems add complexity, communication overhead, and cost. Use them when you
have to, not when you want to.
21
Introduction to Modern Distributed AI

<!-- PDF page 59 -->

Decision tree: quick reference
As shown in Figure 1.6, the decision framework is summarized in the decision tree below. Start
by identifying your use case: training (or fine-tuning) versus inference and serving.
Understanding the decision tree
When training or fine-tuning, start by 
idx_34f2153bchecking whether your model fits in memory. Calculate
model size in BF16 (parameters × 2 bytes). If it exceeds single GPU capacity, you'll need model
or parameter parallelism like FSDP or tensor parallelism. A 13B model needs 26GB for weights
alone. Add Adam optimizer states and you're looking at 78GB total, which is cutting it close to
an 80GB A100.
If the model fits but training drags on for weeks or months, data parallelism can speed things
up. Training a 7B model on 1T tokens takes about two weeks on 8 GPUs, compared to months
on a single GPU.
When both model size and training time are manageable, your fine-tuning approach matters.
Parameter-efficient methods like LoRA and QLoRA change the equation. QLoRA on a 70B
model fits in a 48GB GPU because it only trains adapter weights, while full fine-tuning of the
same model needs multiple GPUs. But if the base model doesn't fit, you still need model
parallelism regardless of which training method you choose.
Large datasets where data loading becomes the bottleneck benefit from distributed data
loading. Multi-terabyte datasets are good candidates for data parallelism.
For inference or serving, the logic is similar. If the model exceeds single GPU memory, use
model parallelism. A 70B model in BF16 needs 140GB for weights. With KV cache, you're
looking at 160-180GB, which requires at least 2 A100 GPUs. If memory is fine but you need high
throughput—thousands of requests per second—use multiple GPUs for distributed inference.
Real-time services that need sub-second latency at high throughput often require tensor
parallelism or multiple inference instances. When both memory and throughput fit within
single GPU limits, stick with one GPU and use optimized engines like vLLM or SGLang to 
idx_0a9ec382maximize efficiency.
Chapter 1
22

<!-- PDF page 60 -->

Figure 1.6: Decision Framework: When Do You Need Distributed Systems?
Hands-On: running distributed training
We'll begin with a simple baseline to establish a performance reference point, then move to
distributed training to see the speedup in action.
23
Introduction to Modern Distributed AI

<!-- PDF page 61 -->

Environment setup
In this book, we will use 
idx_d25ca54cPyTorch as our main framework, and the code can be cloned from this
book's git repo.
git clone https://github.com/PacktPublishing/Distributed-AI-Systems
To run the code, it is best if you have access to a multiple-GPU machine, such as A10, A100 or
H100/200 or even B200. If you don't have access to multiple GPUs locally, Kaggle offers free
multi-GPU environments. Log in to https://www.kaggle.com, click Create, and select
Notebook.
Figure 1.7: Kaggle Notebook Creation
Once you've created a 
idx_c1c9bdfbJupyter notebook, go to Settings → Accelerator and select GPU T4x2.
Figure 1.8: Kaggle GPU Settings
Chapter 1
24

<!-- PDF page 62 -->

You should now have 2 T4 GPUs available. To verify your GPU setup, run the code in code/
check_cuda.py:
1 |import torch
2 |print(f"CUDA available: {torch.cuda.is_available()}")
3 |print(f"Number of GPUs: {torch.cuda.device_count()}")
4 |for i in range(torch.cuda.device_count()):
5 |    props = torch.cuda.get_device_properties(i)
6 |    vram_gb = props.total_memory / (1024**3)
7 |    print(f"GPU {i}: {props.name} ({vram_gb:.1f} GB)")
Code explanation:
2: Checks if CUDA is available on the system
3: Gets the total number of GPUs
5: Retrieves properties for the current GPU
6: Converts memory from bytes to GB
Figure 1.9: GPU setup - 2 Tesla T4 GPUs
As shown in Figure 1.9, running this 
idx_b40910f8should show your available GPUs.
Single-GPU baseline
We'll use ResNet18, a lightweight 
idx_452f9d5a18-layer convolutional neural network designed for image
classification. It's small enough to train quickly while still demonstrating distributed training
concepts effectively. For the dataset, we'll use FashionMNIST—70,000 grayscale images
(28×28 pixels) across 10 clothing categories. It's a drop-in replacement for MNIST that's
slightly more challenging, making it ideal for quick experiments.
• 
• 
• 
• 
25
Introduction to Modern Distributed AI

<!-- PDF page 63 -->

Run the baseline training script:
python code/single_gpu_baseline.py
After 3 epochs, you should see output similar to this:
Epoch 1/3, Loss: 0.4164, Accuracy: 84.94%
Epoch 2/3, Loss: 0.2936, Accuracy: 89.17%
Epoch 3/3, Loss: 0.2531, Accuracy: 90.58%
Total training time: 8.78s
Your exact results will vary depending on your hardware, but the loss and accuracy values
should be similar. This baseline gives us a reference point—we'll use the same model
architecture in the distributed version for a fair comparison.
Multi-GPU distributed training
Now let's run the
idx_0171209c distributed version. The script uses the same ResNet18 model on
FashionMNIST, but splits the work across multiple GPUs.
torchrun --nproc_per_node=2 code/multi_gpu_ddp.py
Or use the launch script:
bash code/launch_torchrun.sh
ResNet18 and FashionMNIST
ResNet18 from 
idx_3ba15296torchvision is designed for 3-channel RGB images, but FashionMNIST
uses 1-channelidx_6250101e grayscale images. To adapt ResNet18 for FashionMNIST, we modify two
layers: (1) Replace the first convolutional layer to accept 1 input channel instead of 3: 
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3,
bias=False). (2) Replace the final fully connected layer to output 10 classes for
FashionMNIST: model.fc = nn.Linear(model.fc.in_features, 10). These
minimal changes allow ResNet18 to process FashionMNIST's grayscale images while
preserving the rest of the architecture's proven design.
Note
Chapter 1
26

<!-- PDF page 64 -->

With 2 GPUs, you'll see similar loss and accuracy values, but the training completes in 5.91
seconds instead of 8.78 seconds—a 1.48× speedup.
We tested scaling from 1 to 8 GPUs to see how performance improves:
GPUs
Training Time
Speedup
1
8.78s
1.00×
2
5.91s
1.48×
4
3.69s
2.38×
6
2.92s
3.01×
8
2.44s
3.60×
Figure 1.10: FashionMNIST Scaling Performance
27
Introduction to Modern Distributed AI

<!-- PDF page 65 -->

Training time drops from 8.78 seconds to 2.44 seconds with 8 GPUs, achieving a 3.6× speedup.
Adding more GPUs significantly reduces training time and accelerates development cycles. The
speedup becomes even more pronounced with larger workloads, as we'll see next.
Extended training: CIFAR-10 with 20 epochs
For a more
idx_49f514fa realistic workload, we tested ResNet18 on CIFAR-10 with 20 epochs. CIFAR-10 is
larger and more complex than FashionMNIST, with 50,000 training images using 3-channel
RGB images of 32×32 pixels. This better showcases the benefits of distributed training.
Run the single-GPU baseline:
python code/single_gpu_extended.py --epochs 20
Then test distributed training:
torchrun --nproc_per_node=2 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=4 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=6 code/multi_gpu_ddp_extended.py --epochs 20
torchrun --nproc_per_node=8 code/multi_gpu_ddp_extended.py --epochs 20
The idx_70251ef8 results show even better scaling:
GPUs
Training Time
Speedup
1
73.00s (1.22 min)
1.00×
2
46.47s (0.77 min)
1.57×
4
27.72s (0.46 min)
2.63×
6
21.24s (0.35 min)
3.44×
8
18.20s (0.30 min)
4.01×
Chapter 1
28

<!-- PDF page 66 -->

Figure 1.11: CIFAR-10 Scaling Performance
Training time drops from 73 seconds to 18.2 seconds with 8 GPUs, achieving a 4.01× speedup
—better than the FashionMNIST results. The larger computation workload per epoch means
gradient synchronization takes a smaller fraction of total time. With 20 epochs,
communication overhead is amortized across more training steps. Each GPU has enough
computation work between communication steps to maximize parallel efficiency.
This demonstrates why distributed training is essential for large-scale model training. As
computation per step increases, the relative cost of communication decreases, leading to better
scaling efficiency. For models with billions of parameters, distributed training scales even more
effectively, with speedups approaching linear scaling as computation dominates the training
time. The DDP approach shown here uses data parallelism, where each GPU holds a complete
copy of the model and processes different data. This is the
idx_da808ec4 simplest form of distributed
training, suitable for models that fit on a single GPU. For larger models that exceed single-GPU
memory, later chapters will explore advanced parallelism strategies such as tensor parallelism
(splitting model layers across GPUs), pipeline parallelism (splitting model stages across GPUs),
and hybrid approaches that combine multiple parallelism techniques.
29
Introduction to Modern Distributed AI

<!-- PDF page 67 -->

Distributed inference: throughput scaling
While training focuses on reducing 
idx_ca381a67time-to-convergence, inference focuses on throughput—
how many requests you can process per second. Distributed inference allows multiple GPUs to
process different requests simultaneously, dramatically increasing throughput.
We benchmarked ResNet18 inference on FashionMNIST to measure throughput scaling. Unlike
training, inference has no gradient synchronization overhead—each GPU simply processes its
assigned requests independently. This makes distributed inference highly efficient for serving
scenarios.
There are two common approaches to distributing inference requests. The data-split pattern
(multi_gpu_inference.py) pre-divides requests among GPUs using DistributedSampler,
where each GPU processes a fixed subset of data. This approach is simple and efficient for
batch processing. The request-split pattern (multi_gpu_inference_queue.py) assigns
requests dynamically in round-robin fashion, where each GPU processes requests as they are
assigned, simulating a real queue system. This pattern is better for production serving where
requests arrive asynchronously.
Run the benchmarks. Start with the single-GPU baseline:
python code/single_gpu_inference.py --requests 1000
Then test distributed inference with the data-split pattern:
torchrun --nproc_per_node=2 code/multi_gpu_inference.py --requests 1000
torchrun --nproc_per_node=4 code/multi_gpu_inference.py --requests 1000
torchrun --nproc_per_node=8 code/multi_gpu_inference.py --requests 1000
And the request-split pattern:
torchrun --nproc_per_node=2 code/multi_gpu_inference_queue.py \
  --requests 1000
Chapter 1
30

<!-- PDF page 68 -->

Example results from benchmarking:
GPUs
Pattern
Time
Throughput
Speedup
1
Baseline
1.85s
541.00 req/s
1.00×
2
Data-split
0.98s
1025.45 req/s
1.89×
2
Request-split
1.22s
819.09 req/s
1.51×
With 2 GPUs using the data-split pattern, we achieve 1.89× speedup, nearly doubling the
throughput. The data-split pattern achieves near-linear scaling because each GPU processes
independent requests with minimal coordination overhead. The request-split pattern shows
slightly lower throughput (1.51×) due to the overhead of round-robin assignment and all GPUs
needing to iterate through the dataset, but it's more flexible for dynamic request handling in
production environments where requests arrive asynchronously.
Both patterns demonstrate the power of distributed inference: throughput scales almost
linearly with the number of GPUs, making it ideal for production serving workloads that
require high request rates. The inference patterns shown here use data parallelism, suitable for
models that fit on a single GPU. For large language models that exceed single-GPU memory,
later chapters will explore advanced techniques such as expert parallelism, sequence
parallelism, tensor parallelism, and serving frameworks like vLLM and SGLang.
Distributed AI fundamentals with PyTorch
Now that you've seen distributed training and inference in action, let's understand the
fundamental concepts and APIs that make them work.
The distributed AI stack
Distributed AI systems 
idx_84ed7197are built in layers, from high-level frameworks down to physical
hardware. Understanding this stack helps you debug issues, optimize performance, and make
informed decisions about which tools to use.
While the stack applies to all distributed frameworks (PyTorch, JAX, TensorFlow), this book
uses PyTorch as the primary example. The concepts translate to other frameworks, but the APIs
and implementation details differ. We'll focus on PyTorch's distributed APIs throughout.
31
Introduction to Modern Distributed AI

<!-- PDF page 69 -->

Figure 1.12: The Distributed AI Stack: From Framework to Physical Layer
At the top sits the framework layer. This is where you write your code—PyTorch's 
torch.distributed module, DDP, FSDP, and the rest. When you define a model and call 
loss.backward(), PyTorch handles the gradient computation and decides when
Chapter 1
32

<!-- PDF page 70 -->

communication needs to happen. You don't think about network packets or hardware links at
this level. You just write training loops and let PyTorch orchestrate the distributed operations.
Below the framework, PyTorch organizes your tensors into buckets. Instead of sending each
gradient tensor separately, DDP groups multiple tensors together. This reduces
communication overhead. If you have thousands of small gradient tensors, sending them one
by one would be inefficient. Bucketing batches them together, so you make fewer network
calls. This happens automatically—you don't control it directly, but understanding it helps
when you're debugging why communication takes longer than expected.
The collective operations layer defines what communication pattern to use. AllReduce sums
gradients across all ranks and distributes the result back. AllGather collects data from all ranks.
Broadcast sends data from one rank to all others. These are the primitives that higher-level
APIs like DDP use. When DDP synchronizes gradients, it's calling AllReduce under the hood.
This layer defines what needs to happen, not how it's implemented.
The data transfer layer is
idx_68e7a319 where the actual implementation lives. NCCL (NVIDIA Collective
Communications Library) is the most common backend for GPU training. It implements
AllReduce and other collectives in ways optimized for NVIDIA GPUs. GLOO is a CPU-based
backend, useful for testing when you don't have GPUs. PyTorch defaults to NCCL for GPU
backends and GLOO for CPU backends, which covers most use cases. MPI is another option,
mainly for CPU clusters. When you initialize a process group with backend="nccl", you're
choosing which library will handle the actual data movement.
The network topology determines how devices are connected. In a ring topology, GPUs form a
ring—each GPU sends data to the next one in the ring. This is simple but can create
bottlenecks. Fat-Tree topologies provide multiple paths between devices, reducing congestion.
Mesh and Torus topologies offer different trade-offs between complexity and bandwidth. The
topology affects how NCCL routes data, which impacts both bandwidth and latency.
Physical links carry the data. NVLink connects GPUs within a single node at high bandwidth—
roughly 600 GB/s–1.8 TB/s per GPU depending on generation (see Chapter 2). When you have
multiple GPUs in one machine, they communicate over NVLink. InfiniBand with RDMA
(Remote Direct Memory Access) enables direct memory access across nodes without involving
the CPU. This is crucial for multi-node training. PCIe connects GPUs to CPUs, and Ethernet is
slower but more common. The link layer determines the raw bandwidth available.
At the bottom sits the physical hardware—GPUs for parallel compute, TPUs for tensor
operations (see Chapter 2), CPUs for coordination. This layer determines your raw compute
capacity and memory limits. No amount of optimization in the layers above can overcome
hardware limitations here.
33
Introduction to Modern Distributed AI

<!-- PDF page 71 -->

When you call dist.all_reduce() in your code, the request flows down this entire stack.
PyTorch organizes your tensors into buckets, calls the AllReduce collective operation, NCCL
implements it using the network topology it discovers, data moves over NVLink links intra-
node or InfiniBand links inter-node, and the results end up back in GPU memory.
Understanding this flow helps when you're debugging why communication is slow or why a
distributed job hangs. Is it a topology issue? A link bandwidth problem? Or something in the
collective operation itself? Knowing the stack helps you narrow it down.
Now that we've seen how the layers fit together, let's look at the fundamental concepts you'll
work with in PyTorch. The essential building blocks are process groups, ranks, and
communication primitives. These form the foundation for all distributed operations, whether
you're using DDP or FSDP for data-parallel training, implementing custom parallelism
strategies, or building distributed inference systems.
Process Groups and Ranks
In distributed training, multiple processes work together. Each process runs on a different GPU
or node. PyTorch organizes these processes into a process group. Within a process group, each
process has a unique rank—an integer identifier starting from 0. The total number of 
idx_3181ffd7processes
is called the world size.
The term "world" refers to the entire distributed job—all processes participating in the
training or inference task. The world size is the total number of processes across all nodes and
GPUs. For example, if you're training on 2 nodes with 4 GPUs each, your world size is 8.
If you have 4 GPUs, you'll have 4 processes. Process 0 runs on GPU 0, process 1 on GPU 1, and so
on. The rank tells each process which GPU it should use and which part of the data it should
process.
There are two types of
idx_50e9027e ranks: global rank and local rank. The global rank is unique across all
processes in the entire distributed job (the world), ranging from 0 to world_size - 1. The local
rank is unique only within a single node, starting from 0 on each node. For example, in a 2-
node setup with 4 GPUs per node, node 0 has local ranks 0-3 (global ranks 0-3), and node 1 has
local ranks 0-3 (global ranks 4-7). The local rank typically corresponds to the GPU index on
that node, which is why you often see torch.cuda.set_device(local_rank) in distributed
code.
Initializing the process group
Before any distributed
idx_f4243f55 operations, you need to initialize the process group. This tells PyTorch
how processes should communicate. The most common backend for GPU training is NCCL
(NVIDIA Collective Communications Library).
Chapter 1
34

<!-- PDF page 72 -->

The basic initialization pattern looks like this:
import torch.distributed as dist
def setup(rank, world_size):
    dist.init_process_group(
        backend="nccl",  # Use NCCL for GPU communication
        rank=rank,       # This process's rank
        world_size=world_size  # Total number of processes
    )
    torch.cuda.set_device(rank)  # Set which GPU this process uses
The simplest test to verify your distributed setup works is in code/
distributed_basic_test.py. It's a basic distributed test that verifies process group
initialization and communication. It doesn't use DDP—it just tests that multiple processes can
communicate.
Test with multiple GPUs:
torchrun --nproc_per_node=2 code/distributed_basic_test.py
If you only have one GPU but want to test the distributed logic, simulate multiple processes on
a single GPU:
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=2 code/multi_gpu_simulation.py
Either way, you'll see "Rank 0 says hello" and "Rank 1 says hello" printed from different
processes, confirming that your distributed setup works.
When you start running distributed training or inference with torchrun, you might notice a
warning about OMP_NUM_THREADS. This happens because PyTorch wants to control CPU thread
usage to avoid overloading your system. You can
idx_1de06fad silence the warning by setting 
OMP_NUM_THREADS=4 (or whatever value fits your system) right before the torchrun command:
OMP_NUM_THREADS=4 torchrun --nproc_per_node=2 code/distributed_basic_test.py
Set it in your shell before torchrun starts—setting it inside your Python script won't work
because torchrun checks the environment before launching your processes.
35
Introduction to Modern Distributed AI

<!-- PDF page 73 -->

Collective operations
Collective operations are the building
idx_a9c339d2 blocks of distributed communication. They define how
data moves between processes. Each operation has a specific use case. Understanding them
helps you choose the right one for your task and debug communication issues.
PyTorch provides eight main collective operations. Let's walk through each one with code
examples.
AllReduce
Figure 1.13: AllReduce Operation: Reduction Across All Ranks
As shown in Figure 1.13, AllReduce 
idx_43d9f7d2is the most common operation in distributed training. It
performs a reduction (sum, max, min) across all ranks and stores the result in every rank's
buffer. This is an all-to-all communication
idx_6f613b34 pattern where every rank contributes data and
every rank receives the aggregated result.
AllReduce is the fundamental building block of data-parallel training. In
DistributedDataParallel (DDP), each rank computes gradients on its local data shard during
the backward pass. These local gradients must be synchronized across all ranks to ensure
model consistency. DDP uses AllReduce to sum gradients from all ranks and distributes the
averaged result back to every rank[7]. After AllReduce, all ranks have identical gradient values,
allowing them to update their model parameters in lockstep. Without AllReduce, each rank
would update parameters using only its local gradients, causing model divergence and training
instability.
The reduction operation can be SUM (most common for gradients), MAX (for finding
maximum values), MIN (for finding minimum values), or PRODUCT (rarely used). For gradient
synchronization, SUM is used, and the result is typically divided by world_size to compute the
average. This averaging ensures that the effective batch size scales with the number of ranks—
training with 8 GPUs processes 8× more data per step than single-GPU training.
AllReduce is more efficient than the equivalent sequence of Reduce followed by Broadcast.
While both achieve the same result, NCCL optimizes AllReduce as a single operation using
Chapter 1
36

<!-- PDF page 74 -->

algorithms like ring AllReduce or tree AllReduce, which minimize communication steps and
bandwidth usage. The ring algorithm, for example, requires only (world_size - 1)
communication steps, compared to 2 × (world_size - 1) steps for the Reduce+Broadcast
sequence.
# Each rank has different input
tensor = torch.tensor([rank + 1, rank + 2, rank + 3], device=device)
# After all_reduce with SUM, all ranks have the same result
dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
# Result: [sum(1..world_size), sum(2..world_size+1), sum(3..world_size+2)]
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_allreduce.py
The idx_a2b80140 communication cost of AllReduce scales with both data size and world size, but optimized
idx_d9691079
implementations like NCCL's ring AllReduce achieve near-linear scaling efficiency. For large
models with millions of parameters, AllReduce can become a bottleneck, which is why
techniques like gradient compression, bucketing, and overlapping communication with
computation are crucial for performance.
AllGather
Figure 1.14: AllGather Operation: Gathering Data from All Ranks
As illustrated in Figure 1.14, AllGather 
idx_8f0166e2collects data from all ranks and distributes the
concatenated result to every rank. Each rank contributes N values, and every rank receives
world_size × N values. The output is ordered by rank
idx_0cce86b0 index, with rank 0's data first, followed by
rank 1's data, and so on. This is an all-to-all communication pattern where every rank both
sends and receives data from all other ranks.
37
Introduction to Modern Distributed AI

<!-- PDF page 75 -->

AllGather is essential when you need every rank to have a complete view of data distributed
across all ranks. Unlike AllReduce, which aggregates data (sum, max, min), AllGather preserves
all individual contributions and concatenates them. This makes AllGather ideal for collecting
embeddings, feature representations, or intermediate activations from all GPUs for global
operations like attention mechanisms, batch normalization across ranks, or distributed
evaluation metrics.
In Fully Sharded Data Parallel (FSDP) training, AllGather is used to reconstruct full parameter
shards before forward and backward passes. Each rank holds a shard of the model parameters,
and AllGather collects all shards so each rank can compute on the complete model. After
computation, the shards are redistributed using ReduceScatter. This pattern allows training
models larger than single-GPU memory while maintaining parameter consistency.
Other common use cases include collecting predictions from all ranks for ensemble evaluation,
gathering feature maps for cross-rank attention in transformer models, collecting statistics for
distributed batch normalization, and synchronizing embeddings or token representations in
language model training. AllGather is also used in pipeline parallelism to collect outputs from
different pipeline stages.
# Each rank has different input
input_tensor = torch.tensor([rank * 10 + 1, rank * 10 + 2], device=device)
# Prepare output list
output_list = [torch.zeros_like(input_tensor) for _ in range(world_size)]
dist.all_gather(output_list, input_tensor)
# All ranks now have: [rank0_data, rank1_data, ..., rankN_data]
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_allgather.py
The communication cost of AllGather scales with data size and world size. Each rank sends N
values and receives world_size × N values, so the total data movement is world_size² × N. This
quadratic scaling makes AllGather expensive for large world sizes, which is why FSDP and
other sharding strategies use AllGather selectively and combine it
idx_04c38876 with ReduceScatter to
idx_1fd1fdd1
minimize communication overhead.
Chapter 1
38

<!-- PDF page 76 -->

Broadcast
As shown in Figure 1.15, Broadcast 
idx_d45e6d27copies data from a root rank to all other ranks. Only the root
rank needs to have the data initially. After the operation, all ranks have identical data. This is a
one-to-all communication
idx_edccf7f9 pattern—the simplest form of data distribution in distributed
systems.
Broadcast is fundamental to distributed training initialization. When you start training, rank 0
typically loads the model weights, optimizer state, or checkpoint data. These must be
distributed to all ranks so every process starts with identical model parameters. Without
Broadcast, each rank would need to independently load the same data, which wastes I/O
bandwidth and storage access. Broadcast ensures all ranks begin training with synchronized
state.
Figure 1.15: Broadcast Operation: Sending Data from Root to All Ranks
Use Broadcast for distributing model weights after loading from disk, sharing
hyperparameters (learning rate, batch size, training configuration), synchronizing random
seeds for reproducibility, and sending control signals or flags to coordinate distributed
execution. In custom parallelism strategies, Broadcast is used to replicate model shards or
synchronize state across pipeline stages.
Broadcast is also a building 
idx_33f155f8block for other collective operations. As mentioned in the
AllReduce section, AllReduce 
idx_37d875ffcan be decomposed into Reduce (collect data to root) followed by
AllReduce Decomposition ReduceScatter followed by AllGather is equivalent to
AllReduce. Some systems use this decomposition for optimization, particularly in FSDP,
where the ReduceScatter and AllGather operations can be overlapped with
computation to hide communication latency.
Note
39
Introduction to Modern Distributed AI

<!-- PDF page 77 -->

Broadcast (distribute result back to all ranks). However, NCCL optimizes AllReduce as a single
operation, making it more efficient than the two-step decomposition.
root = 0
if rank == root:
    tensor = torch.tensor([10.0, 20.0, 30.0], device=device)
else:
    tensor = torch.zeros(3, device=device)
# After broadcast, all ranks have [10.0, 20.0, 30.0]
dist.broadcast(tensor, src=root)
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_broadcast.py
The communication cost of Broadcast scales with the data size but is independent of the
number of ranks—the root sends the same amount of data regardless of world size. This makes
Broadcast efficient for distributing large tensors (like model weights) across many GPUs, as the
bandwidth is amortized across all receiving ranks.
Reduce
As illustrated in Figure 1.16, Reduceidx_3e00518a performs the same reduction as AllReduce, but only the
root rank receives the result. Other ranks' buffers are unchanged. This is an all-to-one
communication pattern, where data flows from 
idx_979b42e3all ranks toward a single destination.
Reduce is more efficient than AllReduce when only one rank needs the aggregated result. Since
AllReduce distributes the result to all ranks, it requires an additional Broadcast step that
Reduce avoids. This saves bandwidth and reduces communication overhead when the
aggregated data is only needed for centralized operations like logging, checkpointing, or
decision-making.
Chapter 1
40

<!-- PDF page 78 -->

Figure 1.16: Reduce Operation: Reduction to Root Rank Only
The primary use case for Reduce is collecting metrics and statistics from all ranks to rank 0.
During training, each rank computes local metrics (loss, accuracy, gradient norms) on its data
shard. Reduce aggregates these metrics so rank 0 can log the global statistics, save checkpoints
with aggregated values, or make training decisions (early stopping, learning rate scheduling)
based on global state. Other common use cases include collecting validation results from all
ranks, aggregating profiling data for performance analysis, and gathering error counts or
convergence indicators for distributed monitoring.
Unlike AllReduce, which ensures all ranks have synchronized state, Reduce leaves other ranks'
buffers unchanged. This means after
idx_e589f1cc Reduce, only the root rank has the aggregated result—
other ranks still have their original
idx_b6daf127 local values. If you need all ranks to have the result, use
AllReduce instead or follow Reduce with a Broadcast operation.
root = 0
tensor = torch.tensor([rank + 1, rank + 2, rank + 3], device=device)
dist.reduce(tensor, dst=root, op=dist.ReduceOp.SUM)
# Only root has the sum; other ranks unchanged
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_reduce.py
Reduce followed by Broadcast is equivalent to AllReduce. However, NCCL optimizes AllReduce
as a single operation, making it more efficient than the explicit two-step sequence. Use Reduce
only when you specifically need the aggregated result on a single rank and don't need to
distribute it back to others.
41
Introduction to Modern Distributed AI

<!-- PDF page 79 -->

Gather
As shown in Figure 1.17, Gather collects 
idx_5f3f1cebdata from all ranks to the root rank. Each rank sends N
values, and the root 
idx_d6d2311breceives world_size × N values concatenated and ordered by rank index.
This is an all-to-one communication pattern, where data flows from all ranks toward a single
destination.
Gather is the inverse of Scatter and is essential for centralized operations in distributed
training. Unlike AllGather, which distributes collected data back to all ranks, Gather only sends
data to the root rank, making it more efficient when only one rank needs the complete dataset.
This is particularly useful for I/O operations, logging, checkpointing, and centralized decision-
making.
The primary use case for Gather is collecting results from all ranks to rank 0 for processing or
saving. During training, each rank computes predictions, metrics, or intermediate results on its
local data shard. Gather collects these results so rank 0 can aggregate them, save checkpoints,
log global statistics, or perform centralized evaluation. Other common use cases include
collecting validation predictions for ensemble evaluation, gathering feature representations for
centralized analysis, collecting debugging information from all ranks, and aggregating model
outputs for final inference or serving.
Figure 1.17: Gather Operation: Collecting Data from All Ranks to Root
The output ordering is deterministic—rank 0's data comes first, followed by rank 1's data, and
so on. This ordering is crucial when reconstructing distributed data structures or when rank
order matters for downstream processing. Theidx_7d36e648 root rank must pre-allocate the output list with
space for all ranks' contributions, while 
idx_d0ec41f7non-root ranks pass None for the output list parameter.
Chapter 1
42

<!-- PDF page 80 -->

root = 0
input_tensor = torch.tensor([rank * 10 + 1, rank * 10 + 2], device=device)
if rank == root:
    output_list = [torch.zeros_like(input_tensor) for _ in range(world_size)]
    dist.gather(input_tensor, output_list, dst=root)
# Root has all data concatenated
else:
    dist.gather(input_tensor, None, dst=root)
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_gather.py
The communication cost of Gather scales with data size and world size. The root rank receives
world_size × N values, so bandwidth requirements increase linearly with the number of ranks.
For large datasets, this can create a bottleneck at rank 0, which is why AllGather is preferred
when all ranks need the collected data, as it distributes the bandwidth load across all ranks.
Scatter
Figure 1.18: Scatter Operation: Distributing Data from Root to All Ranks
As illustrated in Figure 1.18, Scatter
idx_7e10e8ce is the inverse of Gather. The root rank distributes data to all
ranks, with each rank receiving a different chunk. This is a one-to-all communication pattern
where a single source distributes different 
idx_21e46ea3data to multiple destinations.
Scatter is essential for initializing distributed training when data needs to be partitioned
across ranks. Unlike Broadcast, which sends identical data to all ranks, Scatter sends different
chunks to each rank, enabling data parallelism where each rank processes a unique subset of
43
Introduction to Modern Distributed AI

<!-- PDF page 81 -->

the dataset. This is particularly useful for distributing large datasets that are too big to fit on a
single rank, or when you want to pre-partition data for efficient distributed processing.
The primary use case for Scatter is distributing different data chunks from one rank to all
ranks, such as splitting a large dataset across GPUs. The root rank prepares a list of tensors, one
for each rank, and Scatter distributes them so rank 0 receives the first chunk, rank 1 receives the
second chunk, and so on. Other common use cases include distributing model shards in
custom parallelism strategies, splitting input batches across ranks for data-parallel processing,
distributing configuration parameters that differ per rank, and initializing distributed state
with rank-specific data.
The root rank must prepare a scatter_list containing world_size tensors, each of the same
shape. Each rank receives the tensor corresponding to its rank index. Non-root ranks pass None
for the scatter_list parameter, as they don't need to provide input data. All ranks must pre-
allocate the output_tensor with the correct shape to receive their chunk.
root = 0
if rank == root:
    scatter_list = [torch.tensor([r * 10 + 1, r * 10 + 2], device=device)
for r in range(world_size)]
output_tensor = torch.zeros(2, device=device)
if rank == root:
    dist.scatter(output_tensor, scatter_list=scatter_list, src=root)
else:
    dist.scatter(output_tensor, scatter_list=None, src=root)
# Each rank receives its chunk
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_scatter.py
The communication cost of Scatter scales with data size but is independent of world size from
the root's perspective—the root sends the same total amount of data regardless of the number
of ranks. However, in practice, Scatter is often less efficient than using DistributedSampler for
data partitioning, as DistributedSampler avoids the need to load all data on rank 0 before
distribution.
Chapter 1
44

<!-- PDF page 82 -->

ReduceScatter
Figure 1.19: ReduceScatter Operation: Reduce Then Scatter
As shown in Figure 1.19, ReduceScatter 
idx_59fb0574combines Reduce and Scatter. It performs a reduction
across all ranks, then 
idx_5e9e6b50scatters the result in equal-sized chunks. Each rank receives a different
chunk based on its rank index. This is a key operation in sharded parallelism strategies,
enabling efficient gradient synchronization and parameter update distribution.
ReduceScatter is fundamental to Fully Sharded Data Parallel (FSDP) training. In FSDP, model
parameters are sharded across ranks, with each rank holding a fraction of the total parameters.
During the backward pass, each rank computes gradients for its local parameter shard.
However, since parameters are sharded, gradients from all ranks must be reduced and then
redistributed so each rank updates its shard with the corresponding gradient chunk.
ReduceScatter performs this operation efficiently in a single step, avoiding the overhead of
separate Reduce and Scatter operations.
The input to ReduceScatter is structured as a list of tensors on each rank, where each tensor
corresponds to a shard that will be reduced with corresponding shards from other ranks. After
reduction, each rank receives the reduced chunk corresponding to its rank index. This pattern
ensures that rank 0 gets the first chunk of the reduced result, rank 1 gets the second chunk, and
so on, maintaining shard alignment with the parameter distribution.
Use ReduceScatter in FSDP and other sharded parallelism strategies where each rank needs a
shard of the reduced result. This includes gradient synchronization in FSDP (reducing
gradients and distributing shards), parameter update distribution after optimization, gradient
accumulation across micro-batches in large model training, and custom sharding strategies
that require per-shard reductions.
45
Introduction to Modern Distributed AI

<!-- PDF page 83 -->

# Each rank has input of size world_size * N
input_list = [torch.tensor([rank * 10 + i, rank * 10 + i + 1], device=device)
for i in range(world_size)]
input_tensor = torch.cat(input_list)
# Each rank receives a chunk of the reduced result
output_tensor = torch.zeros(2, device=device)
dist.reduce_scatter(output_tensor, input_list, op=dist.ReduceOp.SUM)
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_reducescatter.py
The communication cost of ReduceScatter is similar to AllReduce, but the output is distributed
rather than replicated. Each rank sends world_size × N values (for reduction) and receives N
values (its shard), resulting in more efficient memory usage than AllReduce when only shards
are needed. ReduceScatter followed by AllGather is equivalent to AllReduce, and some systems
use this decomposition for optimization, particularly in FSDP where the operations can be
overlapped with computation.
AlltoAll
Figure 1.20: AlltoAll Operation: All-to-All Communication
As illustrated in Figure 1.20, AlltoAll 
idx_d6edfa31is the most general operation. Each rank sends different
data to every other rank. Each rank 
idx_19c24834provides world_size chunks and receives world_size chunks
—one from each rank. This creates a complete all-to-all communication pattern where every
rank exchanges data with every other rank simultaneously.
AlltoAll is the most complex and general collective operation, enabling sophisticated
communication patterns that other collectives cannot express. Unlike AllGather, which
Chapter 1
46

<!-- PDF page 84 -->

concatenates data from all ranks, AlltoAll allows each rank to send different data to each
destination rank, creating a personalized communication pattern. This flexibility makes
AlltoAll essential for tensor parallelism, where different parts of tensors need to be exchanged
between ranks in specific patterns.
The primary use case for AlltoAll is tensor parallelism, where model layers are split across
ranks and different tensor slices need to be exchanged. For example, in column-parallel linear
layers, each rank holds a different column slice of the weight matrix. During the forward pass,
input activations must be distributed across ranks (one slice per rank), and during the
backward pass, output gradients must be collected and redistributed. AlltoAll handles these
complex exchange patterns efficiently. Other common use cases include sequence parallelism
in transformer models (exchanging sequence chunks), expert parallelism in Mixture-of-
Experts models (routing tokens to different experts), and custom parallelism strategies
requiring arbitrary data exchanges.
Each rank prepares an input_list containing world_size chunks, where chunk[i] is sent to rank
i. After AlltoAll, each rank receives an output_list where output_list[i] contains data received
from rank i. This creates a complete permutation of data across all ranks, enabling complex
communication topologies that cannot be achieved with simpler collectives.
# Each rank prepares data to send to each other rank
input_list = []
for dst_rank in range(world_size):
    chunk = torch.tensor([rank * 100 + dst_rank * 10 + 1,
                         rank * 100 + dst_rank * 10 + 2], device=device)
    input_list.append(chunk)
# Each rank receives data from all ranks
output_list = [torch.zeros(2, device=device) for _ in range(world_size)]
dist.all_to_all(output_list, input_list)
Run the demo:
OMP_NUM_THREADS=1 torchrun --nproc_per_node=2 code/collective-operation/
demo_alltoall.py
The communication cost of AlltoAll is the highest among all collectives, as it requires every
rank to send data to every other rank. The total data movement is world_size² × chunk_size,
creating quadratic scaling with world size. This makes 
idx_c6914700AlltoAll expensive for large world sizes,
which is why it's used
idx_7f2c1b75 selectively in tensor parallelism and other advanced parallelism
strategies where the communication pattern cannot be expressed with simpler collectives.
47
Introduction to Modern Distributed AI

<!-- PDF page 85 -->

Choosing the right operation
So when do you use which 
idx_5213928doperation? For gradient synchronization, AllReduce (see Figure 1.13)
is the standard choice. DDP uses it automatically when you wrap your model—you don't need
to call it yourself. If you need to collect embeddings or metrics from all ranks, AllGather (see 
Figure 1.14) is what you want. It gives every rank a copy of data from all other ranks.
When you have data on one rank that needs to go to everyone else, Broadcast (see Figure 1.15) is
the simplest option. Think of it as one-to-all communication. The inverse is Gather (see Figure
1.17)—when all ranks have data and you need to collect it on one rank, usually rank 0 for
logging or saving. Scatter (see Figure 1.18) does the opposite, distributing different chunks from
one rank to all others.
For sharded parallelism strategies like FSDP, you'll see ReduceScatter (see Figure 1.19) and
AlltoAll (see Figure 1.20). ReduceScatter combines reduction with scattering, which is efficient
when each rank only needs a shard of the result. AlltoAll is the most general case, where every
rank sends different data to every other rank. This shows up in tensor parallelism.
Most of the time, you won't call these operations directly. DDP handles AllReduce (see Figure
1.13) for you during gradient synchronization. FSDP uses ReduceScatter (see Figure 1.19) and
AllGather (see Figure 1.14) under the hood. But understanding what each operation does helps
when you're debugging why communication is slow or when you need to implement custom
parallelism strategies that the standard APIs don't cover.
DistributedDataParallel (DDP)
Among the various distributed training 
idx_efeabe7astrategies, DDP is the simplest to understand and use.
It requires minimal changes to your single-GPU training code, and it's the most common
starting point for distributed training. This section provides a brief overview of DDP. Chapter 3
covers DDP in depth with detailed implementation, optimization techniques, and best
practices.
AlltoAll Requires NCCL
AlltoAll requires the NCCL backend. GLOO (CPU backend) doesn't support it. If you see
an error with ‑‑use_cpu, switch to GPU mode. This limitation exists because AlltoAll's
complex communication pattern benefits significantly from GPU-optimized
communication libraries like NCCL.
Note
Chapter 1
48

<!-- PDF page 86 -->

DDP wraps a model for data-parallel distributed training. When you wrap a model with DDP,
PyTorch automatically synchronizes gradients across all processes. Each process computes
gradients on its local data, then DDP averages these gradients before updating the model.
DDP assumes each process has a complete copy of the model. Only the data is partitioned—
each process trains on a different subset, but all processes maintain identical model
parameters after each training step. DDP works well when your model fits on a single GPU. For
larger models, FSDP (Fully Sharded Data Parallel) shards the model across GPUs while still
using data parallelism. Later chapters will cover FSDP and other parallelism strategies like
tensor parallelism and pipeline parallelism.
Wrap a model with DDP:
from torch.nn.parallel import DistributedDataParallel as DDP
model = YourModel().cuda(rank)
model = DDP(model, device_ids=[rank])
After wrapping, use the model exactly 
idx_579b7316as you would in single-GPU training. DDP handles
synchronization during loss.backward().
DistributedSampler
Each process should train on 
idx_4ba16cfadifferent data, so you need a DistributedSampler. It splits the
dataset so each process gets a unique subset. Without it, all processes see the same data,
defeating the purpose of distributed training.
from torch.utils.data import DataLoader, DistributedSampler
sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,  # Total number of processes
    rank=rank  # This process's rank
)
dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
Call sampler.set_epoch(epoch) at the start of each epoch to ensure data shuffling works
correctly across epochs.
49
Introduction to Modern Distributed AI

<!-- PDF page 87 -->

Launching distributed jobs
The modern approach uses torchrun, which 
idx_4e99370chandles process spawning automatically:
torchrun --nproc_per_node=2 code/multi_gpu_ddp.py
This launches 2 processes on the current machine. For multi-node training, specify ‑‑nnodes, 
‑‑node_rank, and ‑‑master_addr as well.
This command uses several distributed primitives we've covered: init_process_group() to
set up communication, barrier() to synchronize dataset downloading, DistributedSampler
to partition data, and DDP, which internally uses allreduce() to synchronize gradients during 
loss.backward().
This chapter walked through resource estimation, decision frameworks, and practical
examples for distributed AI systems. The core idea is simple: estimate your requirements first,
then decide whether you actually need distributed systems. Don't assume you need them—
calculate memory and compute needs, check if your model fits, and only then consider
distribution.
Now that we understand when and why to use distributed systems, we need to understand the
hardware they run on. The next chapter explores GPU hardware, networking topologies, and
the fundamental parallelism strategies that make distributed AI possible. Understanding these
foundations is crucial for making informed decisions about which distributed approach to use.
Code summary
torch.distributed: Core module for distributed computing in PyTorch (training and
inference)
dist.init_process_group(): Initialize the process group for distributed
communication with backends (NCCL, Gloo)
dist.all_reduce(): Apply reduction (sum, max, min, etc.) to tensors across all ranks
and stores result in all ranks
dist.all_gather(): Collective operation that gathers tensors from all ranks and
concatenates them on all ranks
dist.broadcast(): Broadcasts a tensor from the source rank to all other ranks
dist.reduce(): Reduces tensors from all ranks to a single destination rank (typically
rank 0)
dist.gather(): Gathers tensors from all ranks to a single destination rank
• 
• 
• 
• 
• 
• 
• 
Chapter 1
50

<!-- PDF page 88 -->

dist.scatter(): Scatters a list of tensors from the source rank to all other ranks
dist.reduce_scatter(): Reduces tensors across all ranks and scatters the result to all
ranks
dist.all_to_all(): Sends different data chunks from each rank to every other rank
References
The tilde (~) indicates approximate parameter counts. Many large models are closed-
source, so exact parameter counts are not publicly disclosed. These approximations are
based on inference from model architecture, training costs, and industry estimates.
Wu, "The LLM Parameter Lie," Summer in Charlotte (diary), June 7, 2026. https://
wu-99.com/diary/20260607.html#the-llm-parameter-lie. Discusses MoE total vs.
active parameters, unreliable regression-based probes, industry estimates for frontier
closed models (GPT-4 ~1.76T total, Claude Opus 4.x ~5T MoE, GPT-5/Gemini 3.1 in a
~2T–5T band), and Claude Mythos 5 as the first publicly discussed ~10T-class model
(~800B–1.2T active per token).
SemiAnalysis, "GPT-4 Architecture, Infrastructure, Training Dataset, Costs, Vision,
MoE," 2023; Epoch AI, "Compute Trends Across Three eras of Machine Learning," 2023
Epoch AI, "Trends in GPU price-performance," 2024; SemiAnalysis, "The Cost of
Training Large Language Models," 2023; OpenAI, "GPT-4 Technical Report," 2023
Llama 4 in vLLM - https://blog.vllm.ai/2025/04/05/llama4.html
Training estimates assume Adam optimizer and moderate batch size. Actual values
vary based on architecture, sequence length, and batch size.
AllReduce is the most common collective operation in distributed training
Exercises
Process group initialization
Implement a function to initialize a distributed process group with proper error handling.
Requirements:
Function signature: setup_distributed(rank, world_size, backend='nccl')
Initialize the process group using torch.distributed.init_process_group()
Set the CUDA device for the current rank: torch.cuda.set_device(rank)
Add error handling for cases where CUDA is not available
• 
• 
• 
1. 
2. 
3. 
4. 
5. 
6. 
7. 
• 
• 
• 
• 
51
Introduction to Modern Distributed AI

<!-- PDF page 89 -->

Return True if successful, False otherwise
Print a message indicating successful initialization with rank and world_size
Test your function:
import torch.distributed as dist
import os
# Simulate rank and world_size from environment
rank = int(os.environ.get('RANK', 0))
world_size = int(os.environ.get('WORLD_SIZE', 1))
if setup_distributed(rank, world_size):
print(f"Rank {rank}/{world_size} initialized successfully")
    dist.destroy_process_group()
Manual AllReduce implementation
Implement a manual gradient averaging function using AllReduce, simulating what DDP does
internally.
Requirements:
Function signature: average_gradients(model, world_size)
Iterate through all parameters in the model
For each parameter with requires_grad=True: 
Use dist.all_reduce() with op=dist.ReduceOp.SUM to sum gradients across all
ranks
Divide the gradient by world_size to get the average
Handle the case where gradients might be None (skip those parameters)
Test your function:
import torch
import torch.nn as nn
import torch.distributed as dist
# Create a simple model
model = nn.Linear(10, 1).cuda()
loss_fn = nn.MSELoss()
• 
• 
• 
• 
• 
◦ 
◦ 
• 
Chapter 1
52

<!-- PDF page 90 -->

# Forward and backward pass
x = torch.randn(32, 10).cuda()
y = torch.randn(32, 1).cuda()
output = model(x)
loss = loss_fn(output, y)
loss.backward()
# Average gradients across ranks
average_gradients(model, world_size=2)
# Verify gradients are averaged (should be same on all ranks after all_reduce)
print(f"Gradient on rank {rank}: {model.weight.grad}")
Broadcast with verification
Implement a function that broadcasts a tensor from rank 0 to all other ranks and verifies the
result.
Requirements:
Function signature: broadcast_and_verify(tensor, root=0)
If current rank is root: create or use the provided tensor
If current rank is not root: create a zero tensor of the same shape
Use dist.broadcast() to send data from root to all ranks
After broadcast, verify that all ranks have identical data
Return the broadcasted tensor and a boolean indicating if verification passed
Test your function:
import torch
import torch.distributed as dist
rank = dist.get_rank()
world_size = dist.get_world_size()
if rank == 0:
# Root rank creates data
    data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device='cuda')
else:
    data = None
• 
• 
• 
• 
• 
• 
53
Introduction to Modern Distributed AI

<!-- PDF page 91 -->

result, verified = broadcast_and_verify(data, root=0)
print(f"Rank {rank}: {result}, Verified: {verified}")
DistributedSampler wrapper
Create a wrapper class for DistributedSampler that automatically handles epoch setting.
Requirements:
Class name: AutoEpochDistributedSampler
Inherit from torch.utils.data.distributed.DistributedSampler
Override __iter__() to automatically call set_epoch() with an internal epoch counter
Add a method reset() to reset the epoch counter
Add a method get_epoch() to return the current epoch number
The sampler should increment the epoch counter each time __iter__() is called
Test your function:
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist
# Dummy dataset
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
# Iterate through epochs - epoch should auto-increment
• 
• 
• 
• 
• 
• 
Chapter 1
54

<!-- PDF page 92 -->

for epoch in range(3):
for batch in dataloader:
pass
# Process batch
print(f"Epoch {sampler.get_epoch()} completed")
Gradient synchronization timing
Write a script that measures the time taken for gradient synchronization using AllReduce.
Requirements:
Function signature: measure_sync_time(model, num_iterations=10)
Create a model with configurable size (number of parameters)
Run forward and backward pass
Time the dist.all_reduce() operation for all gradients
Return average synchronization time in milliseconds
Test with different model sizes (1M, 10M, 100M parameters) and different world sizes
Print results showing how sync time scales with model size and world size
Test your function:
import torch
import torch.nn as nn
import time
import torch.distributed as dist
def create_model(num_params):
"""Create a simple model with approximately num_params parameters"""
# Simple linear layers to approximate parameter count
    layers = []
# Rough calculation: for Linear(in, out), params = in * out + out
# This is simplified - adjust as needed
return nn.Sequential(
        nn.Linear(1000, num_params // 2000),
        nn.ReLU(),
        nn.Linear(num_params // 2000, 10)
    ).cuda()
model_sizes = [1e6, 10e6, 100e6]  # 1M, 10M, 100M parameters
for size in model_sizes:
• 
• 
• 
• 
• 
• 
• 
55
Introduction to Modern Distributed AI

<!-- PDF page 93 -->

model = create_model(int(size))
    sync_time = measure_sync_time(model, num_iterations=10)
print(f"Model size: {size/1e6:.1f}M params, "
f"Avg sync time: {sync_time:.2f} ms, "
f"World size: {dist.get_world_size()}")
Expected learning outcomes
After completing these exercises, you should be able to:
Calculate memory requirements for different model sizes and precisions
Initialize distributed process groups correctly
Understand how gradient synchronization works in DDP
Use collective operations (AllReduce, Broadcast) effectively
Work with DistributedSampler for data partitioning
Measure and analyze communication overhead in distributed training
Get this book's PDF version and more
Scan the QR code (or go to packtpub.com/unlock). Search for this book by name, confirm the
edition, and then follow the steps on the page.
Note: Keep your invoice handy. Purchases made directly from Packt don't require an invoice.
• 
• 
• 
• 
• 
• 
Chapter 1
56


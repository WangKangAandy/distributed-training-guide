# Chapter 6: Distributed Inference and vLLM

> English source extracted from PDF pages 304-355.

<!-- PDF page 304 -->

6
Distributed Inference and vLLM
Serving large language models at scale with high throughput and low latency
Inference is the new web app.
Clayton Coleman, Distinguished Engineer at Google
From training to inference
The previous chapters covered how to train large models across multiple GPUs—state sharding
with ZeRO and FSDP, computation sharding with Megatron's tensor and pipeline parallelism.
But training is only half the equation. Once you have a trained model, you need to serve it to
users, and serving brings an entirely different set of challenges.
Trainingidx_475a3a81 optimizes for throughput: process as many tokens as possible per second, amortized
over long training runs. Inference optimizes for latency and throughput simultaneously: users
expect responses in milliseconds, while the system must handle thousands of concurrent
requests. Training processes fixed batch sizes; inference must handle variable-length requests
arriving at unpredictable times. Training can checkpoint and restart; inference must always be
available.
The memory characteristics also differ fundamentally. During training, memory is dominated
by optimizer states (momentum, variance) and activation checkpoints. During inference, there
are no optimizer states—memory is dominated by model weights and
idx_499a328b the KV cache, the key-
value pairs stored from previous tokens to avoid recomputation during autoregressive
generation. For long sequences, the KV cache can exceed the model weights in size.
This chapter introduces vLLM, the inference 
idx_d5c6ed14engine that made PagedAttention and continuous
batching standard in production LLM serving. We'll explore how PagedAttention

<!-- PDF page 305 -->

revolutionized KV cache management, how continuous batching keeps GPUs busy as requests
arrive and finish, and how distributed inference patterns let you serve models that exceed a
single GPU's memory.
Introduction to vLLM
When researchers at UC Berkeley set out to build a better LLM serving system in 2023, they
faced a fundamental 
idx_bae60dd8question: why do existing systems waste so much GPU memory? The
answer led them to create vLLM (virtual Large Language Model), an inference engine that
revolutionized how we think about KV cache management.
The key insight was that traditional serving systems treat KV cache like a monolithic block—
allocating contiguous memory for each request and hoping for the best. This approach,
borrowed from training frameworks, works poorly for inference where requests arrive
unpredictably, have wildly different lengths, and finish at different times. vLLM's
breakthrough was to apply operating system concepts—specifically, virtual memory and
paging—to KV cache management. The result is PagedAttention, which we'll explore in detail
later in this chapter.
Today, vLLM 
idx_8044b88bhas become the de facto standard for LLM serving, powering production
deployments at companies ranging from startups to hyperscalers. Its combination of high
throughput, memory efficiency, and ease of use makes it an excellent starting point for
understanding distributed inference.
Prerequisites
vLLM runs on Linux with 
idx_52e0839cPython 3.10 or later. You'll need an NVIDIA GPU with CUDA support
—while vLLM also supports AMD GPUs and other accelerators, NVIDIA remains the most
common deployment target. Make sure you have a compatible CUDA version installed; vLLM's
pip package typically bundles the necessary CUDA runtime, but having a matching driver is
essential.
Installation
vLLM can be 
idx_4bc3913finstalled using several methods. Docker is the quickest way to try vLLM
without installing dependencies locally.
Docker Setup
Docker provides the quickest way to get 
idx_4726b7c4started with vLLM without installing dependencies
locally. Pre-built images are available on the vLLM Docker Hub page
https://hub.docker.com/r/vllm/vllm-openai.
Chapter 6
268

<!-- PDF page 306 -->

vLLM supports a wide range of model architectures. For text generation, you can use base
models like facebook/opt‑125m with the /v1/completions endpoint, or instruction-tuned
chat models like Qwen/Qwen2.5‑0.5B‑Instruct with the /v1/chat/completions endpoint.
vLLM also supports embedding models and multimodal models—check the official
documentation for the full list of supported architectures.[1]
The vLLM server exposes an OpenAI-compatible API with endpoints for completions, chat
completions, embeddings, and more. For a complete list of endpoints with detailed
descriptions and usage examples, see the OpenAI-Compatible API Endpoints section in the
Appendix.
Pull the Latest Image
Pull the latest Docker image. The image requires approximately 8GB of disk space.
docker pull vllm/vllm-openai:latest
Run the Docker Container
The Docker image runs an OpenAI-compatible server. To serve a base model like facebook/
opt‑125m, run:
docker run --runtime nvidia --gpus all \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface --env "HF_TOKEN=$HF_TOKEN" 
\
  -p 8000:8000 --ipc=host vllm/vllm-openai:latest \
  facebook/opt-125m
Here are some small models suitable for learning purposes:
Model Name in HF
Model Type
Params
facebook/opt‑125m
Base
125M
Qwen/Qwen2.5‑0.5B‑Instruct
Chat/Instruct
0.5B
meta‑llama/Llama‑3.2‑1B‑Instruct
Chat/Instruct
1B
meta‑llama/Llama‑3.2‑1B
Base
1B
microsoft/Phi‑tiny‑MoE‑instruct
MoE/Instruct
~500M (active)
269
Distributed Inference and vLLM

<!-- PDF page 307 -->

Model Name in HF
Model Type
Params
sentence‑transformers/all‑MiniLM‑L6‑v2
Embedding
22M
To use any of these models, replace the model name in the Docker command:
... vllm/vllm-openai:latest <MODEL_NAME>
For example:
... vllm/vllm-openai:latest meta-llama/Llama-3.2-1B-Instruct
The ‑‑runtime nvidia ‑‑gpus all flag enables GPU access. To use specific GPUs, replace 
‑‑gpus all with ‑‑gpus '"device=0"' for a single GPU or ‑‑gpus '"device=0,1"' for
multiple GPUs. You can also set ‑‑env "CUDA_VISIBLE_DEVICES=0,1" to limit visible GPUs.
The ‑v $HOME/.cache/huggingface:/root/.cache/huggingface volume mount shares your
local Hugging Face cache with the container, avoiding
idx_65a5f10e repeated model downloads. The
container path /root/.cache/huggingface assumes the container runs as root. Adjust this
path if your container uses a different user or set the HF_HOME environment variable to
customize the cache location.
The ‑‑ipc=host flag allows the container to access the host's shared memory, which PyTorch
uses for efficient data sharing during tensor parallel inference.
The model name is specified as a positional argument after the image tag. You can append
additional vLLM engine arguments after the model name.
Verify the Setup
Once the container is running, you can verify it's working correctly through a series of API calls.
The vLLM server exposes an OpenAI-compatible REST API, which means you can use familiar
endpoints and request formats. Start by checking that the server is healthy and responsive:
curl http://localhost:8000/health
You can also list the available models to confirm which model the server is serving:
curl http://localhost:8000/v1/models
Chapter 6
270

<!-- PDF page 308 -->

To test actual inference, try a simple text completion request. The /v1/completions endpoint
accepts a prompt and generates continuation text:
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "facebook/opt-125m", "prompt": "The result of 1+1 is", 
"max_tokens": 3}'
For chat-style models (instruction-tuned models designed for conversational interactions),
use the /v1/chat/completions endpoint instead. This endpoint expects a list of messages
with roles (system, user, assistant) rather than a raw prompt:
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'
If you need deterministic output (the same result every time for the same input), set 
"temperature": 0 to enable greedy sampling, which always selects the highest probability
token:
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0
  }'
271
Distributed Inference and vLLM

<!-- PDF page 309 -->

vLLM also supports 
idx_f20509f6embedding models through the /v1/embeddings endpoint, which converts
text into dense vector representations useful for semantic search and retrieval applications:
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "input": "This is a test sentence"
  }'
Install and run from package manager (uv, conda, pip)
If you prefer not to use Docker, you can install vLLM directly into a Python environment. There
are several package managers to choose from, each with its own advantages.
Method 1: Using uv (Recommended)
The uv package manager is a modern, fast 
idx_0f9f880dalternative to pip that handles dependency
resolution more efficiently. If you don't have it installed, you can get it with a single command:
curl -LsSf https://astral.sh/uv/install.sh | sh
Once installed, create a new Python environment and install vLLM:
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install vllm --torch-backend=auto
The ‑‑torch‑backend=auto flagidx_0f01a107 is particularly useful because it automatically detects your
CUDA driver version and selects the appropriate PyTorch index. If you need a specific CUDA
version, you can specify it explicitly (e.g., ‑‑torch‑backend=cu126 for CUDA 12.6). For quick
Setting temperature=0 enables greedy sampling, but vLLM does not guarantee
complete reproducibility by default due to scheduling and batching optimizations. For
fully deterministic results, you may need to set VLLM_ENABLE_V1_MULTIPROCESSING=0
or enable batch invariance (see vLLM's reproducibility documentation).
Note
Chapter 6
272

<!-- PDF page 310 -->

one-off commands without creating a permanent environment, uv run provides a convenient
alternative:
uv run --with vllm vllm --help
Method 2: Using conda
If you're already using 
idx_68099b44conda for environment management, you can create a dedicated
environment for vLLM:
conda create -n vllm-env python=3.12 -y
conda activate vllm-env
pip install --upgrade uv
uv pip install vllm --torch-backend=auto
Note that we still recommend using uv for the actual package installation even within a conda
environment, as it handles vLLM's complex dependencies more reliably.
Method 3: Using pip directly
For a traditional 
idx_58b10adaPython setup, you can use pip with a standard virtual environment:
python3.12 -m venv vllm-env
source vllm-env/bin/activate
pip install vllm
Verifying Installation
Regardless of which installation method you chose, verify that vLLM is correctly installed by
checking the version and testing the command-line interface:
python -c "import vllm; print(vllm.__version__)"
vllm --help
When using pip directly, ensure you have the correct PyTorch version installed for your
CUDA version. Mismatched versions can cause cryptic runtime errors.
Note
273
Distributed Inference and vLLM

<!-- PDF page 311 -->

Compile, install, and run from local source
For developers who want to modify vLLM's source code or need the latest unreleased features,
building from source is the way to go. Clone the repository and install in editable mode:
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
For a full development setup that includes testing and linting tools, use the dev extras:
pip install -e ".[dev]"
Offline inference
With vLLM installed, you 
idx_81cf3dcecan test it with a simple offline inference example. The following
script (code/offline_inference.py) demonstrates the basic usage pattern: create an LLM
instance with a model name, configure sampling parameters, and call generate() with your
prompts:
from vllm import LLM, SamplingParams
# Initialize the model
llm = LLM(model="facebook/opt-125m")
# Define prompts and sampling parameters
prompts = ["Hello, my name is", "The capital of France is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
# Generate outputs
outputs = llm.generate(prompts, sampling_params)
# Print results
for output in outputs:
Building from source requires all build dependencies (including the CUDA toolkit and a
C++ compiler) and takes significantly longer than package manager installation. This
approach is primarily for contributors and advanced users.
Note
Chapter 6
274

<!-- PDF page 312 -->

print(f"Prompt: {output.prompt!r}")
print(f"Generated: {output.outputs[0].text!r}")
Run the script with:
python code/offline_inference.py
Online inference
Start an 
idx_d78cc86eOpenAI-compatible API server:
# Start the server with a chat model
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
In another terminal, test the server:
# List available models
curl http://localhost:8000/v1/models
# Test chat completion (for instruction-tuned models)
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ]
    }'
# Test completion (for base models)
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
        "prompt": "The result of 1+1 is",
        "max_tokens": 3
    }'
275
Distributed Inference and vLLM

<!-- PDF page 313 -->

KV cache
In the previous section, we saw how vLLM provides a high-level interface for running
inference. But what makes LLM inference fundamentally different from other deep learning
workloads? The answer lies in the autoregressive nature of text
idx_b43eba08 generation and a critical
optimization called the KV cache.
When a language model generates text, it doesn't produce the entire output at once. Instead, it
generates one token at a time, with each new token depending on all the tokens that came
before it. This sequential dependency creates a unique computational challenge: without
careful optimization, the model would need to reprocess the entire sequence history for every
single token it generates. The KV cache is the solution to this problem—it stores intermediate
computations so they can be reused rather than recomputed.
Understanding the KV cache is essential for anyone working with LLM inference at scale. It
explains why memory, not compute, often becomes the bottleneck during generation. It's the
reason why techniques like PagedAttention (which we'll cover later) can dramatically improve
throughput. And it's the foundation for understanding how distributed inference strategies
like tensor parallelism affect memory requirements.
Let's start by examining the architecture that makes KV caching both necessary and possible.
Chapter 6
276

<!-- PDF page 314 -->

Decoder-Only transformer architecture
Figure 6.1: Decoder-only transformer
Beforeidx_983a375d diving into KV cache, let's establish a clear picture of the architecture we're working
with. Modern large language models—GPT, LLaMA, Qwen, and their variants—all share a
common design: the decoder-only transformer. This architecture has proven remarkably
effective for autoregressive language modeling, where the goal is to predict the next token
given all previous tokens.
A decoder-only transformer consists of a stack of identical layers, typically 32 for a 7B model or
80+ for larger models. Each layer contains two main components: a self-attention sublayer
277
Distributed Inference and vLLM

<!-- PDF page 315 -->

with causal masking, and a feed-forward network (FFN). Residual connections and layer
normalization tie everything together, ensuring stable training, and inference.
The self-attention mechanism is where the magic happens—and where KV cache becomes
essential. Attention uses three learned linear projections to transform the input: Query (Q), 
Key (K), and Value (V). For each token at position i, the model computes:
Qi = xi × WQ, Ki = xi × WK, Vi = xi × WV
where xi is the token embedding (or hidden state from the previous layer) and WQ, WK, WV are
learned weight matrices. The intuition is that Query represents "what am I looking for?", Key
represents "what do I contain?", and Value represents "what information do I provide?" The
attention mechanism then computes:
The Q × KT term computes similarity scores between all pairs of tokens—how relevant is each
previous token to the current one? The softmax normalizes these scores into a probability
distribution, and the result is used to weight the Value vectors. The 
 scaling factor prevents
the dot products from growing too large, which would push the softmax into regions with
vanishing gradients.
For autoregressive generation, we apply a causal mask that sets attention scores to -∞ for
future positions before the softmax. This ensures that when predicting token i, the model can
only attend to tokens 0, 1, …, i-1—it cannot "peek" at future tokens that don't exist yet during
generation.
Figure 6.1 shows a typical decoder-only architecture. Each layer consists of two sub-layers: a
masked multi-head self-attention mechanism and a position-wise feed-forward network
(FFN). The masked attention ensures that position i can only attend to positions ≤ i, enforcing
the autoregressive property. The FFN typically expands the hidden dimension by 4x (or uses
SwiGLU with ~2.7x expansion in modern architectures like LLaMA), applies a non-linearity,
and projects ack. Residual connections and layer normalization stabilize training. Note that
this diagram follows the original Transformer's "Add & Norm" order; modern LLMs like 
idx_df8e561c GPT
and LLaMA use "Pre-Norm" (normalize before attention/FFN) for better training stability.
Chapter 6
278

<!-- PDF page 316 -->

Notation
We use the following notation throughout this section:
B: batch size
L1: length of an attending sequence (query);
l1: index of a position in this sequence
L2: length of a being attended sequence (key/value);
l2: index of a position in this sequence
D: model hidden size (dimension of hidden states/tokens)
H: number of attention heads
Dqk: dimension of a query/key vector
Dv: dimension of a value vector, and D = Dv × H
L: notation used when L1 = L2
Text generation process: prefill and decode
Figure 6.2: Input shape
Figure 6.2 illustrates the
idx_077a478a input tensor structure. When serving generation requests, we typically
batch multiple prompts for higher throughput. The input has shape B × L2 × D, where B is the
batch size, L2 is the prompt length (number of tokens), and D is the hidden dimension (e.g.,
4096 for LLaMA-7B). Each token is represented as a D-dimensional embedding vector, and the
entire prompt becomes a matrix that flows through the transformer layers.
Text generation occurs in two distinct phases, each with fundamentally different
computational characteristics. Understanding these phases is essential for optimizing
inference performance.
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
279
Distributed Inference and vLLM

<!-- PDF page 317 -->

Prefill Phase
The first phase, called prefill (also known as the "prompt processing" or "context encoding"
phase), processes the entire prompt 
idx_70649d24sequence in parallel. This is where the model "reads" and
"understands" the input before generating any output. During prefill, all L2 prompt tokens are
processed simultaneously through every transformer layer.
Figure 6.3 shows the prefill stage in detail. The input X0 (the embedded prompt tokens with
shape B × L2 × D) passes through all transformer layers. At each layer, the self-attention
mechanism allows every token to attend to all other tokens in the prompt, building up
contextual representations. The model produces logits for every position—a tensor of shape B
× L2 × V where V is the vocabulary size (e.g., 32,000 for LLaMA). However, we only care about
the logits at the last position (B × 1 × V), as these give us the probability distribution over the
vocabulary for the first generated token Y0.
Crucially, during prefill we also compute and store the Key and Value projections for all prompt
tokens at every layer. For a model with N layers, we cache 2N tensors (one K and one V per
layer), each of shape B × L2 × Dqk (or Dv for values). This KV cache will be reused in
subsequent decoding steps, avoiding redundant computation of these projections. The prefill
stage is compute-bound: we process L2 tokens in parallel, performing O(L2
2) attention
operations per layer (each token attends to all L2 tokens).
The prefill stage has high arithmetic intensity—the ratio of compute operations to memory
accesses is favorable because we're doing dense matrix multiplications over many tokens. For a
batch of long prompts, the GPU's tensor cores are kept busy with large matrix operations,
achieving high utilization. This is similar to the forward pass during training, where we also
process sequences in parallel.
Chapter 6
280

<!-- PDF page 318 -->

Figure 6.3: Prefill stage
The decode phase and its inefficiencies
After prefill completes, the model 
idx_2d2d1400enters the decode phase. Here, tokens are generated one at a
time in an autoregressive loop: generate token Y0, feed it back as input, generate Y1, and so on
until an end-of-sequence token or maximum length is reached.
281
Distributed Inference and vLLM

<!-- PDF page 319 -->

Consider generating the first new token after the prompt. The input to the query projection is
X1 = Y0 (the newly generated token), but for attention to work correctly, the Key and Value
projections need the full context—the original prompt X0 concatenated with the new token X1,
resulting in shape B × (L2 + 1) × D.
Figure 6.4: Decode without KV cache
Chapter 6
282

<!-- PDF page 320 -->

Figure 6.4 illustrates this naive approach. The query needs to attend to the entire context so far.
For example, if our prompt X0 is "Time flies" and Y0 is "like", we use "like" to query the context
"Time flies like" and predict the next token, probably "an". Then we use "an" to query "Time
flies like an" and get "arrow". This process continues: each newly generated token must attend
to all previous tokens (both the original prompt and all previously generated tokens) to
maintain context and generate coherent text. However, at each step, we need to recompute the
Key and Value vectors for the entire sequence history, even though most of these computations
were already performed in previous steps.
From the above figure, we can 
idx_61f039aaeasily see the inefficiency arises because we need to construct X̂
= [ X0 , X1 ] and multiply it with WK and WV, even though the X0 part has already been
multiplied with these weight matrices during the prefill phase. This duplication occurs at every
generation step, requiring recomputation of Key and Value vectors for all previous tokens
through the entire transformer stack.
Without caching, this naive approach has time complexity O(Ltotal
2) per step, where Ltotal is
the total sequence length L2 + Lt including prompt and generated tokens. For long sequences,
this becomes computationally prohibitive.
KV cache solution
KV cache solves this 
idx_aa3a1be6inefficiency by storing precomputed Key and Value vectors for all
previously processed tokens. Instead of concatenating and recomputing, we can simply use X1
as input for K and V calculation, as long as we cache the previous results. Take Key vector as an
example, we only calculate Knew which has shape of B × 1 × Dqk and the time complexity is
reduced dramatically.
Figure 6.5: KV cache grows with each decode step
Figure 6.5 shows how the KV cache grows with each generated token. With KV cache, the
decoding stage becomes much more efficient.
The input shape is B × 1 × D and output shape is also B × 1 × D. The key insight is that only the
new token needs attention computation, while all previous tokens reuse their cached K and V
vectors.
283
Distributed Inference and vLLM

<!-- PDF page 321 -->

Time Complexity Analysis:
With KV cache, the computational complexity changes dramatically:
Prefill phase: Processes all L2 prompt tokens in parallel. The attention computation
has complexity O(L2
2 · D) for the self-attention over the prompt sequence. This is a
one-time cost.
Decode phase (per token): 
Without KV cache: O(Ltotal
2 · D) per step, where Ltotal = L2 + Lt grows with each
generated token. For T generated tokens, total complexity is O(T · Ltotal
2 · D),
which becomes O(T3 · D) when Lt >> L2.
With KV cache: Only compute K and V for the new token (shape B × 1 × Dqk),
then perform attention with cached keys/values. The complexity per step is
O(Ltotal · D) for the attention computation, where Ltotal is the current sequence
length. For T generated tokens, total complexity is O(T · Ltotal · D) ≈ O(T2 · D)
when Lt >> L2.
The key improvement is reducing the quadratic dependency on sequence length in the decode
phase to linear, making long-sequence generation feasible. However, this comes at the cost of
memory: KV cache requires O(Ltotal · D) memory to store all cached Key and Value vectors.
• 
• 
◦ 
◦ 
Chapter 6
284

<!-- PDF page 322 -->

Figure 6.6: Decode with KV cache
Figure 6.6 shows the decode phase with KV cache enabled. The decode phase has a
fundamentally different compute profile than prefill. With only one token being processed, the
matrix multiplications are essentially matrix-vector operations. The arithmetic intensity is low
—we're memory-bound, spending most of the time loading model 
idx_3a510bc3weights from GPU memory
rather than computing. This is why batching multiple decode requests together (continuous
batching, covered later) is crucial for efficiency.
285
Distributed Inference and vLLM

<!-- PDF page 323 -->

Summary of Inference Stages
The following table summarizes the tensor shapes and operations during the prefill and
decoding phases:
Stage
Shape
Notes
Prefill Phase
Input Xprompt
B × L2 × D
Prompt sequence
Process all tokens
Parallel
Same as training
Cache K, V
B × L2 × Dqk/v
For reuse
Decoding Phase
Input xt
B × 1 × D
Single new token
Qt = xt WQ
B × 1 × Dqk
Query for new token
Ktextcached
B × (L2 + t) × Dqk
All previous keys
Vtextcached
B × (L2 + t) × Dv
All previous values
Attention scores
B × 1 × (L2 + t)
New token attends to all
previous
Attention At
B × 1 × (L2 + t)
Upper triangular
Output Zt
B × 1 × Dv
Concat heads
B × 1 × (H · Dv)
Final output
B × 1 × D
Single generated token
PagedAttention: solving KV cache fragmentation
While KV cache dramatically improves computational efficiency, it introduces a critical
challenge in production serving systems: memory fragmentation. When idx_6011fb4a serving multiple
concurrent requests, each with different sequence lengths that grow dynamically, traditional
memory allocation strategies lead to significant waste and limit throughput.
Chapter 6
286

<!-- PDF page 324 -->

vLLM's breakthrough innovation
idx_cb1491e0 is PagedAttention, a memory management algorithm
inspired by virtual memory paging in operating systems. PagedAttention is primarily designed
to solve KV cache fragmentation in large-scale LLM serving by allocating the cache in fixed-size
blocks. A crucial consequence of this block-based design is that attention computation no
longer iterates over padded sequence ranges. Instead, it traverses only the blocks that actually
exist for each request, thereby eliminating padding-related attention FLOPs.
The KV cache fragmentation problem
In production idx_91fcb1abenvironments, serving systems must handle multiple concurrent requests
simultaneously. Each request maintains its own KV cache that grows dynamically as tokens are
generated during autoregressive decoding. Different prompts and generation lengths result in
different cache sizes, creating a fundamental allocation challenge.
Traditional systems allocate contiguous memory blocks per request. When sequences finish or
have different lengths, this approach leads to wasted space that cannot be efficiently reused.
Figure 6.7: KV Cache memory fragmentation
Figure 6.7 illustrates this problem. Request 1 has finished after generating 8 tokens, while
Request 2 (4 tokens) and Request 3 (10 tokens) are still active. The memory originally allocated
for Request 1 now sits idle—but why can't it be reused? The issue is that Request 2 and Request
3 each require their KV cache to be stored in contiguous memory for efficient attention
computation. Request 1's freed 8-token block might be too small for a new request that needs
12 tokens, or too large for one that only needs 3 tokens. Even if the size matches, the freed block
may not be adjacent to an existing request's cache, so it cannot extend that request's sequence.
Meanwhile, Request 2 and Request 3 each reserve space for tokens they may never generate.
Freed blocks from finished requests often go unused; active requests hold memory they may
never fill. In high-concurrency serving, the combined waste can reach 60-80% of GPU memory
—the range reported in the PagedAttention paper.[2]
Beyond memory waste, traditional batching introduces a less obvious but equally critical
inefficiency: padding-induced attention computation waste. In batched decoding, different
requests typically have different effective context lengths. Let the batch size be B, and let the
cached context length for request i be (L2
(i) + t(i)). To batch these requests together,
287
Distributed Inference and vLLM

<!-- PDF page 325 -->

conventional attention implementations must pad all sequences to a common maximum
length:
(L2 + t)max = maxi (L2
(i) + t(i))
As a result, the cached keys and values used in attention have shape 
, and the attention scores for the decode step are computed as:
Although masking prevents 
idx_8cc3378fpadded positions from influencing the output, the dot products
involving padded tokens are still fully computed. Consequently, a large fraction of attention
FLOPs is spent on tokens that carry no semantic information, especially when the context
lengths within a batch vary widely.
How PagedAttention works
To solve the
idx_6853009e fragmentation problem, PagedAttention must use fixed-size blocks. Continuous
memory allocation inevitably leads to fragmentation when sequences have different lengths
and finish at different times. The only viable approach is to partition the KV cache into fixed-
size blocks that can be allocated and freed independently.
PagedAttention divides the KV cache into fixed-size blocks, typically 16 tokens per block
(denoted as Bsize), similar to memory pages in OS virtual memory. Each block contains the Key
and Value vectors for a contiguous segment of tokens. For request i, the cached KV is
represented as Ni = ⌈ (L2
(i) + t(i)) / Bsize ⌉ blocks, each block storing keys and values with
shape Block ∈ ℝB_size × Dqk/v.
Each request maintains a block table that maps logical sequence positions to physical block
addresses, similar to page tables in OS virtual memory. This allows sequences to be logically
continuous while physically stored in discrete blocks scattered across GPU memory. Blocks are
allocated and freed as sequences grow or complete. When a request finishes, its blocks are
immediately returned to a shared block pool. Freed blocks can be immediately reused by new
requests, eliminating fragmentation and enabling near-100% memory utilization.
Chapter 6
288

<!-- PDF page 326 -->

Figure 6.8: PagedAttention block-based memory
Figure 6.8 illustrates this 
idx_e0e09325block-based approach. The block pool at the top contains all available
blocks. Request 1 has finished and its blocks (Block 0, Block 1) are returned to the pool, shown
as free (yellow). Request 2 uses Block 2, and Request 3 uses Blocks 3 and 4. Unlike contiguous
allocation, when Request 1 finishes, its blocks immediately become available for any new
request—regardless of size. A new request needing 3 blocks can grab Block 0, Block 1, and Block
5 without requiring them to be adjacent.
Eliminating padding FLOPs
Once blocks exist, the iteration semantics of attention computation fundamentally change.
This is a crucial consequence of the block-based design, not an additional optimization. With
block-based storage, attention computation 
idx_b19cc34fno longer assumes the KV cache is a continuous
sequence from position 1 to (L2 + t)max. Instead, attention iterates over the block table, and
tokens that do not exist simply do not have corresponding blocks.
289
Distributed Inference and vLLM

<!-- PDF page 327 -->

Figure 6.9: Padding vs PagedAttention
Figure 6.9 contrasts the two approaches. In traditional batching (left), three requests with
lengths 4, 7, and 3 tokens must all be padded to the maximum length of 7. The attention kernel
computes over all 21 positions (7 × 3), but only 14 contain actual tokens—7 positions (33%) are
wasted on padding. With PagedAttention (right), each request's attention computation visits
only its actual tokens. No padding exists, so all FLOPs contribute to meaningful computation.
During decoding, the attention computation for request i iterates only over the blocks listed in
its block table.
where Bi denotes the set of blocks owned by request i. Crucially, this computation depends
only on (L_2^{(i)} + t^{(i)}), not on (L_2 + t)max. Tokens that do not exist for a given request
are never visited by the attention kernel because the corresponding blocks do not exist in the
block table.
With PagedAttention, padding tokens are not masked after computation—they are never part
of the computation. The attention kernel does not launch dot products for padded positions.
As a result, the number of attention FLOPs for each request is proportional to its true context
length rather than the maximum context length in the batch. This property eliminates
padding-related FLOPs entirely and is a key enabler for efficient continuous batching in large-
scale LLM serving systems.
The performance improvement in vLLM comes from both effects working together.
Fragmentation reduction allows more concurrent requests to be served simultaneously, while
zero padding FLOPs increase the effective compute utilization of decode attention. These are
two sides of the same block-based design decision.
Chapter 6
290

<!-- PDF page 328 -->

Unlike OS page management that focuses on address mapping and access correctness,
PagedAttention is optimized for efficient attention computation. Custom CUDA kernels read
KV cache from non-contiguous blocks while maintaining coalesced memory access patterns,
ensuring high GPU utilization. This attention-aware design means the system understands
how attention operations access memory and optimizes accordingly.
The benefits are 
idx_b09b3354substantial. Memory efficiency improves dramatically because fragmentation
waste from variable-length sequences is eliminated, enabling near-100% memory utilization.
Production deployments can serve 2-4x more concurrent requests with the same GPU memory
compared to traditional approaches. More importantly, padding overhead is completely
eliminated, meaning zero FLOPs are wasted on padding. This dramatically improves
throughput in real serving scenarios.
Flexible batching becomes possible because requests with different sequence lengths can be
batched efficiently without padding. The system supports dynamic batching where batch
composition changes every step, enabling efficient serving of highly variable workloads. Long
context support is also enhanced, as the system efficiently handles variable-length contexts
without pre-allocating maximum memory. Very long sequences of 100K+ tokens can be served
by allocating blocks on demand. The design handles high concurrency naturally, built for high-
churn workloads with frequent request arrivals and completions.
Connection to distributed inference
PagedAttention solves 
idx_e20f952bmemory efficiency within a single GPU, but what happens when even
an efficiently-managed single GPU isn't enough? This is where distributed inference becomes
essential. When models exceed single GPU memory capacity, when throughput requirements
exceed what one GPU can deliver, or when models are simply too large for a single node, we
need to spread the workload across multiple devices.
The combination of PagedAttention for memory efficiency and distributed parallelism for
scalability is what enables vLLM to serve the largest models in production. PagedAttention
ensures we're not wasting memory on fragmentation, while tensor, data, and pipeline
parallelism let us scale beyond single-GPU limits.
Motivation: the "out of memory" problem
As language models grow
idx_8ba38b9f larger, a fundamental constraint emerges: they simply don't fit on a
single GPU. DeepSeek R1 has 671 billion parameters. LLaMA 3.1 405B, as the name suggests, has
405 billion parameters. Even with an H100's 80GB of HBM, storing 405B parameters in FP16 (2
bytes per parameter) would require 810GB—ten times what a single GPU provides.
One approach is quantization: reducing precision from FP16 to FP8 or even INT4. This helps,
but has limits. FP8 halves memory 
idx_59cf5a5drequirements, so our 405B model now needs "only" 405GB
291
Distributed Inference and vLLM

<!-- PDF page 329 -->

—still five H100s worth of memory. INT4 gets us to ~200GB, but introduces accuracy trade-
offs that may not be acceptable for all applications. And we haven't even accounted for KV
cache, which for long-context inference can exceed the model weights themselves.
The more scalable solution is to distribute the model across multiple GPUs. Rather than
compressing the model to fit on one device, we spread it across many devices, each holding a
portion of the weights and contributing to the computation. This is the domain of distributed
inference, and vLLM provides three fundamental strategies: tensor parallelism, data
parallelism, and pipeline parallelism.
Overview of the vLLM architecture
vLLM's architecture centers around 
idx_ee3ba9b0a scheduler-executor-worker pattern, as shown in Figure
6.10. This layered design cleanly separates concerns: request management, distributed 
idx_9abdb712coordination, and actual computation.
Figure 6.10: vLLM scheduler-executor-worker architecture
The Scheduler sits 
idx_7c5a752fat the top of the hierarchy. It receives incoming requests, groups them into
batches based on available memory and scheduling policy, and decides which requests to
process in each iteration. The scheduleridx_b054d6fa implements continuous batching—the Orca-style
pattern of admitting new requests and retiring finished ones within the same batch, rather
than waiting for every sequence to complete. This dynamic scheduling maximizes GPU
utilization.
The Executor acts as 
idx_72ac96a8the coordination layer between the scheduler and the actual compute
resources. It manages the pool of workers and translates high-level scheduling decisions into
distributed commands. vLLM supports multiple executor backends depending on the
deployment scenario: a simple single-GPU executor for small models, a multi-processing
Chapter 6
292

<!-- PDF page 330 -->

executor for multi-GPU inference on a single node, and a Ray-based executor for distributed
inference across multiple nodes. The executor broadcasts commands to all workers and
collects their results.
Workers are the compute units, each 
idx_a921959bassociated with one GPU (or other accelerator). A worker
holds a shard of the model weights, manages its local KV cache, and executes the actual
forward passes. In tensor-parallel configurations, workers coordinate through NCCL to
perform collective operations like all-reduce. Each worker runs the same model code but
operates on different data or model shards depending on the parallelism strategy.
This architecture 
idx_8bd9418fenables vLLM to scale from a single GPU to hundreds of GPUs across multiple
nodes while maintaining the same programming model.
Overview of parallelism strategies in vLLM
Figure 6.11: Parallelism strategies in vLLM
vLLM provides three fundamental parallelism strategies for distributing computation and
memory across multiple GPUs. Tensor Parallelism (TP) shards 
idx_063ece6dindividual layers across
multiple GPUs within a node, with each GPU processing a portion 
idx_8ed51211of each layer and results
synchronized through collective communication. Data Parallelism (DP) creates multiple
complete replicas of the model, each processing different requests independently to increase
throughput. Pipeline Parallelism (PP) splits 
idx_1f32877fthe model's layers across multiple GPUs or
nodes, with data flowing through stages sequentially like an assembly line.
Additionally, vLLM provides Expert Parallelism (EP) as a
idx_281943b0 special modifier flag for Mixture-of-
Experts (MoE) models. EP is not a standalone strategy—it modifies how MoE layers are
distributed and must be combined with TP or DP. The ‑‑enable‑expert‑parallel flag
changes communication patterns and expert distribution for MoE models.
The following sections explore each strategy in detail, then discuss how they can be combined
for optimal performance.
293
Distributed Inference and vLLM

<!-- PDF page 331 -->

Tensor Parallelism (TP)
Tensor Parallelism (TP) shards 
idx_3d582eb0model weights horizontally across multiple GPUs within a
single node, allowing all GPUs to compute concurrently. Unlike pipeline parallelism (which
we'll cover later), where GPUs process different layers sequentially, tensor parallelism has
every GPU working on the same layer simultaneously—each
idx_6906c8c4 handling a different slice of the
computation. This follows the SPMD (Single Program, Multiple Data) paradigm: all GPUs
run the same code, but on different portions of the data.
The linear algebra foundations
To understand tensor parallelism, we need to understand how matrix multiplications can be
split across devices. There are two fundamental patterns: column parallelism and row
parallelism.
Column parallelism splits the
idx_41c534f7 weight matrix along its columns. Consider a matrix
multiplication Y = X × A. If we partition A into two column blocks [A1 | A2], then the output
naturally partitions as Y = [X × A1 | X × A2]. Each GPU computes one piece of the result
independently. To reassemble the full output, we use an all-gather operation that 
idx_ac2ab432concatenates the pieces from all GPUs.
Row parallelism takes a 
idx_eb94e7bcdifferent approach. We split both the input X and the weight matrix A
along their rows: X = [X1; X2] and A = [A1; A2]. The output becomes Y = X1 × A1 + X2 × A2—each
GPU computes a partial sum, and we use all-reduce to
idx_9a2b6c0e sum these partial results across all
GPUs.
The key insight is that these two patterns can be chained cleverly to minimize communication.
In a typical transformer MLP (the feed-forward network), we have an "up projection" followed
by an activation function and a "down projection". If we apply column parallelism to the up
projection, the output is naturally sharded across GPUs. We can then apply the activation
function (element-wise, so no communication needed) and feed the sharded result directly
into a row-parallel down projection. The only communication required is a single all-reduce at
the end—no all-gather in between.
This pattern extends to attention as well. The Q, K, V projections can be column-parallel (each
GPU handles a subset of attention heads), and the output projection can be row-parallel.
Again, we need only one all-reduce per attention layer.
Benefits of Tensor Parallelism
The most obvious benefit of tensor
idx_d60b871a parallelism is memory reduction: each GPU stores only a
fraction of the weights. A 140B parameter model that wouldn't fit on a single GPU can be split
Chapter 6
294

<!-- PDF page 332 -->

across two GPUs, with each holding ~70B parameters. But the benefits go deeper than just
fitting larger models.
Consider what happens to KV cache capacity. Suppose a 140B model leaves only ~20 GB free on
a 141 GB H200 once weights are loaded. With TP=2, each GPU holds half the weights and frees
roughly ~70 GB for KV cache—often the real reason to add tensor parallelism, even when the
model could technically squeeze onto fewer GPUs.
Tensor parallelism also reduces latency by effectively multiplying memory bandwidth. During
inference, especially in the decode phase, we're often memory-bound—waiting for weights to
be loaded from HBM rather than waiting for computation. With TP=2, we're loading from two
GPUs' worth of HBM simultaneously, doubling effective bandwidth.
The trade-off is communication overhead. Every layer requires an all-reduce operation,
transferring data of size batch_size × sequence_length × hidden_size. On systems with
NVLink (providing 600+ GB/s between GPUs), this overhead is manageable. On PCIe-only
systems (32 GB/s), communication can dominate runtime for prefill-heavy workloads—
sometimes consuming 60% or more of total time.
One additional constraint to keep in mind: the number of attention heads must be divisible by
the tensor parallel size. The same rule applies to KV heads in grouped-query and multi-query
models—if the count does not divide evenly, vLLM may replicate KV heads internally. If your
model has 32 heads and you want TP=6, you'll need padding or a different TP size. Most
modern models are designed with power-of-two head counts specifically to enable flexible TP
configurations.
When to use Tensor Parallelism
Tensor parallelism is the right 
idx_2a5940d3choice when your model doesn't fit on a single GPU and you
have good interconnect (NVLink) available. It's particularly effective for latency-sensitive
workloads where you want all GPUs contributing to each request. Be cautious with prefill-
heavy workloads on PCIe-only systems—profile your specific workload to understand the
communication-to-computation ratio before committing to a TP configuration.
Data Parallelism (DP) for throughput scaling
Tensor parallelism
idx_a6ba0267 splits a single model across GPUs to handle larger models or reduce latency.
But what if your model already fits on one GPU (or a small TP group), and your bottleneck is
simply serving more concurrent requests? This is where Data Parallelism (DP) comes in.
The concept is straightforward: instead of splitting one model across multiple GPUs, we create
multiple complete copies of the model, each running independently on its own GPU (or TP
group). Each replica handles different requests, and a load balancer distributes incoming
295
Distributed Inference and vLLM

<!-- PDF page 333 -->

traffic across them. There's no communication between replicas during inference—they're
completely independent, like running multiple separate vLLM servers.
This independence is both DP's greatest strength and its limitation. Because replicas don't
communicate, there's zero communication overhead—throughput scales linearly with the
number of replicas. Add four replicas, get four times the throughput. But this also means each
replica needs enough memory for a complete model copy, so DP doesn't help when the model
itself is too large.
Combining Data Parallelism with other strategies
In practice, DP is 
idx_b3719761often combined with TP. Consider serving a 70B model on a system with 8
GPUs. The model requires TP=2 to fit, leaving us with 4 potential TP groups. We can run DP=4
to create four replicas, each using two GPUs with tensor parallelism. The total GPU count is 
DP_size × TP_size = 4 × 2 = 8.
vllm serve $MODEL --data-parallel-size 4 --tensor-parallel-size 2
For MoE models, the interaction between DP and expert parallelism is more nuanced. The
attention layers can run in pure data-parallel mode (each replica has complete attention
weights), while the expert layers use expert parallelism to distribute experts across the DP
group. This requires synchronization: even if a DP rank has no requests in a given step, it must
participate in the all-to-all communication for expert routing. vLLM handles this
automatically, but it's worth understanding that MoE + DP isn't as "independent" as dense
model DP.
Deployment modes
vLLM supports two deployment modes
idx_d36e9e94 for data parallelism:
Internal Load Balancing (Self-Contained)
A single API endpoint with internal load balancing:
# Single node: DP=4, TP=2 (8 GPUs total)
vllm serve $MODEL --data-parallel-size 4 --tensor-parallel-size 2
Multi-node example:
# Node 0 (head node with API server)
vllm serve $MODEL --data-parallel-size 4 --data-parallel-size-local 2 \
                  --data-parallel-address 10.99.48.128 --data-parallel-rpc-port 
13345
Chapter 6
296

<!-- PDF page 334 -->

# Node 1 (worker node)
vllm serve $MODEL --headless --data-parallel-size 4 --data-parallel-size-local 2 \
                  --data-parallel-start-rank 2 \
                  --data-parallel-address 10.99.48.128 --data-parallel-rpc-port 
13345
This mode provides a single HTTP endpoint with automatic load balancing based on queue
lengths, making deployment simpler. The limitation is that the API server can become a
bottleneck at large DP sizes—use ‑‑api‑server‑count to scale out API servers if needed.
External Load Balancing
Each DP rank is deployed as a separate vLLM instance with its own endpoint:
# Rank 0
CUDA_VISIBLE_DEVICES=0 vllm serve $MODEL --data-parallel-size 2 --data-parallel-
rank 0 --port 8000
# Rank 1
CUDA_VISIBLE_DEVICES=1 vllm serve $MODEL --data-parallel-size 2 --data-parallel-
rank 1 --port 8001
An external load 
idx_cf1dad00balancer (e.g., nginx, HAProxy) routes requests to different ranks based on
real-time telemetry (queue lengths, KV cache usage), request characteristics (prefix caching
opportunities), and health status. This mode offers better scalability for large DP deployments,
more sophisticated KV-cache-aware load balancing, and independent scaling of each rank.
Benefits and Trade-Offs
Data parallelism's appeal lies in its
idx_161f8082 simplicity and effectiveness. Throughput scales linearly—
double the replicas, double the throughput. Each replica maintains its own KV cache, so total
cache capacity also scales linearly. If one replica fails, the others continue serving, providing
natural fault tolerance. And because replicas don't communicate during inference, there's no
communication overhead eating into your compute budget.
The trade-offsidx_3b222948 are equally clear. Memory efficiency suffers because each replica stores a
complete copy of model weights. For a 70B model, four DP replicas means storing 280B
parameters worth of weights across the system—versus 70B with tensor parallelism. Load
balancing becomes important: a naive round-robin approach ignores the fact that different
replicas may have different KV cache utilization, leading to suboptimal performance. And for
MoE models, the "independence" of DP breaks down because expert routing requires cross-
replica communication.
297
Distributed Inference and vLLM

<!-- PDF page 335 -->

The decision framework is straightforward: use TP/PP first to make the model fit, then add DP
to scale throughput. If your model fits on a single GPU and you need more throughput, DP is
the simplest solution. If latency is your primary concern, TP (which reduces per-request
latency by parallelizing computation) may be better than DP (which doesn't affect single-
request latency at all).
Pipeline Parallelism (PP)
When models grow beyond 
idx_daa09ff8what a single node can hold—think DeepSeek R1 at 671B
parameters or LLaMA 405B—we need to distribute layers across multiple machines. This is
where Pipeline Parallelism (PP) comes in.
While tensor parallelism splits each layer horizontally (all GPUs work on the same layer
simultaneously), pipeline parallelism splits the model vertically along layers. GPU 0 might
hold layers 0-19, GPU 1 holds layers 20-39, and so on. Data flows through the pipeline
sequentially: GPU 0 processes its layers and sends the output to GPU 1, which processes its
layers and sends it to GPU 2, and so forth.
The communication pattern is fundamentally different from TP. In tensor parallelism, every
layer requires an all-reduce across all GPUs—high frequency, but the data stays within a node
where NVLink provides fast interconnect. In pipeline parallelism, communication happens
only at stage boundaries—much less frequent, but the data typically crosses node boundaries
where network bandwidth is limited. This makes PP well-suited for multi-node deployments
where inter-node bandwidth is the bottleneck.
The pipeline bubble problem
The sequential nature of pipeline idx_c0363d74 parallelism creates an efficiency challenge. When GPU 0 is
processing a batch, GPUs 1 and 2 sit idle waiting for input. When GPU 2 is processing, GPUs 0
and 1 are idle waiting for the next batch. In a naive implementation, each GPU is active only a
fraction of the time—a massive waste of expensive hardware.
Figure 6.12: Pipeline bubble
Chapter 6
298

<!-- PDF page 336 -->

Figure 6.12 illustrates this problem. Time flows left to right, and each row represents a GPU in
the pipeline. The colored blocks show when each GPU is actively processing a batch—GPU 0
(first stage) processes first, then passes data to GPU 1, which processes and passes to GPU 2.
The white gaps between colored blocks are "pipeline bubbles": periods when a GPU sits idle
because it's waiting for data from the previous stage or waiting for the next batch to arrive. In a
3-stage pipeline processing a single batch, each GPU is idle 2/3 of the time. With expensive
hardware like H100s costing thousands of dollars per hour, this idle time translates directly to
wasted money.
vLLM addresses this with request groups (also called virtual engines). Instead of processing
one batch at a time, the system maintains multiple independent request streams. While GPU 2
is processing Group 1, GPU 1 can be processing Group 2, and GPU 0 can be processing Group 3.
The pipeline stays full, and all GPUs stay busy.
The trade-off is that KV cache must be split among request groups. With 4 pipeline stages, each
group gets roughly 1/4 of the total KV cache capacity. This limits the maximum batch size per
group, which can reduce efficiency for memory-bound decode operations that benefit from
larger batches.
Chunked prefill for smoother pipelines
Another source of pipeline bubbles is the mismatch between prefill and decode. Prefill
processes many tokens in parallel and is compute-intensive; decode processes one token at a
time and is memory-bound. A long prefill can take 10x longer than a decode step, creating
bubbles as faster decode operations wait for slower prefills.
Chunked prefill solves
idx_796c509f this by breaking long prefills into smaller chunks that interleave with
decode operations. Instead of processing a 4096-token prompt all at once, the system might
process 512 tokens per iteration, spreading the prefill cost across multiple steps. This smooths
out the pipeline and prevents any single long prefill from blocking other requests.
Chunked prefill is enabled by default in vLLM v1, but the chunk size may need tuning for your
workload. Too large, and you get bubbles; too small, and you add overhead from the extra
iterations. Profile your specific prefill-to-decode ratio to find the sweet spot.
Expert Parallelism (EP): A modifier flag for MoE
models
Mixture-of-Experts (MoE) models like Mixtral, DeepSeek, and Phi-MoE present a unique
parallelism challenge. Unlike dense idx_0e80e6d4models where every parameter is used for every token,
MoE models route each token to only a subset of "experts"—typically 2 out of 8, 16, or even 256
total experts. This sparse activation pattern means the model has many more parameters than
299
Distributed Inference and vLLM

<!-- PDF page 337 -->

a dense model of equivalent compute cost, but those parameters are distributed across many
experts that aren't all active simultaneously.
Expert Parallelism (EP) is vLLM's mechanism for distributing these experts across GPUs.
Unlike TP, DP, and PP which are standalone strategies, EP is a modifier flag
(‑‑enable‑expert‑parallel) that changes how MoE layers behave when combined with TP or
DP. You can't use EP alone—it requires TP_SIZE × DP_SIZE > 1 to take effect.
To understand why EP matters, we need to first understand how MoE models work. Let's use
Phi-tiny-MoE-instruct as a concrete example.
Understanding MoE architecture
In a standard transformer, the 
idx_7006fcdafeed-forward network (FFN) after attention is a simple two-
layer MLP. In an MoE model, this FFN is replaced with multiple expert networks—each expert
is itself a complete MLP—plus a routing mechanism that decides which experts process each
token.
Figure 6.13: MoE architecture
Figure 6.13 contrasts the two architectures. The left side shows a standard dense transformer
layer: attention followed by a single FFN. The right side shows an MoE layer: attention
followed by a router and multiple FFN experts (4 in this example). The router examines each
token and decides which experts should process it—typically selecting the top-k experts (e.g.,
top-2) based on learned routing weights. Each selected expert processes the token
independently, and their outputs are combined. This sparse activation means that even though
the model has 4× the FFN parameters, each token only activates a fraction of them, keeping
compute cost similar to the dense model while increasing model capacity.
Chapter 6
300

<!-- PDF page 338 -->

Decoder layer structure
In Phi-tiny, each decoder layer 
idx_a570894f ollows the standard Transformer architecture with attention
and MoE components:
class PhiMoEDecoderLayer(nn.Module):
def __init__(self, config: PhiMoEConfig, layer_idx: int):
super().__init__()
self.self_attn = PHIMOE_ATTENTION_CLASSES[config._attn_implementation]
(config, layer_idx)
self.block_sparse_moe = PhiMoESparseMoeBlock(config)
self.input_layernorm = nn.LayerNorm(config.hidden_size, 
eps=config.rms_norm_eps)
self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, 
eps=config.rms_norm_eps)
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
The MoE layer (block_sparse_moe) is invoked after the post-attention layer normalization,
replacing the standard FFN with a routing mechanism that selects and combines outputs from
multiple experts.
301
Distributed Inference and vLLM

<!-- PDF page 339 -->

Expert structure
Each expert in Phi-tiny is a 
idx_20ce21f9complete MLP with three linear projections:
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
        current_hidden_states = self.act_fn(self.w1(hidden_states)) * 
self.w3(hidden_states)
        current_hidden_states = self.w2(current_hidden_states)
return current_hidden_states
The expert uses a gated activation
idx_12e3893a pattern: w1 projects to the intermediate dimension and is
activated, w3 provides a gating signal, and w2 projects back to the hidden dimension. This
structure is similar to standard Transformer FFNs but with multiple specialized experts.
Routing mechanism
The PhiMoESparseMoeBlock implements
idx_859e37df the routing logic that selects which experts process
each token:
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
Chapter 6
302

<!-- PDF page 340 -->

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
            current_state = hidden_states[None, top_x.tolist()].reshape(-1, 
hidden_dim)
            current_hidden_states = expert_layer(current_state) * \
                routing_weights[top_x.tolist(), idx.tolist(), None]
            final_hidden_states.index_add_(0, top_x, 
current_hidden_states.to(hidden_states.dtype))
return final_hidden_states.reshape(batch_size, sequence_length, 
hidden_dim), router_logits
The routing process has four 
idx_f7f26717steps. First, a gate layer computes routing logits for each token
over all experts—essentially asking "which experts should handle this token?" Second, the
top-k experts (typically k=2) are selected based on these logits, and routing weights are
computed to determine how much each expert's output should contribute. Third, each
selected expert processes its assigned tokens. Finally, the expert outputs are aggregated,
weighted by the routing scores, to produce the final output for each token.
How Expert Parallelism modifies behavior
Without the EP flag, vLLM 
idx_a665fc03handles MoE models by sharding each expert's weights across GPUs
using tensor parallelism—every GPU has a piece of every expert. With EP enabled, the
303
Distributed Inference and vLLM

<!-- PDF page 341 -->

distribution changes: each GPU holds complete experts, but only a subset of them. The formula
is straightforward: EP_SIZE = TP_SIZE × DP_SIZE, and each GPU holds Total_Experts /
EP_SIZE complete experts.
Consider DeepSeek-R1 with its 256 routed experts. With TP=8, DP=1 and EP enabled, each of
the 8 GPUs holds 32 complete experts. With TP=1, DP=8 and EP enabled, the same distribution
occurs—32 experts per GPU—but the communication pattern changes. TP+EP uses all-reduce
(same as TP without EP), while DP+EP uses all-to-all communication to route tokens to the
GPUs holding their selected experts.
The choice between TP+EP and DP+EP also affects KV cache layout. Under standard multi-
head or grouped-query attention, tensor parallelism shards KV cache by head—each TP rank
stores only its slice. DP+EP partitions cache by request instead. MLA and MQA models are
different: tensor parallelism can replicate the compressed latent cache on every rank, which is
why DP+EP is often the better fit for memory-heavy MoE deployments like DeepSeek.
When should you use EP? The flag provides benefits when expert activation density is high
enough (>3%) that the all-to-all communication overhead is offset by memory bandwidth
gains from distributing experts. For ultra-sparse models (<1% activation), EP may actually hurt
performance. The EP flag also requires additional dependencies (DeepEP, pplx-kernels,
DeepGEMM) and may not be stable for all model/quantization/hardware combinations—
consult the vLLM documentation for your specific setup.
Combining parallelism strategies
Real-world deployments 
idx_1bd8a4c8rarely use a single parallelism strategy in isolation. A 405B model
might use TP=8 within each node (leveraging NVLink's 600+ GB/s bandwidth) and PP=4
across nodes (where network bandwidth drops to 100-400 Gb/s). An MoE model might
combine DP=4 for throughput scaling with EP enabled for efficient expert distribution.
Understanding how these strategies interact—and which combinations make sense—is
crucial for optimal deployment.
TP + PP: the standard Multi-Node configuration
Tensor parallelism and pipeline parallelism operate along orthogonal axes: TP splits each layer
horizontally, while PP splits the model vertically along layers. This orthogonality makes them
naturally complementary. The standard pattern is to use TP within nodes and PP across nodes,
matching each strategy to the interconnect it works best with.
This combination also reduces inter-node communication. With TP=4 within each node, the
data transferred between pipeline stages is only batch_size × sequence_length ×
Chapter 6
304

<!-- PDF page 342 -->

hidden_size / 4—each GPU sends only its shard, not the full tensor. For a model with
hidden_size=8192, this means transferring 2048 elements per token instead of 8192.
--tensor-parallel-size 4 --pipeline-parallel-size 8
Expert Parallelism combinations
For MoE models, the choice between TP+EP and DP+EP depends on whether you're optimizing
for latency or throughput.
TP+EP distributes experts across TP ranks using all-reduce communication. Every GPU
contributes to every request, which suits latency-sensitive workloads at low to moderate
concurrency. For MLA/MQA models, the KV-cache tradeoffs above usually favor DP+EP
instead.
DP+EP takes a different approach: it enables "DP Attention" where KV cache is partitioned
across GPUs rather than duplicated. Each GPU holds cache only for its assigned requests, and
experts are distributed across DP ranks using all-to-all communication. This is essential for
MLA/MQA models and works well for high-concurrency, throughput-focused workloads.
# TP+EP: latency-sensitive, low concurrency
--tensor-parallel-size 8 --enable-expert-parallel
# DP+EP: throughput-focused, high concurrency
--data-parallel-size 8 --enable-expert-parallel
One important detail: using ‑‑data‑parallel‑size alone (without 
‑‑enable‑expert‑parallel) for MoE models uses traditional DP with sharded experts, not DP
Attention. The EP flag is required to enable the partitioned KV cache behavior.
TP + DP: scaling both ways
When a model needs both sharding (to fit) and replication (for throughput), you can combine
TP and DP. Each DP rank contains a complete TP group, so the total GPU count is DP_size ×
TP_size. For example, ‑‑tensor‑parallel‑size 4 ‑‑data‑parallel‑size 2 uses 8 GPUs:
two replicas, each sharded across 4 GPUs.
For MoE models, you can add EP to this combination. The expert parallel size becomes EP_SIZE
= TP_SIZE × DP_SIZE, and experts are distributed across all GPUs in the combined group.
With ‑‑tensor‑parallel‑size 4 ‑‑data‑parallel‑size 2 ‑‑enable‑expert‑parallel,
experts are distributed across all 8 GPUs.
305
Distributed Inference and vLLM

<!-- PDF page 343 -->

The EP activation constraint
One subtlety worth
idx_654ac960 understanding: the EP flag only takes effect when TP_SIZE × DP_SIZE >
1. If you specify ‑‑enable‑expert‑parallel with TP=1 and DP=1, the flag is silently ignored.
Additionally, the communication pattern depends on DP size: with DP=1 (TP-only
configurations), vLLM uses all-reduce even when EP is enabled; with DP>1, it switches to all-
to-all communication to enable the partitioned KV cache behavior.
Hands-On examples
This section provides practical examples for common deployment scenarios. Each example
includes the key configuration options and explains when you might use that particular setup.
Basic vLLM setup with Tensor Parallelism
The simplest distributed setup 
idx_e6addd21uses tensor parallelism to spread a model across multiple GPUs
within a single node. This is the go-to configuration when your model doesn't fit on a single
GPU but fits within a single node's GPU memory.
# Serve a model with tensor parallelism on 4 GPUs
python -m vllm.entrypoints.api_server \
    --model meta-llama/Llama-2-70b-hf \
    --tensor-parallel-size 4 \
    --port 8000
With ‑‑tensor‑parallel‑size 4, vLLM shards the model weights across 4 GPUs. Each GPU
holds approximately 17.5B parameters (70B / 4), plus its share of the KV cache. The GPUs
communicate via all-reduce operations at each layer, so this configuration works best when
you have fast interconnect like NVLink between the GPUs.
Multi-Node with TP and PP
For very large models that
idx_62ec3b84 exceed single-node capacity, combine tensor parallelism within
nodes with pipeline parallelism across nodes. This example shows how to serve DeepSeek R1
(671B parameters) across multiple nodes.
# Serve DeepSeek R1 with combined parallelism
python -m vllm.entrypoints.api_server \
    --model deepseek-ai/DeepSeek-R1 \
    --tensor-parallel-size 4 \
    --pipeline-parallel-size 8 \
    --enable-chunked-prefill \
Chapter 6
306

<!-- PDF page 344 -->

--max-num-batched-tokens 2048 \
    --port 8000
This configuration uses 32 GPUs total (4 TP × 8 PP). Each pipeline stage holds roughly 84B
parameters (671B / 8), sharded across 4 GPUs within that stage. Chunked prefill
(‑‑enable‑chunked‑prefill) interleaves long prompts with decode work; 
‑‑max‑num‑batched‑tokens 2048 caps how many prompt tokens are processed per step—
without this, one long prompt can stall the pipeline while other requests wait.
Custom chunked prefill configuration
For offline batch inference
idx_c257aee0 or when you need fine-grained control over the engine
configuration, use the Python API directly. This example shows how to configure chunked
prefill programmatically.
# vLLM configuration for optimal chunked prefill
from vllm import LLM, SamplingParams
llm = LLM(
    model="meta-llama/Llama-2-70b-hf",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
    enable_chunked_prefill=True,
    max_num_seqs=256,  # Adjust based on your KV cache
    max_num_batched_tokens=1024,  # Max tokens per scheduler step; tune for your 
prefill/decode mix
)
# Generate text
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
outputs = llm.generate(["Hello, how are you?"], sampling_params)
The max_num_seqs parameteridx_5b7c875c limits concurrent sequences, which directly affects KV cache
memory usage. With 256 sequences and a 4K context length, you need memory for 256 × 4K ×
(key_size + value_size) per layer. Setting max_num_batched_tokens=1024 limits how many
prompt tokens the scheduler prefills at once, so long prompts are interleaved with decode
steps from other requests.
307
Distributed Inference and vLLM

<!-- PDF page 345 -->

Profiling with Nsight Systems
Before committing to a parallelism 
idx_485af7eaconfiguration, profile your workload to understand where
time is spent. Nsight Systems captures GPU activity, CUDA kernels, and NCCL communication,
revealing whether you're compute-bound or communication-bound.
# Profile vLLM to understand communication overhead
nsys profile \
    --trace=cuda,nvtx \
    --output=profile.qdrep \
    python -m vllm.entrypoints.api_server \
        --model meta-llama/Llama-2-70b-hf \
        --tensor-parallel-size 4
# Analyze results
nsys-ui profile.qdrep
In the Nsight Systems UI, look for NCCL operations (all-reduce, all-gather) and compare their
duration to compute kernels. If communication dominates, consider reducing TP size or
switching to PP. If compute dominates, you have room to increase TP for lower latency. The
profile also reveals pipeline bubbles—gaps where GPUs sit idle—which indicate opportunities
to tune chunked prefill or request group sizes.
Best practices
Before deploying, profile your workload with Nsight Systems to understand the
communication-to-computation ratio. Tune max_num_batched_tokens based on your prefill-
to-decode mix: larger values are more efficient for prefill-heavy workloads, while smaller
values reduce latency for decode-heavy workloads. Consider your hardware: NVLink makes TP
attractive, while PCIe-only systems may benefit from PP even within a single node. Calculate
available KV cache space to determine optimal TP size—sometimes more parallelism means
more cache capacity, which translates to higher throughput. And remember: what works for
one deployment may not work for another. Experiment, measure, and iterate.
Summary
This chapter covered the fundamentals of distributed inference with vLLM, from the memory
management innovations that make efficient serving possible to the parallelism strategies that
scale beyond single GPUs.
We started with PagedAttention, vLLM's breakthrough contribution to LLM serving. By
treating KV cache like virtual memory—allocating fixed-size blocks that can be scattered
Chapter 6
308

<!-- PDF page 346 -->

across GPU memory and reclaimed when requests complete—PagedAttention eliminates the
fragmentation that plagued earlier serving systems. The block-based design also eliminates
padding FLOPs: attention kernels iterate only over blocks that exist, never wasting compute on
padded positions. Together, these innovations enable 2-4x higher throughput compared to
traditional approaches.
We then explored the three fundamental parallelism strategies. Tensor parallelism splits each
layer horizontally across GPUs, reducing per-GPU memory requirements and latency at the
cost of all-reduce communication every layer. Data parallelism replicates the model across
GPUs, scaling throughput linearly with zero communication overhead, but requiring each
replica to store complete weights. Pipeline parallelism splits the model vertically along layers,
enabling multi-node deployments where inter-node bandwidth is limited, but introducing
pipeline bubbles that must be mitigated with request groups and chunked prefill.
For MoE models, expert parallelism modifies how experts are distributed and how tokens are
routed. Choose TP+EP when you want all GPUs on every request (lower latency); choose
DP+EP when you want request-partitioned KV cache and higher throughput—especially for
MLA/MQA models.
The decision framework is straightforward: start with the minimum parallelism needed to fit
your model (TP first, then PP for multi-node), then add DP to scale throughput. Profile your
workload to understand the communication-to-computation ratio, and tune 
max_num_batched_tokens based on your prefill-to-decode mix. Don't set parameters
arbitrarily—measure, iterate, and optimize for your specific deployment.
Looking ahead, vLLM continues to evolve with disaggregated prefill/decode (separating the
compute-bound prefill from the memory-bound decode onto different hardware), improved
EP stability across model/quantization/hardware combinations, and tighter integration with
emerging hardware like AMD MI300X and Intel Gaudi.
vLLM's model parallelism approach excels for large models and high-throughput workloads.
But what if you need ultra-low latency for interactive applications, or you want to handle
thousands of concurrent requests with sophisticated routing and session persistence? The next
chapter introduces SGLang, which takes a different approach: rather than focusing on model
sharding, SGLang emphasizes request-level routing, prefix caching, and workload
disaggregation to achieve different performance characteristics.
Code summary
vllm.LLM: vLLM LLM class for model loading and inference
vllm.SamplingParams: Configuration for text generation sampling
• 
• 
309
Distributed Inference and vLLM

<!-- PDF page 347 -->

vllm.engine.LLMEngine: Core vLLM inference engine
vllm.worker.worker.Worker: vLLM worker process for distributed inference
vllm.engine.arg_utils: vLLM command-line argument utilities
vllm.distributed.parallel_state: vLLM parallel state management
vllm.engine.async_llm_engine.AsyncLLMEngine: Async inference engine for serving
Useful links
vLLM and PagedAttention
Efficient Memory Management for Large Language Model Serving with PagedAttention
(2023): https://arxiv.org/abs/2309.06180
vLLM Documentation: https://docs.vllm.ai/
vLLM GitHub: https://github.com/vllm-project/vllm
vLLM Roadmap: https://roadmap.vllm.ai
Distributed Inference
vLLM Documentation - Parallelism and Scaling: https://docs.vllm.ai/en/stable/
serving/parallelism_scaling/
vLLM Documentation - Data Parallel Deployment: https://docs.vllm.ai/en/
stable/serving/data_parallel_deployment.html
vLLM Documentation - Distributed Serving: https://docs.vllm.ai/en/stable/
serving/distributed_serving.html
NVIDIA Dynamo KV Cache Manager: https://docs.nvidia.com/dynamo/archive/
0.2.0/architecture/kv_cache_manager.html
Research
When to Reason: Semantic Router for vLLM (2025): https://arxiv.org/abs/
2510.08731
Distributed Inference with vLLM (Red Hat, 2025): https://developers.redhat.com/
articles/2025/02/06/distributed-inference-with-vllm
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
• 
Chapter 6
310

<!-- PDF page 348 -->

References
https://docs.vllm.ai/en/latest/models/supported_models.html
Kwon et al., Efficient Memory Management for Large Language Model Serving with 
PagedAttention, 2023.https://arxiv.org/abs/2309.06180
Exercises
Implement KV cache management
Implement a simplified KV cache manager to understand how vLLM manages memory during
inference.
Requirements:
Class signature: 
class KVCacheManager:
def __init__(self, num_layers: int, num_heads: int, head_dim: int, 
block_size: int, num_blocks: int):
"""Initialize KV cache with block-based allocation."""
pass
def allocate(self, seq_id: int, num_tokens: int) -> list[int]:
"""Allocate blocks for a sequence. Return block indices."""
pass
def free(self, seq_id: int):
"""Free all blocks for a sequence."""
pass
def get_cache(self, seq_id: int) -> tuple[torch.Tensor, torch.Tensor]:
"""Get K and V tensors for a sequence."""
pass
Use block-based allocation (like PagedAttention)
Track free and allocated blocks
Support dynamic growth as sequences generate tokens
Implement defragmentation (optional)
1. 
2. 
• 
• 
• 
• 
• 
311
Distributed Inference and vLLM

<!-- PDF page 349 -->

Test your implementation:
import torch
# Initialize cache manager
cache_mgr = KVCacheManager(
    num_layers=32,
    num_heads=32,
    head_dim=128,
    block_size=16,
    num_blocks=1000
)
# Allocate for multiple sequences
seq1_blocks = cache_mgr.allocate(seq_id=1, num_tokens=100)
seq2_blocks = cache_mgr.allocate(seq_id=2, num_tokens=50)
print(f"Seq 1: {len(seq1_blocks)} blocks")
print(f"Seq 2: {len(seq2_blocks)} blocks")
print(f"Free blocks: {cache_mgr.num_free_blocks}")
# Free sequence 1
cache_mgr.free(seq_id=1)
print(f"After free: {cache_mgr.num_free_blocks} free blocks")
Implement continuous batching
Create a simple continuous batching scheduler that processes requests as they arrive.
Requirements:
Class signature: 
class ContinuousBatchingScheduler:
def __init__(self, max_batch_size: int, max_seq_len: int):
pass
def add_request(self, request_id: int, prompt_tokens: list[int]):
"""Add a new request to the queue."""
pass
def step(self) -> dict:
• 
Chapter 6
312

<!-- PDF page 350 -->

"""Execute one generation step. Return completed requests."""
pass
def get_batch(self) -> list[int]:
"""Get current batch of request IDs."""
pass
Maintain a queue of pending requests
Add new requests to running batch when space available
Remove completed requests immediately
Prioritize prefill for new requests
Test your implementation:
scheduler = ContinuousBatchingScheduler(max_batch_size=8, max_seq_len=2048)
# Simulate incoming requests
import time
import random
for i in range(20):
# Add request with random prompt length
    prompt_len = random.randint(10, 100)
    scheduler.add_request(request_id=i, prompt_tokens=list(range(prompt_len)))
# Run generation steps
for _ in range(5):
        completed = scheduler.step()
if completed:
print(f"Completed: {completed}")
print(f"Step {i}: batch size = {len(scheduler.get_batch())}")
Benchmark vLLM throughput
Write a comprehensive benchmark for vLLM inference throughput under different
configurations.
Requirements:
Test variables: 
Batch sizes: 1, 4, 8, 16, 32
• 
• 
• 
• 
• 
◦ 
313
Distributed Inference and vLLM

<!-- PDF page 351 -->

Input lengths: 128, 512, 1024, 2048
Output lengths: 64, 128, 256, 512
Tensor parallelism: 1, 2, 4 GPUs
Measure: 
Throughput (tokens/second)
Time to first token (TTFT)
Time per output token (TPOT)
GPU memory utilization
Generate plots and analysis
Test your implementation:
from vllm import LLM, SamplingParams
def benchmark_vllm(
model_name: str,
batch_size: int,
input_len: int,
output_len: int,
tp_size: int = 1
) -> dict:
"""Benchmark vLLM with specific configuration."""
    llm = LLM(model=model_name, tensor_parallel_size=tp_size)
# Generate test prompts
    prompts = ["Hello " * (input_len // 2)] * batch_size
    sampling_params = SamplingParams(max_tokens=output_len)
# Warmup
    _ = llm.generate(prompts[:1], sampling_params)
# Benchmark
import time
    start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.time() - start
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    throughput = total_tokens / elapsed
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
◦ 
• 
Chapter 6
314

<!-- PDF page 352 -->

return {
"throughput": throughput,
"latency": elapsed / batch_size,
"ttft": outputs[0].metrics.first_token_time,
    }
# Run benchmarks
results = []
for batch_size in [1, 4, 8, 16]:
for input_len in [128, 512, 1024]:
        metrics = benchmark_vllm(
"Qwen/Qwen2.5-0.5B-Instruct",
            batch_size, input_len, output_len=128
        )
        results.append({"batch": batch_size, "input": input_len, **metrics})
print(f"Batch={batch_size}, Input={input_len}: {metrics['throughput']:.
1f} tok/s")
Implement speculative decoding
Create a simple speculative decoding implementation to understand the technique.
Requirements:
Use a small draft model to generate candidate tokens
Verify candidates with the target model
Implement rejection sampling for correctness
Measure speedup vs standard decoding
Handle variable acceptance rates
Test your implementation:
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
class SpeculativeDecoder:
def __init__(self, target_model, draft_model, tokenizer, num_speculative: int
= 4):
self.target = target_model
self.draft = draft_model
self.tokenizer = tokenizer
• 
• 
• 
• 
• 
315
Distributed Inference and vLLM

<!-- PDF page 353 -->

self.num_speculative = num_speculative
def generate(self, prompt: str, max_tokens: int) -> str:
"""Generate with speculative decoding."""
pass
def _draft_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
"""Generate speculative tokens with draft model."""
pass
def _verify_tokens(self, input_ids: torch.Tensor, 
draft_tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
"""Verify draft tokens with target model. Return accepted tokens."""
pass
# Test speculative decoding
target = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B").cuda()
draft = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B").cuda()
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
decoder = SpeculativeDecoder(target, draft, tokenizer, num_speculative=4)
# Compare with standard decoding
prompt = "The capital of France is"
speculative_output = decoder.generate(prompt, max_tokens=50)
print(f"Speculative: {speculative_output}")
Deploy vLLM with OpenAI-Compatible API
Set up a vLLM server with the OpenAI-compatible API and write a client to interact with it.
Requirements:
Start vLLM server with OpenAI API
Implement client for chat completions
Support streaming responses
Add request timeout and retry logic
Measure latency distribution
• 
• 
• 
• 
• 
Chapter 6
316

<!-- PDF page 354 -->

Test your implementation:
# Start server (in terminal)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --port 8000
import httpx
import asyncio
from typing import AsyncIterator
class VLLMClient:
def __init__(self, base_url: str = "http://localhost:8000"):
self.base_url = base_url
self.client = httpx.AsyncClient(timeout=60.0)
async def chat(self, messages: list[dict], stream: bool = False) -> str | 
AsyncIterator[str]:
"""Send chat completion request."""
pass
async def list_models(self) -> list[str]:
"""List available models."""
pass
async def main():
    client = VLLMClient()
# List models
    models = await client.list_models()
print(f"Available models: {models}")
# Chat completion
    messages = [{"role": "user", "content": "What is machine learning?"}]
    response = await client.chat(messages)
print(f"Response: {response}")
# Streaming
print("Streaming: ", end="")
async for chunk in await client.chat(messages, stream=True):
print(chunk, end="", flush=True)
317
Distributed Inference and vLLM

<!-- PDF page 355 -->

print()
asyncio.run(main())
Expected learning outcomes
After completing these exercises, you should be able to:
Understand KV cache management and block-based allocation
Implement continuous batching for efficient inference
Benchmark and optimize vLLM throughput
Understand speculative decoding and its tradeoffs
Deploy and interact with vLLM's OpenAI-compatible API
Analyze inference performance bottlenecks
Subscribe to Deep Engineering
Join thousands of developers and architects who want to understand how software is
changing, deepen their expertise, and build systems that last.
Deep Engineering is a weekly expert-led newsletter for experienced practitioners, featuring
original analysis, technical interviews, and curated insights on architecture, system design,
and modern programming practice.
Scan the QR or visit the link to subscribe for free.
https://packt.link/deep-engineering-newsletter
• 
• 
• 
• 
• 
• 
Chapter 6
318


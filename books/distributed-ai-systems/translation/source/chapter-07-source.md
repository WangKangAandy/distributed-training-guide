# Chapter 7: Cross-Request Optimization with SGLang

> English source extracted from PDF pages 356-401.

<!-- PDF page 356 -->

7
Cross-Request Optimization with
SGLang
RadixAttention, structured generation, and request-level routing for low-latency
inference
The best way to predict the future is to invent it.
Alan Kay, Computer Scientist
A different philosophy for distributed inference
In the previous chapter, we
idx_8e78790d explored vLLM's approach to distributed inference: model
parallelism. When a model is too large for a single GPU, vLLM splits the model weights across
multiple GPUs using tensor parallelism (TP) or pipeline parallelism (PP). Workers must
synchronize—all-reduce operations for TP, pipeline stages for PP—and the system optimizes
for throughput by batching as many requests as possible.
SGLangidx_ec5d9a65 takes a different approach. It supports TP, PP, and Expert Parallelism (EP) just like
vLLM, but elevates cross-request optimization to a first-class concern. While vLLM primarily
focuses on intra-request execution efficiency (how efficiently a single request is processed),
SGLang additionally optimizes inter-request execution efficiency (how requests interact and
share resources).
The core 
idx_2a358f6ainnovations that enable this 
idx_43c94aacare RadixAttention[1] and the zero-overhead
scheduler. RadixAttention organizes KV cache as a radix tree, allowing requests with common
prefixes to share cached computations. The scheduler overlaps CPU work with GPU

<!-- PDF page 357 -->

computation, eliminating idle time. These optimizations work at the kernel and scheduler
level, forming the foundation of SGLang's performance.
On top of this execution engine, SGLang 
idx_fa6adb0cintroduces request-level routing as a scaling
primitive. Instead of only scaling through model parallelism (splitting weights), SGLang can
scale through request routing (distributing requests to independent workers). A router directs
traffic based on cache locality, session affinity, and load balancing. This is particularly effective
for workloads where models fit on a single GPU or small TP group.
The combination is powerful for specific workloads. For multi-turn conversations with shared
system prompts, RadixAttention's prefix caching combined with session affinity can reduce
latency by 2-3x on follow-up requests. But this benefit is conditional—it requires prefix reuse,
conversational workloads, and non-batch-dominated scenarios. For batch throughput
workloads or very large models requiring extensive model parallelism, vLLM's approach may
be more appropriate.
SGLang (Structured Generation Language) emerged from the 
idx_7d7f8bceLMSYS team at UC Berkeley—
the same group behind the Chatbot Arena leaderboard. While vLLM focused on memory
efficiency through PagedAttention, SGLang's creators asked a different question: how can we
optimize across requests, enabling them to share computation and benefit from each other?
The answer led to RadixAttention for cross-request KV cache sharing, XGrammar for
constrained structured output, and a zero-overhead scheduler that maximizes GPU utilization.
Request-level routing emerged later as a production scaling layer that complements these core
innovations.
Prerequisites
SGLang runs on Linux with 
idx_2dd082b6Python 3.10 or later. You'll need an NVIDIA GPU with CUDA
support for GPU-accelerated inference. While SGLang also supports other accelerators, NVIDIA
remains the most common deployment target.
Installation
SGLang can be installed using several 
idx_f8b0d5aemethods. Docker is the quickest way to try SGLang
without installing dependencies locally.
Docker Setup
Pre-built Docker images are available on the SGLang Docker Hub page https://
hub.docker.com/r/lmsysorg/sglang. These images bundle all dependencies, making it easy
to get started.
SGLang supports a
idx_5a83e142 diverse range of model types, each optimized for different use cases. Base
models like meta‑llama/Llama‑3.2‑1B are pre-trained language models that use the /v1/
Chapter 7
320

<!-- PDF page 358 -->

completions endpoint for text completion. Chat models such as Qwen/
Qwen2.5‑0.5B‑Instruct are fine-tuned for conversations and use /v1/chat/completions.
Embedding models like Qwen/Qwen3‑Embedding‑0.6B generate vector representations
through /v1/embeddings. For more specialized tasks, SGLang supports diffusion language
models for non-autoregressive generation, multimodal models that accept images and videos
alongside text, rerank models for search result ordering, and reward models for reinforcement
learning applications. SGLang also accelerates diffusion models for image and video
generation tasks.
The SGLang server exposes an OpenAI-compatible API, making it a drop-in replacement for
applications already using the OpenAI API format. For a complete list of endpoints with
detailed descriptions and usage examples, see the OpenAI-Compatible API Endpoints
section in the Appendix.
Pull the Latest Image
Pull the latest Docker image. The runtime image requires approximately 16GB of disk space.
docker pull lmsysorg/sglang:latest-runtime
The latest‑runtime tag provides a production-ready image with minimal dependencies.
There's also a latest tag that includes development tools and build dependencies, but at
around 35GB, it's significantly larger. For most use cases, the runtime image is sufficient.
Run the Docker Container
The Docker image runs an OpenAI-compatible server. To avoid hardcoding the model name,
set it as an environment variable:
export SGLANG_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
Then run the container:
docker run --runtime nvidia --gpus all \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  --env "SGLANG_MODEL=$SGLANG_MODEL" \
  -p 30000:30000 --ipc=host --shm-size 32g \
  lmsysorg/sglang:latest-runtime \
  python3 -m sglang.launch_server \
    --model-path $SGLANG_MODEL \
321
Cross-Request Optimization with SGLang

<!-- PDF page 359 -->

--host 0.0.0.0 \
    --port 30000
SGLang supports Llama, Mistral, Qwen, Gemma, Phi, and other HuggingFace architectures;
legacy causal LMs such as facebook/opt‑125m work too, though chat endpoints expect
instruct-tuned checkpoints. Some models require ‑‑trust‑remote‑code. See the SGLang
documentation https://docs.sglang.io for the full list.
Here are some small
idx_313626a6 models suitable for learning purposes:
Model Name
Type
Parameter Size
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
3.8B total, ~1.1B active
Qwen/Qwen3‑Embedding‑0.6B
Embedding
0.6B
Qwen/Qwen2‑VL‑2B‑Instruct
VLM/Multimodal
2B
BAAI/bge‑reranker‑v2‑m3
Rerank
0.6B
jason9693/Qwen2.5‑1.5B‑apeach
Reward/Classify
1.5B
To use any of these models, replace the model name in the Docker command. For example, to
serve meta‑llama/Llama‑3.2‑1B‑Instruct, change ‑‑model‑path $SGLANG_MODEL to 
‑‑model‑path meta‑llama/Llama‑3.2‑1B‑Instruct.
The Docker flags deserve explanation. The ‑‑runtime nvidia ‑‑gpus all flag enables GPU
access; replace ‑‑gpus all with ‑‑gpus '"device=0"' for a single GPU or ‑‑gpus
'"device=0,1"' for specific GPUs. The volume mount ‑v $HOME/.cache/huggingface:/
root/.cache/huggingface shares your local Hugging Face cache with the container, avoiding
repeated model downloads. The ‑‑ipc=host flag allows the container to access the host's
shared memory, which PyTorch uses for efficient data sharing during tensor parallel inference.
Finally, ‑‑shm‑size 32g sets the shared memory size, which is important for SGLang's KV
cache management and RadixAttention features.
Verify the Setup
Chapter 7
322

<!-- PDF page 360 -->

Once the container is running, verify it's working correctly. First, check that the server is
responding:
curl -w "HTTP Status: %{http_code}\n" http://localhost:30000/health
List the available models:
curl http://localhost:30000/v1/models
Test a base model 
idx_221a3885completion:
curl http://localhost:30000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "prompt": "The result of 1+1 is",
    "max_tokens": 3
  }'
Test a chat model:
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ]
  }'
For deterministic output (same result every time), add "temperature": 0:
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$SGLANG_MODEL"'",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "temperature": 0
  }'
323
Cross-Request Optimization with SGLang

<!-- PDF page 361 -->

For alternative installation methods (pip, uv, or from source), refer to the SGLang installation
guide https://docs.sglang.io/get_started/install.html. The documentation also covers
model-specific requirements and advanced configuration options.
Overview of the SGLang architecture
SGLang's architecture follows a frontend-backend design 
idx_e4008387pattern. The frontend (API Server)
handles client requests, while the backend (SGLang Runtime, or SRT) executes inference. This
separation allows the system to optimize each layer independently.
Figure 7.1: SGLang Architecture
Figure 7.1 illustrates
idx_5c363960 the flow of requests through SGLang. Clients (either SGLang programs
using the native interpreter or standard HTTP clients) send requests to the API Server, which
serves as the entry point. The SGLang Runtime (SRT) then 
idx_415dbf22processes these requests through a
pipeline of components. The Tokenizer converts
idx_af1117c2 incoming text into numerical tokens that the
model can 
idx_49a5fd4aprocess. The Request Queue buffers these tokenized requests, managing
Chapter 7
324

<!-- PDF page 362 -->

concurrency, and preparing them for batching. The Scheduler is where SGLang's intelligence
lives—it batches requests intelligently, prioritizes tasks
idx_3a7db967 that can benefit from KV cache reuse
through RadixAttention, and implements zero-overhead scheduling that overlaps CPU work
with GPU computation. The GPU Workers execute 
idx_4f4bb5b1the actual model inference, and can be
organized for tensor parallelism (where workers collaborate on a single request) or as
independent workers for data parallelism. Finally, the Detokenizer converts
idx_08b2e251 generated tokens
back into human-readable text, and the response flows back through the API Server to the
client.
For distributed deployments, SGLang 
idx_28fd2956adds a Router (also called Model Gateway) layer above
the API Server. The Router distributes requests across multiple SRT instances, maintaining
session affinity so that requests from the same conversation go to the same worker (preserving
KV cache locality). It includes a control plane for worker management, load monitoring, and
health checking, plus a data plane that implements various load balancing policies.
The architectural difference
idx_360b8ece from vLLM lies in optimization focus. vLLM uses a scheduler-
executor-worker pattern optimized for intra-request efficiency—PagedAttention for memory
management, model parallelism for large models. SGLang's architecture additionally
optimizes inter-request efficiency through RadixAttention and cache-aware scheduling. Both
systems support TP/PP/EP for model parallelism; SGLang adds request-level routing as a
complementary scaling primitive for workloads where models fit on individual workers.
Figure 7.2: vLLM vs SGLang architecture comparison
Figure 7.2 contrasts the two architectural approaches. On the left, vLLM's model parallelism
requires workers to synchronize via all-reduce on every layer—necessary for splitting large
models, but adding communication overhead. On the right, SGLang's router-based
architecture distributes requests to independent workers, each holding a complete model.
Workers process requests without inter-worker synchronization, and the router handles load
325
Cross-Request Optimization with SGLang

<!-- PDF page 363 -->

balancing and cache-aware routing. This independence enables horizontal scaling without
communication overhead, but requires each worker to hold the full model (or a small TP
group).
SGLang core theory
SGLang's performance advantages
idx_54413bc4 come primarily from its execution engine innovations. The
core technologies are RadixAttention for KV cache reuse across requests, a zero-overhead
scheduler for
idx_b933f267 eliminating CPU/GPU idle time, XGrammar for 
idx_ca99960astructured output decoding, and 
operator fusion to 
idx_fbf312c1reduce kernel launch overhead. These kernel-level and scheduler-level
optimizations form the foundation, working effectively regardless of deployment topology.
While vLLM focuses on memory efficiency within individual requests (PagedAttention),
SGLang emphasizes optimizations that span multiple requests. This makes SGLang
particularly effective for workloads where many requests share common patterns—system
prompts, few-shot examples, or multi-turn conversations.
RadixAttention: prefix cache reuse
RadixAttention is
idx_31be9f0d perhaps SGLang's most distinctive innovation. While vLLM's
PagedAttention optimizes
idx_85fd195e memory management within a single request's KV cache,
RadixAttention optimizes across multiple requests by sharing KV cache for common prefixes.
vLLM's prefix caching (on by default in recent releases) achieves similar reuse by hashing
shared token blocks; RadixAttention instead keeps an explicit radix tree and ties prefix lookup
directly into batch scheduling. The payoff shows up when many requests share long, identical
prefixes—system prompts, few-shot templates, or the early turns of multi-turn chats.
Consider a typical AI assistant deployment. Every request starts with the same system prompt:
"You are a helpful assistant. You provide accurate, helpful responses..." This system prompt
might be 500 tokens. In a traditional system, if 100 users send requests simultaneously, the
system computes KV cache for that 500-token prefix 100 times—a massive waste of
computation and memory.
RadixAttention solves this by organizing the KV cache as a radix tree (also called a prefix tree).
In this data structure, common prefixes are stored once and shared across all requests that use
them. When a new request arrives, the system finds the longest matching prefix in the tree,
reuses the existing KV cache for that prefix, and only computes KV cache for the new tokens. As
requests complete, shared prefixes remain in the tree for future reuse while unique suffixes are
evicted.
Chapter 7
326

<!-- PDF page 364 -->

Figure 7.3: RadixAttention prefix sharing
Figure 7.3 illustrates how RadixAttention shares KV cache across requests. Suppose three
requests arrive with a common system prompt: "You are helpful. What is Python?", "You are
helpful. Explain ML.", and "You are helpful. Write code." The radix tree stores the shared prefix
"You are helpful. " once (green node), while each request's unique suffix is stored separately
(yellow nodes).
The KV cache for "You are helpful. " is computed once and shared by all three requests. Each
unique suffix is computed separately. The savings compound as more requests share the same
prefix.
The performance benefits are substantial—but conditional on workload characteristics. For
workloads with long shared prefixes (system prompts, few-shot examples, multi-turn
conversations), RadixAttention can reduce prefill computation by up to 90%. For workloads
without prefix sharing (unique prompts, single-turn interactions), the benefit is minimal.
Memory efficiency improves because shared prefixes are stored once rather than per request.
Latency drops 2-3x for requests that hit the cache. And throughput increases because reduced
per-request memory enables larger batch sizes.
SGLang's scheduler
idx_15d91b58 is aware of the radix cache and uses it to optimize batch formation. When 
idx_ae972ba5selecting the next batch to run, the scheduler sorts requests by their longest matching prefix
length and prioritizes requests with longer shared prefixes. This maximizes cache hit rates and
GPU utilization.
327
Cross-Request Optimization with SGLang

<!-- PDF page 365 -->

The cache also integrates with session affinity. When requests from the same session are
routed to the same worker, the radix tree on that worker accumulates the conversation history.
Follow-up messages in a conversation benefit from the cached KV from previous turns,
dramatically reducing latency for multi-turn interactions. But what happens as conversations
grow and memory fills up?
Figure 7.4: RadixAttention tree evolution and LRU eviction-1. Source: Zheng et al., 2023
Figure 7.4, Figure 7.5, and Figure 7.6 trace the lifecycle of a radix tree from birth to maturity. In
panel (1), the tree is empty—no requests have arrived yet. Panel (2) shows the first chat
session: "You are a helpful assistant. User: Hello! Assistant: Hi!" becomes a single node. When a
follow-up message extends this conversation in panel (3), something interesting happens: the
tree restructures itself. The original content splits into a shared prefix node and a new branch
for the continuation "User: Solve this problem...".
As more users arrive, the tree reveals its true power. Panel (4) shows multiple chat sessions—
each starting with "You are a helpful assistant."—branching from a single shared prefix node.
One user asks "Hello!", another asks "What can you do?", and a third poses a different
question. The system prompt is stored once and shared by all.
Figure 7.5: RadixAttention tree evolution and LRU eviction-2. Source: Zheng et al., 2023
But memory is finite. Panels (5), (8), and (9) show what happens under pressure. When a new
request needs space, SGLang's
idx_db129de2 LRU (Least Recently Used) policy kicks in. In panel (5), node (c)
—an older, inactive
idx_324a60df conversation—gets evicted (marked with an orange dashed box and "X")
to make room for "Write a story...".
Chapter 7
328

<!-- PDF page 366 -->

Figure 7.6: RadixAttention tree evolution and LRU eviction-3. Source: Zheng et al., 2023
As pressure mounts in panels (8) and (9), entire conversation branches disappear, but the
frequently accessed system prompt and active sessions survive. The tree self-prunes, keeping
what matters and discarding what doesn't.
Under the hood, SGLang implements RadixAttention through a two-level memory pool (as of
SGLang v0.5). The first level maps each request to its tokens' KV cache indices. The second level
stores the actual KV cache data, organized as [num_layers, max_tokens, num_heads,
head_dim]. The radix tree sits on top of these pools, tracking which prefixes are cached and
enabling efficient lookup and sharing.
Structured output decoding with XGrammar
Many applications need LLMs to 
idx_404b5a60generate output in specific formats—JSON for API responses,
SQL for database queries, or custom schemas for domain-specific tasks. The naive approach to
constraint decoding checks each generated token against grammar rules and masks invalid
tokens. But with vocabularies of 128K tokens (like Llama-3), checking every token at each step
becomes computationally prohibitive.
SGLang routes structured output
idx_d76b3c4c through XGrammar by default, with Outlines and llguidance
as alternative grammar backends. XGrammar precompiles valid token sets into finite-state
machines for context-free rules—for example, when generating a boolean, only "true" and
"false" tokens remain valid. This precompilation covers most tokens in typical JSON or schema
constraints. For context-sensitive rules (such as balanced parentheses), it uses pushdown
automata with tree-based stack management to avoid expensive stack snapshots.
The result is structured output idx_8e4e2ba7 with guaranteed validity and minimal overhead. Here is the
OpenAI-compatible call on a running server:
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
329
Cross-Request Optimization with SGLang

<!-- PDF page 367 -->

"model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Extract: John is 30 years old, lives 
in NYC"}],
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
For offline batch jobs, pass the same schema through sampling_params on the Python Engine:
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
XGrammar supports
idx_c96ef435 context-free grammars broadly—JSON, SQL, domain-specific languages,
and other
idx_006a247f structured formats your application needs.
Chapter 7
330

<!-- PDF page 368 -->

Operator fusion
Modern GPUs are fast at 
idx_12ee995acomputation, but each kernel launch carries overhead. Layer
normalization, linear 
idx_cb079c21projection, and activation as separate kernels mean multiple launches
and extra memory traffic. SGLang ships fused CUDA kernels for common transformer patterns
—layer norm plus linear plus activation, attention output projections, and MoE routing fused
with expert GEMM—so intermediate results stay in registers instead of round-tripping
through global memory. For MoE models, specialized kernels combine expert routing with
computation to reduce all-to-all overhead.
Zero-overhead scheduler
Traditional inference 
idx_4ab58a52systems execute scheduling and computation serially: the CPU schedules
the next batch, then the GPU computes it, then the CPU processes results and schedules again.
The GPU sits idle while the CPU works, and scheduler overhead can consume 50% or more of
total time.
SGLang's zero-overhead scheduleridx_912ac29a eliminates this idle time by overlapping CPU scheduling
with GPU computation. The key insight is that while the GPU processes batch N, the CPU can
prepare batch N+1 and process results from batch N-1. The GPU never waits for the CPU.
Figure 7.7: Serial vs. zero-overhead scheduler
Figure 7.7 illustrates the difference. In the serial scheduler (top), CPU and GPU alternate: the
GPU sits idle during scheduling, and the CPU sits idle during computation. In the zero-
overhead scheduler (bottom), CPU work (pre-scheduling, launching, post-processing)
overlaps with GPU computation. While the GPU processes one batch, the CPU prepares the
next batch and processes results from the previous batch. The GPU never waits.
331
Cross-Request Optimization with SGLang

<!-- PDF page 369 -->

The scheduler splits CPU work into two logical parts. The "Scheduler CPU" handles pre-
scheduling (collecting requests, matching prefixes in the radix tree, allocating memory) and
post-scheduling (checking completion conditions, removing finished requests, updating
cache). The "Launch CPU" handles kernel launches and result processing. These can overlap
because they operate on different batches.
To make this overlap work, SGLang uses a token placeholder mechanism. When the scheduler
dispatches a batch to the GPU, it doesn't wait for results. Instead, it allocates placeholder
tokens and continues scheduling the next batch. A background thread monitors GPU
completion and replaces placeholders with actual tokens when
idx_9ca36943 results are ready.
The performance benefits are substantial: up to 2x throughput improvement over serial
scheduling, with lower end-to-end latency because the GPU is always busy.
Router-based distributed architecture
Beyond its core execution engine, SGLang introduces request-level routing as a scaling
primitive that complements traditional model parallelism. This is not a replacement for TP/PP
—SGLang supports those just like vLLM. Rather, routing providesidx_70b20897 an additional scaling
dimension for workloads where models fit on individual workers.
The key distinction: eliminating intra-layer synchronization is impossible when using TP/PP—
you still need all-reduce for TP, pipeline handoffs for PP. What router-based scaling eliminates
is inter-request synchronization. Each worker processes requests independently, with no
coordination overhead between workers. The router directs traffic based on load, cache
locality, and session affinity.
To be precise: router-based architecture eliminates cross-request synchronization (no
coordination between workers processing different requests), but not intra-layer collective
operations (TP still requires all-reduce, PP still requires pipeline handoffs, EP still requires all-
to-all). If you use TP=8 within each worker, those 8 GPUs still synchronize on every layer—the
router doesn't change that. What the router eliminates is the need for workers to coordinate
with each other.
This is most valuable when models fit on a single GPU or small TP group (2-8 GPUs). For very
large models requiring extensive TP/PP across many GPUs, the router adds little value—you're
limited by model parallelism anyway. But for smaller models serving high QPS, routing enables
horizontal scaling without the communication overhead of traditional data parallelism.
Chapter 7
332

<!-- PDF page 370 -->

SGLang model gateway architecture
The SGLang Model Gateway (formerly called SGLang Router) is the 
idx_89b15393component that
implements request-level routing. It sits in front of multiple SRT instances, directing traffic
based on sophisticated policies while providing enterprise-grade reliability features.
The gateway architecture has two main layers: a control plane and a data plane. The control
plane manages worker lifecycle—discovering workers, tracking their load, monitoring health,
and handling registration/removal. The data plane handles actual request routing across
multiple protocols (HTTP, gRPC) with built-in reliability features like retries, circuit breakers,
and rate limiting.
The control plane includes several components working together. The Worker Manager
discovers worker capabilities and tracks real-time load statistics. The Health Checker
continuously probes workers to verify availability, updating circuit breaker state when workers
fail. The Load Monitor feeds routing policies with live statistics about pending requests, active
sessions, and resource utilization. For Kubernetes deployments, Service Discovery
automatically keeps the worker registry aligned with the pod lifecycle.
The data plane implements multiple router types. The HTTP Router handles standard OpenAI-
compatible endpoints (/v1/chat/completions, /v1/completions, /v1/embeddings, etc.) with
support for streaming and non-streaming modes. The Prefill/Decode Router coordinates
disaggregated workloads, merging metadata from prefill and decode phases. The gRPC Router
provides higher throughput for performance-critical deployments, with native tokenization
and reasoning parser support built in.
For reliability, the gateway implements exponential backoff with jitter for retries, worker-
scoped circuit breakers that automatically fail over when workers become unhealthy, and
token-bucket rate limiting with queuing. Observability comes through Prometheus metrics
(latency, throughput, cache hit rates), OpenTelemetry tracing, and structured logging.
When Router-based architecture excels
Router-based scaling shines 
idx_6abc3b0cin specific scenarios where its strengths align with workload
characteristics. High-QPS interactive workloads—chatbot platforms, enterprise multi-tenant
deployments, systems handling 100K+ concurrent sessions—benefit most from the router's
cache-aware policies that maximize RadixAttention's prefix sharing.
Multi-turn conversations are another sweet spot. Session affinity keeps all turns of a
conversation on the same worker, where KV cache from previous messages is already warm.
When a user sends "What about Python?" as a follow-up, the worker doesn't need to
recompute the system prompt or the previous exchange—it's all cached. Combined with
RadixAttention's prefix sharing across users, this can reduce latency by 2-3x for follow-up
333
Cross-Request Optimization with SGLang

<!-- PDF page 371 -->

requests. But this benefit is conditional: it requires conversational workloads with actual prefix
reuse. Single-shot prompts won't see these gains.
PD disaggregation lets you scale prefill workers (compute-bound) independently from decode
workers (memory-bound). SGLang's router coordinates the two pools and transfers KV cache
between them. When a worker fails, the router routes around it—no need to re-shard model
weights or restart a distributed group.
That said, router-based architecture isn't universally superior. For batch inference, the router
hop adds latency without providing cache locality benefits—you're better off with direct
model parallelism. For very large models (70B+) that require extensive TP/PP across many
GPUs, the router adds little value since you're constrained by model parallelism anyway. And
for throughput-only workloads where latency doesn't matter, vLLM's continuous batching
may achieve higher efficiency without the routing overhead.
Prefill/Decode disaggregation
One of SGLang's 
idx_09ba8a7cmost powerful distributed patterns is prefill/decode (PD) disaggregation.
The idx_f3f6c24bsame split appears across modern serving stacks—DistServe and Mooncake documented
the design early; vLLM and NVIDIA Dynamo ship similar modes—but the motivation is
universal. Recall from Chapter 6 that prefill processes the entire prompt in parallel (compute-
bound), while decode generates tokens one at a time (memory-bound). These phases have
fundamentally different resource requirements.
Figure 7.8: Prefill vs. decode resource utilization
Figure 7.8 illustrates why disaggregation makes sense. Prefill processes many tokens in parallel,
achieving high compute utilization (85%) but moderate memory bandwidth usage (40%).
Decode generates one token at a time, resulting in low compute utilization (25%) but high
memory bandwidth usage (90%) as it repeatedly loads KV cache. These opposite resource
Chapter 7
334

<!-- PDF page 372 -->

profiles mean that mixing the phases on the same hardware leads to suboptimal utilization—
either compute or memory bandwidth is underutilized at any given time.
In a unified system, prefill and decode compete for the same resources. A long prefill can block
decode workers, causing latency spikes for users waiting for tokens. In data-parallel setups,
one worker might be doing prefill while another handles decode, leading to inconsistent
latency.
PD disaggregation solves this by separating the workloads entirely. Dedicated prefill workers
handle initial prompt processing, optimized for compute throughput. Dedicated decode
workers handle token generation, optimized for low latency. The router directs new requests to
prefill workers, then transfers the KV cache to decode workers for generation.
This is 
idx_d9212a0cfundamentally different from vLLM's pipeline parallelism (PP), which
idx_72ff360d splits model
layers across stages. PP requires strict synchronization between stages—each stage must wait
for the previous one. PD disaggregation separates workload types rather than model layers,
allowing independent scaling without synchronization overhead.
PD disaggregation architecture
The data flow in PD 
idx_b5677894disaggregation involves both a control plane and a data plane, with the
router orchestrating both.
Figure 7.9: PD disaggregation architecture
Figure 7.9 shows the complete flow. A single router handles both ingress and egress. In Phase 1,
requests arrive and the router dispatches them to a prefill worker (compute-bound). The
router also selects which decode worker will handle generation—this is the control plane
(dashed arrow). In Phase 2, the prefill worker transfers KV cache blocks directly to the selected
decode worker via RDMA or Mooncake—this is the data plane, a worker-to-worker transfer
335
Cross-Request Optimization with SGLang

<!-- PDF page 373 -->

that bypasses the router. The decode worker (memory-bound) then generates tokens and
streams them back through the router to the client. Note that raw prompts never go to decode
workers; they only receive KV cache blocks from prefill workers.
The benefits are substantial. You can scale prefill and decode workers independently—add
more prefill workers when prompt processing becomes a bottleneck, add more decode workers
when generation latency matters. Different hardware can be used for different workloads:
high-compute GPUs for prefill, memory-optimized GPUs for decode. Fault isolation improves
because failure in prefill workers doesn't affect ongoing decode operations.
Transfer engines
The critical challenge in
idx_841a7478 PD disaggregation is transferring KV cache from prefill workers to
decode workers. For long contexts, this cache can be gigabytes of data, so efficient transfer is
essential for maintaining low latency.
SGLang supports multiple transfer engines optimized for different 
idx_090f6ee1network fabrics. Mooncake
uses RDMA (Remote Direct Memory Access) for direct memory-to-memory transfers without
CPU involvement, achieving the lowest latency on InfiniBand networks. NIXL providesidx_7f113c09 a UCX-
based interface that works across different network fabrics (InfiniBand, Ethernet), offering
flexibility at the cost of some performance. ASCEND is specialized 
idx_02bafd8bfor Huawei Ascend NPU
deployments.
PD disaggregation setup
Setting up PD idx_a989521d disaggregation requires starting prefill workers, decode workers, and a router
configured to coordinate them. Here's a complete example using the Mooncake transfer
engine.
First, install the transfer engine:
uv pip install mooncake-transfer-engine
Start a prefill worker. The ‑‑disaggregation‑mode prefill flag configures the worker for
prefill-only operation, and ‑‑disaggregation‑ib‑device specifies the InfiniBand device for
RDMA transfers:
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode prefill \
    --port 30000 \
    --disaggregation-ib-device mlx5_roce0
Chapter 7
336

<!-- PDF page 374 -->

Start a decode worker on a different GPU:
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode decode \
    --port 30001 \
    --base-gpu-id 1 \
    --disaggregation-ib-device mlx5_roce0
Finally, start the router with PD disaggregation enabled:
python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://127.0.0.1:30000 \
    --decode http://127.0.0.1:30001 \
    --host 0.0.0.0 \
    --port 30000
For NIXL backend (which works across different network fabrics), replace 
‑‑disaggregation‑ib‑device mlx5_roce0 with ‑‑disaggregation‑transfer‑backend nixl.
Distributed inference architecture and parallelism
strategies
SGLang's core innovations (RadixAttention, zero-overhead scheduler) work at the execution
engine level. For scaling, SGLang supports both traditional parallelism strategies (TP/PP/EP)
and router-based request distribution. Understanding when to use each approach—and how
they can combine—is crucial for building scalable inference systems.
SGLang supports four parallelism 
idx_4f72bb65dimensions, which can be combined as needed. Tensor
Parallelism (TP) splits model 
idx_64a28175weights across GPUs within a node, using all-reduce for
synchronization. Pipeline Parallelism (PP) splits model layers across GPUs or nodes, using
point-to-point communication
idx_c3722395 between stages. Data Parallelism (DP) replicates
idx_5a749566 the model
across workers, each processing different requests independently. Expert Parallelism (EP)
distributes
idx_feddcff1 MoE experts across devices, using all-to-all communication for token routing.
These dimensions multiply: with TP=8, PP=2, DP=4, and EP=2, you'd use 8 × 2 × 4 × 2 = 128
GPUs. But the key insight is that SGLang's router-based architecture provides an alternative to
traditional DP—instead of replicating models with synchronized training-style data
parallelism, you can run independent workers behind a router with no synchronization
overhead.
337
Cross-Request Optimization with SGLang

<!-- PDF page 375 -->

Tensor Parallelism: weight sharding
When a model is too large for a
idx_f29b937c single GPU, tensor parallelism (TP) splits model weights across
multiple GPUs. SGLang's 
idx_72f0ffc8TP implementation uses the same Megatron-style algorithm as vLLM
—column-parallel and row-parallel linear layers with all-reduce communication—but is
tailored to work with SGLang's scheduler and RadixAttention.
The core idea is straightforward: each layer's weights are partitioned across TP ranks, each GPU
stores 1/TP of the weights, and all-reduce operations after each layer combine partial results.
For attention layers, the QKV projections are split column-wise across ranks. For MLP layers,
the up projection uses column parallelism and the down projection uses row parallelism.
The communication overhead is significant: all-reduce operations happen after every attention
and MLP layer. This makes TP highly sensitive to network topology—it works best when all
GPUs in a TP group are connected via NVLink within a single node. Cross-node TP is possible
but requires high-bandwidth interconnects like InfiniBand.
Here's how to configure TP for a single node with 8 GPUs:
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 8
For multi-node TP (when the model is too large for a single node), you need to specify the
distributed initialization address and node ranks:
# Node 0
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
# Node 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 1
Chapter 7
338

<!-- PDF page 376 -->

Pipeline Parallelism: layer sharding
Pipeline parallelism (PP) splits
idx_17124f06 model depth across GPUs or nodes. Unlike TP which splits each
layer horizontally, PP 
idx_42de663bassigns contiguous layers to different stages. Stage 0 might handle layers
0-7, Stage 1 handles layers 8-15, and so on.
The communication pattern is simpler than TP: point-to-point transfers between adjacent
stages, rather than all-reduce across all ranks. This makes PP more suitable for cross-node
deployment where bandwidth is limited.
The challenge with PP is pipeline bubbles—idle time at the start and end of processing when
the pipeline isn't full. During startup, later stages wait for earlier stages to produce output.
During drain, earlier stages finish before later stages. Various techniques (micro-batching,
virtual pipeline parallelism) help minimize these bubbles, but they can't be eliminated
entirely.
PP is typically combined with TP: use TP within nodes (where NVLink provides high
bandwidth) and PP across nodes (where lower-bandwidth interconnects are acceptable):
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 8 \
    --pp 4 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
Data Parallelism: Request-level replication
Data parallelism (DP) replicates the 
idx_6ab46758model across multiple workers, with each worker
processing different requests. Unlikeidx_4b380aca TP and PP, there's no communication between workers
during inference—each operates independently.
This is where SGLang's router-based architecture shines. Traditional DP (as used in training)
requires gradient synchronization, but for inference, workers are truly independent. SGLang's
router provides intelligent request distribution without any synchronization overhead.
The trade-offs between DP and TP are clear:
339
Cross-Request Optimization with SGLang

<!-- PDF page 377 -->

Aspect
Data Parallelism
Tensor Parallelism
Memory
Full model per worker
1/TP model per worker
Communication
None (inference)
All-reduce per layer
Latency
Lower (no sync)
Higher (sync overhead)
Throughput
Higher for small batches
Higher for large batches
Scalability
Limited by model size
Scales to very large models
For models that fit on a single GPU, DP with router-based distribution is almost always better
than TP. You get lower latency (no synchronization), better fault tolerance (workers are
independent), and features like session affinity that TP can't provide.
Here's idx_e4397adc the simplest
idx_84f7170a DP setup with a router:
# Worker 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# Worker 2
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30001
# Router
python -m sglang_router.launch_router \
    --worker-urls http://worker1:30000 http://worker2:30001 \
    --policy cache_aware
Chapter 7
340

<!-- PDF page 378 -->

Hybrid Parallelism: combining strategies
Real-world deployments often 
idx_2f579a30combine multiple parallelism strategies. The most common
pattern is TP within 
idx_1ee045e0nodes (leveraging NVLink) combined with either PP across nodes or
router-based DP.
For large models that require multiple nodes, TP+PP is typical. With 32 GPUs across 4 nodes,
you might use TP=8 (within each node) and PP=4 (across nodes). Each pipeline stage has an 8-
GPU TP group, and stages communicate via point-to-point transfers.
For high-throughput deployments with models that fit on smaller GPU groups, TP+DP (via
router) is often better. With 16 GPUs, you might run 4 independent workers, each using TP=4.
The router distributes requests across workers with no synchronization overhead.
For MoE models, expert parallelism (EP) adds another dimension. A large MoE deployment
might use TP=4 within nodes, PP=2 across node pairs, and EP=16 to distribute experts. The
communication patterns become complex—all-reduce for TP, point-to-point for PP, all-to-all
for EP—but the parallelism dimensions are orthogonal and can be configured independently.
Communication patterns
Each parallelism strategy has a characteristic communication pattern. Understanding these
patterns helps you choose the right strategy and optimize performance.
Tensor Parallelism uses
idx_0943197a all-reduce after each layer. Every GPU sends its partial result to every
other GPU, and they all compute the sum. The communication volume is O(hidden_size ×
batch_size) per layer, and it happens frequently—after every attention and MLP layer. This
makes TP highly sensitive to interconnect bandwidth.
Pipeline Parallelism uses
idx_a60cbc49 point-to-point communication between adjacent stages. Only
neighboring stages communicate, and they only send activations (not gradients, since this is
inference). The communication volume is similar to TP, but the frequency is lower—once per
micro-batch rather than per layer.
Expert Parallelism uses 
idx_e0cf4d2dall-to-all communication for token routing. Each GPU sends tokens
destined for remote experts and receives tokens destined for local experts. The communication
pattern is more complex than TP or PP because the routing is data-dependent—different
tokens go to different experts.
Router-based DP has no
idx_12a19439 communication during inference. Each worker operates
independently, and the router handles request distribution. This is why router-based
architecture achieves lower latency for appropriate workloads.
To optimize communication, SGLang supports overlapping communication with computation
(enable with ‑‑tp‑comm‑overlap), topology-aware placement (keeping TP groups within
341
Cross-Request Optimization with SGLang

<!-- PDF page 379 -->

NVLink domains), and multiple communication backends (NCCL for general use, DeepEP for
MoE, Mooncake for RDMA).
Multi-node SGLang deployment
SGLang supports two
idx_9ca7283c fundamentally different approaches to multi-node deployment. For
large models that don't fit on a single node, you use tensor parallelism (TP) and/or pipeline
parallelism (PP) across nodes—similar to vLLM. For smaller models, you use a router-based
architecture with replicated workers on each node—SGLang's distinctive approach.
The choice depends on your model size and workload characteristics. Router-based
deployment avoids communication overhead and enables features like session affinity, but
requires each node to hold a complete model. TP/PP deployment enables serving models too
large for a single node, but adds synchronization overhead.
Multi-node with Tensor Parallelism
For models requiringidx_65e7c4b4 TP across nodes, you need to configure distributed initialization. The 
‑‑dist‑init‑addr parameter specifies the master node's address for NCCL initialization. Each
node needs a unique ‑‑node‑rank (0 for master; 1, 2, ... for workers), and ‑‑nnodes specifies the
total node count.
Here's an example deploying a model across 2 nodes with TP=16 (8 GPUs per node):
# Node 0 (master node)
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 0
# Node 1 (worker node)
python3 -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --tp 16 \
    --dist-init-addr 172.16.4.52:20000 \
    --nnodes 2 \
    --node-rank 1
Replace 172.16.4.52:20000 with your master node's IP address and an available port. Both
nodes must be able to reach this address for NCCL initialization.
Chapter 7
342

<!-- PDF page 380 -->

Router-based multi-node deployment
For models that fit on a 
idx_d29b7266single node (or small TP group), router-based deployment is usually
better. Each node runs an independent worker with a complete model, and the router
distributes requests across them.
Figure 7.10: Router-based multi-node deployment
Figure 7.10 shows the router-based architecture. The cache-aware router distributes requests
across worker nodes, each holding a complete model. Workers process requests independently
with no inter-worker synchronization—this is the key advantage over model parallelism,
where workers must coordinate on every layer.
The setup is straightforward. Launch a worker on each node:
# Node 1
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# Node 2
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
# Node 3
python -m sglang.launch_server \
343
Cross-Request Optimization with SGLang

<!-- PDF page 381 -->

--model-path Qwen/Qwen2.5-0.5B-Instruct \
    --port 30000
Then configure the router to distribute requests across workers:
python -m sglang_router.launch_router \
    --worker-urls \
        http://node1:30000 \
        http://node2:30000 \
        http://node3:30000 \
    --policy cache_aware \
    --port 8080
The cache_aware policy
idx_5c32c75b routes requests based on prefix matching, maximizing RadixAttention
cache hits. For session-based workloads, requests with the same session_id are routed to the
same worker, maintaining KV cache locality across conversation turns.
Router policies and load balancing
The router's policy 
idx_6b9a20ad etermines how requests are distributed across workers. SGLang provides
several policies 
idx_db09f51foptimized for different scenarios.
The cache-aware policy is 
idx_0630f8fcrecommended for most workloads. It maintains an approximate
radix tree for each worker, tracking which prefixes are likely cached. When a request arrives,
the router finds the worker with the best prefix match. If the match exceeds a threshold, the
request goes to that worker (cache hit). Otherwise, it falls back to load balancing. This policy
maximizes RadixAttention benefits while preventing any single worker from becoming
overloaded.
python -m sglang_router.launch_router \
    --worker-urls http://node1:30000 http://node2:30000 \
    --policy cache_aware \
    --cache-threshold 0.5 \
    --balance-abs-threshold 10 \
    --balance-rel-threshold 1.5
The round-robin policy distributes requests evenly across workers without considering cache
state. It's simple and predictable, useful 
idx_3b315dd3when requests don't share prefixes or when you want
uniform load distribution.
Chapter 7
344

<!-- PDF page 382 -->

The shortest-queue policy routes to 
idx_fa000879the worker with the fewest pending requests. This adapts
to variable request lengths—workers processing long requests naturally receive fewer new
requests.
The power-of-two-choices policy samples 
idx_6230c305two random workers and picks the less loaded
one. This provides good load distribution with lower overhead than checking all workers, a
classic technique from load balancing literature.
Session affinity and cache locality
Session affinity
idx_3ea26c70 is one of SGLang's most powerful features for conversational workloads. The 
idx_4342551aidea is simple: requests from the same conversation should go to the same worker, where the
KV cache from previous turns is already warm.
When a request arrives with a session_id, the router checks if there's an existing mapping for
that session. If so, and the mapped worker is healthy, the request goes to that worker. If not,
the router selects a worker using its policy and creates a new mapping.
The latency benefits are dramatic. The first message in a conversation requires full prefill—
computing KV cache for the entire prompt. But follow-up messages can reuse the cached KV
from previous turns, skipping most of the prefill computation. In practice, this means 2-3x
lower latency for follow-up requests in a conversation.
This is something vLLM's model parallelism can't easily provide. In a TP/PP deployment,
there's no natural "worker" to route to—the model is distributed across all GPUs. Session state
would need to be explicitly managed and potentially transferred between requests. SGLang's
router-based architecture makes session affinity a natural consequence of the design.
Fault tolerance
Router-based architecture 
idx_fc671d86provides natural fault tolerance. The router continuously monitors
worker health through periodic probes to each worker's /health endpoint. When a worker
fails or becomes unresponsive, the router automatically removes it from the active pool and
redistributes traffic to healthy workers.
Circuit breakers prevent cascading failures. If a worker fails repeatedly (typically 5 consecutive
failures), the router "opens" the circuit and stops sending requests to that worker for a timeout
period. After the timeout, it sends a single probe request—if successful, the worker rejoins the
pool; if not, the circuit stays open.
Session migration handles the case where a worker holding active sessions fails. The router
remaps affected sessions to healthy workers. The trade-off is that the KV cache must be
recomputed on the new worker, so the first request after migration incurs full prefill latency.
But subsequent requests benefit from the warm cache on the new worker.
345
Cross-Request Optimization with SGLang

<!-- PDF page 383 -->

This fault tolerance comes naturally from the architecture. In contrast, TP/PP deployments
require all ranks to be available—a single GPU failure can bring down the entire serving group.
Expert for MoE models
We covered the fundamentals of 
idx_48a67539MoE architecture and expert parallelism in Chapters 5 and 6
—how tokens are routed to experts, how experts are distributed across GPUs, and the all-to-all
communication pattern this requires. Here we focus on SGLang's specific optimizations for
MoE inference.
The challenge with MoE inference is that all-to-all communication can dominate runtime,
especially at large batch sizes. SGLang addresses this through specialized backends and
communication overlap techniques.
For all-to-all communication, SGLang offers multiple backends. DeepEP is optimized for cross-
node MoE deployments and is the recommended choice for multi-node setups. Mooncake
extends DeepEP with RDMA support for even lower latency on InfiniBand networks. For hybrid
EP+TP configurations where you want all-reduce instead of all-to-all, the "none" backend
provides that option.
For the actual expert computation (the matrix multiplications inside each expert), SGLang
provides DeepGEMM (optimized specifically for MoE patterns), Triton (flexible and portable),
and CUTLASS (NVIDIA's high-performance GEMM library). The "auto" setting selects the best
option based on your hardware.
A basic MoE deployment looks like this:
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --ep 8 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm
For larger models like Qwen3-235B, you'll combine EP with other parallelism dimensions:
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-235B-A22B \
    --tp 4 --ep 16 --pp 2 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm \
    --enable-dp-attention
Chapter 7
346

<!-- PDF page 384 -->

The ‑‑enable‑dp‑attention flag is particularly important for models with few KV heads (like
those using MLA). It avoids duplicating KV cache across TP ranks, which would otherwise
waste memory.
SGLang's most distinctive 
idx_6d9cd8d5MoE optimization is communication overlap. Two-Batch Overlap
(TBO) splits the batch into micro-batches and pipelines them: while one micro-batch performs
all-to-all communication, another runs attention computation. This can nearly double
throughput by hiding communication latency behind computation. Single-Batch Overlap
(SBO) achieves similar benefits within a single batch using multiple CUDA streams. Enable
these with ‑‑enable‑two‑batch‑overlap or ‑‑enable‑single‑batch‑overlap.
For best results, keep EP groups within NVLink domains when possible—all-to-all is
bandwidth-intensive, and NVLink's 600+ GB/s far exceeds cross-node interconnects.
Speculative Decoding
Speculative decodingidx_d1fd59bb is an optimization technique that can significantly accelerate inference.
The idx_1da287be core idea is to use a smaller, faster "draft" model to predict multiple tokens, then verify
them in parallel with the larger "target" model.
Traditional decoding generates one token at a time, with each step requiring a full forward
pass through the model. This is memory-bound—the GPU spends most of its time loading
model weights rather than computing. Speculative decoding changes this by batching multiple
verification steps together.
Here's how it works. The draft model (typically 2-4x smaller than the target) generates N draft
tokens quickly. Then the target model verifies all N tokens in a single forward pass. If all draft
tokens match what the target would have generated, you get N tokens for the cost of one
forward pass—an N-fold speedup. If some tokens don't match, the target model's output is
used from the first mismatch point, and the rejected tokens' KV cache is evicted.
In practice, acceptance rates vary based on how well the draft model approximates the target.
For well-matched model pairs (same family, same training data), acceptance rates of 70-90%
are common, yielding 2-4x speedups.
SGLang supports speculative decoding with configurable draft models:
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-7B-Instruct \
    --speculative-draft-model-path Qwen/Qwen2.5-0.5B-Instruct \
    --speculative-num-draft-tokens 4
347
Cross-Request Optimization with SGLang

<!-- PDF page 385 -->

The draft and target models should share the same tokenizer and vocabulary. Using models
from the same family (like Qwen2.5-0.5B as draft for Qwen2.5-7B) typically gives the best
results.
Speculative decoding compounds well with RadixAttention. RadixAttention reduces prefill
time by reusing cached KV for shared prefixes, improving time-to-first-token (TTFT).
Speculative decoding then accelerates the decode phase by generating multiple tokens per
forward pass. Together, they can dramatically reduce end-to-end latency for conversational
workloads: RadixAttention handles the prefix, speculative decoding handles the generation.
Data-Parallel attention
Data Parallel Attention (DP Attention) is SGLang's
idx_ae7783ee optimization for models with few KV 
idx_a67d4feaheads,
like those using Multi-Head Latent Attention (MLA). The problem it solves is subtle but
important.
In traditional tensor parallelism, QKV projections are split across GPUs. But when the number
of KV heads is less than the TP size, the KV heads must be replicated across GPUs. For a model
with 1 KV head and TP=8, each of the 8 GPUs stores a complete copy of the KV cache—8x
memory waste.
DP Attention takes a different approach. Instead of splitting the attention computation with
TP, it uses data parallelism: each GPU processes different requests independently, with no KV
cache duplication. Before the MLP layer, an all-gather combines the attention outputs from all
GPUs. The MLP then runs with tensor parallelism (since MLP doesn't have the KV cache
problem), and the outputs are sliced back to each GPU.
The result is up to 1.9x higher decoding throughput for models with few KV heads, because
memory isn't wasted on duplicated KV cache. Enable it with:
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --enable-dp-attention \
    --dp-size 8 \
    --tp-size 8
DP Attention is most beneficial for large batch sizes where memory efficiency matters. For low-
latency, small-batch scenarios, the all-gather overhead may outweigh the benefits.
Production deployment patterns
The right idx_b01d9b5adeployment pattern depends primarily on model size. For models under 10B
parameters that fit on a single GPU, router-based data parallelism is almost always the best
Chapter 7
348

<!-- PDF page 386 -->

choice—each node runs a complete model, and the router distributes requests with cache-
aware routing and session affinity. This configuration typically achieves 50-100 ms TTFT,
1000+ QPS, and 60-80% cache hit rates for conversational workloads.
For models between 10B and 100B parameters requiring 2-8 GPUs, use tensor parallelism
within each node and router-based distribution across nodes. Each node runs a TP group, and
the router treats each TP group as a single worker. For models over 100B parameters, you'll
need TP+PP across nodes, similar to vLLM's approach—the model is too large for router-based
replication.
MoE models combine expert parallelism with tensor parallelism. Enable DP Attention if the
model has few KV heads, and use TBO/SBO for communication overlap. When prefill and
decode have very different characteristics (long prompts with short generations, or vice versa),
PD disaggregation lets you scale each phase independently.
A few practical optimizations apply across deployment patterns. For communication, keep
tensor parallelism within NVLink domains and configure NCCL appropriately for your network
(NCCL_IB_DISABLE=0, NCCL_IB_GID_INDEX=3, NCCL_SOCKET_IFNAME=ib0). For memory
efficiency, enable chunked prefill (‑‑enable‑chunked‑prefill with 
‑‑max‑num‑batched‑tokens) for long-context workloads—this breaks long prompts into
smaller chunks that interleave with decode operations, avoiding memory spikes, and pipeline
bubbles (see Section Chunked prefill for smoother pipelines in Chapter 6). Quantization with FP8
or INT4/AWQ reduces memory footprint and can improve throughput. For latency-sensitive
workloads, use cache-aware routing and speculative decoding; for throughput-sensitive
workloads, scale data parallelism, and enable all overlap options (‑‑tp‑comm‑overlap, 
‑‑enable‑two‑batch‑overlap).
Hands-on examples
With the architectural concepts and optimization strategies in place, let's walk through
complete deployment configurations for common scenarios.
Basic multi-node deployment
The simplest SGLang deployment runs 
idx_02c8c723workers on multiple nodes with a router for load
balancing. This pattern implements the router-based data parallelism architecture described
in the Router-based distributed architecture section, where each worker holds a complete model
and processes requests independently.
# Start workers on each node
for i in {1..4}; do
    ssh node$i "python -m sglang.launch_server \
349
Cross-Request Optimization with SGLang

<!-- PDF page 387 -->

--model Qwen/Qwen2.5-0.5B-Instruct \
        --port 30000"
done
# Start router
python -m sglang_router.launch_router \
    --worker-urls http://node1:30000 http://node2:30000 http://node3:30000 http://
node4:30000 \
    --policy cache_aware \
    --port 8080
The ‑‑policy cache_aware flag enables the router's intelligent request distribution based on
prefix cache locality. When a request arrives, the router examines its prefix and routes it to the
worker most likely to have relevant KV cache entries—this is how RadixAttention's cross-
request optimization extends to distributed deployments. Without this flag, the router falls
back to round-robin distribution, which still provides load balancing but loses the cache
locality benefits.
For production deployments, you'll want to add health checks (‑‑health‑check‑interval),
connection timeouts, and potentially TLS termination at the router level. The router exposes
Prometheus metrics at /metrics for monitoring request latency, cache hit rates, and per-
worker load distribution.
PD disaggregation with Mooncake
For workloads with 
idx_3f5fbe8edistinct prefill and decode characteristics—such as long prompts with
short generations, or RAG applications where context is large but responses are brief—PD
idx_3da4b0df
disaggregation separates these phases onto specialized workers. This architecture, detailed in
the Prefill/Decode Disaggregation section, allows independent scaling of compute-bound
prefill and memory-bound decode resources.
# Install transfer engine
uv pip install mooncake-transfer-engine
# Prefill worker (compute-optimized)
python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode prefill \
    --port 30000 \
    --disaggregation-ib-device mlx5_roce0
# Decode worker (memory-optimized)
Chapter 7
350

<!-- PDF page 388 -->

python -m sglang.launch_server \
    --model-path Qwen/Qwen2.5-0.5B-Instruct \
    --disaggregation-mode decode \
    --port 30001 \
    --base-gpu-id 1 \
    --disaggregation-ib-device mlx5_roce0
# Router with PD-aware scheduling
python -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://127.0.0.1:30000 \
    --decode http://127.0.0.1:30001 \
    --port 8080
The ‑‑disaggregation‑ib‑device mlx5_roce0 flag specifies the RDMA device for KV cache
transfer between prefill and decode workers. This is critical for performance—without RDMA,
KV cache blocks must traverse the network stack, adding significant latency. The idx_be31dc06Mooncake
transfer 
idx_bcc66c97engine handles the zero-copy data movement, as described in the Transfer Engines
section.
In production, you'd typically run multiple prefill and decode workers, with the ratio
determined by your workload's prefill-to-decode compute ratio. For long-context workloads
(prefill-heavy), you might use a 2:1 or 3:1 prefill-to-decode ratio; for chatbot workloads
(decode-heavy), a 1:2 ratio may be more appropriate.
Testing session affinity
Session affinity routes 
idx_20897f5bconsecutive requests from the same conversation to the same worker,
maximizing KV cache reuse. This example demonstrates how to use session IDs and measure
the resulting speedup—the mechanism is described in the Session Affinity and Cache Locality
section.
import requests
router_url = "http://router:8080/v1/chat/completions"
session_id = "test-session-123"
model = "Qwen/Qwen2.5-0.5B-Instruct"
# First request creates session and computes KV cache
response1 = requests.post(router_url, json={
"model": model,
"messages": [{"role": "user", "content": "Hello!"}],
351
Cross-Request Optimization with SGLang

<!-- PDF page 389 -->

"session_id": session_id
})
print(f"First request: {response1.elapsed.total_seconds()}s")
# Second request reuses KV cache from first request
response2 = requests.post(router_url, json={
"model": model,
"messages": [{"role": "user", "content": "What did I say?"}],
"session_id": session_id
})
print(f"Second request: {response2.elapsed.total_seconds()}s")
print(f"Speedup: {response1.elapsed / response2.elapsed:.2f}x")
The speedup you observe depends on the overlap between requests. If the second request's
prefix matches the first request's full context (system prompt + conversation history),
RadixAttention can skip prefill entirely for the shared portion. In multi-turn conversations
with long system prompts, this can reduce TTFT by 50-90%. The router's
idx_ab9e9c52 session affinity
ensures these requests land on the same worker where the KV cache resides.
For applications without natural session boundaries (e.g., batch processing), you can still
benefit from prefix sharing by sorting requests to group those with common prefixes together,
then using the cache-aware routing policy.
MoE model with EP+TP
MoE (Mixture of Experts) models 
idx_a9f0e960require expert parallelism to distribute experts across GPUs,
combined with tensor parallelism for the dense layers. This configuration, detailed in the
Expert Parallelism for MoE Models section, demonstrates SGLang's support for hybrid
parallelism strategies.
python -m sglang.launch_server \
    --model-path microsoft/Phi-tiny-MoE-instruct \
    --tp 8 --ep 16 \
    --moe-a2a-backend deepep \
    --moe-runner-backend deep_gemm \
    --enable-dp-attention \
    --enable-two-batch-overlap
The flags break down as follows: ‑‑tp 8 shards dense layers across 8 GPUs using tensor
parallelism; ‑‑ep 16 distributes experts across 16 GPUs (with 2 GPUs per expert group in this
case). The ‑‑moe‑a2a‑backend deepep flag selects the DeepEP backend for all-to-all
Chapter 7
352

<!-- PDF page 390 -->

communication during expert routing—this is optimized for MoE's sparse activation patterns.
The ‑‑moe‑runner‑backend deep_gemm flag uses fused GEMM kernels for expert computation.
Two additional optimizations are enabled: ‑‑enable‑dp‑attention activates Data Parallel
Attention (described in the Data Parallel Attention section), which is beneficial for models with
few KV heads, like those using MLA or GQA. The ‑‑enable‑two‑batch‑overlap flag enables
Two-Batch Overlap (TBO), which hides all-to-all communication latency by overlapping it
with computation from adjacent batches.
Summary
Throughout this chapter, we've explored SGLang's distinctive approach to LLM inference. The
key insight is that SGLang doesn't reject model parallelism—it supports TP, PP, and EP just like
vLLM. What sets SGLang apart is its elevation of cross-request optimization to a first-class
concern. While vLLM focuses primarily on intra-request efficiency (how fast can we process
one request?), SGLang additionally asks: how can multiple requests share work and benefit
from each other?
The answer to that question led to SGLang's core technical innovations. RadixAttention
organizes KV cache as a radix tree, allowing requests with common prefixes to share cached
computations. When many users send requests with the same system prompt, that prompt's
KV cache is computed once and reused—potentially saving up to 90% of prefill computation
for workloads with long shared prefixes. For workloads without prefix sharing, this benefit
diminishes, which is why understanding your workload characteristics matters when choosing
between systems.
The zero-overhead scheduler addresses a different bottleneck: the traditional serial pattern
where GPUs sit idle while CPUs schedule the next batch. By overlapping CPU scheduling with
GPU computation—preparing batch N+1 while the GPU processes batch N—SGLang keeps the
GPU continuously busy. This is a kernel-level optimization that works regardless of how you
deploy the system.
XGrammar tackles structured output generation, a common requirement for applications that
need JSON, SQL, or other formatted outputs. Rather than validating each token at runtime—
prohibitively expensive with 128K-token vocabularies—it precompiles valid token sets into
finite state machines. The result is guaranteed-valid structured output with minimal overhead.
Built on this execution engine, SGLang introduces router-based architecture as a scaling
primitive. The router distributes requests across independent workers, each holding a
complete model (or small TP group). This eliminates inter-request synchronization—workers
don't coordinate with each other, only with the router. Combined with session affinity (routing
conversation turns to the same worker) and cache-aware load balancing, this architecture
353
Cross-Request Optimization with SGLang

<!-- PDF page 391 -->

excels for high-QPS interactive workloads where many concurrent sessions share common
patterns.
PD disaggregation takes this further by separating prefill (compute-bound) from decode
(memory-bound) into specialized workers. The router dispatches new requests to prefill
workers, which transfer KV cache blocks directly to decode workers via RDMA. Each worker
type can be scaled independently and tuned for its specific resource profile.
When should you choose SGLang over vLLM? The decision isn't about which system is
"better"—it's about which optimization focus matches your workload. SGLang shines when
cross-request optimization matters: chatbot platforms with shared system prompts, multi-
turn conversations where session affinity preserves KV cache, high-QPS deployments where
router-based scaling avoids model parallelism overhead, and applications requiring structured
output. vLLM excels when you're serving very large models that require extensive TP/PP across
many GPUs, when batch throughput matters more than latency, or when single-shot prompts
without prefix reuse dominate your traffic.
It's worth noting that vLLM also supports prefix caching and session pinning—the systems
aren't mutually exclusive in their capabilities. They represent different design tradeoffs,
different answers to the question of what to optimize. Many production deployments use both:
vLLM for batch processing and large model serving, SGLang for interactive APIs where
RadixAttention and session affinity provide latency benefits. A routing layer directs traffic to
the appropriate backend based on workload characteristics.
We've now covered both sides of distributed AI: training systems (DDP, FSDP, DeepSpeed,
Megatron) that optimize for throughput and memory efficiency during model development,
and inference systems (vLLM, SGLang) that optimize for latency and throughput when serving
trained models. The next chapter provides a hands-on guide to running these workloads on
HPC clusters using Slurm, the job scheduler that powers most research clusters and cloud GPU
providers.
Code summary
sglang.Engine: High-level offline inference API
sglang.srt.server.LaunchEngine: Launch SGLang inference engine
sglang.srt.hf_transformers_utils: HuggingFace transformers integration
sglang.srt.engine: SGLang engine for request processing
sglang.srt.server: SGLang server for distributed serving
sglang.srt.model_config: Model configuration for SGLang
sglang.srt.tokenizer: Tokenizer utilities for SGLang
• 
• 
• 
• 
• 
• 
• 
Chapter 7
354

<!-- PDF page 392 -->

sglang.srt.router: Request router for distributed SGLang
sglang.srt.sampling_params: Sampling parameters for SGLang generation
sglang.srt.server_runner: Server runner for SGLang deployment
Useful links
SGLang and RadixAttention
SGLang: Efficient Execution of Structured Language Model Programs (2023): https://
arxiv.org/abs/2312.07104
SGLang v0.4: Faster, Longer, and Scalable LLM Serving (2025): https://arxiv.org/
abs/2506.21901
SGLang Documentation: https://docs.sglang.io/
SGLang GitHub: https://github.com/sgl-project/sglang
Distributed Inference
SGLang Model Gateway (Router): https://docs.sglang.io/advanced_features/
router.html
PD Disaggregation: https://docs.sglang.io/advanced_features/
pd_disaggregation.html
Expert Parallelism: https://docs.sglang.io/advanced_features/
expert_parallelism.html
Multi-Node Deployment: https://docs.sglang.io/references/
multi_node_deployment/multi_node.html
Structured Output and Constrained Decoding
XGrammar: Flexible and Efficient Structured Generation Engine for Large Language
Models (2024): https://arxiv.org/abs/2411.15100
Constrained Decoding in SGLang: https://github.com/zhaochenyang20/Awesome-
ML-SYS-Tutorial/tree/main/sglang/constraint-decoding
Understanding Constraint Decoding: https://www.aidancooper.co.uk/
constrained-decoding/
Tutorials and Walkthroughs
SGLang Code Walk Through: https://github.com/zhaochenyang20/Awesome-ML-
SYS-Tutorial/blob/main/sglang/code-walk-through/readme.md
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
355
Cross-Request Optimization with SGLang

<!-- PDF page 393 -->

SGLang Scheduler Evolution: https://github.com/zhaochenyang20/Awesome-ML-
SYS-Tutorial/blob/main/sglang/scheduler-evolution/
SGLang%20Scheduler%20Evolution.md
Why SGLang is a Game-Changer for LLM Workflows (Hugging Face, 2025): https://
huggingface.co/blog/paresh2806/sglang-efficient-llm-workflows
Use Cases Favoring vLLM vs SGLang (2025): https://kanerika.com/blogs/sglang-
vs-vllm/
Reference
SGLang: Efficient Execution of Structured Language Model Programs. https://
arxiv.org/abs/2312.07104
Exercises
Implement RadixAttention cache
Implement a simplified RadixAttention cache to understand SGLang's prefix caching
mechanism.
Requirements:
Class signature: 
class RadixCache:
def __init__(self, max_size: int):
"""Initialize radix tree cache."""
pass
def insert(self, token_ids: list[int], kv_cache: torch.Tensor) -> int:
"""Insert KV cache for token sequence. Return cache ID."""
pass
def lookup(self, token_ids: list[int]) -> tuple[int, torch.Tensor | 
None]:
"""Find longest matching prefix. Return (match_length, 
kv_cache)."""
pass
def evict(self, num_entries: int):
• 
• 
• 
1. 
• 
Chapter 7
356

<!-- PDF page 394 -->

"""Evict least recently used entries."""
pass
Use a trie (prefix tree) structure
Store KV cache at each node
Implement LRU eviction policy
Track cache hit rate
Test your implementation:
import torch
cache = RadixCache(max_size=1000)
# Insert some sequences
seq1 = [1, 2, 3, 4, 5]
seq2 = [1, 2, 3, 6, 7]
seq3 = [1, 2, 8, 9]
kv1 = torch.randn(5, 32, 128)  # 5 tokens, 32 heads, 128 dim
kv2 = torch.randn(5, 32, 128)
kv3 = torch.randn(4, 32, 128)
cache.insert(seq1, kv1)
cache.insert(seq2, kv2)
cache.insert(seq3, kv3)
# Test lookup
test_seq = [1, 2, 3, 4, 10, 11]
match_len, kv = cache.lookup(test_seq)
print(f"Query: {test_seq}")
print(f"Match length: {match_len}")  # Should be 4 (prefix [1,2,3,4])
print(f"KV cache shape: {kv.shape if kv is not None else None}")
Benchmark prefix caching
Compare SGLang's prefix caching performance against vLLM for workloads with shared
prefixes.
• 
• 
• 
• 
357
Cross-Request Optimization with SGLang

<!-- PDF page 395 -->

Requirements:
Create test workloads with varying prefix sharing: 
No sharing (random prompts)
Moderate sharing (same system prompt)
High sharing (few-shot examples)
Measure: 
Time to first token (TTFT)
Cache hit rate
Memory usage
Overall throughput
Generate comparison plots
Test your implementation:
import sglang as sgl
from vllm import LLM
def create_shared_prefix_workload(num_requests: int, prefix_len: int, unique_len: 
int):
"""Create workload with shared prefix."""
    shared_prefix = "You are a helpful assistant. " * (prefix_len // 30)
    prompts = [
        shared_prefix + f"Question {i}: What is {i}?"
for i in range(num_requests)
    ]
return prompts
def benchmark_sglang(prompts: list[str]) -> dict:
"""Benchmark SGLang with prefix caching."""
# Initialize SGLang runtime
    runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
import time
    start = time.time()
# Process requests
for prompt in prompts:
        response = runtime.generate(prompt, max_new_tokens=50)
• 
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
◦ 
• 
Chapter 7
358

<!-- PDF page 396 -->

elapsed = time.time() - start
return {
"total_time": elapsed,
"cache_hit_rate": runtime.get_cache_stats()["hit_rate"],
    }
# Compare with different prefix sharing levels
for prefix_len in [0, 100, 500, 1000]:
    prompts = create_shared_prefix_workload(100, prefix_len, unique_len=50)
    sglang_results = benchmark_sglang(prompts)
print(f"Prefix={prefix_len}: SGLang time={sglang_results['total_time']:.2f}s, 
"
f"hit_rate={sglang_results['cache_hit_rate']:.2%}")
Implementing constrained decoding
Create a constrained decoding implementation that enforces JSON schema output.
Requirements:
Support JSON schema constraints
Implement grammar-based token filtering
Handle nested structures (objects, arrays)
Measure overhead vs. unconstrained decoding
Test your implementation:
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
• 
• 
• 
• 
359
Cross-Request Optimization with SGLang

<!-- PDF page 397 -->

s += sgl.gen("json_output", max_tokens=200, regex=Person.model_json_schema())
# Test constrained decoding
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
text = "John Smith is a 35-year-old software engineer."
state = extract_person.run(text=text)
print(f"Output: {state['json_output']}")
# Validate output
try:
    person = Person.model_validate_json(state['json_output'])
print(f"Parsed: name={person.name}, age={person.age}, 
occupation={person.occupation}")
except Exception as e:
print(f"Validation failed: {e}")
Implement Multi-turn conversation with state
Build a multi-turn conversation system using SGLang's state management.
Requirements:
Maintain conversation history efficiently
Reuse KV cache across turns
Support branching conversations (explore multiple responses)
Measure memory efficiency vs. naive approach
Test your implementation:
import sglang as sgl
@sgl.function
def multi_turn_chat(s, system_prompt: str):
    s += sgl.system(system_prompt)
# First turn
    s += sgl.user("What is machine learning?")
    s += sgl.assistant(sgl.gen("response1", max_tokens=200))
# Second turn (reuses KV cache from first turn)
• 
• 
• 
• 
Chapter 7
360

<!-- PDF page 398 -->

s += sgl.user("Can you give me a simple example?")
    s += sgl.assistant(sgl.gen("response2", max_tokens=200))
# Third turn
    s += sgl.user("How is it different from traditional programming?")
    s += sgl.assistant(sgl.gen("response3", max_tokens=200))
# Run multi-turn conversation
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
state = multi_turn_chat.run(
    system_prompt="You are a helpful AI assistant that explains concepts clearly."
)
print("Turn 1:", state["response1"][:100], "...")
print("Turn 2:", state["response2"][:100], "...")
print("Turn 3:", state["response3"][:100], "...")
# Check cache efficiency
print(f"Cache stats: {runtime.get_cache_stats()}")
Implement parallel generation with fork
Use SGLang's fork mechanism to generate multiple responses in parallel.
Requirements:
Fork conversation state to explore multiple paths
Generate diverse responses with different parameters
Implement best-of-N selection
Measure speedup vs. sequential generation
Test your implementation:
import sglang as sgl
@sgl.function
def parallel_generation(s, prompt: str, num_samples: int = 4):
    s += sgl.user(prompt)
# Fork to generate multiple responses
    forks = s.fork(num_samples)
• 
• 
• 
• 
361
Cross-Request Optimization with SGLang

<!-- PDF page 399 -->

for i, fork in enumerate(forks):
        fork += sgl.assistant(
            sgl.gen(f"response_{i}", max_tokens=200, temperature=0.8)
        )
# Join forks
    s += sgl.join(forks)
@sgl.function
def best_of_n(s, prompt: str, n: int = 4):
"""Generate N responses and select the best one."""
    s += sgl.user(prompt)
# Generate N candidates
    forks = s.fork(n)
    responses = []
for i, fork in enumerate(forks):
        fork += sgl.assistant(sgl.gen(f"candidate_{i}", max_tokens=200))
        responses.append(fork[f"candidate_{i}"])
# Score and select best (simplified: longest response)
    best_idx = max(range(n), key=lambda i: len(responses[i]))
    s += sgl.select("best", responses[best_idx])
# Test parallel generation
runtime = sgl.Runtime(model_path="Qwen/Qwen2.5-0.5B-Instruct")
import time
# Sequential baseline
start = time.time()
for i in range(4):
    state = runtime.generate("Explain quantum computing", max_new_tokens=200)
sequential_time = time.time() - start
# Parallel with fork
start = time.time()
state = parallel_generation.run(prompt="Explain quantum computing", num_samples=4)
parallel_time = time.time() - start
Chapter 7
362

<!-- PDF page 400 -->

print(f"Sequential: {sequential_time:.2f}s")
print(f"Parallel: {parallel_time:.2f}s")
print(f"Speedup: {sequential_time / parallel_time:.2f}x")
Expected learning outcomes
After completing these exercises, you should be able to:
Understand RadixAttention and prefix caching mechanisms
Benchmark and compare prefix caching performance
Implement constrained decoding with JSON schemas
Build efficient multi-turn conversation systems
Use SGLang's fork mechanism for parallel generation
Optimize inference workloads with shared prefixes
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
363
Cross-Request Optimization with SGLang

<!-- PDF page 401 -->




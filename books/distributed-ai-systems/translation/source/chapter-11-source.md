# Chapter 11: The Evolving Landscape of Distributed AI

> English source extracted from PDF pages 510-535.

<!-- PDF page 510 -->

11
The Evolving Landscape of
Distributed AI
Exploring emerging technologies and future directions in distributed AI
The best way to predict the future is to invent it.
Alan Kay, Computer Scientist
The evolution of distributed AI
Throughout this book, we've 
idx_df192ddbexplored the foundations of distributed AI: from DDP's gradient
synchronization to FSDP's memory optimization, from vLLM's PagedAttention to SGLang's
RadixAttention. These technologies have enabled training and serving models that were
unimaginable just a few years ago. But the field doesn't stand still—the landscape continues to
shift in ways that surprise even seasoned practitioners.
Where we stand today
The numbers tell a
idx_598cee75 remarkable story. Training infrastructure has scaled to over 100,000 GPUs
in a single cluster, enabled by new communication frameworks like NCCLX and Torchcomms.
SGLang now powers more than 400,000 GPUs worldwide[1], running production workloads
for xAI's Grok 3 and Microsoft Azure. Perhaps most striking is the economics: DeepSeek-V3, a
671-billion parameter MoE model with 37 billion active parameters per token, was trained for
just $5.5 million on 2,048 H800 GPUs—a cost that would have seemed impossibly low just a
few years earlier.

<!-- PDF page 511 -->

On-device AI has crossed a critical threshold. Models like Gemma 3n run comfortably in 2-3GB
of RAM using techniques like Per-Layer Embeddings, making LLMs practical on smartphones.
The 4-bit quantization methods that once seemed experimental are now standard practice.
But perhaps the most significant shift is one of priorities. For years, the AI industry focused
obsessively on training: building bigger clusters, training larger models, pushing the frontier.
That era hasn't ended, but it's no longer the dominant story. Inference workloads now
consume over 55% of AI infrastructure spending, and that share continues to grow. Forecasts
for the global inference market range from hundreds of billions to well over a trillion dollars in
the coming years—the spread reflects whether analysts count silicon, cloud services, or
packaged applications.
This shift makes sense when you think about it. Training happens once; inference happens
millions of times. As models mature and deployment scales, the economics inevitably favor
inference optimization. Infrastructure costs have dropped dramatically over the past few years,
making it economically viable to deploy AI in contexts that were previously impractical.
The new bottlenecks
With this growth
idx_d4330c19 come new constraints. Interestingly, the primary bottleneck is no longer
silicon availability—it's power and cooling. Data centers are being designed around thermal
limits rather than rack space. Organizations now factor cooling retrofits into total cost of
ownership calculations and negotiate cloud capacity commitments months in advance.
The remaining technical challenges are equally interesting. Scaling beyond 100K GPUs
efficiently requires new communication patterns and fault tolerance mechanisms. Balancing
latency and throughput in production inference remains an art as much as a science. And cost
optimization across hybrid cloud-edge architectures is becoming a discipline unto itself.
Emerging trends at a glance
Before diving into each area, here's 
idx_2d10440ba roadmap of what's reshaping distributed AI:
Advanced MoE Architectures: LatentMoE brings hardware-software co-design for optimal
accuracy per FLOP, adopted by Nvidia's Nemotron-3. MoSE (Mixture of Slimmable Experts)
enables variable-width expert execution for continuous accuracy-compute trade-offs. Elastic
MoE scales inference-time expert count to 2-3× training values. ReMoE introduces fully
differentiable routing using ReLU instead of TopK+Softmax.
On-Device and Edge AI: Sub-billion parameter models now handle practical tasks effectively.
Gemma 3n's Per-Layer Embeddings reduce RAM requirements—5B/8B models run with 2B/4B
footprint. Memory bandwidth, not FLOPs, limits edge inference; speculative decoding helps
when draft models track the target well.
Chapter 11
474

<!-- PDF page 512 -->

Next-Generation Communication: Torchcomms, PyTorch's new API, is designed for 100K+
GPU scale with heterogeneous hardware support. NCCLX/RCCLX (Meta's enhanced backends)
deliver a 10-50% speedup on AllReduce operations. Async checkpointing is now 6x faster with
cached plans and reduced GIL contention.
Inference Engine Evolution: SGLang achieves 16,215 tok/s on H100, with RadixAttention for
automatic prefix reuse and pipeline parallelism for million-token contexts. vLLM's
PagedAttention reduces KV cache waste from 60-80% to under 4%. Both now support AMD
MI355/MI300, Intel Xeon, Google TPUs, and Ascend NPUs.
Mixture of experts: the dominant architecture
We covered MoE fundamentals in 
idx_c270e39eChapter 5 (expert parallelism for training, see Figure 5.8)
and Chapter 6 (MoE inference with vLLM). Here we focus on the research frontier pushing
MoE capabilities further.
Research continues to push MoE capabilities beyond what we covered in earlier chapters:
LatentMoE[2] uses 
idx_1cb29280hardware-software co-design to optimize accuracy per FLOP across
different inference scenarios. Adopted by Nvidia's Nemotron-3 models, it demonstrates that
the right co-design can significantly improve efficiency without sacrificing capability.
MoSE (Mixture of Slimmable Experts)[3] allows 
idx_bc48f0d3variable-width expert execution. Instead of
fixed-size experts, MoSE can dynamically adjust expert width at inference time, enabling
continuous accuracy-compute trade-offs. This is particularly valuable for deployment
scenarios where latency requirements vary.
Elastic MoE[4] scales the
idx_a9f2a743 number of active experts beyond training-time values. A model
trained with top-2 routing can use top-4 or top-6 at inference time, achieving 2-3x the
training-time expert count while improving performance. This decouples training and
inference configurations.
ReMoE[5] replaces 
idx_2344ad0athe non-differentiable TopK+Softmax routing with fully differentiable
ReLU-based routing. This enables more efficient
idx_d5146cc5 dynamic computation allocation and
simplifies the training dynamics.
The code in code/moe_layer.py provides implementations that extend the concepts from 
Chapter 5, including load-balanced routing with the auxiliary-loss-free approach.
The Edge-cloud continuum
One of the most profound shifts in distributed AI is the blurring of the boundary between
cloud and edge. For years, the assumption was simple: train in the cloud, maybe serve in the
cloud, and edge devices are for consumption. That model is breaking down.
475
The Evolving Landscape of Distributed AI

<!-- PDF page 513 -->

Why edge AI matters now
The case for edge AI
idx_cbe6913b is compelling. Latency drops from hundreds of milliseconds to single
digits when you eliminate network round-trips. Privacy improves dramatically when data
never leaves the device. Costs decrease when you're not paying per-token for cloud inference.
And offline capability opens entirely new use cases.
What changed to make this practical? Three things converged. First, model architectures got
more efficient. Sub-billion parameter models now handle practical tasks that previously
required 7B+ models. Second, quantization techniques matured. Going from 16-bit to 4-bit
reduces both storage and memory traffic by 4x, with minimal quality loss using methods like
GPTQ[6] and AWQ[7]. Third, hardware improved. Mobile NPUs are now capable enough to run
these quantized models at acceptable speeds.
But there's a subtlety here that's often missed. The bottleneck on mobile devices isn't compute
—it's memory bandwidth. Phones move on the order of 50-90 GB/s; H100-class datacenter
GPUs move terabytes per second—a gap of 30-50× in the usual comparison, wider against
H200, narrower against older cards like the V100. Quantization matters because it cuts the
bytes crossing that bus every forward pass, not just the weights stored on disk.
Practical On-device models
The landscape of edge-capable models idx_5d292cca has matured rapidly:
Model
Parameters
Memory
Use Cases
Gemma 3n
5B/8B
2–3GB
General assistant
Llama 3.2
1B/3B
1–2GB
Text tasks
Phi-4 mini
3.8B
2GB
Reasoning
Qwen2.5
0.5B-1.5B
<1GB
Lightweight tasks
Google's Gemma 3n uses Per-Layer Embeddings to run 5B and 8B parameter models with the
memory footprint of 2B and 4B models respectively—about 2-3GB total. Meta's Llama 3.2
offers 1B and 3B variants specifically designed for edge deployment. Microsoft's Phi-4 mini
packs strong reasoning capability into 3.8B parameters. Alibaba's Qwen2.5 ranges from 0.5B to
1.5B for the lightest-weight tasks.
The key insight is that architecture and training quality matter more than raw size at small
scales. A well-trained 1B model can outperform a poorly trained 3B model on many tasks.
Chapter 11
476

<!-- PDF page 514 -->

Edge-cloud coordination
The most interesting systems
idx_51e7684d don't treat edge and cloud as separate worlds—they find ways to
make them work together. Remember speculative decoding from Chapter 7? We used it to
speed up inference on a single server by having a small draft model propose tokens that a
larger model then verifies. The same idea works beautifully across the edge-cloud boundary.
Picture your phone running a tiny but fast model. It generates a sequence of candidate tokens
—maybe "The cat sat on the"—and ships them to a powerful cloud model. The cloud doesn't
generate anything; it just checks whether each token matches what it would have produced.
Verification is cheap: the cloud model can evaluate all five tokens in a single forward pass,
whereas generating them one by one would take five passes. When the drafts are mostly
correct (and for predictable text, they often are), you get cloud-quality output at edge-like
speed. Gains are task-dependent: structured output such as code or JSON often reaches 3-4×
end-to-end speedup, while open-ended creative text may improve only 1.2-1.5× because
rejections are frequent[8].
Figure 11.1: Edge-cloud speculative decoding workflow
Figure 11.1 illustrates this dance. The edge device proposes tokens (yellow circles), sends them
to the cloud, and the verifier stamps each one as accepted (green) or rejected (red). In this
example, "on" gets rejected—perhaps the cloud model prefers a different preposition—so the
edge will need to regenerate from that point. But four out of five tokens sailed through, saving
significant latency.
Intelligent routing pushes this coordination further. Not every request actually needs the
cloud. A well-designed system estimates how hard each request is, checks how confident the
477
The Evolving Landscape of Distributed AI

<!-- PDF page 515 -->

edge model feels, glances at network conditions, and decides: handle locally or send to the
cloud? Simple queries—"What time is it in Tokyo?"—stay on device. Complex reasoning tasks
go to the cloud. The routing logic can even learn from past decisions, getting better at
predicting which requests will succeed locally.
The code/edge_cloud.py file implements these patterns: EdgeCloudSpeculativeDecoding for
the draft-verify loop, IntelligentOffloading for complexity-based routing, and 
AdaptiveRouter which improves over time.
Parallelism at scale
The parallelism
idx_30e2ff81 strategies we covered earlier—data parallelism (DDP in Chapter 3, FSDP in 
Chapter 4), tensor parallelism, and pipeline parallelism (Chapter 5)—remain foundational.
But at 100K+ GPU scale, new challenges emerge that require new solutions.
The communication revolution
PyTorch's 
idx_42e4329fintroduction of Torchcomms
idx_56310675 marked a significant evolution in distributed training
infrastructure. The previous communication stack, while functional, was showing its age at
massive scale. Torchcomms was designed from the ground up for 100K+ GPU deployments
with several key innovations.
First, it decouples communication primitives from PyTorch's core, allowing researchers to
iterate on new collectives and backends independently. Second, it uses eager initialization and
model-specific hints to optimize communicator and resource allocation at massive scale.
Third, it supports heterogeneous hardware—mixed deployments across multiple vendors and
GPU generations within a single training job. Fourth, it builds in fault-tolerance mechanisms
that were previously afterthoughts.
Meta's NCCLX backend, released alongside Torchcomms, and RCCLX for AMD platforms,
deliver 10-50% speedups on AllReduce operations through techniques like Direct Data Access
(DDA). These aren't incremental improvements—they can mean the difference between a
training run that's economically viable and one that isn't.
Hierarchical parallelism
At scale, you don't choose one 
idx_a26a234dparallelism strategy—you combine them. A typical large
training 
idx_355ef19brun might use data parallelism across nodes, tensor parallelism within nodes, and
pipeline parallelism across model stages. The math is straightforward: if you have world_size
GPUs, then dp_size × tp_size × pp_size = world_size.
The art is in choosing the right combination. Tensor parallelism has low communication
overhead within a node (NVLink is fast) but high overhead across nodes. Pipeline parallelism
can hide communication latency but introduces bubble overhead. Data parallelism scales well
Chapter 11
478

<!-- PDF page 516 -->

but requires gradient synchronization. The optimal configuration depends on your model
architecture, hardware topology, and batch size constraints.
The HierarchicalParallelism class in code/parallelism.py manages the process group
creation for all three dimensions, ensuring that each GPU knows which groups it belongs to for
each type of parallelism.
Sequence parallelism for long contexts
As context lengths grow, sequence parallelism
idx_a9049c8f becomes essential. The idea is to split the
sequence dimension 
idx_e232c0bdacross GPUs. Each GPU computes attention for its local chunk of the
sequence, but attention requires seeing the full key and value tensors. This means all-
gathering K and V from all sequence-parallel ranks.
SGLang's pipeline parallelism reports strong long-prompt numbers: 3.31× prefill throughput
on DeepSeek-V3.1, up to 81% TTFT reduction on million-token contexts, and 82.8% scaling
efficiency. Those techniques address memory and latency; retrieval quality is a separate
question—many models lose accuracy on long documents well below their advertised context
limit.
Ring attention
We introduced ring attention in 
idx_94cad53eChapter 5 as part of context parallelism (see Figure 5.6). Here
we revisit it in
idx_879a78c1 the context of scaling to million-token sequences.
Ring attention[9] offers a memory-efficient alternative to standard sequence parallelism.
Instead of all-gathering the full K and V tensors (which requires O(sequence_length) memory
per GPU), ring attention passes K and V chunks around a ring of GPUs, computing partial
attention scores at each step. Each GPU starts with its local Q, K, V chunks. In each round,
GPUs compute attention between their local Q and the current K, V, then pass K and V to the
next GPU. After N−1 rounds, every rank has attended over all keys and values.
This trades 
idx_f4800b91communication
idx_9eb3bd7a rounds for memory efficiency—useful when you're memory-
constrained but have communication bandwidth to spare. At million-token scale, this trade-
off becomes increasingly attractive: the memory savings from avoiding full K, V all-gathers can
be the difference between fitting a workload and running out of memory. The RingAttention
class in code/parallelism.py implements this pattern.
When things go wrong: fault tolerance
At 99.9% daily reliability per GPU, a 100,000-GPU cluster should expect on the order of 100
failures every 24 hours. The probability that every device survives the day is 0.999100,000 ≈
479
The Evolving Landscape of Distributed AI

<!-- PDF page 517 -->

3.7×10-44—effectively zero. At this scale, failures are the normal operating condition, not the
exception.
The checkpointing challenge
Traditional checkpointing is synchronous: stop training, save state to disk, resume. This was
acceptable when checkpoints took seconds and 
idx_287eee39training runs lasted hours. At scale,
checkpoints can take minutes, and training runs last weeks. The overhead becomes significant.
PyTorch's Distributed Checkpointing (DCP) introduced several optimizations that achieve
roughly 6× faster checkpoint processing:
Cached save plans: Reuse tensor metadata across checkpoints—the shapes and dtypes
don't change, so why recompute them?
Background saving: Reduce GIL contention by moving the actual I/O to separate
threads
Incremental saves: Only write tensors that have changed since the last checkpoint
The AsyncCheckpointer in code/fault_tolerance.py implements these ideas. It maintains a
background thread that processes save requests from a queue, allowing training to continue
while checkpoints are written. It also manages checkpoint retention, automatically cleaning
up old checkpoints to save disk space.
Detecting and handling failures
Failure detection sounds simple—just check if workers are responding—but the details matter.
How long do you wait before
idx_1903b142 declaring a worker dead? Too short, and you'll have false positives
from network hiccups. Too long, and you waste time waiting for a genuinely dead worker.
The FailureDetector class uses a heartbeat mechanism. Workers send periodic heartbeats;
missing heartbeats trigger failure callbacks. The system can then decide how to respond:
continue with remaining workers, restart the failed worker, or checkpoint and abort.
Key design decisions include:
Heartbeat interval: Typically 1-5 seconds, balancing responsiveness with overhead
Timeout threshold: Usually 3-5 missed heartbeats before declaring failure
Failure callback: What action to take—log, alert, checkpoint, or abort
Elastic training
The most sophisticated approach is 
idx_4034edffelastic training, where the system adapts to worker
changes without stopping. Workers can join or leave during training. When a worker fails, the
system checkpoints, redistributes work among remaining workers, and continues. When a new
worker joins, it receives a share of the work.
• 
• 
• 
• 
• 
• 
Chapter 11
480

<!-- PDF page 518 -->

This requires careful coordination:
Gradient averaging must account for the changing number of workers
Data loading must redistribute shards dynamically
Learning rate schedules may need adjustment for different worker counts
Checkpointing must handle partial states during transitions
The ElasticTrainer class in code/fault_tolerance.py handles these concerns, providing
automatic checkpointing on failure and graceful degradation.
Beyond text: multimodal distributed training
The models capturing the most attention today aren't text-only—they're multimodal. Vision-
Language Models (VLMs) that can see and read, models that process video, systems that
understand audio alongside text. Distributing these models efficiently requires new patterns.
The Cross-modal challenge
A VLM typically 
idx_e91fc827has a vision encoder (often ViT-based) that produces image features, and a
language model that processes text while attending to those image features. The cross-modal
attention—where text tokens attend to vision features—is where the modalities meet.
This cross-modal attention can be parallelized using tensor parallelism, sharding attention
heads across GPUs. But there's a subtlety: the vision encoder and language model may have
different optimal parallelism strategies. The vision encoder processes fixed-size images and
benefits from different batch sizes than the language model, which handles variable-length
text.
The code/multimodal.py file provides implementations of these components:
VisionEncoder: ViT-style image encoder with patch embedding and transformer
blocks
CrossModalAttention: Text-to-vision attention with tensor parallelism support
VisionLanguageModel: Complete VLM combining vision and language components 
• 
• 
• 
• 
• 
• 
• 
481
The Evolving Landscape of Distributed AI

<!-- PDF page 519 -->

Handling multiple modalities
Different modalities
idx_4e9d4cf7 have different characteristics:
Modality
Size
Characteristics
Images
Fixed after pre-processing
Batch-friendly, predictable memory
Text
Variable length
Requires padding, dynamic memory
Video
Multiple frames
High memory, temporal structure
Audio
Variable duration
Temporal structure, streaming
MultimodalDataParallel handles scattering batches across workers while keeping modalities
aligned. This is trickier than it sounds—you need to ensure that the image corresponding to a
text prompt ends up on the same worker, even when batch sizes differ across modalities.
Federated learning: an alternative paradigm
Throughout this book, we've assumed that all GPUs can access a shared dataset—or at least
shards of it stored in a common data center. But what if the data can't be moved? What if
privacy regulations, competitive concerns, or sheer logistics make centralization impossible?
This is where federated learning comes in.
The federated paradigm
Federated learning
idx_bae4b2c0 flips the script: instead of bringing data to the model, it brings the model to
the data. Each participant—whether a smartphone, a hospital, or a bank—trains on its local
data and shares only model updates, never raw data. A central server aggregates these updates
to produce a global model. The paradigm has been around since 2016, and it has matured into
a practical solution for privacy-sensitive domains.
Figure 11.2 illustrates this architecture. A central server at the top coordinates training and
holds the global model. Four clients at the bottom—a hospital with patient records, a bank
with transaction data, a mobile app with user behavior, and IoT devices with sensor readings
—each train locally on their private data. Blue arrows show the server distributing the current
model; green arrows show clients sending back their updates. The crucial point, highlighted at
the bottom: data never leaves the client. Only gradients and weights travel across the network.
Chapter 11
482

<!-- PDF page 520 -->

Figure 11.2: Federated learning: data stays on clients
The canonical algorithm is FedAvg[10]. Each round, the server sends the current model to a
subset of clients. Clients train locally for several epochs, then send updated weights back. The
server averages these weights to produce a new global model. Simple as it sounds, this protocol
has proven remarkably effective—and the field has built many refinements on top of it.
Where federated learning thrives
Federated learning has found 
idx_3999f589strong adoption in specific verticals:
Healthcare: Hospitals can collaboratively train diagnostic models without sharing patient
records. Projects like NVIDIA FLARE[11] enable multi-institutional medical imaging research
while maintaining HIPAA compliance. A model trained across 20 hospitals sees more diverse
pathology than any single institution could provide.
Mobile Keyboards: Google's Gboard uses federated learning to improve next-word prediction
without uploading what users type. The model learns from millions of devices while keeping
text on-device. This was one of the first large-scale production deployments of federated
learning.
483
The Evolving Landscape of Distributed AI

<!-- PDF page 521 -->

Financial Services: Banks can collaborate on fraud detection models without sharing
transaction data. Each institution contributes patterns from its customer base; the combined
model catches fraud that no single bank's data would reveal.
Edge IoT: Industrial sensors, autonomous vehicles, and smart devices generate data that's
expensive or impractical to centralize. Federated learning enables model improvement without
massive data transfers.
The challenges of heterogeneity
Federated learning facesidx_bff9a7f8 challenges that don't exist in traditional distributed training:
Non-IID Data: In a data center, you can shuffle data to ensure each GPU sees a representative
sample. In federated learning, each client's data reflects its local distribution. A keyboard
model trained in Japan sees different text than one trained in Brazil. This statistical
heterogeneity can cause model divergence and slow convergence.
System Heterogeneity: Clients have vastly different compute capabilities. A flagship
smartphone and a three-year-old budget phone can't train at the same speed. Some clients
may drop out mid-round due to battery constraints or network issues. The system must be
robust to stragglers and partial participation.
Communication Constraints: Unlike NVLink-connected GPUs, federated clients
communicate over mobile networks or the internet. Bandwidth is limited and expensive.
Techniques like gradient compression, quantization, and infrequent synchronization become
essential—not for performance, but for feasibility.
Modern federated techniques
Research has addressed these challenges with
idx_d5066055 increasingly sophisticated methods:
FedProx[12] adds aidx_84100207 proximal term to the local objective, preventing clients from drifting too far
from the global model. This stabilizes training when data is highly non-IID.
Scaffold[13] uses control
idx_1aa72b1a variates to correct for client drift, achieving faster convergence than
FedAvg on heterogeneous data.
Differential Privacy can be layered 
idx_1fb03981on top of federated learning to provide formal privacy
guarantees. By adding calibrated noise to updates, even the aggregated model reveals limited
information about any individual's data. This is particularly important in healthcare and
finance.
Secure Aggregation[14] ensures the server only sees the sum of client updates, not individual
contributions. Even a compromised server can't extract any single client's model update.
Chapter 11
484

<!-- PDF page 522 -->

Federated learning for LLMs
Applying federated learning to large languageidx_98164a24 models presents unique challenges. A 7B
parameter model can't fit on a smartphone, and even fine-tuning requires significant memory.
Recent work explores several approaches:
Federated Fine-Tuning with LoRA: Instead of updating all parameters, clients train low-rank
adapters. This reduces communication (only adapter weights are exchanged) and memory
(adapters are small). FedIT[15] and similar approaches make federated LLM fine-tuning
practical.
Split Learning: The model is split between client and server. Clients run early layers on their
data and send activations (not raw data) to the server, which completes the forward pass. This
enables training large models without requiring clients to hold the full model.
On-Device Personalization: Rather than training a single global model, each device maintains
a personalized version. The global model provides a starting point; local fine-tuning adapts to
individual users. This is particularly relevant for assistants that should reflect user preferences.
The flower framework
Flower[16] has emerged as the leading 
idx_4c17046bopen-source federated learning framework. It provides:
A simple API for defining federated training loops
Support for various aggregation strategies (FedAvg, FedProx, etc.)
Integration with PyTorch, TensorFlow, and JAX
Simulation capabilities for development and research
Production deployment tools
The framework abstracts away much of the complexity, letting researchers focus on algorithms
rather than infrastructure. A basic federated training setup requires just a few dozen lines of
code.
• 
• 
• 
• 
• 
485
The Evolving Landscape of Distributed AI

<!-- PDF page 523 -->

When to consider federated learning
Federated learning isn't a 
idx_6b3ab2f5replacement for traditional distributed training—it's a tool for
specific situations:
Consider federated learning when
Stick with traditional training when
Data can't leave its source (privacy,
regulation)
Data can be centralized
Data is naturally distributed (mobile, edge)
You control the infrastructure
Participants don't trust each other
Single-organization training
Communication is expensive
High-bandwidth interconnect available
The overhead of federated learning—slower convergence, communication constraints,
heterogeneity challenges—means it's not the right choice when you can simply centralize
data. But when privacy or logistics make centralization impossible, federated learning enables
collaboration that wouldn't otherwise happen.
Agentic AI: the next frontier
Perhaps the most
idx_8159e396 exciting recent development is the rise of agentic AI—systems that don't just
respond to prompts but plan, use tools, and take actions. These systems push distributed
inference in new directions.
Why agents need distribution
Consider what happens when an
idx_28f031f3 agent decides to call a tool. The tool might be a code
interpreter, a web browser, a database query, or an API call. Each tool has different resource
requirements and latency characteristics. Some tools are stateful and need to run on specific
workers. Some are embarrassingly parallel; others are sequential bottlenecks.
Multi-agent systems add another layer. Multiple agents might collaborate on a task, each with
different capabilities. They need to communicate, coordinate, and sometimes disagree. This
communication can happen within a single node or across a distributed system.
Long reasoning chains—the kind that models like o1 and DeepSeek-R1[17] produce—require
sustained inference over many steps. Each step might involve tool calls, memory lookups, or
coordination with other agents. The inference isn't a single forward pass; it's an extended
computation that might run for minutes.
Chapter 11
486

<!-- PDF page 524 -->

Multi-agent patterns
How do you orchestrate multiple agents 
idx_1d7c3762working together? Three patterns have emerged as the
workhorses of multi-agent systems, each suited to different problem structures.
Figure 11.3: Three common multi-agent coordination patterns
Figure 11.3 illustrates these patterns. In sequential processing, agents form a pipeline: one
extracts information, the next reasons about it, the third formats
idx_75be2848 the response. Each agent's
output becomes the next agent's input. This works well when the task naturally decomposes
into stages with clear handoffs.
Parallel processing takes a 
idx_5ce6ae5cdifferent approach—multiple agents tackle the same task
simultaneously. Perhaps you want diverse perspectives: one agent might find a creative
solution while another finds a safe one. Or you're racing strategies, taking whichever finishes
first. Results flow to an aggregator that combines or selects among them.
Hierarchical processing mirrors how 
idx_c1e90e75human teams often work. A coordinator receives the
task, breaks it into subtasks, and delegates to specialized workers. The workers report back
(green dashed arrows in the figure), and the coordinator synthesizes their results into a final
output. This shines for complex tasks that decompose naturally—the coordinator handles
strategy while workers handle tactics.
The code/agentic_inference.py file implements all three patterns, along with the routing
logic to choose among them based on task characteristics.
Distributed tool execution
When an agent 
idx_8507c323decides to call a tool, where does that tool actually run? Not all tools are created
equal. A code interpreter needs a sandboxed environment with proper security isolation—you
487
The Evolving Landscape of Distributed AI

<!-- PDF page 525 -->

can't just run arbitrary code anywhere. A web browser might need GPU acceleration for
rendering. A simple calculator, on the other hand, can run on any worker with spare cycles.
The DistributedToolExecutor in code/agentic_inference.py handles this routing. Tools
register themselves with optional worker constraints: "I need sandboxing," "I require GPU," or
"I'm stateless, run me anywhere." When an agent requests a tool, the executor finds an
appropriate worker, dispatches the call, and returns the result.
This opens up sophisticated placement strategies. Frequently-used tools get replicated across
workers for load balancing. Stateful tools—like a database connection or a browser session—
get pinned to specific workers so state persists between calls. Resource-intensive tools get
isolated to dedicated workers, preventing them from starving other operations. The executor
tracks execution statistics, learning over time which placements work best.
Reasoning agents
The most sophisticated agents don't just
idx_4bce163a respond—they think. Given a complex problem, they
break it down, try approaches, observe results, and adjust. This is the territory of reasoning
agents like o1 and DeepSeek-R1, where inference isn't a single forward pass but an extended
deliberation that might span dozens of steps.
The ReasoningAgent in code/agentic_inference.py captures this pattern. It maintains a
reasoning trace—a running record of thoughts, tool calls, and observations. At each step, the
agent faces a choice: think more deeply about the current state, call a tool to gather
information, or commit to a final answer. When it calls a tool, the result becomes a new
observation that feeds into the next thought. The loop continues until the agent is confident
enough to answer or hits a step limit.
This is a simplified version of what production reasoning systems do, but it captures the
essential dynamic: the interplay between thinking and acting, between internal deliberation
and external observation, that enables agents to solve problems too complex for a single
inference pass.
The economics of scale
As distributed AI matures, economic considerations become increasingly important. The days
of "just throw more GPUs at it" are ending; efficiency and cost optimization are now first-class
concerns.
Chapter 11
488

<!-- PDF page 526 -->

Workload distribution
Enterprise workload distribution 
idx_48b50fe3shows no single dominant category:
Workload type
Share
Inference at scale
34.6%
Foundation model training
24.9%
Domain-specific training
23.3%
Fine-tuning
17.2%
This diversity means that infrastructure must be flexible—optimized for one workload type, it
won't serve the full range of needs.
Organizations are adopting hybrid strategies:
Public cloud: Handles elastic and variable workloads where demand is unpredictable
On-premises: Serves high-volume production inference where predictable costs
matter
Near-edge data centers: Handle latency-sensitive, user-facing AI services
Resource management
Dynamic resource allocation is 
idx_ad29df19essential when workloads vary. The AdaptiveGPUAllocator in 
code/resource_management.py estimates GPU requirements based on:
Model size (memory requirement)
Batch size (throughput requirement)
Job priority (business importance)
It maintains a queue for jobs that can't be immediately scheduled and processes the queue as
resources become available.
Multi-tenant GPU sharing
MultiTenantGPUScheduler implements
idx_2c5a8e56 time-sliced GPU sharing:
Priority-weighted round-robin scheduling
Fair distribution across tenants
Queue management for pending work
Preemption for high-priority jobs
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
489
The Evolving Landscape of Distributed AI

<!-- PDF page 527 -->

This allows multiple teams or services to share GPU resources fairly, with priorities reflecting
business importance.
Gradient compression
At scale, communication overhead can 
idx_6fb7d0c5dominate computation time. GradientCompression in 
code/resource_management.py reduces this overhead:
Top-k Sparsification[18]: Keep idx_ccf0d5faonly the k largest gradient values. With k=1% of gradients, you
achieve 100x compression. Error feedback—accumulating dropped gradients for the next
iteration—preserves convergence.
Quantization: Reduce 
idx_6330e22cprecision to 8-bit. This achieves 4x compression with minimal impact
on training dynamics. Can be combined with sparsification for even higher compression.
The key insight is that gradients are highly compressible. Most gradient values are small and
contribute little to learning. By focusing communication on the largest values and
accumulating the rest, you can dramatically reduce bandwidth requirements without
sacrificing convergence.
Preparing for the future
Skills to develop
MoE and Sparse Architectures: Understanding expert routing strategies (TopK, ReLU-based),
load balancing mechanisms, and elastic expert scaling at inference time is increasingly
essential as MoE becomes the default architecture.
Edge-Cloud Coordination: Speculative decoding implementation, memory bandwidth
optimization for mobile, and quantization techniques (GPTQ, AWQ) open new deployment
options that weren't practical until recently.
Large-Scale Communication: Torchcomms API and NCCLX/RCCLX backends, async
checkpointing strategies, and heterogeneous hardware deployments enable bigger training
runs and more efficient infrastructure utilization.
Inference Optimization: RadixAttention and PagedAttention internals, pipeline parallelism
for long contexts, and multi-tenant GPU scheduling improve serving efficiency and reduce
costs.
Agentic Systems: Multi-agent orchestration patterns, distributed tool execution, and
reasoning chain optimization represent the next application frontier where distributed AI
meets complex problem-solving.
Chapter 11
490

<!-- PDF page 528 -->

Staying current
The field moves fast—techniques that seem cutting-edge today may be standard practice in six
months. Staying current requires building habits around a few key information sources.
For day-to-day learning, arXiv is indispensable. New papers in cs.DC and cs.LG drop daily, and
the best work often appears here months before conference publication. Set up alerts for
keywords like "distributed training," "inference optimization," and "mixture of experts." Open-
source projects are equally important: vLLM, SGLang, DeepSpeed, and Megatron-LM are where
theory meets practice. Watch their release notes and GitHub discussions—that's where you'll
learn what actually works at scale. Industry blogs from teams at xAI, Anthropic, Google, and
Meta regularly publish technical deep-dives that reveal practical insights never found in
papers. And don't overlook communities: Hugging Face forums, PyTorch Discuss, and the
SGLang Discord are where practitioners share war stories and debug tricky issues together.
For deeper dives, conferences remain essential. Research venues like NeurIPS, ICML, and ICLR
are where new algorithms and architectures debut—pay special attention to workshops on
efficient ML and large-scale systems. Systems conferences like MLSys, OSDI, and SOSP focus on
infrastructure, communication optimization, and production deployment; if you care about
making things fast, these are essential reading. Industry events like GTC and PyTorch
Conference are where vendors announce new hardware and frameworks, giving you a preview
of what's coming in the next 12–18 months.
The References section at the end of this chapter provides URLs for the key papers and projects
mentioned throughout.
Summary
This chapter has explored the current state of distributed AI and the trends shaping its future:
The great shift to inference: Inference workloads now consume over 55% of AI
infrastructure spending, with training becoming a smaller fraction of total compute.
This reshapes infrastructure priorities and optimization targets.
MoE dominance: Architectures like DeepSeek-V3 demonstrate that 671B parameter
models can be trained for $5.5M with only 37B active parameters per token.
Understanding expert routing, load balancing, and parallelism is essential.
On-device AI is practical: Sub-billion parameter models, 4-bit quantization, and
techniques like Per-Layer Embeddings enable LLMs on mobile devices. Memory
bandwidth, not compute, is the bottleneck.
1. 
2. 
3. 
491
The Evolving Landscape of Distributed AI

<!-- PDF page 529 -->

100K+ GPU scale: New communication APIs (Torchcomms, NCCLX/RCCLX) and async
checkpointing enable training at unprecedented scale. Heterogeneous hardware
support is increasingly important.
Fault tolerance is essential: At scale, failures are expected—roughly 100 per day in a
100K GPU cluster. Elastic training and async checkpointing are mandatory, not
optional.
Multimodal and agentic: VLMs and multi-agent systems require new distributed
patterns for cross-modal attention and tool execution. These represent the next
application frontier.
Federated learning as alternative paradigm: When data can't be centralized due to
privacy or regulatory constraints, federated learning offers a mature alternative.
Techniques like FedProx and secure aggregation address the unique challenges of non-
IID data and untrusted participants.
Inference engine evolution: SGLang achieves 16,215 tok/s with RadixAttention;
vLLM's PagedAttention reduces KV cache waste to under 4%. Both support diverse
hardware platforms.
The technologies covered in this book—DDP, FSDP, DeepSpeed, Megatron-LM, vLLM, SGLang
—remain foundational, but the landscape continues to evolve rapidly. Power and cooling
constraints, not silicon availability, are now the primary bottleneck.
If you read straight through from Chapter 1, you began where most practitioners do: a model
that outgrew one GPU, and a growing set of questions about hardware, parallelism, training
frameworks, inference engines, and production deployment. This chapter situates those pieces
in what comes next—MoE at scale, on-device inference, fault tolerance, and a world where
inference, not training, drives most infrastructure spend. The tools will keep changing; the
systems mindset you built along the way does not.
The future of distributed AI is being written now, by researchers pushing boundaries and
practitioners deploying at scale. Having worked through this book, you are better equipped to
follow that work—and to help invent it.
Code summary
torch.distributed.checkpoint.save: Async distributed checkpointing with DCP
torch.distributed.checkpoint.load: Load sharded checkpoints across ranks
torch.distributed.elastic.multiprocessing: Elastic training with fault tolerance
torch.ao.quantization.quantize_dynamic: Dynamic quantization for model
compression
4. 
5. 
6. 
7. 
8. 
• 
• 
• 
• 
Chapter 11
492

<!-- PDF page 530 -->

flwr.client.NumPyClient: Flower federated learning client interface
flwr.server.strategy.FedAvg: Federated averaging aggregation strategy
megatron.core.transformer.moe.router.TopKRouter: Megatron MoE top-k routing
vllm.LLM: vLLM inference engine with PagedAttention
sglang.Engine: SGLang runtime with RadixAttention
Useful links
MoE Architectures
DeepSeek-V3 Technical Report: https://arxiv.org/abs/2412.19437
LatentMoE: Toward Optimal Accuracy per FLOP: https://arxiv.org/abs/2601.18089
MoSE: Mixture of Slimmable Experts: https://arxiv.org/abs/2602.06154
Elastic MoE: Inference-Time Expert Scaling: https://arxiv.org/abs/2501.03140
ReMoE: Fully Differentiable MoE with ReLU Routing: https://arxiv.org/abs/
2412.14711
Communication and Scale
NVIDIA NCCL: https://developer.nvidia.com/nccl
Torchcomms API: https://pytorch.org/blog/torchcomms/
RCCLX for AMD Platforms: https://engineering.fb.com/2026/02/24/data-center-
engineering/rrcclx-innovating-gpu-communications-amd-platforms-meta/
PyTorch Distributed Checkpoint: https://pytorch.org/docs/stable/
distributed.checkpoint.html
Async Checkpointing Improvements: https://pytorch.org/blog/6x-faster-async-
checkpointing/
Deep Gradient Compression: https://arxiv.org/abs/1712.01887
Inference Engines
SGLang (RadixAttention): https://arxiv.org/abs/2312.07104
SGLang Pipeline Parallelism: https://lmsys.org/blog/2026-01-15-chunked-
pipeline/
SGLang Documentation: https://sgl-project.github.io/
vLLM (PagedAttention): https://arxiv.org/abs/2309.06180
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
• 
• 
• 
• 
• 
493
The Evolving Landscape of Distributed AI

<!-- PDF page 531 -->

vLLM Documentation: https://docs.vllm.ai/
Speculative Decoding: https://arxiv.org/abs/2211.17192
Memory-Efficient Attention
Multi-head Latent Attention (DeepSeek-V2): https://arxiv.org/abs/2405.04434
Ring Attention: https://arxiv.org/abs/2310.01889
FlashAttention-2: https://arxiv.org/abs/2307.08691
On-Device AI and Quantization
GPTQ: Post-Training Quantization: https://arxiv.org/abs/2210.17323
AWQ: Activation-aware Weight Quantization: https://arxiv.org/abs/2306.00978
KV Cache Compression: https://arxiv.org/abs/2405.12981
Google LiteRT: https://ai.google.dev/edge/litert
Gemma 3n: https://ai.google.dev/gemma/docs/gemma-3n
Reasoning and Agentic AI
DeepSeek-R1: https://arxiv.org/abs/2501.12948
ReAct: Reasoning and Acting in Language Models: https://arxiv.org/abs/
2210.03629
Fault Tolerance and Elastic Training
PyTorch Elastic: https://pytorch.org/docs/stable/elastic/run.html
TorchSnapshot: https://pytorch.org/torchsnapshot/
Federated Learning
FedAvg: Communication-Efficient Learning from Decentralized Data: https://
arxiv.org/abs/1602.05629
FedProx: Federated Optimization in Heterogeneous Networks: https://arxiv.org/
abs/1812.06127
SCAFFOLD: Stochastic Controlled Averaging: https://arxiv.org/abs/1910.06378
Secure Aggregation for Privacy-Preserving ML: https://eprint.iacr.org/2017/281
Flower Framework: https://flower.ai/
NVIDIA FLARE: https://github.com/NVIDIA/NVFlare
FedIT: Federated Instruction Tuning of LLMs: https://arxiv.org/abs/2409.12568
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
• 
• 
• 
• 
• 
• 
Chapter 11
494

<!-- PDF page 532 -->

References
LMSYS/SGLang project updates. https://github.com/sgl-project/sglang, https://
lmsys.org/blog/
LatentMoE: Toward Optimal Accuracy per FLOP. https://arxiv.org/abs/2601.18089
MoSE: Mixture of Slimmable Experts. https://arxiv.org/abs/2602.06154
Elastic MoE: Inference-Time Expert Scaling. https://arxiv.org/abs/2501.03140
ReMoE: Fully Differentiable Mixture-of-Experts with ReLU Routing. https://
arxiv.org/abs/2412.14711
GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers.
https://arxiv.org/abs/2210.17323
AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration.
https://arxiv.org/abs/2306.00978
Fast Inference from Transformers via Speculative Decoding. https://arxiv.org/abs/
2211.17192
Ring Attention with Blockwise Transformers for Near-Infinite Context. https://
arxiv.org/abs/2310.01889
Communication-Efficient Learning of Deep Networks from Decentralized Data.
https://arxiv.org/abs/1602.05629
NVIDIA FLARE: Federated Learning Application Runtime Environment. https://
github.com/NVIDIA/NVFlare
Federated Optimization in Heterogeneous Networks. https://arxiv.org/abs/
1812.06127
SCAFFOLD: Stochastic Controlled Averaging for Federated Learning. https://
arxiv.org/abs/1910.06378
Practical Secure Aggregation for Privacy-Preserving Machine Learning. https://
eprint.iacr.org/2017/281
Federated Instruction Tuning of LLMs with Domain Coverage Augmentation. https://
arxiv.org/abs/2409.12568
Flower: A Friendly Federated Learning Framework. https://flower.ai/
1. 
2. 
3. 
4. 
5. 
6. 
7. 
8. 
9. 
10. 
11. 
12. 
13. 
14. 
15. 
16. 
495
The Evolving Landscape of Distributed AI

<!-- PDF page 533 -->

DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.
https://arxiv.org/abs/2501.12948
Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed
Training. https://arxiv.org/abs/1712.01887
Exercises
Multiple choice questions
What is the primary advantage of MoE (Mixture of Experts) architectures? 
a) Faster training convergence b) Scales model capacity without proportional compute
increase c) Eliminates the need for distributed training d) Reduces model size
In a typical MoE layer with 64 experts and top-2 routing, how many experts process
each token? 
a) 1 b) 2 c) 32 d) 64
What is the main bottleneck for on-device LLM inference on mobile devices? 
a) CPU compute b) Storage space c) Memory bandwidth d) Battery capacity
What does speculative decoding achieve in edge-cloud scenarios? 
a) Reduces model size b) Uses a small draft model to propose tokens verified by a larger
model c) Eliminates network latency d) Compresses gradients
At 100K GPU scale with 99.9% per-GPU reliability, approximately how many failures
occur per day? 
a) 1 b) 10 c) 100 d) 1000
What is the purpose of load balancing loss in MoE training? 
a) Reduce memory usage b) Encourage uniform expert utilization c) Speed up inference
d) Compress model weights
Which communication pattern is most expensive in expert parallelism? 
a) Broadcast b) Reduce c) All-to-all d) Gather
What does Ring Attention trade for reduced memory usage? 
a) Accuracy b) More communication rounds c) Larger batch sizes d) Fewer experts
Short answer questions
Explain why inference workloads now consume over 55% of AI infrastructure spending,
while training was dominant just a few years ago.
Describe the key difference between synchronous and asynchronous checkpointing,
and why async checkpointing matters at scale.
17. 
18. 
1. 
2. 
3. 
4. 
5. 
6. 
7. 
8. 
1. 
2. 
Chapter 11
496

<!-- PDF page 534 -->

A VLM (Vision-Language Model) uses cross-modal attention. Explain what this means
and one challenge in distributing it.
Compare top-k gradient sparsification with quantization for gradient compression.
What are the trade-offs?
Hands-on exercise
Implement basic MoE routing
Create a simple MoE router that:
Takes input tokens and routes them to top-k experts
Computes load balancing loss
Returns weighted expert outputs
Reference code/moe_layer.py for guidance. Test with 4 experts, top-2 routing, and measure
expert utilization across a batch of inputs.
Get this book's PDF version and more
Scan the QR code (or go to packtpub.com/unlock). Search for this book by name, confirm the
edition, and then follow the steps on the page.
Note: Keep your invoice handy. Purchases made directly from Packt don't require an invoice.
3. 
4. 
• 
• 
• 
497
The Evolving Landscape of Distributed AI

<!-- PDF page 535 -->




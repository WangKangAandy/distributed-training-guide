# Chapter 10: Distributed Benchmarking and Performance Optimization

> English source extracted from PDF pages 488-509.

<!-- PDF page 488 -->

10
Distributed Benchmarking and
Performance Optimization
Measuring and optimizing performance of distributed AI systems
If you can't measure it, you can't improve it.
Peter Drucker, Management Consultant and Author
The performance gap in distributed systems
You've 
idx_44abe6eebuilt the distributed AI system. DDP synchronizes gradients across your 8-GPU cluster.
FSDP shards your 70B parameter model across nodes. vLLM serves inference requests with
continuous batching. The production stack from Chapter 9 routes traffic to the right model
instances. Everything works—but is it working well?
This is the question that separates functional systems from optimized ones. A training run that
completes is not the same as a training run that efficiently utilizes your $100,000 worth of
GPUs. An inference endpoint that returns responses is not the same as one that meets your
200ms P99 latency SLA. The difference between "working" and "working well" can mean days
of wasted training time, violated service agreements, and unnecessary cloud costs.
Consider this scenario: your team trains a model on 64 GPUs across 8 nodes. The training
completes, the model performs well on benchmarks, and everyone celebrates. But hidden in
the logs is a troubling pattern—GPU utilization hovers around 45%, and scaling efficiency from
8 to 64 GPUs is only 52%. You're paying for 64 GPUs but getting the effective compute of 33.
Over a two-week run (336 hours per GPU), the idle 48% of that fleet is roughly 31 GPU-

<!-- PDF page 489 -->

equivalents of wasted time—on the order of $50,000 at typical cloud rates of $4–5 per GPU-
hour.
This chapter teaches you to find and fix these hidden inefficiencies. We'll cover the complete
benchmarking lifecycle: the metrics that actually matter for distributed systems, profiling tools
that reveal where time goes, accuracy evaluation to ensure optimizations don't degrade model
quality, network diagnostics for communication bottlenecks, and scaling analysis to
understand your system's limits. By the end, you'll have the skills to systematically identify
performance bottlenecks, make data-driven optimization decisions, and validate that your
distributed systems are running at peak efficiency.
Why benchmarking matters
Benchmarking
idx_23abb08d a single-GPU training loop is straightforward: time the forward pass, backward
pass, and optimizer step. The numbers are reproducible, the methodology is simple, and the
results are actionable. Distributed systems, however, introduce a fundamentally different
challenge.
When you scale from one GPU to eight, you're not simply running eight copies of the same
workload. Those eight GPUs must synchronize gradients after every backward pass, coordinate
memory allocations to avoid fragmentation, and communicate over networks with varying
bandwidths and latencies. Each of these coordination points introduces overhead that doesn't
exist in single-device training. A 10% inefficiency in gradient synchronization might seem
negligible in a single training step, but over a two-week training run, it compounds to days of
wasted GPU time.
The challenge is compounded by the fact that distributed system performance depends on
factors that are invisible to simple timing measurements. Network topology affects AllReduce
performance. Memory fragmentation affects batch size. Data loading throughput affects GPU
utilization. Without systematic benchmarking that accounts for these factors, optimization
efforts become guesswork.
The consequences of inadequate benchmarking manifest in several ways:
Suboptimal technology selection: A team evaluates
idx_47655972 vLLM and SGLang using
benchmarks with fixed-length prompts. vLLM wins by a small margin. In production,
however, request lengths vary dramatically—some prompts are 50 tokens, others are
5,000. SGLang's radix attention provides 40% better throughput for this workload. The
benchmark methodology failed to capture production reality.
Resource over-provisioning: Without accurate scaling efficiency measurements,
capacity planning relies on conservative estimates. Teams provision twice the
• 
• 
Chapter 10
452

<!-- PDF page 490 -->

hardware they need "to be safe," doubling infrastructure costs without improving
performance.
Unidentified bottlenecks: A training job runs for two weeks on 64 GPUs. Post-hoc
analysis reveals that GPU utilization averaged only 45%—data loading was the
bottleneck, not compute. A $50 SSD upgrade would have saved 10,000 in wasted GPU
time.
Production SLA violations: An inference service passes load testing with synthetic
prompts averaging 100 tokens. In production, real user queries include long documents
that trigger different code paths. P99 latency spikes to 500ms—2.5x the promised SLA.
This chapter establishes systematic, reproducible measurement practices that address these
challenges. We begin with the metrics that matter for distributed systems, then progress
through profiling tools, accuracy evaluation, network diagnostics, and scaling analysis.
Benchmarking fundamentals
Before diving into specific tools, let's establish the foundational concepts that apply to all
distributed AI benchmarking—whether for
idx_060167d6 training or inference.
Understanding percentile latencies
For any performance measurement, percentile
idx_b459a9ab latencies matter more than averages. The P50
(median) represents typical 
idx_e59243f5behavior, P95 is often the SLA target, and P99 captures worst-case
performance that affects user experience. A system with 80ms average latency but 500ms P99
creates frustrated users—those slow requests matter.
Efficiency metrics
Raw performance numbers tell only
idx_b85235c7 part of the story. A system that processes 10,000 samples
per second sounds impressive—until you learn it requires 64 GPUs to achieve that throughput.
Efficiency metricsidx_18868335 bridge this gap.
• 
• 
Why P99 Matters More Than Average
Average latency can be misleading. Consider two systems: System A has 100ms average
latency with all requests between 90-110ms. System B has 80ms average latency, but
5% of requests take 500ms. System B has better average latency but worse user
experience—those 5% of slow requests create frustrated users and potential timeouts.
Always report P95 and P99 alongside averages.
Note
453
Distributed Benchmarking and Performance Optimization

<!-- PDF page 491 -->

Scaling Efficiency answers 
idx_f7fc60dda fundamental question: when you double your hardware, do you
double your performance? If 8 GPUs deliver only 6.5x throughput instead of 8x, your scaling
efficiency is 81.25%—meaning nearly 20% of your additional hardware investment is lost to
coordination costs.
Memory Efficiency measures 
idx_0d33a46ehow effectively you utilize GPU memory. Memory
fragmentation can leave you with 20GB "free," yet unable to allocate a 10GB tensor because
that free space is scattered across non-contiguous regions.
Cost per Token/Sample translates technical metrics into business reality. This metric
combines performance measurements with actual 
idx_b94c406binfrastructure costs—cloud instance
pricing, electricity consumption, cooling requirements—to answer the question that
ultimately matters: how much does each unit of useful work cost?
Benchmarking methodology
Rigorous methodology separates 
idx_4314c2f6meaningful benchmarks from noise. Three critical practices
apply to both training and inference:
Warmup before measurement. CUDA operations are lazily compiled—the first execution
triggers JIT compilation, memory allocation, and cache population. Run enough warmup
iterations that timings stabilize: roughly 5–10 for standard eager PyTorch, or 20–50 when 
torch.compile or CUDA graphs spend early steps on capture and compilation. Start the timer
only after warmup, with torch.cuda.synchronize() completing before you record the start
time.
Measure multiple iterations with statistics. A single measurement tells you almost nothing.
Performance varies due to thermal throttling, background processes, memory fragmentation,
and network congestion. Run at least 100 iterations and report mean, standard deviation, and
percentiles.
Isolate what you're measuring. Pre-load your data, call torch.cuda.synchronize() before
starting the timer, and call it again before stopping. The synchronization ensures all GPU
operations have completed, not just been queued.
See code/benchmark_warmup.py for a complete implementation demonstrating proper
warmup, synchronization, and statistics reporting.
Training benchmarking
Training a 
idx_3b523d47distributed 
idx_e65a7d74model involves a complex pipeline: data loading, forward pass,
backward pass, gradient synchronization, and optimizer updates. Each component contributes
to overall training time, and bottlenecks can hide in any of them. Effective training
Chapter 10
454

<!-- PDF page 492 -->

benchmarking requires measuring each phase separately to identify where optimization efforts
should focus.
Key training metrics
Samples per Second is your
idx_cad0bfbb primary training throughput metric—the number of training
samples processed per second across all GPUs. This directly determines how long training
takes: if you process 1,000 samples/second and have 1 million samples per epoch, each epoch
takes ~17 minutes.
GPU Utilization measures what percentage of time GPUs are actively computing versus
waiting. Low utilization (below 80%) often indicates bottlenecks elsewhere—data loading too
slow, communication blocking computation, or CPU preprocessing creating stalls.
Communication Overhead quantifies the hidden tax of distributed training. Every gradient
synchronization consumes time that could otherwise be spent on computation. In well-
optimized systems, communication overlaps with backward pass computation, hiding much of
this cost. In poorly configured systems, GPUs sit idle waiting for AllReduce operations to
complete.
Figure 10.1: Training iteration time breakdown by phase and GPU count
The figure above illustrates a common pattern in distributed training. On the left, absolute
iteration time drops as we add GPUs---from 155ms on a single GPU to 33ms on 16 GPUs. But the
right panel reveals the hidden cost: communication overhead grows from 0% (a single GPU has
nothing to synchronize) to 55% on 16 GPUs. At that point, more than half of each iteration is
spent on gradient synchronization rather than actual computation. This is why scaling
efficiency decreases---you're paying for 16 GPUs but the communication overhead means
455
Distributed Benchmarking and Performance Optimization

<!-- PDF page 493 -->

you're not getting 16x the throughput. Understanding this breakdown is the first step toward
optimization: if communication dominates, you might benefit from gradient compression,
larger batch sizes to amortize sync costs, or overlapping communication with computation.
PyTorch profiler
PyTorch's built-in profiler is your first tool for understanding training performance. It captures
CPU and CUDA operations, memory allocations, and can export traces for visualization.
Basic Usage:
The PyTorch profileridx_c4ad0e14 captures both CPU and CUDA operations, giving you a complete picture of
where time is spent. The key is labeling your code regions with record_function so you can
identify bottlenecks by phase. Key configuration options include:
activities: Specify CPU and CUDA to capture both host and device operations
record_shapes: Records tensor shapes, useful for understanding memory patterns
profile_memory: Tracks memory allocations and deallocations
with_stack: Captures Python call stacks for deeper debugging
The output table shows operations
idx_daaf677a sorted by total CUDA time. Look for operations consuming
disproportionate time—these are your optimization targets. The exported trace.json can be
viewed in chrome://tracing for detailed timeline analysis.
Advanced Profiling with Schedule:
For multi-iteration analysis, use a profiling schedule that handles warmup automatically. The
schedule parameters control the profiling lifecycle: wait skips cold start iterations, warmup runs
iterations without recording, active profiles the specified number of iterations, and repeat
cycles through this pattern multiple times. The tensorboard_trace_handler automatically
saves traces for visualization with TensorBoard.
See code/pytorch_profiler.py for complete implementations of both basic and scheduled
profiling.
NVIDIA Nsight Systems
For deeper analysis—especially of 
idx_a4353a09CUDA kernels and NCCL communication—NVIDIA Nsight
Systems provides system-level profiling that PyTorch's profiler can't match.
Command Line Usage:
# Profile training script
nsys profile --trace=cuda,nvtx,osrt \
    --output=training_profile.nsys-rep \
• 
• 
• 
• 
Chapter 10
456

<!-- PDF page 494 -->

python train.py
# Generate report
nsys stats --report gputrace training_profile.nsys-rep
Nsight captures GPU kernel execution time, memory transfer time (H2D, D2H), CUDA API calls,
synchronization points, and NCCL communication operations. This level of detail is essential
for diagnosing subtle performance issues like kernel launch overhead or suboptimal memory
access patterns.
Custom training benchmark
For systematic benchmarking
idx_d3d0cac3 across configurations, a custom benchmark class provides more
control than ad-hoc profiling. This class measures each training phase separately—data
loading, forward pass, backward pass, and optimizer step—enabling you to pinpoint exactly
where time is spent.
Why separate phase timing matters: If your backward pass takes 3x longer than your
forward pass, you might have inefficient gradient computation or memory fragmentation. If
data loading dominates, you need more DataLoader workers or faster storage. Without phase-
level breakdown, you're optimizing blind.
Interpreting the results: The returned stats dictionary contains mean, std, and percentiles
for each phase. If data_loading exceeds 10% of total time, increase DataLoader workers. If 
backward is more than 2x forward, check for gradient checkpointing opportunities or memory
fragmentation. High variance (large gap between mean and P99) indicates system instability—
investigate thermal throttling or competing processes.
See code/training_benchmark.py for the
idx_343b9960 complete TrainingBenchmark class
implementation.
When to Use Nsight vs PyTorch Profiler
Start with PyTorch Profiler for high-level analysis—it's easier to use and integrates with
TensorBoard. Move to Nsight Systems when you need to understand CUDA kernel
behavior, NCCL communication patterns, or system-level interactions. Nsight is also
essential when profiling custom CUDA kernels or debugging performance issues that
don't appear in PyTorch's view.
Note
457
Distributed Benchmarking and Performance Optimization

<!-- PDF page 495 -->

Measuring scaling efficiency
Scaling efficiency quantifies how well your
idx_99c42a46 system utilizes additional resources. Perfect linear
scaling (100% efficiency) means doubling GPUs doubles throughput, but communication
overhead makes this impossible in practice. Measuring scaling efficiency helps you decide
when adding more GPUs is cost-effective versus when you've hit diminishing returns.
Figure 10.2: Scaling efficiency: ideal vs. actual throughput and efficiency percentages
Interpreting Scaling Efficiency:
>90%: Excellent scaling—your system is well-optimized
70-90%: Good scaling—typical for well-tuned distributed training
50-70%: Moderate scaling—communication overhead is significant, investigate
network
<50%: Poor scaling—major bottleneck present, likely communication or data loading
Understanding your scaling efficiency helps with capacity planning. If you have 81% efficiency
at 8 GPUs, you can predict that 16 GPUs will provide roughly 13x throughput (not 16x), helping
you make informed hardware decisions.
See code/scaling_efficiency.py for functions to calculate and benchmark scaling efficiency.
Validating distributed training accuracy
Performance benchmarking
idx_05759d2c measures speed, but accuracy benchmarking measures
correctness—and both matter. A critical question for distributed training: does your
distributed setup produce the same model quality as single-GPU training?
• 
• 
• 
• 
Chapter 10
458

<!-- PDF page 496 -->

This isn't a theoretical concern. Bugs in gradient synchronization, different effective batch
sizes, or numerical precision issues can cause distributed training to converge to worse
solutions. The loss curves might look similar, but downstream task accuracy can be 8% lower.
Without systematic accuracy comparison, you'd never know.
The validation approach is straightforward: train the same model with identical
hyperparameters on both single-GPU and distributed setups, then compare accuracy on a
held-out test set. Use statistical significance tests—a 0.5% accuracy drop with p=0.3 is
probably noise, but a 0.5% drop with p=0.001 indicates a real problem that needs
investigation.
See code/accuracy_benchmark.py for
idx_a2a06f8e functions to compare centralized vs. distributed training
accuracy and test statistical significance.
Network and communication profiling
In distributed training, the network is 
idx_24f045b7often the bottleneck. A single slow link between nodes
can limit the entire system's performance. Understanding communication patterns and
diagnosing network issues is essential for scaling efficiently.
Figure 10.3: Ring AllReduce pattern and multi-node bandwidth hierarchy
The bandwidth hierarchy matters enormously: NVLink between GPUs on the same node
provides ~600 GB/s, InfiniBand between nodes provides ~200 GB/s, and Ethernet provides
only ~12.5 GB/s (100 Gbps). Communication patterns that cross these boundaries pay
significant latency penalties.
459
Distributed Benchmarking and Performance Optimization

<!-- PDF page 497 -->

Before diving into NCCL-specific profiling, use standard network tools to establish baseline
connectivity. iftop shows real-time traffic per connection, nload displays bandwidth graphs,
and iperf3 measures raw TCP bandwidth between nodes. If iperf3 shows 100 Gbps but your
training only achieves 20 Gbps effective bandwidth, the bottleneck is in your communication
pattern, not the network hardware.
AllReduce is the 
idx_a0bef4c5dominant communication 
idx_ef2a2daboperation in distributed training—it synchronizes
gradients across all GPUs. Testing AllReduce bandwidth separately from training helps isolate
network issues from compute issues. Small messages have high overhead (latency-bound),
while large messages approach peak bandwidth (bandwidth-bound). If your large-message
bandwidth is significantly below hardware specs, check for topology issues or NCCL
configuration problems.
See code/network_diagnostics.py for AllReduce bandwidth tests and communication
overhead analysis functions.
Scaling bottleneck analysis
Once you know your scaling efficiency is 
idx_d2b17392poor, the next step is identifying why. Amdahl's Law
provides the theoretical limit: even with infinite processors, speedup is bounded by the serial
portion of your workload. With 10% serial work, even infinite GPUs can only provide 10×
speedup.
Common bottleneck patterns include:
Data loading not scaling: Your DataLoader can't keep up with multiple GPUs.
Increase num_workers or use faster storage.
High communication overhead: Network is the bottleneck. Consider gradient
compression, larger batch sizes, or better interconnect.
Low GPU utilization: GPUs are waiting for something—usually data or
synchronization.
Once identified, apply the appropriate fix. DDP uses gradient bucketing to overlap backward
computation with gradient synchronization—start with 25MB buckets and tune based on
profiling. For data loading, set num_workers to 2-4x your CPU cores per GPU with 
pin_memory=True. If communication overhead is high, gradient accumulation reduces
synchronization frequency by accumulating over multiple micro-batches.
See code/scaling_bottlenecks.py for Amdahl's Law calculations, bottleneck analysis
functions, and optimization strategy implementations.
• 
• 
• 
Chapter 10
460

<!-- PDF page 498 -->

Inference benchmarking
Inference benchmarking 
idx_0ef5a2c9presents different
idx_198185ad challenges than training. Request patterns are
variable, caching effects matter, and tail latency requirements are strict. A training job that's
10% slower is annoying; an inference endpoint that violates P99 SLA loses customers.
Key inference metrics
LLM inference has its own 
idx_e797a3c7vocabulary of metrics that capture the unique characteristics of
autoregressive generation. Understanding these metrics and their relationships is essential for
effective benchmarking.
Figure 10.4: Overview of LLM inference performance metrics
Optimizing Multi-Node Training Clusters
To improve scaling efficiency (e.g., from 52% to 80%), follow a systematic diagnostic
process: (1) profile communication vs compute time, (2) check data loading
throughput, (3) measure GPU utilization, (4) test network bandwidth between nodes.
Common fixes map to specific bottlenecks: communication bottleneck → enable
gradient compression and optimize bucket size; data loading bottleneck → increase 
num_workers and use pin_memory=True; compute bottleneck → check for CPU-GPU
synchronization points that serialize execution.
Note
461
Distributed Benchmarking and Performance Optimization

<!-- PDF page 499 -->

Tokens per Second (TPS) measures
idx_9f3085f6 generation throughput. Total TPS per system 
idx_26713ea1accounts for
all concurrent requests—as concurrency increases, total TPS increases until GPU compute
saturates, then may decrease due to memory pressure.
Figure 10.5: TPS timeline showing concurrent request throughput
Requests per Second (RPS) captures idx_17d795c9 the full request lifecycle, including queuing and routing.
Unlike TPS, this metric reflects actual API capacity.
End-to-End Request Latency (e2e_latency) is 
idx_a725eb13the total time from submitting a query to
receiving the complete response, capturing tokenization, prefill, all token generation, and
detokenization.
Figure 10.6: End-to-end request latency pipeline
Time to First Token (TTFT) measures how long until the first token appears. Users perceive
this as "response time." TTFT includes tokenization, the prefill phase (processing the entire
input prompt), generating the first 
idx_bbc6a350token, and
idx_5a3efa64 de-tokenization.
Chapter 10
462

<!-- PDF page 500 -->

Figure 10.7: TTFT pipeline from input to first output token
Inter-token Latency (ITL), also called 
idx_02b3fe58Time per Output Token (TPOT), is the average time
between consecutive tokens. This
idx_ae33e2ec determines the perceived "typing speed" of streaming
responses:
Figure 10.8: ITL pipeline showing output token generation
The relationship between these metrics determines what you should optimize:
e2e_latency = TTFT + (output_tokens - 1) × ITL
For short outputs (10-20 tokens), TTFT dominates—optimizing prefill and KV cache
initialization matters most. For long outputs (hundreds of tokens), ITL dominates—memory
bandwidth and decode efficiency become critical. For streaming applications, users perceive
TTFT as "response time" and ITL as "typing speed," so both require attention.
463
Distributed Benchmarking and Performance Optimization

<!-- PDF page 501 -->

Understanding the distribution of latencies is essential for setting realistic SLAs. Figure 10.9
shows a typical latency distribution with both a histogram and CDF. The CDF makes it easy to
read percentile values directly: P50 where it crosses 50%, P95
idx_55408071 at 95%, P99 at 99%.
Figure 10.9: Latency distribution histogram and CDF with percentile markers
Benchmarking tools: genai-bench
The simplest approach to
idx_b5620aa3 inference benchmarking—sending identical requests in a loop—
misses the complexity of real-world traffic. Production users send prompts ranging from 10
tokens to 10,000 tokens. Load fluctuates from quiet periods with single requests to bursts of
hundreds of concurrent users. A benchmark that only tests fixed-length prompts at constant
concurrency reveals little about how your system will behave when it matters most.
genai-bench[1] addresses idx_0e2b96efthis gap by supporting configurable traffic patterns that mirror
production workloads. Rather than sending identical requests, it generates realistic
distributions of prompt lengths.
Performance vs Accuracy Benchmarking
This section covers performance benchmarking using 
idx_2972773dtools like genai-bench, which
measures engineering metrics (throughput, latency, scaling). This is distinct 
idx_ec7d6583from 
accuracy benchmarking tools like GenAI-Bench
idx_7e50fef7 for text-to-visual evaluation
(https://linzhiqiu.github.io/papers/genai_bench/) that measure model
output quality. We cover accuracy benchmarking in the next section.
Note
Chapter 10
464

<!-- PDF page 502 -->

The tool uses traffic scenarios to define request distributions. D(100,100) sends deterministic
requests with exactly 100 input and 100 output tokens—useful for controlled comparisons.
D(512,512) tests longer contexts. For realistic benchmarking, you'll want to test a matrix of
scenarios: low concurrency with short context establishes baseline latency without batching
effects; high concurrency with short context reveals how well your system batches requests;
any concurrency with long context exposes memory pressure and KV cache behavior. When
latency increases non-linearly as context length grows, you've found a memory bandwidth
bottleneck.
Installation is straightforward:
pip install genai-bench
See code/genai_bench_example.py for complete examples of running genai-bench
programmatically, including single benchmarks, test matrices, and result analysis.
Custom inference benchmarks
For scenarios where genai-bench 
idx_3c0c0373doesn't fit—custom models, non-standard APIs, or metrics
specific to your application—building a custom benchmark provides the control you need. The
key is measuring what matters for your use case while following the same rigorous
methodology: warmup, multiple iterations, proper synchronization, and statistical reporting.
Custom benchmarks are particularly valuable for CI/CD integration. You can define
performance gates that fail builds when latency regresses or track metrics over time to catch
gradual degradation before it affects users.
Cold start vs warm performance
The first request after loading a model behaves 
idx_9246ae2dvery differently from subsequent requests.
CUDA kernels must be JIT-compiled, memory must be allocated, and caches must be
populated. Cold-start latency is often 3–5× warm decode for small models (1–3B), roughly 16×
for mid-size LLMs where kernel compilation and cache fill dominate, and 50× or more for 70B+
checkpoints that take minutes to load from disk.
This matters enormously for autoscaling. If cold starts take 30 seconds but warm requests
complete in 100 milliseconds, aggressive scale-down policies create a trap: you save money by
terminating idle instances, but when traffic returns, users experience 30-second delays while
new instances warm up. The solution is benchmarking both cold and warm performance, then
using that data to configure autoscaler minimum instances. Keep enough warm instances
running to handle baseline traffic without triggering cold starts.
465
Distributed Benchmarking and Performance Optimization

<!-- PDF page 503 -->

Reasoning and multi-step models
Traditional benchmarks
idx_57fb1706 measure single request-response cycles, but reasoning models—
chain-of-thought systems, tool-augmented LLMs, multi-step agents—require a different
approach. A single user interaction might involve multiple model calls, external API requests,
database queries, and retrieval operations. Measuring idx_ad25ab3eonly the model inference time misses
most of the picture.
Effective benchmarking of reasoning systems requires decomposing latency into its
components. Per-step latency (TTFT and ITL for each reasoning step) identifies which steps are
slow. End-to-end session latency captures the total user-perceived delay. Most importantly,
separating local generation time from external calls reveals where optimization efforts should
focus.
In agentic workflows, a surprising pattern often emerges: 60% or more of total latency comes
from external calls—tool invocations, API requests, database queries—not from model
inference. Optimizing the model provides minimal benefit when users are actually waiting for
a slow API response. The benchmark data tell you whether to optimize the model, parallelize
tool calls, or cache external results.
See code/inference_benchmark.py for complete implementations of custom inference
benchmarking, cold start measurement, and reasoning session analysis.
Validating inference accuracy
Speed means nothing if the output is 
idx_5338642dwrong. Inference optimizations—quantization, different
serving engines, batching strategies—can subtly degrade output quality in ways that aren't
obvious without systematic evaluation.
Consider quantization: INT8 quantization might improve throughput by 2x, but if accuracy on
math problems drops 15%, you've made a bad trade. Different serving engines can produce
different outputs for the same prompt due to implementation differences in sampling or
numerical precision. One might be correct while the other has a bug. Without accuracy
benchmarking, these regressions reach production undetected.
The standard approach uses established benchmarks and metrics. For text generation, BLEU
and ROUGE measure n-gram overlap with reference text, while BERTScore captures semantic
similarity. For task-specific evaluation, use classification accuracy, F1 score, exact match (for
QA), or Pass@k (for code generation). Standard benchmarks like GLUE/SuperGLUE, MMLU,
HumanEval, and HELM provide consistent evaluation across models and configurations.
When comparing a quantized model to its full-precision baseline, or comparing outputs from
different serving engines, statistical significance matters. A 0.5% accuracy drop with p=0.3 is
probably noise. A 0.5% drop with p=0.001 indicates a real regression that needs attention.
Chapter 10
466

<!-- PDF page 504 -->

See code/accuracy_benchmark.py for
idx_b1d0dc28 functions to evaluate quantization impact and test
statistical significance.
Summary
This chapter has equipped you with the tools and techniques to systematically benchmark and
optimize distributed AI systems. The key takeaways are:
Methodology matters: Proper warmup, multiple runs, and variance analysis separate
meaningful benchmarks from noise
Right tools for the job: PyTorch Profiler and Nsight for training; genai-bench for
inference; GLUE, MMLU, and HumanEval for accuracy
Dual benchmarking: Both performance (speed, throughput) and accuracy (quality,
correctness) must be measured—optimizations that degrade accuracy are not
optimizations
Network is often the bottleneck: Communication overhead grows with scale. Profile
it, understand it, optimize it.
Scaling has limits: Amdahl's Law sets theoretical bounds. Measure your scaling
efficiency to understand where you stand.
Reproducibility enables progress: Document everything. Version control benchmark
scripts. Fix random seeds.
Skills you've gained:
Design reproducible benchmark experiments with proper warm-up and measurement
Profile training workloads using PyTorch Profiler and Nsight Systems
Benchmark inference systems using genai-bench with realistic traffic patterns
Evaluate model accuracy using standard benchmarks
Comparing Inference Engines
When choosing between inference engines (vLLM, SGLang, TensorRT-LLM), define
your metrics first: throughput, latency percentiles (P50/P95/P99), and memory usage.
Create a realistic workload using production request patterns, run benchmarks with
genai-bench for consistency, then analyze tradeoffs. Higher throughput often comes
with higher memory usage; lower latency may sacrifice batching efficiency. The "best"
engine depends on your specific constraints.
Note
1. 
2. 
3. 
4. 
5. 
6. 
• 
• 
• 
• 
467
Distributed Benchmarking and Performance Optimization

<!-- PDF page 505 -->

Diagnose network bottlenecks using communication profiling
Calculate and interpret scaling efficiency
Effective benchmarking is the foundation of performance optimization. Without accurate
measurements, optimization efforts are blind guesses. The techniques in this chapter provide
the visibility needed to make data-driven decisions about your distributed AI systems.
Throughout this book, we've covered the current state of distributed AI: DDP and FSDP for
training, vLLM and SGLang for inference, Slurm for job scheduling, and production serving
stacks. But the field is rapidly evolving. The final chapter explores emerging trends and future
directions: MoE scaling, hybrid edge-cloud architectures, advanced parallelism strategies, and
cost optimization techniques. Understanding where the field is heading will help you position
yourself for the next wave of distributed AI innovations.
Code summary
torch.profiler: PyTorch profiler for performance analysis
torch.utils.benchmark: PyTorch benchmarking utilities
nvidia‑ml‑py: Python library for GPU monitoring
psutil: System and process utilities for resource monitoring
mlperf_logging: MLPerf logging utilities for standardized benchmarks
tensorboard: TensorBoard for visualization of training metrics
wandb: Weights & Biases for experiment tracking
py‑spy: Sampling profiler for Python applications
nsys: NVIDIA Nsight Systems for system-level profiling
ncu: NVIDIA Nsight Compute for kernel-level profiling
Useful links
Performance Benchmarking Tools
genai-bench: https://github.com/sgl-project/genai-bench
PyTorch Profiler: https://pytorch.org/tutorials/recipes/recipes/
profiler_recipe.html
NVIDIA Nsight Systems: https://developer.nvidia.com/nsight-systems
NVIDIA GenAI-Perf: https://docs.nvidia.com/deeplearning/triton-inference-
server/user-guide/docs/perf_analyzer/genai-perf/README.html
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
Chapter 10
468

<!-- PDF page 506 -->

NVIDIA NIM Benchmarking: https://docs.nvidia.com/nim/benchmarking/llm/
latest/index.html
IBM FMWork: https://github.com/IBM/fmwork
Accuracy Benchmarking
GLUE Benchmark: https://gluebenchmark.com/
MMLU Benchmark: https://github.com/hendrycks/test
HumanEval (Code Generation): https://github.com/openai/human-eval
HELM (Holistic Evaluation): https://crfm.stanford.edu/helm/
Hugging Face Evaluate: https://huggingface.co/docs/evaluate/
GenAI-Bench (Text-to-Visual): https://linzhiqiu.github.io/papers/genai_bench/
NVIDIA NeMo Evaluator: https://github.com/NVIDIA-NeMo/Evaluator
Papers and Standards
MLPerf Inference Benchmark: https://arxiv.org/abs/1911.02549
LLM-Inference-Bench: https://arxiv.org/abs/2411.00136
MLCommons: https://mlcommons.org/
Reference
genai-bench: LLM inference benchmark from the SGLang project with configurable
input/output length distributions. https://github.com/sgl-project/genai-bench
Exercises
Multiple choice questions
1. What is the primary purpose of warmup iterations in benchmarking?
A) To increase the total benchmark runtime B) To eliminate cold-start effects like JIT
compilation and cache warming C) To reduce GPU memory usage D) To test error handling
code paths
2. When measuring Time to First Token (TTFT), which phases are included?
A) Only the model forward pass B) Tokenization, prefill computation, and first token
generation C) All token generation including the final token D) Only network latency
3. A distributed training job shows 85% scaling efficiency at 8 GPUs. What does this
mean?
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
1. 
469
Distributed Benchmarking and Performance Optimization

<!-- PDF page 507 -->

A) 85% of GPU memory is utilized B) The job achieves 85% of ideal linear speedup (6.8x instead
of 8x) C) 85% of time is spent on computation D) 15% of gradients are dropped
4. Which metric best captures user-perceived responsiveness in a streaming LLM
application?
A) Tokens Per Second (TPS) B) End-to-End Latency (E2E) C) Time to First Token (TTFT) D)
GPU Utilization
5. In PyTorch Profiler output, which operations indicate communication overhead?
A) aten::matmul and aten::linear B) nccl:all_reduce and nccl:all_gather C) aten::relu
and aten::gelu D) cuda::memcpy only
6. What does Amdahl's Law predict about scaling efficiency?
A) Linear scaling is always achievable with more GPUs B) Sequential portions of code limit
maximum speedup regardless of parallelization C) Communication overhead decreases with
more GPUs D) Memory usage scales linearly with GPU count
7. When benchmarking inference throughput, why is it important to test with varying
concurrency levels?
A) To find the maximum batch size B) To identify the saturation point where adding more
requests doesn't increase throughput C) To measure cold start latency D) To test model
accuracy
8. Which approach correctly measures communication time separately from
computation in DDP training?
A) Measure total training time and divide by number of GPUs B) Use 
torch.cuda.synchronize() before and after gradient synchronization C) Count the number of
parameters in the model D) Measure only the forward pass time
9. What is the relationship between Inter-token Latency (ITL) and Time Per Output
Token (TPOT)?
A) ITL measures the first token, TPOT measures subsequent tokens B) They measure the same
thing - the time between consecutive output tokens C) ITL is for training, TPOT is for inference
D) TPOT includes network latency, ITL does not
10. When comparing model accuracy between distributed and single-GPU training, what
indicates a problem?
A) Identical loss curves B) Statistically significant accuracy degradation beyond expected
variance C) Faster convergence with more GPUs D) Lower memory usage per GPU
Chapter 10
470

<!-- PDF page 508 -->

11. Which percentile metric is most important for SLA compliance in production
inference?
A) P50 (median) latency B) P95 or P99 latency C) Average latency D) Minimum latency
12. What is the correct formula for scaling efficiency?
A) efficiency = throughput_N / throughput_1 B) efficiency = (throughput_N × N) /
throughput_1 C) efficiency = throughput_N / (throughput_1 × N) D) efficiency = N /
throughput_N
13. When profiling network communication, what does nvidia‑smi topo ‑m show?
A) GPU memory usage B) GPU interconnect topology (NVLink, PCIe connections) C) Network
bandwidth usage D) CUDA kernel execution times
14. Why should benchmarks be run multiple times with statistical analysis?
A) To increase total runtime B) To account for variance and ensure reproducible, statistically
significant results C) To warm up the GPU D) To test different model configurations
Short answer questions
Explain why communication overhead typically increases as you scale to more GPUs in
distributed training.
A benchmark shows P50 latency of 50ms and P99 latency of 500ms. What does this
distribution suggest about the system's behavior?
Describe two ways to reduce communication overhead in distributed training without
changing the model architecture.
Why might a quantized model (INT8) show different accuracy on different inference
engines (vLLM vs SGLang) even with the same weights?
What is the difference between "samples per second" in training benchmarks and
"tokens per second" in inference benchmarks?
Answer Key
B - Warmup eliminates cold-start effects
B - TTFT includes tokenization through first token generation
B - 85% of ideal linear speedup
C - TTFT captures initial responsiveness
B - NCCL operations indicate communication
B - Sequential code limits maximum speedup
1. 
2. 
3. 
4. 
5. 
1. 
2. 
3. 
4. 
5. 
6. 
471
Distributed Benchmarking and Performance Optimization

<!-- PDF page 509 -->

B - Find throughput saturation point
B - Use synchronization barriers for accurate timing
B - Both measure time between consecutive tokens
B - Statistically significant accuracy degradation
B - P95/P99 for SLA compliance
C - efficiency = throughput_N / (throughput_1 × N)
B - GPU interconnect topology
B - Statistical significance and reproducibility
Short Answer Guidelines:
More GPUs means more gradient synchronization across more nodes, increasing
AllReduce communication volume and potentially crossing slower interconnects (PCIe
vs NVLink).
High P99/P50 ratio (10x) indicates tail latency issues - most requests are fast but some
experience significant delays, possibly due to garbage collection, resource contention,
or cold cache effects.
Gradient accumulation (fewer sync points), gradient compression (reduced data
volume), overlapping communication with computation, using faster interconnects.
Different quantization implementations, kernel optimizations, and numerical
precision handling can cause slight accuracy variations even with identical weights.
Samples/second measures complete training examples processed; tokens/second
measures individual token generation rate, which varies with sequence length and
batching.
Expected learning outcomes
After completing these exercises, you should be able to:
Understand key benchmarking concepts and their practical implications
Interpret benchmark metrics correctly (TTFT, ITL, TPS, scaling efficiency)
Identify common pitfalls in distributed system benchmarking
Analyze profiling output to diagnose performance bottlenecks
Apply statistical thinking to benchmark results
7. 
8. 
9. 
10. 
11. 
12. 
13. 
14. 
1. 
2. 
3. 
4. 
5. 
• 
• 
• 
• 
• 
Chapter 10
472


# Chapter 2: GPU Hardware, Networking, and Parallelism Strategies

> English source extracted from PDF pages 94-147.

<!-- PDF page 94 -->

2
GPU Hardware, Networking, and
Parallelism Strategies
Understanding hardware topology and parallelism strategies for distributed AI
The innovation isn't just about chips, it's about the entire stack.
Jensen Huang
Computational power: AI clusters and metrics
In Chapter 1, we established why distributed AI is essential—models have grown beyond
single-GPU capacity, and the computational gap between model requirements and hardware
capabilities continues to widen. Now we need to understand the hardware foundation that
makes distributed training possible. Before diving into GPU specifics, let's step back and
understand what we're really building: AI clusters that deliver massive computational power.
The numbers matter here—when you're training a 70B parameter model, you're not just using
a few GPUs. You're orchestrating hundreds or thousands of them, and the way they're
connected determines whether your training job finishes in days or weeks.
What is computational power?
Computational power, or 
idx_5ed5c138compute capacity, measures how many operations a system can
perform per second. For AI workloads, we care about floating-point operations per second
(FLOPS). Theidx_d732d333 scale is exponential: a single modern GPU like the H200 delivers around 1,000
TFLOPS (teraFLOPS, or 1012 operations per second) for FP16 operations. A cluster with 1000
such GPUs gives you roughly 1,000 PFLOPS (petaFLOPS, 1015 operations per second), or 1

<!-- PDF page 95 -->

EFLOPS (exaFLOPS, 1018 operations per second): 1000 GPUs × 1000 TFLOPS = 106 TFLOPS =
1000 PFLOPS = 1 EFLOPS.
But here's the thing: raw
idx_eede3307 FLOPS numbers don't tell the whole story. Peak throughput depends
on precision—FP64 for traditional HPC, FP32 as a training baseline, FP16/BF16 for modern AI
training, FP8 and lower for inference and quantization (see the precision-format table in 
Chapter 1). When someone says "this cluster delivers 500 PFLOPS," ask at what precision: an
HPC cluster might quote FP64, while an AI cluster quotes FP16 or BF16. The same hardware can
show very different numbers depending on which format you measure.
The growth in computational 
idx_31a51e12demand for AI has been staggering. Large language models
require computational resources that grow by orders of magnitude over a few years, depending
on workload and model scaling, while hardware capabilities grow only about 3x in the same
period. This gap is why distributed training isn't optional—it's the only way to train modern
models in reasonable time.
As shown in Figure 2.1, model memory requirements have grown exponentially while single-
GPU memory capacity has increased more gradually. This widening gap makes distributed
training not just beneficial, but essential for training modern large-scale models within
reasonable timeframes [1].
Figure 2.1: GPU Memory Capacity vs. Model Memory Requirements
Chapter 2
58

<!-- PDF page 96 -->

Why clusters?
A single GPU, even a high-end one, isn't enough for modern AI workloads. A 70B parameter
model with FP16 weights takes about 140 GB just to store the model. Add gradients, optimizer
states, and activations, and you're looking at 500+ GB per training step. That's beyond what
any single GPU can hold.
A cluster is a group
idx_ddf3c286 of computers (nodes) connected by high-speed networks, working
together as a single system. Each node typically has multiple GPUs, CPUs, memory, and
storage. The key insight is that by coordinating work across many nodes, you can:
Scale memory: Distribute
idx_62ba57d0 model parameters, gradients, and optimizer states across
GPUs
Scale compute: Process
idx_c4a78809 larger batches or train faster by parallelizing work
Scale storage: Handle 
idx_7a39418cdatasets that don't fit on a single machine
Figure 2.2: AI Cluster
As illustrated in Figure 2.2, an AI cluster consists of multiple nodes, each containing multiple
CPUs and GPUs (typically 8 GPUs per node in modern systems). Intra-node, GPUs are
connected via NVSwitch, providing all-to-all connectivity at NVLink speeds (300–900 GB/s per
GPU on Ampere–Hopper systems, up to 1.8 TB/s on Blackwell B200; all figures aggregate
bidirectional per GPU). Inter-node, GPUs communicate via high-speed networks such as
InfiniBand (200-400 Gb/s per link), enabling distributed training and inference across the
entire cluster. This architecture allows work to be coordinated across all available resources.
The cluster shown demonstrates how memory can be scaled by distributing model parameters,
gradients, and optimizer states across GPUs, while compute can be scaled by parallelizing
workloads across nodes. Each node operates as an independent server with its own CPUs,
memory, and storage, but the high-speed network connections (NVSwitch intra-node,
• 
• 
• 
59
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 97 -->

InfiniBand inter-node) allow them to work together as a unified system for large-scale AI
workloads.
Clusters 
idx_e13c0ca6aren't new—they've been used in high-performance computing (HPC) for decades.
What's different for AI is the communication patterns. HPC workloads often do large,
infrequent data exchanges. AI training does frequent, smaller exchanges (gradient
synchronization every step), which makes network bandwidth and latency critical. We will
discuss how to run distributed training jobs on SLURM-managed clusters in Chapter 8.
AI clusters: built for training and inference
An AI cluster is a
idx_228401e9 cluster specifically designed for AI workloads. Unlike general-purpose cloud
data centers that handle diverse workloads, AI clusters are optimized for the unique
characteristics of deep learning:
For training, AI clusters need:
High-bandwidth interconnects: Gradient 
idx_18103802synchronization happens every training
step. If communication is slow, GPUs sit idle waiting for gradients. NVLink (300-900
GB/s per GPU on Ampere–Hopper, up to 1.8 TB/s on Blackwell B200) intra-node and
InfiniBand (200-400 Gb/s per link) inter-node are standard.
Large aggregate memory: Model parameters, gradients, and optimizer states are
sharded across GPUs. A 70B model might need 8-16 GPUs just to fit in memory, even
with techniques like FSDP (see Chapter 4).
Fast storage: Training datasets are large (ImageNet is 150 GB, text datasets can be
terabytes). You need fast parallel filesystems or object storage inter-node, plus fast
local NVMe per node (see CPU pairing below).
For inference, the 
idx_97ca614arequirements shift (see Chapter 6 and Chapter 9):
Lower latency networking: While training cares about bandwidth, inference cares
about latency. Users expect responses in milliseconds, not seconds.
Efficient memory usage: KV caches for attention mechanisms can consume significant
memory. You need to balance cache size (for longer context) against memory limits.
Load balancing: Inference workloads are bursty. You need to route requests efficiently
across GPUs and handle traffic spikes.
The hardware topology—how GPUs connect intra-node and how nodes connect inter-node—
directly impacts what parallelism strategies work. A cluster where all GPUs are connected via
NVSwitch (all-to-all connectivity) can use tensor parallelism effectively. A cluster where GPUs
are only connected via PCIe will struggle with communication-heavy strategies.
• 
• 
• 
• 
• 
• 
Chapter 2
60

<!-- PDF page 98 -->

Key metrics for AI clusters
When you're evaluating or optimizing an AI cluster, you need concrete metrics. Raw FLOPS
numbers are marketing—what matters is how efficiently you
idx_d36a93fd use the hardware. Here are the
metrics that actually matter:
Model FLOPS Utilization (MFU) is the 
idx_84edc672most important metric for training efficiency. It
measures what percentage of peak hardware FLOPS you're actually using:
MFU = (Model FLOPs per iteration / Iteration time) / Peak FLOPS
MFU tells you if you're compute-bound or limited by something else. A well-optimized cluster
might achieve 40-60% MFU for large models. If MFU is low (say, 20%), you're likely hitting
memory bandwidth limits, communication bottlenecks, or inefficient kernel launches.
For a 70B parameter transformer model training on H100 GPUs, you might see:
Theoretical FLOPs per iteration: ~860 TFLOP (depends on batch size, sequence
length)
Iteration time: ~2.0 seconds
Actual FLOPS per second: ~860 TFLOP / 2.0 s ≈ 430 TFLOPS
Peak H100 FLOPS: ~989 TFLOPS (BF16)
MFU: 430/989 ≈ 43%
That puts you in the 40-60% range many teams aim for on large models. If MFU is much lower
(say, 20%), you're likely hitting memory bandwidth limits, communication overhead, or small
batch sizes that don't keep GPUs busy.
You can run the same check on your own training jobs. Start with how many tokens each step
touches—on one GPU that's usually microbatch size times sequence length; multiply by data-
parallel width if you want the whole cluster. For a dense transformer, a workable FLOP
estimate is about six times the parameter count per token (forward and backward combined)
[2]. Your trainer logs give you step time; divide those FLOPs by wall-clock seconds and by the
peak matmul rate from the datasheet at the precision you train in—BF16 or FP16 on an H100,
not the FP8 number on the marketing slide. The 70B walk-through above is just those pieces
plugged into one line.
Linear scaling measures
idx_d3e47447 how well performance scales with cluster size. The formula is:
Linear scaling = (Multi-GPU throughput) / (Single-GPU throughput × GPU count)
• 
• 
• 
• 
• 
61
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 99 -->

Perfect 
idx_3d3de4eescaling gives you 1.0 (100%). In practice, you'll see 0.7-0.9 for well-optimized clusters. If
scaling drops below 0.5, you have a communication bottleneck.
GPU utilization is 
idx_d3a1663asimpler—it's the percentage of time GPUs spend computing vs. waiting.
You can check it with:
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
High utilization (90%+) is good, but it doesn't tell you if you're using the right kernels or if
communication is blocking computation. MFU is more informative.
Communication efficiency measures
idx_c87a9750 how well you're using network bandwidth:
Communication efficiency = Actual bandwidth / Theoretical bandwidth
For InfiniBand HDR (200 Gb/s), you might achieve 180 Gb/s actual bandwidth, giving 90%
efficiency. If efficiency is low, you might have topology issues, packet loss, or suboptimal
communication patterns.
Throughput (samples per second or tokens per second) is what you care about for training
speed. There are two ways to 
idx_a5d4b25bmeasure it:
Cluster throughput (total
idx_97b5cc69 tokens processed per second across all GPUs):
Throughput_cluster = (Global batch size × Sequence length) / Total training time
Per-GPU throughput (tokens
idx_82a5611d per second per GPU):
Throughput_per_GPU = (Global batch size × Sequence length) / (Total training time 
× GPU count)
Higher throughput is better, but you need to balance it with convergence—larger batches
might train faster per iteration but need more iterations to converge.
Resource utilization breaks
idx_d46e92a8 down where time is spent:
GPU compute time: Actual matrix multiplications
Memory transfer time: Moving data between CPU and GPU, or between GPUs
Communication time: Gradient synchronization, AllReduce operations
Idle time: Waiting for data, synchronization, or other bottlenecks
A well-optimized cluster spends 70-80% of time in compute, 10-20% in communication, and
minimal time idle.
• 
• 
• 
• 
Chapter 2
62

<!-- PDF page 100 -->

Energy efficiency matters
idx_b179a4b7 for large clusters. FLOPS per Watt measures
idx_559d436a compute efficiency:
FLOPS/Watt = Total FLOPS / Total power consumption
An H100 delivers about 1.4 TFLOPS/Watt at FP16. Higher is better—it means you're getting
more compute for the same power bill.
PUE (Power Usage Effectiveness) measures
idx_da765490 datacenter efficiency:
PUE = Total facility power / IT equipment power
A PUE of 1.0 means all power goes to IT equipment (impossible in practice). Real datacenters
achieve 1.2-1.5. Lower is better—it means less power is wasted on cooling and overhead.
Reliability metrics matter when 
idx_233e0564you're running week-long training jobs:
MTBF (Mean Time Between Failures): Average time between system failures. For a
10,000 GPU cluster, you might see failures 
idx_ff4f6449every few hours.
Availability: Percentage of 
idx_4a077e1etime the system is operational. Target: 99%+ for production
clusters.
MTTR (Mean Time To Recovery): Average
idx_62e8d797 time to recover from a failure. Good
clusters recover in minutes, not hours.
Communication latency is
idx_968a8eef critical for distributed training. AllReduce latency should be:
Intra-node (NVLink): < 1 ms for 
idx_0b0cae81typical gradient sizes
Inter-node (InfiniBand): < 5 ms for 
idx_8a3b1495inter-node communication
P99 latency: Theidx_057fdd03 99th percentile latency matters more than average—one slow node
can stall the entire
idx_7f11c7e7 training job
When you're benchmarking a cluster, measure these metrics at different scales: 8 GPUs, 64
GPUs, 512 GPUs, 2048 GPUs. The metrics that degrade with scale (like linear scaling or
communication efficiency) tell you where your bottlenecks are.
With this foundation in place, let's examine the hardware components that make clusters
work. We'll start with CPUs, which orchestrate the entire system, then move to GPUs where the
actual computation happens, followed by alternative accelerators, interconnect technologies,
and finally how to choose parallelism strategies based on your cluster's topology.
• 
• 
• 
• 
• 
• 
63
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 101 -->

Central Processing Unit (CPU)
While GPUs 
idx_7ccd2ff7do the heavy lifting in distributed training, CPUs play a crucial supporting role.
Understanding CPU architecture helps you optimize data loading, manage GPU coordination,
and debug performance bottlenecks.
CPU Architecture Basics
CPUs are built around the von Neumann architecture: a central processing unit with
arithmetic logic unit (ALU), control unit (CU), and 
idx_95fa1f87memory idx_07ddd4aeunit (registers). Unlike GPUs
optimized for throughput, CPUs optimize for latency—fast single-threaded execution with
complex control logic.
The key difference: CPUs spend most of their silicon on control logic and cache, not compute
units. A modern CPU might have 8-64 cores, each with complex out-of-order execution,
branch prediction, and multi-level caches. GPUs have thousands of simple cores optimized for
parallel workloads.
For distributed training, CPUs handle:
Data loading and preprocessing: Reading from disk, decoding images, tokenizing text
Orchestration: Launching GPU kernels, managing process groups, handling
communication
System management: Memory allocation, process scheduling, network stack
If your CPU is the bottleneck, GPUs sit idle waiting for data. This is why data loading pipelines
matter—you need enough CPU cores and fast storage to keep GPUs fed.
• 
• 
• 
Chapter 2
64

<!-- PDF page 102 -->

CPU-GPU Interaction
Figure 2.3: CPU-GPU Interaction
When you run idx_0d7d45dadistributed training, here's what happens:
CPU launches GPU kernels: Your Python code (running on CPU) calls PyTorch, which
generates CUDA kernels. The CPU sends these to the GPU via PCIe.
CPU manages memory: CPU allocates GPU memory, transfers data from CPU RAM to
GPU memory, and coordinates multi-GPU communication
CPU handles communication: For multi-node training, CPU processes handle
network communication (InfiniBand, Ethernet) and coordinate with NCCL for GPU
collectives
As shown in Figure 2.3, the PCIe connection between CPU and GPU is often a bottleneck. PCIe
Gen 4 x16 gives you about 31.5 GB/s per direction (~63 GB/s bidirectional), while NVLink
between GPUs gives 300-900 GB/s per GPU on Ampere–Hopper (up to 1.8 TB/s on Blackwell
B200), aggregate bidirectional. This is why you want GPUs to communicate directly via
NVLink, not through the CPU.
NUMA and CPU affinity
Modern servers have 
idx_f883bb3emultiple CPU sockets (NUMA nodes). Each socket has its own memory
controllers and PCIe lanes. GPUs connected to different sockets have different memory access
patterns.
1. 
2. 
3. 
65
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 103 -->

You can check NUMA topology:
numactl --hardware
For distributed training, try to keep processes on the same NUMA node as their GPUs. This
reduces memory access latency. PyTorch doesn't do this automatically—you may need to set
CPU affinity manually or use numactl when launching jobs.
CPU requirements for distributed training
For a typical 8-GPU server:
CPU cores: You want
idx_90442353 at least 2-4 CPU cores
idx_20767b9c per GPU for data loading and
orchestration. An 8-GPU system should have 16-32 CPU cores minimum.
Memory: CPU RAM should be 1.5-2x GPU memory
idx_41cb3786 for data staging. With 8×80GB
GPUs, you want at least 1 TB CPU RAM.
PCIe lanes: Each GPU needs PCIe x16. An 8-GPU system needs 128 PCIe lanes, which
typically means dual-socket 
idx_39e75264CPUs (AMD EPYC or Intel Xeon).
NVMe storage: For an
idx_b595e53d 8-GPU training node, target ~10–20 GB/s aggregate sequential
read from 
idx_0f89b6a2local NVMe (e.g., two to four PCIe Gen4/Gen5 drives, often RAID-0) so
dataloaders and checkpoint I/O do not stall the GPUs. Terabyte-scale datasets usually
live on a cluster parallel filesystem; local NVMe still matters for per-node cache and
scratch space.
The CPU doesn't need to be the latest generation—it's not doing the compute. But it needs
enough cores and PCIe bandwidth to keep GPUs busy. Now let's turn to the component that
does the heavy lifting: GPUs.
Graphics Processing Unit (GPU)
When you're 
idx_355257ecbuilding distributed training systems, the GPU architecture matters. NVIDIA has
been iterating on GPU designs since 2010, and each generation brings changes that affect how
you design your training pipeline. Here's what you need to know about the GPUs you're likely
to encounter.
Understanding GPU memory and compute architecture
GPUs are built for throughput, not
idx_41dba8fc latency. Unlike CPUs that optimize for fast single-threaded
idx_37777214
execution, GPUs pack thousands of simple cores and prioritize high-bandwidth memory
access. When you're training large models, this design pays off—but it also means you need to
think differently about memory and compute.
• 
• 
• 
• 
Chapter 2
66

<!-- PDF page 104 -->

The memory hierarchy matters. Registers are fastest but tiny. Shared memory (L1 cache) is fast
but limited. L2 cache sits between shared memory and device DRAM, which is your main GPU
memory. When you see "out of memory" errors, it's usually the device DRAM that's full, not
the caches.
Figure 2.4: GPU Memory Hierarchy Architecture
As illustrated in Figure 2.4, the GPU memory hierarchy consists of multiple levels, each with
different characteristics: registers provide the highest bandwidth and lowest latency but have
minimal capacity; L1/shared memory offers fast access with limited capacity per streaming
multiprocessor (SM); L2 cache provides a larger shared cache with moderate bandwidth; and
VRAM (HBM/GDDR) offers the largest capacity but with higher latency and lower bandwidth
relative to the smaller memory levels. This hierarchy reflects the fundamental tradeoff in
memory design: higher bandwidth and lower latency come at the cost of reduced capacity,
while larger capacity requires accepting higher latency and lower bandwidth.
One thing that trips people up: memory bandwidth often becomes the bottleneck before
compute does. If your kernels are memory-bound, adding more compute won't help. You can
spot this by profiling—if your GPU utilization is low but memory bandwidth is maxed out,
you're memory-bound.
To see what you're working with, check your GPU specs:
nvidia-smi \
  --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max \
  --format=csv
67
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 105 -->

Here's what you might see on different systems. An H200 system with 8 GPUs:
$ nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max 
--format=csv
name, memory.total [MiB], pcie.link.gen.max, pcie.link.width.max
NVIDIA H200, 143771 MiB, 5, 16
NVIDIA H200, 143771 MiB, 5, 16
...
That's PCIe Gen 5 with 16 lanes—roughly 64 GB/s per direction. Compare that to a consumer
RTX 4090:
NVIDIA GeForce RTX 4090, 24564 MiB, 4, 16
PCIe Gen 4, same 16 lanes, but only about 31.5 GB/s per direction (~63 GB/s bidirectional). The
PCIe connection is what your GPU uses to talk to the CPU, but for multi-GPU communication,
you want something faster.
But PCIe is just one part of the story. For multi-GPU communication, you want NVLink—direct
GPU-to-GPU links that bypass the CPU entirely. To see what your system actually has, run:
nvidia-smi topo -m
This shows the topology matrix. The output can be dense, but here's what to look for:
If you
idx_6dd6257c see NV18, NV12, or NV4 between GPUs, you have NVLink. That's good—those links give
you 300-900 GB/s per GPU on Ampere–Hopper (up to 1.8 TB/s on Blackwell B200), aggregate
bidirectional, way faster than PCIe. In a well-configured system like a DGX or HGX box, you'll
see all GPUs connected via NVLink through an NVSwitch, meaning every GPU can talk to every
other GPU idx_0ca3b6d5at full speed.
If you see PIX or PXB between GPUs, they're only connected via PCIe. That works, but you'll hit
bandwidth limits faster. You might also see NODE or SYS, which means the connection crosses
NUMA boundaries—another thing that can slow things down.
Here's a real example from an H200 system with NVSwitch. All 8 GPUs show NV18 connections
to each other:
GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18
Chapter 2
68

<!-- PDF page 106 -->

That's the ideal setup. Every GPU can communicate with every other GPU at NVLink speeds. In
a standard server, you might see some GPUs only connected via PIX or PXB, which means
they're going through PCIe. That still works, but you'll want to be more careful about which
GPUs you pair together for communication-heavy operations.
One more thing: notice the CPU affinity column. GPUs 0-3 might be on NUMA node 0, while
GPUs 4-7 are on NUMA node 1. If you're doing multi-node training, try to keep processes on the
same NUMA node when possible—cross-NUMA communication adds latency.
Key architecture milestones
Through Pascal (2016): Fermi and Pascal
idx_d6010154 established CUDA and early NVLink for multi-GPU
systems—you
idx_cd4674cf are unlikely to see them in production AI clusters today.
Volta and Ampere (2017–2020): Volta
idx_fe39fe61 introduced Tensor Cores; the A100 (Ampere) added
TF32/BF16, NVLink 3.0 (600 GB/s per GPU), and NVSwitch. A100s remain common for
inference and older training fleets, but new large-scale training builds have moved on.
Hopper (2022) is the
idx_52c906b4 current workhorse for distributed training. The H100 brought FP8,
Transformer Engine for dynamic precision switching, and NVLink 4.0 (900 GB/s per GPU,
aggregate bidirectional). The H200 keeps the same compute but adds HBM3e capacity (141 GB
vs 80 GB on H100)—important when model state and activations dominate memory.
Blackwell (2024) is 
idx_bcacb630the high-end NVIDIA training generation if you're building a new cluster
today. Roadmaps already name successors such as Vera Rubin, so check SKU lists and lead
times with your vendor or cloud provider before you commit. The B200 doubles NVLink
bandwidth to 1.8 TB/s per GPU (aggregate bidirectional), uses a dual-die package (two dies per
module), and raises HBM bandwidth to 8 TB/s per GPU—roughly 2× the transformer training
throughput of an H100 at scale. Within the same generation, higher-memory Blackwell
variants (e.g., B300-class GPUs) add HBM capacity for very large models; they often
idx_ef39e7b4 trade
higher power and stricter cooling requirements for the extra headroom.
What these numbers mean for training
When you're choosing GPUs for distributed training, you care about three things:
Memory capacity and bandwidth: A 70B parameter 
idx_9060922amodel with FP16 weights needs about
140 GB just for the model. Add gradients, optimizer states (Adam uses 2x model size), and
activations, and you're looking at 500+ GB per training step. The H100 has 80 GB HBM3, the
H200 has 141 GB, and the B200 has 192 GB (288 GB on higher-memory Blackwell variants such
as B300-class GPUs). More memory means larger batch sizes or fewer GPUs needed.
HBM bandwidth matters too. The A100 has 2 TB/s, H100 has 3 TB/s, and B200 has 8 TB/s (all
per GPU). However, interconnect bandwidth (NVLink/InfiniBand) is typically the main
bottleneck for gradient synchronization across GPUs. HBM bandwidth primarily affects local
69
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 107 -->

operations like reduce kernels and fused operators—higher HBM bandwidth means faster
local reductions and memory-bound operations.
Compute throughput: This is where Tensor Cores shine. The H100 delivers about 1 PFLOP for
FP16, while the B200 hits 2.25 PFLOP. But raw FLOPS don't tell the whole story—you need to
look at what precision you're actually using. FP8 training can be 2x faster than FP16, but not all
models train well at FP8. Hopper's Transformer Engine (carried forward on Blackwell)
automatically switches between FP8 and FP16 during training; NVIDIA's H100 architecture
whitepaper reports up to 6× higher training throughput on transformer workloads vs
A100 when FP8 and Transformer Engine are enabled[3]—not a guarantee for every model or
stack.
Interconnect bandwidth: NVLink bandwidth (per GPU, aggregate bidirectional) determines
how fast GPUs can synchronize gradients. A100 has 600 GB/s, H100 has 900 GB/s, and B200
has 1.8 TB/s (all per GPU, aggregate bidirectional). When you're doing data parallelism, you're
doing AllReduce operations every step. Faster NVLink means less communication overhead.
Graphics Processing Unit (GPU) product families
NVIDIA ships GPUs in different 
idx_2b148074form factors depending on your needs:
HGX (Hyperscale GPU eXchange) is a 
idx_d1d73aa6baseboard module that OEMs integrate into servers. An
HGX H100 has 8 H100 GPUs connected via NVSwitch, giving you 640 GB total HBM, 900 GB/s
NVLink per GPU, and about 3.6 TB/s NVSwitch bisection bandwidth across the baseboard. You
buy this from server vendors like Dell, Supermicro, or Inspur, who add CPUs, storage, and
networking.
DGX (Deep GPU Xceleration) is NVIDIA's complete system. A DGX H100 is a pre-integrated
server with 8 H100s, AMD EPYC CPUs, NVMe 
idx_f404a260storage, and InfiniBand networking. It's more
expensive but comes with optimized software stack and support. DGX systems are what most
AI companies use for training—they're tested, documented, and just work.
SuperPOD scales 
idx_88e94ce4beyond a single server. A DGX SuperPOD connects multiple DGX systems
(typically 32-64 nodes) via InfiniBand, creating a cluster with thousands of GPUs. The GB200
SuperPOD connects 8 GB200 NVL72 units (each with 72 GPUs, on the order of 130 TB/s NVLink
capacity per rack per NVIDIA specifications) for a total of 576 GPUs, with additional NVLink
switching between racks.
The GB200 NVL72 is interesting—it's a liquid-cooled rack unit with 36 GB200 superchips (72
GPUs total) connected via NVLink. NVIDIA markets it as a "single massive GPU" because
NVLink ties the rack together with very high bandwidth—but
idx_3d3e1407 that is marketing, not a
programming model. You still run 72 GPUs with explicit parallelism (TP/PP/DP, collectives, and
deliberate tensor placement); frameworks shard the model for you. Do not expect transparent
Chapter 2
70

<!-- PDF page 108 -->

unified memory like CPU NUMA. The benefit is fast intra-rack communication for trillion-
parameter training, not one logical device with no distributed code.
Choosing the right GPU
For most distributed training, you'll be
idx_7c92e3b8 choosing between H100, H200, or B200. Here's the
decision tree:
H100: Still the
idx_ca3139d2 workhorse. 80 GB memory, 3 TB/s bandwidth, 900 GB/s NVLink. Good
balance of performance and availability. Use this if you're building a cluster now and
need proven hardware.
H200: Same 
idx_05c62ba3compute as H100 but 141 GB memory. Use this if you're memory-bound—
larger models, longer sequences, or when you want bigger batch sizes. The extra
memory costs more but can reduce the number of GPUs you need.
B200: Flagship 
idx_aea52883Blackwell for training—192 GB HBM, 8 TB/s memory bandwidth, 1.8
TB/s NVLink per GPU. Use it when you need maximum throughput and can get
capacity; the dual-die design gives you roughly 2× the H100's compute, at a premium,
and availability varies by quarter and region.
One thing to watch: availability matters 
idx_c0cb759bas much as the spec sheet. Demand spikes and
product transitions often leave older GPUs in production while newer SKUs ramp, so lead
times, cloud quotas, and which generation is easiest to buy can flip quarter to quarter. Confirm
any backlog rumor with your vendor or cloud provider before you freeze a design—high-
demand parts have seen multi-month waits in past cycles, and that eases or returns as new
silicon ships. Roadmap announcements beyond Blackwell can reshuffle what you can actually
source, so check again when you're ready to buy.
For inference, the calculus changes. B200's FP4 performance (20 PFLOP) makes it attractive for
high-throughput inference, but the cost per request matters more than peak FLOPS. Many
inference deployments still use A100 or even consumer GPUs because they're cheaper and
good enough.
Architecture features that matter
Tensor Cores are the idx_b71bb1e5secret sauce. They're specialized units that do matrix multiplication
10-100x 
idx_b7aa88a6faster than CUDA cores. Every modern training framework (PyTorch, TensorFlow, JAX)
uses them automatically through cuBLAS and cuDNN. You don't need to write special code—
just make sure you're using FP16/BF16/FP8 precision.
Transformer Engine (Hopper and Blackwell) automatically switches between FP8 and FP16
during training. It monitors activation 
idx_255d8798statistics and uses FP8 when safe, FP16 when needed for
accuracy—the source of the up-to-6× transformer training claims cited above[3].
• 
• 
• 
71
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 109 -->

MIG (Multi-Instance GPU) on A100 and H100 lets you partition a single GPU into multiple
virtual GPUs. Each partition gets dedicated 
idx_e9bb3a9fmemory and compute. This is useful for cloud
providers who want to rent GPU time to multiple customers, but for training large models,
you'll want the full GPU.
NVLink-C2C in
idx_e0e6fa1d Grace Hopper systems connects the CPU and GPU with 900 GB/s bandwidth
(aggregate bidirectional). This lets the GPU access CPU memory directly, useful for models that
don't fit in GPU memory. The Grace CPU has 512 GB LPDDR5X, so a GH200 system gives you
608 GB total addressable memory (96 GB GPU + 512 GB CPU).
When you're designing distributed systems, these architectural details determine your
parallelism strategy. High NVLink bandwidth means tensor parallelism is viable. Large
memory means you can fit bigger models or use fewer GPUs. Fast HBM means you can process
larger batches without hitting memory bandwidth limits.
While NVIDIA GPUs 
idx_144d6a85dominate the distributed training landscape, it's worth understanding
alternative accelerators. Google's Tensor Processing Units (TPUs) offer a different architectural
approach optimized specifically for neural networks, and Neural Processing Units (NPUs)
represent another domain-specific option. Understanding these alternatives helps when
choosing hardware or porting code between platforms.
Tensor Processing Unit (TPU)
Google's Tensor 
idx_59c41177Processing Unit (TPU) offers a different architectural approach from GPUs.
TPUs are application-specific integrated circuits (ASICs) designed from the ground up for
neural network workloads. If you're working at Google or using Google Cloud, you'll encounter
TPUs. Understanding how they differ from GPUs helps when choosing hardware or porting
code between platforms.
Why TPUs exist
Google started
idx_1263d147 designing TPUs in 2013 when they realized that running neural networks on
CPUs was too expensive. Their prediction: if people used 3 minutes of voice search per day with
neural network-based speech recognition, they'd need to double their datacenter capacity.
CPUs couldn't scale cost-effectively, and GPUs at the time (2013) weren't optimized for neural
networks.
TPU v1 shipped in 2016—just 15 months from design to deployment. That's fast for a chip. The
first silicon worked without any mask changes, which is rare. The key insight: neural networks
don't need the flexibility of CPUs or GPUs. They're mostly matrix multiplication, so you can
build a chip that does one thing extremely well.
Chapter 2
72

<!-- PDF page 110 -->

TPU architecture: systolic arrays
The core of a TPU is the Matrix Multiply Unit (MXU), which uses 
idx_35cacf5ba systolic array
architecture. Unlike GPUs that use thousands of CUDA cores 
idx_f33935dewith registers and caches, a
systolic array is a grid of 
idx_ad40ec7aprocessing elements (PEs) where data flows through the array like a
heartbeat—hence "systolic."
Here's how it works: instead of storing intermediate results in registers and fetching them
later, data flows directly from one PE to the next. Each PE multiplies two values and passes
results to neighbors. This eliminates most memory accesses because data is reused as it flows
through the array. For matrix multiplication, this is incredibly efficient—you read each input
value once and reuse it many times.
TPU v1 had a 256×256 systolic array (65,536 PEs) running at 700 MHz, giving about 92 TOPS
for INT8 operations. TPU v2 and later use 128×128 arrays but have multiple MXUs per chip. The
systolic design means TPUs excel at dense matrix multiplication but aren't as flexible as GPUs
for other operations.
TPU generations
Google's line evolved in a few jumps
idx_418541fa that still show up in papers and pod design: v1 (2016) was
inference-only (INT8 over PCIe); v2 added BF16 training, HBM, and chip-to-chip links; v4
added Sparse Core for
idx_c4bad080 embeddings, 3D torus pods at
idx_cc7f7fbd thousands of chips, and optical circuit
switching (OCS). Early generations
idx_78a3044b are no longer offered on GCP, but those milestones
explain the vocabulary in older write-ups.
On Google Cloud, the currently relevant public TPU families
idx_96cfa740 include v5e/v5p, Trillium, 
TPU7x/Ironwood, and the 
idx_5a8a30e5newer eighth-generation TPU 8t/8i line, though 
idx_ac47f011availability
depends on region, quota, and deployment mode. Peak 
idx_2f2c448bFLOPS, memory per chip, pod size, and
regional availability
idx_851430e6 change every generation, but the stack stays the same: JAX or TensorFlow
through XLA, with jax.jit and 
idx_8e56dabepod sharding as in the section below. Check Google Cloud
TPU documentation https://cloud.google.com/tpu/docs for which SKUs you can bind.
TPU pod architecture
A TPU Pod is Google's 
idx_287e8a1fterm for a TPU cluster. Unlike GPU clusters that use InfiniBand
switches, TPU Pods use custom interconnects. Newer generations scale pod size and fabric
details; the ideas below come from v2–v4 designs but still describe how traffic tends to flow on
a torus:
2D torus (early pods): Chips
idx_d5bce998 on a grid, each with four neighbors (edges wrap). Good
local bandwidth; distant pairs take more hops.
• 
73
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 111 -->

3D torus (from v4 onward): Six 
idx_2602f508neighbors per chip (a 3D mesh with wraparound).
Shorter diameter than 2D for the same chip count—important at pod scale.
Optical circuit switching (OCS): Introduced 
idx_39655b4cat v4 scale—MEMS optical switches
route light between chips with less conversion loss. Routes can be reconfigured for
fault tolerance.
The torus topology is different from GPU clusters' Clos/fat-tree networks. Torus is cheaper
(fewer switches, simpler wiring) and has lower latency for local communication, but it's less
flexible for scaling and load balancing. Clos networks are non-blocking (any input can talk to
any output at full bandwidth simultaneously), while torus networks can have congestion.
TPU vs GPU: when to use which
Use TPUs if:
You're at 
idx_4ccb9c0eGoogle or using Google idx_109f889fCloud Platform
Your workload is mostly dense matrix multiplication (transformers, CNNs)
You want maximum performance for specific models (Google optimizes the TPU
software stack for their models)
You're training at Google scale (thousands of chips)
Use GPUs if:
You need flexibility (different model architectures, research)
You're using PyTorch (TPU support exists but GPU is first-class)
You need to run on-premises or multi-cloud
Your workload has sparse operations or irregular patterns
You need practical debugging—opaque XLA errors, weaker profilers than NVIDIA
Nsight, and little public community support unless you are a large Google/GCP
customer
Performance characteristics:
TPUs excel at dense matrix ops. Per-chip peak FLOPS varies by generation (v4 was
about 275 TFLOPS BF16; Trillium, Ironwood, and 8th-gen SKUs are higher—see GCP
specs)—roughly Ampere-class per chip at the v4 era, not H100-class (~990 TFLOPS
BF16/FP16 dense). End-to-end transformer training can still be competitive at pod scale
when XLA and the workload match the stack.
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
Chapter 2
74

<!-- PDF page 112 -->

GPUs are more general-purpose. They handle sparse operations, custom kernels, and
mixed workloads better.
TPU software stack (XLA compiler) is highly optimized but less flexible. You compile
your model to XLA, and the compiler generates optimized code. This can be faster than
GPU for supported operations but harder to debug.
Debugging and tooling: On GPUs you get mature tools (nvidia‑smi, Nsight, PyTorch profiler)
and a large community. On TPUs, failures often show up 
idx_653229beas opaque XLA compilation errors
(long compiler logs, little line-level context), profiling is less mature, and help is mostly GCP/
Google channels—not Stack Overflow 
idx_1bb41c4cdepth. For teams learning distributed training, that
friction is a real cost next to FLOPS and price per hour.
Cost and availability:
TPUs are only available on Google Cloud. You can't buy them.
GPU pricing varies by cloud provider and availability. H100s are expensive but available
from multiple vendors.
TPU idx_6453cfabpricing is per-hour on 
idx_6c32b910GCP. For large-scale training, TPUs can be cost-effective if
your workload fits.
TPU programming model
TPUs run through XLA (Accelerated Linear Algebra). You writeidx_fc37e183 TensorFlow or JAX code; XLA
lowers it to TPU instructions. That is a 
idx_86531a94different workflow from GPUs, where you typically rely
on CUDA kernels and libraries such as cuDNN rather than a whole-program compile step.
The trade-off is startup time. The first run compiles the full graph and can take minutes; later
runs reuse the compiled binary and are much faster. GPUs usually start quicker but may carry
more per-step runtime overhead.
For multi-chip training, TensorFlow distribution strategies remain common. In JAX, use 
jax.jit with sharding annotations—PartitionSpec and NamedSharding on a device mesh
—to describe how tensors map across the pod; use jax.shard_map when you need explicit per-
chip logic. Placement still matters on a torus: shard tensors so most traffic stays between
neighbors, and let XLA optimize the rest. Poor layouts still show up as slow steps or confusing
errors at debug time.
Sparse core (since v4)
Sparse Core debuted
idx_20e692c8 on TPU v4 and
idx_11e71abd remains part of later training-oriented generations
(including embedding-heavy TPU 8t workloads). Embedding layers map discrete IDs to dense
vectors; access is irregular and does
idx_001a915c not fit pure systolic matmuls. Sparse Core tiles fetch and
• 
• 
• 
• 
• 
75
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 113 -->

process those lookups with dedicated HBM paths—algorithm-hardware co-design that GPUs
usually handle in software.
If you train recommendation models or models with large embedding tables, check whether
your GCP SKU includes Sparse Core. For transformer-only workloads it matters less.
Beyond GPUs and TPUs, another class of accelerators has emerged: Neural Processing Units
(NPUs), which represent a broader category of domain-specific AI chips. While less common in
large-scale training, NPUs are worth understanding as they represent a different trade-off
between flexibility and efficiency.
Neural Processing Unit (NPU)
Neural Processing Units (NPUs) represent
idx_436e3e80 another approach: domain-specific architecture
(DSA) chips optimized for AI workloads. NPUs are ASICs (Application-Specific Integrated
Circuits) designed from the ground up for neural network operations, trading general-purpose
flexibility for efficiency.
What makes NPUs different
NPUs areidx_31b251e6 built around AI Cores—specialized units optimized for matrix multiplication,
convolution, and other neural network primitives. Early 
idx_00fb0bd2GPUs grew out of graphics; today's
training GPUs lean on similar specialized blocks (Tensor Cores, matrix units), so the historical
"GPU vs NPU" story is as much about software and go-to-market as about a fundamentally
different die.
The architecture tradeoff is a useful mental model, not a hard boundary:
CPUs — general-purpose control and orchestration
GPUs — throughput-oriented parallel processors with a large software stack
NPUs — AI-first designs that trade flexibility for efficiency
Convergence: Those lines are blurring. Modern datacenter GPUs are less "graphics chips"
every generation—NVIDIA Tensor Cores are domain-specific matrix engines for training and
inference, and AMD MI300X (CDNA3) dedicates much of the die to matrix units and HBM in
ways that look very NPU-like. Pure NPUs still differ in software (proprietary stacks, edge focus),
but when you're choosing hardware you're usually comparing degrees of specialization, not
three separate species. Ecosystem (CUDA/ROCm, PyTorch, NCCL) still matters more than the
label on the slide.
You'll still run into a mixed deployment 
idx_ed3e431dlandscape. Huawei Ascend (910C and later) pairs
datacenter NPUs with rack-scale SuperPoD systems
idx_c29cd2bd on custom interconnects—common in
China and some export markets. AWS Trainium is
idx_3c4dca77 Amazon's training ASIC on EC2, from 
Trainium2 instances up to
idx_a4461d28 multi-rack clusters. Google's Edge TPU is a separate, low-power
• 
• 
• 
Chapter 2
76

<!-- PDF page 114 -->

lineidx_44bfd399 for edge inference, not the cloud TPU pods in the previous section. Regional vendors 
idx_0c6010aasuch
as Cambricon MLU matter where their stacks and supply chains fit your workload. Specs and
SKUs change fast—check vendor docs before you lock in hardware.
NPU architecture: AI cores and memory
NPU architecture 
idx_92bcbd4c enters on AI Cores—dedicated compute units for neural network
operations. Each AI Core typically includes:
Matrix multiplication units: Optimized for GEMM (General Matrix Multiply)
operations
Vector processing units: For element-wise operations, activations, normalization
Specialized units: For operations like pooling, convolution, attention
Memory hierarchy is critical. NPUs use high-bandwidth memory (HBM) similar to GPUs, but
the memory subsystem is often simpler—fewer cache levels, more direct paths to compute
units. This reduces latency but requires careful memory management.
Training-focused datacenter NPUs today often ship 64–128+ GB HBM per chip with hundreds
of TFLOPS of BF16/FP16 peak (vendor-dependent—well above the early 200–300 TFLOPS
class). The architecture still centers on many AI Cores per die and matrix-heavy execution.
Training vs inference NPUs
Like GPUs, NPUs come in 
idx_7e2b19d7training and 
idx_29b7c7e2inference variants:
Training NPUs need:
High idx_097200beprecision support (FP32, BF16, FP16) for stable gradient computation
Large memory capacity for model parameters, gradients, and optimizer states
High-bandwidth interconnects for multi-chip training
Flexibility to support various model architectures
Inference NPUs (like Edge TPU) prioritize:
Lower 
idx_fb8f1960precision (INT8, INT4) for efficiency
Lower power consumption for edge deployment
Lower latency for real-time applications
Cost efficiency for mass deployment
The same chip rarely excels at both. Training requires flexibility and precision; inference
requires efficiency and low cost.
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
77
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 115 -->

NPU software stack
NPU software stacks are typically
idx_f599d7dd more proprietary than GPU ecosystems. Each vendor
provides their own framework and runtime (e.g., MindSpore, CANN). Unlike CUDA which
works across NVIDIA GPUs, NPU software is often vendor-specific.
This creates a lock-in risk: code written for one vendor's NPUs won't run on other NPUs
without significant porting. The ecosystem is fragmented compared to CUDA's dominance in
the GPU space.
However, some frameworks are trying to abstract this. PyTorch has experimental support for
some NPU backends, and ONNX Runtime can target multiple NPU vendors. But the experience
isn't as seamless as GPU development.
NPU vs. GPU: when to choose which
Choose NPUs if:
You have
idx_b452086c specific workloads that NPUs
idx_247e1815 optimize for (certain model types or operations)
You're building edge devices where power efficiency matters more than flexibility
You're working with vendors who provide NPU-optimized solutions
You need alternatives to NVIDIA GPUs for specific use cases
Choose GPUs if:
You need flexibility (research, different model architectures)
You want the largest ecosystem (PyTorch, TensorFlow, JAX all have first-class GPU
support)
You need to run on multiple clouds or on-premises
You're doing general-purpose ML work, not just specific NPU-optimized workloads
Performance comparison: NPUs can match or exceed GPUs for specific workloads they're
optimized for. Training performance can be comparable to A100 for certain models. But GPUs
have broader model support and better software ecosystem.
Cost: NPU pricing varies by vendor and region. GPU ecosystem maturity often makes GPUs the
better choice for most use cases, but NPUs can be cost-effective for specific workloads or
regions.
NPU interconnects and scaling
Like GPUs, NPUs need 
idx_05bcc394high-bandwidth interconnects for distributed training. NPU idx_f0feb4e4vendors use
custom collective communication services and interconnects. NPU clusters can scale to
thousands of chips, similar to GPU clusters.
• 
• 
• 
• 
• 
• 
• 
• 
Chapter 2
78

<!-- PDF page 116 -->

The interconnect topology matters. NPU systems typically use a hierarchical architecture with
chip-to-chip, node-to-node, and cluster-level interconnects. Understanding this topology
helps when designing distributed training strategies.
One challenge: NPU interconnects are often proprietary. Unlike InfiniBand which is an open
standard, NPU interconnects are vendor-specific. This can make multi-vendor clusters difficult.
The NPU landscape
NPUs don't look like GPUs. NVIDIA 
idx_bc2054c8still dominates global GPU training; NPUs split across
hyperscalers, regions, and short product cycles. Tesla has wound down Dojo; Graphcore was
acquired by SoftBank and is no longer a standalone comparison point. What you'll actually
idx_715eacca
encounter idx_527bd4d3 are hyperscaler stacks—Trainium on AWS, Ascend SuperPoD onidx_0d6f9203 Huawei Cloud
—and edge parts like Google's Edge TPU, each with its own collectives and 
idx_5b11a629compilers.
For distributed training, NPUs are viable where the vendor stack matches your framework and
region, but expect more porting work than CUDA/NCCL. GPUs remain the default for multi-
cloud and research flexibility; NPUs can win on cost, locality, or tuned workloads in specific
deployments.
Now that we've covered the compute hardware (CPUs, GPUs, TPUs, and NPUs), we need to
understand how these components communicate. The interconnect technology—how chips
talk to each other—is often the bottleneck in distributed training. Fast interconnects enable
efficient gradient synchronization and data movement, while slow interconnects can cripple
performance regardless of how powerful your compute hardware is.
High-Speed interconnects: the network backbone
There are several ways GPUs 
idx_c8bf5aeeconnect, and which one matters depends on whether you're
talking about intra-node or inter-node communication.
Within a single server:
PCIe is what 
idx_85763fc5you get by default. Every GPU connects to the CPU via PCIe, and if there's no
NVLink, GPUs talk to each other through the CPU too. It works, but it's the slowest option—
typically 16-64 GB/s depending on PCIe generation. The latency is also higher since everything
goes through the CPU.
NVLink is NVIDIA's
idx_07bc9b10 direct GPU-to-GPU interconnect. When two GPUs have NVLink between
them, they can talk directly without involving the CPU. Bandwidth is much higher—300-900
GB/s per GPU on Ampere–Hopper (up to 1.8 TB/s on Blackwell B200), aggregate bidirectional.
The catch is that not all systems have it, and even when they do, not all GPU pairs might be
connected.
79
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 117 -->

NVSwitch is what 
idx_0b88b40dyou see in high-end systems like DGX or HGX boxes. It's essentially a switch
that connects all GPUs via NVLink, giving you all-to-all connectivity. Every GPU can talk to
every other GPU at full NVLink speed simultaneously. This is what you want for large-scale
distributed training intra-node.
Across multiple servers:
InfiniBand is the 
idx_ad31d92fstandard for multi-node GPU clusters. When you're running distributed
training across multiple servers, GPUs on different nodes need to communicate, and that's
where InfiniBand comes in. It provides high-bandwidth, low-latency networking—typically
200-400 Gb/s (25-50 GB/s) per port, with sub-microsecond latency. Modern systems use
InfiniBand HDR (200 Gb/s) or NDR (400 Gb/s).
The key feature that makes InfiniBand fast
idx_c08059de is RDMA (Remote Direct Memory Access). RDMA
allows network adapters to read and write memory directly without involving the CPU or
kernel. InfiniBand was designed from the ground up to support RDMA natively—it's built into
the protocol. When you use InfiniBand, you get RDMA by default.
You'll see InfiniBand NICs in the nvidia‑smi topo ‑m output—those are the network interface
cards that connect your server to the cluster network. When NCCL does multi-node
communication, it uses GPUDirect RDMA, which is
idx_b2b0205c NVIDIA's implementation that extends
RDMA to GPU memory. This allows data to transfer directly from GPU memory on one node to
GPU memory on another node, completely bypassing the CPU and system RAM. That's why it's
so fast.
Ethernet is the 
idx_995fc8a1other option for multi-node networking. There are two flavors:
Standard Ethernet (TCP/IP) works, but it's slower. You're looking at 10-100 Gb/s per port, and
latency is higher because everything goes through the kernel network stack. For small clusters
or when cost is a concern, it can work, but you'll see performance degradation as you scale up.
RoCE (RDMA over Converged Ethernet) is the 
idx_35774736interesting one. As the name suggests, it's
RDMA over Ethernet instead of InfiniBand. So RDMA isn't exclusive to InfiniBand—it's a
capability that can be implemented over different network technologies. RoCE v2 gives you the
same RDMA benefits (GPU-to-GPU direct memory access, bypassing the CPU) but over
standard Ethernet infrastructure. Bandwidth is comparable—100-400 Gb/s depending on the
NIC—but latency is typically higher than InfiniBand, and you need proper switch
configuration (DCB/PFC) to avoid packet loss under load.
The practical difference: InfiniBand is purpose-built for HPC workloads and tends to be more
reliable at scale. RoCE works when you're already on Ethernet infrastructure, but you need to
tune it carefully (DCB/PFC, lossless fabrics).
Chapter 2
80

<!-- PDF page 118 -->

For most on-prem clusters, InfiniBand 
idx_e7c9b582is still the default choice. If you have existing Ethernet
infrastructure instead, RoCE is a viable alternative. Bandwidth and latency still dominate
gradient sync at scale, so benchmark what your environment actually provides.
If you're buying hardware, DGX systems are pre-integrated—NVIDIA ships you a complete
system with GPUs, CPUs, networking (including InfiniBand), and software stack. HGX is more
modular—it's a baseboard design that OEMs use to build custom servers. Both can include
NVSwitch for intra-node communication and InfiniBand for inter-node.
To actually measure your interconnect bandwidth, you can use NCCL tests or write a simple
benchmark. The code/bandwidth_test.py script gives you a basic single-GPU test. For multi-
GPU intra-node, you'll want to use nccl‑tests. For inter-node clusters, NCCL tests will show
you InfiniBand bandwidth.
Understanding hardware is only half the story. To write efficient distributed training code, you
also need to understand how chips are programmed. The programming model (how you write
code) and execution model (how hardware runs it) are different layers, and knowing both
helps when debugging performance or porting code between platforms.
Chip programming systems: SPMD and CUDA
Understanding how chips 
idx_cdd8816bare programmed helps you write efficient distributed training code.
The programming model (how you write code) and execution model (how hardware runs it)
are different layers, and knowing both helps when debugging performance or porting code
between platforms.
Programming models vs. execution models
Programming models are 
idx_73f392d6abstractions for developers. They define how you structure code,
what concepts you use (threads, blocks, kernels), and how you express parallelism. You write
code using the programming model.
Execution models describe idx_cfa48349 how hardware actually runs your code. The hardware might
execute SIMD instructions, but you program it using threads. The compiler bridges this gap.
For distributed training, you're usually working at the programming model level (PyTorch,
TensorFlow, JAX), but understanding the execution model helps when things go wrong or
when you need to optimize.
SPMD: single program, multiple data
SPMD (Single Program, Multiple Data) is the
idx_444bf3dd programming model that CUDA uses. The idea:
you write one program (kernel), and it runs on multiple threads, each processing different
data.
81
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 119 -->

Here's a simple CUDA kernel that adds two vectors:
__global__ void vectorAdd(float *A, float *B, float *C, int N) {
int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i < N) {
        C[i] = A[i] + B[i];
    }
}
You launch this with:
vectorAdd<<<numBlocks, threadsPerBlock>>>(A, B, C, N);
Each thread executes the same code (vectorAdd), but threadIdx.x gives each thread a unique
ID, so they process different array elements. This is SPMD: one program, multiple data
elements.
SPMD is
idx_d0ea06eb different from SIMD (Single Instruction, Multiple Data). SIMD is an execution model
—hardware executes one instruction on multiple data elements simultaneously. SPMD is a
programming model—you write code as if each thread is independent, even though hardware
might execute them in SIMD fashion.
CUDA's execution model: SIMT
NVIDIA GPUs execute SPMD programs 
idx_1b734bc5using SIMT (Single Instruction, Multiple Thread).
Here's how it works:
Thread hierarchy: CUDA organizes threads into a hierarchy:
Thread: Theidx_a352ea6d smallest unit. Each thread has its own registers and can execute
independently.
Warp: A 
idx_930cfe2agroup of 32 threads that execute together. This is the hardware scheduling
unit.
Block: A 
idx_63353d5dgroup of threads (typically 128-1024) that can share memory and synchronize.
Grid: A collection of 
idx_ea566c62blocks that execute the same kernel.
Warp execution: When you
idx_e00f771f launch a kernel, the GPU groups threads into warps. All 32 threads
in a warp execute the same instruction simultaneously (SIMD-style), but each thread operates
on different data. If threads in a warp take different branches (divergence), the warp executes
both paths sequentially, which hurts performance.
• 
• 
• 
• 
Chapter 2
82

<!-- PDF page 120 -->

Fine-grained multithreading (FGMT): GPUs use FGMT to hide memory latency. When one
warp is waiting for memory, the scheduler
idx_113e61cf switches to another warp that's ready to execute.
This keeps the execution units busy even when individual warps are stalled.
This is why GPU utilization matters. If you have enough warps, the GPU can hide latency by
switching between them. If you don't have enough parallelism, warps sit idle waiting for
memory and utilization drops.
Why SIMT over SIMD?
SIMT (what GPUs use) is more flexible than traditional SIMD (what CPUs use for
vectorization):
Data alignment: SIMD requires 
idx_c5ba6e29data to be aligned and contiguous. SIMT doesn't—each thread
can access different memory locations independently. This makes irregular memory patterns
easier to handle.
Branch divergence: In
idx_8e3bc46b SIMD, if one element takes a different branch, you execute both paths
and mask results. SIMT handles this more gracefully—threads can diverge, though it still costs
performance.
Programming model: SIMT
idx_ec8e667c lets you write scalar code (one thread, one element) that gets
compiled to SIMD execution. You don't need to manually vectorize or think about vector
widths.
Dynamic grouping: SIMT 
idx_81d9519dhardware dynamically groups threads into warps. You don't need to
know the warp size when writing code—the hardware handles it.
CUDA thread indexing
Understanding thread indexing is crucial for writing
idx_5e9fec7e correct CUDA kernels. Each thread has
identifiers:
threadIdx.x/y/z: Thread's position within its block (0 to blockDim.x-1)
blockIdx.x/y/z: Block's position within the grid
blockDim.x/y/z: Number of threads per block (set at launch)
gridDim.x/y/z: Number of blocks in the grid
To compute a global thread ID for a 1D grid:
int i = blockIdx.x * blockDim.x + threadIdx.x;
• 
• 
• 
• 
83
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 121 -->

For a 2D grid (common for image processing):
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;
The key insight: you use these indices to determine which data each thread processes. If you
have N elements and launch M threads, thread i processes element i (with bounds checking).
Memory hierarchy in CUDA
CUDA exposes a memory hierarchy
idx_9df92f9f that maps to hardware:
Registers: Fastest, private to each thread. Limited quantity (typically 64KB per SM).
Shared memory: Fast, shared within a block. Used for communication and caching.
Typically 48KB or 96KB per SM.
Global memory: Slow but large. All threads can access it. This is GPU DRAM (HBM).
Constant memory: Read-only, cached. Good for values that don't change.
Texture memory: Cached, optimized for 2D access patterns.
For distributed training, you're mostly using global memory (model weights, activations,
gradients). But understanding shared memory helps when writing custom kernels or
optimizing data loading.
How frameworks use CUDA
When you 
idx_031c2b3dwrite PyTorch code like:
output = torch.matmul(input, weight)
PyTorch doesn't generate CUDA kernels on the fly. Instead, it calls pre-compiled kernels from
libraries like cuBLAS (for matrix multiplication) or cuDNN (for convolutions). These libraries
are highly optimized and use techniques like:
Kernel fusion: Combining multiple operations into one kernel to reduce memory
traffic
Tile-based algorithms: Breaking large matrices into tiles that fit in shared memory
Tensor Core usage: Automatically using Tensor Cores when available
You rarely write CUDA kernels directly for distributed training. But understanding how CUDA
works helps when:
Debugging performance issues (why is my GPU utilization low?)
• 
• 
• 
• 
• 
• 
• 
• 
• 
Chapter 2
84

<!-- PDF page 122 -->

Writing custom operations (maybe you need a fused kernel)
Understanding idx_5c1d35ab framework limitations (why can't PyTorch do X?)
SPMD in distributed training
SPMD extends naturally to distributed 
idx_95f1d4eatraining. Each GPU runs the same program (your
training script), but processes different data:
Data parallelism: Each 
idx_d68ac1d7GPU gets a different batch. Same model, different data.
Model parallelism: Each 
idx_e9dc1120GPU gets different model layers. Same data, different model
parts.
The communication primitives (AllReduce, AllGather, etc.) coordinate between GPUs, but each
GPU still executes the same program structure.
This is why distributed training frameworks (DDP, see Chapter 3; FSDP, see Chapter 4) feel
similar to single-GPU training—you're still writing SPMD code, just with communication
added.
AMD and other alternatives
AMD GPUs
idx_140902cf use a different execution model. AMD's CDNA
idx_cfa5ee28 architecture (MI300X) uses SIMD
execution units rather than SIMT. Each Compute Unit (CU) has 4 SIMD units, and the
scheduler picks which SIMD unit to use.
ROCm (AMD's CUDA alternative) provides
idx_1753d6af a CUDA-like programming interface, but the
hardware execution is different. This can lead to performance differences—code optimized for
NVIDIA GPUs might not run as well on AMD GPUs.
For distributed training, stick with NVIDIA if possible. The ecosystem (CUDA, cuDNN, NCCL) is
mature and well-optimized. AMD is catching up, but NVIDIA still has the advantage in
software support.
Now that we understand how individual chips work and how they're programmed, we need to
understand how multiple chips communicate during distributed training. The communication
patterns and primitives determine how efficiently gradients and data flow between GPUs.
Distributed communication: patterns and primitives
Chapter 1 defines idx_a0093e63Broadcast, AllReduce, AllGather, ReduceScatter, and the rest, with diagrams
and runnable demos. Those calls describe what must happen between ranks; in production, 
NCCL (PyTorch's default
idx_ba2ce3d7 GPU backend, backend="nccl") implements them over the
interconnects above. CPU-only or debugging jobs may use Gloo instead. The trainingidx_5ca814de
mappings you will see again in later chapters: AllReduce for 
idx_dbdeb5ddDDP gradient sync (Chapter 3); 
• 
• 
• 
• 
85
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 123 -->

ReduceScatter and AllGather for
idx_20450aae FSDP-style sharding (Chapter 4); AllGather every layer in
tensor parallelism (below).
A 900 GB/s NVLink or 400 Gb/s InfiniBand port is an upper bound, not your AllReduce
throughput. Collectives add startup latency, and NCCL may choose ring- or tree-style
algorithms depending on message size and topology. Frameworks also hide some of the cost:
DDP buckets gradients so AllReduce can overlap with backward compute (Chapter 3). That is
why the interconnect section ended with NCCL benchmarks—effective collective bandwidth is
what limits training, not the peak number on a slide.
NCCL discovers the same topology you inspect with nvidia‑smi topo ‑m (hands-on below):
NVLink versus PCIe between GPUs, NICs for inter-node traffic. When communication is slow
or hangs, try these before you change your parallelism strategy:
NCCL_DEBUG=INFO — prints which paths and algorithms NCCL picked (NVLink, PCIe,
InfiniBand). Run a short job; turn off for long production runs.
NCCL_IB_DISABLE=1 — disables InfiniBand/RoCE so traffic falls back to TCP sockets.
Helps isolate a bad IB setup; use NCCL_IB_DISABLE=0 (or unset) on clusters that should
train over IB.
NCCL_TOPO_FILE=/path/to/topo.xml — overrides auto-discovered topology when
visibility is wrong (containers, odd PCIe trees, partial GPU sets). Rare; see NCCL
documentation for the XML format.
On multi-node idx_bc941959 clusters, set NCCL_SOCKET_IFNAME (e.g. ib0) so NCCL uses the high-speed NIC
from the interconnect section, not a management Ethernet port. Additional flags are covered
with DDP troubleshooting in Chapter 3.
The hands-on at the end of this chapter closes the loop: after topo ‑m, run code/
allreduce_microbench.py with torchrun (same launch pattern as 
distributed_basic_test.py in Chapter 1) to measure AllReduce on your real links. Compare
the printed bus bandwidth to the NVLink and InfiniBand ranges above—that gap tells you
how much headroom parallelism strategy can buy.
With links, collectives, and NCCL behavior on the table, the next question is how to split model
and batch across GPUs: the parallelism strategies that follow.
Parallelism: core strategies
There are several 
idx_4b861dd5ways to split work across GPUs. Each has tradeoffs, and you'll often combine
them. But first, let's get the terminology right—there's a lot of confusion about what counts as
"model parallelism" versus "data parallelism."
• 
• 
• 
Chapter 2
86

<!-- PDF page 124 -->

The key distinction is simple: are you sharding computation or state? If a single sample's
forward pass requires multiple GPUs to complete, that's model parallelism. If each GPU
processes samples independently and you just synchronize gradients or shard optimizer states,
that's data parallelism.
Parallelism taxonomy table
The following table provides a canonical 
idx_af46a137taxonomy of all parallelization and scaling techniques
used in large-model training and inference. The classification is based on what is being
sharded: computation, model state, or data.
Parallelism
Category
Sub-
Category
Phase
Implementation
Data Parallel
(DP)
Data
Replicated
model, data
sharded
Training
PyTorch DDP (Chapter
3) / Horovod
Fully Sharded
Data Parallel
(FSDP)
State
Full state
sharding
Training
PyTorch FSDP
(Chapter 4)
ZeRO-1
State
Optimizer
state
sharding
Training
DeepSpeed (Chapter
5)
ZeRO-2
State
Optimizer +
gradient
sharding
Training
DeepSpeed (Chapter
5)
ZeRO-3
State
Parameter +
grad + opt
sharding
Training
DeepSpeed (Chapter
5)
Tensor
Parallelism
(TP)
Computation
Intra-layer
(hidden/
head) split
Training/
Inference
Megatron-LM
(Chapter 5)
87
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 125 -->

Parallelism
Category
Sub-
Category
Phase
Implementation
Sequence
Parallelism
Computation
Sequence-
length
dimension
split
Training
Megatron-LM
(Chapter 5)
Context
Parallelism
Computation
Long-context
attention/KV
split
Inference
vLLM (Chapter 6) /
SGLang (Chapter 7)
Pipeline
Parallelism
(PP)
Computation
Inter-layer/
stage split
Training/
Inference
GPipe / DeepSpeed PP
(Chapter 5)
Expert
Parallelism
(MoE EP)
Computation
Sparse
conditional
compute
Training/
Inference
DeepSpeed-MoE
(Chapter 5)
Operator/
Intra-op
Parallelism
Computation
Generic op-
level sharding
(SPMD)
Training/
Inference
XLA SPMD / JAX jit
+sharding / PyTorch
DTensor
The three questions for parallelism determination
To classify any parallelism 
idx_efb8c61etechnique, ask three questions:
Does it split computation? Is the forward/backward pass itself divided across devices,
or only model state (parameters, gradients, optimizer states)?
Must a single sample cross devices? Does processing one sample require multiple
devices, or can each device handle samples independently?
Does it introduce new device-to-device collaboration? Does it need new
communication patterns, or use existing primitives like AllReduce?
What the answers tell you:
Model parallelism (Computation category): Answers "Yes" to questions 1 and 2.
Examples: TP, PP, EP, Sequence, Context Parallelism.
1. 
2. 
3. 
• 
Chapter 2
88

<!-- PDF page 126 -->

State sharding (State category): Answers "No" to questions 1 and 2, "Yes" to question
3. Examples: FSDP (Chapter 4), ZeRO (Chapter 5). These are NOT model parallelism—
they shard state but don't split computation.
Data parallelism (Data category): Answers "No" to questions 1 and 2, "Yes" to question
3. Example: DDP (Chapter 3). Each GPU processes different samples independently.
Data parallelism: replicated and sharded
Replicated Data Parallelism (DDP) (see Chapter 3) is 
idx_31ac1befthe simplest. You replicate the entire
model on each
idx_8a01b22a GPU and split the batch across
idx_cb8bc3fc GPUs. Each GPU processes different data
samples independently, then you synchronize gradients using AllReduce. It's easy to
implement and works great when your model fits on a single GPU. The downside is that you're
storing the full model on every GPU, so memory usage scales with the number of GPUs.
Sharded Data Parallelism (FSDP/ZeRO) doesn't 
idx_b42877d4replicate the model. Instead, you shard
idx_7dc580fe
parameters, gradients, and optimizer states across GPUs. FSDP (see Chapter 4) shards all three.
ZeRO (see Chapter 5) has stages—Stage 1 shards optimizer states, Stage 2 adds gradients, Stage
3 adds parameters. Both let you train much larger models with the same number of GPUs.
FSDP and ZeRO are not model parallelism—they shard state, not computation. Each GPU still
processes samples independently. You're just not storing the full model state on each GPU.
Model parallelism: compute sharding
Model parallelism
idx_03e6092e means the computation of a single sample is split across multiple GPUs.
There are
idx_fe3078d8 several ways to do this:
Tensor Parallelism (TP) splits
idx_7d81f38c individual layers across GPUs. Instead of replicating a layer,
you split the 
idx_af98f60fweight matrix. For example, if you have a linear layer with a 4096×4096 weight
matrix, you might split it into two 4096×2048 matrices on two GPUs. During the forward pass,
each GPU computes part of the output, then you AllGather to combine results. This lets you fit
larger layers, but communication happens every layer, which can be expensive.
Sequence Parallelism splits 
idx_e428e9eecomputation along the sequence length dimension. Different 
idx_d0bc0c11GPUs handle different token positions in the same sequence. This is often combined with
tensor parallelism in systems like Megatron-LM (see Chapter 5). It's useful for very long
sequences where attention computation becomes the bottleneck.
Context Parallelism is
idx_483a35f5 similar to sequence parallelism but specifically for long-context
scenarios. It
idx_1d001dff splits attention computation and KV cache management across GPUs, allowing
you to handle context windows that don't fit on a single GPU. This is particularly important for
inference with long prompts (see Chapter 6).
• 
• 
89
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 127 -->

Pipeline Parallelism (PP) splits the 
idx_30b5397dmodel depth-wise. GPU 0 handles layers 0-10, GPU 1
handles idx_e956888a layers 11-20, and so on. You pipeline microbatches through the stages to keep all GPUs
busy. The challenge is pipeline bubbles—when one stage finishes before the next is ready,
GPUs sit idle. Getting the scheduling right matters.
Expert Parallelism (EP) is for 
idx_6509a02eMoE (Mixture of Experts) models. You distribute different
experts across 
idx_aa48eb1cGPUs, and tokens get routed to the right expert. If you have 64 experts and 8
GPUs, each GPU might hold 8 experts. The tricky part is load balancing—some experts get
more traffic than others, so you need good routing. This is still model parallelism because a
single sample's forward pass may require multiple GPUs (different experts for different
tokens).
Combining Strategies
In practice, you'll combine these. A 
idx_013153e3common setup for a 70B model might be: FSDP (Chapter 4)
for memory efficiency, plus some tensor parallelism (Chapter 5) for the largest layers, plus
pipeline parallelism if you have enough GPUs. For MoE models, you might do expert
parallelism plus data parallelism across expert groups.
Composition patterns (hybrid parallelism)
The following table shows common 
idx_11ec8fa4composition patterns. These are combinations of primitive
strategies, not new primitives themselves:
Composition
Pattern
Constituent
Primitives
Typical Use Case
Representative
Systems
DP + TP
Data +
Computation
Large dense LLM
training
Megatron-LM (Chapter
5)
DP + PP
Data +
Computation
Deep models with
limited memory
GPipe + DDP (Chapter
3)
DP + TP + PP
Data +
Computation
Multi-thousand-GPU
training
Megatron-DeepSpeed
(Chapter 5)
DP + EP
Data +
Computation
Sparse MoE models
DeepSpeed-MoE
(Chapter 5)
FSDP + TP
State +
Computation
Memory-efficient large
LLMs
PyTorch FSDP (Chapter
4) + Megatron (Chapter
5)
Chapter 2
90

<!-- PDF page 128 -->

Composition
Pattern
Constituent
Primitives
Typical Use Case
Representative
Systems
ZeRO-3 + PP
State +
Computation
Extreme-scale models
DeepSpeed (Chapter 5)
TP + Context
Parallelism
Computation +
Computation
Long-context inference
vLLM (Chapter 6) /
SGLang (Chapter 7)
Most people don't idx_597579c9implement these from scratch—you'll use PyTorch's DDP (Chapter 3)/FSDP
(Chapter 4), DeepSpeed's ZeRO (Chapter 5), or libraries like Megatron-LM (Chapter 5) that
handle the tensor parallelism details. But understanding what's happening under the hood
helps when things go wrong.
Strategy selection: choosing the right approach
Below is a systematic way to think about it.
Training strategy decision tree
Figure 2.5 provides a
idx_16cb472c systematic decision tree to guide your training strategy selection.
Step 1: Does a full model replica fit on one device?
If yes, use replicated data parallelism (DDP) (see Chapter 3). It's simple, and you'll get good
speedup as long as 
idx_61e47804communication doesn't dominate. This is the starting point for most
models.
If not, move to sharded data parallelism.
Step 2: Use sharded data parallelism (FSDP/ZeRO)
FSDP (see Chapter 4) or ZeRO-3 (see Chapter 5) shard parameters, gradients, and optimizer
states. This alone might be 
idx_e6d202c7enough—try it first before adding model parallelism.
91
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 129 -->

Step 3: Is computation of one sample split across devices?
If you're still memory-limited or want better throughput, you might need to split computation.
This is where true model parallelism comes in.
Step 4: How is computation split?
Tensor/Head/Hidden dimension: Use tensor parallelism (see Chapter 5). Good for
large layers that don't fit on one GPU. Requiresidx_6c1479a7 fast interconnects (NVLink or high-
bandwidth InfiniBand) since communication happens every layer.
Sequence length: Use sequence parallelism (see Chapter 5). Often combined with
tensor parallelism for very long
idx_cd2e1aad sequences.
Layer/Stage: Use pipeline parallelism (see Chapter 5). Good for deep models where
you have enough GPUs to split layers. Watch 
idx_ee8d1863out for pipeline bubbles.
Experts/Sparse routing: Use expert parallelism (see Chapter 5). Only for MoE
models. Requires good load 
idx_2f08f366balancing.
Step 5: Hybrid combinations
Most large models use combinations:
DP + TP: Data parallelism inter-node, tensor parallelism intra-node
DP + PP: Data parallelism with pipeline stages
DP + TP + PP: All three combined for very large models
DP + EP: Data parallelism with expert parallelism for MoE
Step 6: System-level optimizations
If memory is still
idx_d9d28837 insufficient:
Activation checkpointing: Recompute activations during backward (almost always
used with FSDP, see Chapter 4)
CPU/NVMe offloading: Move optimizer states or parameters off GPU (slower but
enables larger models)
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
Chapter 2
92

<!-- PDF page 130 -->

Figure 2.5: Training Strategy Decision Tree
93
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 131 -->

Key considerations for training
Network topology matters. If you're on a system 
idx_6c81e4aawhere some GPU pairs are connected via
NVLink and others via PCIe, try to keep communication-heavy operations (like tensor
parallelism) on the NVLink-connected pairs. PyTorch and most frameworks don't do this
automatically, so you might need to set process groups or device placement manually.
Interconnect speed determines what's feasible. Tensor parallelism requires communication
every layer, so you need fast interconnects (NVLink for intra-node, InfiniBand for inter-node).
If you only have PCIe, avoid tensor parallelism—stick with FSDP/ZeRO or pipeline parallelism.
Memory vs. throughput tradeoff. FSDP/ZeRO maximize memory efficiency but don't
necessarily improve throughput. Tensor parallelism can improve throughput (by splitting large
layers) but uses more memory per GPU. Pipeline parallelism can improve throughput if you
have enough GPUs and can keep the pipeline full.
Start simple, add complexity only if needed. Most models can be trained with just DDP or
FSDP. Each additional parallelism strategy 
idx_d7ce2224adds complexity and potential failure modes.
Inference strategy decision tree
Inference has different constraints than 
idx_6ad83d1dtraining (see Chapter 6 and Chapter 9). You don't need
to store gradients or optimizer states, but you do need to handle KV cache for attention, and
latency matters more than throughput in many cases. Figure 2.6 provides a systematic decision
tree to guide your inference strategy selection.
Step 1: Are you scaling a single request or multiple requests?
If you're serving multiple
idx_3b454e19 requests, start with request-level parallelism (see Chapter 7):
Batching: Group multiple requests into batches for better GPU utilization
Multiple model replicas: Run multiple copies of the model to serve more concurrent
requests
Load-balanced serving: Distribute requests across replicas
If you're scaling a single request (e.g., very large model or long context), move to model
parallelism.
Step 2: Does the model computation fit on one device?
If yes, use single-GPU inference with optimized kernels:
FlashAttention: Optimized attention kernels that reduce memory and improve speed
Quantization: INT8/INT4 quantization to reduce memory and increase throughput
Kernel fusion: Combine operations to reduce kernel launch overhead
• 
• 
• 
• 
• 
• 
Chapter 2
94

<!-- PDF page 132 -->

If not, you need model parallel inference.
Step 3: How is computation split?
Tensor/Head/Hidden dimension: Use tensor parallelism. Common in inference
systems like vLLM (see Chapter 6) and TensorRT-LLM. Requires 
idx_a4f33506fast interconnects.
Long Context/KV: Use context parallelism (see Chapter 6). Essential for long-context
inference where the context window doesn't fit on 
idx_6f1c5ca8one GPU. Splits attention
computation and KV cache across GPUs.
Layer/Stage: Use pipeline parallelism. Less 
idx_2e0a970c ommon in inference than training, but
useful for very large models where you want to keep latency low.
Experts: Use expert parallelism. Only for 
idx_e9cc11ddMoE models. Routes tokens to experts on
different GPUs.
Step 4: Is memory or KV cache the bottleneck?
For inference, KV cache can be a major memory bottleneck, especially with long contexts and
many concurrent requests. Use system-level serving techniques:
KV Cache Paging / PagedAttention: Virtualize KV cache memory, allowing you to
serve more concurrent requests than would fit in GPU memory. Used in vLLM (see 
Chapter 6).
KV Cache Disaggregation: Store KV cache on separate devices or in CPU memory,
fetching as needed. Useful for very long contexts (see Chapter 6).
CPU/NVMe Offloading: Move model parameters or KV cache off GPU. Slower but
enables serving larger models or more 
idx_049c1edaconcurrent requests (see Chapter 9).
• 
• 
• 
• 
• 
• 
• 
95
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 133 -->

Figure 2.6: Inference Strategy Decision Tree
Key considerations for inference
Latency vs. throughput. Serving cares idx_8c410d82about TTFT and per-token latency; model
parallelism adds communication every layer—use only when needed (Chapter 6, 
Chapter 9).
KV cache. Unlike training, memory is dominated by KV cache at long context and high
concurrency; PagedAttention and related techniques are essential (Chapter 6).
Batching and replicas. Replicate and batch requests before reaching for TP (Chapter 6, 
Chapter 7, Chapter 9).
Quantization. INT8/INT4 often fits a model on one GPU without retraining (Chapter
6).
Start simple. Single GPU with quantization and fused kernels before TP/PP (Chapter
6).
• 
• 
• 
• 
• 
Chapter 2
96

<!-- PDF page 134 -->

Practical tips
Profile before you optimize. Use nvidia‑smi to watch memory usage, and PyTorch's
profiler to see where time is spent. You might think communication is the bottleneck,
but it could be data loading or something else.
Use NCCL for GPU collectives. It's optimized and handles NVLink automatically. The
alternative backends (GLOO, MPI) are slower.
Mixed precision helps. FP16 or BF16 cuts memory and bandwidth in half. Most
models train fine with it, and the speedup is significant.
Watch out for NUMA. If you're on a multi-socket system, try to keep processes on the
same NUMA node. Cross-NUMA communication adds latency.
Test on small scale first. Get your parallelism strategy working on 2-4 GPUs before
scaling to many nodes. Debugging is much easier at small scale.
Hands-On: hardware inspection and bandwidth
testing
Understanding your hardware topology and
idx_98c6c73c bandwidth characteristics is crucial before
designing idx_caa97bc5distributed training strategies. This hands-on section walks through inspecting GPU
hardware, measuring memory bandwidth, and benchmarking inter-GPU communication.
Environment Setup
The code examples are available in the code/ directory. If you haven't already, clone the
repository:
git clone https://github.com/PacktPublishing/Distributed-AI-Systems
cd Distributed-AI-Systems/chapter2-gpu-hardware-networking-and-parallelism-
strategies
You'll need a machine with at least one GPU (preferably multiple GPUs) to run these examples.
For multi-GPU tests, you'll need 2 or more GPUs connected via NVLink or PCIe.
Step 1: inspect GPU hardware
Start by verifying your GPU setup and gathering
idx_e5f90b76 basic hardware information. Run the 
check_cuda.py script (expect well under a second):
python code/check_cuda.py
• 
• 
• 
• 
• 
97
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 135 -->

This script displays essential GPU information:
1  |import torch
2  |print(f"CUDA available: {torch.cuda.is_available()}") 
3  |print(f"Number of GPUs: {torch.cuda.device_count()}") 
4  |for i in range(torch.cuda.device_count()):
5  |    props = torch.cuda.get_device_properties(i) 
6  |    vram_gb = props.total_memory / (1024**3) 
7  |    print(f"GPU {i}: {props.name}")
8  |    print(f"  Total memory: {vram_gb:.1f} GB")
9  |    print(f"  Compute capability: {props.major}.{props.minor}")
10 |    print(f"  Multiprocessors: {props.multi_processor_count}")
Code explanation:
2: Checks if CUDA is available on the system
3: Gets the total number of GPUs
5: Retrieves properties for each GPU
6: Converts memory from bytes to GB
Example output on an H100 system:
CUDA available: True
CUDA version: 12.1
Number of GPUs: 8
GPU 0: NVIDIA H100
  Total memory: 80.0 GB
  Compute capability: 9.0
  Multiprocessors: 132
...
This confirms your
idx_0f7a5d85 GPUs are detected and shows memory capacity, compute capability, and
multiprocessor count. The compute capability (9.0 for H100) indicates which CUDA features
are supported.
Step 2: inspect hardware topology
To understand how your GPUs are
idx_873035d6 connected, use nvidia‑smi to inspect the topology (runs 
instantly—no training job):
nvidia-smi topo -m
• 
• 
• 
• 
Chapter 2
98

<!-- PDF page 136 -->

This displays a connection matrix showing how GPUs connect to each other. Look for:
NV18, NV12, NV4: NVLink connections (good—high bandwidth)
PIX or PXB: PCIe connections (slower, but still functional)
NODE or SYS: Crosses NUMA boundaries (adds latency)
Example output showing NVLink connectivity:
        GPU0    GPU1    GPU2    GPU3    GPU4    GPU5    GPU6    GPU7
GPU0     X      NV18    NV18    NV18    NV18    NV18    NV18    NV18
GPU1    NV18     X      NV18    NV18    NV18    NV18    NV18    NV18
All GPUs showing NV18 connections means every GPU can communicate with every other GPU
at NVLink speeds—ideal for tensor parallelism and other communication-heavy strategies.
You can also check PCIe generation and width:
nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max --
format=csv
This shows PCIe Gen 4/5 and x16 width, which determine CPU-GPU bandwidth (~31-64 GB/s
per direction).
Step 3: measure Single-GPU memory bandwidth
Before testing inter-GPU 
idx_92ab812acommunication, establish a baseline by measuring single-GPU
memory bandwidth. This tells you the maximum memory throughput of each GPU:
python code/bandwidth_test.py
Expect a few seconds on a modern GPU (200 warmup-style iterations over 64 MB tensors).
The script measures bandwidth by copying data within GPU memory. Each copy_ reads a and
writes b, so we count 2× the tensor size per iteration (combined read+write traffic):
1  |import torch
2  |import time
3  |size_mb = 64
4  |iterations = 200
5  |nbytes = size_mb * 1024 * 1024
6  |a = torch.randn(nbytes // 4, device='cuda')
7  |b = torch.empty_like(a) 
8  |# Warmup
• 
• 
• 
99
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 137 -->

9  |for _ in range(10):
10 |    b.copy_(a) 
11 |torch.cuda.synchronize()
12 |# Benchmark
13 |t0 = time.time()
14 |for _ in range(iterations):
15 |    b.copy_(a)
16 |torch.cuda.synchronize()
17 |t1 = time.time()
18 |bytes_moved = 2 * nbytes * iterations  # read a + write b per iteration
19 |bandwidth_gb_per_s = bytes_moved / (1024**3) / (t1 - t0)
20 |print(f"Effective bandwidth (read+write): {bandwidth_gb_per_s:.2f} GB/s")
Code explanation:
6: Creates
idx_a00b4d37 a tensor on GPU (float32 = 4 bytes per element)
7: Creates an empty tensor of the same size
10: Copies data within GPU memory
18: Each copy moves 2× nbytes (read from a, write to b)
Example results (hardware-dependent):
GPU Memory Bandwidth Test
Data size: 64 MB
Iterations: 200
Effective bandwidth (read+write): 1980.45 GB/s
Typical effective copy bandwidth (read+write combined):
H100: 2-3 TB/s (2000-3000 GB/s)
A100: 1.5-2 TB/s (1500-2000 GB/s)
H200: 2-3 TB/s (2000-3000 GB/s)
If your measured bandwidth is significantly lower, you might have memory bandwidth
saturation or other bottlenecks. This baseline helps you understand whether memory
bandwidth is limiting your training performance.
Step 4: benchmark Inter-GPU communication
For distributed training, inter-GPU
idx_b062625f communication bandwidth is often more critical than
single-GPU memory bandwidth. The allreduce_microbench.py script measures AllReduce
performance across multiple GPUs—launch with torchrun the same way you ran 
• 
• 
• 
• 
• 
• 
• 
Chapter 2
100

<!-- PDF page 138 -->

distributed_basic_test.py in Chapter 1. With the defaults below (100 MB tensors, 50
iterations), expect roughly a few seconds to tens of seconds on 2–4 GPUs—not minutes.
torchrun --nproc_per_node=2 code/allreduce_microbench.py
For 4 GPUs:
torchrun --nproc_per_node=4 code/allreduce_microbench.py
The script times dist.all_reduce and reports two bandwidth 
idx_44bf012fnumbers. Algorithm
bandwidth is what NCCL benchmarks use: each rank holds size_mb, and all n ranks
participate, so useful throughput is n × size / time. Bus bandwidth adjusts for how 
idx_1b362770much
data actually crosses the 
idx_2af0b459interconnect in a ring AllReduce—about 2×(n−1)/n of the per-rank
tensor size on each of the n ranks, or 2×(n−1)×size total per iteration:
1  |import torch.distributed as dist
2  |size = size_mb * 1024 * 1024 // 4
# float32 elements per GPU
3  |tensor = torch.ones(size, device=f'cuda:{local_rank}') 
4  |for _ in range(warmup):
5  |    dist.all_reduce(tensor, op=dist.ReduceOp.SUM) 
6  |torch.cuda.synchronize()
7  |start = time.time()
8  |for _ in range(iterations):
9  |    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
10 |torch.cuda.synchronize()
11 |elapsed = time.time() - start
12 |size_bytes = size_mb * 1024 * 1024
13 |n = world_size
14 |alg_bytes = size_bytes * n * iterations
15 |bus_bytes = size_bytes * 2 * (n - 1) * iterations  # ring: 2*(n-1)/n per rank 
× n
16 |ranks
17 |alg_bw_gb_s = alg_bytes / (1024**3) / elapsed
18 |bus_bw_gb_s = bus_bytes / (1024**3) / elapsed  # equals alg_bw * 2*(n-1)/n
Code explanation:
3: Tensor size in float32 elements on each GPU
• 
101
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 139 -->

5: AllReduce sums tensors across all ranks
15: Ring AllReduce moves ~2×(n−1)×size bytes on the network per iteration (NCCL may
pick tree instead)
Example output for 2 GPUs with NVLink (numbers vary by hardware and driver):
AllReduce Benchmark Results
World size: 2 GPUs
Tensor size: 100 MB per GPU
Iterations: 50
Total time: 0.248 seconds
Algorithm bandwidth: 40322.58 MB/s (39.38 GB/s)
Bus bandwidth (ring estimate): 40322.58 MB/s (39.38 GB/s)
For n = 2, the ring factor 2×(n−1)/n is 1, so algorithm and bus bandwidth coincide. For 4
GPUs, bus bandwidth is 1.5× algorithm bandwidth under the ring model.
Expected AllReduce bus bandwidth (message-size dependent; 100 MB is in a reasonable
range):
NVLink-connected GPUs: often tens of GB/s up to low hundreds of GB/s
PCIe-only GPU pairs: often ~10–50 GB/s
These are idx_c1ab1d66effective collective throughput numbers, not the peak NVLink link specs quoted in
datasheets (300–900 GB/s per GPU on Ampere–Hopper, up to 1.8 TB/s on Blackwell B200). If
you see much lower AllReduce bandwidth than the ranges above, check topology with 
nvidia‑smi topo ‑m. GPUs connected only via PCIe will show significantly lower bandwidth,
which affects what parallelism strategies are feasible.
Step 5: analyze results
Compare your measured bandwidths to theoretical values:
Metric
Your System
Expected Range
Notes
Single-GPU HBM
? GB/s
H100: 2-3 TB/s A100:
1.5-2 TB/s
Lower values
indicate memory
bottlenecks
Inter-GPU AllReduce
(NVLink)
? GB/s
tens–low hundreds
of GB/s (bus)
From Step 4:
message-size
dependent
• 
• 
• 
• 
Chapter 2
102

<!-- PDF page 140 -->

Metric
Your System
Expected Range
Notes
Inter-GPU AllReduce
(PCIe)
? GB/s
~10–50 GB/s (bus)
Much slower than
NVLink
What these numbers mean:
High HBM bandwidth but low inter-GPU bandwidth: Your system is good for
single-GPU workloads but will struggle with communication-heavy parallelism
(tensor parallelism, frequent AllReduce). Prefer FSDP/ZeRO or pipeline parallelism.
High inter-GPU bandwidth (NVLink): Your system can efficiently use tensor
parallelism and other communication-heavy strategies. All GPUs connected via
NVSwitch is ideal.
Low inter-GPU bandwidth (PCIe-only): Avoid tensor parallelism—communication
overhead will dominate. Stick with FSDP/ZeRO or pipeline parallelism where
communication is less frequent.
These measurements help you choose the right parallelism strategy for your hardware. In later
chapters, we'll see how DDP, FSDP, and other frameworks use these communication
primitives, but understanding the underlying bandwidth characteristics helps when
debugging performance issues.
For real workloads, you'll use the higher-level APIs in PyTorch or DeepSpeed, but
understanding what's happening underneath helps when things don't work as expected.
With this hardware foundation in place, we're ready to start building distributed training
systems. In Chapter 3, we'll dive into PyTorch DDP (DistributedDataParallel), which is the most
common way to do replicated data parallelism. DDP is the workhorse of distributed training—
it's what most production training pipelines use, and understanding how it works is essential
for building scalable AI systems. We'll cover the setup, common pitfalls, debugging techniques,
and how to optimize it for your workloads.
Code summary
nvidia‑smi: Command-line utility to monitor GPU status and utilization
torch.cuda.device_count(): Get the number of available CUDA devices
torch.cuda.get_device_name(): Get the name of a CUDA device
torch.cuda.is_available(): Check if CUDA is available
torch.distributed.get_world_size(): Get the total number of processes in the
distributed group
• 
• 
• 
• 
• 
• 
• 
• 
103
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 141 -->

torch.distributed.get_rank(): Get the rank of the current process
torch.distributed.get_backend(): Get the backend name (e.g., 'nccl', 'gloo')
nvidia‑ml‑py: Python library for querying NVIDIA GPU information
ibstat: Command to check InfiniBand adapter status
Notes and references
GPU memory capacity data from NVIDIA specifications: A100 (2020, 80GB), H100
(2022, 80GB HBM3), H200 (2023, 141GB HBM3e), B200 (2024, 192GB); each new
generation typically adds HBM capacity and NVLink bandwidth, so later flagship GPUs
follow the same trend even though the figure shows representative deployed SKUs.
Model memory requirements calculated from published parameter counts (see
@tbl:model-comparison) using BF16 precision (2 bytes per parameter): GPT-3 175B
(2020, ~350GB), LLaMA-2 70B (2023, ~140GB), DeepSeek-V2 236B (2024, ~472GB),
DeepSeek-V3 671B (2025, ~1342GB), DeepSeek-V4-Pro 1.6T (2026, ~3200GB). The
figure uses these disclosed milestones; larger approximate counts (marked ~ in the
table) are omitted. Values shown represent single-GPU memory requirements for
model weights only; actual training requires additional memory for gradients,
optimizer states, and activations, further necessitating distributed training.
Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways," Journal of
Machine Learning Research 24 (2023): 1–113, Appendix B (6N matmul FLOPs per token
and model FLOPs utilization). Kaplan et al., "Scaling Laws for Neural Language
Models," arXiv:2001.08361, 2020.
NVIDIA, "NVIDIA H100 Tensor Core GPU Architecture," whitepaper, 2022, https://
resources.nvidia.com/en-us-hopper-architecture (Transformer Engine with FP8;
up to 6× training throughput on transformer models vs A100). For independently
audited results on large language-model training, see NVIDIA, "Breaking MLPerf
Training Records with NVIDIA H100 GPUs," Technical Blog, 2023, https://
developer.nvidia.com/blog/breaking-mlperf-training-records-with-nvidia-
h100-gpus/ (MLPerf Training 3.0; GPT-3 175B and BERT with Transformer Engine and
FP8).
Exercises
GPU hardware inspector
Implement a comprehensive GPU hardware inspection function that gathers detailed
information about available GPUs.
• 
• 
• 
• 
1. 
2. 
3. 
Chapter 2
104

<!-- PDF page 142 -->

Requirements:
Function signature: 
inspect_gpu_hardware()
Return a dictionary with the following keys for each GPU: 
name: GPU name
memory_total_gb: Total memory in GB
memory_free_gb: Free memory in GB
compute_capability: Compute capability as a string (e.g., "9.0")
multiprocessor_count: Number of streaming multiprocessors
cuda_version: CUDA version
Handle the case where CUDA is not available (return empty list)
Print a formatted summary table showing all GPU information
Test your function:
import torch
gpu_info = inspect_gpu_hardware()
print(f"Found {len(gpu_info)} GPU(s)")
for i, info in enumerate(gpu_info):
print(f"\nGPU {i}:")
print(f"  Name: {info['name']}")
print(f"  Memory: {info['memory_total_gb']:.1f} GB total, "
f"{info['memory_free_gb']:.1f} GB free")
print(f"  Compute Capability: {info['compute_capability']}")
print(f"  Multiprocessors: {info['multiprocessor_count']}")
Memory requirement calculator
Implement a function to calculate memory requirements for training models with different
precisions and optimizer configurations.
• 
• 
◦ 
◦ 
◦ 
◦ 
◦ 
◦ 
• 
• 
105
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 143 -->

Requirements:
Function signature: 
calculate_training_memory(num_params, precision='bf16', optimizer='adam', 
batch_size=1, seq_length=2048)
Calculate memory for: 
Model parameters (weights)
Gradients (same size as parameters)
Optimizer states: 
Adam: 2× parameter size (momentum + variance)
SGD: 1× parameter size (momentum only)
Activations: approximate as batch_size × seq_length × hidden_size ×
num_layers × bytes_per_element
Precision options: 'fp32' (4 bytes), 'bf16'/'fp16' (2 bytes), 'int8' (1 byte)
Return a dictionary with breakdown: {'parameters': ..., 'gradients': ...,
'optimizer': ..., 'activations': ..., 'total': ...}
All values in GB
Test your function:
# 70B parameter model with BF16, Adam optimizer
memory = calculate_training_memory(
    num_params=70e9,
    precision='bf16',
    optimizer='adam',
    batch_size=4,
    seq_length=2048
)
print("Memory Requirements (GB):")
for key, value in memory.items():
print(f"  {key}: {value:.2f} GB")
Topology detection and analysis
Implement a function that parses nvidia‑smi topo ‑m output to detect GPU interconnect
topology.
• 
• 
◦ 
◦ 
◦ 
▪ 
▪ 
◦ 
• 
• 
• 
Chapter 2
106

<!-- PDF page 144 -->

Requirements:
Function signature: 
analyze_gpu_topology()
Use subprocess to run nvidia‑smi topo ‑m and capture output
Parse the topology matrix to identify: 
GPUs connected via NVLink (look for NV18, NV12, NV4)
GPUs connected only via PCIe (look for PIX, PXB)
All-to-all connectivity (all GPUs can reach all other GPUs via NVLink)
Return a dictionary with: 
num_gpus: Number of GPUs
nvlink_pairs: List of GPU pairs connected via NVLink
pcie_only_pairs: List of GPU pairs connected only via PCIe
has_all_to_all_nvlink: Boolean indicating if all GPUs have NVLink to all others
recommended_parallelism: Suggested parallelism strategy based on topology
Test your function:
import subprocess
topology = analyze_gpu_topology()
print(f"Number of GPUs: {topology['num_gpus']}")
print(f"NVLink pairs: {topology['nvlink_pairs']}")
print(f"PCIe-only pairs: {topology['pcie_only_pairs']}")
print(f"All-to-all NVLink: {topology['has_all_to_all_nvlink']}")
print(f"Recommended strategy: {topology['recommended_parallelism']}")
Parallelism strategy selector
Implement a function that recommends parallelism strategies based on model size, hardware
topology, and training requirements.
Requirements:
Function signature: 
recommend_parallelism_strategy(model_size_gb, num_gpus, topology_info, 
has_nvlink_all_to_all, training_type='training')
• 
• 
• 
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
◦ 
◦ 
• 
107
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 145 -->

Consider: 
Model size vs. single GPU memory
Topology (NVLink all-to-all vs. PCIe-only)
Training vs. inference requirements
Return a dictionary with: 
primary_strategy: Main parallelism approach (DDP, FSDP, TP, PP, or hybrid)
reasoning: Explanation of why this strategy was chosen
alternative_strategies: List of other viable options
estimated_gpu_count: Minimum GPUs needed
memory_per_gpu_gb: Estimated memory per GPU
Test your function:
# 70B model (140 GB in BF16) on 8 GPUs with NVLink all-to-all
strategy = recommend_parallelism_strategy(
    model_size_gb=140,
    num_gpus=8,
    topology_info={'has_all_to_all_nvlink': True},
    has_nvlink_all_to_all=True,
    training_type='training'
)
print(f"Recommended: {strategy['primary_strategy']}")
print(f"Reasoning: {strategy['reasoning']}")
print(f"Estimated GPUs needed: {strategy['estimated_gpu_count']}")
print(f"Memory per GPU: {strategy['memory_per_gpu_gb']:.1f} GB")
• 
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
◦ 
◦ 
Chapter 2
108

<!-- PDF page 146 -->

Expected learning outcomes
After completing these exercises, you should be able to:
Query GPU hardware properties programmatically using PyTorch and CUDA APIs
Calculate memory requirements for training large models with different precisions and
optimizers
Parse and interpret GPU topology information from nvidia‑smi
Identify NVLink vs PCIe connectivity between GPUs
Recommend appropriate parallelism strategies based on model size and hardware
topology
Understand the relationship between GPU interconnects and parallelism efficiency
• 
• 
• 
• 
• 
• 
109
GPU Hardware, Networking, and Parallelism Strategies

<!-- PDF page 147 -->




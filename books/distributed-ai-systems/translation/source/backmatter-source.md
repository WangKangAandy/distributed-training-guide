# Back matter and index

<!-- PDF page 542 -->

packtpub.com
Subscribe to our online digital library for full access to over 7,000 books and videos, as well as
industry leading tools to help you plan your personal development and advance your career.
For more information, please visit our website.
Why subscribe?
Spend less time learning and more time coding with practical eBooks and Videos from
over 4,000 industry professionals
Improve your learning with Skill Plans built especially for you
Get a free eBook or video every month
Fully searchable for easy access to vital information
Copy and paste, print, and bookmark content
At www.packtpub.com, you can also read a collection of free technical articles, sign up for a
range of free newsletters, and receive exclusive discounts and offers on Packt books and
eBooks.
• 
• 
• 
• 
• 


<!-- PDF page 543 -->

Other Books You May Enjoy
If you enjoyed this book, you may be interested in these other books by Packt:
GPU Programming with C++ and CUDA
Paulo Motta
ISBN: 9781805124542
Manage GPU devices and accelerate your applications
Apply parallelism effectively using CUDA and C++
Choose between existing libraries and custom GPU solutions
Package GPU code into libraries for use with Python
Explore advanced topics such as CUDA streams
Implement optimization strategies for resource-efficient execution 
• 
• 
• 
• 
• 
• 


<!-- PDF page 544 -->

Hands-On Software Engineering with Python
Brian Allbee
ISBN: 9781835888018
Distinguish software engineering from general programming
Break down and apply each phase of the SDLC to Python systems
Create system models to plan architecture before writing code
Apply Agile, Scrum, and other modern development methodologies
Use dataclasses, pydantic, and schemas for robust data modeling
Set up CI/CD pipelines with GitHub Actions and cloud build tools
Write and structure unit, integration, and end-to-end tests
Evaluate and integrate tools like Poetry, pytest, and Docker 
• 
• 
• 
• 
• 
• 
• 
• 


<!-- PDF page 545 -->

Python Illustrated
Maaike van Putten, Imke van Putten
ISBN: 9781836646334
Set up Python and write your first program
Understand variables, data types, and conditional statements
Use loops, lists, dictionaries, and tuples to handle data efficiently
Write and use functions to create reusable code
Manage files and understand object-oriented programming and inheritance
Debug your Python code to ensure it works flawlessly
Discover how you can keep learning and building beyond this book 
• 
• 
• 
• 
• 
• 
• 


<!-- PDF page 546 -->

Packt is searching for authors like you
If you're interested in becoming an author for Packt, please visit authors.packt.com and apply
today. We have worked with thousands of developers and tech professionals, just like you, to
help them share their insight with the global tech community. You can make a general
application, apply for a specific hot topic that we are recruiting an author for, or submit your
own idea.
Share your thoughts
Now you've finished Distributed AI Systems, we'd love to hear your thoughts! Scan the QR code
below to go straight to the Amazon review page for this book and share your feedback or leave
a review on the site that you purchased it from.
https://packt.link/r/1807301710
Your review is important to us and the tech community and will help us make sure we're
delivering excellent quality content.


<!-- PDF page 547 -->

Subscribe to Deep Engineering
Join thousands of developers and architects who want to understand how software is
changing, deepen their expertise, and build systems that last.
Deep Engineering is a weekly expert-led newsletter for experienced practitioners, featuring
original analysis, technical interviews, and curated insights on architecture, system design,
and modern programming practice.
Scan the QR or visit the link to subscribe for free.
https://packt.link/deep-engineering-newsletter


<!-- PDF page 548 -->

Index
Symbols
1F1B (One Forward One
Backward)
232
2D torus
73
3D torus
73, 74
A
A/B testing
413
A/B traffic splits
412
AI Cores
76
AI clusters
60
inference requirements
60
metrics
61 – 63
training requirements
60
AMD GPUs
85
ASCEND
336
AWS Trainium
76
AllGather
37, 38, 86
AllReduce
36, 37, 85, 115, 
116, 460
AlltoAll
46, 47
Ascend SuperPoD
79
accuracy benchmarking
464
activation checkpointing
193
using
193, 194
activation memory
optimizing
197
activation output
8 – 13
activation table
conventions
11
advanced DDP features
communication hooks
156, 157
gradient hooks
156
uneven inputs, handling
with join()
157, 158
advanced SLURM features
checkpointing
389
job arrays, for
hyperparameter tuning
387, 388
job dependencies
388
job resumption
389
salloc, for interactive jobs
388
agentic AI
486
distributed tool execution
487
reasoning agents
488
agents
need for distribution
486
aggregate sequential
read
66
algorithm bandwidth
101
all-gather
172, 173, 294
all-reduce
294
all-to-all communication
236
atomic checkpointing
155
autoscaling
415
availability
63, 71
B
B200
71
BF16 throughout
15
Blackwell (2024)
69
Broadcast
39
backpressure
415
backward prefetching
192
bandwidth testing
97
bandwidth-optimal
116
benchmarking
452 – 454
consequences, of
inadequate benchmarking
452
efficiency
453
inference benchmarking
461
percentile latencies
453
training benchmarking
454
block
82
buffers
117


<!-- PDF page 549 -->

bus bandwidth
101
C
CPU cores
66
CPU offloading
194, 195
CPU-GPU interaction
65
CUDA
memory hierarchy
84
thread indexing
83
using
84, 85
Cambricon MLU
77
Central Processing Unit
(CPU)
64
architecture
64
NUMA topology
65
requirements, for
distributed training
66
Colossal-AI
242
Context Parallelism
89, 95, 233, 234
c10d backend
161
cache-aware policy
344
canary deployments
413
checkpointing
best practices
155
challenge
480
checkpoints
loading
153
saving
153
chip programming
systems
81
chunked prefill
299
cluster throughput
62
clusters
59, 60
for HPC and AI training
365
cold start mitigation
415
collective operations
36
AllGather
37, 38
AllReduce
36, 37
AlltoAll
46, 47
Broadcast
39
Gather
42
Reduce
40, 41
ReduceScatter
45
Scatter
43
selecting
48
column parallelism
294
column-parallel linear
229
communication
optimizing
196
communication efficiency
62
communication hooks
156, 157
communication latency
63
computation sharding
versus state sharding
228, 229
computational power
57, 58
continuous batching
292
cost optimization
416
cost per token/sample
454
cross-modal
481
D
DCP API
187
DDP performance
bucket sizes, tuning
151
communication overlap
optimization
150
computation-
communication overlap,
analyzing
145, 146
gradient accumulation
149
mixed precision training
148, 149
optimizing
148
profiling
141
static graph optimization
152
torch.profiler.profile, using
141 – 143
unused parameters, finding
151
DDP training
debugging and
troubleshooting
133 – 141
DGX (Deep GPU
Xceleration)
70
Data Parallel (DP)
versus Distributed Data
Parallel (DDP)
113
Data Parallel Attention
(DP Attention)
348
Data Parallelism
339, 340
Data Parallelism (DP)
85, 113, 295, 
337
benefits
297
combining, with other
strategies
296
Index
512


<!-- PDF page 550 -->

Replicated Data Parallelism
(DDP)
89
Sharded Data Parallelism
(FSDP/ZeRO)
89
trade-offs
297
DataLoader
single-process, versus
multi-process
124
Decoder-only
transformer architecture
277, 278
DeepSpeed
218
with SLURM
380 – 383
DeepSpeed-Ulysses
236 – 238
Detokenizer
325
Differential Privacy
484
DistributedDataParallel
(DDP)
48, 49, 202
AllReduce operation
115, 116
best practices
158, 159
buffer synchronization
117
common patterns
158, 159
communication-
computation overlap
114, 115
computation-
communication overlap
implementation
118
device selection, best
practices
125
forward pass
implementation
117
gradient bucketing
114
gradient scaling
116
internal working
111, 112
mixed precision
116
single node example
126 – 128
with SLURM
377 – 379
with transformer
162
DistributedDataParallel (DDP) workflow
backward pass
112
forward pass
112
gradient synchronization
112
parameter update
113
DistributedSampler
49, 125
using
121 – 123
decision tree
22
distributed AI
bottlenecks
474
current situation
473
emerging trends
474
evolution
473
distributed AI stack
31 – 33
distributed
communication
85, 86
distributed inference
319
distributed jobs
launching
50
distributed optimizer
243
distributed systems
1
performance gap
451
distributed tracing
415
distributed training
environment setup
24, 25
extended training
28, 29
multi-GPU distributed
training
26
single-GPU baseline
25
throughput scaling
30
distributed training frameworks
with SLURM
376
dynamic model selection
412
E
Edge TPU
77 – 79
Elastic MoE
475
End-to-End Request
Latency (e2e_latency)
462
Ethernet
80
Executor
292
Expert Parallelism (EP)
90 – 92, 95, 238
– 240, 293, 299,
337, 341
behavior, modifying
303
edge AI
476
edge-capable models
476
edge-cloud
477
efficiency
453
elastic
160
elastic agent
161
elastic data parallelism
160
elastic training
480
launching
161
using
162
working
160
513
Index


<!-- PDF page 551 -->

energy efficiency
63
environment variables
121
etcd backend
161
etcd-v2 backend
161
execution models
81
F
FLOPS per Watt
63
FP8 training
244
FSDP issues
deadlocked
201
debugging
201
incorrect results
202
Out of Memory (OOM)
201
slow training
201
FSDP training
profiling
195, 196
FSDP via SPMD
172
FSDP1
171, 176, 182
policies
184
versus FSDP2
174, 175
wrapper
184
FSDP2
172, 175 – 177, 
182, 203, 240
compiler integration
205
device mesh
178
hierarchical sharding
181
mixed precision policy
185
other integrations
205
parameters
179, 180
FashionMNIST
26
FedProx
484
Fully Sharded Data
Parallel (FSDP)
171
data loading
204
debugging tools
202
gradient clipping
204
initialization best practices
204
mixed precision
204
practical tips
203
progressive optimization
204
via SPMD for TPU/XLA
205
with SLURM
379, 380
working
173
failure detection
480
fault tolerance
415
fault-tolerant
160
feature-based routing
412
federated learning
482, 483, 486
for LLMs
485
federated techniques
484
fine-grained
multithreading (FGMT)
83
flat-parameter design
174
floating-point operations
per second (FLOPS)
57, 58
flower framework
485
forward prefetching
191
foundation models
18
full state dict
190
G
GCP/Google channels
75
GPU Workers
325
GPU hardware
inspecting
97, 98
GPU utilization
62
GPUDirect RDMA
80
GPipe schedule
232
Gather
42
Gemini
242
GenAI-Bench
464
Graphics Processing Unit
(GPU)
66
architecture features
71, 72
architecture milestones
69
compute architecture
66 – 68
distributed training,
considerations
69
memory architecture
66 – 68
product families
70
selecting
71
versus Neural Processing
Unit (NPU)
78
versus Tensor Processing
Unit (TPU)
74, 75
gradient accumulation
16
gradient bucketing
114
gradient compression
490
gradient hooks
156
gradient scaling
116
Index
514


<!-- PDF page 552 -->

grid
82
H
H100
71
H200
71
HGX (Hyperscale GPU
eXchange)
70
Hopper (2022)
69
Huawei Ascend
76
Hybrid Parallelism
241, 249, 341
configuration patterns
252
configuration, selecting
250, 251
hybrid configuration,
building
250
operational realities
251
performance optimization
best practices
251
two-axis view
249, 250
hardware inspection
97
hardware topology
inspecting
98
heterogeneity
challenges
484
hierarchical parallelism
478
hierarchical partitioning
(hpZ)
226
high-speed interconnects
79 – 81
hybrid sharding (HSDP)
205
hyperscaler stacks
79
I
InfiniBand
80, 198
Intelligent Inference
Scheduling
431, 435
Inter-node (InfiniBand)
63
Inter-token Latency
(ITL)
463
Intra-node (NVLink)
63
inference
20, 267
inference NPUs
versus training NPUs
77
inference benchmarking
461
cold start, versus warm
performance
465
custom inference
benchmarks
465
inference accuracy,
validating
466, 467
key inference metrics
461 – 464
multi-step models
466
reasoning
466
tools
464
inference strategy
decision tree
94, 95
considerations
96
inter-GPU communication
benchmarking
100 – 102
interleaved pipelines
232
J
JAX
73
K
KServe
431
KV cache
267, 276
solution
283 – 285
KV cache fragmentation
problem
287, 288
KubeAI
431
Kubernetes
416
LLM serving, deploying
417, 418
URL
416
k3d
419
for local development
419 – 421
URL
419
versus llm-d
440, 441
vLLM, deploying on
421 – 423
L
LLM serving
deploying, on Kubernetes
417, 418
LatentMoE
475
learning phase
20
least connections
412
linear scaling
61
llm-d
431, 434
deployment architecture
433, 434
Disaggregated Prefix
Caching
432
Hardware Support
432
515
Index


<!-- PDF page 553 -->

Intelligent Inference
Scheduling
431
monitoring and
observability
436
Multi-Model serving
436 – 439
path selection
436
Prefill/Decode
Disaggregation
432, 435
Variant Autoscaling
432
versus k3d
440, 441
well-lit paths
435
Wide Expert-Parallelism
435
load balancing
412
least connections
412
round-robin
412
weighted balancing
412
M
MIG (Multi-Instance
GPU)
72
MTBF (Mean Time
Between Failures)
63
MTTR (Mean Time To
Recovery)
63
MXFP8
5
Matrix Multiply Unit
(MXU)
73
Megatron
217, 228
complete training example
248
context parallelism
234
distributed optimizer
243
Pipeline Parallelism
231, 232
real-world training
configurations
245 – 248
sequence parallelism
233
Tensor Parallelism (TP
229, 230
Megatron Core
242
Megatron-FSDP
242
Megatron-LM
with SLURM
383 – 387
MoE architecture
300
decoder layer structure
301
expert structure
302
routing mechanism
302, 303
MoSE (Mixture of
Slimmable Experts)
475
Model FLOPS Utilization
(MFU)
61
Mooncake
336
PD disaggregation
350, 351
Multi-Engine routing
427 – 430
Multi-Model routing
424 – 427
Multi-Node FSDP
checkpointing
199
network configuration
198
scaling considerations
200
setting up
198
SLURM integration
199, 200
manual sharded
checkpointing
188, 189
memory
66
memory efficiency
454
memory fragmentation
286
memory profiling
197
metrics collection
415
micro-batches
231
mixed precision
15, 116, 184
mixture of experts
475
modalities
482
model parallelism
85, 89, 113
Context Parallelism
89
Expert Parallelism (EP)
90
Pipeline Parallelism (PP)
90
Sequence Parallelism
89
Tensor Parallelism (TP)
89
model resource requirements
estimating
5
GPU
17
inference
16, 17
memory
6 – 16
real-world considerations
17
model selection
416
modern AI
distribution
2
scale challenge
4
modern AI model
lifecycle
19, 20
inference
20
serving
21
training
20
multi-agent patterns
487
hierarchical processing
487
parallel processing
487
sequential processing
487
Index
516


<!-- PDF page 554 -->

multi-node DDP
128
architecture
129
environment variables
132
example
132
network configuration
131
profiling
146 – 148
SLURM, using
130
training
129, 130
multi-node SGLang
deployment
342
cache locality
345
fault tolerance
345
load balancing
344
router policies
344
router-based multi-node
deployment
343, 344
session affinity
345
with tensor parallelism
342
multi-node training
233
multi-process data loading
working
125
multi-tenant GPU sharing
489
N
NCCL
85
NIXL
336
NVFP4
5
NVIDIA Nsight Systems
456
NVLink
79
NVLink-C2C
72
NVMe storage
66
NVSwitch
80
Neural Processing Unit
(NPU)
76
architecture
77
inference
77
interconnects
78
landscape
79
scaling
78
significance
76
software stack
78
training
77
versus Graphics Processing
Unit (GPU)
78
O
observability
415
distributed tracing
415
metrics collection
415
structured logging
415
opaque XLA compilation
errors
75
operator fusion
326, 331
optical circuit switching
(OCS)
73, 74
optimizer state
6, 7
original FSDP
175
out of memory problem
291
P
P99 latency
63
PCIe
79
PCIe lanes
66
PUE (Power Usage
Effectiveness)
63
PagedAttention
287
connection, to distributed
inference
291
padding FLOPs, eliminating
289 – 291
working
288, 289
Pipeline Parallelism (PP)
90 – 92, 95, 
231, 232, 293, 
298, 337 – 341
PyTorch profiler
456
parallelism
86, 478
communication revolution
478
composition patterns
90, 91
data parallelism
89
determination
88
hierarchical parallelism
478
model parallelism
89
right strategy, selecting
252 – 254
ring attention
479
sequence parallelism
479
strategies, combining
90, 304 – 306
taxonomy table
87
per-GPU throughput
62
per-parameter sharding
175
percentile latencies
453
517
Index


<!-- PDF page 555 -->

performance
benchmarking
464
pipeline bubble problem
298
policy
184
power-of-two-choices
policy
345
prediction/generation
phase
20
prefetching
191, 192
backward prefetching
192
forward prefetching
191
prefill/decode (PD)
disaggregation
334, 335
architecture
335
setup
336
transfer engines
336
process group
34
initializing
34, 35
production LLM serving system
anatomy
407 – 411
production deployment
patterns
348
production serving stack
API gateway
408
Model Runner
408
monitoring and
observability
408
Tokenizer Service
(optional)
408
production system
21
programming models
81
Q
quantization
291, 490
quantized gradients
(qgZ)
227
quantized weights (qwZ)
226
R
RDMA (Remote Direct
Memory Access)
80
RNG state
saving
154
ROCm
85
RadixAttention
319, 326 – 328
ReMoE
475
Reduce
40, 41
ReduceScatter
45, 85
Replicated Data
Parallelism (DDP)
89 – 91
Request Queue
324
Requests per Second
(RPS)
462
ResNet18
26
RoCE (RDMA over
Converged Ethernet)
80
Router
325
ranks
34
reduce-scatter
172, 173
reliability metrics
63, 415
rendezvous
160
rendezvous backend
161
request-level parallelism
94
request-level routing
320
resource management
489
resource utilization
62
ring AllReduce
115
ring attention
234, 479
ring topology
115
round-robin
344, 412
router-based DP
341
routing
A/B traffic splits
412
dynamic model selection
412
feature-based routing
412
row parallelism
294
row-parallel linear
229
S
SGLang
319, 320
architecture
324, 325
basic multi-node
deployment
349
Data Parallel Attention (DP
Attention)
348
Data Parallelism
339, 340
Docker setup
320 – 323
expert for MoE models
346, 347
Hybrid Parallelism
341
installation
320
MoE model, with EP+TP
352
Index
518


<!-- PDF page 556 -->

operator fusion
331
parallelism strategies
337
PD disaggregation, with
Mooncake
350, 351
Pipeline Parallelism
339
prefill/decode (PD)
disaggregation
334, 335
prerequisites
320
RadixAttention
326 – 328
router-based distributed
architecture
332, 333
session affinity, testing
351, 352
speculative decoding
347
Tensor Parallelism
338
XGrammar
329, 330
zero-overhead scheduler
331, 332
SGLang Runtime (SRT)
324
SGLang model gateway
architecture
333
SIMD execution units
85
SIMT (Single Instruction,
Multiple Thread
82
SIMT, over SIMD
branch divergence
83
data alignment
83
dynamic grouping
83
programming model
83
SLURM
architecture
367
common issues,
troubleshooting
394, 395
distributed training,
profiling
392, 393
environment variables
373 – 375
for AI training
366
job monitoring
390
logging and output
391
multi-node cluster,
simulating
369
setting up, for multi-GPU
training
368
setup and verification
370
useful links
396
with DDP
377 – 379
with DeepSpeed
380 – 383
with FSDP
379, 380
with Megatron-LM
383 – 387
SLURM, best practices
checkpointing strategy
393
failures, handling
394
resource allocation
393
SPMD (Single Program,
Multiple Data)
81, 82, 294
in distributed training
85
Scaffold
484
Scatter
43
Scheduler
292, 325
Sequence Parallelism
89, 92, 231 – 
233, 479
Sharded Data Parallelism
(FSDP/ZeRO)
89 – 91
Sparse Core
73 – 75
SuperPOD
70, 76
salloc command
388
sbatch
for batch submission
372, 373
scale compute
59
scale memory
59
scale storage
59
scaling efficiency
454
scheduler-executor-
worker pattern
292
sequence length
233
serving
21
shortest-queue policy
345
single-GPU baseline
182
single-GPU memory bandwidth
measuring
99, 100
single-node DDP
setting up
118
slurmctld
367
slurmd
367
slurmdbd
367
speculative decoding
347
spot instances
416
squeue
390
srun
for interactive execution
371, 372
state sharding
217, 228
versus computation
sharding
228, 229
structured logging
415
systolic arrays
73
519
Index


<!-- PDF page 557 -->

T
T5 (FLAN-T5)
182
TPU 8t workloads
75
TPU 8t/8i
73
TPU Pod
architecture
73
TPU7x/Ironwood
73
Tensor Cores
71
Tensor Parallelism (TP)
89, 92, 95, 228
– 230, 293, 294,
337, 338, 341
benefits
294
usage
295
Tensor Processing Unit
(TPU)
72
architecture
73
generations
73
programming model
75
significance
72
Sparse Core
75
versus Graphics Processing
Unit (GPU)
74, 75
TensorFlow through XLA
73
Through Pascal (2016)
69
Time to First Token
(TTFT)
462
Tokenizer
324
Tokens per Second (TPS)
462
Torch Distributed Elastic
(TDE)
160
Torchcomms
478
Trainium
79
Trainium2
76
Transformer Engine
71
Trillium
73
text generation process
279
decode
281 – 283
prefill
280
thread
82
throughput
62
top-k sparsification
490
torch.profiler.profile
using, for DDP analysis
141 – 143
torchrun
126
using
118 – 120
traffic shifting
413
training
20, 267
training NPUs
versus inference NPUs
77
training benchmarking
454
bottleneck analysis, scaling
460
custom training benchmark
457
distributed training
accuracy, validating
458, 459
key training metrics
455
network and
communication profiling
459, 460
scaling efficiency,
measuring
458
training stage
13 – 16
training strategy
decision tree
91, 92
considerations
94
tree AllReduce
115, 116
V
Volta and Ampere
(2017-2020)
69
v5e/v5p
73
vLLM
268
architecture
292, 293
basic setup, with Tensor
Parallelism
306
conda, used for installation
273
custom chunked prefill
configuration
307
deploying, on k3d
421 – 423
deployment modes, for
data parallelism
296, 297
Docker setup
268 – 272
installation
268
multi-node, with TP and PP
306
offline inference
274
online inference
275
parallelism strategies
293
pip, used for installation
273
prerequisites
268
profiling, with Nsight
Systems
308
uv, used for installation
272
vLLM production-stack
431
Index
520


<!-- PDF page 558 -->

von Neumann
architecture
64
W
Wan2.2
176
warp
82
warp execution
82
weighted balancing
412
well-lit paths
435
workers
293
workload distribution
489
wrap policy
184
X
XGrammar
326, 329
structured output decoding
329, 330
XLA (Accelerated Linear
Algebra)
75
Z
ZeRO
202
ZeRO++
226 – 228
ZeRO-1
218 – 220
ZeRO-2
220, 221
ZeRO-3
221
ZeRO-Infinity
223 – 225
ZeRO-Offload
222
zero-overhead scheduler
319, 326, 331
521
Index


<!-- PDF page 559 -->



<!-- PDF page 560 -->




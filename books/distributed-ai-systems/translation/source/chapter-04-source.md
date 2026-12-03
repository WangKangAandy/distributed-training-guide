# Chapter 4: Scaling with Fully Sharded Data Parallel (FSDP)

> English source extracted from PDF pages 208-253.

<!-- PDF page 208 -->

4
Scaling with Fully Sharded Data
Parallel (FSDP)
Training models larger than single GPU memory with parameter sharding
The data center is the new unit of computing.
Jensen Huang, CEO of NVIDIA
From DDP to FSDP
Fully Sharded Data Parallel (FSDP) is 
idx_ab5950a1a training strategy that shards model parameters,
gradients, and optimizer state across multiple devices so that each device holds only a fraction
of the full model. In Chapter 3, we used DDP, which replicates the entire model on every GPU—
effective when the model fits in a single GPU's memory. When the model (plus gradients and
optimizer state) exceeds that memory, DDP is no longer viable. FSDP addresses this by
distributing the model and its training state across GPUs, so you can train models that are
larger than the memory of any one device.
PyTorch provides two main FSDP APIs for GPU training, plus a separate implementation for
TPU:
FSDP1 (FullyShardedDataParallel): The 
idx_809e7607original wrapper class using a flat-
parameter approach.
•

<!-- PDF page 209 -->

FSDP2 (fully_shard()): The 
idx_c6c45b6fnewer per-parameter-sharding design, accessed via 
fully_shard(). Simpler, more flexible, and the direction PyTorch is moving.
FSDP via SPMD (SpmdFullyShardedDataParallel): For XLA/TPU devices, using
GSPMD for automatic 
idx_17042fd0parallelization.
Throughout this chapter, we use FSDP (without a number) when discussing the general
technique—sharding parameters, all-gather, reduce-scatter—that applies to both APIs. When
the distinction matters, we say FSDP1 or FSDP2 explicitly.
This chapter focuses on FSDP2 for GPU training—it's the recommended approach for new
projects on CUDA devices. FSDP1 still works and remains in use in production codebases; for
example, Wan2.2 uses PyTorch FSDP together with DeepSpeed Ulysses for multi-GPU
inference.[1] We summarize FSDP1 below and then concentrate on FSDP2. For TPU training, see
FSDP via SPMD for TPU/XLA.
Why FSDP enables Larger-Than-Memory models
The basic idea is straightforward: instead of keeping the full model on every GPU, you split it
up. Each GPU holds a shard of the parameters. During forward pass, you all-gather the idx_6a873620
parameters you need. During backward, you compute gradients on the local shard, then 
reduce-scatter to 
idx_2c72518eaggregate across GPUs.
But let's dig deeper into why this matters. When training a large model with DDP, each GPU
needs to store:
Model parameters: The weights themselves. For a 7B parameter model in BF16, that's
7B × 2 bytes = 14 GB.
Gradients: Same size as parameters. Another 14 GB for BF16.
Optimizer states: For Adam, momentum and variance are 2× the parameter size in
FP32. That's 7B × 4 bytes × 2 = 56 GB.
Activations: Depends on batch size and sequence length, but can easily be tens of GB
for large models
So for a 7B model with Adam, parameters, gradients, and optimizer states alone are 14 + 14 + 56
= 84 GB per GPU—more than an 80 GB H100 can hold, and activations are not yet counted.
Mixed-precision Adam also keeps an FP32 master copy of the weights (~28 GB more for 7B), so
the realistic DDP footprint is closer to 112 GB. With FSDP, those components are sharded across
GPUs: each device holds 1/N of each (N = number of GPUs). With 8 GPUs, that is 84 / 8 = 10.5
GB per GPU for the three items above, leaving headroom for activations. In practice, that is the
difference between fitting the same 7B model on 8 GPUs with FSDP versus not fitting on a
single 80 GB GPU with DDP.
• 
• 
1. 
2. 
3. 
4. 
Chapter 4
172

<!-- PDF page 210 -->

Figure 4.1: Per-GPU memory: DDP vs. FSDP for a 7B model
Figure 4.1 illustrates the comparison: with DDP, each GPU holds the full 84 GB (parameters,
gradients, and optimizer state) and exceeds an 80 GB device; with FSDP, memory per GPU falls
as 84/N, and at 8 GPUs the 10.5 GB per GPU leaves room for activations.
How FSDP works
The core idea 
idx_6a4403bb ehind FSDP comes from the ZeRO (Zero Redundancy Optimizer) paper from
Microsoft Research (2019).[2] ZeRO observed that in data-parallel training, each GPU holds a
full copy of the model, gradients, and optimizer state—most of which is redundant. By
partitioning these across GPUs and gathering them only when needed, you can train much
larger models without changing the underlying data-parallel algorithm. We cover ZeRO in
detail in Chapter 5; here we focus on PyTorch's native implementation of these ideas.
PyTorch's FSDP implements
idx_e4c7a03f this idea using two collective operations. During forward pass,
when a layer needs its parameters, FSDP all-gathers them from all GPUs—temporarily
reconstructing the full parameter tensor (see Chapter 1). After the layer 
idx_e531efe0finishes, the gathered
Activations are not sharded
FSDP shards only parameters, gradients, and optimizer state—not activations. Each
GPU still stores activations for its share of the batch during forward and backward, so
activation memory remains a per-GPU cost. Techniques like activation checkpointing
(recomputing activations in backward instead of storing them) are often used with
FSDP to free headroom for the temporarily all-gathered parameters.
Note
173
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 211 -->

parameters are freed. During backward pass, gradients are computed locally on the full
(temporarily gathered) parameters, then reduce-scattered across GPUs so each GPU ends up
with its shard of the aggregated gradients (see Chapter 1).
Figure 4.2: FSDP: All-Gather in forward, Reduce-Scatter in backward
Figure 4.2 illustrates these two steps. In the left panel (forward), each rank holds one
parameter shard (1/N); after All-Gather, every rank has the full parameters temporarily. In the
right panel (backward), each rank has full gradients; after Reduce-Scatter, each rank keeps only
its shard of the reduced gradients (1/N).
The key insight is that you don't need all parameters at once. Neural networks process layers
sequentially—forward through layer 1, then layer 2, and so on. FSDP exploits this by all-
gathering parameters for the current layer, using them, then freeing them before moving to the
next layer. This is why activation checkpointing pairs well with FSDP: it reduces activation
memory, leaving room for the temporarily all-gathered parameters.
FSDP1 vs FSDP2: the evolution
PyTorch's original 
idx_07420e11FSDP (released in 2021, often called FSDP1) used a flat-parameter design idx_fc8c3166
borrowed from FairScale's implementation. It flattens all parameters in a wrapped module into
a single contiguous FlatParameter tensor, then shards that tensor across GPUs. This worked,
but had limitations: all parameters in a group had to share the same dtype, frozen parameters
needed separate groups, and the flattening made it harder for compilers to optimize
communication patterns.
Chapter 4
174

<!-- PDF page 212 -->

FSDP2 (introduced in 2024 via PyTorch RFC #114299[3]) takes
idx_f0505d52 a different approach: per-
parameter sharding using 
idx_3abfe9cdDTensor with Shard(0). Instead of flattening, it shards each
parameter tensor individually on dimension 0. A linear layer weight of shape (4096, 1024)
with 4 GPUs becomes four shards of shape (1024, 1024)—each rank holds one quarter of the
rows. No flattening, no FlatParameter class. When dimension 0 isn't evenly divisible by the
world size, FSDP2 pads the tensor; very small parameters may be replicated instead of sharded.
Figure 4.3: FSDP1 vs FSDP2 parameter layout
Figure 4.3 illustrates the difference. FSDP1 (left) concatenates parameters W1, W2, W3 into a
single flat tensor before sharding across ranks. FSDP2 (right) shards each parameter
independently on dimension 0—each rank holds a slice of every parameter.
The per-parameter
idx_fe52fbba design is simpler (~3k lines of code vs ~14k for FSDP1) and more flexible.
You can mix dtypes (some parameters in fp8, others in bf16), keep frozen and trainable
parameters in the same group, save sharded checkpoints without gathering, and give
compilers visibility into individual parameters for better optimization. The collectives are the
same—All-Gather and Reduce-Scatter—but the parameter layout is fundamentally different.
Original FSDP (FSDP1)
The original FSDP (often called FSDP1) is
idx_88ca8f3d the wrapper class FullyShardedDataParallel in 
torch.distributed.fsdp. It flattens the parameters of each wrapped module into a single 
FlatParameter object (one instance of the class) and shards that across ranks; the same all-
175
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 213 -->

gather and reduce-scatter idx_8944b7f3ideas apply. Usage is similar to DDP: you wrap the model (or
submodules via wrap()), then train as usual.
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 style
    device_id=torch.cuda.current_device(),
)
You can use FSDP.set_state_dict_type() and StateDictConfig / OptimStateDictConfig for
checkpointing; mixed precision is configured via MixedPrecision.
Although FSDP2idx_b803a205 is the recommended API for new projects, FSDP1 remains relevant for
technical reasons beyond simple legacy inertia. Consider Wan2.2, an 
idx_9c653f03open-source video
generative model that
idx_386af3f3 still uses FSDP1.[1]
First, Wan2.2 relies on DeepSpeed Ulysses for sequence parallelism to handle high-resolution
video frames. Ulysses uses specific all-to-all patterns for attention head distribution that were
hardened against FSDP1's interface. While FSDP2's DeviceMesh is designed for multi-
dimensional parallelism, hybrid FSDP + Ulysses setups often find FSDP1's hooks into 
distributed_c10d group calls more stable and predictable.
Second, the Mixture-of-Experts architecture (27B total / 14B active parameters) requires
precise control over non-uniform sharding. FSDP1's manual wrapping strategy via 
ModuleWrapPolicy gives developers granular control when experts are swapped or offloaded
dynamically across timesteps—often easier to debug than FSDP2's fully_shard annotations
for this use case.
Third, the model uses UMT5-XXL for text encoding, a massive frozen parameter block. Many
optimized T5 wrappers in the Hugging Face ecosystem are built for FSDP1's 
ShardedGradScaler and auto-wrap policies. Moving the entire pipeline (encoder + DiT + VAE)
to FSDP2 would require rewriting the T5 integration to avoid mixed-version distributed errors.
When you encounter or extend such projects, understanding the wrapper-class style and flat-
parameter behavior of FSDP1 becomes essential.
Chapter 4
176

<!-- PDF page 214 -->

FSDP2: the per-parameter sharding API
For new projects, FSDP2 offers
idx_dad43717 a cleaner design. Instead of wrapping modules in a class, FSDP2
uses fully_shard() as a function that modifies modules in place—more functional and
composable. This is a significant departure from the original FSDP, which used a wrapper class
similar to DDP.
Here's what the API looks like. A complete runnable example is in code/train_fsdp2.py:
torchrun --nproc_per_node=2 code/train_fsdp2.py
The core pattern:
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh
# Initialize device mesh
mesh = init_device_mesh("cuda", (world_size,))
# Apply FSDP to your model
fully_shard(
    model,
    mesh=mesh,
    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
)
The key difference from the original FSDP is that fully_shard() modifies the model in place. It
doesn't return a wrapped model—your model becomes an FSDP model. This makes it easier to
compose with other transformations and works better with torch.compile.
For a minimal transformer example with hierarchical sharding (each block wrapped
separately), see code/fsdp2_basic.py:
torchrun --nproc_per_node=2 code/fsdp2_basic.py
177
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 215 -->

Device mesh: the foundation
The DeviceMesh is a new
idx_8bb0fc09 abstraction in PyTorch that represents a logical arrangement of
devices. For FSDP, you typically use a 1D mesh (all GPUs in a single dimension):
from torch.distributed.device_mesh import init_device_mesh
# 1D mesh for standard FSDP (4 GPUs)
mesh = init_device_mesh("cuda", (4,))
This creates a mesh where all GPUs are arranged in a single dimension. For 4 GPUs, this is
[0, 1, 2, 3].
For very large clusters, full sharding across all GPUs can create excessive cross-node
communication. Hybrid Sharded Data Parallel (HSDP) addresses this by sharding parameters
only within each node while replicating across nodes—trading some memory for reduced
inter-node traffic. We cover HSDP in detail in Hybrid sharding; for now, here's how to set up a
2D mesh:
# 2D mesh for hybrid sharding
# 2 nodes × 4 GPUs per node = 8 GPUs total
mesh = init_device_mesh("cuda", (2, 4))
This arranges GPUs in a 2D grid, which is useful for very large-scale training where you want to
shard within a node but replicate across nodes.
Figure 4.4: Device Mesh: 1D (FSDP) vs 2D (HSDP)
Figure 4.4 shows the two mesh configurations. In the 1D mesh (left panel), four GPUs labeled
R0–R3 form a single sharding group—each GPU holds a different shard of every parameter. In
the 2D mesh (right panel), N0 and N1 represent two physical nodes (e.g., two servers
Chapter 4
178

<!-- PDF page 216 -->

connected via InfiniBand). Within each node, GPUs are sharded along dim 1 (the green arrow),
so R0–R3 in N0 each hold different parameter shards. Across nodes, GPUs at the same position
share identical shards along dim 0 (the red arrow)—R0 in N0 and R4 in N1 hold the same data.
This hybrid approach keeps the heavy all-gather traffic within the fast intra-node interconnect
(NVLink) while only exchanging gradients across the slower inter-node network.
Key parameters
The fully_shard() function 
idx_751207a3accepts several parameters that control sharding behavior. The 
mesh parameter specifies the DeviceMesh over which to shard—typically a 1D mesh for
standard FSDP or a 2D mesh for hybrid sharding (HSDP).
The most important parameter is reshard_after_forward, which controls the memory-
communication tradeoff. When set to True (the default), parameters are resharded
immediately after each layer's forward pass, freeing memory but requiring an additional all-
gather during backward. This corresponds to ZeRO-3 behavior. Setting it to False keeps
parameters in memory after forward, which uses more memory but eliminates the backward
all-gather—similar to ZeRO-2. You can also pass an integer to reshard to an intermediate size;
for example, reshard_after_forward=2 shards across only 2 GPUs instead of all GPUs,
mimicking ZeRO++'s hybrid parameter zero (hpZ).
For most memory-constrained 
idx_90ca057bscenarios, the default True is the right choice. If you have
memory headroom and communication is your bottleneck, try False.
Figure 4.5: reshard_after_forward: True vs. False
179
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 217 -->

Figure 4.5 compares the two modes. Each row shows the forward (Fwd) and backward (Bwd)
passes for a two-layer model. The colored blocks represent: AG (All-Gather, purple) for
collecting sharded parameters, L1/L2 (Compute, yellow) for layer computation, and RS
(Reduce-Scatter, red) for distributing gradients. With reshard_after_forward=True (top),
parameters are freed after each layer's forward pass (marked "free") and must be all-gathered
again in backward—this keeps memory low but doubles the all-gather communication. With 
False (bottom), parameters stay in memory after forward (marked "keep"), so the backward
pass skips all-gather entirely—higher peak memory but less communication.
Mixed precision is configured through mp_policy. You specify param_dtype for parameter
storage (e.g., torch.bfloat16), reduce_dtype for gradient reduction (often torch.float32 for
numerical stability), and optionally output_dtype for layer outputs:
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
)
Because FSDP2 shards per-parameter rather than flattening into a single buffer, you can mix
dtypes freely—some layers in fp8, others in bf16. The original FSDP required all parameters in a
group to share the same dtype.
Finally, offload_policy enables CPU offloading when GPU memory is exhausted:
from torch.distributed.fsdp import CPUOffloadPolicy
fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
Offloading introduces a 
idx_17c4331cperformance cost, so treat it as a last resort after exhausting other
memory optimizations. The slowdown varies widely depending on PCIe generation, CPU
memory bandwidth, and optimizer state size—rough empirical ranges are 20–50% for CPU
offloading.
Chapter 4
180

<!-- PDF page 218 -->

Hierarchical sharding
Beyond these per-call idx_38e0b22cparameters, FSDP2 gives you control over where in the model hierarchy
sharding boundaries are placed. You can apply fully_shard() at different levels—for example,
wrapping individual transformer blocks while leaving the embedding layer unsharded:
# Shard each transformer layer individually
for layer in model.transformer.layers:
    fully_shard(layer, mesh=mesh)
# Don't shard the embedding layer (it's small)
# fully_shard(model.embedding, mesh=mesh)  # Skip this
This gives you fine-grained control over what gets sharded. Small layers (like embeddings)
might not benefit from sharding and can add communication overhead, so you can leave them
unsharded.
Figure 4.6 contrasts the two approaches. Both panels show a transformer model with an
embedding layer (Embed), four transformer blocks (Block 0–3), and an output head (Head).
The red dashed boxes indicate FSDP unit boundaries. With hierarchical sharding (left), each
transformer block is wrapped as a separate FSDP unit by calling fully_shard(block) in a loop,
while the embedding and head remain unsharded. This means all-gather and reduce-scatter
happen at block boundaries, enabling prefetching (the next block's parameters can be gathered
while the current block computes) and fine-grained memory management (only one block's
full parameters need to be in memory at a time). With flat sharding (right), a single 
fully_shard(model) call wraps the entire model as one FSDP unit. This is simpler but requires
gathering all parameters at once, leading to higher peak memory.
181
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 219 -->

Figure 4.6: Hierarchical vs flat sharding
A complete working example: T5 summarization with
FSDP
A complete runnable example in code/FSDP/ trains T5 (FLAN-T5)[4] for text summarization
with both FSDP1 and FSDP2, including checkpointing, mixed
idx_ee28ffd1 precision, and example training
logs.
The example provides three entry points so you can compare single-GPU training, FSDP1, and
FSDP2 on the same task and model:
FSDP1: T5_training_FSDP1.py wrapsidx_c01d61eb FLAN-T5 with FullyShardedDataParallel, 
ShardingStrategy.FULL_SHARD, mixed precision, and FSDP1-style state dict handling.
Use it when working with codebases that still rely on the original FSDP API.
FSDP2: T5_training_FSDP2.py uses fully_shard() and the Distributed Checkpoint
(DCP) API; this is the
idx_3b65bd53 recommended script for new projects.
Single-GPU baseline: T5_training_Single.py trains the same model on one GPU (no
FSDP), useful for checking
idx_ae9c9dc6 correctness and for comparing memory and throughput.
All scripts live in code/FSDP/. Before running the training scripts, download the WikiHow
dataset from the code/FSDP/ directory by running:
bash download_dataset.sh
• 
• 
• 
Chapter 4
182

<!-- PDF page 220 -->

to fetch the CSV files into data/. The README there describes model choices (flan-t5-small
through flan-t5-xxl), VRAM requirements, and command-line options.
Running the example. Single-GPU baseline:
python code/FSDP/T5_training_Single.py
FSDP1 on 2 GPUs:
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP1.py
FSDP2 on 2 GPUs:
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP2.py
Larger models (e.g., ‑‑model‑name google/flan‑t5‑xl or google/flan‑t5‑xxl) may require a
smaller batch size.
Comparison. The numbers below are from example runs on H200 GPUs. Single-GPU training
keeps the full model on one device; when the model fits, it can have the highest iteration
throughput (it/s) per GPU, but with 2 GPUs the epoch completes in less wall-clock time
because the batch is distributed (e.g. XL: 49 s vs 91 s). Single-GPU does not scale to models that
exceed one GPU's memory such as FLAN-T5-XXL. FSDP1 and FSDP2 shard parameters,
gradients, and optimizer state across GPUs, so memory per GPU drops and larger models can
be trained.
For the smaller FLAN-T5-XL (3B) model, single-GPU training fits on one H200; with 2 GPUs,
FSDP1 cuts memory per GPU roughly in half and finishes each epoch in less wall-clock time (49
s vs 91 s). That speedup comes mainly from spreading the batch across two GPUs—the per-
GPU iteration rate (it/s) is nearly unchanged—not from FSDP making each step faster. Table
4.1 gives the numbers.
Mode
GPUs
Mem/GPU
Peak mem/
GPU
Throughput
Time/epoch
Single
1
~43 GB
~58 GB
~4.36 it/s
~91 s
FSDP1
2
~22 GB
~33 GB
~4.09 it/s
~49 s
Table 4.1: FLAN-T5-XL (3B): single-GPU vs FSDP1 (2 GPUs). Example runs on H200 GPUs
183
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 221 -->

For FLAN-T5-XXL (11B parameters), single-GPU training runs out of memory (OOM) even on
an H200 (140 GB). Table 4.2 compares FSDP1 and FSDP2 on 2 GPUs.
Mode
GPUs
Mem/GPU
Peak mem/
GPU
Throughput
Time/epoch
Single
1
OOM
OOM
—
—
FSDP1
2
~84 GB
~105 GB
~1.96 it/s
~101 s
FSDP2
2
~84 GB
~105 GB
~1.86 it/s
~106 s
Table 4.2: Comparison of single-GPU, FSDP1, and FSDP2 on FLAN-T5-XXL (11B). Example runs on H200 GPUs
The table shows near-identical memory and throughput for FSDP1 and FSDP2 on this setup.
The case for FSDP2 here is not raw speed—it is the simpler API, tighter torch.compile
integration, and sharded checkpoints through DCP, which matter more as jobs and codebases
grow.
Code Analysis: The following snippets show how the T5 example implements loading,
hierarchical sharding, and mixed precision.
FSDP1: policies and wrapper. In FSDP1, a policy is a 
idx_7b2a32b0configuration object you pass into the
wrapper: the mixed-precision policy specifies dtypes for parameters and gradients (e.g.
bfloat16) to save memory and speed up 
idx_71a48b8ecompute; the wrap policy is a callable that tells FSDP
which submodules
idx_1dad1903 to wrap as 
idx_1358d401separateidx_82c3536f FSDP units (here, each T5Block), so sharding is
hierarchical and all-gather/reduce-scatter happen at block boundaries. The script obtains both
from get_policies, then wraps the already-loaded model with the FSDP wrapper class. The
code snippet below is from T5_training_FSDP1.py and policies/wrapping.py.
# get_policies (T5_training_FSDP1.py): mixed precision + wrap policy
def get_policies(cfg, rank):
    mixed_precision_policy = None
if cfg.mixed_precision:
# e.g. policies.bfSixteen for bfloat16
        mixed_precision_policy = policies.bfSixteen
    wrapping_policy = policies.get_t5_wrapper()  # targets T5Block
return mixed_precision_policy, wrapping_policy
# Wrap policy (policies/wrapping.py): wrap each T5Block as an FSDP unit
def get_t5_wrapper():
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
Chapter 4
184

<!-- PDF page 222 -->

return functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={T5Block},
    )
# Apply FSDP (T5_training_FSDP1.py): model already from setup_model()
mixed_precision_policy, t5_auto_wrap_policy = get_policies(train_config, rank)
model = FSDP(model,
    auto_wrap_policy=t5_auto_wrap_policy,
    mixed_precision=mixed_precision_policy,
    sharding_strategy=fsdp_config.sharding_strategy,
    device_id=torch.cuda.current_device(),
    limit_all_gathers=fsdp_config.limit_all_gathers)
FSDP2: mixed precision policy. FSDP2 uses MixedPrecisionPolicy (not the FSDP1 
MixedPrecision object). The script calls get_policies(train_config, rank) to build the
policy from config; that policy is then passed into
idx_971012f8 every fully_shard(...) call via 
fsdp_kwargs["mp_policy"]. The code snippet below is from T5_training_FSDP2.py.
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
def get_policies(cfg, rank):
"""Establish mixed precision policy for FSDP2 (no wrap policy; sharding is 
explicit)."""
    mp_policy = None
if cfg.mixed_precision:
        bfloat_available = bfloat_support()
if bfloat_available and not cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )
if rank == 0:
print("bFloat16 enabled for mixed precision - using 
MixedPrecisionPolicy")
elif cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
            )
185
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 223 -->

return mp_policy
# In fsdp_main: get policy once, then pass into every fully_shard call
mp_policy = get_policies(train_config, rank)
fsdp_kwargs = {}
if mp_policy is not None:
    fsdp_kwargs["mp_policy"] = mp_policy
# ... later: fully_shard(block, **fsdp_kwargs) and fully_shard(model, 
**fsdp_kwargs)
FSDP2: load model, then shard each block and the root. The model is loaded with from_pretrained
and moved to the device. There is no auto wrap policy: the script explicitly loops over 
model.encoder.block and model.decoder.block (each element is a T5Block) and calls 
fully_shard(block, **fsdp_kwargs) so each block becomes a separate sharded unit, then
calls fully_shard(model, **fsdp_kwargs) to wrap the root. Order matters—children are
sharded before the root.
Note that this example omits the mesh parameter. When running with a single process group
(the common case), fully_shard() infers the default mesh from the world size. For multi-
dimensional parallelism (e.g., HSDP), you would explicitly pass mesh as shown in earlier
sections. The code snippet below is from T5_training_FSDP2.py.
from torch.distributed.fsdp import fully_shard
model = T5ForConditionalGeneration.from_pretrained(model_name)
model = model.to(device)
# fsdp_kwargs already holds mp_policy from get_policies()
# Shard encoder blocks (each T5Block becomes one FSDP unit)
if hasattr(model, 'encoder') and hasattr(model.encoder, 'block'):
for block in model.encoder.block:
        fully_shard(block, **fsdp_kwargs)
# Shard decoder blocks
if hasattr(model, 'decoder') and hasattr(model.decoder, 'block'):
for block in model.decoder.block:
        fully_shard(block, **fsdp_kwargs)
# Shard the entire model (root); children must already be sharded
fully_shard(model, **fsdp_kwargs)
Chapter 4
186

<!-- PDF page 224 -->

For models that do not fit in memory even for loading, see Initialization best practices (meta
device, to_empty, and reset_parameters).
Checkpointing with FSDP2
Once your model is sharded and training, you'll want to save checkpoints. Long runs can fail—
hardware errors, preemptions, bugs—and losing days of progress is painful. With FSDP2,
checkpointing is simpler than before: because sharded state dicts match the training
representation, each rank just saves its shard directly. No gathering to rank 0, no resharding on
load. Saving and loading happen locally, which is faster and uses less memory.
There are two approaches: using the Distributed Checkpoint (DCP) API or manually handling
sharded state dicts.
Using the DCP API (recommended)
The DCP API is the 
idx_6f4c9268recommended way to save and load FSDP2 checkpoints. It handles all the
complexity of sharded state dicts. A complete runnable example is in code/
fsdp2_checkpoint_dcp.py:
torchrun --nproc_per_node=2 code/fsdp2_checkpoint_dcp.py
The key
idx_900b04fb functions are save_checkpoint_dcp and load_checkpoint_dcp:
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict, get_optimizer_state_dict,
    set_model_state_dict, set_optimizer_state_dict, StateDictOptions,
)
import torch.distributed.checkpoint as dcp
def save_checkpoint_dcp(model, optimizer, epoch, checkpoint_dir):
"""Save checkpoint using DCP API."""
    model_state_dict = get_model_state_dict(
        model=model,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True),
    )
    optim_state_dict = get_optimizer_state_dict(
        model=model, optimizers=optimizer,
        options=StateDictOptions(full_state_dict=False, cpu_offload=True),
    )
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    dcp.save({"model": model_state_dict, "optimizer": optim_state_dict, "epoch": 
187
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 225 -->

epoch},
             checkpoint_id=checkpoint_path)
def load_checkpoint_dcp(model, optimizer, checkpoint_dir, epoch):
"""Load checkpoint using DCP API."""
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    opt = get_optimizer_state_dict(model, optimizers=optimizer, 
options=StateDictOptions(full_state_dict=False))
    state_dict = {"model": get_model_state_dict(model, 
options=StateDictOptions(full_state_dict=False)),
"optimizer": opt,
"epoch": 0}
    dcp.load(state_dict, checkpoint_id=checkpoint_path)
    set_model_state_dict(model, state_dict["model"], 
options=StateDictOptions(full_state_dict=False))
    set_optimizer_state_dict(model, optimizers=optimizer, 
optim_state_dict=state_dict["optimizer"],
                             options=StateDictOptions(full_state_dict=False))
return state_dict["epoch"]
The save path is straightforward: each rank writes its shard with dcp.save. Loading is less
obvious—dcp.load does not return a new state dict. Instead, you build a template by calling 
get_model_state_dict and get_optimizer_state_dict on the already-initialized, sharded
model, and optimizer on this rank. Pass that dict to dcp.load; DCP fills each entry in place
from the checkpoint shards. The template tells DCP what keys, shapes, and shard layouts to
expect; skipping it—loading before the model is constructed and sharded on each rank—is a
common source of shape mismatches or uninitialized-parameter errors. The final 
set_model_state_dict and set_optimizer_state_dict calls finish PyTorch's documented
load path; they are especially needed for optimizer state, even when model parameters were
already updated in place through the template references. No gathering to rank 0 and no
broadcast—each rank reads only its shards.
Manual sharded checkpointing
If you need more control, you 
idx_58901d78can manually handle sharded state dicts. Here's how:
def save_checkpoint_manual(model, optimizer, epoch, checkpoint_dir):
"""Manually save sharded checkpoint."""
    rank = torch.distributed.get_rank()
# Get sharded state dict
    model_sd = model.state_dict()  # Already sharded
Chapter 4
188

<!-- PDF page 226 -->

# Get optimizer state dict (also sharded)
    optim_sd = optimizer.state_dict()
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    os.makedirs(checkpoint_path, exist_ok=True)
# Each rank saves its shard
    model_path = os.path.join(checkpoint_path, f"model_rank_{rank}.pt")
    optim_path = os.path.join(checkpoint_path, f"optim_rank_{rank}.pt")
    torch.save(model_sd, model_path)
    torch.save(optim_sd, optim_path)
# Save metadata on rank 0
if rank == 0:
        metadata = {"epoch": epoch, "world_size": 
torch.distributed.get_world_size()}
        torch.save(metadata, os.path.join(checkpoint_path, "metadata.pt"))
print(f"Checkpoint saved to {checkpoint_path}")
def load_checkpoint_manual(model, optimizer, checkpoint_dir, epoch):
"""Manually load sharded checkpoint."""
    rank = torch.distributed.get_rank()
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
# Each rank loads its shard
    model_path = os.path.join(checkpoint_path, f"model_rank_{rank}.pt")
    optim_path = os.path.join(checkpoint_path, f"optim_rank_{rank}.pt")
    model_sd = torch.load(model_path, map_location="cpu")
    optim_sd = torch.load(optim_path, map_location="cpu")
    model.load_state_dict(model_sd)
    optimizer.load_state_dict(optim_sd)
if rank == 0:
        metadata = torch.load(os.path.join(checkpoint_path, "metadata.pt"))
print(f"Checkpoint loaded from {checkpoint_path}, epoch 
{metadata['epoch']}")
return epoch
The manual 
idx_f34cd07eapproach gives you more control but requires careful handling of sharded state
dicts. The DCP API is recommended for most use cases.
189
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 227 -->

Full state dict for evaluation
Sometimes you
idx_3aef2666 need a full (unsharded) state dict, for example to save a final model for
inference or to share with others. You can gather all shards to rank 0:
def save_full_checkpoint(model, optimizer, epoch, checkpoint_path):
"""Save full (unsharded) checkpoint on rank 0."""
    rank = torch.distributed.get_rank()
# Get full state dict (gathers all shards to rank 0)
    model_state_dict = get_model_state_dict(
        model=model,
        options=StateDictOptions(
            full_state_dict=True,  # Gather all shards
            cpu_offload=True,
        ),
    )
    optim_state_dict = get_optimizer_state_dict(
        model=model,
        optimizers=optimizer,
        options=StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
        ),
    )
# Only rank 0 saves
if rank == 0:
        checkpoint = {
"model": model_state_dict,
"optimizer": optim_state_dict,
"epoch": epoch,
        }
        torch.save(checkpoint, checkpoint_path)
print(f"Full checkpoint saved to {checkpoint_path}")
    torch.distributed.barrier()
This gathers all shards
idx_1dbd3b85 to rank 0, which uses more memory but gives you a single checkpoint
file that can be loaded on any number of GPUs.
Chapter 4
190

<!-- PDF page 228 -->

Prefetching: optimizing communication
With checkpointing 
idx_d021d8e2sorted out, the next concern is performance. FSDP adds communication
overhead—every forward pass needs an all-gather to reconstruct parameters, and every
backward pass needs a reduce-scatter for gradients. Fast interconnects like NVLink reduce this
overhead, but they don't eliminate it.
One way to hide this latency is prefetching: start fetching parameters for the next layer while
the current layer is still computing. The key insight is that modern GPUs can execute
computation and communication concurrently on different hardware units (CUDA streams for
compute, NVLink/PCIe for transfers). If computation takes longer than communication, the
all-gather finishes before it's needed and you pay no latency penalty.
Figure 4.7: Prefetching timeline: without vs. with
Figure 4.7 illustrates the difference. Without prefetching (top), each layer must wait for its all-
gather (AG) to complete before computing—the operations are sequential. With prefetching
(bottom), while layer L₀ computes, the all-gather for L₁ runs in parallel on a separate stream.
By the time L₀ finishes, L₁'s parameters are already available. The total time shrinks because
communication is hidden behind computation.
Forward prefetching
Forward prefetching all-gathers
idx_e5ba8087 parameters for upcoming layers while processing the current 
idx_fe0ef00clayer:
def set_modules_to_forward_prefetch(model, num_to_forward_prefetch):
"""Set forward prefetching for transformer layers."""
for i, layer in enumerate(model.layers):
if i >= len(model.layers) - num_to_forward_prefetch:
191
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 229 -->

break
        layers_to_prefetch = [
            model.layers[i + j] for j in range(1, num_to_forward_prefetch + 1)
        ]
        layer.set_modules_to_forward_prefetch(layers_to_prefetch)
This tells each layer to prefetch parameters for the next num_to_forward_prefetch layers.
While layer i is computing, it's already all-gathering parameters for layers i+1, i+2, etc.
Backward prefetching
Backward prefetching is similar 
idx_8d8b4233but for the backward pass. It prefetches parameters needed for 
idx_538504c1gradient computation:
def set_modules_to_backward_prefetch(model, num_to_backward_prefetch):
"""Set backward prefetching for transformer layers."""
for i, layer in enumerate(model.layers):
if i < num_to_backward_prefetch:
continue
        layers_to_prefetch = [
            model.layers[i - j] for j in range(1, num_to_backward_prefetch + 1)
        ]
        layer.set_modules_to_backward_prefetch(layers_to_prefetch)
This prefetches parameters for previous layers while computing gradients for the current layer.
When to use prefetching
Prefetching works
idx_cd1b4321 best when your model has many layers (10+) and each layer does enough
computation to hide the communication latency. If layers are small or your interconnect is
already fast (NVLink, high-bandwidth InfiniBand), the benefit shrinks—you might even add
overhead from the extra scheduling logic.
The practical advice: start without prefetching. Profile your training loop, and if
communication shows up as a bottleneck, try adding prefetching with 
num_to_forward_prefetch=2 and num_to_backward_prefetch=2. Adjust from there based on
what the profiler tells you.
Activation checkpointing and offloading
Activation checkpointing is almost always used with FSDP. Instead of storing all activations
during forward, you recompute them during backward. This can cut activation memory by
50-80%, which is crucial when you're already memory-constrained.
Chapter 4
192

<!-- PDF page 230 -->

Why activation checkpointing matters with FSDP
With FSDP, you're 
idx_a60582bealready sharding parameters, gradients, and optimizer states. Activations
can still be a memory bottleneck, especially for large batch sizes or long sequences. Activation
checkpointing trades computation for memory: you recompute activations during backward
instead of storing them.
Activation memory scales with model architecture and batch size. A back-of-the-envelope
estimate for a transformer is:
Activation Memory ≈ L × B × S × H × bytes per element × k
where L is the number of layers, B is batch size, S is sequence length, H is hidden dimension,
and k is a factor (typically 10–20) accounting for intermediate tensors in attention and MLP
blocks. This is not a precise formula—actual memory depends on implementation details like
whether attention scores are materialized, MLP expansion ratio, and framework overhead. But
it gives you the right order of magnitude. For a 7B model (L=32, H=4096) with sequence length
2048 and batch size 8 in fp16:
32 × 8 × 2048 × 4096 × 2 × 12 ≈ 52 GB
With activation 
idx_409d5f8fcheckpointing, you store only the inputs to each checkpointed block rather
than all intermediate tensors, reducing memory by 50–80%. The tradeoff is recomputing
activations during backward (roughly 30% slower forward pass, but backward is similar since
you'd compute gradients anyway).
Using activation checkpointing
The simplest approach is to 
idx_a7d1b6eacheckpoint the entire model:
from torch.utils.checkpoint import checkpoint
# After applying FSDP
fully_shard(model, mesh=mesh)
# Wrap forward pass with checkpointing
def forward_with_checkpoint(x):
return checkpoint(model, x)
But you can be more selective. For transformers, you typically checkpoint individual layers:
class TransformerBlockWithCheckpoint(nn.Module):
def __init__(self, args: ModelArgs, use_checkpoint=False):
193
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 231 -->

super().__init__()
self.use_checkpoint = use_checkpoint
self.attention_norm = nn.LayerNorm(args.dim)
self.attention = Attention(args)
self.ffn_norm = nn.LayerNorm(args.dim)
self.feed_forward = FeedForward(
            args.dim, hidden_dim=4 * args.dim, dropout_p=args.dropout_p
        )
def forward(self, x):
if self.use_checkpoint:
# Checkpoint the entire block
return checkpoint(self._forward_impl, x)
else:
return self._forward_impl(x)
def _forward_impl(self, x):
        h = x + self.attention(self.attention_norm(x))
        out = h + self.feed_forward(self.ffn_norm(h))
return out
Then
idx_7b17c08f enable checkpointing for some layers:
# Checkpoint every other layer to balance memory and speed
for i, layer in enumerate(model.layers):
    layer.use_checkpoint = (i % 2 == 0)
CPU offloading
CPU offloading moves
idx_a38937ca parameters, gradients, and optimizer states to CPU memory, freeing
GPU memory at the cost of slower training. The FSDP2 API supports this:
from torch.distributed.fsdp import CPUOffloadPolicy
fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
Chapter 4
194

<!-- PDF page 232 -->

Sharded parameters are copied to the GPU before each all-gather; gradients and the optimizer
step run on the CPU. This adds significant overhead but can be necessary for very large models.
The actual slowdown depends on PCIe generation (3.0 vs 4.0 vs 5.0), CPU memory bandwidth,
NUMA topology, and optimizer state size—empirically 20-50% is common, but your mileage
will vary. If CPU RAM is also exhausted, NVMe offload is a DeepSpeed ZeRO-Infinity feature
(Chapter 5), not something FSDP2 provides natively.
When to use offloading
CPU offloading idx_125d67d3 should come late in your optimization sequence. If you've already enabled full-
shard and activation checkpointing, reduced batch size and sequence length as much as you
can, and you're still hitting OOM, then offloading makes sense. For most models, full-shard
plus activation checkpointing is enough without touching offloading.
Performance optimization
Once you have FSDP working, you'll want to optimize performance. The main bottlenecks are
communication (all-gather/reduce-scatter) and activation memory. Let's look at how to profile
and optimize.
Profiling FSDP training
Use PyTorch's profiler to 
idx_2a4368cbunderstand where time is spent. A complete runnable example is in 
code/fsdp2_profile.py:
torchrun --nproc_per_node=2 code/fsdp2_profile.py
The key pattern is wrapping your training loop with profile() and using record_function()
to label different phases:
from torch.profiler import profile, record_function, ProfilerActivity
rank = dist.get_rank()
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
for i in range(num_iterations):
with record_function("forward"):
            output = model(data)
            loss = criterion(output, target)
with record_function("backward"):
195
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 233 -->

loss.backward()
with record_function("optimizer"):
            optimizer.step()
            optimizer.zero_grad()
if rank == 0:
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
    prof.export_chrome_trace(f"fsdp_trace_rank{rank}.json")
Only rank 0 prints and exports the trace. Since FSDP runs the same operations across all ranks
synchronously, the timing patterns are nearly identical---examining one rank's trace is usually
sufficient. If you suspect load imbalance or stragglers, you can remove the if rank == 0 guard
to export traces from all ranks and compare them.
The trace file fsdp_trace_rank0.json is in Chrome trace format. See Chapter 3 for how to open
and interpret these traces. Theidx_30309e66 short version: open chrome://tracing in Chrome, click "Load",
and select the .json file. In the timeline, look for all-gather and reduce-scatter operations—
ideally they overlap with computation. If you see them blocking, prefetching might help. Also
check peak memory usage (profile_memory=True enables this) to see if activations are eating
more than expected.
Optimizing communication
If the profiler shows communication 
idx_2f3ffb40as a bottleneck, you have a few options. Prefetching
(covered earlier) can overlap communication with computation. If you have memory
headroom, setting reshard_after_forward=False avoids the all-gather in backward—
parameters stay unsharded after forward, so backward doesn't need to fetch them again:
fully_shard(model, mesh=mesh, reshard_after_forward=False)
This trades memory for speed. Only use it if you have headroom after profiling.
Hardware matters too. NVLink for intra-node and InfiniBand for inter-node make a big
difference. Check that NCCL is actually using them:
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
The debug output will show which interconnects NCCL detected.
Chapter 4
196

<!-- PDF page 234 -->

Optimizing activation memory
If activation memory is the bottleneck, the 
idx_abd3607esimplest fix is reducing batch size or sequence
length—smaller inputs mean fewer activations to store. But if you need a large effective batch
size for convergence, gradient accumulation lets you get there without the memory cost:
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = criterion(model(data), target) / accumulation_steps
    loss.backward()
if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
This gives you the effective batch size of batch_size * accumulation_steps but with the
memory footprint of a single batch_size. You can also try selective checkpointing—
checkpoint only some layers instead of all, and experiment to find the right balance between
memory and recomputation overhead.
Memory profiling
To understand where idx_47de4282memory goes, sprinkle some print statements through your code:
def print_memory_usage(step_name):
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
print(f"{step_name}: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB")
print_memory_usage("Before model")
print_memory_usage("After FSDP")
print_memory_usage("After forward")
print_memory_usage("After backward")
This tells you how much memory is used at each stage. If "After forward" is much higher than
"After FSDP", activations are the culprit. If "After backward" stays high, gradients or optimizer
state might be the issue. For a more detailed breakdown, nvidia‑smi shows total GPU memory
usage, and PyTorch's torch.cuda.memory_summary() gives a full allocation report.
Multi-node FSDP training
Multi-node FSDP works the same way as multi-node DDP—you need process group
initialization and proper networking. The main difference is checkpointing: with FSDP2,
197
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 235 -->

sharded state dicts are straightforward—each rank writes its shard, and you can load them
back without all-gather.
Setting up multi-node FSDP
The setup is similar to 
idx_2bb858a1multi-node DDP. On each node, you need to:
Set environment variables for process group initialization
Launch training with torchrun
Ensure network connectivity between nodes
On the master node (node 0):
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 
--master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
On worker node (node 1):
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 
--master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
Replace <master_ip> with the actual IP address of the master node. You can find it with:
hostname -I
Network configuration for multi-node
For multi-node FSDP, network 
idx_157fadc1bandwidth and latency are critical. FSDP does more
communication than DDP (all-gather and reduce-scatter), so fast interconnects are even more
important.
InfiniBand is preferred over
idx_6bb67608 Ethernet because:
Higher bandwidth: 200-400 Gb/s per link vs. 10-100 Gb/s for Ethernet
Lower latency: Sub-microsecond vs. microseconds
RDMA support: Direct GPU-to-GPU memory access
Make sure NCCL is using InfiniBand:
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
Check the NCCL logs to verify it's using InfiniBand. You should see messages like:
NCCL INFO NET/IB: Using [device] for node [rank]
1. 
2. 
3. 
• 
• 
• 
Chapter 4
198

<!-- PDF page 236 -->

Checkpointing on multi-node
With FSDP2, checkpointing 
idx_cd99e388is straightforward even on multi-node. Each rank saves its shard,
so you need shared storage accessible from all nodes.
Option 1: Shared filesystem (NFS, Lustre, etc.)
If all nodes mount the same filesystem, each rank can write directly:
checkpoint_dir = "/shared/checkpoints"
# Mounted on all nodes
save_checkpoint_dcp(model, optimizer, epoch, checkpoint_dir)
Option 2: Parallel writes to local storage
Each node writes locally, then you sync later:
# Each node writes to local storage
local_checkpoint_dir = f"/local/checkpoints/node_{node_rank}"
save_checkpoint_dcp(model, optimizer, epoch, local_checkpoint_dir)
Then sync to shared storage after training (or use a distributed filesystem).
Option 3: Object storage (S3, etc.)
Use a library like s3fs to write directly to S3:
import s3fs
fs = s3fs.S3FileSystem()
checkpoint_path = f"s3://bucket/checkpoints/epoch_{epoch}"
# Save using DCP with S3 backend
The sharded approach helps since each rank only writes its shard (smaller files, less
bandwidth).
SLURM integration
Most HPC clusters use
idx_7d30e050 SLURM for job scheduling. Below is a minimal example for multi-node
FSDP:
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
199
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 237 -->

#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# Get node list
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID 
--master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
Or using torchrun directly 
idx_a22a1751with SLURM:
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID 
--master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
We cover SLURM in detail in Chapter 8.
Scaling considerations
As you scale to more
idx_ebf10228 nodes, communication overhead grows. Make sure your model is large
enough that computation still dominates—otherwise you're paying for GPUs that spend most
of their time waiting on the network.
Checkpointing also gets trickier. With many nodes, you end up with many shard files. A
distributed filesystem or object storage that handles small files well (like Lustre or S3) helps
here. And with more hardware comes more failures—save checkpoints frequently, and
consider elastic training if your cluster supports it.
Network topology matters too. Nodes on the same network segment with InfiniBand will
outperform nodes scattered across racks connected by slower links.
Chapter 4
200

<!-- PDF page 238 -->

Debugging FSDP issues
FSDP adds complexity, and 
idx_cbed76b8when things go wrong, the error messages aren't always helpful.
Here's how to approach common problems.
Out of Memory (OOM)
OOM errors are common when
idx_359fee6d first setting up FSDP. A quick sanity check is whether
parameters are actually sharded. Under FSDP2 they are DTensors—param.shape is the global
shape, so use the local tensor to see your shard:
for name, param in model.named_parameters():
    local = param.to_local() if hasattr(param, "to_local") else param
print(f"{name}: local_shape={local.shape}, device={param.device}")
If parameters look right but you're
idx_c57ea28e still OOM, activations are likely the culprit. Use the memory
profiling approach from earlier to confirm, then reduce batch size, sequence length, or enable
activation checkpointing. Also watch for memory leaks—tensors accumulating across
iterations because you forgot to detach or delete them.
Hanging or deadlocked
FSDP hangs when processes get out of sync. The most
idx_b57dbbb9 common cause is conditional logic that
only some ranks execute:
# BAD: only rank 0 runs this collective-triggering code
if rank == 0:
    model.some_operation()
# GOOD: all ranks execute the same code
model.some_operation()
Other causes: unbalanced data (one rank runs out of batches before others), checkpoint
loading failures on some ranks, or NCCL issues. For NCCL problems, enable debug logging with
export NCCL_DEBUG=INFO and look for errors in the output.
Slow training
If training is slower than expected, profile first—guessing wastes time. Check whether
communication overlaps with computation; if not, try 
idx_6294f0efprefetching. For multi-node, verify
InfiniBand is being used (NCCL_DEBUG=INFO shows this). Activation checkpointing adds ~30%
201
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 239 -->

overhead, so make sure the memory savings justify it. And confirm mixed precision is actually
enabled if your hardware supports it.
Incorrect results
Incorrect results usually come from one of a few 
idx_480ef0b6places. First, check that all ranks use the same
random seed:
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
Second, verify DistributedSampler is set up correctly and you're calling 
sampler.set_epoch(epoch) each epoch—forgetting this means all epochs see the same
shuffle. Third, check that gradients are being synchronized by printing gradient norms across
ranks. If all else fails, run the same model on a single GPU to establish a baseline, then scale up
and compare.
Debugging tools
A few tools help with
idx_3d9ba266 FSDP debugging. For NCCL issues, export NCCL_DEBUG=INFO (or 
NCCL_DEBUG_SUBSYS=ALL for more detail) shows what's happening at the communication
layer. The PyTorch profiler (covered earlier) reveals communication patterns and bottlenecks.
For memory issues, torch.cuda.memory_summary() gives a detailed breakdown. And for
distributed-specific problems, 
torch.distributed.set_debug_level(torch.distributed.DebugLevel.DETAIL) enables
verbose logging from the distributed runtime.
Comparing FSDP2 with ZeRO and DDP
Choosing between DDP, ZeRO (DeepSpeed), and FSDP2 depends on your model size and
ecosystem preferences.
DDP is the 
idx_6c65c544simplest option. Every GPU holds a full copy of the model, gradients, and optimizer
state. Communication is just gradient synchronization (AllReduce), which is well-optimized.
Use DDP when your model fits on a single GPU—this covers most models up to ~7B
parameters on modern GPUs with mixed precision.
ZeRO (from DeepSpeed) does idx_17b11c2estaged sharding: ZeRO-1 shards optimizer states, ZeRO-2 adds
gradients, and ZeRO-3 shards everything including parameters. It's production-tested and
integrates with DeepSpeed's other features like ZeRO-Offload (CPU) and ZeRO-Infinity
(NVMe). The trade-off is adding DeepSpeed as a dependency and learning its APIs.
Chapter 4
202

<!-- PDF page 240 -->

FSDP2 is 
idx_b2336305PyTorch-native and does full sharding like ZeRO-3. The per-parameter design is
simpler (~3k lines vs ~14k for FSDP1), integrates well with torch.compile, and doesn't require
external dependencies. It's newer than ZeRO, so there are fewer battle-tested examples, but it's
the direction PyTorch is moving.
Memory and performance
To make this concrete: a 7B parameter model with Adam optimizer needs ~84 GB per GPU with
DDP (parameters + gradients + optimizer states, all replicated). With FSDP2 or ZeRO-3 on 8
GPUs, that drops to ~10.5 GB per GPU—everything is sharded 8 ways.
Performance-wise, DDP is fastest when the model fits (less communication). For models that
don't fit, FSDP2 and ZeRO-3 perform similarly—both do all-gather and reduce-scatter, and the
difference comes down to implementation details and network topology rather than
fundamental design. Choose based on ecosystem fit, not performance.
When to use what
If your model fits on a single GPU, use DDP—it's simpler and faster. If it doesn't fit, try
optimization first (mixed precision, activation checkpointing, gradient accumulation). Still
OOM? Switch to FSDP2; the migration is straightforward since the API is similar. If you need
DeepSpeed-specific features like ZeRO-Offload or ZeRO-Infinity, or you're already in the
DeepSpeed ecosystem, use ZeRO instead.
Practical tips
A few lessons from real-world FSDP
idx_0955b4cc usage are worth highlighting.
When saving checkpoints with FSDP2, the sharded state dict matches the training
representation—each rank saves only its shard. The DCP API (covered earlier) handles this
efficiently. Avoid gathering all shards to rank 0 for a full checkpoint unless you specifically
need it for inference; the gather is slow and can OOM on large models.
Shared parameters require some care. If the same tensor appears in multiple places in your
model (e.g., tied embeddings), those uses must live in the same FSDP group. FSDP's parameter
swapping doesn't preserve sharedness across groups, so structure your model to keep shared
parameters in the same module hierarchy or avoid sharing altogether.
Memory profiling often reveals surprises. The bottleneck isn't always where you expect. Use 
torch.profiler or nvidia‑smi to investigate. Common culprits include activations (address
with checkpointing), temporary tensors that accumulate across iterations (detach or explicitly
delete them), and DataLoader with pin_memory=True on memory-constrained systems.
203
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 241 -->

Finally, remember that reshard_after_forward defaults to True, which saves memory by
resharding after forward but requires an additional all-gather in backward. If you have
memory headroom and communication is your bottleneck, try setting it to False to keep
parameters unsharded between passes.
Initialization best practices
For very large models, create on the meta 
idx_e8ac1f21device first, apply FSDP, then move to the actual
device and initialize:
with torch.device("meta"):
    model = Transformer(args)
fully_shard(model, mesh=mesh)
model.to_empty(device=device)
model.reset_parameters()
This avoids ever materializing the full model on a single device. Make sure all ranks use the
same seed so parameters initialize identically.
Data loading and gradient clipping
Use DistributedSampler and call sampler.set_epoch(epoch) each epoch—forgetting this
means all epochs 
idx_6d760593see the idx_cfa7b4e6same shuffle. Gradient clipping works with FSDP; just call 
torch.nn.utils.clip_grad_norm_ as usual and FSDP handles the unsharding/resharding
automatically.
Mixed precision
BF16 is generally better
idx_11fe0283 than FP16 for parameters (wider dynamic range, less overflow risk).
Keep gradient reduction in FP32 (reduce_dtype=torch.float32) for numerical stability. Get
FSDP working without mixed precision first, then add it.
Progressive Optimization
Start simple: FSDP2 with mixed 
idx_5c60c06cprecision. If you hit OOM, add activation checkpointing. Still
OOM? Reduce batch size or sequence length. CPU offloading is the last resort—it works, but
the slowdown is significant. Don't optimize prematurely; get it working first.
Chapter 4
204

<!-- PDF page 242 -->

Advanced topics
Hybrid sharding (HSDP)
At very large scale, you might want
idx_3c3fe913 to shard within a node but replicate across nodes—this
reduces inter-node communication, which is typically slower than intra-node (NVLink vs
InfiniBand). Use a 2D mesh:
mesh = init_device_mesh("cuda", (4, 8))  # 4 nodes × 8 GPUs per node
fully_shard(model, mesh=mesh)  # 2D mesh: replicate dim 0, shard dim 1 (HSDP)
This shards parameters across 8 GPUs within each node, but replicates them across 4 nodes.
The tradeoff: more memory usage (4× replication) but less cross-node traffic.
Compiler integration
FSDP2 works well with torch.compile—apply 
idx_b36696ccFSDP first, then compile:
fully_shard(model, mesh=mesh)
model = torch.compile(model)
The per-parameter design helps here. The compiler can see individual parameters rather than
a flattened buffer, so it can optimize all-gather and reduce-scatter patterns more effectively.
Other integrations
FSDP2 works 
idx_5f77e25bnaturally with gradient accumulation and learning rate scheduling—no special
handling needed. For mixed precision, use MixedPrecisionPolicy instead of the standard
AMP context manager. Custom communication hooks are available for fine-grained control,
but most users won't need them.
FSDP via SPMD for TPU/XLA
This 
idx_67889384chapter has focused on FSDP2 for GPU training using CUDA devices. However, PyTorch
also provides FSDP via SPMD for TPU/XLA devices, which uses a different approach based on
GSPMD (Generalized Single-Program Multiple-Data) for automatic parallelization.
Key differences from GPU FSDP2:
Uses SPMD mode: The XLA compiler automatically partitions computation based on
sharding annotations, rather than explicit all-gather/reduce-scatter operations
• 
205
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 243 -->

Mesh-based sharding: Uses PyTorch/XLA's Mesh abstraction with named dimensions
(e.g., ('fsdp', 'model'))
Compiler-driven: The XLA compiler handles communication optimization, similar to
how JAX's pmap works
A complete example is in code/fsdp_spmd_tpu.py. Note that this requires TPU hardware—it
will not run on GPU:
# On a TPU VM:
python code/fsdp_spmd_tpu.py
The core pattern:
import torch_xla.runtime as xr
import torch_xla.distributed.spmd as xs
from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
    SpmdFullyShardedDataParallel as FSDPv2
)
xr.use_spmd()  # Enable SPMD mode
# Create mesh with 'fsdp' axis
num_devices = xr.global_runtime_device_count()
mesh = xs.Mesh(np.array(range(num_devices)), (num_devices, 1), ('fsdp', 'model'))
# Shard inputs and wrap model
x = xs.mark_sharding(x, mesh, ('fsdp', None))
model = FSDPv2(model, mesh)
Use FSDP via SPMD when training on TPU devices or when you want compiler-optimized
communication patterns. The XLA compiler handles communication optimization
automatically, similar to JAX's pmap. For GPU training, use the fully_shard() API covered in
this chapter—it gives you explicit control over communication patterns and doesn't require
XLA.
For more details, see the PyTorch/XLA SPMD documentation.[5]
• 
• 
Chapter 4
206

<!-- PDF page 244 -->

Summary
FSDP2 is PyTorch's answer to training models that don't fit on a single GPU. By sharding
parameters, gradients, and optimizer states across GPUs, it lets you train models 8×, 16×, or
larger than what a single GPU can hold.
It's worth stepping back to understand what FSDP changes—and what it doesn't. FSDP
transforms the memory ceiling from a single-GPU constraint to a cluster-wide constraint. A
model that requires 160 GB of memory (parameters + gradients + optimizer states) can run on
8 GPUs with 24 GB each, because each GPU holds only 1/8 of the total. This is a fundamental
shift: you're no longer limited by the largest GPU you can buy, but by how many GPUs you can
connect.
However, FSDP is still data parallelism at its core. Each GPU processes different data batches,
and the model computation itself isn't split across devices—every GPU executes the same
operations, just on different shards that get all-gathered when needed. This distinguishes
FSDP from model parallelism (tensor parallelism, pipeline parallelism), where different GPUs
compute different parts of the model simultaneously. FSDP scales memory, not compute per
sample. For compute scaling, you still rely on larger batch sizes across more GPUs, just like
DDP.
This architectural distinction matters when choosing your parallelism strategy. FSDP alone can
take you surprisingly far—models up to hundreds of billions of parameters on large clusters.
But for the largest models (trillion+ parameters) or when you need to reduce per-sample
latency, you'll combine FSDP with tensor or pipeline parallelism. We cover these combinations
in later chapters.
The practical advice is simple: if DDP works, use DDP—it's faster and simpler. When your
model outgrows a single GPU, try optimization first (mixed precision, activation
checkpointing, gradient accumulation). If you're still OOM, switch to FSDP2. Start with full
sharding and the DCP API for checkpointing, profile to find bottlenecks, and test on 2-4 GPUs
before scaling to many nodes. Don't optimize blindly—let the profiler guide you.
The code examples in this chapter are complete and runnable. Try them on your hardware to
see sharding in action: each rank holds only its portion of the model, and the all-gather/
reduce-scatter operations happen automatically.
FSDP2 handles most large model training scenarios well. But what if even full sharding isn't
enough? What if you need CPU or NVMe offloading to push memory limits further, or
optimized communication patterns for training across many nodes? That's where DeepSpeed's
ZeRO comes in. In the next chapter, we'll explore ZeRO-Offload, ZeRO-Infinity, and ZeRO++—
207
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 245 -->

features that extend beyond what FSDP2 currently offers—and when to choose DeepSpeed
over PyTorch-native solutions.
Code Summary
torch.distributed.fsdp.fully_shard(module, mesh=..., mp_policy=...): Shard
a module in place with per-parameter sharding (DTensor)
torch.distributed.fsdp.MixedPrecisionPolicy: Mixed precision configuration for
FSDP2
torch.distributed.device_mesh.init_device_mesh("cuda", (world_size,)):
Create a device mesh for sharding
torch.distributed.checkpoint: Distributed Checkpoint (DCP) API for saving/
loading sharded state dicts
torch.distributed.fsdp.FullyShardedDataParallel(module, ...): Wrapper class
for sharding with FlatParameter
torch.distributed.fsdp.wrap(): Wrap submodules with FSDP1
torch.distributed.fsdp.MixedPrecision: Mixed precision configuration for FSDP1
torch.distributed.fsdp.set_state_dict_type(): Configure state dict type for
checkpointing
torch.distributed.fsdp.StateDictConfig / OptimStateDictConfig: State dict
configuration
Useful links
PyTorch FSDP documentation
PyTorch FSDP Documentation: https://pytorch.org/docs/stable/fsdp.html
PyTorch FSDP Tutorial: https://docs.pytorch.org/tutorials/intermediate/
FSDP_tutorial.html
Per-Parameter-Sharding FSDP RFC: https://github.com/pytorch/pytorch/issues/
114299
TorchTitan FSDP Guide: https://github.com/pytorch/torchtitan/blob/main/
docs/fsdp.md
PyTorch XLA SPMD: https://docs.pytorch.org/xla/master/spmd.html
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
Chapter 4
208

<!-- PDF page 246 -->

Tutorials and guides
UvA Deep Learning - Data Parallel FSDP (JAX): https://uvadlc-
notebooks.readthedocs.io/en/latest/tutorial_notebooks/scaling/JAX/
data_parallel_fsdp.html
Hugging Face - FSDP and DeepSpeed: https://huggingface.co/docs/accelerate/
concept_guides/fsdp_and_deepspeed
Hugging Face - FSDP1 vs FSDP2: https://huggingface.co/docs/accelerate/en/
concept_guides/fsdp1_vs_fsdp2
Introduction to Parallelism: https://ggrigorev.me/posts/introduction-to-
parallelism/
Research
PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (2023): https://
arxiv.org/abs/2304.11277
Distributed Training Optimization (2024): https://arxiv.org/abs/2411.00284
Projects
Wan2.2 (FSDP + DeepSpeed Ulysses for multi-GPU inference): https://github.com/
Wan-Video/Wan2.2
Notes and references
https://github.com/Wan-Video/Wan2.2
Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter
Models," SC 2020. https://arxiv.org/abs/1910.02054
https://github.com/pytorch/pytorch/issues/114299
T5 (Text-to-Text Transfer Transformer) is an encoder-decoder model from Google that
frames NLP tasks as text-to-text. FLAN-T5 is the instruction-tuned family of T5 models
(e.g. flan-t5-small, flan-t5-xl, flan-t5-xxl), used for tasks like summarization and
question answering.
https://docs.pytorch.org/xla/master/spmd.html
• 
• 
• 
• 
• 
• 
• 
1. 
2. 
3. 
4. 
5. 
209
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 247 -->

Exercises
Implement manual parameter sharding
Implement a simplified version of FSDP's parameter sharding to understand how it enables
training models larger than GPU memory.
Requirements:
Function signature: 
def shard_parameters(model: nn.Module, world_size: int, rank: int) -> dict:
"""Shard model parameters across ranks, keeping only local shard."""
pass
def gather_parameters(sharded_params: dict, world_size: int) -> dict:
"""Gather all parameter shards to reconstruct full parameters."""
pass
Flatten all parameters into a single tensor
Divide the flattened tensor into world_size equal shards
Each rank keeps only its shard (1/world_size of total parameters)
Implement gather to reconstruct full parameters for forward pass
Test your implementation:
import torch
import torch.nn as nn
import torch.distributed as dist
model = nn.Sequential(
    nn.Linear(1000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 100)
)
# Shard parameters
sharded = shard_parameters(model, world_size=4, rank=dist.get_rank())
print(f"Rank {dist.get_rank()}: sharded size = {sharded['shard'].numel()}
elements")
• 
• 
• 
• 
• 
Chapter 4
210

<!-- PDF page 248 -->

# Gather for forward pass
full_params = gather_parameters(sharded, world_size=4)
print(f"Full params size: {sum(p.numel() for p in full_params.values())}
elements")
Compare FSDP sharding strategies
Write a benchmark comparing different FSDP sharding strategies and their memory/
performance tradeoffs.
Requirements:
Test three sharding strategies: 
FULL_SHARD: Shard parameters, gradients, and optimizer states
SHARD_GRAD_OP: Shard gradients and optimizer states only
NO_SHARD: No sharding (like DDP)
Measure for each strategy: 
Peak GPU memory usage
Training throughput (samples/second)
Communication volume
Use a model that doesn't fit in single GPU memory with NO_SHARD
Generate comparison table and plots
Test your implementation:
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
strategies = [
    ShardingStrategy.FULL_SHARD,
    ShardingStrategy.SHARD_GRAD_OP,
    ShardingStrategy.NO_SHARD,
]
results = {}
for strategy in strategies:
    model = create_large_model()  # e.g., 7B parameter model
    fsdp_model = FSDP(model, sharding_strategy=strategy)
    memory, throughput = benchmark_training(fsdp_model, num_steps=100)
• 
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
• 
• 
211
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 249 -->

results[strategy.name] = {"memory_gb": memory, "throughput": throughput}
# Print comparison table
print("Strategy | Memory (GB) | Throughput (samples/s)")
for name, metrics in results.items():
print(f"{name:15} | {metrics['memory_gb']:10.1f} | {metrics['throughput']:
10.1f}")
Implement custom FSDP wrapping policy
Create a custom auto-wrap policy that wraps transformer layers individually for optimal
memory efficiency.
Requirements:
Class signature: 
def transformer_auto_wrap_policy(
    module: nn.Module,
    recurse: bool,
    nonwrapped_numel: int,
    min_num_params: int = 1e6
) -> bool:
"""Custom wrap policy for transformer models."""
pass
Wrap each transformer block (attention + FFN) as a single FSDP unit
Don't wrap embedding layers (they should be in root FSDP)
Don't wrap final output projection
Allow configurable minimum parameter threshold
Test your implementation:
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import _module_wrap_policy
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
fsdp_model = FSDP(
    model,
    auto_wrap_policy=functools.partial(
• 
• 
• 
• 
• 
Chapter 4
212

<!-- PDF page 250 -->

transformer_auto_wrap_policy,
        min_num_params=1e6
    )
)
# Verify wrapping
def count_fsdp_units(module, depth=0):
    count = 1 if isinstance(module, FSDP) else 0
for child in module.children():
        count += count_fsdp_units(child, depth + 1)
return count
print(f"Number of FSDP units: {count_fsdp_units(fsdp_model)}")
Implement mixed precision with FSDP
Configure and benchmark FSDP with different mixed precision policies.
Requirements:
Test three precision configurations: 
Full FP32 (baseline)
BF16 compute with FP32 parameters
BF16 compute with BF16 parameters and gradients
Measure: 
Memory savings vs FP32
Training loss convergence
Throughput improvement
Handle gradient scaling for FP16 (if applicable)
Test your implementation:
from torch.distributed.fsdp import MixedPrecision
import torch
# Define precision policies
fp32_policy = MixedPrecision()
bf16_compute_policy = MixedPrecision(
    param_dtype=torch.float32,
    reduce_dtype=torch.float32,
• 
◦ 
◦ 
◦ 
• 
◦ 
◦ 
◦ 
• 
213
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 251 -->

buffer_dtype=torch.float32,
)
bf16_full_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)
policies = {
"FP32": fp32_policy,
"BF16 Compute": bf16_compute_policy,
"BF16 Full": bf16_full_policy,
}
for name, policy in policies.items():
    model = FSDP(create_model(), mixed_precision=policy)
    memory, loss, throughput = train_and_measure(model, num_steps=100)
print(f"{name}: Memory={memory:.1f}GB, Loss={loss:.4f}, 
Throughput={throughput:.1f}")
Implement FSDP checkpointing
Create a robust checkpointing system for FSDP models with support for resharding.
Requirements:
Save checkpoints that can be loaded with different world sizes
Support both full state dict and sharded state dict formats
Implement checkpoint validation (verify saved == loaded)
Handle optimizer state saving/loading
Support resuming training from checkpoint
Test your implementation:
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig
class FSDPCheckpointer:
def __init__(self, model: FSDP, optimizer, checkpoint_dir: str):
self.model = model
self.optimizer = optimizer
• 
• 
• 
• 
• 
Chapter 4
214

<!-- PDF page 252 -->

self.checkpoint_dir = checkpoint_dir
def save(self, step: int, full_state: bool = True):
"""Save checkpoint."""
pass
def load(self, step: int) -> dict:
"""Load checkpoint and return metadata."""
pass
def validate(self, step: int) -> bool:
"""Validate checkpoint integrity."""
pass
# Test saving and loading
checkpointer = FSDPCheckpointer(fsdp_model, optimizer, "./checkpoints")
# Train for a few steps
train_steps(fsdp_model, optimizer, num_steps=10)
# Save checkpoint
checkpointer.save(step=10)
# Validate
assert checkpointer.validate(step=10), "Checkpoint validation failed!"
# Load and resume
metadata = checkpointer.load(step=10)
print(f"Resumed from step {metadata['step']}")
Expected learning outcomes
After completing these exercises, you should be able to:
Understand how FSDP shards parameters across GPUs
Compare and choose appropriate sharding strategies for your workload
Implement custom wrapping policies for transformer models
Configure mixed precision training with FSDP
Build robust checkpointing systems for distributed training
Optimize memory usage while maintaining training throughput
• 
• 
• 
• 
• 
• 
215
Scaling with Fully Sharded Data Parallel (FSDP)

<!-- PDF page 253 -->




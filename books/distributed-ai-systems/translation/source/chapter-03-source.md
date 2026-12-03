# Chapter 3: Distributed Training with PyTorch DDP

> English source extracted from PDF pages 148-207.

<!-- PDF page 148 -->

3
Distributed Training with PyTorch
DDP
Scaling training across multiple GPUs with DistributedDataParallel
The search for the ultimate algorithm is a search for scale.
Richard Sutton
How DDP works internally
In Chapter 2, we explored the
idx_978e3dd0 hardware foundation and parallelism strategies that make
distributed training possible. Now we turn to the practical implementation: 
DistributedDataParallel (DDP), PyTorch's standard approach for data-parallel distributed
training. DDP is how you actually scale training across multiple GPUs—whether they're in a
single machine or spread across a cluster.
The core idea is elegant: replicate your model on every GPU, shard your data across GPUs, and
synchronize gradients after each backward pass. Each GPU processes a different batch of data,
computes gradients independently, then all GPUs average their gradients together. This
ensures every model replica stays in sync while leveraging parallel computation.

<!-- PDF page 149 -->

Figure 3.1: DDP Workflow
Figure 3.1 illustrates the complete DDP training workflow. Data flows from the dataloader to
each GPU's data shard, through forward and backward passes, then gradients are synchronized
across all GPUs before model parameters are
idx_d0a18e4a updated. The magic happens during the
backward pass—DDP automatically aggregates gradients from all processes using efficient
collective communication primitives (like AllReduce) and ensures every process has the same
updated parameters.
The basic flow
Following the workflow shown in Figure 3.1, here's what happens during a single training step
with DDP:
Forward pass: Each
idx_c9f7d16d process runs forward on its own data shard. The model is identical
on all processes, but each process sees different data thanks to DistributedSampler. As
illustrated in the figure, data flows from the dataloader to each GPU's data shard, then
through the model for forward computation.
Backward pass: Each
idx_595fec44 process computes gradients locally. This is where DDP kicks in—
instead of each process updating its model independently, DDP collects all gradients.
The backward pass computes gradients for each parameter in parallel across all GPUs.
Gradient synchronization: DDP uses AllReduce (via NCCL on GPUs) to sum gradients
across all processes, then
idx_5c71809f divides by world_size so every rank holds the mean gradient
—the same update you would get from one GPU with the global batch. This is the
1. 
2. 
3. 
Chapter 3
112

<!-- PDF page 150 -->

critical synchronization step shown in the center of Figure 3.1, where gradients from all
GPUs are aggregated.
Parameter update: Each 
idx_b748fd2cprocess applies the optimizer step using the synchronized
gradients. Since all processes started with the same parameters and applied the same
gradients, they end up with identical parameters. The final step updates each model
replica with the synchronized gradients, maintaining consistency across all processes.
This is data parallelism: the 
idx_ebdeed13model is replicated, but data is sharded. Each GPU processes a
different batch, and gradients are averaged. Compare this 
idx_290eca38to model parallelism (covered in
later chapters), where the model itself is split across GPUs.
Data Parallel (DP) vs. Distributed Data Parallel (DDP)
Before DDP, PyTorch had DataParallel (DP), which is still available but discouraged in favor
of DDP—the official docs 
idx_a539c521recommend DistributedDataParallel even for single-node multi-
GPU training. DP uses a single-process, multi-threaded approach that runs on a single
machine. It has several limitations: Python's GIL prevents true parallelism, all gradient
synchronization happens on GPU 0, creating a bottleneck, and it can't scale across multiple
machines.
Distributed Data Parallel (DDP) addresses these limitations.
DDP uses a multi-process architecture instead of multi-threading. Each GPU runs in its own
process, which avoids Python's GIL limitations and enables true parallelism. Unlike DP, DDP
can scale across multiple machines connected via network. You're not limited to GPUs in a
single machine—you can train on hundreds or thousands of GPUs across a cluster.
Communication is more efficient too. DDP uses optimized collective communication
primitives like Ring AllReduce and tree algorithms. These distribute the work across all GPUs,
not just GPU 0. Instead of one GPU doing all the work, every GPU participates in the gradient
synchronization. This eliminates the single-GPU bottleneck that plagues DP.
DDP also overlaps gradient synchronization with computation. While one bucket of gradients
is being synchronized, the next bucket can start computing. This hides communication latency,
making the overall training faster. All GPUs participate equally in gradient synchronization,
creating a balanced workload across the entire system.
For these reasons, DDP is the standard for distributed training—use it even on a single
machine.
4. 
113
Distributed Training with PyTorch DDP

<!-- PDF page 151 -->

Gradient bucketing: why it matters
If DDP
idx_2a7cf783 synchronized every gradient tensor individually, you'd have thousands of small
AllReduce operations. Each AllReduce has 
idx_c2244434overhead—network latency, kernel launch
overhead, synchronization costs. The solution is gradient bucketing: DDP groups small
gradient tensors into buckets and performs AllReduce on entire buckets.
Here's how it works: DDP analyzes your model's parameter order (the order they appear in 
model.parameters()). It groups consecutive parameters into buckets based on size. When the
backward pass reaches a bucket boundary, DDP triggers an AllReduce for that bucket. The
default bucket size is 25 MB, but you can tune it with bucket_cap_mb.
Figure 3.2: Gradient bucketing: parameters in buckets by size
Figure 3.2 shows parameter segments and bucket boundaries. Bucketing reduces
communication overhead, but there's a tradeoff: larger buckets mean fewer AllReduce calls
(less overhead) but later synchronization (gradients aren't available until the bucket is ready).
Smaller buckets mean earlier synchronization but more overhead. For most models, the default
25 MB works well, but you might tune it for very large or very small models.
Communication–Computation overlap
The real idx_90786bf2performance win comes from overlapping communication and computation. While
DDP is doing AllReduce for one bucket, your backward pass can continue computing gradients
for the next bucket. This hides communication latency behind computation.
Figure 3.3: Overlap of backward compute and AllReduce
Chapter 3
114

<!-- PDF page 152 -->

Figure 3.3 illustrates the overlap. DDP achieves overlap by:
Launching AllReduce operations asynchronously
Using CUDA streams to overlap communication kernels with compute kernels
Processing buckets in the order they're ready (not necessarily parameter order)
For overlap to work, you need enough computation between bucket boundaries. If your model
has very few parameters or very 
idx_14fdc14fsmall layers, there might not be enough work to overlap. In
that case, you'll see communication time dominate, and overlap won't help much.
You can check if overlap is working by profiling. If you see AllReduce operations happening
concurrently with backward compute, overlap is working. If AllReduce happens sequentially
after all gradients are computed, overlap isn't happening (maybe your model is too small or
there's a synchronization point blocking it).
The AllReduce operation
AllReduce is the
idx_2a5a379e core collective
idx_6c51e424 operation that makes DDP work. As detailed in Chapter 1 (see
the "Collective Operations" section), AllReduce takes gradients from all processes, sums them,
and distributes the result back to all processes. On GPUs, DDP uses NCCL (NVIDIA Collective
Communications Library) to implement AllReduce efficiently using algorithms
idx_4e04dd80 like ring 
AllReduce and tree AllReduce, which NCCL selects automatically
idx_1becba60 based on your hardware
topology.
Figure 3.4: Ring AllReduce: four ranks with clockwise data flow
Figure 3.4 shows the ring topology: ranks 
idx_60c0bed9are arranged in a logical ring, and data flows in one
direction (e.g., clockwise). In ring AllReduce, each rank holds a chunk of the full tensor. In the
• 
• 
• 
115
Distributed Training with PyTorch DDP

<!-- PDF page 153 -->

first phase (reduce-scatter), each rank sends its chunk to the next rank and receives from the
previous, accumulating partial
idx_e29f7ce4 sums so that after N-1 steps (for N ranks) each rank has the full
sum for one chunk. In the second phase (all-gather), ranks exchange these reduced chunks
until every rank has the complete reduced result. The ring idx_dfde56b7algorithm is bandwidth-optimal: it
moves only 2 ⋅ (N-1)/N times the tensor size, regardless of N, and uses each link in the ring
efficiently. NCCL may instead
idx_715488c2 choose tree AllReduce (or other variants) when it detects a
topology where a tree layout has lower latency or better fits the physical interconnect (e.g.,
NVLink vs PCIe vs network).
Understanding which 
idx_5bc12adfalgorithm is in use helps when debugging performance. If gradient
synchronization is slow, possible causes include: (1) NCCL picked an algorithm that does not
match your topology (e.g., a ring over a network that is not a physical ring); (2) network or
interconnect bandwidth is saturated; (3) small message sizes that don't amortize the fixed cost
of the collective. You can inspect NCCL's choices and timings via NCCL_DEBUG=INFO or PyTorch
profiler; comparing AllReduce time to the theoretical ring cost (tensor size divided by per-link
bandwidth) can tell you whether you are bandwidth-bound or latency-bound.
Mixed precision and gradient scaling
When using FP16 mixed precision, gradients can underflow (become zero) because FP16 has a
narrow exponent idx_8e1fe999 range. The idx_27d74359solution is gradient scaling: multiply loss by a scale factor before
idx_d66e4d4a
backward, then
idx_9acea3bf unscale gradients before the optimizer step. BF16 shares FP32's exponent
range, so underflow is rare and GradScaler is usually unnecessary—
autocast(dtype=torch.bfloat16) is often enough on supported hardware.
Figure 3.5: AMP + DDP: scale, backward, AllReduce, unscale, step
Figure 3.5 shows the pipeline. DDP works with PyTorch's Automatic Mixed Precision (AMP).
The flow below is for FP16 with GradScaler:
Scale loss: loss = loss * scale
Backward: loss.backward() (gradients are also scaled)
DDP AllReduce: Synchronizes scaled gradients
Unscale: Divide gradients by scale before optimizer step
Update scale: Adjust scale factor based on gradient overflow detection
1. 
2. 
3. 
4. 
5. 
Chapter 3
116

<!-- PDF page 154 -->

The key point is DDP synchronizes gradients after they're scaled. Each process scales its own
gradients, then DDP sums the scaled gradients. After AllReduce, all processes have the same
scaled gradients, which are then unscaled before the optimizer step.
If you're using FP16 AMP with DDP, use GradScaler: create it before wrapping the model with
DDP, and call scaler.step() and scaler.update() on every process (not just rank 0). For
BF16 training you typically omit the scaler.
Buffer Synchronization
DDP doesn't just synchronize gradients—it also 
idx_7a248ad1synchronizes buffers. Buffers are model
parameters that don't require
idx_0cc011be gradients, like BatchNorm running mean and variance. During
the forward pass, DDP broadcasts buffers from rank 0 to all other ranks to ensure consistency.
This happens automatically, but there's a performance consideration: buffer synchronization
adds communication overhead. If your model has many buffers or large buffers, this can slow
down training. You can disable it with broadcast_buffers=False, but only if you're sure
buffers don't need synchronization (e.g., you're not using BatchNorm, or you're manually
synchronizing buffers).
For most models, keeping broadcast_buffers=True (the default) is the right choice.
BatchNorm and similar layers need synchronized statistics to work correctly in distributed
training.
DDP forward pass implementation details
Understanding how DDP maintains model 
idx_e7dc1fb9consistency during the forward pass helps when
debugging. In PyTorch, all models inherit from torch.nn.Module, which maintains two key
dictionaries:
_parameters: Network parameters that require gradients
_buffers: Non-parameter data that persists (e.g., BatchNorm's running mean and
variance)
DDP ensures model consistency through _sync_module_states, which synchronizes both 
_parameters and _buffers across all processes. This happens in two places:
During DDP initialization: When you create a DDP model, it synchronizes initial
parameters and buffers from rank 0 to all other ranks
Before each forward pass: If broadcast_buffers=True (the default), DDP
synchronizes buffers before 
idx_f37eaa15forward pass to ensure all processes have the same buffer
values
• 
• 
1. 
2. 
117
Distributed Training with PyTorch DDP

<!-- PDF page 155 -->

This synchronization ensures that all processes start with identical model states, which is
crucial for maintaining consistency during training.
DDP Computation–Communication overlap implementation
The overlap mechanism in DDP is 
idx_dec7fb3aimplemented using autograd hooks, parameter bucketing,
and a reducer component. Here's how it works:
Autograd Hooks: DDP registers hooks on model parameters. These hooks are triggered when
gradients are computed during backward pass. The hook function marks the parameter
gradient as "ready" for reduction.
Parameter Bucketing: The reducer organizes parameter gradients into buckets based on the 
bucket_cap_mb setting. Parameters are assigned to buckets in roughly reverse order of 
model.parameters() (reverse order because gradients are computed in reverse during
backward pass). This ensures gradients in the same bucket become ready around the same
time.
Reducer: When all gradients in a bucket are ready, the reducer launches an asynchronous
AllReduce operation for that bucket. While AllReduce is in progress, backward pass continues
computing gradients for the next bucket, achieving overlap.
Unused Parameters: If a parameter isn't used in forward pass (e.g., in conditional models), its
gradient never becomes ready, causing the bucket to wait forever. Setting 
find_unused_parameters=True tells DDP to analyze the computation graph to identify unused
parameters and mark them as ready without waiting for their gradients. This adds overhead
but prevents hangs.
The key insight: DDP doesn't wait for all gradients before starting communication. Instead, it
communicates gradients as soon as buckets are ready, overlapping communication with
ongoing computation.
Setting up Single-Node DDP
The simplest
idx_bd8327ca DDP setup is single-node multi-GPU: one machine with multiple GPUs. This is
where most people start, and it's what you'll use for development and smaller-scale training.
Using torchrun (recommended)
The modern way to 
idx_f96245d3launch DDP training is with torchrun (or torch.distributed.run in older
PyTorch versions). torchrun handles process creation, environment variable setup, and error
handling. It's the recommended launcher for most cases.
Chapter 3
118

<!-- PDF page 156 -->

Here's a minimal example. Save it as a script, or use the provided code/
train_ddp_single_mini.py in this chapter's directory.
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
def setup():
"""Initialize process group and set device."""
# torchrun sets these environment variables automatically
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
# Set device for this process
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
# Initialize process group
    dist.init_process_group(backend='nccl')
return rank, local_rank, world_size, device
def cleanup():
"""Clean up process group."""
    dist.destroy_process_group()
def main():
    rank, local_rank, world_size, device = setup()
# Create model and move to device
    model = nn.Linear(10, 1).to(device)
    model = DDP(model, device_ids=[local_rank])
# Create dummy data
    data = torch.randn(64, 10).to(device)
    target = torch.randn(64, 1).to(device)
# Training step
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
for epoch in range(10):
# DistributedSampler would go here for real data
        optimizer.zero_grad()
119
Distributed Training with PyTorch DDP

<!-- PDF page 157 -->

output = model(data)
        loss = loss_fn(output, target)
        loss.backward()
        optimizer.step()
if rank == 0:
print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
    cleanup()
if __name__ == '__main__':
    main()
Launch 
idx_acb3fcedit with (from the chapter directory or pass the path to the script):
torchrun --nproc_per_node=4 code/train_ddp_single_mini.py
This launches 4 processes, one per GPU (assuming you have 4 GPUs). torchrun automatically
sets RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, and MASTER_PORT environment variables.
The sample output is like:
Epoch 0, Loss: 1.3706
Epoch 1, Loss: 1.3595
Epoch 2, Loss: 1.3488
Epoch 3, Loss: 1.3386
Epoch 4, Loss: 1.3287
Epoch 5, Loss: 1.3193
Epoch 6, Loss: 1.3103
Epoch 7, Loss: 1.3016
Epoch 8, Loss: 1.2932
Epoch 9, Loss: 1.2852
Chapter 3
120

<!-- PDF page 158 -->

Understanding the environment variables
When using torchrun, these 
idx_3155dbe7environment variables are set automatically:
Figure 3.6: RANK, LOCAL_RANK, WORLD_SIZE for a single node with 4 GPUs
Figure 3.6 shows RANK and LOCAL_RANK for a single node with four GPUs (as in the torchrun
‑‑nproc_per_node=4 example above). Variables:
RANK: Global rank of this process (0 to WORLD_SIZE-1)
LOCAL_RANK: Local rank within this node (0 to number of GPUs per node - 1)
WORLD_SIZE: Total number of processes
MASTER_ADDR: IP address of the master node (for single-node, this is localhost)
MASTER_PORT: Port for process group initialization (torchrun picks a free port)
For single-node training, you typically only care about LOCAL_RANK (to set which GPU this
process uses) and RANK (to identify the main process for logging/checkpointing).
Using DistributedSampler
The key to data parallelism is ensuring each
idx_08b823e3 process sees different data. DistributedSampler
does this by sharding the dataset across processes.
Figure 3.7: DistributedSampler shards dataset across ranks
• 
• 
• 
• 
• 
121
Distributed Training with PyTorch DDP

<!-- PDF page 159 -->

Figure 3.7 illustrates how the full dataset is split into contiguous, non-overlapping shards: each
rank receives a distinct segment of
idx_7ffac367 indices (e.g., with four ranks and N samples, rank 0 gets
indices (0 … ⎡N/4⎤ - 1), rank 1 the next quarter, and so on), so no sample is seen by more than
one process and the union of all shards covers the dataset.
1  |from torch.utils.data import DataLoader, Dataset
2  |from torch.utils.data.distributed import DistributedSampler
3  |
4  |class MyDataset(Dataset):
5  |    def __init__(self, size=1000):
6  |        self.data = torch.randn(size, 10)
7  |        self.labels = torch.randn(size, 1)
8  |    def __len__(self):
9  |        return len(self.data)
10 |    def __getitem__(self, idx):
11 |        return self.data[idx], self.labels[idx]
12 |
13 |def get_dataloader(rank, world_size, batch_size=32):
14 |    dataset = MyDataset(size=1000)
15 |    # Create DistributedSampler
16 |    sampler = DistributedSampler(
17 |        dataset,
18 |        num_replicas=world_size,
19 |        rank=rank,
20 |        shuffle=True,  # Shuffle data each epoch
21 |        drop_last=True
# avoids DDP sync issues
22 |    )
23 |    # Create DataLoader with sampler
24 |    dataloader = DataLoader(
25 |        dataset,
26 |        batch_size=batch_size,
27 |        sampler=sampler,
28 |        num_workers=4,
29 |        pin_memory=True
# Faster CPU->GPU transfer
30 |    )
31 |    return dataloader, sampler
32 |
33 |def train():
34 |    rank, local_rank, world_size, device = setup()
35 |    dataloader, sampler = get_dataloader(rank, world_size)
36 |    model = create_model().to(device)
Chapter 3
122

<!-- PDF page 160 -->

37 |    model = DDP(model, device_ids=[local_rank])
38 |    for epoch in range(10):
39 |        # CRITICAL: Set epoch for DistributedSampler
40 |        # This ensures different shuffling each epoch
41 |        sampler.set_epoch(epoch)
42 |        for batch_idx, (data, target) in enumerate(dataloader):
43 |            data = data.to(device)
44 |            target = target.to(device)
45 |            # Training step...
46 |            pass
47 |    cleanup()
A runnable version of this pattern is in code/train_ddp_sampler.py. From the chapter
directory, run:
$ export CUDA_VISIBLE_DEVICES=0,1,2,3
$ torchrun --nproc_per_node=4 code/train_ddp_sampler.py
Example output:
Epoch 0 avg loss: 1.2798
Epoch 1 avg loss: 1.2930
Epoch 2 avg loss: 1.2105
Epoch 3 avg loss: 1.2596
Epoch 4 avg loss: 1.0808
Epoch 5 avg loss: 1.0864
Epoch 6 avg loss: 1.0570
Epoch 7 avg loss: 1.0612
Epoch 8 avg loss: 1.0212
Epoch 9 avg loss: 0.9214
Done.
DistributedSampler assigns each process a disjoint subset of the dataset. For example, with 4
processes and 1000 samples, each process receives 250 samples. Shuffling is controlled by the
sampler: set shuffle=True on the sampler, and leave the DataLoader's shuffle at its default
(or omit it), since the sampler already determines the order of indices.
At the start of each
idx_950ff20a epoch you must call sampler.set_epoch(epoch). This seeds the sampler's
shuffle with the epoch index so that each epoch sees a different ordering. If you omit this call,
every epoch will iterate over the data in the same order.
123
Distributed Training with PyTorch DDP

<!-- PDF page 161 -->

The drop_last argument matters for synchronization. When it is True, the sampler drops the
last incomplete batch so that every rank performs the same number of steps; that avoids one
rank running ahead and blocking in collective calls. If you set drop_last=False (for instance to
use every sample in a small dataset), some ranks may have one extra batch. In that case the
training loop should use DDP's join() context so that ranks that finish early wait for the
others; otherwise the process can deadlock.
DataLoader internals for distributed training
Understanding how DataLoader works internally helps optimize data loading performance.
When you create a DataLoader with num_workers > 0, PyTorch uses multi-process data
loading.
Single-process vs Multi-process:
The DataLoader chooses
idx_68bfd789 between _SingleProcessDataLoaderIter (for num_workers=0) and 
_MultiProcessDataLoaderIter (for num_workers > 0) based on the num_workers parameter.
Figure 3.8: DataLoader with workers, index and result queues
Figure 3.8 illustrates the execution flow when num_workers > 0. The main process enqueues
batch indices into the index queue. Each worker process maintains its own copy of the dataset,
dequeues batch indices, loads, and preprocesses the corresponding data, and enqueues the
resulting batch tensors into the result queue. The main process then consumes batches from
the result queue for training. The annotation "while workers prefetch" highlights that training
on the current batch overlaps with workers preparing subsequent batches, enabling 
idx_b17e6d27pipeline
parallelism between data loading and computation. This design decouples data loading from
model computation through inter-process queues, reducing input pipeline bottlenecks.
Chapter 3
124

<!-- PDF page 162 -->

Multi-process data loading works as follows:
Main process: Creates an
idx_fe36e16e index queue and a result queue. It also spawns worker
processes.
Worker processes: Each worker process: 
Reads indices from the index queue
Fetches corresponding data from the dataset
Applies transforms/preprocessing
Puts processed data into the result queue
Prefetching: While the main process is using the current batch for training, workers
are already loading the next batch. This overlaps data loading with computation.
Pin memory: If pin_memory=True, a separate thread copies data from CPU to GPU
memory asynchronously, further overlapping data transfer with computation
DistributedSampler integration: Whenidx_83f83948 using DistributedSampler, each process's 
DataLoader only sees the indices assigned to that process. The sampler ensures no data overlap
between processes.
Performance tips:
Set num_workers per rank (each process spawns its own workers, so the node runs 
num_workers × world_size workers in total). A practical start is min(8,
cpu_cores_per_node / gpus_per_node / 2) on each rank
Use pin_memory=True for faster CPU-to-GPU transfer
Set prefetch_factor=2 (default) to prefetch batches ahead
Use persistent_workers=True to keep workers alive between epochs (reduces startup
overhead)
Device selection best practices
When setting up DDP, you need to assign
idx_4fa68be3 each process to a GPU. The standard approach:
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
device = torch.device(f'cuda:{local_rank}')
This ensures process 0 uses GPU 0, process 1 uses GPU 1, etc. Always use LOCAL_RANK for device
selection—don't use RANK (which is global across all nodes).
1. 
2. 
◦ 
◦ 
◦ 
◦ 
3. 
4. 
• 
• 
• 
• 
125
Distributed Training with PyTorch DDP

<!-- PDF page 163 -->

You can also set CUDA_VISIBLE_DEVICES before launching to restrict which GPUs are visible:
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 code/
train_ddp_multi_mini.py
This makes only GPUs 0-3 visible, and LOCAL_RANK will map to these GPUs (LOCAL_RANK 0 →
GPU 0, LOCAL_RANK 1 → GPU 1, etc.).
A complete single node example
Here's a complete example that
idx_39d4492e trains a small CNN on CIFAR-10 with DDP. It 
idx_0332097duses torchrun (as
earlier), so rank and world size come from the environment:
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torchvision
import torchvision.transforms as transforms
import os
def setup():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
return rank, local_rank, world_size
def cleanup():
    dist.destroy_process_group()
class Net(nn.Module):
def __init__(self):
super().__init__()
self.conv1 = nn.Conv2d(3, 6, 5)
self.pool = nn.MaxPool2d(2, 2)
self.conv2 = nn.Conv2d(6, 16, 5)
self.fc1 = nn.Linear(16 * 5 * 5, 120)
self.fc2 = nn.Linear(120, 84)
Chapter 3
126

<!-- PDF page 164 -->

self.fc3 = nn.Linear(84, 10)
def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
return x
def get_dataloader(rank, world_size, batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform
    )
    sampler = DistributedSampler(
        trainset, num_replicas=world_size, rank=rank, shuffle=True
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, sampler=sampler,
        num_workers=4, pin_memory=True
    )
return trainloader, sampler
def main():
    rank, local_rank, world_size = setup()
    device = torch.device(f'cuda:{local_rank}')
    model = Net().to(device)
    model = DDP(model, device_ids=[local_rank])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    trainloader, sampler = get_dataloader(rank, world_size)
for epoch in range(10):
        sampler.set_epoch(epoch)
        model.train()
for batch_idx, (data, target) in enumerate(trainloader):
            data, target = data.to(device), target.to(device)
127
Distributed Training with PyTorch DDP

<!-- PDF page 165 -->

optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
if rank == 0 and batch_idx % 100 == 0:
print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.
4f}')
if rank == 0:
print('Training finished')
    cleanup()
if __name__ == '__main__':
    main()
A idx_b9776ac0 runnable version is in code/train_ddp_cifar10.py. From the chapter directory, run:
torchrun --nproc_per_node=4 code/train_ddp_cifar10.py
Use your number of 
idx_24f0cf53GPUs in place of 4; to limit which devices are used, set 
CUDA_VISIBLE_DEVICES before the command. On first run, CIFAR-10 is downloaded into ./
data (relative to the current working directory). Only rank 0 prints loss and the final message;
the other ranks run silently. The example uses a fixed 10 epochs; for production, make the
number of epochs (and other hyperparameters) configurable via config or the command line.
Same pattern as the minimal example: one entry point, environment variables set by torchrun.
Setting up Multi-Node DDP
Multi-node DDP runs idx_a709a385one process per GPU across multiple machines. You get both scale
(models that don't fit on one node, or faster training with many GPUs) and a clear layout: each
machine is a node, and the total number of processes is the world size.
Chapter 3
128

<!-- PDF page 166 -->

Multi-Node rchitecture
Figure 3.9: RANK and LOCAL_RANK for 2 nodes × 2 GPUs (multi-node)
Figure 3.9 shows the
idx_689c6d67 layout for two nodes with two GPUs each: WORLD_SIZE 4, with RANKs 0–
3. Node 0 runs the processes with RANK 0 and 1 (each with LOCAL_RANK 0 and 1); node 1 runs
RANK 2 and 3 (again LOCAL_RANK 0 and 1 on that node). The same pattern scales—e.g. 4
nodes × 8 GPUs per node gives world size 32, with 8 processes per node.
Communication cost follows that layout. GPUs on the same node use NVLink (hundreds of GB/
s); GPUs on different nodes use InfiniBand or Ethernet, which is slower per link (tens of GB/s)
but can still yield high aggregate bandwidth. NCCL exploits this by reducing inside each node
first, then across nodes, then broadcasting the result back—keeping cross-node traffic down.
Launching Multi-Node training
Multi-node training idx_d3ae5bc5 requires every process to agree on where to rendezvous and how many
processes there are. That means specifying: the master node's address and port, total number
of nodes, and each node's rank. One way to do that is to run torchrun on each node and pass
these as flags; torchrun then sets MASTER_ADDR, MASTER_PORT, WORLD_SIZE, NODE_RANK, and 
NNODES (and per-process RANK, LOCAL_RANK) for you. Job schedulers like SLURM (see below) are
another common way—they set the same variables from the job layout.
For the 2 nodes × 2 GPUs layout above, run the following on each node. On the master node
(node 0):
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=0 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
129
Distributed Training with PyTorch DDP

<!-- PDF page 167 -->

On the worker node (node 1):
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=1 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
Replace <master_ip> with the actual IP of the master node. You can find it with:
hostname -I
Or if you have multiple interfaces:
ip addr show | grep inet
For larger 
idx_f9c57ca1runs (e.g. 4 nodes × 8 GPUs), use the same pattern and set ‑‑nnodes=4, 
‑‑nproc_per_node=8, and ‑‑node_rank=0,1,2,3 on the respective nodes.
Using SLURM for Multi-Node launch
Most HPC
idx_661d7ad7 clusters use SLURM for job scheduling. We cover SLURM and multi-node launch in
detail in Chapter 8; below is a minimal example for the same 2 nodes × 2 GPUs layout used
above:
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# Get node list
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
# Launch training
srun python code/train_ddp_multi_mini.py
Chapter 3
130

<!-- PDF page 168 -->

Or using torchrun with SLURM:
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=2 \
  --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT 
code/train_ddp_multi_mini.py
For larger jobs (e.g. 4 nodes × 8 GPUs), set ‑‑nodes=4, ‑‑ntasks‑per‑node=8, ‑‑gres=gpu:8,
and ‑‑nproc_per_node=8 in the torchrun variant.
Network configuration
For multi-node idx_b7cc4594training, network bandwidth and latency matter. InfiniBand is preferred over
Ethernet because:
Higher bandwidth: 200-400 Gb/s per link vs. 10-100 Gb/s for Ethernet
Lower latency: Sub-microsecond vs. microseconds
RDMA support: Direct GPU-to-GPU memory access
If you're using InfiniBand, make sure:
All nodes are on the same InfiniBand subnet
NCCL can detect InfiniBand interfaces (set NCCL_IB_DISABLE=0 if needed)
Firewall allows the master port (or disables firewall for cluster network)
You can test connectivity as follows. Raw InfiniBand bandwidth (ib_write_bw) is optional;
nccl-tests https://github.com/NVIDIA/nccl-tests (e.g. all_reduce_perf) is closer to what DDP
uses because it runs NCCL collectives on your fabric:
# Optional: raw IB bandwidth
ib_write_bw          # on node 0
ib_write_bw <node0_ip>  # on node 1
# Recommended: NCCL collective benchmark (after building nccl-tests)
# ./build/all_reduce_perf -b 8 -e 128M -f 2 -g <gpus_per_node>
• 
• 
• 
• 
• 
• 
131
Distributed Training with PyTorch DDP

<!-- PDF page 169 -->

Environment variables for Multi-Node
Multi-node uses idx_bada57fc the same variables as single-node—RANK, LOCAL_RANK, WORLD_SIZE, 
MASTER_ADDR, and MASTER_PORT—all set by torchrun or your job launcher (see "Understanding
the Environment Variables"). On multiple nodes, MASTER_ADDR must be the master node's real
IP address, not localhost, and every node must use the same MASTER_PORT (pick a free port on
the master—reusing 29500 across back-to-back jobs can hit "address already in use" while the
socket is in TIME_WAIT). Torchrun also sets NODE_RANK (this node's index from 0 to
num_nodes−1) and NNODES. When you launch with SLURM, you usually pass the node index
and node count into torchrun from $SLURM_NODEID and $SLURM_NNODES.
Before your first multi-node run, verify a few cluster basics that might otherwise produce
hangs or mysteriously slow jobs:
Matching software stack: CUDA driver, NCCL, and PyTorch builds should match on
every node. A rank on an older driver—or a different PyTorch build—is a common
source of init_process_group hangs and cryptic NCCL errors.
MASTER_ADDR is an IP, not a hostname: Every node must reach the same address on the
cluster network. Hostnames that resolve differently per node (or only on the master)
break rendezvous even when the launch command looks correct.
Pick the right network interface: On machines with multiple NICs (management
Ethernet plus InfiniBand), NCCL may bind to the wrong one. Set NCCL_SOCKET_IFNAME
to the cluster fabric interface (e.g. ib0; check with ip addr). See the Performance Issues
section for an example when debugging slow cross-node AllReduce.
A complete Multi-Node example
The same 
idx_dd16e35ctraining script can be used for both single-node and multi-node; only the launch
command changes. A runnable version is in code/train_ddp_multi_mini.py. Its structure
looks like this:
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
def setup():
"""Initialize process group. Works for both single-node and multi-node 
(torchrun sets env vars)."""
• 
• 
• 
Chapter 3
132

<!-- PDF page 170 -->

rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
return rank, local_rank, world_size
def main():
    rank, local_rank, world_size = setup()
if rank == 0:
print(f'Initialized process group: world_size={world_size}')
print(f'Master: {os.environ.get("MASTER_ADDR")}:
{os.environ.get("MASTER_PORT")}')
# Create model
    model = nn.Linear(10, 1).to(local_rank)
    model = DDP(model, device_ids=[local_rank])
# Training loop...
# (same as single-node example)
    dist.destroy_process_group()
if __name__ == '__main__':
    main()
Launch for multi-node (2×2 layout). On each node, set the env vars then run torchrun (on node
0 use NODE_RANK=0, on node 1 use NODE_RANK=1):
export MASTER_ADDR=<master_ip>   # IP of node 0
export MASTER_PORT=29500
export NODE_RANK=0               # 0 on master, 1 on worker node
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT code/
train_ddp_multi_mini.py
Debugging and troubleshooting
DDP training can fail in many ways. Most 
idx_a2426200failures fall into a few categories: hangs, wrong
results, out-of-memory errors, or performance issues. Let's go through each category with
common causes and fixes.
133
Distributed Training with PyTorch DDP

<!-- PDF page 171 -->

Hangs: the most common problem
DDP hangs are 
idx_ff5fb392usually caused by mismatched collective operations. Every process must call
the same collectives in the same order. If one process calls all_reduce while another is waiting
for something else, everything hangs.
Symptom: Training starts but hangs at a specific point, often during init_process_group or
during the first backward pass.
Common causes:
Mismatched WORLD_SIZE: If processes have different WORLD_SIZE values,
initialization hangs 
# WRONG: Different processes see different world_size
world_size = torch.cuda.device_count()  # Might differ per node
# RIGHT: Use environment variable set by launcher
world_size = int(os.environ['WORLD_SIZE'])
Conditional collectives: If some processes skip a collective call, others hang waiting 
# WRONG: Only rank 0 calls all_reduce
if rank == 0:
    dist.all_reduce(tensor)
# RIGHT: All processes call all_reduce
dist.all_reduce(tensor)
Firewall blocking ports: If MASTER_PORT is blocked, processes can't communicate 
# Test if port is accessible
telnet <master_ip> <master_port>
# Or use a different port
export MASTER_PORT=29501
Process group / NCCL timeout: PyTorch's process-group watchdog timeout is set in
Python, not via an NCCL_TIMEOUT environment variable (that name is not read by
PyTorch). The default is 30 minutes. For slow clusters or large jobs, pass a larger 
timeout to init_process_group: 
from datetime import timedelta
1. 
2. 
3. 
4. 
Chapter 3
134

<!-- PDF page 172 -->

dist.init_process_group(
    backend='nccl',
    timeout=timedelta(minutes=60),  # default is 30 minutes
)
For the NCCL backend, that timeout is enforced on collectives only when blocking wait is
enabled. Set these before init_process_group (PyTorch 2.2+ names; older releases use 
NCCL_ASYNC_ERROR_HANDLING and NCCL_BLOCKING_WAIT without the TORCH_ prefix):
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
For hang debugging, add targeted NCCL logging (verbose but readable):
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
Debugging hangs:
Add logging 
idx_3cb93361to see where each process gets stuck:
import logging
logging.basicConfig(level=logging.INFO)
def setup():
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    logging.info(f'Rank {rank}: Starting setup')
    torch.cuda.set_device(local_rank)
    logging.info(f'Rank {rank}: Set device')
    dist.init_process_group(backend='nccl')
    logging.info(f'Rank {rank}: Initialized process group')
return rank
Run with one process first to test basic correctness:
# Test single-process first
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py  # Should work without 
DDP
# Then test with torchrun
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py  # Single process with 
135
Distributed Training with PyTorch DDP

<!-- PDF page 173 -->

DDP
# Then scale up
torchrun --nproc_per_node=2 code/train_ddp_multi_mini.py
Wrong results or inconsistent gradients
Two problems are often confused. Loss that does not decrease or diverges usually indicates a
real bug (data sharding, learning rate after global batch scaling, missing set_epoch(), etc.).
Different loss values across separate runs with the same command is often normal—CUDA
and NCCL are not fully deterministic unless you enable slow deterministic mode.
Symptoms:
Loss doesn't decrease or diverges → treat as a bug (see When loss stalls or diverges
below)
Different curves on separate runs with the same seed → often expected; only chase bit-
level reproducibility for regression tests
When loss stalls or diverges, check the following:
Missing DistributedSampler.set_epoch(): Without this, all epochs see data in the
same order 
# WRONG: Same data order every epoch
for epoch in range(10):
for data, target in dataloader:
# Training...
# RIGHT: Shuffle data each epoch
for epoch in range(10):
    sampler.set_epoch(epoch)  # CRITICAL
for data, target in dataloader:
# Training...
Different random seeds across ranks: If each process seeds RNGs differently, ranks
will disagree and 
idx_ae13078ctraining can look wrong. Use the same seed setup on every rank: 
# Set seeds on all processes
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
• 
• 
1. 
2. 
Chapter 3
136

<!-- PDF page 174 -->

# Call this after setup(), before creating model
set_seed(42)
Data leakage: If DistributedSampler isn't used correctly, processes might see
overlapping data 
# WRONG: Using shuffle=True in DataLoader with DistributedSampler
dataloader = DataLoader(dataset, shuffle=True, sampler=sampler)  #
Conflict!
# RIGHT: Shuffle in sampler, not DataLoader
sampler = DistributedSampler(dataset, shuffle=True)
dataloader = DataLoader(dataset, sampler=sampler)  # No shuffle=True here
When separate runs differ but loss still looks healthy, that is usually CUDA/NCCL non-
determinism, not a DDP bug. To tighten
idx_16fd0a76 reproducibility for regression tests (slower training):
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
Verifying correctness:
Compare single-GPU vs multi-GPU loss trends with the same global batch size and learning
rate. They need not match step-by-step; a large systematic gap (e.g. 4× worse loss with 4 GPUs)
suggests a setup bug such as wrong per-GPU batch size or gradients summed instead of
averaged.
CUDA out of memory
OOM errors are common when scaling to multiple GPUs. The issue is that DDP replicates the
model on each GPU, so memory usage scales with the number of GPUs.
Symptom: RuntimeError: CUDA out of memory during training.
Common causes:
Batch size too large: Even with DDP, per-GPU batch size matters 
# If global batch size is 128 and you have 4 GPUs
# Per-GPU batch size should be 32, not 128
global_batch_size = 128
per_gpu_batch_size = global_batch_size // world_size
3. 
1. 
137
Distributed Training with PyTorch DDP

<!-- PDF page 175 -->

Gradients accumulating: If you're doing gradient accumulation, make sure to zero
gradients 
# WRONG: Gradients accumulate across accumulation steps
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss.backward()  # Gradients accumulate!
if (i + 1) % accumulation_steps == 0:
        optimizer.step()
# RIGHT: Zero gradients at the start of accumulation
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss = loss / accumulation_steps  # Scale loss
    loss.backward()
if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
Large activations: Some models (e.g., transformers with long sequences) have large
activation memory 
Solutions:
Reduce batch size: Lower per-GPU batch size
Gradient checkpointing: Trade compute for memory by recomputing
activations 
from torch.utils.checkpoint import checkpoint
# Replace
output = model(x)
# With
output = checkpoint(model, x)
Mixed precision: Use
idx_00ffe7ae FP16/BF16 to halve memory usage 
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for data, target in dataloader:
    optimizer.zero_grad()
with autocast():
        output = model(data)
2. 
3. 
◦ 
◦ 
◦ 
Chapter 3
138

<!-- PDF page 176 -->

loss = criterion(output, target)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
Clear cache (between jobs only): torch.cuda.empty_cache() returns reserved-
but-unused memory to the driver; it does not lower peak memory during an
active training step. Calling it inside the training loop forces synchronization and
slows training—use it between separate jobs or processes, not every iteration.
Performance issues
If training runs but is slow, the bottleneck is usually communication, data loading, or
inefficient kernels.
Symptom: GPU utilization is low or training is slower than expected.
Common causes:
Data loading bottleneck: If CPU can't keep up with GPU, GPUs sit idle 
# Increase num_workers
dataloader = DataLoader(dataset, num_workers=8, pin_memory=True)
# Or use prefetching
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, num_workers=8, prefetch_factor=2)
Small batch size: If batch size is too small, GPUs aren't fully utilized 
# Increase batch size (if memory allows)
batch_size = 128
# Instead of 32
Communication overhead: If model is small or communication is slow, AllReduce
dominates 
# Profile to see where time is spent
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, 
torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
# Training step
pass
◦ 
1. 
2. 
3. 
139
Distributed Training with PyTorch DDP

<!-- PDF page 177 -->

print(prof.key_averages().table(sort_by="cuda_time_total"))
Inefficient NCCL topology: NCCL might pick a suboptimal algorithm or the wrong
network interface (see the multi-node checklist under Setting Up Multi-Node DDP) 
# Set NCCL debug to see what algorithm is used
export NCCL_DEBUG=INFO
# Force specific algorithm (advanced, usually not needed)
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0  # cluster fabric NIC, not management 
Ethernet
Debugging performance:
Use PyTorch 
idx_23af6444profiler to identify bottlenecks:
from torch.profiler import profile, record_function, ProfilerActivity
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
with record_function("training_step"):
# Your training step
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
# Print results
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
Check GPU utilization:
# Monitor GPU utilization
watch -n 1 nvidia-smi
# Or use dstat
dstat -cdngy
4. 
Chapter 3
140

<!-- PDF page 178 -->

Network debugging
For multi-node training, network issues are common. Use NCCL debugging:
# Enable NCCL debug logging
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
# Test NCCL connectivity
python -c "import torch; torch.distributed.init_process_group('nccl'); 
print('OK')"
Check
idx_db968fce InfiniBand connectivity:
# List InfiniBand devices
ibdev2netdev
# Optional: raw IB bandwidth
ib_write_bw  # On one node
ib_write_bw <other_node_ip>  # On another node
# Recommended for DDP: NCCL collective tests (nccl-tests)
See the Network Configuration section above for when to prefer nccl-tests https://github.com/
NVIDIA/nccl-tests over raw ib_write_bw.
Profiling DDP performance
Before optimizing DDP, you need to 
idx_bbb44588understand where time is spent. PyTorch's profiler
provides detailed insights into DDP's computation-communication overlap, gradient
synchronization overhead, and data loading bottlenecks.
Using torch.profiler.profile for DDP analysis
The torch.profiler.profile context manager 
idx_019892f6captures detailed timing information
idx_77d1b2e8 for CPU
and CUDA operations. For DDP, you want to profile:
Forward pass time
Backward pass time (gradient computation)
AllReduce communication time
Overlap between computation and communication
Data loading time
• 
• 
• 
• 
• 
141
Distributed Training with PyTorch DDP

<!-- PDF page 179 -->

Here's a complete example of profiling DDP training:
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, record_function, ProfilerActivity
import torch.distributed as dist
def train_with_profiling(model, dataloader, optimizer, criterion, 
num_iterations=10):
"""Train with profiling to analyze DDP performance."""
    rank = dist.get_rank()
# Create profiler
with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,  # Enable stack traces for deeper analysis
    ) as prof:
with record_function("training_loop"):
for i, (data, target) in enumerate(dataloader):
if i >= num_iterations:
break
                data = data.cuda(rank, non_blocking=True)
                target = target.cuda(rank, non_blocking=True)
# Forward pass
with record_function("forward_pass"):
                    output = model(data)
                    loss = criterion(output, target)
# Backward pass (where DDP communication happens)
with record_function("backward_pass"):
                    loss.backward()
# Optimizer step
with record_function("optimizer_step"):
                    optimizer.step()
                    optimizer.zero_grad()
# Print profiling results (only on rank 0 to avoid duplicate output)
if rank == 0:
# Print key averages sorted by CUDA time
print("=" * 20)
print("DDP Performance Profile - Key Averages")
Chapter 3
142

<!-- PDF page 180 -->

print("=" * 20)
print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=30
        ))
# Print events sorted by self CUDA time (excludes child operations)
print("\n" + "=" * 80)
print("Top Operations by Self CUDA Time")
print("=" * 20)
print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=20
        ))
# Export to Chrome trace format for visualization
        prof.export_chrome_trace("ddp_trace.json")
print("\nChrome trace exported to ddp_trace.json")
print("Open chrome://tracing or https://ui.perfetto.dev/ to visualize")
return prof
A runnable script is in code/profile_ddp.py. From the chapter directory run (use 2 or more
GPUs, or omit CUDA_VISIBLE_DEVICES if you have multiple GPUs):
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 code/profile_ddp.py
Rank 0 prints key
idx_79381191 profile tables and writes ddp_trace.json to the current working directory.
PyTorch's export_chrome_trace() produces a Chrome trace JSON file—a timeline of CPU and
CUDA events. Figure 3.10 shows a representative DDP run. These viewers are enough for
spotting AllReduce overlap and data-loader gaps; for kernel-level NCCL analysis or cross-rank
visibility on multi-GPU and multi-node runs, use NVIDIA Nsight Systems (nsys) instead (see 
Chapter 10).
To inspect the timeline:
Open Chrome at chrome://tracing, or open ui.perfetto.dev https://ui.perfetto.dev/ in
any browser
Load the exported .json file (in Perfetto, drag the file onto the page)
Chrome andidx_05421cc7 Perfetto organize CUDA events by stream. DDPidx_2b84bd98 runs backward compute on the
default stream and launches NCCL AllReduce on separate communication streams (see the
overlap mechanism earlier in this chapter). Bars that overlap in time but sit on different stream
1. 
2. 
143
Distributed Training with PyTorch DDP

<!-- PDF page 181 -->

rows indicate overlap; events on the same stream are sequential regardless of horizontal
alignment.
AllReduce operations: nccl:all_reduce or similar gradient synchronization across
ranks.
Overlap indicators: Backward compute kernels (e.g., ConvolutionBackward0, 
LinearBackward) running concurrently with AllReduce on a different stream.
Communication overhead: AllReduce time as a share of total step time—under 20% is
good, 20–40% is acceptable, over 40% suggests a bottleneck. These bands depend on
model size and cluster topology (a small model on NVLink might sit near 5%; a large
model over Ethernet can land near 50% and still be expected).
Bucket boundaries: Multiple AllReduce operations during backward pass—one per
gradient bucket.
Figure 3.10: Chrome Tracing View of a DDP Run
• 
• 
• 
• 
Chapter 3
144

<!-- PDF page 182 -->

Analyzing Computation–Communication overlap
The key metric for DDP performance
idx_26bca272 is whether communication overlaps with computation. In
the trace, look for AllReduce on a communication stream running concurrently with backward
kernels on the compute stream—not merely adjacent boxes on the same row.
Here's a focused example that profiles just the backward pass to analyze overlap:
def analyze_ddp_overlap(model, loss):
"""Analyze computation-communication overlap in DDP backward pass."""
    rank = dist.get_rank()
with profile(
        activities=[ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
with record_function("backward_with_ddp"):
            loss.backward()
if rank == 0:
# Look for AllReduce operations
        events = prof.key_averages()
# Filter for NCCL AllReduce operations
        allreduce_ops = [e for e in events if 'nccl' in e.key.lower() and
'allreduce' in e.key.lower()]
        backward_ops = [e for e in events if 'backward' in e.key.lower() or
'gradient' in e.key.lower()]
print("=" * 20)
print("DDP Overlap Analysis")
print("=" * 20)
print(f"AllReduce operations found: {len(allreduce_ops)}")
print(f"Backward operations found: {len(backward_ops)}")
# Check if AllReduce overlaps with backward compute
        total_allreduce_time = sum(e.cuda_time_total for e in allreduce_ops)
        total_backward_time = sum(e.cuda_time_total for e in backward_ops)
print(f"\nTotal AllReduce time: {total_allreduce_time / 1000:.2f} ms")
print(f"Total backward compute time: {total_backward_time / 1000:.2f} ms")
# If backward time >> AllReduce time, overlap is working
if total_backward_time > total_allreduce_time * 1.5:
print("✓ Good overlap: Computation time exceeds communication time")
print("  This indicates AllReduce is happening concurrently with 
gradient computation")
145
Distributed Training with PyTorch DDP

<!-- PDF page 183 -->

else:
print("⚠ Limited overlap: Communication time is significant")
print("  
Consider: larger bucket size, faster interconnects, or larger models")
# Export trace for detailed visualization
        prof.export_chrome_trace("ddp_overlap_trace.json")
A runnable script that does only this overlap analysis is in code/profile_ddp_overlap.py.
From the chapter directory run:
torchrun --nproc_per_node=2 code/profile_ddp_overlap.py
Rank 0 prints the AllReduce vs backward times and writes ddp_overlap_trace.json. With the
script's minimal model (a single linear layer), backward compute is negligible, so you will
typically see "Total backward compute time: 0.00 ms" and "Limited overlap"—that is
expected; with larger models, backward time dominates, and 
idx_8b62e19coverlap becomes visible.
Example output:
DDP Overlap Analysis
=====================
AllReduce operations found: 1
Backward operations found: 1
Total AllReduce time: 1.06 ms
Total backward compute time: 0.00 ms
⚠ Limited overlap: Communication time is significant
  Consider: larger bucket size, faster interconnects, or larger models
...
Profiling Multi-Node DDP
For multi-node training, you 
idx_4e518a97want to profile communication between nodes separately from
intra-node communication:
def profile_multi_node_ddp(model, dataloader, optimizer, criterion):
"""Profile DDP with focus on inter-node vs intra-node communication."""
    rank = dist.get_rank()
    local_rank = rank % torch.cuda.device_count()
with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
Chapter 3
146

<!-- PDF page 184 -->

) as prof:
# Training step
for data, target in dataloader:
            data = data.cuda(local_rank)
            target = target.cuda(local_rank)
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
break
# Profile just one iteration
if rank == 0:
        events = prof.key_averages()
# Analyze NCCL operations
        nccl_ops = [e for e in events if 'nccl' in e.key.lower()]
print("=" * 20)
print("Multi-Node DDP Communication Analysis")
print("=" * 20)
for op in nccl_ops[:10]:  # Top 10 NCCL operations
print(f"{op.key}: {op.cuda_time_total / 1000:.2f} ms")
# Export for detailed analysis
        prof.export_chrome_trace(f"ddp_multinode_rank{rank}.json")
A runnable script is in code/profile_ddp_multinode.py. From the chapter directory run:
torchrun --nproc_per_node=2 code/profile_ddp_multinode.py
Rank 0 prints the top 10 NCCL operations and writes ddp_multinode_rank0.json.
Example output:
Multi-Node DDP Communication Analysis
====================================
nccl:all_reduce: 0.18 ms
ncclKernel_AllReduce_Sum_f32_RING_LL: 0.18 ms
Example: Profiling ResNet50 on CIFAR-10
To practice profiling a larger model, use the script in code/profile_ddp_resnet50.py. It runs
ResNet50 on CIFAR-10 with DDP for 5 iterations under the profiler. Rank 0 prints a table of the
147
Distributed Training with PyTorch DDP

<!-- PDF page 185 -->

top operations (by CUDA time) and exports resnet50_ddp_trace.json in the current working
directory. CIFAR-10 is downloaded to ./data on first run. From the chapter directory run:
torchrun --nproc_per_node=2 code/profile_ddp_resnet50.py
Open resnet50_ddp_trace.json at chrome://tracing or in Perfetto UI https://ui.perfetto.dev/
and use the same checklist as 
idx_640de69fbefore: look for AllReduce operations, whether they overlap with
backward compute, and how communication time compares to total step time. With ResNet50
you should see more backward compute and a clearer picture of overlap than with the minimal
linear model in the earlier scripts.
Optimizing DDP performance
Once you've profiled and 
idx_66596f9fidentified bottlenecks, optimize in this order: mixed precision and
gradient accumulation when memory or effective batch size is the limit; data-loader tuning
and overlap hygiene (no_sync(), avoiding blocking syncs in backward); bucket_cap_mb last,
when profiling shows a communication-bound backward pass.
Mixed precision training
Mixed precision (FP16 or BF16) reduces
idx_3cd0f21d memory use and can improve throughput. PyTorch's
Automatic Mixed Precision (AMP) provides a straightforward way to use it:
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for epoch in range(10):
for data, target in dataloader:
        optimizer.zero_grad()
# Forward pass in mixed precision
with autocast():
            output = model(data)
            loss = criterion(output, target)
# Backward pass with scaling
        scaler.scale(loss).backward()
# Optimizer step with unscaling
        scaler.step(optimizer)
        scaler.update()
GradScaler scales the loss before backward so that small gradients do not underflow; it also
detects overflow (inf or NaN), skips the optimizer step when overflow is detected, and adjusts
the scale factor over time. FP16 uses a 5-bit exponent and 10-bit mantissa and can underflow
Chapter 3
148

<!-- PDF page 186 -->

easily. BF16 uses an 8-bit exponent (as in FP32) and a 7-bit mantissa, so it is more stable with
less precision loss. For training, BF16 is often preferred; for inference, FP16 is commonly used
and can be faster. To use BF16 when the hardware supports it:
# Use BF16 (if supported)
with autocast(dtype=torch.bfloat16):
    output = model(data)
With DDP, the scaler 
idx_ed6eab7eshould be created before wrapping the model in DDP, and scaler.step()
and scaler.update() must be called on every process. The scaler skips the optimizer step
when it detects overflow.
Gradient accumulation
Gradient accumulation simulates a larger 
idx_192cca66batch size without increasing memory use:
parameters are updated only every few steps, while gradients are accumulated over those
steps. The pattern looks like this:
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps
# AllReduce only on the last micro-batch in each window
if (i + 1) % accumulation_steps != 0:
with model.no_sync():
            loss.backward()
else:
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
# If the epoch ends mid-window, step the remaining gradients once
if (i + 1) % accumulation_steps != 0:
    optimizer.step()
    optimizer.zero_grad()
It is useful when the desired batch size does not fit in memory, when a larger effective batch
size is needed for training stability, or when the dataset size is not divisible by the per-step
batch size. With DDP, backward() triggers AllReduce by default, so wrap intermediate micro-
batches in model.no_sync() and run AllReduce only on the last backward in each
149
Distributed Training with PyTorch DDP

<!-- PDF page 187 -->

accumulation window—otherwise, you pay for accumulation_steps collectives per optimizer
step instead of one.
Communication overlap optimization
DDP is designed to 
idx_9de7890aoverlap communication (AllReduce) with backward computation so that
gradient synchronization does not add its full cost to the step time. How much overlap is
achieved depends on how the training loop and data pipeline are set up. The following three
aspects are worth attention.
Avoid blocking operations in backward: Don't call synchronize() or blocking
operations during backward pass 
# WRONG: Blocks and prevents overlap
loss.backward()
torch.cuda.synchronize()  # Blocks!
optimizer.step()
# RIGHT: Let DDP handle synchronization
loss.backward()
optimizer.step()  # DDP synchronizes automatically
Use asynchronous data loading: Keep data loading pipeline busy: 
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=8,  # Parallel data loading
    pin_memory=True,  # Faster CPU->GPU transfer
    prefetch_factor=2
# Prefetch batches
)
Profile to verify overlap: Use profiler to see if AllReduce overlaps with compute: 
with torch.profiler.profile(
    activities=[ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    loss.backward()
# Check if AllReduce overlaps with backward compute
print(prof.key_averages().table())
1. 
2. 
3. 
Chapter 3
150

<!-- PDF page 188 -->

Tuning bucket sizes
DDP groups gradients into buckets
idx_c6816b88 for AllReduce. The default bucket size is 25 MB, but you can
tune it:
model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=50
# Increase from default 25 MB
)
Larger buckets mean fewer AllReduce calls and lower communication overhead, but gradients
are synchronized later in the backward pass. Smaller buckets synchronize earlier and can
improve overlap on slow interconnects, at the cost of more AllReduce invocations. Larger
buckets tend to work well for large models, for fast interconnects such as NVLink, or when
profiling shows that communication dominates. Smaller buckets are more appropriate for
small models, for slow or cross-node links, or when memory for communication buffers is
limited.
A suitable value can be 
idx_3388d395found by profiling a few choices (e.g. 10, 25, 50, and 100 MB), running a
short training segment for each, and comparing throughput. The default 25 MB is a reasonable
starting point for most setups.
bucket_sizes = [10, 25, 50, 100]  # MB
for bucket_size in bucket_sizes:
    model = DDP(model, device_ids=[local_rank], bucket_cap_mb=bucket_size)
# Run training for a few iterations
# Measure throughput
# Record results
Finding unused parameters
By default, DDP assumes all parameters 
idx_934a18dcreceive gradients. If some parameters don't (e.g., in
conditional models), DDP will hang waiting for gradients that never come.
Enable find_unused_parameters=True:
model = DDP(
    model,
    device_ids=[local_rank],
    find_unused_parameters=True
# Slower but handles unused params
)
151
Distributed Training with PyTorch DDP

<!-- PDF page 189 -->

Setting find_unused_parameters=True adds overhead, since DDP must traverse the
computation graph to determine which parameters receive gradients; it is best enabled only
when the model actually has unused parameters. When possible, structuring the model so that
every parameter receives a gradient avoids this cost; for conditional models, that may require
some restructuring.
Static graph optimization
When the computation graph does not 
idx_d99199fdchange between iterations, enabling static_graph as 
True allows DDP to optimize communication:
model = DDP(
    model,
    device_ids=[local_rank],
    static_graph=True
# Graph structure is static
)
With static_graph=True, DDP assumes that the set of used and unused parameters is fixed
and that the graph structure is identical every iteration; it can then optimize communication
patterns accordingly. This applies naturally to models without conditional logic, or to any
model whose graph has been verified to be static. Whether a given model can use a static graph
can be inspected after a few training iterations via DDP's internal logging:
# After training for a few iterations
ddp_logging_data = model._get_ddp_logging_data()
can_set_static_graph = ddp_logging_data.get("can_set_static_graph", False)
if can_set_static_graph:
print("Can enable static_graph=True")
Checkpointing and resuming distributed jobs
After optimizing your DDP training, you'll want to save progress regularly. Long training jobs
need checkpointing, and with DDP, you need to save and restore model state, optimizer state,
and random number generator state correctly. The patterns below use rank-0-only 
torch.save, which fits replicated DDP weights; at larger scale, gathering full state to one rank
becomes a write bottleneck. For parallel sharded saves, PyTorch provides 
torch.distributed.checkpoint (DCP)—each rank writes its shard—covered in Chapter 4.
Chapter 3
152

<!-- PDF page 190 -->

Saving checkpoints
Only rank 0 should write checkpoints to
idx_e81990d4 avoid race conditions:
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    rank = dist.get_rank()
if rank == 0:
        checkpoint = {
'epoch': epoch,
'model_state_dict': model.module.state_dict(),  # Note: .module
'optimizer_state_dict': optimizer.state_dict(),
'loss': loss,
        }
# Save scaler state if using AMP
if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        torch.save(checkpoint, filepath)
print(f'Checkpoint saved: {filepath}')
# All processes wait for rank 0 to finish
    dist.barrier()
When saving DDP model 
idx_7a4fd56bstate, the state dict must be taken from the underlying module via 
model.module.state_dict(), not from the DDP wrapper itself (model.state_dict()),
because the DDP wrapper exposes the real model as its .module attribute.
Loading checkpoints
Each process loads the same 
idx_1d091fadcheckpoint file so that all replicas resume from an identical state:
def load_checkpoint(model, optimizer, filepath, scaler=None):
    rank = dist.get_rank()
# All processes load from the same file
    checkpoint = torch.load(filepath, map_location=f'cuda:{rank}')
# Load model state
    model.module.load_state_dict(checkpoint['model_state_dict'])
# Load optimizer state
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# Load scaler state if using AMP
if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint['loss']
153
Distributed Training with PyTorch DDP

<!-- PDF page 191 -->

if rank == 0:
print(f'Checkpoint loaded: {filepath}')
print(f'Resuming from epoch {start_epoch}')
return start_epoch, best_loss
Saving RNG state for reproducibility
Fully reproducible resumes
idx_890601e6 require saving and restoring random number generator state
(PyTorch, CUDA, and optionally Python and NumPy). The following stores RNG state in the
checkpoint:
def save_checkpoint_with_rng(model, optimizer, epoch, filepath):
    rank = dist.get_rank()
if rank == 0:
        checkpoint = {
'epoch': epoch,
'model_state_dict': model.module.state_dict(),
'optimizer_state_dict': optimizer.state_dict(),
'rng_state': torch.get_rng_state(),
'cuda_rng_state': torch.cuda.get_rng_state_all(),
        }
# Also save Python and NumPy RNG if used
import random
import numpy as np
        checkpoint['python_rng_state'] = random.getstate()
        checkpoint['numpy_rng_state'] = np.random.get_state()
        torch.save(checkpoint, filepath)
def load_checkpoint_with_rng(model, optimizer, filepath):
    rank = dist.get_rank()
    checkpoint = torch.load(filepath, map_location=f'cuda:{rank}')
    model.module.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
# Restore RNG states
    torch.set_rng_state(checkpoint['rng_state'])
    torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
import random
import numpy as np
    random.setstate(checkpoint['python_rng_state'])
    np.random.set_state(checkpoint['numpy_rng_state'])
return checkpoint['epoch']
Chapter 3
154

<!-- PDF page 192 -->

Atomic checkpointing
If the process crashes while
idx_bb8000af writing, a partially written file can corrupt the checkpoint. Atomic
writes—writing to a temporary file then renaming it to the final path—ensure the on-disk
checkpoint is either complete or absent:
import os
import tempfile
def save_checkpoint_atomic(model, optimizer, epoch, filepath):
    rank = dist.get_rank()
if rank == 0:
# Write to temporary file first
        temp_file = filepath + '.tmp'
        checkpoint = {
'epoch': epoch,
'model_state_dict': model.module.state_dict(),
'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, temp_file)
# Atomic rename
        os.rename(temp_file, filepath)
print(f'Checkpoint saved: {filepath}')
    dist.barrier()
Checkpointing best practices
Checkpoints should be written on a
idx_a0ad08d2 regular schedule (e.g. every N epochs or every N
iterations), and multiple checkpoints should be retained rather than overwriting a single file.
Only rank 0 should write to storage to avoid race conditions; after it finishes, a 
dist.barrier() ensures all processes see the checkpoint before training continues.
Periodically verifying that saved checkpoints load correctly avoids surprises when resuming or
recovering from failure.
The same checkpoint patterns (rank‑0‑only writes, barriers, atomic saves, load at startup) are
reused for fault-tolerant and elastic training, where workers may be restarted after failures; see 
Elastic data parallelism.
Now that we've covered the essentials of DDP setup, debugging, profiling, optimization, and
checkpointing, let's explore some advanced features that DDP provides for specialized use
cases.
155
Distributed Training with PyTorch DDP

<!-- PDF page 193 -->

Advanced DDP features
DDP has several advanced features for specialized use cases: gradient hooks, communication
hooks, and join() for uneven inputs. These features give you fine-grained control over DDP's
behavior when you need to customize gradient synchronization or handle edge cases.
Gradient hooks
Hooks can be registered on 
idx_15108cc0parameters to inspect or modify gradients during the backward
pass. The hook
idx_2371a35d receives the gradient tensor and must return a gradient (the same or a modified
one). Because the model is wrapped in DDP, the parameter is accessed via model.module.*:
def gradient_hook(grad):
# Inspect or modify gradient
print(f'Gradient norm: {grad.norm().item()}')
return grad  # Must return gradient
# Register hook on a parameter
model.module.fc.weight.register_hook(gradient_hook)
Running a small example with:
torchrun --nproc_per_node=2 code/ddp_gradient_hook.py
produces output such as:
  [rank 0] gradient norm: 5.7640
Gradient hook ran during backward.
Such hooks are often used to clip gradients, to log or monitor gradient norms during training,
or to apply other per-parameter modifications before the optimizer updates the weights.
Communication hooks
Communication hooks replace
idx_4b182c38 DDP's default gradient synchronization with custom logic. The
hook is invoked
idx_73a35972 once per bucket; it receives the bucket's buffer, performs whatever reduction
or transformation is desired, and must return a future that completes with the (possibly
modified) tensor so that DDP can continue. Registering a hook that performs a plain AllReduce
looks like this:
def allreduce_hook(state, bucket):
"""Custom hook that does AllReduce on gradient bucket."""
    tensor = bucket.buffer()
Chapter 3
156

<!-- PDF page 194 -->

# Custom AllReduce (e.g., with compression)
    dist.all_reduce(tensor, async_op=False)
# Return future (DDP expects this)
    fut = torch.futures.Future()
    fut.set_result(tensor)
return fut
# Register hook
model.register_comm_hook(state=None, hook=allreduce_hook)
A runnable example is in code/ddp_comm_hook.py. From the chapter directory, run:
$ torchrun --nproc_per_node=2 code/ddp_comm_hook.py
Output is printed from inside the hook as each bucket is reduced; for example:
  [rank 0] comm hook: AllReduce on bucket (numel=2048)
  [rank 0] comm hook: AllReduce on bucket (numel=1024)
  [rank 0] comm hook: AllReduce on bucket (numel=64)
Typical idx_4a866eca pplications include gradient compression (e.g. quantization or sparsification), custom
idx_9d97c9c8reduction operations, and gradient filtering. Communication hooks are advanced: an incorrect
implementation can break DDP or cause incorrect training, so they are best used only when the
synchronization semantics are well understood.
Handling uneven inputs with join()
When different processes 
idx_e17a9364have different amounts of data (uneven inputs), some ranks finish
their iteration before others; DDP then hangs because the remaining processes are still waiting
in collective communication. The join() context manager avoids this by letting early-finished
processes participate in dummy AllReduce operations so they stay in sync with ranks that are
still training. The training loop is wrapped with model.join():
from torch.nn.parallel import DistributedDataParallel as DDP
model = DDP(model, device_ids=[local_rank])
# Wrap training loop with join()
with model.join():
for data, target in dataloader:
# Training step
        output = model(data)
        loss = criterion(output, target)
157
Distributed Training with PyTorch DDP

<!-- PDF page 195 -->

loss.backward()
        optimizer.step()
A runnable example is in code/ddp_join_demo.py: rank 0 has two batches and rank 1 has
three, so without join() the run would hang when rank 0 finishes early. From the chapter
directory:
$ torchrun --nproc_per_node=2 code/ddp_join_demo.py
Example output:
Running with join(): rank 0 has 2 batches, rank 1 has 3 batches.
  [rank 0] step 1 done.
  [rank 0] step 2 done.
join() demo finished (no hang).
Rank 0 completes 
idx_525d55c1its two steps and then participates in dummy AllReduces for rank 1's third
step before both exit.
join() is appropriate when the dataset size is not divisible by batch size × world_size, when
different processes have different dataset sizes, or when using dynamic batching.
Best practices and common patterns
The following practices 
idx_d3f60727keep DDP training reliable and efficient: validation order, launch
idx_f1f8c530
choice, reproducibility, data loading, profiling, and checkpointing.
Always validate single-process first. Before scaling to multiple GPUs, single-GPU training
should be verified:
# Test without DDP first
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py
# Then test with DDP (single process)
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py
# Then scale up
torchrun --nproc_per_node=4 code/train_ddp_multi_mini.py
Use torchrun for launching. torchrun is the recommended launcher: it handles process
creation and cleanup, sets the required environment variables (e.g. RANK, LOCAL_RANK, 
WORLD_SIZE), produces clearer error messages than manual spawning, and supports elastic
Chapter 3
158

<!-- PDF page 196 -->

training when restarts are needed. Manual process spawning is only necessary when the
launcher cannot meet a specific deployment or scheduling requirement.
Set seeds for reproducibility. Random seeds should be set on all processes:
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)  # After setup(), before creating model
Profile before optimizing. Guessing what is slow is unreliable; profiling identifies bottlenecks:
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
# Training step
pass
print(prof.key_averages().table(sort_by="cuda_time_total"))
Monitor GPU utilization. GPU utilization can be watched in real time with watch ‑n 1
nvidia‑smi or tools like dstat:
# Real-time monitoring
watch -n 1 nvidia-smi
# Or use dstat
dstat -cdngy
Low utilization often indicates a data-loading or communication bottleneck.
Use mixed precision. For most training, mixed precision (FP16/BF16) reduces memory use and
often doubles throughput with minimal code change; it is worth enabling unless there is a
specific reason not to.
Keep checkpoints. Long training jobs often fail; checkpoints should be saved regularly and
loading should be tested.
Test multi-node early. Multi-node
idx_64152a08 training has different failure modes than 
idx_8e596ca3single-node
(network issues, differing hardware); if multi-node is planned, it should be tested early.
159
Distributed Training with PyTorch DDP

<!-- PDF page 197 -->

Elastic data parallelism
Elastic data parallelism extends 
idx_20495f5fdata-parallel training with fault tolerance and optional
elasticity. In standard DDP, a single node or process failure brings down the entire job. Long-
running or multi-day training on shared or preemptible clusters often cannot afford that: you
want the run to recover from failures and, in some environments, to scale the number of
workers up or down as nodes join or leave. Elastic data parallelism addresses that by adding a 
process and fault-tolerance layer around the same gradient-synchronization logic that DDP
already provides.
In PyTorch this process layer is built into torchrun. It starts and monitors worker processes,
detects crashes, and re-runs a coordination step 
idx_7b07ba72called rendezvous so that a new worker group
can form—with the same or a different number of nodes. Gradient synchronization is still
performed by DDP inside each worker; the elastic layer does not implement AllReduce or any
training logic. It only manages process lifecycle and recovery. So in practice, elastic data
parallelism is DDP (gradient sync) plus the fault-tolerant process management that torchrun
provides when you enable it.
You launch with the same tool you have been using: torchrun. Without any elastic or
rendezvous options, it behaves as a static launcher and your job is ordinary DDP. When you
add ‑‑max‑restarts, ‑‑rdzv‑id, ‑‑rdzv‑backend, and ‑‑rdzv‑endpoint—and optionally a
node range such as ‑‑nnodes=MIN:MAX—you enable fault tolerance or elasticity. If a rank
crashes, the launcher stops all workers, runs rendezvous again, respawns the worker group,
and invokes your training script once more. If your script loads and saves checkpoints, training
can resumeidx_27290b37 from the last saved state; DDP itself is unaware of the restart. Two modes are 
idx_51e91e58available: fault-tolerant (fixed number of nodes; workers are restarted up to ‑‑max‑restarts,
world size unchanged) and elastic (‑‑nnodes=MIN:MAX, so nodes can leave or join and world
size can change between runs). For the full API, launch options, and implementation details,
see the
idx_9849db08 official Torch Distributed Elastic (TDE) documentation.[1]
How elastic training works
Workers
idx_4192231d are formed through rendezvous. Nodes contact a rendezvous endpoint (for example,
a host, and port where the c10d backend is running) and wait until the required number of
participants is reached—for elastic jobs, any number between MIN and MAX. The rendezvous
then completes and each process receives a global RANK and WORLD_SIZE. These values can
change after a restart or a membership change, so the training script must not hard-code
assumptions about them; when world size changes, effective global batch size changes too
(per-rank batch × world size), which shifts gradient noise and step-based learning-rate
schedules—loss spikes right after a resize are often this dynamics, not a 
idx_7b7b5cbfDDP bug. Each node 
Chapter 3
160

<!-- PDF page 198 -->

idx_ef3553aaruns an elastic agent that starts and monitors local workers, participates in rendezvous, and
restarts the worker group when a node fails or leaves: the agent stops all workers, runs a new
rendezvous, and restarts. Agents coordinate
idx_cc36388e via a rendezvous backend. The c10d backend
idx_fd1a41ff
uses a TCP store and needs no extra services; you pass ‑‑rdzv‑backend=c10d and 
‑‑rdzv‑endpoint=host:port (port defaults to 29400). The etcd and etcd-v2 backends use an
etcd server (v2 API must be enabled); prefer etcd-v2, as the etcd 
idx_d11f616cbackend is legacy and 
idx_e0648eefmay be
removed.
Launching elastic training
Run the same torchrun command on 
idx_4cf5c449every node (or let your job scheduler do it). On a single
node, fault-tolerant training is runnable as-is with the rendezvous endpoint on localhost:
torchrun --nnodes=1 --nproc_per_node=2 --max_restarts=2 \
    --rdzv_id=elastic_one_node --rdzv_backend=c10d \
    --rdzv_endpoint=127.0.0.1:29400 \
    code/train_elastic_checkpoint.py
One process is started per GPU; if one fails, the launcher restarts the group up to 
‑‑max_restarts times. The script train_elastic_checkpoint.py loads and saves checkpoints
so that after a restart, training resumes from the last epoch.
Multi-node elastic (2–4 nodes, 2 GPUs per node, up to 3 restarts): run the same command on
every node, replacing the endpoint with the master's hostname or IP:
torchrun --nnodes=2:4 --nproc_per_node=2 --max_restarts=3 \
    --rdzv_id=my_job --rdzv_backend=c10d \
    --rdzv_endpoint=MASTER_HOST:29400 \
    code/train_elastic_checkpoint.py
‑‑rdzv_id must be the same on all nodes; ‑‑rdzv_endpoint is the host and port where the
c10d store runs (the master node). For fault-tolerant mode with a fixed number of nodes (no
elasticity), use ‑‑nnodes=2 instead of ‑‑nnodes=2:4.
Progress across restarts is only preserved when the training script checkpoints: load the latest
checkpoint at startup (if present), train, and save periodically (e.g. every epoch). Only rank 0
should write; use a temporary file then rename for atomic writes (see the Checkpointing
section earlier in this chapter). The script code/train_elastic_checkpoint.py used in the
commands above follows this pattern. For clearer error summaries (including tracebacks)
when a worker fails, the entrypoint can be decorated with @record from 
torch.distributed.elastic.multiprocessing.errors.[2]
161
Distributed Training with PyTorch DDP

<!-- PDF page 199 -->

When to use elastic training
Elastic or
idx_c864aa17 fault-tolerant training is appropriate for long-running jobs (days or weeks) that
cannot afford to lose all progress on a single node failure, for unreliable or shared clusters
where node failures or preemptions are frequent, or when the number of nodes must be scaled
up or down during the run (elastic mode only). For short jobs or stable, dedicated clusters,
standard DDP with plain torchrun is simpler and usually sufficient.
Complete example: DDP with a transformer
The script code/train_transformer_ddp.py ties together DDP setup, DistributedSampler
with set_epoch(), mixed 
idx_5519a8f6precision (autocast and GradScaler), and per-epoch checkpointing
on rank 0, using a small GPT-style transformer (embedding, positional encoding, transformer
blocks, next-token prediction). It uses a dummy dataset (random token IDs) so you can run it
without downloading real data; the same wiring applies when you swap in a real dataset. To
try real data, you can plug in a tokenized corpus (e.g. the data pipeline from NanoGPT[3], a
small slice of a public dataset like C4 or OpenWebText, or any Dataset that returns integer
token sequences).
From the chapter directory, the script can be launched with:
$ torchrun --nproc_per_node=8 code/train_transformer_ddp.py
In the script, the dummy dataset or model can be replaced with real data or a larger
architecture. The DDP, AMP, and checkpointing logic remains unchanged. That pattern—a
single entrypoint, torchrun for launch, and a training loop that loads and saves checkpoints—
is what scales to many GPUs and allows recovery from failures, and it carries over directly to
production workloads.
Summary
DDP is the foundation of distributed training in PyTorch. Throughout this chapter, we've
covered how DDP works internally, how to set it up for single-node and multi-node training,
how to debug common issues, how to profile and optimize performance, and how to handle
advanced scenarios like checkpointing, asynchronous training, and elastic scaling.
Chapter 3
162

<!-- PDF page 200 -->

Understanding how DDP works—gradient synchronization, bucketing, overlap—helps you
write efficient training code and debug issues when they arise. The key concepts we've
explored include:
Gradient synchronization: DDP uses AllReduce to aggregate gradients across all
processes, ensuring model consistency
Computation-communication overlap: DDP overlaps gradient synchronization with
computation to hide communication latency
Process management: Using torchrun for launching and managing DDP processes
Data sharding: Using DistributedSampler to ensure each process sees different data
Performance optimization: Profiling, mixed precision, gradient accumulation, overlap
hygiene, and bucket tuning
Fault tolerance: Checkpointing and elastic training for long-running jobs
DDP is mature, well-optimized, and suitable for most distributed training scenarios. However,
for very large models that don't fit on a single GPU, you'll need to move beyond DDP to
techniques like FSDP (Fully Sharded Data Parallel), which we'll cover in the next chapter. FSDP
extends DDP by sharding model parameters across GPUs, enabling training of models that are
too large for any single GPU's memory.
Code summary
torch.distributed.init_process_group(): Initialize the process group for
distributed communication
DistributedDataParallel: PyTorch wrapper for data-parallel distributed training
DistributedSampler: Sampler that partitions dataset across multiple processes
torch.distributed.all_reduce(): Collective operation that sums tensors across all
ranks
torch.distributed.barrier(): Synchronize all processes in the group
torch.distributed.get_rank(): Get the rank of the current process
torch.distributed.get_world_size(): Get the total number of processes
torchrun: PyTorch launcher for distributed training
torch.nn.parallel.DistributedDataParallel: DDP wrapper class
torch.distributed.destroy_process_group(): Clean up the process group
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
163
Distributed Training with PyTorch DDP

<!-- PDF page 201 -->

References
https://docs.pytorch.org/docs/stable/distributed.elastic.html
PyTorch Elastic errors documentation:https://pytorch.org/docs/stable/elastic/
errors.html
https://github.com/karpathy/nanoGPT
Exercises
Implement manual gradient synchronization
Implement gradient synchronization manually using torch.distributed primitives to
understand what DDP does internally.
Requirements:
Function signature: 
def sync_gradients(model: nn.Module, world_size: int) -> None:
"""Synchronize gradients across all ranks using AllReduce."""
pass
Iterate through all model parameters with requires_grad=True
Use dist.all_reduce() with ReduceOp.SUM to sum gradients
Divide by world_size to compute the average
Handle parameters with None gradients (skip them)
Test your implementation:
import torch
import torch.nn as nn
import torch.distributed as dist
# Simple model
model = nn.Linear(100, 10).cuda()
# Forward and backward
x = torch.randn(32, 100).cuda()
y = torch.randn(32, 10).cuda()
loss = nn.MSELoss()(model(x), y)
1. 
2. 
3. 
• 
• 
• 
• 
• 
Chapter 3
164

<!-- PDF page 202 -->

loss.backward()
# Sync gradients manually
sync_gradients(model, world_size=dist.get_world_size())
# Verify: gradients should be identical across all ranks
print(f"Rank {dist.get_rank()}: weight grad sum = 
{model.weight.grad.sum().item():.4f}")
Compare DP vs DDP performance
Write a benchmark script that compares DataParallel (DP) and DistributedDataParallel (DDP)
performance.
Requirements:
Create a ResNet-50 model for benchmarking
Implement training loop for both DP and DDP
Measure: 
Throughput (samples/second)
GPU memory usage per device
GPU utilization percentage
Run with 2, 4, and 8 GPUs (if available)
Plot scaling efficiency: efficiency = (N_gpu * throughput_N) / (1 *
throughput_1)
Test your implementation:
import torch
import torch.nn as nn
from torchvision.models import resnet50
import time
def benchmark_dp(model, batch_size, num_iterations):
"""Benchmark DataParallel."""
    model = nn.DataParallel(model)
# ... training loop
return throughput
def benchmark_ddp(model, batch_size, num_iterations, rank, world_size):
"""Benchmark DistributedDataParallel."""
• 
• 
• 
◦ 
◦ 
◦ 
• 
• 
165
Distributed Training with PyTorch DDP

<!-- PDF page 203 -->

model = DDP(model, device_ids=[rank])
# ... training loop
return throughput
# Compare results
dp_throughput = benchmark_dp(resnet50().cuda(), batch_size=64, num_iterations=100)
ddp_throughput = benchmark_ddp(resnet50().cuda(), batch_size=64, 
num_iterations=100, rank, world_size)
print(f"DP throughput: {dp_throughput:.1f} samples/sec")
print(f"DDP throughput: {ddp_throughput:.1f} samples/sec")
print(f"DDP speedup: {ddp_throughput/dp_throughput:.2f}x")
Implement gradient bucketing
Implement a simplified version of DDP's gradient bucketing to understand communication
optimization.
Requirements:
Class signature: 
class GradientBucketer:
def __init__(self, model: nn.Module, bucket_size_mb: float = 25.0):
"""Initialize bucketer with model and bucket size."""
pass
def create_buckets(self) -> list[list[nn.Parameter]]:
"""Group parameters into buckets based on size."""
pass
def sync_bucket(self, bucket: list[nn.Parameter]) -> None:
"""Synchronize gradients for a single bucket."""
pass
def sync_all(self) -> None:
"""Synchronize all buckets in reverse order."""
pass
Group parameters into buckets of approximately bucket_size_mb megabytes
Flatten gradients within each bucket for efficient AllReduce
• 
• 
• 
Chapter 3
166

<!-- PDF page 204 -->

Sync buckets in reverse order (last layer first, like DDP)
Measure and report communication time per bucket
Test your implementation:
from torchvision.models import resnet50
model = resnet50().cuda()
bucketer = GradientBucketer(model, bucket_size_mb=25.0)
# Show bucket structure
buckets = bucketer.create_buckets()
for i, bucket in enumerate(buckets):
    size_mb = sum(p.numel() * 4 / 1e6 for p in bucket)
print(f"Bucket {i}: {len(bucket)} params, {size_mb:.1f} MB")
# Forward/backward
x = torch.randn(32, 3, 224, 224).cuda()
loss = model(x).sum()
loss.backward()
# Sync with timing
import time
start = time.time()
bucketer.sync_all()
print(f"Total sync time: {(time.time() - start) * 1000:.1f} ms")
Implement Fault-Tolerant DDP training
Create a training script with checkpointing and automatic recovery from failures.
Requirements:
Save checkpoints periodically (every N steps)
Checkpoint should include: 
Model state dict
Optimizer state dict
Learning rate scheduler state
Current epoch and step
Random states (torch, numpy, python)
Implement automatic resume from latest checkpoint
• 
• 
• 
• 
◦ 
◦ 
◦ 
◦ 
◦ 
• 
167
Distributed Training with PyTorch DDP

<!-- PDF page 205 -->

Handle rank 0 saving with barrier synchronization
Test recovery by killing and restarting training
Test your implementation:
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
class FaultTolerantTrainer:
def __init__(self, model, optimizer, checkpoint_dir, save_every=100):
self.model = model
self.optimizer = optimizer
self.checkpoint_dir = checkpoint_dir
self.save_every = save_every
self.step = 0
self.epoch = 0
def save_checkpoint(self):
"""Save checkpoint (rank 0 only)."""
pass
def load_checkpoint(self) -> bool:
"""Load latest checkpoint if exists. Return True if loaded."""
pass
def train_step(self, batch):
"""Single training step with periodic checkpointing."""
pass
# Usage
trainer = FaultTolerantTrainer(model, optimizer, "./checkpoints")
if trainer.load_checkpoint():
print(f"Resumed from step {trainer.step}")
for epoch in range(trainer.epoch, num_epochs):
for batch in dataloader:
        trainer.train_step(batch)
Analyze communication patterns with NCCL
Write a script that profiles NCCL communication patterns during DDP training.
• 
• 
Chapter 3
168

<!-- PDF page 206 -->

Requirements:
Use torch.cuda.Event to measure communication time
Profile different collective operations: 
AllReduce (gradient sync)
Broadcast (parameter sync)
AllGather (if used)
Measure bandwidth utilization: bandwidth = data_size / time
Compare with theoretical peak bandwidth
Generate a report showing communication bottlenecks
Test your implementation:
import torch
import torch.distributed as dist
def profile_allreduce(tensor_size_mb: float, num_iterations: int = 10):
"""Profile AllReduce performance."""
    tensor = torch.randn(int(tensor_size_mb * 1e6 / 4)).cuda()
# Warmup
for _ in range(3):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
# Profile
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
for _ in range(num_iterations):
        dist.all_reduce(tensor)
    end.record()
    torch.cuda.synchronize()
    time_ms = start.elapsed_time(end) / num_iterations
    bandwidth_gbps = (tensor_size_mb * 2 / 1000) / (time_ms / 1000)  # Ring 
AllReduce: 2x data
return time_ms, bandwidth_gbps
• 
• 
◦ 
◦ 
◦ 
• 
• 
• 
169
Distributed Training with PyTorch DDP

<!-- PDF page 207 -->

# Test different sizes
for size_mb in [1, 10, 100, 500]:
    time_ms, bw = profile_allreduce(size_mb)
print(f"Size: {size_mb:4d} MB, Time: {time_ms:6.2f} ms, Bandwidth: {bw:.1f}
GB/s")
Expected learning outcomes
After completing these exercises, you should be able to:
Understand how gradient synchronization works at a low level
Compare and contrast DP vs DDP performance characteristics
Implement gradient bucketing for communication optimization
Build fault-tolerant distributed training systems
Profile and analyze NCCL communication patterns
Identify and resolve communication bottlenecks in DDP training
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
Chapter 3
170


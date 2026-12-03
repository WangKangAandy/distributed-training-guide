# Chapter 8: Running Distributed Training with SLURM

> English source extracted from PDF pages 402-443.

<!-- PDF page 402 -->

8
Running Distributed Training with
SLURM
Managing GPU resources and coordinating multi-node jobs with SLURM
In a room full of top software designers, if two agree on the same thing, that's a
majority.
Bill Curtis
Introduction to clusters for HPC and AI training
The previous idx_e3408fdfchapters covered the theory and implementation of distributed training—DDP
for gradient synchronization, FSDP for memory efficiency, DeepSpeed for ZeRO optimization,
and Megatron for model parallelism. But understanding these frameworks is only half the
challenge. The other half is actually running them on real hardware: allocating GPUs across
nodes, coordinating processes, managing job queues, and handling the inevitable failures that
occur at scale.
Modern AI training happens on clusters—collections of interconnected machines that pool
their compute resources. A typical GPU cluster consists of compute nodes (each containing
multiple GPUs, CPUs, and memory), a high-speed interconnect (InfiniBand or high-bandwidth
Ethernet) linking the nodes, shared storage accessible from all nodes, and a head node that
manages job submission and scheduling. The cluster might have dozens to thousands of
nodes, representing millions of dollars in hardware that must be shared efficiently among
many users and projects.

<!-- PDF page 403 -->

This shared nature creates a fundamental challenge: how do you allocate resources fairly,
ensure jobs don't interfere with each other, and maximize utilization of expensive hardware?
In the early days of computing, users would sign up for time slots on a shared machine.
Modern clusters use job schedulers—software that accepts job requests, queues them based on
priority and resource availability, allocates resources when they become available, monitors
running jobs, and cleans up when jobs complete or fail.
Several job schedulers exist in the HPC ecosystem. PBS (Portable Batch System) and its
derivatives (Torque, PBS Pro) were dominant in traditional HPC.[1] LSF (Load Sharing Facility)
is popular in enterprise environments.[2] HTCondor excels at high-throughput computing
workloads where many independent jobs need to be distributed across available machines.[3]
Kubernetes has become the standard for cloud-native workloads.[4] But for GPU clusters
running AI training workloads, SLURM has emerged as the dominant choice, used by the
majority of academic institutions, national labs, and increasingly by cloud providers offering
HPC instances.
Why SLURM for AI training?
SLURM (Simple Linux Utility for Resource Management) started as a project at Lawrence
Livermore National Laboratory in 2002 and
idx_f98cfd51 has evolved into a sophisticated resource manager
supporting clusters with millions of cores.[5] Several factors make it particularly well-suited
for AI training workloads.
First, SLURM has first-class support for GPUs through its Generic Resource (GRES) system. You
can request specific GPU types (‑‑gres=gpu:a100:4), and SLURM ensures exclusive allocation
—no other job can access your GPUs while your job runs. This is critical for training, where
GPU memory fragmentation from shared access would cause out-of-memory errors.
Second, SLURM integrates seamlessly with PyTorch's distributed training. When SLURM
launches your job across multiple nodes, it automatically sets environment variables that map
directly to distributed training concepts: SLURM_PROCID becomes the global rank, 
SLURM_LOCALID becomes the local rank within a node, SLURM_NTASKS becomes the world size,
and SLURM_JOB_NODELIST provides the node list needed to establish communication. PyTorch's
torchrun launcher reads these variables and initializes the process group automatically.
Third, SLURM provides robust job management features essential for long-running training
jobs: job arrays for hyperparameter sweeps, job dependencies for multi-stage pipelines,
preemption, and checkpointing support for handling time limits, and detailed accounting for
tracking resource usage. These features become essential when training runs take days or
weeks.
Chapter 8
366

<!-- PDF page 404 -->

Fourth, SLURM scales efficiently. The same commands and scripts work whether you're
running on a 4-node lab cluster or a 10,000-node supercomputer. This portability means skills
transfer across institutions and cloud providers.
The integration between SLURM and PyTorch's distributed training is remarkably smooth once
you understand the mapping. Your training code doesn't need to know whether it's running on
a laptop with 2 GPUs or a cluster with 256—the abstraction handles the details. A job script
specifies resource requirements (‑‑nodes=4 ‑‑gres=gpu:8), SLURM allocates those resources
and sets up the environment, and your training script initializes distributed communication
using the environment variables SLURM provides.
SLURM architecture: A brief overview
Before diving into 
idx_908785b0usage, it helps to understand SLURM's architecture at a high level. SLURM
consists of several daemons that work together to manage the cluster:
slurmctld (controller daemon): The central brain that runs on the head node. It
manages the job queue, makes 
idx_456c9b91scheduling decisions, allocates resources, and monitors
job state. In production clusters, slurmctld typically runs in a high-availability
configuration with a backup controller.
slurmd (compute daemon): Runs on each compute node. It receives job allocations
from slurmctld, launches
idx_d1dbb0d0 and monitors tasks, reports node status back to the
controller, and enforces resource limits using Linux cgroups.
slurmdbd (database daemon): Optional but common in production. It stores
accounting data (job history, resource usage, user/project allocations) in a MySQL or
MariaDB database, enabling fair-share 
idx_951485d9scheduling and usage reporting.
When you submit a job with sbatch, the request goes to slurmctld, which queues it and
eventually allocates resources based on scheduling policies (priority, fair-share, backfill). Once
resources are available, slurmctld notifies the relevant slurmd daemons, which spawn your
job's processes and set up the environment variables your training script reads.
SLURM's 
idx_2b82bfe6scheduling algorithms, partition configurations, QOS (Quality of Service) policies,
and plugin architecture are rich topics that cluster administrators tune for their specific
workloads. This chapter focuses on the user-facing aspects—how to submit jobs, request
resources, and integrate with distributed training frameworks—rather than cluster
administration. For SLURM internals and administration, the official documentation[5] and
the SchedMD training materials provide comprehensive coverage.
• 
• 
• 
367
Running Distributed Training with SLURM

<!-- PDF page 405 -->

Figure 8.1: SLURM Architecture: slurmctld, slurmd, and slurmdbd daemons
Figure 8.1 illustrates the overall architecture. Users interact with the head node through
commands like sbatch (submit batch jobs), srun (run interactive commands), and squeue
(query job status). Submitting a new job or starting an interactive allocation goes through
slurmctld; once you hold an allocation, srun inside it talks directly to the local slurmd
daemons on allocated nodes. The controller maintains the job queue, tracks node states, and
makes scheduling decisions—when resources become available, it notifies the appropriate
slurmd daemons to launch job processes. Each slurmd manages its local node: spawning tasks,
enforcing resource limits via cgroups, monitoring process health, and reporting status back to
the controller. The optional slurmdbd daemon persists accounting data (job history, resource
consumption, user allocations) to a database, enabling fair-share scheduling policies that
balance resource usage across users and projects over time.
Setting up SLURM for Multi-GPU training
Most users won't need to install 
idx_d522945cSLURM themselves—cluster administrators handle that. But
understanding the configuration helps debug issues when jobs don't behave as expected, and
setting up a local test environment is invaluable for developing and debugging distributed
training scripts before submitting them to a production cluster.
Chapter 8
368

<!-- PDF page 406 -->

Simulating a Multi-Node cluster
For development and testing, you can simulate a multi-node cluster on a single physical
machine by running multiple SLURM compute 
idx_681a988edaemons (slurmd), each mapped to a different
GPU. This lets you test multi-node distributed training code without access to an actual
cluster.
The key insight is that SLURM's architecture separates the concept of a "node" from a physical
machine. Each slurmd daemon represents one node, and by running multiple daemons on
different ports, you can create virtual nodes that SLURM treats as independent machines. The
configuration in slurm.conf defines these virtual nodes:
# Enable multiple slurmd support
# Use $HOSTNAME or $(hostname) to get the actual hostname
NodeName=node6 NodeHostname=$HOSTNAME Port=17016 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
NodeName=node7 NodeHostname=$HOSTNAME Port=17017 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
Each virtual node listens on a different port (17016, 17017) but shares the same hostname. The 
Gres=gpu:1 declaration tells SLURM that each node has one GPU available. The corresponding 
gres.conf file maps these virtual GPUs to physical devices. The paths below (/dev/nvidiaN)
are NVIDIA-specific; other vendors use different device files—see the SLURM GRES
documentation https://slurm.schedmd.com/gres.html for your hardware. In this example,
we're using an 8-GPU machine and dedicating the last two GPUs (indices 6 and 7) to our
virtual cluster:
NodeName=node6 Name=gpu File=/dev/nvidia6
NodeName=node7 Name=gpu File=/dev/nvidia7
This mapping ensures that when a job requests ‑‑gres=gpu:1 on node6, SLURM sets 
CUDA_VISIBLE_DEVICES to expose only /dev/nvidia6 to that job. You can adjust the GPU
indices to use any available GPUs on your machine—for instance, /dev/nvidia0 and /dev/
nvidia1 if you want to use the first two GPUs instead. On a real cluster, each physical node
would have its own gres.conf entry mapping to its local GPUs.
369
Running Distributed Training with SLURM

<!-- PDF page 407 -->

Figure 8.2: Virtual multi-node cluster on a single physical machine
Figure 8.2 shows the virtual node setup. Two slurmd daemons (node6 and node7) run on the
same physical machine but listen on different ports. Each virtual node is mapped to a specific
GPU through gres.conf, allowing you to test multi-node distributed training code locally.
Quick setup and verification
The provided setup script automates the 
idx_76923ff1configuration process—creating a SLURM config
directory, writing slurm.conf and gres.conf for the virtual nodes, initializing state
directories, and starting slurmctld plus one slurmd per virtual node:
cd code
bash slurm_setup.sh
Once the daemons are running, verify the cluster is working correctly. First, add SLURM to your
PATH (replace $SLURM_PREFIX with your installation prefix, typically /opt/slurm or $HOME/
slurm):
export PATH=$SLURM_PREFIX/bin:$PATH
The sinfo command shows the cluster's partition and node status:
sinfo
# Example output:
# PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
# gpu*         up   infinite      2   idle node[6-7]
Chapter 8
370

<!-- PDF page 408 -->

The example output shows a partition named "gpu" (the asterisk indicates it's the default)
with 2 idle nodes. For more detailed node information, use scontrol show nodes. To verify
that jobs can actually run, submit a simple test:
srun -N 1 hostname
srun -N 2 hostname
The first command runs hostname on one node; the second runs it on both nodes
simultaneously. If both commands complete successfully and print the expected node names,
your SLURM setup is ready for distributed training experiments.
Submitting distributed training jobs
With SLURM configured and verified, the next step is submitting actual training jobs. SLURM
provides two primary submission methods: srun for interactive execution and sbatch for
batch submission. Understanding when to use each—and how to structure your job scripts—
is essential for productive cluster usage.
Interactive execution with srun
For quick tests and
idx_84770393 debugging, srun executes commands immediately on allocated resources.
You specify what you need, and SLURM either runs your command right away (if resources are
available) or waits until they become free. The code/train.py script is a self-contained
example that automatically detects SLURM environment variables, initializes distributed
training, and runs a simple 3-layer neural network (SimpleModel) on synthetic data
(SimpleDataset)—useful for verifying your cluster setup:
# Two nodes, 1 GPU each
srun -N 2 --gres=gpu:1 --cpus-per-task=4 python code/train.py
The flags tell SLURM exactly what resources your job requires: ‑N 2 requests two nodes, 
‑‑gres=gpu:1 requests one GPU per node, and ‑‑cpus‑per‑task=4 allocates four CPU cores for
data loading and preprocessing—a modest count suited to quick smoke tests. Production
batch scripts later in this chapter request more cores (for example 28) when DataLoader
workers and preprocessing need the headroom. SLURM finds nodes matching these
requirements, sets up the environment, and runs your command across all allocated resources
simultaneously.
371
Running Distributed Training with SLURM

<!-- PDF page 409 -->

Interactive execution is
idx_b840c20a convenient for development, but it ties up your terminal and requires
you to stay connected. For production training runs that may take hours or days, batch
submission is the standard approach.
Batch submission with sbatch
Batch jobs are
idx_2d9fa5c9 defined in shell scripts with special #SBATCH directives that specify resource
requirements. You submit the script to SLURM's queue, and it runs whenever resources
become available—even if you've logged off. Here's a typical batch script for distributed
training (a runnable version is in code/train_ddp.sh):
#!/bin/bash
#SBATCH --job-name=ddp-training
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
# Get node list and master address
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "World size: $WORLD_SIZE, Rank: $RANK, Local rank: $LOCAL_RANK"
# Run training
srun python code/train_ddp.py
The #SBATCH directives at the top define the job's resource envelope: 2 nodes, 1 GPU each, 28
CPU cores per task, 200GB memory, and a 24-hour time limit. The %j in output filenames
expands to the job ID, so each run gets unique log files. These directives are comments to the
shell but are parsed by sbatch before execution.
Chapter 8
372

<!-- PDF page 410 -->

The middle section sets up the distributed training environment. The critical piece is 
MASTER_ADDR—the hostname where rank 0 runs and where all other ranks connect to establish
the process group. The scontrol show hostnames command converts SLURM's compressed
node list format (e.g., node[6‑7]) into individual hostnames, and head ‑n 1 extracts the first
one as the master. The corresponding Python training script is in code/train_ddp.py.
Submit the job with sbatch, and SLURM returns a job ID immediately:
sbatch code/train_ddp.sh
You can then monitor your job's progress through the queue:
squeue                    # List all jobs
squeue -u $USER          # List your jobs
scontrol show job <job_id>  # Detailed job info
Figure 8.3: SLURM job state lifecycle
Figure 8.3 shows 
idx_15b9d4e3the job state transitions. Jobs start in PENDING while waiting for resources,
move to RUNNING when allocated, then COMPLETING during cleanup, and finally
COMPLETED on success. Jobs can also transition to FAILED (on error), CANCELLED (user
intervention), or TIMEOUT (exceeded time limit). Use squeue to see the current state and 
sacct for historical job information.
Understanding SLURM environment variables
When SLURM launches your job, it
idx_dc398122 automatically populates environment variables that your
training script can read to configure distributed communication. Understanding these
373
Running Distributed Training with SLURM

<!-- PDF page 411 -->

variables is essential for writing portable code that works across different cluster
configurations.
At the job level, SLURM provides variables describing the overall allocation. SLURM_JOB_ID
gives a unique identifier useful for naming log files and checkpoints. SLURM_JOB_NAME contains
the name you specified with ‑‑job‑name (or defaults to the script name). SLURM_JOB_NODELIST
lists allocated nodes in compressed format—for example, node[6‑7] or gpu‑node‑[001‑004]
—while SLURM_JOB_NUM_NODES gives the count. SLURM_SUBMIT_DIR records the directory from
which you submitted the job, useful for locating config files or data relative to your submission
location.
For distributed training, the process-level variables are most critical. Each task launched by
SLURM receives SLURM_PROCID, a globally unique rank from 0 to NTASKS-1 that identifies this
process among all processes in the job. SLURM_LOCALID gives the local rank within the current
node (0 to tasks-per-node-1), which you typically use for GPU binding—process with 
SLURM_LOCALID=0 uses GPU 0 on that node, and so on. SLURM_NODEID identifies which node
this process runs on (0 to NUM_NODES-1), and SLURM_NTASKS provides the total task count,
equivalent to world size in distributed training terminology. SLURM_TASKS_PER_NODE indicates
how many tasks run on each node, though this may vary across nodes in heterogeneous
allocations.
Resource-related variables help you tune performance. SLURM_CPUS_PER_TASK tells you how
many CPU cores are available per task—useful for setting num_workers in your DataLoader.
SLURM_GPUS_ON_NODE reports the GPU count on the current node, and SLURM_MEM_PER_NODE
gives the memory allocation in MB. When you request GPUs with ‑‑gres=gpu:N, SLURM's
GRES plugin sets CUDA_VISIBLE_DEVICES so each task sees only its allocated GPUs—typically
remapped to cuda:0, cuda:1, … within that task. You usually bind with LOCAL_RANK rather than
guessing from global rank; this prevents conflicts when multiple jobs share a node.
Chapter 8
374

<!-- PDF page 412 -->

For establishing network communication, SLURM_LAUNCH_NODE_IPADDR provides the IP address
of the launching node, and SLURM_STEP_NODELIST lists nodes participating in the current job
step when using srun within an allocation.
The mapping from SLURM to PyTorch distributed training is straightforward: SLURM_PROCID
becomes RANK, SLURM_LOCALID becomes LOCAL_RANK, and SLURM_NTASKS becomes WORLD_SIZE.
The MASTER_ADDR—the address where rank 0 listens for connections—is typically derived from
SLURM_JOB_NODELIST by extracting the first node's hostname. A typical setup script exports
these translations:
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
Once these variables are set, torchrun or 
torch.distributed.init_process_group(init_method='env://') reads them and
configures the process group automatically. On shared clusters, a fixed port like 29500 can
collide with another job and fail with an opaque NCCL error; randomizing MASTER_PORT as
above avoids most conflicts. This abstraction is powerful: your training 
idx_aa536553code doesn't need to
know whether it's running under SLURM, launched by torchrun on a single machine, or
orchestrated by a cloud provider. The same script works everywhere because it relies on
standard environment variables rather than SLURM-specific APIs.
Figure 8.4 illustrates this mapping visually. Your training script can either read SLURM
variables directly or use the exported PyTorch-standard variables (RANK, LOCAL_RANK, 
WORLD_SIZE, MASTER_ADDR). The torchrun launcher handles this translation automatically
when used with SLURM. Note that SLURM provides many additional environment variables
for specialized use cases—for a complete reference, consult the srun man page or the official
SLURM documentation.[5]
375
Running Distributed Training with SLURM

<!-- PDF page 413 -->

Figure 8.4: SLURM to PyTorch environment variable mapping
Launching distributed training frameworks with
SLURM
With the SLURM basics covered, we 
idx_47222cf8now turn to the practical question: how do you launch
different distributed training frameworks on a SLURM cluster? Each framework has its own
launcher and initialization pattern, but they all rely on the same SLURM environment variables
we discussed above.
Figure 8.5: Multi-node distributed training with SLURM
Chapter 8
376

<!-- PDF page 414 -->

Figure 8.5 illustrates the common pattern: SLURM allocates nodes and GPUs, launches
processes across the cluster, and sets environment variables that each framework reads to
establish distributed communication. The differences lie in how each framework wraps this
process.
The table below summarizes the key differences in SLURM integration:
Framework
Launcher
Distributed Init
SLURM Env
Handling
DDP
torchrun or srun
Manual
Export to RANK, 
WORLD_SIZE, etc.
FSDP
torchrun
Manual
Same as DDP
DeepSpeed
python
Automatic
Reads SLURM vars
directly
Megatron-LM
torchrun
Automatic
Reads SLURM vars
directly
"Manual" initialization means you call dist.init_process_group() explicitly in your training
script and handle environment variable setup in your SLURM batch script. "Automatic" means
the framework handles distributed initialization internally—DeepSpeed via 
deepspeed.init_distributed() and Megatron-LM through its own launcher infrastructure—
reading SLURM environment variables without requiring explicit setup code.
For detailed explanations of each framework's concepts and internals, refer to the earlier
chapters: DDP in Chapter 3, FSDP in Chapter 4, and DeepSpeed in Chapter 5. Here we focus
specifically on the SLURM launch patterns and provide complete working examples.
DDP with SLURM
As covered in
idx_57cc609b Chapter 3, PyTorch DDP replicates the entire model on each GPU, distributes
idx_aa838ffa data
across processes, and synchronizes gradients via AllReduce during the backward pass. Because
each GPU holds a complete copy of the model, DDP works best when your model fits
comfortably in a single GPU's memory. Here we focus on the SLURM-specific launch patterns.
The training script structure is straightforward (full version in code/train_ddp.py):
import os
import torch
import torch.distributed as dist
377
Running Distributed Training with SLURM

<!-- PDF page 415 -->

import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f'cuda:{local_rank}')
    model = nn.Linear(10, 1).to(device)
    model = DDP(model, device_ids=[local_rank])
for epoch in range(10):
# ... training code ...
if rank == 0:
print(f"Epoch {epoch} completed")
    dist.destroy_process_group()
if __name__ == '__main__':
    main()
The SLURM batch script sets up the environment and launches via torchrun (full version in 
code/train_ddp.sh):
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
srun torchrun \
    --nproc_per_node=1 \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    code/train_ddp.py
Chapter 8
378

<!-- PDF page 416 -->

Alternatively, you can use SLURM's built-in MPI support without torchrun:
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
srun python code/train_ddp.py
This approach 
idx_ce7e773arequires your Python code to use init_method='env://', which 
idx_08bc5c93reads RANK, 
WORLD_SIZE, MASTER_ADDR, and MASTER_PORT from environment variables.
FSDP with SLURM {#sec:slurm-fsdp-example}
As discussed in Chapter 4, FSDP
idx_28a7e9f2 shards model parameters, gradients, and optimizer states
across GPUs, dramatically
idx_767ab044 reducing per-GPU memory requirements for large models. The
SLURM launch pattern is identical to DDP—you use torchrun the same way. The difference is
in the Python code where you wrap the model with FullyShardedDataParallel instead of 
DistributedDataParallel. The example below uses FSDP1's CPUOffload helper; on PyTorch
2.4+ with FSDP2, swap in fully_shard() and CPUOffloadPolicy. As in Chapter 4, only the
Python wrapper changes, not the SLURM script.
Training script structure (full version in code/train_fsdp.py):
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    model = MyLargeModel()
379
Running Distributed Training with SLURM

<!-- PDF page 417 -->

model = FSDP(
        model,
        auto_wrap_policy=size_based_auto_wrap_policy,
        cpu_offload=CPUOffload(offload_params=True),
    )
# Training loop...
if __name__ == '__main__':
    main()
SLURM 
idx_8be3c673batch 
idx_9ce62423script (full version in code/train_fsdp.sh):
#!/bin/bash
#SBATCH --job-name=fsdp-training
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
srun torchrun \
    --nproc_per_node=1 \
    --nnodes=$SLURM_JOB_NUM_NODES \
    --node_rank=$SLURM_NODEID \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    code/train_fsdp.py
DeepSpeed with SLURM
As covered in Chapter 5, DeepSpeed's ZeRO idx_87244c7foptimizer provides three stages of memory
idx_5944ca08
optimization: ZeRO-1 partitions optimizer states, ZeRO-2 adds gradient partitioning, and
ZeRO-3 further partitions model parameters themselves. ZeRO-3 is conceptually similar to
FSDP—both shard parameters across GPUs—but DeepSpeed offers additional features like
CPU and NVMe offloading that can push the memory boundary even further. The example here
uses ZeRO-3 with CPU offloading, but you can easily switch to ZeRO-1 or ZeRO-2 by changing 
"stage": 3 to 1 or 2 in the configuration file if you don't need full parameter sharding.
Chapter 8
380

<!-- PDF page 418 -->

Unlike DDP and FSDP where you explicitly call dist.init_process_group() and use torchrun
as the launcher, DeepSpeed takes a different approach. It handles distributed initialization
internally via deepspeed.init_distributed(), reading SLURM environment variables directly
without requiring a separate launcher. This design simplifies the user experience—you just
run python train.py with the appropriate environment variables set, and DeepSpeed figures
out the distributed topology automatically.
The training script structure reflects this simplicity (full version in code/deepspeed/
train.py):
import torch
import deepspeed
from transformers import AutoModelForCausalLM, AutoTokenizer
def main():
    deepspeed.init_distributed()
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config="ds_zero3_offload.json"
    )
for epoch in range(10):
# ... training code ...
        model_engine.backward(loss)
        model_engine.step()
if __name__ == "__main__":
    main()
Notice that the script doesn't import torch.distributed or call init_process_group()—
DeepSpeed handles all of that internally. The deepspeed.initialize() call returns a 
model_engine that wraps your model with ZeRO 
idx_1ac8e7b6optimization, and you use 
model_engine.backward() and model_engine.step() instead
idx_ed4f01da of the standard PyTorch
optimizer methods.
381
Running Distributed Training with SLURM

<!-- PDF page 419 -->

The configuration file controls ZeRO behavior (code/deepspeed/ds_zero3_offload.json):
{
"train_batch_size": 2,
"gradient_accumulation_steps": 1,
"train_micro_batch_size_per_gpu": 1,
"fp16": { "enabled": true },
"zero_optimization": {
"stage": 3,
"offload_param": { "device": "cpu", "pin_memory": true },
"offload_optimizer": { "device": "cpu", "pin_memory": true }
  },
"optimizer": {
"type": "AdamW",
"params": { "lr": 5e-5, "weight_decay": 0.01 }
  }
}
The stage: 3 setting enables full parameter sharding, and the offload_param and 
offload_optimizer sections configure CPU offloading when the model exceeds total GPU
memory. The pin_memory: true option uses pinned (page-locked) CPU memory for faster
CPU-GPU transfers. Treat this JSON as a production-scale template—validate NCCL and
SLURM wiring with ZeRO stage 1 or 2 first, then enable stage 3 and CPU offload once the job
runs cleanly.
The SLURM batch script requires more setup than DDP because we need to manually export
the environment variables that DeepSpeed expects (code/deepspeed/run.slurm):
#!/bin/bash
#SBATCH --job-name=deepspeed-zero3
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
# Replace with your conda path and environment name
source ~/miniconda3/etc/profile.d/conda.sh
conda activate research
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
Chapter 8
382

<!-- PDF page 420 -->

export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=^docker,lo
export GLOO_SOCKET_IFNAME=eth0
srun --chdir="$SLURM_SUBMIT_DIR" --label \
    bash -c "
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate research
        export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
        export LOCAL_RANK=\$SLURM_LOCALID
        export RANK=\$SLURM_PROCID
        cd \"$SLURM_SUBMIT_DIR\"
        python train.py --deepspeed --deepspeed_config ds_zero3_offload.json
    "
The script sets MASTER_ADDR, MASTER_PORT, and WORLD_SIZE at the job level—derive the master
hostname with scontrol, not 127.0.0.1, or each node forms its own one-node process group
and gradients never sync across nodes. Thatidx_a9fce291 failure can stay hidden on the virtual two-node
setup earlier in this chapter, where
idx_498a2420 both slurmd daemons share one physical host. srun then
launches a bash subshell on each node; inside it, we export per-process variables
(CUDA_VISIBLE_DEVICES, LOCAL_RANK, RANK) from SLURM's task environment. The ‑‑label flag
prefixes each line of output with the task ID, which helps when debugging multi-node issues.
A few practical considerations when running DeepSpeed on SLURM clusters. DeepSpeed
requires the LOCAL_RANK environment variable, which you must explicitly export from 
SLURM_LOCALID—unlike torchrun, which sets this automatically. If you're using virtual nodes
for testing (as described earlier), remember to map node names to GPU indices appropriately
—for example, node6 should use GPU 6. IPv6 can cause connection issues on some clusters;
setting NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME to exclude problematic interfaces (like 
^docker,lo) often resolves this. Finally, remember to replace the conda path and environment
name in the script with your own setup.
Megatron-LM with SLURM
As introduced in Chapter 5, Megatron-LMidx_90c8ae7f provides NVIDIA's production-grade framework
combining tensor 
idx_99d89b5eparallelism, pipeline parallelism, sequence/context parallelism, and data
parallelism—all composable in a single training run. This multi-dimensional parallelism is
essential for training the largest language models where no single parallelism strategy suffices.
383
Running Distributed Training with SLURM

<!-- PDF page 421 -->

Before diving into the SLURM script, there's an important installation consideration (also
covered in Chapter 5). Unlike PyTorch's built-in DDP and FSDP, Megatron-LM requires
installation from source to get the full training infrastructure. The PyPI package 
megatron‑core only includes megatron.core (the model building blocks), but the training
scripts like pretrain_gpt.py require megatron.training, which is only available when you
install from the GitHub repository:
conda activate research  # Replace with your environment name
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
pip install --no-build-isolation '.[mlm,dev]'
You'll also need
idx_b1f55af0 to copy the training scripts (pretrain_gpt.py, gpt_builders.py, 
model_provider.py) to your
idx_120c9947 working directory, as these aren't installed as part of the package.
With the prerequisites in place, let's look at the SLURM batch script (code/megatron/
run.slurm):
#!/bin/bash
#SBATCH --job-name=megatron-gpt
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=logs/train_%j_%N.out
#SBATCH --error=logs/train_%j_%N.err
# Replace with your conda path and environment name
source ~/miniconda3/etc/profile.d/conda.sh
conda activate research
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}"
cd "$SCRIPT_DIR"
mkdir -p logs
PRETRAIN_SCRIPT="${SCRIPT_DIR}/pretrain_gpt.py"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
Chapter 8
384

<!-- PDF page 422 -->

export MASTER_PORT=${MASTER_PORT:-6000}
export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=^docker,lo
export NCCL_IB_DISABLE=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Model and training configuration
NUM_LAYERS=32; HIDDEN_SIZE=4096; NUM_ATTENTION_HEADS=32
TP_SIZE=1; CP_SIZE=1; PP_SIZE=1
MICRO_BATCH_SIZE=1; GLOBAL_BATCH_SIZE=128
srun --chdir="$SCRIPT_DIR" --label \
    bash -c "
        source ~/miniconda3/etc/profile.d/conda.sh
        conda activate research
        export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
        export LOCAL_RANK=\$SLURM_LOCALID
        export RANK=\$SLURM_PROCID
        torchrun --nproc_per_node=1 --nnodes=\$SLURM_JOB_NUM_NODES \\
            --node_rank=\$SLURM_NODEID --master_addr=\"$MASTER_ADDR\" \\
            --master_port=\"$MASTER_PORT\" \"$PRETRAIN_SCRIPT\" \\
            --use-mcore-models --num-layers $NUM_LAYERS \\
            --hidden-size $HIDDEN_SIZE --num-attention-heads $NUM_ATTENTION_HEADS 
\\
            --tensor-model-parallel-size $TP_SIZE --pipeline-model-parallel-size 
$PP_SIZE \\
            --micro-batch-size $MICRO_BATCH_SIZE --global-batch-size 
$GLOBAL_BATCH_SIZE \\
            --bf16 --mock-data --tokenizer-type NullTokenizer --vocab-size 128256
    "
The script idx_f21c9aadstructure follows the same pattern as DeepSpeed: set job-level environment 
idx_5ed48b92variables, then use srun to launch a bash subshell that sets per-process variables and invokes 
torchrun. The model configuration variables (NUM_LAYERS, HIDDEN_SIZE, etc.) define an 8B
parameter GPT model, while the parallelism variables (TP_SIZE, PP_SIZE, CP_SIZE) control
how the model is distributed—adjust these based on your hardware and model size. The
385
Running Distributed Training with SLURM

<!-- PDF page 423 -->

example uses mock data (‑‑mock‑data) for demonstration; for real training, you'd provide
actual data paths and a proper tokenizer. Remember to replace the conda path and
environment name in the script with your own setup before submitting:
cd code/megatron
sbatch run.slurm
One thing you'll notice when training with Megatron-LM is that checkpoint files can be quite
large. For an 8B parameter model, you might see checkpoint directories like this:
code/megatron/checkpoints/gpt_8b/iter_0000010/
27G     __0_0.distcp
27G     __0_1.distcp
27G     __1_0.distcp
27G     __1_1.distcp
24K     common.pt
4.0K    metadata.json
Why so large? The math is straightforward: model parameters in bf16 consume 8.03B × 2 bytes
= 16.06 GB, while Adam optimizer states in fp32 require 8.03B × 8 bytes = 64.24 GB (4 bytes
each for momentum and variance). That's already ~80 GB theoretically, and the actual size of
~108 GB includes additional overhead from distributed optimizer sharding, file format
metadata, and alignment padding for efficient parallel I/O. Each rank saves its own shard
(__0_0.distcp, __0_1.distcp, etc.) to enable parallel save/load operations across the cluster.
To manage checkpoint storage, consider using ‑‑save‑interval to control how frequently
checkpoints are saved, implementing checkpoint rotation to keep only recent checkpoints, and
using a distributed filesystem that can handle the I/O load.
Another practical consideration is checkpoint format conversion. Megatron-LM saves
checkpoints in a distributed format (.distcp files) that requires Megatron-LM to load. If you
want to use your trained model with other frameworks like vLLM or SGLang for inference, or
simply load it with vanilla PyTorch, you'll need to convert the checkpoint. The provided
conversion script (code/megatron/convert_megatron_checkpoint.py) handles this:
python code/megatron/convert_megatron_checkpoint.py \
    --checkpoint-dir code/megatron/checkpoints/gpt_8b/iter_0000010 \
    --output-dir exported_checkpoint \
    --format pytorch \
    --num-layers 32 --hidden-size 4096 --num-attention-heads 32 \
Chapter 8
386

<!-- PDF page 424 -->

--vocab-size 128256 --max-position-embeddings 2048 \
    --use-mcore-models --bf16
The exported checkpoint is completely standalone—no Megatron-LM is required to load it:
import torch
checkpoint = torch.load('exported_checkpoint/model.pt', map_location='cpu')
print(checkpoint['model_config'])
state_dict = checkpoint['model_state_dict']
The converted 
idx_bc83c50c heckpoint contains only model weights (no optimizer state), making it
idx_ee740d21
significantly smaller and compatible with any PyTorch-based inference framework. For
production HuggingFace format conversion with proper layer name mapping and tensor
reshaping, consider using Megatron-Bridge https://github.com/NVIDIA-NeMo/Megatron-
Bridge.
Advanced SLURM features for training
Beyond basic job submission, SLURM offers several advanced features that become invaluable
for serious training workflows. This section covers the most useful ones for AI practitioners.
Job arrays for hyperparameter tuning
When you need to run the 
idx_aa98658csame training script with different hyperparameters—a common
scenario for hyperparameter search—submitting jobs one by one quickly becomes tedious.
SLURM's job arrays let you submit a single script that spawns multiple independent jobs, each
with a unique task ID that you can use to select different configurations.
The #SBATCH ‑‑array=0‑9 directive tells SLURM to create 10 jobs (indices 0 through 9). Each
job receives its index in the SLURM_ARRAY_TASK_ID environment variable, which you can use to
compute hyperparameters. A runnable version is in code/train_array.sh:
#!/bin/bash
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# Each array task gets different hyperparameters
LRS=(0.001 0.0001 0.00001 0.000001)
LR=${LRS[$((SLURM_ARRAY_TASK_ID % 4))]}
BATCH_SIZE=$((32 * (SLURM_ARRAY_TASK_ID / 4 + 1)))
387
Running Distributed Training with SLURM

<!-- PDF page 425 -->

python code/train.py --lr $LR --batch_size $BATCH_SIZE
This example creates a grid search over 4 learning rates and 3 batch sizes (though only 10 of the
12 combinations run). Submit with sbatch code/train_array.sh, and SLURM schedules all
10 jobs—they may run in parallel if resources
idx_2ea73bc4 are available or queue up if not.
Interactive jobs with salloc
While sbatch is perfect for production training runs, debugging distributed code often
requires interactive access. The salloc command
idx_94dadfad allocates
idx_a9807d76 resources and gives you a shell
where you can run commands directly:
# Allocate 2 nodes, 1 GPU each, for 1 hour
salloc -N 2 --gres=gpu:1 --time=1:00:00
# Once allocated, run commands interactively
srun hostname
srun nvidia-smi
srun python code/train.py
# Release when done
exit
This workflow is invaluable for debugging—you can run your training script, see it fail, fix the
code, and immediately retry without waiting in the queue again. Just remember that your
allocation has a time limit, and idle time still counts against your quota.
Job dependencies
Real training pipelines often involve 
idx_e0f257c6multiple stages: data preprocessing, training, evaluation,
and checkpoint conversion. Rather than manually monitoring each job and submitting the
next, you can chain jobs with dependencies:
# Submit first job and capture its ID
JOB1=$(sbatch --parsable train_stage1.sh)
# Submit second job that starts only after first succeeds
sbatch --dependency=afterok:$JOB1 train_stage2.sh
The ‑‑dependency=afterok:$JOB1 flag tells SLURM to hold the second job until the first
completes successfully. Other dependency types include afterany (run regardless of exit
Chapter 8
388

<!-- PDF page 426 -->

status), afternotok (run only if the first fails), and singleton (run only one job with this name
at a time).
Checkpointing and job resumption
Long training runs inevitably encounter
idx_7bb94cd1 interruptions—time limits, node failures, preemption
by higher-priority jobs. Robust checkpointing is essential, and SLURM provides a mechanism
to 
idx_ae8df7f4gracefully handle time limits.
The ‑‑signal=SIGUSR1@90 directive tells SLURM to send a SIGUSR1 signal to your job 90
seconds before the time limit expires. Your script can trap this signal and trigger a checkpoint
save. That is separate from SIGTERM, which SLURM sends on immediate cancelation or
preemption (scancel, node drain)—handle both in production checkpoint code. A complete
example is in code/train_distributed.sh:
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=SIGUSR1@90  # Send signal 90 seconds before time limit
# Handle checkpoint signal
trap 'echo "Checkpointing..."; python code/checkpoint.py' SIGUSR1
python code/train.py --resume --checkpoint_dir=/path/to/checkpoints
When the signal arrives, the trap handler runs your checkpoint script, giving the training
process time to save state before SLURM terminates the job. Combined with the ‑‑resume flag
in your training script, you can seamlessly continue training across multiple job submissions.
Monitoring and debugging
When training jobs run for hours or days across multiple nodes, effective monitoring becomes
essential. You need to know whether your job is actually running, how resources are being
utilized, and where to look when things go wrong.
389
Running Distributed Training with SLURM

<!-- PDF page 427 -->

Job monitoring
The most basic 
idx_6bb32f6dmonitoring starts 
idx_03555d97with squeue, which shows the state of jobs in the queue.
Wrapping it with watch gives you a live dashboard:
# Watch job queue, refreshing every second
watch -n 1 squeue -u $USER
# Get detailed information about a specific job
scontrol show job <job_id>
# Watch a specific job's state changes
watch -n 1 scontrol show job <job_id>
The scontrol show job output includes useful details like the allocated nodes, start time,
time limit, and current state. For running jobs, you can check GPU utilization across all
allocated nodes:
# Check GPU usage across all nodes in your allocation
srun -N 2 nvidia-smi
# For a running batch job, attach to its step instead of SSH
srun --jobid=<job_id> nvidia-smi
To monitor job output in real-time, use tail ‑f on the output file. By default, SLURM writes
output to slurm‑<job_id>.out in the submission directory:
tail -f slurm-<job_id>.out
For long-running jobs, the sacct command provides historical information, including resource
usage:
# Show completed jobs with resource usage
sacct -j <job_id> --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# Show all your recent jobs
sacct -u $USER --starttime=2024-01-01
Chapter 8
390

<!-- PDF page 428 -->

Logging and output
SLURM captures stdout and stderr 
idx_cda10eccfrom your job and writes them to files. You can customize
the filenames using special format codes:
#SBATCH --output=train_%j.out    # %j = job ID
#SBATCH --error=train_%j.err     # Separate file for stderr
#SBATCH --output=train_%j_%N.out # %N = node name (useful for multi-node)
One challenge with distributed training is that all ranks write to the same output file by
default, making the output interleaved and hard to read. There are several strategies to handle
this.
The simplest approach is to use the ‑‑label flag with srun, which prefixes each line with the
task ID:
srun --label python train.py
For more control, implement rank-specific logging in your Python code:
import logging
import torch.distributed as dist
def setup_logging():
    rank = dist.get_rank() if dist.is_initialized() else 0
# Each rank logs to its own file
    logging.basicConfig(
        filename=f'train_rank_{rank}.log',
        level=logging.INFO,
format=f'[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s'
    )
# Optionally, only rank 0 logs to console
if rank == 0:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger().addHandler(console)
This gives you separate log files for each rank, making it much easier to debug rank-specific
issues.
391
Running Distributed Training with SLURM

<!-- PDF page 429 -->

Profiling distributed training
When your training is slower than 
idx_859669fcexpected, profiling helps identify where time is being spent.
PyTorch's built-in profiler integrates seamlessly with SLURM jobs—you just need to be
mindful that multiple ranks are running simultaneously.
The basic approach is to wrap a few training steps with the profiler context manager:
from torch.profiler import profile, record_function, ProfilerActivity
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
# Profile a few training steps
for step in range(5):
with record_function("forward"):
            output = model(input)
with record_function("backward"):
            loss.backward()
with record_function("optimizer"):
            optimizer.step()
# Save trace (only on rank 0 to avoid file conflicts)
if dist.get_rank() == 0:
    prof.export_chrome_trace("trace.json")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
The record_function context managers add named regions to your trace, making it easier to
identify which phase of training is the bottleneck. The with_stack=True option captures
Python call stacks, which helps trace performance issues back to specific lines of code.
The exported trace file can be viewed in Chrome's chrome://tracing or in TensorBoard. For
distributed training, pay particular attention to communication operations in the trace. If you
see ncclAllReduce or similar collective operations dominating your profile, you likely have a
communication bottleneck. Common remedies include increasing batch size to improve the
computation-to-communication ratio, using gradient accumulation to reduce synchronization
frequency, or enabling communication-computation overlap if your framework supports it.
Chapter 8
392

<!-- PDF page 430 -->

When the profiler 
idx_3e70e38adoesn't give you enough information about communication issues, NCCL
provides its own debugging output. Add these environment variables to your SLURM script:
export NCCL_DEBUG=INFO        # Detailed NCCL logging
export NCCL_DEBUG_SUBSYS=ALL  # All subsystems
export TORCH_DISTRIBUTED_DEBUG=DETAIL  # PyTorch distributed debugging
These produce verbose output showing exactly what NCCL is doing—connection
establishment, ring topology, bandwidth measurements, and any errors. This level of detail is
invaluable when debugging hangs or unexpected slowdowns, but the output volume makes it
impractical for production runs. Enable these flags selectively when investigating specific
issues.
Best practices
After working through the examples above, a few patterns emerge that are worth highlighting
explicitly.
Resource allocation
One common mistake is relying
idx_43515554 on cluster defaults for resource allocation. Different clusters
have different defaults, and what works on your lab cluster may fail silently on a shared HPC
system. Always specify resources explicitly in your batch scripts: ‑‑nodes, ‑‑gres, 
‑‑cpus‑per‑task, ‑‑mem, and ‑‑time. This makes your scripts portable and self-documenting.
When you need guaranteed exclusive access to nodes—common for large-scale training where
you want to avoid interference from other jobs—use the ‑‑exclusive flag. This ensures no
other jobs share your allocated nodes, even if you're not using all their resources.
Memory allocation deserves special attention. GPU out-of-memory errors are obvious, but CPU
memory exhaustion can cause silent failures or mysterious crashes. Request enough memory
with ‑‑mem (per node) or ‑‑mem‑per‑cpu, and remember that data loading workers consume
CPU memory too.
Checkpointing strategy
For long training runs, checkpointing strategy
idx_f9475122 can make the difference between losing days of
work and seamlessly resuming after an interruption. Save checkpoints at regular step intervals
rather than just at epoch boundaries—if your epochs are long, an epoch-based strategy means
losing significant progress on failure.
393
Running Distributed Training with SLURM

<!-- PDF page 431 -->

When using FSDP, leverage torch.distributed.checkpoint for efficient distributed saves
that don't require gathering the full model to a single rank. For DeepSpeed and Megatron-LM,
use their built-in checkpointing mechanisms, which handle sharded state correctly.
Most importantly, always test your resume logic before starting a long run. Submit a short job,
let it checkpoint, cancel it, and verify that resuming produces the same training dynamics.
Discovering a bug in your checkpoint loading after losing a week of training is painful.
Handling failures
At scale, failures are inevitable. Nodes crash, network connections drop, and jobs get
preempted. Design your training pipeline with
idx_9e027ead this in mind.
Implement health checks that detect hung processes—a common failure mode where one rank
crashes but others wait indefinitely at a collective operation. PyTorch's init_process_group
accepts a timeout parameter; set it to something reasonable (e.g., 30 minutes) so hung jobs
eventually fail rather than consuming resources indefinitely.
Ensure your data loading is robust to transient filesystem issues. Shared filesystems under
heavy load can occasionally return errors; wrapping data loading in retry logic with
exponential backoff prevents these transient issues from killing your job.
Finally, consider implementing automatic job resubmission for preemptible queues. Many
clusters offer lower-priority queues with shorter wait times but the possibility of preemption.
A wrapper script that detects preemption and resubmits the job (with 
‑‑dependency=singleton to prevent duplicates) can dramatically improve your effective
throughput on busy clusters.
Troubleshooting common issues
Even with careful setup, things can go wrong. This section covers the most common issues
you'll encounter and how to diagnose them.
Nodes not available
Sometimes your 
idx_78b0b649job sits in the queue with status PD (pending) longer than expected. The first
step is checking whether the nodes you're requesting are actually available:
sinfo -N -l
This shows each node's state. Common states include idle (available), alloc (in use), down
(unavailable), and drain (administratively disabled). If nodes are down or drained, you'll need
to wait for them to come back or adjust your job to use different nodes.
Chapter 8
394

<!-- PDF page 432 -->

If you're running a local test cluster (as described in the virtual node setup section), you may
need to manually resume nodes after a restart:
scontrol update NodeName=node[6-7] State=RESUME
GPU allocation issues
When jobs fail with GPU-related errors, first verify that SLURM sees the GPUs correctly:
scontrol show nodes | grep Gres
This shows the generic resources (including GPUs) configured for each node. If GPUs aren't
showing up, check the gres.conf file in your SLURM configuration directory. You can also test
GPU allocation directly:
srun -N 1 --gres=gpu:1 nvidia-smi -L
If this fails, the issue is likely in SLURM's GPU configuration rather than your training script.
Communication Errors
Distributed training failures often manifest as NCCL errors or timeouts during collective
operations. Start by verifying basic network connectivity between nodes:
srun -N 2 bash -c 'echo "$(hostname): $(ping -c 1 node6 | grep time=)"'
If nodes can't reach each other, check firewall rules, and network configuration. For NCCL-
specific issues, enable detailed logging with NCCL_DEBUG=INFO to see exactly where
communication fails. Common culprits include incorrect network interface selection (fix with 
NCCL_SOCKET_IFNAME), InfiniBand configuration issues (try NCCL_IB_DISABLE=1 to fall back to
Ethernet), and port conflicts (change MASTER_PORT if the default is in use).
Job hanging
Perhaps the most frustrating issue is a job that starts but then hangs indefinitely. This typically
happens when one rank crashes or gets stuck while others wait at a collective operation.
First, check if all processes are actually running by examining the job's output files and using 
squeue ‑j <job_id> to see the job state. If the job shows as running but produces no output,
try SSHing to the allocated nodes and checking process status with ps aux | grep python.
Common causes of hangs include mismatched world sizes (one rank thinks there are more
processes than actually launched), data 
idx_9ee29538loading issues where one rank can't access a file that
395
Running Distributed Training with SLURM

<!-- PDF page 433 -->

others can, and deadlocks from incorrect synchronization in custom code. Setting 
TORCH_DISTRIBUTED_DEBUG=DETAIL and using a reasonable timeout in init_process_group
helps diagnose these issues—at least the job will fail with an error message rather than
hanging forever.
Code summary
sbatch: SLURM command to submit batch jobs
srun: SLURM command to run interactive jobs
squeue: SLURM command to view job queue
scancel: SLURM command to cancel jobs
sinfo: SLURM command to view cluster information
sacct: SLURM command to view job accounting information
scontrol: SLURM command for cluster control and configuration
torchrun: PyTorch launcher compatible with SLURM
SLURM_PROCID: SLURM environment variable for process ID
SLURM_NTASKS: SLURM environment variable for number of tasks
Useful links
SLURM documentation and tools
SLURM Workload 
idx_41746d4aManager Documentation: https://slurm.schedmd.com/
SLURM GitHub Repository: https://github.com/SchedMD/slurm
Single-Node SLURM Cluster Docker: https://github.com/minyang-chen/single-
node-slurm-cluster-docker
DeepOps (GPU Cluster Deployment): https://github.com/NVIDIA/deepops
PyTorch distributed training
PyTorch Distributed Overview: https://pytorch.org/tutorials/beginner/
dist_overview.html
PyTorch FSDP Tutorial: https://pytorch.org/tutorials/intermediate/
FSDP_tutorial.html
PyTorch Distributed Checkpoint: https://pytorch.org/docs/stable/
distributed.checkpoint.html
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
Chapter 8
396

<!-- PDF page 434 -->

DeepSpeed and Megatron-LM
DeepSpeed Documentation: https://www.deepspeed.ai/
DeepSpeed GitHub: https://github.com/microsoft/DeepSpeed
Megatron-LM GitHub: https://github.com/NVIDIA/Megatron-LM
Megatron-Bridge (Checkpoint Conversion): https://github.com/NVIDIA-NeMo/
Megatron-Bridge
Tutorials and guides
Optimizing Language Model Training with SLURM (Medium, 2024): https://
medium.com/@viktorciroski/optimizing-language-model-training-a-practical-
guide-to-slurm-a6621d3c1bf2
Deploy an Auto-Scaling HPC Cluster with SLURM on GCP: https://
codelabs.developers.google.com/codelabs/hpc-slurm-on-gcp
Research
ZenFlow: Enabling Stall-Free Offloading Training via Asynchronous Updates (2025): 
https://arxiv.org/abs/2505.12242
Domino: Eliminating Communication in LLM Training via Generic Tensor Slicing and
Overlapping (2024): https://arxiv.org/abs/2409.15241
References
PBS Professional is now maintained by Altair. See https://www.altair.com/pbs-
professional/ for the commercial version, and https://github.com/openpbs/
openpbs for the open-source OpenPBS.
IBM Spectrum LSF is widely used in financial services and life sciences. See https://
www.ibm.com/products/hpc-workload-management.
HTCondor is developed by the Center for High Throughput Computing at UW–
Madison. See https://htcondor.org/ for the official site and https://
www.cs.utexas.edu/facilities/documentation/condor for an example deployment
at UT Austin.
Kubernetes can be extended for HPC workloads using projects like Volcano (https://
volcano.sh/) or the Kubernetes Job API with GPU scheduling plugins.
SLURM is maintained by SchedMD. Official documentation and downloads are
available at https://slurm.schedmd.com/.
• 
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
397
Running Distributed Training with SLURM

<!-- PDF page 435 -->

Exercises
Write a basic SLURM job script
Create a SLURM job script for distributed PyTorch training with proper resource allocation.
Requirements:
Request 2 nodes with 4 GPUs each
Set appropriate time limit and memory
Configure environment variables for distributed training
Handle NCCL initialization
Add logging and error handling
Test your implementation:
#!/bin/bash
#SBATCH --job-name=ddp-training
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
# Your implementation here:
# 1. Load modules (CUDA, Python, etc.)
# 2. Set MASTER_ADDR and MASTER_PORT
# 3. Set NCCL environment variables
# 4. Launch distributed training with srun
# Verify your script:
# sbatch train.slurm
# squeue -u $USER
# cat logs/<job_id>.out
Implement automatic checkpointing with SLURM
Create a training script that handles SLURM preemption and time limits gracefully.
• 
• 
• 
• 
• 
Chapter 8
398

<!-- PDF page 436 -->

Requirements:
Detect SLURM checkpoint signals: SIGUSR1 from #SBATCH ‑‑signal=SIGUSR1@90
(grace period before time limit) and SIGTERM from scancel or preemption
Save checkpoint before job ends
Implement automatic job resubmission
Resume from latest checkpoint
Track total training time across restarts
Test your implementation:
import signal
import os
import torch
import torch.distributed as dist
class SLURMCheckpointer:
def __init__(self, checkpoint_dir: str, model, optimizer):
self.checkpoint_dir = checkpoint_dir
self.model = model
self.optimizer = optimizer
self.step = 0
self.should_stop = False
# Register signal handlers
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGUSR1, self._handle_signal)
def _handle_signal(self, signum, frame):
"""Handle SLURM checkpoint or cancel signals."""
print(f"Received signal {signum}, saving checkpoint...")
self.should_stop = True
def save(self):
"""Save checkpoint (rank 0 only)."""
pass
def load(self) -> bool:
"""Load latest checkpoint. Return True if loaded."""
pass
• 
• 
• 
• 
• 
399
Running Distributed Training with SLURM

<!-- PDF page 437 -->

def should_checkpoint(self) -> bool:
"""Check if we should save and exit."""
return self.should_stop
# Usage in training loop
checkpointer = SLURMCheckpointer("./checkpoints", model, optimizer)
checkpointer.load()  # Resume if checkpoint exists
for step in range(checkpointer.step, max_steps):
# Training step
    loss = train_step(model, batch)
if checkpointer.should_checkpoint():
        checkpointer.save()
# Resubmit job
if int(os.environ.get("SLURM_PROCID", 0)) == 0:
            os.system("sbatch train.slurm")
break
Configure Multi-Node NCCL communication
Write a diagnostic script that verifies NCCL communication across SLURM nodes.
Requirements:
Verify all nodes can communicate
Measure inter-node bandwidth
Test different NCCL algorithms (Ring, Tree)
Identify communication bottlenecks
Generate diagnostic report
Test your implementation:
import torch
import torch.distributed as dist
import os
import time
def diagnose_nccl():
"""Diagnose NCCL communication in SLURM environment."""
# Initialize distributed
• 
• 
• 
• 
• 
Chapter 8
400

<!-- PDF page 438 -->

dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
# Get node information
    node_name = os.environ.get("SLURMD_NODENAME", "unknown")
print(f"Rank {rank}/{world_size} on {node_name}, GPU {local_rank}")
# Test AllReduce bandwidth
    sizes_mb = [1, 10, 100, 500]
    results = []
for size_mb in sizes_mb:
        tensor = torch.randn(int(size_mb * 1e6 / 4)).cuda()
# Warmup
for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
# Benchmark
        start = time.time()
for _ in range(10):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = time.time() - start
        bandwidth = (size_mb * 2 * 10) / elapsed  # Ring AllReduce ≈ 2× data 
moved; NCCL may pick Tree or other algorithms
        results.append((size_mb, bandwidth))
if rank == 0:
print(f"Size: {size_mb:4d} MB, Bandwidth: {bandwidth:.1f} GB/s")
# Test point-to-point (rank 0 to all others)
if rank == 0:
print("\nPoint-to-point latency:")
401
Running Distributed Training with SLURM

<!-- PDF page 439 -->

for target in range(1, world_size):
            tensor = torch.zeros(1).cuda()
            start = time.time()
for _ in range(100):
                dist.send(tensor, dst=target)
                dist.recv(tensor, src=target)
            elapsed = time.time() - start
            latency_us = (elapsed / 200) * 1e6
print(f"  Rank 0 <-> Rank {target}: {latency_us:.1f} us")
else:
        tensor = torch.zeros(1).cuda()
for _ in range(100):
            dist.recv(tensor, src=0)
            dist.send(tensor, dst=0)
    dist.destroy_process_group()
if __name__ == "__main__":
    diagnose_nccl()
Implement job array for hyperparameter search
Create a SLURM job array for parallel hyperparameter search.
Requirements:
Define hyperparameter grid
Map array task ID to hyperparameters
Run independent training jobs
Collect and compare results
Find best hyperparameters
Test your implementation:
#!/bin/bash
#SBATCH --job-name=hp-search
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
• 
• 
• 
• 
• 
Chapter 8
402

<!-- PDF page 440 -->

#SBATCH --output=logs/hp_%A_%a.out
# Hyperparameter grid
LEARNING_RATES=(1e-4 3e-4 1e-3 3e-3)
BATCH_SIZES=(16 32 64)
# Calculate indices
NUM_LR=${#LEARNING_RATES[@]}
LR_IDX=$((SLURM_ARRAY_TASK_ID % NUM_LR))
BS_IDX=$((SLURM_ARRAY_TASK_ID / NUM_LR))
LR=${LEARNING_RATES[$LR_IDX]}
BS=${BATCH_SIZES[$BS_IDX]}
echo "Task $SLURM_ARRAY_TASK_ID: LR=$LR, BS=$BS"
python train.py --lr $LR --batch-size $BS --output-dir results/
hp_$SLURM_ARRAY_TASK_ID
# collect_results.py
import os
import json
import glob
def collect_hp_results(results_dir: str):
"""Collect and compare hyperparameter search results."""
    results = []
for result_file in glob.glob(f"{results_dir}/hp_*/metrics.json"):
with open(result_file) as f:
            metrics = json.load(f)
        results.append(metrics)
# Sort by validation loss
    results.sort(key=lambda x: x["val_loss"])
print("Top 5 configurations:")
for i, r in enumerate(results[:5]):
print(f"{i+1}. LR={r['lr']}, BS={r['batch_size']}, "
f"Val Loss={r['val_loss']:.4f}")
403
Running Distributed Training with SLURM

<!-- PDF page 441 -->

return results[0]  # Best config
best = collect_hp_results("results")
print(f"\nBest: LR={best['lr']}, BS={best['batch_size']}")
Monitor and profile SLURM jobs
Create monitoring tools for tracking distributed training jobs on SLURM.
Requirements:
Monitor GPU utilization across nodes
Track training progress (loss, throughput)
Detect stragglers and communication issues
Generate real-time dashboard
Alert on anomalies
Test your implementation:
import subprocess
import time
import json
from datetime import datetime
class SLURMJobMonitor:
def __init__(self, job_id: int):
self.job_id = job_id
self.metrics_history = []
def get_node_list(self) -> list[str]:
"""Get list of nodes for this job."""
        result = subprocess.run(
            ["squeue", "-j", str(self.job_id), "-o", "%N", "-h"],
            capture_output=True, text=True
        )
return self._expand_nodelist(result.stdout.strip())
def get_gpu_utilization(self, node: str) -> dict:
"""Get GPU utilization on a node via srun (works without SSH access)."""
        result = subprocess.run(
            ["srun", "-w", node, "nvidia-smi",
"--query-gpu=utilization.gpu,memory.used,memory.total",
• 
• 
• 
• 
• 
Chapter 8
404

<!-- PDF page 442 -->

"--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )
# Parse output
        lines = result.stdout.strip().split("\n")
        gpus = []
for line in lines:
            util, mem_used, mem_total = map(float, line.split(", "))
            gpus.append({
"utilization": util,
"memory_used_gb": mem_used / 1024,
"memory_total_gb": mem_total / 1024,
            })
return gpus
def collect_metrics(self) -> dict:
"""Collect metrics from all nodes."""
        nodes = self.get_node_list()
        metrics = {
"timestamp": datetime.now().isoformat(),
"nodes": {}
        }
for node in nodes:
            metrics["nodes"][node] = self.get_gpu_utilization(node)
self.metrics_history.append(metrics)
return metrics
def detect_anomalies(self) -> list[str]:
"""Detect potential issues."""
        anomalies = []
if not self.metrics_history:
return anomalies
        latest = self.metrics_history[-1]
for node, gpus in latest["nodes"].items():
for i, gpu in enumerate(gpus):
if gpu["utilization"] < 50:
405
Running Distributed Training with SLURM

<!-- PDF page 443 -->

anomalies.append(f"{node} GPU {i}: Low utilization 
({gpu['utilization']:.0f}%)")
if gpu["memory_used_gb"] / gpu["memory_total_gb"] > 0.95:
                    anomalies.append(f"{node} GPU {i}: High memory usage")
return anomalies
# Usage
monitor = SLURMJobMonitor(job_id=12345)
while True:
    metrics = monitor.collect_metrics()
    anomalies = monitor.detect_anomalies()
print(f"\n[{metrics['timestamp']}]")
for node, gpus in metrics["nodes"].items():
        avg_util = sum(g["utilization"] for g in gpus) / len(gpus)
print(f"  {node}: {avg_util:.0f}% GPU util")
if anomalies:
print("  Anomalies:", anomalies)
    time.sleep(30)
Expected learning outcomes
After completing these exercises, you should be able to:
Write effective SLURM job scripts for distributed training
Handle job preemption and implement automatic checkpointing
Diagnose and optimize NCCL communication
Run hyperparameter searches with SLURM job arrays
Monitor and profile distributed training jobs
Troubleshoot common issues in SLURM environments
• 
• 
• 
• 
• 
• 
Chapter 8
406


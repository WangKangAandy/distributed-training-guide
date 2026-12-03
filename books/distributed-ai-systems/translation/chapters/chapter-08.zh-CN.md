<!-- PDF page 402 -->

# 第 8 章 使用 SLURM 运行分布式训练

管理 GPU 资源，并使用 SLURM 协调多节点作业

> 在一屋子顶尖软件设计师中，如果有两个人对同一件事意见一致，那就算多数了。
>
> ——Bill Curtis

## HPC 与 AI 训练集群简介

前面的章节介绍了分布式训练的理论与实现：用于梯度同步的 DDP、提高内存效率的 FSDP、提供 ZeRO 优化的 DeepSpeed，以及用于模型并行的 Megatron。但理解这些框架只是挑战的一半。另一半是让它们真正运行在实际硬件上：跨节点分配 GPU、协调进程、管理作业队列，以及应对规模扩大时不可避免的故障。

现代 AI 训练是在集群上进行的。集群由相互连接的机器组成，将各台机器的计算资源汇集起来。典型的 GPU 集群包含计算节点（每个节点具有多个 GPU、CPU 和内存）、连接节点的高速互连网络（InfiniBand 或高带宽以太网）、所有节点都能访问的共享存储，以及管理作业提交和调度的头节点。集群可能拥有数十乃至数千个节点，硬件价值达数百万美元，需要在许多用户和项目之间高效共享。

<!-- PDF page 403 -->

这种共享特性带来了一项根本性挑战：如何公平地分配资源、确保作业之间互不干扰，并最大限度地利用昂贵的硬件？在计算技术发展的早期，用户会登记预约共享机器的使用时段。现代集群则使用作业调度器：这类软件接收作业请求，依据优先级和资源可用情况将其排队，在资源可用时进行分配，监控运行中的作业，并在作业完成或失败后执行清理。

HPC 生态中有多种作业调度器。PBS（Portable Batch System，可移植批处理系统）及其衍生产品（Torque、PBS Pro）曾在传统 HPC 中占据主导地位。[1] LSF（Load Sharing Facility，负载共享工具）在企业环境中很受欢迎。[2] HTCondor 擅长处理高吞吐量计算工作负载，这类负载需要将大量独立作业分发到可用机器上。[3] Kubernetes 已成为云原生工作负载的标准。[4] 但对于运行 AI 训练工作负载的 GPU 集群，SLURM 已成为主流选择，大多数学术机构、国家实验室，以及越来越多提供 HPC 实例的云服务商都在使用它。

## 为什么 AI 训练要用 SLURM？

SLURM（Simple Linux Utility for Resource Management，简易 Linux 资源管理工具）最初是劳伦斯利弗莫尔国家实验室于 2002 年启动的一个项目，如今已发展成能够支持数百万核集群的成熟资源管理器。[5] 以下几个因素使它尤其适合 AI 训练工作负载。

首先，SLURM 通过通用资源（Generic Resource，GRES）系统为 GPU 提供原生支持。你可以请求特定类型的 GPU（`--gres=gpu:a100:4`），SLURM 会保证独占分配：作业运行期间，其他作业无法访问你的 GPU。这对训练至关重要，因为共享访问造成的 GPU 显存碎片可能导致内存不足错误。

其次，SLURM 与 PyTorch 分布式训练无缝集成。当 SLURM 跨多个节点启动作业时，会自动设置能够直接映射到分布式训练概念的环境变量：`SLURM_PROCID` 成为全局 rank，`SLURM_LOCALID` 成为节点内的本地 rank，`SLURM_NTASKS` 成为 world size，而 `SLURM_JOB_NODELIST` 则提供建立通信所需的节点列表。PyTorch 的 `torchrun` 启动器读取这些变量并自动初始化进程组。

第三，SLURM 提供了可靠的作业管理功能，对长时间运行的训练作业必不可少：用于超参数扫描的作业数组、用于多阶段流水线的作业依赖关系、用于应对时间限制的抢占与检查点支持，以及用于跟踪资源使用情况的详细记账功能。当训练持续数天或数周时，这些功能就变得不可或缺。

<!-- PDF page 404 -->

第四，SLURM 能够高效扩展。无论是在 4 节点的实验室集群，还是在拥有 10,000 个节点的超级计算机上，相同的命令和脚本都能使用。这种可移植性意味着相关技能可以在不同机构和云服务商之间通用。

一旦理解了映射关系，SLURM 与 PyTorch 分布式训练的集成就会非常顺畅。你的训练代码不必知道自己运行在配备 2 块 GPU 的笔记本电脑上，还是在拥有 256 块 GPU 的集群上，这些细节由抽象层处理。作业脚本指定资源需求（`--nodes=4 --gres=gpu:8`），SLURM 分配这些资源并设置环境，然后训练脚本利用 SLURM 提供的环境变量初始化分布式通信。

## SLURM 架构概览

在深入介绍使用方法之前，先从整体上了解 SLURM 的架构会很有帮助。SLURM 由多个协同管理集群的守护进程组成：

- **slurmctld（控制器守护进程）**：运行在头节点上的中央大脑。它管理作业队列、作出调度决策、分配资源并监控作业状态。在生产集群中，slurmctld 通常采用配有备用控制器的高可用配置。
- **slurmd（计算守护进程）**：运行在每个计算节点上。它从 slurmctld 接收作业资源分配，启动并监控任务，向控制器报告节点状态，并使用 Linux cgroups 强制执行资源限制。
- **slurmdbd（数据库守护进程）**：可选，但在生产中很常见。它将记账数据（作业历史、资源使用情况、用户／项目配额）存入 MySQL 或 MariaDB 数据库，以支持公平份额调度和使用情况报告。

当你用 `sbatch` 提交作业时，请求会发送到 slurmctld；后者将其放入队列，最终依据调度策略（优先级、公平份额、回填）分配资源。资源一旦可用，slurmctld 就会通知相应的 slurmd 守护进程，由它们创建作业进程，并设置训练脚本读取的环境变量。

SLURM 的调度算法、分区配置、QOS（Quality of Service，服务质量）策略以及插件架构涵盖丰富的内容，集群管理员会针对具体工作负载进行调优。本章关注面向用户的部分，即如何提交作业、请求资源以及与分布式训练框架集成，而不是集群管理。关于 SLURM 的内部机制和管理，官方文档[5]与 SchedMD 培训材料提供了全面介绍。

<!-- PDF page 405 -->

![图 8.1：SLURM 架构：slurmctld、slurmd 和 slurmdbd 守护进程](../assets/original/page-405-image-01.png)

*图 8.1：SLURM 架构：slurmctld、slurmd 和 slurmdbd 守护进程*

图中文字：User＝用户；submit＝提交；Head Node＝头节点；Job Queue＝作业队列；Scheduler＝调度器；Resource Mgr＝资源管理器；allocate & launch＝分配并启动；Compute Node＝计算节点；Tasks＝任务；Accounting＝记账。

图 8.1 展示了整体架构。用户通过 `sbatch`（提交批处理作业）、`srun`（运行交互式命令）和 `squeue`（查询作业状态）等命令与头节点交互。提交新作业或启动交互式资源分配需要经过 slurmctld；取得资源分配后，在其中运行的 `srun` 会直接与已分配节点上的本地 slurmd 守护进程通信。控制器维护作业队列、跟踪节点状态并作出调度决策；资源可用时，它会通知相应的 slurmd 守护进程启动作业进程。每个 slurmd 管理自己的本地节点：创建任务、通过 cgroups 强制执行资源限制、监控进程健康状况，并将状态报告给控制器。可选的 slurmdbd 守护进程将记账数据（作业历史、资源消耗、用户配额）持久化到数据库，使公平份额调度策略能够在一段时间内平衡不同用户和项目的资源使用。

## 为多 GPU 训练配置 SLURM

大多数用户不必自己安装 SLURM，这由集群管理员负责。但了解配置有助于在作业行为不符合预期时排查问题；而且，在将分布式训练脚本提交到生产集群之前，建立本地测试环境对脚本的开发和调试极有价值。

<!-- PDF page 406 -->

### 模拟多节点集群

在开发和测试时，你可以在一台物理机器上运行多个 SLURM 计算守护进程（slurmd），将每个守护进程映射到不同的 GPU，从而模拟多节点集群。这样即使没有实际集群，也能测试多节点分布式训练代码。

关键在于，SLURM 的架构将“节点”的概念与物理机器分离。每个 slurmd 守护进程代表一个节点，通过在不同端口运行多个守护进程，就能创建被 SLURM 视为独立机器的虚拟节点。`slurm.conf` 中的配置定义了这些虚拟节点：

```conf
# Enable multiple slurmd support
# Use $HOSTNAME or $(hostname) to get the actual hostname
NodeName=node6 NodeHostname=$HOSTNAME Port=17016 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
NodeName=node7 NodeHostname=$HOSTNAME Port=17017 \
    CPUs=112 RealMemory=240000 Gres=gpu:1 State=UNKNOWN
```

每个虚拟节点监听不同的端口（17016、17017），但共用同一个主机名。`Gres=gpu:1` 声明告知 SLURM，每个节点有一块可用的 GPU。相应的 `gres.conf` 文件将这些虚拟 GPU 映射到物理设备。下面的路径（`/dev/nvidiaN`）为 NVIDIA 所专用；其他厂商使用不同的设备文件，请查阅 [SLURM GRES 文档](https://slurm.schedmd.com/gres.html)，了解与你的硬件对应的信息。在本例中，我们使用一台 8 GPU 机器，将最后两块 GPU（索引为 6 和 7）专门用于虚拟集群：

```conf
NodeName=node6 Name=gpu File=/dev/nvidia6
NodeName=node7 Name=gpu File=/dev/nvidia7
```

这种映射保证了当作业在 node6 上请求 `--gres=gpu:1` 时，SLURM 会设置 `CUDA_VISIBLE_DEVICES`，只向该作业暴露 `/dev/nvidia6`。你可以调整 GPU 索引，使用机器上任何可用的 GPU；例如，如果想使用前两块 GPU，就改为 `/dev/nvidia0` 和 `/dev/nvidia1`。在真实集群中，每个物理节点都有自己的 `gres.conf` 条目，映射到该节点的本地 GPU。

<!-- PDF page 407 -->

![图 8.2：单台物理机器上的虚拟多节点集群](../assets/original/page-407-image-01.png)

*图 8.2：单台物理机器上的虚拟多节点集群*

图中文字：Physical Machine (8 GPUs)＝物理机器（8 块 GPU）；Virtual Node＝虚拟节点；Port＝端口；gres.conf mapping＝gres.conf 映射。node6 的端口为 17016，映射到 GPU 6（/dev/nvidia6）；node7 的端口为 17017，映射到 GPU 7（/dev/nvidia7）。

图 8.2 展示了虚拟节点的配置。两个 slurmd 守护进程（node6 和 node7）运行在同一台物理机器上，但监听不同的端口。每个虚拟节点通过 `gres.conf` 映射到特定的 GPU，让你能够在本地测试多节点分布式训练代码。

### 快速配置与验证

提供的配置脚本会自动完成配置过程：创建 SLURM 配置目录，为虚拟节点编写 `slurm.conf` 和 `gres.conf`，初始化状态目录，并启动 slurmctld，以及每个虚拟节点各自的一个 slurmd：

```bash
cd code
bash slurm_setup.sh
```

守护进程运行起来后，验证集群是否正常工作。首先，将 SLURM 添加到 `PATH`（将 `$SLURM_PREFIX` 替换为你的安装前缀，通常是 `/opt/slurm` 或 `$HOME/slurm`）：

```bash
export PATH=$SLURM_PREFIX/bin:$PATH
```

`sinfo` 命令显示集群的分区和节点状态：

```bash
sinfo
# Example output:
# PARTITION AVAIL  TIMELIMIT  NODES  STATE NODELIST
# gpu*         up   infinite      2   idle node[6-7]
```

<!-- PDF page 408 -->

示例输出显示了一个名为“gpu”的分区（星号表示它是默认分区），其中有 2 个空闲节点。要查看更详细的节点信息，请使用 `scontrol show nodes`。为了确认作业确实能够运行，提交一个简单测试：

```bash
srun -N 1 hostname
srun -N 2 hostname
```

第一条命令在一个节点上运行 `hostname`；第二条命令同时在两个节点上运行。如果两条命令都成功完成，并输出预期的节点名，你的 SLURM 环境就已准备好，可以开展分布式训练实验了。

## 提交分布式训练作业

完成 SLURM 的配置和验证后，下一步就是提交实际的训练作业。SLURM 提供了两种主要提交方式：用于交互式执行的 `srun`，以及用于批处理提交的 `sbatch`。了解何时使用哪一种方式，以及如何组织作业脚本，是高效使用集群的关键。

### 使用 srun 交互式执行

对于快速测试和调试，`srun` 会在分配到的资源上立即执行命令。你指定所需资源后，SLURM 要么立即运行命令（如果资源可用），要么等待资源空闲。`code/train.py` 脚本是一个自包含示例，会自动检测 SLURM 环境变量，初始化分布式训练，并在合成数据（`SimpleDataset`）上运行一个简单的 3 层神经网络（`SimpleModel`），适合用来验证集群配置：

```bash
# Two nodes, 1 GPU each
srun -N 2 --gres=gpu:1 --cpus-per-task=4 python code/train.py
```

这些标志精确地告知 SLURM 作业需要哪些资源：`-N 2` 请求两个节点，`--gres=gpu:1` 请求每个节点一块 GPU，`--cpus-per-task=4` 为数据加载和预处理分配四个 CPU 核心，这个适中的数量适合快速冒烟测试。当 DataLoader 工作进程和预处理需要更充裕的资源时，本章后面的生产批处理脚本会请求更多核心（例如 28 个）。SLURM 会寻找满足这些要求的节点，设置环境，并同时在所有已分配资源上运行你的命令。

<!-- PDF page 409 -->

交互式执行方便开发，但会占用终端，并要求你始终保持连接。对于可能持续数小时或数天的生产训练运行，批处理提交才是标准做法。

### 使用 sbatch 提交批处理作业

批处理作业定义在 shell 脚本中，通过特殊的 `#SBATCH` 指令指定资源需求。你将脚本提交到 SLURM 队列，资源可用时脚本就会运行，即便你已经退出登录也没有影响。下面是一个典型的分布式训练批处理脚本（可运行版本位于 `code/train_ddp.sh`）：

```bash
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
```

顶部的 `#SBATCH` 指令定义作业的资源范围：2 个节点，每个节点 1 块 GPU，每项任务 28 个 CPU 核心，200 GB 内存，以及 24 小时的时限。输出文件名中的 `%j` 会展开为作业 ID，因此每次运行都有独立的日志文件。对 shell 来说，这些指令是注释，但 `sbatch` 会在执行之前解析它们。

<!-- PDF page 410 -->

中间部分用于设置分布式训练环境。最关键的是 `MASTER_ADDR`：它是 rank 0 所在主机的主机名，其他所有 rank 都连接到这里来建立进程组。`scontrol show hostnames` 命令将 SLURM 的压缩节点列表格式（例如 `node[6-7]`）转换为逐个列出的主机名，`head -n 1` 则提取第一个主机名作为主节点。相应的 Python 训练脚本位于 `code/train_ddp.py`。

使用 `sbatch` 提交作业，SLURM 会立即返回一个作业 ID：

```bash
sbatch code/train_ddp.sh
```

随后，你可以通过队列监控作业进度：

```bash
squeue                    # List all jobs
squeue -u $USER          # List your jobs
scontrol show job <job_id>  # Detailed job info
```

![图 8.3：SLURM 作业状态生命周期](../assets/original/page-410-image-01.png)

*图 8.3：SLURM 作业状态生命周期*

图中文字：SLURM Job State Lifecycle＝SLURM 作业状态生命周期；Waiting for resources＝等待资源；Executing on nodes＝在节点上执行；Cleaning up processes＝清理进程；Finished successfully＝成功完成；Time limit hit＝达到时间限制；Error occurred＝发生错误；User cancelled＝用户取消。

图 8.3 展示了作业状态的转换。作业首先处于 PENDING（等待中）状态，等待资源；分配到资源后进入 RUNNING（运行中）状态；随后在清理阶段进入 COMPLETING（正在完成）状态；最终成功时进入 COMPLETED（已完成）状态。作业也可能转入 FAILED（失败，发生错误时）、CANCELLED（已取消，用户干预时）或 TIMEOUT（超时，超过时间限制时）状态。使用 `squeue` 查看当前状态，使用 `sacct` 查看历史作业信息。

## 理解 SLURM 环境变量

SLURM 启动作业时，会自动填充环境变量，训练脚本可读取这些变量来配置分布式通信。理解这些

<!-- PDF page 411 -->

变量，对于编写能在不同集群配置中工作的可移植代码至关重要。

在作业层面，SLURM 提供描述整体资源分配的变量。`SLURM_JOB_ID` 给出唯一标识符，可用于为日志文件和检查点命名。`SLURM_JOB_NAME` 包含通过 `--job-name` 指定的名称（默认是脚本名称）。`SLURM_JOB_NODELIST` 以压缩格式列出已分配的节点，例如 `node[6-7]` 或 `gpu-node-[001-004]`，而 `SLURM_JOB_NUM_NODES` 给出节点数量。`SLURM_SUBMIT_DIR` 记录提交作业时所在的目录，有助于根据提交位置定位相对路径下的配置文件或数据。

对于分布式训练，进程级变量最为关键。SLURM 启动的每项任务都会获得 `SLURM_PROCID`，这是从 0 到 `NTASKS-1` 的全局唯一 rank，用于在作业的所有进程中标识当前进程。`SLURM_LOCALID` 给出当前节点内的本地 rank（从 0 到 `tasks-per-node-1`），通常用于绑定 GPU：`SLURM_LOCALID=0` 的进程使用该节点上的 GPU 0，以此类推。`SLURM_NODEID` 标识当前进程运行在哪个节点上（从 0 到 `NUM_NODES-1`），而 `SLURM_NTASKS` 提供总任务数，相当于分布式训练术语中的 world size。`SLURM_TASKS_PER_NODE` 表示每个节点上运行多少项任务，但在异构资源分配中，不同节点的任务数量可能不同。

资源相关变量有助于调优性能。`SLURM_CPUS_PER_TASK` 告知每项任务可使用的 CPU 核心数，可用于设置 DataLoader 中的 `num_workers`。`SLURM_GPUS_ON_NODE` 报告当前节点上的 GPU 数量，`SLURM_MEM_PER_NODE` 给出以 MB 为单位的内存分配量。当你使用 `--gres=gpu:N` 请求 GPU 时，SLURM 的 GRES 插件会设置 `CUDA_VISIBLE_DEVICES`，使每项任务只能看到分配给它的 GPU；这些 GPU 通常会在任务内部重新映射为 `cuda:0`、`cuda:1`、……。通常应使用 `LOCAL_RANK` 进行绑定，而不是根据全局 rank 猜测；这样可以避免多个作业共享节点时发生冲突。

<!-- PDF page 412 -->

在建立网络通信时，`SLURM_LAUNCH_NODE_IPADDR` 提供启动节点的 IP 地址；在已分配的资源中使用 `srun` 时，`SLURM_STEP_NODELIST` 列出参与当前作业步骤的节点。

从 SLURM 到 PyTorch 分布式训练的映射非常直接：`SLURM_PROCID` 对应 `RANK`，`SLURM_LOCALID` 对应 `LOCAL_RANK`，`SLURM_NTASKS` 对应 `WORLD_SIZE`。`MASTER_ADDR` 是 rank 0 监听连接的地址，通常通过提取 `SLURM_JOB_NODELIST` 中第一个节点的主机名得到。典型的设置脚本会导出这些转换后的变量：

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((29500 + RANDOM % 1000))
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
```

设置这些变量后，`torchrun` 或 `torch.distributed.init_process_group(init_method='env://')` 会读取它们，并自动配置进程组。在共享集群上，29500 这样的固定端口可能与另一个作业发生冲突，导致难以理解的 NCCL 错误；如上所示随机选择 `MASTER_PORT` 可以避免大多数冲突。这层抽象十分强大：训练代码无须知道自己是在 SLURM 下运行、由 `torchrun` 在单机上启动，还是由云提供商编排。同一个脚本能在各处运行，因为它依赖标准环境变量，而非 SLURM 专属 API。

图 8.4 直观展示了这一映射。训练脚本既可以直接读取 SLURM 变量，也可以使用导出的 PyTorch 标准变量（`RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`）。与 SLURM 配合使用时，`torchrun` 启动器会自动处理这种转换。请注意，SLURM 还提供了许多用于特殊场景的环境变量；完整参考资料请查阅 `srun` 的 man 手册页或 SLURM 官方文档。[5]

<!-- PDF page 413 -->

![图 8.4：SLURM 到 PyTorch 的环境变量映射](../assets/original/page-413-image-01.png)

图 8.4：SLURM 到 PyTorch 的环境变量映射

图中文字：SLURM Variables／PyTorch Variables＝SLURM／PyTorch 变量；Global process ID＝全局进程 ID；Local ID within node＝节点内本地 ID；Total number of tasks＝任务总数；Node index (0 to N-1)＝节点索引（0 到 N−1）；List of allocated nodes＝已分配节点列表；Global rank＝全局 rank；Rank within node＝节点内 rank；Total processes＝总进程数；derived from above＝从上方信息推导；Master node address＝主节点地址；export or torchrun＝通过 export 或 torchrun。示例：SLURM_PROCID=3、SLURM_NTASKS=8 → RANK=3、WORLD_SIZE=8。

## 使用 SLURM 启动分布式训练框架

介绍完 SLURM 基础知识后，现在转向一个实际问题：如何在 SLURM 集群上启动不同的分布式训练框架？每个框架都有自己的启动器和初始化模式，但它们都依赖上文讨论过的同一组 SLURM 环境变量。

![图 8.5：使用 SLURM 进行多节点分布式训练](../assets/original/page-413-image-02.png)

图 8.5：使用 SLURM 进行多节点分布式训练

图中文字：Node＝节点；Process＝进程；AllReduce＝全归约；WORLD_SIZE=4（2 nodes × 2 GPUs）＝world size 为 4（2 个节点，每节点 2 块 GPU）。节点 0 的全局 rank 为 0、1，节点 1 的全局 rank 为 2、3；两节点各自的本地 rank 均为 0、1。

<!-- PDF page 414 -->

图 8.5 展示了共同的模式：SLURM 分配节点和 GPU，在集群中启动进程，并设置环境变量，供各框架读取以建立分布式通信。不同之处在于每个框架如何封装这一过程。

下表概述了集成 SLURM 时的主要差异：

| 框架 | 启动器 | 分布式初始化 | SLURM 环境变量处理方式 |
| --- | --- | --- | --- |
| DDP | `torchrun` 或 `srun` | 手动 | 导出为 `RANK`、`WORLD_SIZE` 等 |
| FSDP | `torchrun` | 手动 | 与 DDP 相同 |
| DeepSpeed | `python` | 自动 | 直接读取 SLURM 变量 |
| Megatron-LM | `torchrun` | 自动 | 直接读取 SLURM 变量 |

“手动”初始化意味着在训练脚本中显式调用 `dist.init_process_group()`，并在 SLURM 批处理脚本中处理环境变量设置。“自动”意味着框架在内部处理分布式初始化：DeepSpeed 通过 `deepspeed.init_distributed()`，Megatron-LM 通过自身的启动器基础设施读取 SLURM 环境变量，无须显式编写设置代码。

有关各框架概念和内部机制的详细说明，请参阅前面的章节：第 3 章介绍 DDP，第 4 章介绍 FSDP，第 5 章介绍 DeepSpeed。这里专门关注 SLURM 启动模式，并提供完整的可运行示例。

### DDP 与 SLURM

正如第 3 章所述，PyTorch DDP 在每个 GPU 上复制整个模型，将数据分配到不同进程，并在反向传播期间通过 AllReduce 同步梯度。由于每个 GPU 都保存一份完整的模型副本，当模型能轻松放入单个 GPU 的显存时，DDP 最为适用。这里重点介绍 SLURM 特有的启动模式。

训练脚本的结构很直观（完整版本见 `code/train_ddp.py`）：

<!-- PDF page 415 -->

```python
import os
import torch
import torch.distributed as dist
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
```

SLURM 批处理脚本设置环境，并通过 `torchrun` 启动训练（完整版本见 `code/train_ddp.sh`）：

```bash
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
```

<!-- PDF page 416 -->

也可以使用 SLURM 内置的 MPI 支持，而不使用 `torchrun`：

```bash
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
```

这种方式要求 Python 代码使用 `init_method='env://'`，它会从环境变量读取 `RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT`。

### FSDP 与 SLURM {#sec:slurm-fsdp-example}

正如第 4 章所述，FSDP 将模型参数、梯度和优化器状态分片存放在多个 GPU 上，显著降低大模型对单个 GPU 显存的需求。其 SLURM 启动模式与 DDP 完全相同：以相同方式使用 `torchrun`。区别在 Python 代码中：使用 `FullyShardedDataParallel` 包装模型，而不是 `DistributedDataParallel`。下面的示例使用 FSDP1 的 `CPUOffload` 辅助类；在 PyTorch 2.4+ 中使用 FSDP2 时，改用 `fully_shard()` 和 `CPUOffloadPolicy`。与第 4 章一样，只需更改 Python 包装方式，无须更改 SLURM 脚本。

训练脚本结构如下（完整版本见 `code/train_fsdp.py`）：

<!-- PDF page 417 -->

```python
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    model = MyLargeModel()
    model = FSDP(
        model,
        auto_wrap_policy=size_based_auto_wrap_policy,
        cpu_offload=CPUOffload(offload_params=True),
    )
    # Training loop...

if __name__ == '__main__':
    main()
```

SLURM 批处理脚本如下（完整版本见 `code/train_fsdp.sh`）：

```bash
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
```

### DeepSpeed 与 SLURM

正如第 5 章所述，DeepSpeed 的 ZeRO 优化器提供三个阶段的显存优化：ZeRO-1 对优化器状态进行分片，ZeRO-2 在此基础上增加梯度分片，ZeRO-3 进一步对模型参数本身进行分片。ZeRO-3 在概念上与 FSDP 相似，两者都将参数分片存放在多个 GPU 上；不过，DeepSpeed 还提供 CPU 和 NVMe 卸载等额外功能，可进一步突破显存限制。这里的示例使用 ZeRO-3 配合 CPU 卸载；如果不需要完整的参数分片，只需将配置文件中的 `"stage": 3` 改为 1 或 2，即可轻松切换到 ZeRO-1 或 ZeRO-2。

<!-- PDF page 418 -->

DDP 和 FSDP 需要显式调用 `dist.init_process_group()`，并使用 `torchrun` 作为启动器；DeepSpeed 则采取不同的方式。它通过 `deepspeed.init_distributed()` 在内部处理分布式初始化，直接读取 SLURM 环境变量，无须单独的启动器。这种设计简化了使用体验：只需设置适当的环境变量并运行 `python train.py`，DeepSpeed 就会自动确定分布式拓扑。

训练脚本的结构体现了这种简洁性（完整版本见 `code/deepspeed/train.py`）：

```python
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
```

请注意，脚本没有导入 `torch.distributed`，也没有调用 `init_process_group()`；DeepSpeed 在内部处理了这一切。调用 `deepspeed.initialize()` 会返回一个 `model_engine`，它使用 ZeRO 优化包装模型；你使用的是 `model_engine.backward()` 和 `model_engine.step()`，而非标准 PyTorch 优化器方法。

<!-- PDF page 419 -->

配置文件控制 ZeRO 的行为（`code/deepspeed/ds_zero3_offload.json`）：

```json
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
```

`stage: 3` 设置启用完整的参数分片；当模型超过 GPU 显存总容量时，`offload_param` 和 `offload_optimizer` 部分用于配置 CPU 卸载。`pin_memory: true` 选项使用固定（页锁定）的 CPU 内存，加快 CPU 与 GPU 之间的数据传输。应将这份 JSON 视为面向生产规模的模板：先用 ZeRO 阶段 1 或 2 验证 NCCL 与 SLURM 的连接配置，待作业正常运行后，再启用阶段 3 和 CPU 卸载。

SLURM 批处理脚本比 DDP 需要更多设置，因为必须手动导出 DeepSpeed 所需的环境变量（`code/deepspeed/run.slurm`）：

<!-- PDF page 420 -->

```bash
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
```

脚本在作业层面设置 `MASTER_ADDR`、`MASTER_PORT` 和 `WORLD_SIZE`。应使用 `scontrol` 获取主节点主机名，不要使用 `127.0.0.1`，否则每个节点都会形成各自的单节点进程组，梯度永远不会在节点之间同步。在本章前面介绍的虚拟双节点配置中，这种故障可能被掩盖，因为两个 `slurmd` 守护进程共享同一台物理主机。随后，`srun` 在每个节点上启动一个 bash 子 shell；在其中，从 SLURM 的任务环境导出各进程自己的变量（`CUDA_VISIBLE_DEVICES`、`LOCAL_RANK`、`RANK`）。`--label` 标志会在每行输出前加上任务 ID，有助于调试多节点问题。

在 SLURM 集群上运行 DeepSpeed 时，还需注意几个实际问题。DeepSpeed 需要 `LOCAL_RANK` 环境变量，必须显式从 `SLURM_LOCALID` 导出；而 `torchrun` 会自动设置这个变量。如果按照前文所述使用虚拟节点进行测试，记得正确映射节点名称与 GPU 索引，例如 `node6` 应使用 GPU 6。IPv6 可能在某些集群上引起连接问题；设置 `NCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME` 以排除有问题的接口（如 `^docker,lo`），通常可以解决这类问题。最后，记得将脚本中的 conda 路径和环境名称替换为你自己的配置。

### Megatron-LM 与 SLURM

正如第 5 章介绍的，Megatron-LM 是 NVIDIA 提供的生产级框架，将张量并行、流水线并行、序列/上下文并行以及数据并行结合在一起，这些方式都可以在同一次训练运行中组合使用。训练最大的语言模型时，任何单一并行策略都不足以满足需求，因此这种多维并行至关重要。

<!-- PDF page 421 -->

深入 SLURM 脚本之前，有一项重要的安装注意事项（第 5 章也介绍过）。与 PyTorch 内置的 DDP 和 FSDP 不同，Megatron-LM 需要从源码安装，才能获得完整的训练基础设施。PyPI 上的 `megatron-core` 包仅包含 `megatron.core`（模型构建模块），而 `pretrain_gpt.py` 等训练脚本需要 `megatron.training`，后者只有从 GitHub 仓库安装时才能获得：

```bash
conda activate research  # Replace with your environment name
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
pip install --no-build-isolation '.[mlm,dev]'
```

还需要将训练脚本（`pretrain_gpt.py`、`gpt_builders.py`、`model_provider.py`）复制到工作目录，因为安装包时不会安装这些脚本。

完成这些准备后，我们来看 SLURM 批处理脚本（`code/megatron/run.slurm`）：

<!-- PDF page 422 -->

```bash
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
export MASTER_PORT=${MASTER_PORT:-6000}
export WORLD_SIZE=$SLURM_NTASKS
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=^docker,lo
export NCCL_IB_DISABLE=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# 模型和训练配置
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
            --hidden-size $HIDDEN_SIZE --num-attention-heads $NUM_ATTENTION_HEADS \\
            --tensor-model-parallel-size $TP_SIZE --pipeline-model-parallel-size $PP_SIZE \\
            --micro-batch-size $MICRO_BATCH_SIZE --global-batch-size $GLOBAL_BATCH_SIZE \\
            --bf16 --mock-data --tokenizer-type NullTokenizer --vocab-size 128256
    "
```

该脚本的结构遵循与 DeepSpeed 相同的模式：先设置作业级环境变量，再使用 `srun` 启动一个 bash 子 shell，由其设置每个进程的变量并调用 `torchrun`。模型配置变量（`NUM_LAYERS`、`HIDDEN_SIZE` 等）定义了一个拥有 8B 参数的 GPT 模型，而并行配置变量（`TP_SIZE`、`PP_SIZE`、`CP_SIZE`）则控制模型如何分布到各个设备上——应根据硬件和模型规模调整这些变量。

<!-- PDF page 423 -->

示例使用模拟数据（`--mock-data`）进行演示；实际训练时，需要提供真实的数据路径和合适的分词器。提交之前，记得将脚本中的 conda 路径和环境名称替换为你自己的配置：

```bash
cd code/megatron
sbatch run.slurm
```

使用 Megatron-LM 训练时，你会注意到检查点文件可能相当大。对于一个 8B 参数的模型，检查点目录可能如下所示：

```text
code/megatron/checkpoints/gpt_8b/iter_0000010/
27G     __0_0.distcp
27G     __0_1.distcp
27G     __1_0.distcp
27G     __1_1.distcp
24K     common.pt
4.0K    metadata.json
```

为什么会这么大？计算很直接：以 bf16 存储的模型参数占用 8.03B × 2 字节 = 16.06 GB，而以 fp32 存储的 Adam 优化器状态需要 8.03B × 8 字节 = 64.24 GB（动量和方差各占 4 字节）。理论上，这就已经约有 80 GB；实际大小约为 108 GB，还包含分布式优化器分片、文件格式元数据，以及为实现高效并行 I/O 而使用的对齐填充等额外开销。每个 rank 都保存自己的分片（`__0_0.distcp`、`__0_1.distcp` 等），以便在整个集群上并行执行保存和加载操作。管理检查点存储时，可以考虑使用 `--save-interval` 控制检查点的保存频率，实施检查点轮换以仅保留近期检查点，并使用能够承受相应 I/O 负载的分布式文件系统。

另一个实际问题是检查点格式转换。Megatron-LM 以分布式格式（`.distcp` 文件）保存检查点，加载时需要使用 Megatron-LM。如果希望通过 vLLM 或 SGLang 等其他框架使用训练后的模型进行推理，或者只是希望使用原生 PyTorch 加载模型，就需要转换检查点。提供的转换脚本（`code/megatron/convert_megatron_checkpoint.py`）可以完成这项工作：

<!-- PDF page 424 -->

```bash
python code/megatron/convert_megatron_checkpoint.py \
    --checkpoint-dir code/megatron/checkpoints/gpt_8b/iter_0000010 \
    --output-dir exported_checkpoint \
    --format pytorch \
    --num-layers 32 --hidden-size 4096 --num-attention-heads 32 \
    --vocab-size 128256 --max-position-embeddings 2048 \
    --use-mcore-models --bf16
```

导出的检查点完全独立，加载时不需要 Megatron-LM：

```python
import torch
checkpoint = torch.load('exported_checkpoint/model.pt', map_location='cpu')
print(checkpoint['model_config'])
state_dict = checkpoint['model_state_dict']
```

转换后的检查点只包含模型权重（不包含优化器状态），因此体积显著缩小，并且兼容任何基于 PyTorch 的推理框架。如果要在生产环境中转换为 HuggingFace 格式，并正确处理层名称映射与张量形状变换，可以考虑使用 [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)。

## 用于训练的 SLURM 高级功能

除了基本的作业提交之外，SLURM 还提供了若干高级功能，它们对于正式的训练工作流极为有用。本节介绍其中对 AI 从业者最有帮助的功能。

### 用于超参数调优的作业数组

当你需要使用不同的超参数运行同一个训练脚本时——这是超参数搜索中的常见场景——逐个提交作业很快就会变得繁琐。SLURM 的作业数组允许你提交一个脚本，由它产生多个独立作业，每个作业都有唯一的任务 ID，可用于选择不同的配置。

`#SBATCH --array=0-9` 指令告诉 SLURM 创建 10 个作业（索引为 0 到 9）。每个作业通过 `SLURM_ARRAY_TASK_ID` 环境变量接收自己的索引，你可以用这个索引计算超参数。可运行的版本位于 `code/train_array.sh`：

<!-- PDF page 425 -->

```bash
#!/bin/bash
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
# 每个数组任务使用不同的超参数
LRS=(0.001 0.0001 0.00001 0.000001)
LR=${LRS[$((SLURM_ARRAY_TASK_ID % 4))]}
BATCH_SIZE=$((32 * (SLURM_ARRAY_TASK_ID / 4 + 1)))
python code/train.py --lr $LR --batch_size $BATCH_SIZE
```

本例对 4 个学习率和 3 个批次大小进行网格搜索（不过 12 种组合中只运行了 10 种）。使用 `sbatch code/train_array.sh` 提交，SLURM 就会调度全部 10 个作业：资源可用时，它们可能并行运行；资源不足时，则会排队等待。

### 使用 salloc 运行交互式作业

虽然 `sbatch` 非常适合正式训练任务，但调试分布式代码往往需要交互式访问。`salloc` 命令会分配资源，并提供一个 shell，让你可以直接运行命令：

```bash
# 分配 2 个节点，每个节点 1 块 GPU，时限为 1 小时
salloc -N 2 --gres=gpu:1 --time=1:00:00
# 分配完成后，交互式运行命令
srun hostname
srun nvidia-smi
srun python code/train.py
# 完成后释放资源
exit
```

这种工作流对于调试极为有用：你可以运行训练脚本，看到失败后修复代码，然后立即重试，无须再次排队等待。只需记住，分配的资源有时间限制，而且空闲时间仍然会计入你的配额。

### 作业依赖关系

实际的训练流水线通常包含多个阶段：数据预处理、训练、评估和检查点转换。你可以通过依赖关系将作业串联起来，而无须手动监控每个作业，再提交下一个作业：

```bash
# 提交第一个作业并获取其 ID
JOB1=$(sbatch --parsable train_stage1.sh)
# 提交第二个作业，仅在第一个作业成功后启动
sbatch --dependency=afterok:$JOB1 train_stage2.sh
```

`--dependency=afterok:$JOB1` 标志告诉 SLURM 暂缓第二个作业，直到第一个作业成功完成。其他依赖类型包括 `afterany`（无论退出

<!-- PDF page 426 -->

状态如何都运行）、`afternotok`（仅在第一个作业失败时运行），以及 `singleton`（同一时间只运行一个使用该名称的作业）。

### 检查点保存与作业恢复

长时间训练不可避免地会遇到中断，例如达到时间限制、节点故障，或被更高优先级的作业抢占。可靠的检查点机制至关重要，而 SLURM 提供了一种能够妥善处理时间限制的机制。

`--signal=SIGUSR1@90` 指令告诉 SLURM，在时限到期前 90 秒向作业发送 `SIGUSR1` 信号。脚本可以捕获这一信号，并触发检查点保存。这与 `SIGTERM` 不同，后者由 SLURM 在立即取消或抢占作业时（`scancel`、节点 drain）发送——生产环境的检查点代码应处理这两种信号。完整示例位于 `code/train_distributed.sh`：

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --signal=SIGUSR1@90  # 在时限到期前 90 秒发送信号
# 处理检查点信号
trap 'echo "Checkpointing..."; python code/checkpoint.py' SIGUSR1
python code/train.py --resume --checkpoint_dir=/path/to/checkpoints
```

信号到达时，trap 处理程序会运行检查点脚本，让训练进程有时间在 SLURM 终止作业之前保存状态。结合训练脚本中的 `--resume` 标志，就可以在多次作业提交之间无缝继续训练。

## 监控与调试

当训练作业跨多个节点运行数小时甚至数天时，有效的监控就变得必不可少。你需要知道作业是否确实正在运行、资源使用情况如何，以及出现问题时应从哪里查起。

<!-- PDF page 427 -->

### 作业监控

最基本的监控从 `squeue` 开始，它会显示队列中作业的状态。配合 `watch` 使用，就能得到一个实时监控面板：

```bash
# 监视作业队列，每秒刷新一次
watch -n 1 squeue -u $USER
# 获取特定作业的详细信息
scontrol show job <job_id>
# 监视特定作业的状态变化
watch -n 1 scontrol show job <job_id>
```

`scontrol show job` 的输出包含已分配节点、开始时间、时间限制和当前状态等有用信息。对于正在运行的作业，可以检查全部已分配节点上的 GPU 利用率：

```bash
# 检查分配给你的所有节点上的 GPU 使用情况
srun -N 2 nvidia-smi
# 对于正在运行的批处理作业，连接到其作业步，而不使用 SSH
srun --jobid=<job_id> nvidia-smi
```

要实时监控作业输出，可对输出文件使用 `tail -f`。默认情况下，SLURM 将输出写入提交目录中的 `slurm-<job_id>.out`：

```bash
tail -f slurm-<job_id>.out
```

对于长时间运行的作业，`sacct` 命令可以提供历史信息，包括资源使用情况：

```bash
# 显示已完成作业及其资源使用情况
sacct -j <job_id> --format=JobID,JobName,Elapsed,MaxRSS,MaxVMSize,State
# 显示你最近的所有作业
sacct -u $USER --starttime=2024-01-01
```

<!-- PDF page 428 -->

### 日志与输出

SLURM 会捕获作业的 stdout 和 stderr，并将其写入文件。可以使用特殊格式代码自定义文件名：

```bash
#SBATCH --output=train_%j.out    # %j = 作业 ID
#SBATCH --error=train_%j.err     # stderr 使用单独的文件
#SBATCH --output=train_%j_%N.out # %N = 节点名称（适用于多节点场景）
```

分布式训练的一个难点在于，默认情况下所有 rank 都会写入同一个输出文件，使输出相互交错、难以阅读。有几种策略可以处理这个问题。

最简单的办法是在使用 `srun` 时加上 `--label` 标志，在每一行前面添加任务 ID：

```bash
srun --label python train.py
```

要获得更精细的控制，可以在 Python 代码中实现按 rank 区分的日志记录：

```python
import logging
import torch.distributed as dist

def setup_logging():
    rank = dist.get_rank() if dist.is_initialized() else 0
    # 每个 rank 将日志写入自己的文件
    logging.basicConfig(
        filename=f'train_rank_{rank}.log',
        level=logging.INFO,
        format=f'[Rank {rank}] %(asctime)s - %(levelname)s - %(message)s'
    )
    # 可选：仅让 rank 0 向控制台输出日志
    if rank == 0:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        logging.getLogger().addHandler(console)
```

这样每个 rank 都有独立的日志文件，调试特定 rank 的问题会容易得多。

<!-- PDF page 429 -->

### 分布式训练的性能剖析

当训练速度慢于预期时，性能剖析有助于确定时间都花在了哪里。PyTorch 内置的 profiler 可以与 SLURM 作业无缝集成，只需注意多个 rank 会同时运行。

基本方法是使用 profiler 上下文管理器包裹几个训练步骤：

```python
from torch.profiler import profile, record_function, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
    with_stack=True,
) as prof:
    # 对几个训练步骤进行性能剖析
    for step in range(5):
        with record_function("forward"):
            output = model(input)
        with record_function("backward"):
            loss.backward()
        with record_function("optimizer"):
            optimizer.step()
# 保存跟踪记录（仅在 rank 0 上执行，以避免文件冲突）
if dist.get_rank() == 0:
    prof.export_chrome_trace("trace.json")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

`record_function` 上下文管理器会在跟踪记录中添加命名区域，便于识别训练的哪个阶段构成瓶颈。`with_stack=True` 选项会捕获 Python 调用栈，有助于将性能问题追溯到具体的代码行。

导出的跟踪文件可以在 Chrome 的 `chrome://tracing` 或 TensorBoard 中查看。对于分布式训练，应特别关注跟踪记录中的通信操作。如果发现 `ncclAllReduce` 或类似的集合通信操作占据了性能剖析结果的大部分时间，就很可能存在通信瓶颈。常见的解决办法包括增大批次大小，以提高计算与通信的比例；使用梯度累积，减少同步频率；或者在框架支持的情况下，启用通信与计算重叠。

<!-- PDF page 430 -->

当 profiler 无法提供足够的通信问题信息时，可以使用 NCCL 自身提供的调试输出。将以下环境变量添加到 SLURM 脚本中：

```bash
export NCCL_DEBUG=INFO        # 详细的 NCCL 日志
export NCCL_DEBUG_SUBSYS=ALL  # 所有子系统
export TORCH_DISTRIBUTED_DEBUG=DETAIL  # PyTorch 分布式调试
```

它们会生成详细输出，准确显示 NCCL 正在做什么，包括连接建立、环形拓扑、带宽测量以及任何错误。调试卡住或意外变慢的问题时，这种详细信息极为有用，但输出量很大，不适合在正式运行中使用。调查具体问题时，应有选择地启用这些标志。

## 最佳实践

通过前面的示例，可以总结出几种值得特别强调的做法。

### 资源分配

一个常见错误是依赖集群的默认资源分配设置。不同集群有不同的默认值，在实验室集群上能正常工作的配置，到了共享 HPC 系统上可能会悄无声息地失败。始终在批处理脚本中显式指定资源：`--nodes`、`--gres`、`--cpus-per-task`、`--mem` 和 `--time`。这样可以提高脚本的可移植性，也能让脚本本身清楚地说明其资源需求。

当你需要确保独占节点时——大规模训练中经常需要这样做，以避免其他作业的干扰——请使用 `--exclusive` 标志。即使没有使用节点的全部资源，这也能确保其他作业不会共享分配给你的节点。

内存分配尤其值得关注。GPU 显存不足的错误很明显，但 CPU 内存耗尽可能导致静默失败或莫名其妙的崩溃。使用 `--mem`（按节点）或 `--mem-per-cpu` 申请足够的内存，并记住数据加载工作进程也会消耗 CPU 内存。

### 检查点策略

对于长时间训练，检查点策略可能决定了你是损失数天的工作成果，还是在中断后无缝恢复。应按固定的训练步数间隔保存检查点，而不是只在 epoch 结束时保存——如果一个 epoch 很长，那么基于 epoch 的策略意味着发生故障时会丢失大量进度。

<!-- PDF page 431 -->

使用 FSDP 时，可以利用 `torch.distributed.checkpoint` 高效地进行分布式保存，无须将完整模型汇集到单个 rank。对于 DeepSpeed 和 Megatron-LM，应使用它们内置的检查点机制，这些机制能够正确处理分片状态。

最重要的是，在开始长时间运行之前，一定要测试恢复逻辑。提交一个短作业，让它保存检查点，再取消作业，并验证恢复后是否保持相同的训练动态。在损失一周的训练成果之后才发现检查点加载存在 bug，会令人痛苦。

### 处理故障

在大规模运行时，故障不可避免。节点会崩溃，网络连接会中断，作业会被抢占。设计训练流水线时，应把这些情况考虑在内。

实现健康检查，检测卡住的进程——一种常见的故障模式是某个 rank 崩溃，而其他 rank 一直在集合通信操作处等待。PyTorch 的 `init_process_group` 接受 `timeout` 参数；应将其设置为合理的值（例如 30 分钟），使卡住的作业最终以失败结束，而不是无限期地消耗资源。

确保数据加载能够稳健地应对暂时性的文件系统问题。共享文件系统在重负载下偶尔会返回错误；为数据加载加入采用指数退避的重试逻辑，可以避免这些暂时性问题导致作业终止。

最后，可以考虑为可抢占队列实现自动重新提交作业。许多集群提供优先级较低的队列，等待时间较短，但有可能被抢占。使用包装脚本检测抢占并重新提交作业（通过 `--dependency=singleton` 防止重复），可以显著提高你在繁忙集群上的有效吞吐量。

## 常见问题排查

即使经过仔细配置，仍然可能出现问题。本节介绍最常见的问题及其诊断方法。

### 节点不可用

有时，作业以 PD（pending，等待中）状态停留在队列中的时间会超出预期。第一步是检查所申请的节点是否确实可用：

```bash
sinfo -N -l
```

这会显示每个节点的状态。常见状态包括 `idle`（可用）、`alloc`（使用中）、`down`（不可用）和 `drain`（由管理员禁用）。如果节点处于 down 或 drain 状态，就需要等待其恢复，或调整作业以使用其他节点。

<!-- PDF page 432 -->

如果你运行的是本地测试集群（如虚拟节点设置一节所述），可能需要在重启后手动恢复节点：

```bash
scontrol update NodeName=node[6-7] State=RESUME
```

### GPU 分配问题

当作业因 GPU 相关错误而失败时，首先确认 SLURM 能否正确识别 GPU：

```bash
scontrol show nodes | grep Gres
```

这会显示为每个节点配置的通用资源（包括 GPU）。如果未显示 GPU，请检查 SLURM 配置目录中的 `gres.conf` 文件。你也可以直接测试 GPU 分配：

```bash
srun -N 1 --gres=gpu:1 nvidia-smi -L
```

如果此命令失败，问题很可能出在 SLURM 的 GPU 配置上，而不是训练脚本中。

### 通信错误

分布式训练失败通常表现为 NCCL 错误或集合通信操作超时。首先验证节点之间的基本网络连通性：

```bash
srun -N 2 bash -c 'echo "$(hostname): $(ping -c 1 node6 | grep time=)"'
```

如果节点之间无法相互访问，请检查防火墙规则和网络配置。对于 NCCL 特有的问题，可使用 `NCCL_DEBUG=INFO` 启用详细日志，以查看通信究竟在何处失败。常见原因包括网络接口选择不正确（通过 `NCCL_SOCKET_IFNAME` 修正）、InfiniBand 配置问题（尝试设置 `NCCL_IB_DISABLE=1` 以回退到以太网），以及端口冲突（如果默认端口已被占用，则修改 `MASTER_PORT`）。

### 作业挂起

最令人沮丧的问题可能是作业启动后却无限期挂起。这通常发生在某个 rank 崩溃或卡住，而其他 rank 在集合通信操作处等待的时候。

首先，检查作业的输出文件，并使用 `squeue -j <job_id>` 查看作业状态，以确认所有进程是否确实在运行。如果作业显示为运行中却没有任何输出，可以尝试通过 SSH 登录到已分配的节点，使用 `ps aux | grep python` 检查进程状态。

挂起的常见原因包括 world size 不匹配（某个 rank 认为进程数多于实际启动的数量）、数据加载问题（某个 rank 无法访问其他 rank 能够访问的文件），

<!-- PDF page 433 -->

以及自定义代码中不正确的同步引发的死锁。设置 `TORCH_DISTRIBUTED_DEBUG=DETAIL`，并为 `init_process_group` 设置合理的超时时间，有助于诊断这些问题——至少作业会在失败时给出错误消息，而不是永远挂起。

## 代码摘要

- `sbatch`：用于提交批处理作业的 SLURM 命令。
- `srun`：用于运行交互式作业的 SLURM 命令。
- `squeue`：用于查看作业队列的 SLURM 命令。
- `scancel`：用于取消作业的 SLURM 命令。
- `sinfo`：用于查看集群信息的 SLURM 命令。
- `sacct`：用于查看作业记账信息的 SLURM 命令。
- `scontrol`：用于集群控制和配置的 SLURM 命令。
- `torchrun`：与 SLURM 兼容的 PyTorch 启动器。
- `SLURM_PROCID`：表示进程 ID 的 SLURM 环境变量。
- `SLURM_NTASKS`：表示任务数量的 SLURM 环境变量。

## 实用链接

### SLURM 文档和工具

- [SLURM 工作负载管理器文档](https://slurm.schedmd.com/)
- [SLURM GitHub 仓库](https://github.com/SchedMD/slurm)
- [单节点 SLURM 集群 Docker](https://github.com/minyang-chen/single-node-slurm-cluster-docker)
- [DeepOps（GPU 集群部署）](https://github.com/NVIDIA/deepops)

### PyTorch 分布式训练

- [PyTorch 分布式概述](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [PyTorch FSDP 教程](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [PyTorch 分布式检查点](https://pytorch.org/docs/stable/distributed.checkpoint.html)

<!-- PDF page 434 -->

### DeepSpeed 和 Megatron-LM

- [DeepSpeed 文档](https://www.deepspeed.ai/)
- [DeepSpeed GitHub](https://github.com/microsoft/DeepSpeed)
- [Megatron-LM GitHub](https://github.com/NVIDIA/Megatron-LM)
- [Megatron-Bridge（检查点转换）](https://github.com/NVIDIA-NeMo/Megatron-Bridge)

### 教程和指南

- [使用 SLURM 优化语言模型训练（Medium，2024）](https://medium.com/@viktorciroski/optimizing-language-model-training-a-practical-guide-to-slurm-a6621d3c1bf2)
- [在 GCP 上部署使用 SLURM 的自动伸缩 HPC 集群](https://codelabs.developers.google.com/codelabs/hpc-slurm-on-gcp)

### 研究

- [ZenFlow：通过异步更新实现无停顿的卸载训练（2025）](https://arxiv.org/abs/2505.12242)
- [Domino：通过通用张量切片与重叠消除 LLM 训练中的通信（2024）](https://arxiv.org/abs/2409.15241)

## 参考资料

1. PBS Professional 目前由 Altair 维护。商业版本请参见 [PBS Professional](https://www.altair.com/pbs-professional/)，开源 OpenPBS 请参见 [OpenPBS GitHub 仓库](https://github.com/openpbs/openpbs)。
2. IBM Spectrum LSF 广泛应用于金融服务和生命科学领域。参见 [IBM HPC 工作负载管理](https://www.ibm.com/products/hpc-workload-management)。
3. HTCondor 由威斯康星大学麦迪逊分校的高吞吐计算中心开发。官方网站请参见 [HTCondor](https://htcondor.org/)，得克萨斯大学奥斯汀分校的部署示例请参见 [Condor 文档](https://www.cs.utexas.edu/facilities/documentation/condor)。
4. 可以利用 [Volcano](https://volcano.sh/) 等项目，或结合 GPU 调度插件的 Kubernetes Job API，扩展 Kubernetes 以支持 HPC 工作负载。
5. SLURM 由 SchedMD 维护。官方文档和下载资源位于 [SLURM 官网](https://slurm.schedmd.com/)。

<!-- PDF page 435 -->

## 练习

### 编写基本的 SLURM 作业脚本

创建一个用于分布式 PyTorch 训练的 SLURM 作业脚本，并合理分配资源。

要求：

- 申请 2 个节点，每个节点配备 4 块 GPU。
- 设置合适的时间限制和内存。
- 配置分布式训练的环境变量。
- 处理 NCCL 初始化。
- 添加日志记录和错误处理。

测试你的实现：

```bash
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

# 在此编写你的实现：
# 1. 加载模块（CUDA、Python 等）
# 2. 设置 MASTER_ADDR 和 MASTER_PORT
# 3. 设置 NCCL 环境变量
# 4. 使用 srun 启动分布式训练

# 验证你的脚本：
# sbatch train.slurm
# squeue -u $USER
# cat logs/<job_id>.out
```

### 使用 SLURM 实现自动检查点保存

创建一个训练脚本，妥善处理 SLURM 抢占和时间限制。

<!-- PDF page 436 -->

要求：

- 检测 SLURM 检查点信号：由 `#SBATCH --signal=SIGUSR1@90` 发出的 `SIGUSR1`（到达时间限制前的宽限期），以及由 `scancel` 或抢占发出的 `SIGTERM`。
- 在作业结束前保存检查点。
- 实现作业自动重新提交。
- 从最新检查点恢复。
- 跟踪多次重启累计的总训练时间。

测试你的实现：

<!-- PDF page 437 -->

```python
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

        # 注册信号处理函数
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGUSR1, self._handle_signal)

    def _handle_signal(self, signum, frame):
        """处理 SLURM 检查点或取消信号。"""
        print(f"Received signal {signum}, saving checkpoint...")
        self.should_stop = True

    def save(self):
        """保存检查点（仅 rank 0）。"""
        pass

    def load(self) -> bool:
        """加载最新检查点。加载成功时返回 True。"""
        pass
    def should_checkpoint(self) -> bool:
        """检查是否应该保存并退出。"""
        return self.should_stop

# 在训练循环中使用
checkpointer = SLURMCheckpointer("./checkpoints", model, optimizer)
checkpointer.load()  # 如果存在检查点，则恢复

for step in range(checkpointer.step, max_steps):
    # 训练步骤
    loss = train_step(model, batch)

    if checkpointer.should_checkpoint():
        checkpointer.save()
        # 重新提交作业
        if int(os.environ.get("SLURM_PROCID", 0)) == 0:
            os.system("sbatch train.slurm")
        break
```

### 配置多节点 NCCL 通信

编写一个诊断脚本，验证 SLURM 节点之间的 NCCL 通信。

要求：

- 验证所有节点都能通信。
- 测量节点间带宽。
- 测试不同的 NCCL 算法（Ring、Tree）。
- 识别通信瓶颈。
- 生成诊断报告。

测试你的实现：

<!-- PDF page 438 -->

<!-- PDF page 439 -->

```python
import torch
import torch.distributed as dist
import os
import time

def diagnose_nccl():
    """诊断 SLURM 环境中的 NCCL 通信。"""
    # 初始化分布式环境
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    # 获取节点信息
    node_name = os.environ.get("SLURMD_NODENAME", "unknown")
    print(f"Rank {rank}/{world_size} on {node_name}, GPU {local_rank}")

    # 测试 AllReduce 带宽
    sizes_mb = [1, 10, 100, 500]
    results = []

    for size_mb in sizes_mb:
        tensor = torch.randn(int(size_mb * 1e6 / 4)).cuda()

        # 预热
        for _ in range(3):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()

        # 基准测试
        start = time.time()
        for _ in range(10):
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        bandwidth = (size_mb * 2 * 10) / elapsed  # Ring AllReduce 搬运的数据量约为 2 倍；NCCL 可能选择 Tree 或其他算法
        results.append((size_mb, bandwidth))

        if rank == 0:
            print(f"Size: {size_mb:4d} MB, Bandwidth: {bandwidth:.1f} GB/s")

    # 测试点对点通信（rank 0 与所有其他 rank）
    if rank == 0:
        print("\nPoint-to-point latency:")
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
```

> 译注（原书单位问题）：上例的 `size_mb` 以 MB 为单位，`elapsed` 以秒为单位，因此 `bandwidth` 的计算结果单位是 MB/s；原书输出字符串却标为 GB/s。这里保留原式和原输出，未静默改写。

### 实现用于超参数搜索的作业数组

创建一个 SLURM 作业数组，以并行执行超参数搜索。

要求：

- 定义超参数网格。
- 将数组任务 ID 映射到超参数。
- 运行独立的训练作业。
- 收集并比较结果。
- 找出最佳超参数。

测试你的实现：

<!-- PDF page 440 -->

```bash
#!/bin/bash
#SBATCH --job-name=hp-search
#SBATCH --array=0-11
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/hp_%A_%a.out

# 超参数网格
LEARNING_RATES=(1e-4 3e-4 1e-3 3e-3)
BATCH_SIZES=(16 32 64)

# 计算索引
NUM_LR=${#LEARNING_RATES[@]}
LR_IDX=$((SLURM_ARRAY_TASK_ID % NUM_LR))
BS_IDX=$((SLURM_ARRAY_TASK_ID / NUM_LR))

LR=${LEARNING_RATES[$LR_IDX]}
BS=${BATCH_SIZES[$BS_IDX]}

echo "Task $SLURM_ARRAY_TASK_ID: LR=$LR, BS=$BS"

python train.py --lr $LR --batch-size $BS --output-dir results/hp_$SLURM_ARRAY_TASK_ID
```

<!-- PDF page 441 -->

```python
# collect_results.py
import os
import json
import glob

def collect_hp_results(results_dir: str):
    """收集并比较超参数搜索结果。"""
    results = []

    for result_file in glob.glob(f"{results_dir}/hp_*/metrics.json"):
        with open(result_file) as f:
            metrics = json.load(f)
        results.append(metrics)

    # 按验证损失排序
    results.sort(key=lambda x: x["val_loss"])

    print("Top 5 configurations:")
    for i, r in enumerate(results[:5]):
        print(f"{i+1}. LR={r['lr']}, BS={r['batch_size']}, "
              f"Val Loss={r['val_loss']:.4f}")
    return results[0]  # 最佳配置

best = collect_hp_results("results")
print(f"\nBest: LR={best['lr']}, BS={best['batch_size']}")
```

### 监控 SLURM 作业并进行性能剖析

创建用于跟踪 SLURM 上分布式训练作业的监控工具。

要求：

- 监控各节点的 GPU 利用率。
- 跟踪训练进度（损失、吞吐量）。
- 检测慢进程和通信问题。
- 生成实时仪表盘。
- 在出现异常时告警。

测试你的实现：

<!-- PDF page 442 -->

<!-- PDF page 443 -->

```python
import subprocess
import time
import json
from datetime import datetime

class SLURMJobMonitor:
    def __init__(self, job_id: int):
        self.job_id = job_id
        self.metrics_history = []

    def get_node_list(self) -> list[str]:
        """获取该作业的节点列表。"""
        result = subprocess.run(
            ["squeue", "-j", str(self.job_id), "-o", "%N", "-h"],
            capture_output=True, text=True
        )
        return self._expand_nodelist(result.stdout.strip())

    def get_gpu_utilization(self, node: str) -> dict:
        """通过 srun 获取节点的 GPU 利用率（无需 SSH 访问权限）。"""
        result = subprocess.run(
            ["srun", "-w", node, "nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True
        )

        # 解析输出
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
        """收集所有节点的指标。"""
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
        """检测潜在问题。"""
        anomalies = []
        if not self.metrics_history:
            return anomalies

        latest = self.metrics_history[-1]
        for node, gpus in latest["nodes"].items():
            for i, gpu in enumerate(gpus):
                if gpu["utilization"] < 50:
                    anomalies.append(f"{node} GPU {i}: Low utilization ({gpu['utilization']:.0f}%)")
                if gpu["memory_used_gb"] / gpu["memory_total_gb"] > 0.95:
                    anomalies.append(f"{node} GPU {i}: High memory usage")

        return anomalies

# 使用示例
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
```

> 译注（原书练习骨架）：`SLURMJobMonitor` 调用了 `_expand_nodelist()`，但原书未给出该辅助方法；`get_gpu_utilization()` 标注返回 `dict`，实际返回的是 GPU 列表。这里按原书保留，读者完成练习时需补充实现并核对返回类型。

### 预期学习成果

完成这些练习后，你应该能够：

- 为分布式训练编写有效的 SLURM 作业脚本。
- 处理作业抢占，并实现自动检查点保存。
- 诊断并优化 NCCL 通信。
- 使用 SLURM 作业数组执行超参数搜索。
- 监控分布式训练作业并进行性能剖析。
- 排查 SLURM 环境中的常见问题。

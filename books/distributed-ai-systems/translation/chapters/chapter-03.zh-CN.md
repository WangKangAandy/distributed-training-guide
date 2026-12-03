<!-- PDF page 148 -->

# 第 3 章 使用 PyTorch DDP 进行分布式训练

使用 DistributedDataParallel 将训练扩展到多张 GPU。

> 寻找终极算法，就是寻找规模。
>
> ——Richard Sutton

## DDP 的内部工作机制

在第 2 章中，我们探讨了使分布式训练成为可能的硬件基础和并行策略。现在转向具体实现：DistributedDataParallel（DDP），即 PyTorch 进行数据并行分布式训练的标准方式。DDP 使你能够真正把训练扩展到多张 GPU，无论这些 GPU 位于同一台机器，还是分布在整个集群中。

核心思想很简洁：在每张 GPU 上复制模型，将数据划分到各 GPU，并在每次反向传播之后同步梯度。每张 GPU 处理不同的数据 batch，独立计算梯度，然后所有 GPU 一起对梯度求平均。这样既能利用并行计算，也能确保各模型副本保持同步。

<!-- PDF page 149 -->

![图 3.1：DDP 工作流](../assets/original/page-149-image-01.png)

**图 3.1：DDP 工作流。** 图中 Dataloader 为数据加载器，Model 为模型，Forward/Backward pass 为前向／反向传播，Synchronize gradients 为同步梯度，Update Model 为更新模型。数据分别进入 GPU0–GPU3，再经梯度同步更新各模型副本。

图 3.1 展示了完整的 DDP 训练工作流。数据从 DataLoader 流向各 GPU 的数据分片，经过前向和反向传播，然后在更新模型参数之前跨所有 GPU 同步梯度。关键操作发生在反向传播期间：DDP 使用高效的集合通信原语（例如 AllReduce），自动聚合所有进程的梯度，并确保每个进程获得相同的更新后参数。

### 基本流程

按照图 3.1 的工作流，DDP 的一个训练步骤包含以下过程：

1. **前向传播**：每个进程在自己的数据分片上执行前向计算。所有进程的模型相同，但由于使用了 DistributedSampler，各进程看到的数据不同。如图所示，数据从 DataLoader 流向各 GPU 的数据分片，再进入模型执行前向计算。
2. **反向传播**：每个进程在本地计算梯度。此时 DDP 开始介入：它收集所有梯度，而不是让各进程独立更新模型。反向传播在所有 GPU 上并行计算每个参数的梯度。
3. **梯度同步**：DDP 使用 AllReduce（在 GPU 上通过 NCCL 实现）对所有进程的梯度求和，再除以 `world_size`，使每个 rank 持有平均梯度，也就是在单张 GPU 上使用全局 batch 时得到的同样更新。

<!-- PDF page 150 -->

   这是图 3.1 中央展示的关键同步步骤：聚合所有 GPU 的梯度。
4. **参数更新**：每个进程使用同步后的梯度执行优化器更新。所有进程起始参数相同，使用的梯度也相同，因此最终得到相同参数。最后一步用同步梯度更新各模型副本，维持所有进程的一致性。

这就是数据并行：模型被复制，数据被分片。每张 GPU 处理不同 batch，并对梯度求平均。与之相比，后续章节介绍的模型并行会将模型本身拆分到不同 GPU 上。

### Data Parallel（DP）与 Distributed Data Parallel（DDP）

在 DDP 之前，PyTorch 提供了 DataParallel（DP）。它目前仍可使用，但已不推荐采用，应优先使用 DDP；官方文档即使对于单节点多 GPU 训练，也推荐 DistributedDataParallel。DP 使用单进程、多线程方式，只能在单台机器上运行。它有几个限制：Python 的 GIL 妨碍真正的并行；全部梯度同步集中在 GPU 0，形成瓶颈；并且无法扩展到多台机器。

Distributed Data Parallel（DDP）解决了这些限制。

DDP 使用多进程架构代替多线程。每张 GPU 在自己的进程中运行，避开 Python GIL 的限制，实现真正的并行。与 DP 不同，DDP 可以扩展到通过网络连接的多台机器。你不再局限于一台机器内的 GPU，而是可以在集群中使用数百乃至数千张 GPU 训练。

通信也更高效。DDP 使用 Ring AllReduce 和树形算法等经过优化的集合通信原语，将工作分摊到所有 GPU，而不是仅由 GPU 0 承担。每张 GPU 都参与梯度同步，无须某一张 GPU 完成全部工作。这消除了困扰 DP 的单 GPU 瓶颈。

DDP 还将梯度同步与计算重叠。一个梯度桶正在同步时，可以开始计算下一个桶。这隐藏了通信延迟，使整体训练更快。所有 GPU 平等参与梯度同步，整个系统的负载因此更加均衡。

出于这些原因，DDP 已成为分布式训练的标准方式，即使只在一台机器上，也应使用它。

<!-- PDF page 151 -->

### 梯度分桶：为什么重要

如果 DDP 对每个梯度张量分别同步，就会产生数千次小型 AllReduce 操作。每次 AllReduce 都有开销，包括网络延迟、kernel 启动开销和同步成本。解决方案是梯度分桶：DDP 将小梯度张量组成桶，并对整个桶执行 AllReduce。

其工作方式如下：DDP 分析模型的参数顺序，也就是参数在 `model.parameters()` 中出现的顺序。它根据大小将相邻参数组成桶。反向传播到达桶边界时，DDP 为该桶触发 AllReduce。默认桶大小是 25 MB，可以用 `bucket_cap_mb` 调整。

![图 3.2：按大小将参数分入梯度桶](../assets/original/page-151-image-01.png)

**图 3.2：梯度分桶——按大小将参数放入桶。** 图中 P0–P6 是参数片段，横轴 Parameter size (MB) 表示参数大小，虚线表示桶边界（约 25 MB 和 50 MB 位置）。

图 3.2 展示了参数片段和桶边界。分桶能够减少通信开销，但存在取舍：桶越大，AllReduce 调用越少、开销越小，但同步开始得越晚，因为必须等整个桶就绪后才能使用其中的梯度。桶越小，同步开始得越早，但开销也越高。对大多数模型而言，默认的 25 MB 效果不错，不过对于特别大或特别小的模型，可以调整这一值。

### 通信与计算重叠

真正显著的性能收益来自通信与计算的重叠。DDP 对某个桶执行 AllReduce 时，反向传播可以继续计算下一个桶的梯度，从而将通信延迟隐藏在计算之后。

![图 3.3：反向计算与 AllReduce 重叠](../assets/original/page-151-image-02.png)

**图 3.3：反向计算与 AllReduce 的重叠。** Compute 为计算，Comm 为通信，Backward 为反向计算，Time 为时间；两行任务在时间轴上交叠。

<!-- PDF page 152 -->

图 3.3 展示了这种重叠。DDP 通过以下方式实现它：

- 异步启动 AllReduce 操作。
- 使用 CUDA streams，使通信 kernel 与计算 kernel 重叠执行。
- 按桶就绪的顺序处理，而不一定按参数顺序处理。

要使重叠有效，桶边界之间需要有足够的计算量。如果模型参数很少，或层非常小，可能没有足够工作可供重叠。这时通信耗时会占主导，重叠带来的帮助不大。

可以通过性能分析检查重叠是否生效。如果 AllReduce 操作与反向计算同时发生，就说明正在重叠。如果 AllReduce 等所有梯度算完后才依次执行，就没有发生重叠，原因可能是模型太小，或某个同步点造成了阻塞。

### AllReduce 操作

AllReduce 是使 DDP 得以工作的核心集合通信操作。如第 1 章“集合通信操作”部分所述，AllReduce 接收所有进程的梯度、求和，再将结果分发回所有进程。在 GPU 上，DDP 通过 NCCL（NVIDIA Collective Communications Library）高效实现 AllReduce。NCCL 根据硬件拓扑自动选择 ring AllReduce、tree AllReduce 等算法。

![图 3.4：Ring AllReduce](../assets/original/page-152-image-01.png)

**图 3.4：Ring AllReduce——四个 rank 之间按顺时针方向流动的数据。** 原图箭头依次连接 rank 0 → rank 1 → rank 2 → rank 3 → rank 0。

图 3.4 展示了环形拓扑：各 rank 排列成逻辑环，数据沿一个方向流动，例如顺时针。在 ring AllReduce 中，每个 rank 持有完整张量的一个数据块。

<!-- PDF page 153 -->

在第一阶段（reduce-scatter），每个 rank 将自己的块发给下一个 rank，同时接收前一个 rank 的块并累积部分和。经过 N−1 步（N 为 rank 数量），每个 rank 都拥有一个数据块的完整和。在第二阶段（all-gather），各 rank 交换这些已经归约的块，直到每个 rank 都拥有完整的归约结果。环形算法是带宽最优的：无论 N 为何，它只传输张量大小的 `2·(N−1)/N` 倍，并高效利用环中的每条链路。当检测到树形布局的延迟更低，或更符合物理互连（例如 NVLink、PCIe 或网络）时，NCCL 也可能选择 tree AllReduce 或其他变体。

理解正在使用哪种算法，有助于调试性能问题。如果梯度同步缓慢，可能的原因包括：（1）NCCL 选择的算法与拓扑不匹配，例如在物理结构不是环的网络上运行环形算法；（2）网络或互连带宽饱和；（3）消息过小，无法摊薄集合通信的固定成本。可以使用 `NCCL_DEBUG=INFO` 或 PyTorch profiler 查看 NCCL 的选择和耗时。将 AllReduce 时间与理论环形成本（张量大小除以单链路带宽）进行比较，可以判断瓶颈来自带宽还是延迟。

### 混合精度与梯度缩放

使用 FP16 混合精度时，梯度可能下溢而变为零，因为 FP16 的指数范围较窄。解决方法是梯度缩放：反向传播前将 loss 乘以一个缩放因子，再在优化器更新前将梯度还原。BF16 与 FP32 具有相同的指数范围，因此很少下溢，通常不需要 GradScaler；在支持的硬件上，`autocast(dtype=torch.bfloat16)` 往往已经足够。

![图 3.5：AMP 与 DDP](../assets/original/page-153-image-01.png)

**图 3.5：AMP + DDP——缩放、反向传播、AllReduce、还原缩放、更新。** 图中 Scale loss 为缩放损失，Backward 为反向传播，Unscale 为还原缩放，Optimizer step 为优化器更新；原图保留各步骤的顺序和箭头。

图 3.5 展示了这条流水线。DDP 可以与 PyTorch 的 Automatic Mixed Precision（AMP，自动混合精度）配合工作。以下是 FP16 配合 GradScaler 的流程：

1. 缩放 loss：`loss = loss * scale`。
2. 反向传播：`loss.backward()`，梯度也会被缩放。
3. DDP AllReduce：同步缩放后的梯度。
4. 还原缩放：在优化器更新之前，将梯度除以 scale。
5. 更新缩放因子：根据梯度溢出检测结果调整缩放因子。

<!-- PDF page 154 -->

关键在于，DDP 同步的是已经缩放的梯度。每个进程先缩放自己的梯度，然后 DDP 对缩放后的梯度求和。AllReduce 结束后，所有进程都具有相同的缩放后梯度，再在优化器更新前还原缩放。

如果在 DDP 中使用 FP16 AMP，应使用 GradScaler：在用 DDP 包装模型之前创建它，并在每个进程上调用 `scaler.step()` 和 `scaler.update()`，而不是仅在 rank 0 上调用。BF16 训练通常可以省略 scaler。

### 缓冲区同步

DDP 不仅同步梯度，也会同步缓冲区。缓冲区是不需要梯度的模型参数，例如 BatchNorm 的运行均值和方差。前向传播期间，DDP 将 rank 0 的缓冲区广播到其他所有 rank，以确保一致性。

这一过程自动完成，但需要考虑性能：缓冲区同步增加了通信开销。如果模型具有很多缓冲区或很大的缓冲区，训练可能变慢。可以设置 `broadcast_buffers=False` 来禁用它，但前提是确定这些缓冲区不需要同步，例如未使用 BatchNorm，或已手动同步缓冲区。

对于大多数模型，保持默认的 `broadcast_buffers=True` 是正确选择。BatchNorm 及类似层需要同步统计量，才能在分布式训练中正确工作。

### DDP 前向传播的实现细节

理解 DDP 在前向传播期间如何维护模型一致性，有助于调试。在 PyTorch 中，所有模型都继承自 `torch.nn.Module`，其中维护两个关键字典：

- `_parameters`：需要梯度的网络参数。
- `_buffers`：持久保留的非参数数据，例如 BatchNorm 的运行均值和方差。

DDP 通过 `_sync_module_states` 保证模型一致性，在所有进程间同步 `_parameters` 和 `_buffers`。同步发生在两个位置：

1. **DDP 初始化期间**：创建 DDP 模型时，将 rank 0 的初始参数和缓冲区同步到其他所有 rank。
2. **每次前向传播之前**：若 `broadcast_buffers=True`（默认值），DDP 会在前向传播前同步缓冲区，使所有进程具有相同的缓冲区值。

<!-- PDF page 155 -->

这种同步使所有进程从相同的模型状态出发，对于在训练期间保持一致性至关重要。

### DDP 计算与通信重叠的实现

DDP 的重叠机制通过 autograd hooks、参数分桶和 reducer 组件实现，工作方式如下。

**Autograd hooks（自动微分钩子）**：DDP 在模型参数上注册钩子，反向传播计算出梯度时触发。钩子函数将该参数的梯度标记为可进行归约的“就绪”状态。

**参数分桶**：reducer 根据 `bucket_cap_mb` 设置将参数梯度组织成桶。参数大致按 `model.parameters()` 的逆序分配到桶中，因为反向传播按逆序计算梯度。这样，同一个桶内的梯度就能在相近时间就绪。

**Reducer**：桶内所有梯度就绪后，reducer 为这个桶启动异步 AllReduce。AllReduce 进行的同时，反向传播继续计算下一个桶的梯度，从而实现重叠。

**未使用的参数**：如果某个参数没有在前向传播中使用，例如在条件模型中，其梯度就永远不会就绪，使桶一直等待。设置 `find_unused_parameters=True`，会让 DDP 分析计算图，识别未使用的参数，并直接将其标记为就绪，无须等待其梯度。这会增加开销，但可以避免挂起。

核心在于：DDP 不会等全部梯度计算完成后才开始通信，而是桶一旦就绪就通信，使通信与尚在进行的计算相互重叠。

## 配置单节点 DDP

最简单的 DDP 配置是单节点多 GPU，即一台机器带有多张 GPU。大多数人从这里开始，也会在开发和较小规模训练时使用这种方式。

### 使用 torchrun（推荐）

现代的 DDP 训练启动方式是使用 `torchrun`（或较早 PyTorch 版本中的 `torch.distributed.run`）。`torchrun` 负责创建进程、设置环境变量和处理错误，是大多数场景下推荐的启动器。

<!-- PDF page 156 -->

以下是一个最小示例。可以将其保存为脚本，或使用本章目录中提供的 `code/train_ddp_single_mini.py`。示例跨原 PDF 第 156–157 页，下面完整合并。

<!-- PDF page 157 -->

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup():
    """初始化进程组并设置设备。"""
    # torchrun 自动设置这些环境变量
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    # 设置本进程使用的设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    # 初始化进程组
    dist.init_process_group(backend='nccl')
    return rank, local_rank, world_size, device

def cleanup():
    """清理进程组。"""
    dist.destroy_process_group()

def main():
    rank, local_rank, world_size, device = setup()
    # 创建模型并移到设备上
    model = nn.Linear(10, 1).to(device)
    model = DDP(model, device_ids=[local_rank])
    # 创建模拟数据
    data = torch.randn(64, 10).to(device)
    target = torch.randn(64, 1).to(device)
    # 训练步骤
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(10):
        # 对于真实数据，应在这里使用 DistributedSampler
        optimizer.zero_grad()
        output = model(data)
        loss = loss_fn(output, target)
        loss.backward()
        optimizer.step()
        if rank == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
    cleanup()

if __name__ == '__main__':
    main()
```

从本章目录启动它，或在命令中提供脚本路径：

```bash
torchrun --nproc_per_node=4 code/train_ddp_single_mini.py
```

这会启动四个进程，每张 GPU 对应一个进程（假设有四张 GPU）。`torchrun` 自动设置 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT` 环境变量。

示例输出如下：

```text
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
```

<!-- PDF page 158 -->

### 理解环境变量

使用 `torchrun` 时，以下环境变量会自动设置：

![图 3.6：单节点四 GPU 的 RANK、LOCAL_RANK 和 WORLD_SIZE](../assets/original/page-158-image-01.png)

**图 3.6：单个四 GPU 节点上的 RANK、LOCAL_RANK、WORLD_SIZE。** 图中 Node 0 内的 GPU0–GPU3 分别对应 RANK=0–3、LOCAL_RANK=0–3；WORLD_SIZE=4。

图 3.6 展示了单节点四 GPU 情况下的 RANK 和 LOCAL_RANK，与前面的 `torchrun --nproc_per_node=4` 示例对应。各变量含义如下：

- `RANK`：本进程的全局 rank，范围从 0 到 `WORLD_SIZE-1`。
- `LOCAL_RANK`：本节点内的局部 rank，范围从 0 到每节点 GPU 数量减 1。
- `WORLD_SIZE`：进程总数。
- `MASTER_ADDR`：主节点 IP 地址，单节点情况下为 localhost。
- `MASTER_PORT`：进程组初始化使用的端口，由 `torchrun` 选择一个空闲端口。

单节点训练时，通常只需关注 `LOCAL_RANK`（设置当前进程使用哪张 GPU）和 `RANK`（识别负责日志、检查点的主进程）。

### 使用 DistributedSampler

数据并行的关键是确保每个进程看到不同数据。`DistributedSampler` 通过在进程间划分数据集来实现这一点。

![图 3.7：DistributedSampler 按 rank 划分数据集](../assets/original/page-158-image-02.png)

**图 3.7：DistributedSampler 将数据集分片到各 rank。** 原图中 Dataset [0 .. N-1] 表示完整数据集，分为 Rank 0、Rank 1、Rank 2、Rank 3 四个区段。

<!-- PDF page 159 -->

图 3.7 展示了如何将完整数据集分成连续且互不重叠的分片。每个 rank 收到一段不同的索引，例如，四个 rank 处理 N 个样本时，rank 0 收到索引 0 到 `⌈N/4⌉−1`，rank 1 收到接下来的四分之一，以此类推。因此，没有样本会被多个进程看到，所有分片的并集覆盖整个数据集。

> 译注：上文按连续区段分片是原书图示的简化描述，不应当作 DistributedSampler 的具体索引分配算法；还需留意下文所述补齐样本时可能重复索引的问题。

下列代码跨原 PDF 第 159–160 页，合并保留全部 47 行逻辑内容（原书用于说明的行号不作为代码写入）：

<!-- PDF page 160 -->

```python
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

class MyDataset(Dataset):
    def __init__(self, size=1000):
        self.data = torch.randn(size, 10)
        self.labels = torch.randn(size, 1)
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def get_dataloader(rank, world_size, batch_size=32):
    dataset = MyDataset(size=1000)
    # 创建 DistributedSampler
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,  # 每个 epoch 打乱数据
        drop_last=True  # 避免 DDP 同步问题
    )
    # 创建带 sampler 的 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True  # 更快的 CPU->GPU 传输
    )
    return dataloader, sampler

def train():
    rank, local_rank, world_size, device = setup()
    dataloader, sampler = get_dataloader(rank, world_size)
    model = create_model().to(device)
    model = DDP(model, device_ids=[local_rank])
    for epoch in range(10):
        # 关键：为 DistributedSampler 设置 epoch
        # 确保每个 epoch 都有不同的打乱顺序
        sampler.set_epoch(epoch)
        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(device)
            target = target.to(device)
            # 训练步骤……
            pass
    cleanup()
```

这一模式的可运行版本位于 `code/train_ddp_sampler.py`。从本章目录运行：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
torchrun --nproc_per_node=4 code/train_ddp_sampler.py
```

示例输出：

```text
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
```

`DistributedSampler` 为每个进程分配互不重叠的数据集子集。例如，四个进程处理 1000 个样本时，每个进程收到 250 个样本。数据打乱由 sampler 控制：在 sampler 上设置 `shuffle=True`，而 DataLoader 的 `shuffle` 保持默认值或不设置，因为 sampler 已经决定了索引顺序。

每个 epoch 开始时，都必须调用 `sampler.set_epoch(epoch)`。它使用 epoch 索引为 sampler 的打乱操作设置种子，使每个 epoch 都有不同顺序。如果省略这一调用，每个 epoch 都会以相同顺序遍历数据。

<!-- PDF page 161 -->

drop_last 参数会影响同步。它为 True 时，sampler 丢弃最后一个不完整 batch，使所有 rank 执行相同数量的步骤，避免某个 rank 提前运行并阻塞在集合通信调用中。如果设置为 False，例如希望使用小数据集中的每个样本，有些 rank 可能多出一个 batch。这时训练循环应使用 DDP 的 join() 上下文，让提前结束的 rank 等待其他 rank，否则进程可能死锁。

> 译注：上段保留原书说法，但混淆了 sampler 与 DataLoader 的 drop_last。DistributedSampler 的 drop_last=False 会补齐索引，使各 rank 样本数相同，补齐时可能重复样本；它本身不会因此让部分 rank 多出一批。join() 针对实际不均衡的迭代次数。参见 [PyTorch 数据加载文档](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.distributed.DistributedSampler)。

### 分布式训练中的 DataLoader 内部机制

理解 DataLoader 的内部工作方式，有助于优化数据加载性能。创建 DataLoader 时，如果 num_workers > 0，PyTorch 会使用多进程数据加载。

**单进程与多进程：** DataLoader 根据 num_workers 参数选择 _SingleProcessDataLoaderIter（num_workers=0）或 _MultiProcessDataLoaderIter（num_workers > 0）。

![图3.8：DataLoader的worker、索引队列与结果队列](../assets/original/page-161-image-01.png)

**图3.8：带 worker、索引队列与结果队列的 DataLoader。** Main process (training) 为训练主进程，while workers prefetch 表示同时由 worker 预取，Index queue (batch indices) 为 batch 索引队列，Result queue (batch tensors) 为 batch 张量结果队列，Worker 0–2 各自持有 Dataset copy（数据集副本）。

图3.8展示了 num_workers > 0 时的执行流程。主进程将 batch 索引加入索引队列。每个 worker 维护自己的数据集副本，从队列取出 batch 索引，加载并预处理对应数据，再将生成的 batch 张量放入结果队列。主进程随后从结果队列取出 batch 用于训练。“while workers prefetch”说明，训练当前 batch 的同时，worker 正在准备后续 batch，使数据加载与计算形成流水线并行。这种设计通过进程间队列将数据加载和模型计算解耦，减少输入流水线瓶颈。

<!-- PDF page 162 -->

多进程数据加载的流程如下：

1. **主进程**：创建索引队列和结果队列，并启动 worker 进程。
2. **Worker 进程**：每个 worker 从索引队列读取索引，从数据集获取对应数据，应用变换或预处理，再将处理后的数据放入结果队列。
3. **预取**：主进程使用当前 batch 训练时，worker 已经开始加载下一个 batch，使数据加载与计算重叠。
4. **锁页内存**：如果 pin_memory=True，一个独立线程会异步将数据从 CPU 内存复制到 GPU 内存，进一步将数据传输与计算重叠。

> 译注：上项“复制到 GPU 内存”是原书表述。pin_memory=True 将数据放入 CPU 锁页内存，不会自行完成 GPU 传输；参见 [PyTorch 锁页内存说明](https://docs.pytorch.org/docs/2.15/data.html#memory-pinning)。下文节点内 worker 总数的 world_size 也只适用于单节点；多节点时应按本节点进程数计算。

**与 DistributedSampler 集成**：使用 DistributedSampler 时，每个进程的 DataLoader 只看到分配给该进程的索引。sampler 确保进程之间没有数据重叠。

性能建议：

- 按 rank 设置 num_workers。每个进程启动自己的 worker，因此节点总共运行 num_workers × world_size 个 worker。一个实用起点是在每个 rank 上设置 min(8, cpu_cores_per_node / gpus_per_node / 2)。
- 使用 pin_memory=True 加快 CPU 到 GPU 的传输。
- 设置 prefetch_factor=2（默认值），提前预取 batch。
- 使用 persistent_workers=True，在 epoch 之间保持 worker 存活，减少启动开销。

### 设备选择的最佳实践

配置 DDP 时，需要将每个进程分配到一张 GPU。标准方式如下：

```python
local_rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(local_rank)
device = torch.device(f'cuda:{local_rank}')
```

这确保进程0使用GPU0、进程1使用GPU1，以此类推。选择设备时始终使用 LOCAL_RANK，不要使用跨所有节点的全局 RANK。

<!-- PDF page 163 -->

也可以在启动前设置 CUDA_VISIBLE_DEVICES，限制可见的 GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 code/train_ddp_multi_mini.py
```

这样仅GPU0–3可见，LOCAL_RANK映射到这些GPU：LOCAL_RANK 0 → GPU0，LOCAL_RANK 1 → GPU1，依此类推。

### 完整的单节点示例

下面是使用 DDP 在 CIFAR-10 上训练小型 CNN 的完整示例。与前文一样，它使用 torchrun，因此 rank 和 world size 从环境变量获取。代码跨原PDF第163–165页，合并为连续脚本。

<!-- PDF page 164 -->
<!-- PDF page 165 -->

```python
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
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            if rank == 0 and batch_idx % 100 == 0:
                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    if rank == 0:
        print('Training finished')
    cleanup()

if __name__ == '__main__':
    main()
```

可运行版本位于 code/train_ddp_cifar10.py。从本章目录运行：

```bash
torchrun --nproc_per_node=4 code/train_ddp_cifar10.py
```

用实际GPU数量替换4；要限制使用哪些设备，在命令前设置 CUDA_VISIBLE_DEVICES。首次运行时，CIFAR-10 下载到相对于当前工作目录的 ./data 中。只有 rank 0 打印 loss 和最终消息，其他 rank 静默运行。示例固定训练10个epoch；生产环境中应将epoch数及其他超参数设为可通过配置或命令行调整的选项。

这与最小示例采用相同模式：单一入口，环境变量由 torchrun 设置。

## 配置多节点 DDP

多节点 DDP 在多台机器上运行，每张GPU对应一个进程。你既获得规模扩展能力（用于单节点无法容纳的模型，或使用大量GPU加快训练），也得到清晰的布局：每台机器是一个节点，进程总数就是 world size。

> 译注：前段“单节点无法容纳的模型”沿用原文，但与本章末尾的 DDP 容量边界说明不一致。此处每 GPU 一份完整模型的 DDP 配置不会将模型状态分片，多节点不会自动解决单卡无法容纳模型的问题。

<!-- PDF page 166 -->

### 多节点架构

![图3.9：两个节点、每节点两张GPU的RANK与LOCAL_RANK](../assets/original/page-166-image-01.png)

**图3.9：2个节点 × 每节点2张GPU的RANK与LOCAL_RANK（多节点）。** Node 0内RANK=0、1，Node 1内RANK=2、3；两个节点内LOCAL_RANK都分别为0、1，WORLD_SIZE=4。

图3.9展示了两个节点、每节点两张GPU的布局：WORLD_SIZE为4，RANK为0–3。节点0运行RANK 0、1的进程，LOCAL_RANK分别为0、1；节点1运行RANK 2、3，其LOCAL_RANK同样为0、1。这一模式可继续扩展，例如4个节点×每节点8张GPU，world size为32，每节点有8个进程。

通信成本与这种布局相对应。同节点GPU使用NVLink，带宽为数百GB/s；不同节点GPU使用InfiniBand或Ethernet，单链路较慢，为数十GB/s，但仍可获得较高聚合带宽。NCCL利用这一点，先在节点内归约，再跨节点归约，最后广播结果，减少跨节点流量。

### 启动多节点训练

多节点训练要求每个进程对会合位置和进程数量达成一致，因此需要指定主节点地址和端口、节点总数及每个节点的rank。一种方式是在每个节点运行torchrun，通过参数传入这些信息；torchrun随后设置MASTER_ADDR、MASTER_PORT、WORLD_SIZE、NODE_RANK、NNODES，以及各进程的RANK、LOCAL_RANK。另一种常见方式是使用SLURM等作业调度器（见下文），根据作业布局设置相同变量。

对于上述2个节点×每节点2张GPU的布局，在各节点运行以下命令。主节点（节点0）：

```bash
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=0 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
```

<!-- PDF page 167 -->

工作节点（节点1）：

```bash
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=1 \
  --master_addr=<master_ip> --master_port=29500 code/train_ddp_multi_mini.py
```

将 `<master_ip>` 替换为主节点的实际IP地址，可用下列命令查找：

```bash
hostname -I
```

如果有多个网络接口，也可以运行：

```bash
ip addr show | grep inet
```

更大规模运行，例如4个节点×每节点8张GPU，仍使用相同模式，设置 --nnodes=4、--nproc_per_node=8，并在各节点分别设置 --node_rank=0,1,2,3。

### 使用 SLURM 启动多节点作业

大多数HPC集群使用SLURM调度作业。第8章详细介绍SLURM和多节点启动；下面是与前文相同的2个节点×每节点2张GPU布局的最小示例：

```bash
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# 获取节点列表
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export LOCAL_RANK=$SLURM_LOCALID
# 启动训练
srun python code/train_ddp_multi_mini.py
```

<!-- PDF page 168 -->

也可以将 torchrun 与 SLURM 配合使用：

```bash
#!/bin/bash
#SBATCH --job-name=ddp_train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=2 \
  --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT code/train_ddp_multi_mini.py
```

> 译注：上面的 SLURM 示例按原书保留。每节点两个 srun task 各自启动一个含两个 worker 的 torchrun，可能重复启动；$SLURM_NODEID 在外层 shell 的展开位置也需核对。前页直接 srun python 示例同样需核对 RANK/LOCAL_RANK 的赋值时机。这些启动片段不能视为已验证的集群配置。

对于更大作业，例如4个节点×每节点8张GPU，在torchrun版本中设置 --nodes=4、--ntasks-per-node=8、--gres=gpu:8 和 --nproc_per_node=8。

### 网络配置

多节点训练中，网络带宽和延迟很重要。InfiniBand通常优于Ethernet，原因如下：

- 带宽更高：每条链路200–400 Gb/s，而Ethernet为10–100 Gb/s。
- 延迟更低：亚微秒级，而非微秒级。
- 支持RDMA：直接进行GPU到GPU的内存访问。

使用InfiniBand时，确保：

- 所有节点处于同一InfiniBand子网。
- NCCL能够检测到InfiniBand接口，必要时设置 NCCL_IB_DISABLE=0。
- 防火墙允许主端口通信，或者对集群网络禁用防火墙。

可通过以下方式测试连通性。原始InfiniBand带宽测试 ib_write_bw 是可选项；[nccl-tests](https://github.com/NVIDIA/nccl-tests)，例如 all_reduce_perf，更接近DDP的实际使用，因为它在互连网络上执行NCCL集合通信：

```bash
# 可选：原始IB带宽
ib_write_bw            # 在节点0上
ib_write_bw <node0_ip>  # 在节点1上
# 推荐：构建nccl-tests后进行NCCL集合通信基准测试
# ./build/all_reduce_perf -b 8 -e 128M -f 2 -g <gpus_per_node>
```

<!-- PDF page 169 -->

### 多节点环境变量

多节点使用与单节点相同的变量：`RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT`，全部由 `torchrun` 或作业启动器设置（见“理解环境变量”）。多节点情况下，`MASTER_ADDR` 必须是主节点的实际 IP 地址，不能是 localhost；所有节点必须使用相同的 `MASTER_PORT`。应在主节点选择空闲端口：连续作业反复使用 29500 时，如果 socket 仍处于 TIME_WAIT，可能出现“address already in use”。Torchrun 还设置 `NODE_RANK`（节点索引，从 0 到 num_nodes−1）和 `NNODES`。使用 SLURM 启动时，通常从 `$SLURM_NODEID` 和 `$SLURM_NNODES` 获取节点索引与节点数，再传给 torchrun。

首次运行多节点任务前，应确认几项集群基础条件，否则可能遇到挂起或难以解释的缓慢作业：

- **软件栈一致**：每个节点的 CUDA 驱动、NCCL 和 PyTorch 构建应一致。某个 rank 使用较旧驱动或不同的 PyTorch 构建，是 `init_process_group` 挂起和难以理解的 NCCL 错误的常见来源。
- **MASTER_ADDR 使用 IP，而不是主机名**：每个节点必须能通过集群网络访问同一个地址。如果主机名在不同节点上解析不同，或只能在主节点解析，即使启动命令看起来正确，也会破坏会合过程。
- **选择正确的网络接口**：机器具有多张网卡，例如管理以太网和 InfiniBand 时，NCCL 可能绑定到错误接口。将 `NCCL_SOCKET_IFNAME` 设置为集群互连接口，例如 ib0，可通过 `ip addr` 检查。后面的“性能问题”小节提供了调试跨节点 AllReduce 缓慢问题的例子。

### 完整的多节点示例

同一训练脚本可以用于单节点和多节点，变化的只是启动命令。可运行版本位于 `code/train_ddp_multi_mini.py`。其结构如下，代码跨原 PDF 第 169–170 页：

<!-- PDF page 170 -->

```python
import os
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

def setup():
    """初始化进程组，适用于单节点和多节点（torchrun设置环境变量）。"""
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
        print(f'Master: {os.environ.get("MASTER_ADDR")}:{os.environ.get("MASTER_PORT")}')
    # 创建模型
    model = nn.Linear(10, 1).to(local_rank)
    model = DDP(model, device_ids=[local_rank])
    # 训练循环……
    # （与单节点示例相同）
    dist.destroy_process_group()

if __name__ == '__main__':
    main()
```

启动多节点训练（2×2 布局）：在每个节点上设置环境变量后运行 torchrun。节点 0 使用 `NODE_RANK=0`，节点 1 使用 `NODE_RANK=1`：

```bash
export MASTER_ADDR=<master_ip>   # 节点0的IP
export MASTER_PORT=29500
export NODE_RANK=0               # 主节点为0，工作节点为1
torchrun --nnodes=2 --nproc_per_node=2 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT code/train_ddp_multi_mini.py
```

## 调试与故障排查

DDP 训练可能因各种原因失败。大多数故障属于几类：挂起、结果错误、内存不足或性能问题。下面逐类介绍常见原因和修复方法。

<!-- PDF page 171 -->

### 挂起：最常见的问题

DDP 挂起通常由不匹配的集合通信操作引起。每个进程必须以相同顺序调用相同的集合通信操作。如果某个进程调用 `all_reduce`，而另一个进程等待其他事情，整个系统就会挂起。

**症状**：训练已开始，却在某个特定位置挂起，常见于 `init_process_group` 或第一次反向传播期间。

常见原因：

1. **WORLD_SIZE 不一致**：不同进程的 WORLD_SIZE 值不同时，初始化会挂起。

```python
# 错误：不同进程看到不同的world_size
world_size = torch.cuda.device_count()  # 不同节点可能不同
# 正确：使用启动器设置的环境变量
world_size = int(os.environ['WORLD_SIZE'])
```

2. **有条件地调用集合通信**：如果某些进程跳过集合通信调用，其他进程就会一直等待。

```python
# 错误：只有rank 0调用all_reduce
if rank == 0:
    dist.all_reduce(tensor)
# 正确：所有进程调用all_reduce
dist.all_reduce(tensor)
```

3. **防火墙阻止端口通信**：如果 MASTER_PORT 被阻止，进程之间无法通信。

```bash
# 测试端口是否可访问
telnet <master_ip> <master_port>
# 或使用另一个端口
export MASTER_PORT=29501
```

4. **进程组／NCCL 超时**：PyTorch 进程组 watchdog 的超时在 Python 中设置，而不是通过 `NCCL_TIMEOUT` 环境变量设置，PyTorch 不读取这个名称。默认值是 30 分钟。对于慢速集群或大型作业，可以给 `init_process_group` 传入更大的 timeout。下列代码跨原 PDF 第 171–172 页：

<!-- PDF page 172 -->

```python
from datetime import timedelta
dist.init_process_group(
    backend='nccl',
    timeout=timedelta(minutes=60),  # 默认30分钟
)
```

对于 NCCL 后端，只有启用 blocking wait 时，这一超时才对集合通信生效。应在 `init_process_group` 之前设置下列变量。这些是 PyTorch 2.2+ 的名称；较早版本使用不带 `TORCH_` 前缀的 `NCCL_ASYNC_ERROR_HANDLING` 和 `NCCL_BLOCKING_WAIT`：

```bash
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1
```

调试挂起时，添加有针对性的 NCCL 日志，内容较多但仍便于阅读：

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
```

**调试挂起：**

添加日志，观察每个进程卡在哪里：

```python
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
```

先使用一个进程运行，测试基本正确性。命令跨原 PDF 第 172–173 页：

<!-- PDF page 173 -->

```bash
# 先测试单进程
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py  # 应能在不使用DDP时工作
# 再使用torchrun测试
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py  # 使用DDP的单进程
# 然后扩大规模
torchrun --nproc_per_node=2 code/train_ddp_multi_mini.py
```

> 译注：前面的直接 python 启动命令是原书给出的；本章展示的 setup() 却直接读取 RANK/LOCAL_RANK/WORLD_SIZE 并初始化 NCCL。若脚本没有额外的单进程分支或环境设置，该命令不能直接按“不使用 DDP”运行。后文重复命令亦有此限制。

### 结果错误或梯度不一致

两种问题经常被混淆。**Loss 不下降或发散**通常表明确有 bug，例如数据分片错误、扩大全局 batch 后学习率不合适、遗漏 `set_epoch()` 等。**使用相同命令分别运行时，loss 数值不同**则通常是正常现象：除非启用较慢的确定性模式，否则 CUDA 和 NCCL 并不完全确定。

症状：

- Loss 不下降或发散：作为 bug 处理，见下方“loss 停滞或发散时”。
- 使用相同种子分别运行，曲线却不同：通常属于预期情况；只在回归测试时追求比特级可复现性。

**Loss 停滞或发散时，检查以下项目：**

1. **遗漏 DistributedSampler.set_epoch()**：如果不调用它，所有 epoch 都按相同顺序访问数据。

```python
# 错误：每个epoch的数据顺序相同
for epoch in range(10):
    for data, target in dataloader:
        # 训练……
# 正确：每个epoch打乱数据
for epoch in range(10):
    sampler.set_epoch(epoch)  # 关键
    for data, target in dataloader:
        # 训练……
```

> 译注：这是原书的对照示意，循环体仅有注释，没有可执行语句；这里保留省略，不补写训练实现，不能将此代码块当作完整脚本运行。

2. **各 rank 的随机种子不同**：如果各进程以不同方式设置随机数生成器种子，rank 之间会不一致，训练也可能看起来有问题。为每个 rank 使用相同的种子设置：

```python
# 在所有进程中设置种子
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
```

<!-- PDF page 174 -->

```python
# 在setup()之后、创建模型之前调用
set_seed(42)
```

3. **数据泄漏**：DistributedSampler 使用不当时，进程可能看到重叠数据。

```python
# 错误：DataLoader中同时使用shuffle=True和DistributedSampler
dataloader = DataLoader(dataset, shuffle=True, sampler=sampler)  # 冲突！
# 正确：在sampler中打乱，不在DataLoader中打乱
sampler = DistributedSampler(dataset, shuffle=True)
dataloader = DataLoader(dataset, sampler=sampler)  # 这里没有shuffle=True
```

如果各次运行不同，但 loss 看起来仍然健康，通常是 CUDA/NCCL 的非确定性，而非 DDP 的 bug。要在回归测试中加强可复现性，可以使用以下设置，但训练会更慢：

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
```

**验证正确性：**

在相同全局 batch size 和学习率下，比较单 GPU 与多 GPU 的 loss 趋势。不需要每一步都完全相同；如果存在很大的系统性差距，例如四张 GPU 的 loss 比单 GPU 差四倍，就可能是配置错误，如每卡 batch size 不对，或者梯度求和后未取平均。

### CUDA 内存不足

扩展到多 GPU 时，OOM 错误很常见。原因在于 DDP 会在每张 GPU 上复制模型，所以内存使用量随 GPU 数量增长。

**症状**：训练期间出现 `RuntimeError: CUDA out of memory`。

常见原因：

1. **Batch size 过大**：即使使用 DDP，每张 GPU 的 batch size 也很重要。

```python
# 如果全局batch size为128，且有4张GPU
# 每卡batch size应为32，而不是128
global_batch_size = 128
per_gpu_batch_size = global_batch_size // world_size
```

<!-- PDF page 175 -->

2. **梯度累积**：如果使用梯度累积，务必清零梯度。

```python
# 错误：梯度跨累积步骤不断累积
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss.backward()  # 梯度累积！
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
# 正确：在累积开始时清零梯度
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = model(data, target)
    loss = loss / accumulation_steps  # 缩放loss
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

3. **激活值过大**：某些模型，例如处理长序列的 Transformer，会占用大量激活内存。

解决方法：

- **减小 batch size**：降低每张 GPU 的 batch size。
- **梯度检查点**：通过重新计算激活，以计算换内存。

```python
from torch.utils.checkpoint import checkpoint
# 将
output = model(x)
# 替换为
output = checkpoint(model, x)
```

- **混合精度**：使用 FP16/BF16，将内存使用量减半。以下代码跨原 PDF 第 175–176 页：

<!-- PDF page 176 -->

```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for data, target in dataloader:
    optimizer.zero_grad()
    with autocast():
        output = model(data)
        loss = criterion(output, target)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

- **清理缓存，仅在作业之间使用**：`torch.cuda.empty_cache()` 将已经保留但尚未使用的内存归还驱动；它不会降低活跃训练步骤中的内存峰值。在训练循环内调用会强制同步，使训练变慢。应在不同作业或进程之间使用，而不是每次迭代都使用。

### 性能问题

如果训练能运行但很慢，瓶颈通常在通信、数据加载或低效 kernel 上。

**症状**：GPU 利用率低，或者训练比预期慢。

常见原因：

1. **数据加载瓶颈**：CPU 跟不上 GPU 时，GPU 就会空闲。

```python
# 增加num_workers
dataloader = DataLoader(dataset, num_workers=8, pin_memory=True)
# 或使用预取
from torch.utils.data import DataLoader
dataloader = DataLoader(dataset, num_workers=8, prefetch_factor=2)
```

2. **Batch size 太小**：batch 太小时，GPU 未得到充分利用。

```python
# 如果内存允许，增大batch size
batch_size = 128  # 而不是32
```

3. **通信开销**：模型较小或通信缓慢时，AllReduce 会占主导。

```python
# 通过性能分析查看时间花在哪里
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    # 训练步骤
    pass
```

<!-- PDF page 177 -->

```python
print(prof.key_averages().table(sort_by="cuda_time_total"))
```

4. **NCCL 拓扑效率不佳**：NCCL 可能选择了次优算法或错误的网络接口，参见“配置多节点 DDP”中的多节点检查清单。

```bash
# 设置NCCL调试日志，查看使用的算法
export NCCL_DEBUG=INFO
# 强制指定算法（高级设置，通常不需要）
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0  # 集群互连网卡，而非管理以太网
```

**调试性能：**

使用 PyTorch profiler 识别瓶颈：

```python
from torch.profiler import profile, record_function, ProfilerActivity
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("training_step"):
        # 你的训练步骤
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
# 打印结果
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))
```

检查 GPU 利用率：

```bash
# 监测GPU利用率
watch -n 1 nvidia-smi
# 或使用dstat
dstat -cdngy
```

<!-- PDF page 178 -->

### 网络调试

多节点训练中，网络问题很常见。可以使用 NCCL 调试功能：

```bash
# 启用NCCL调试日志
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL
# 测试NCCL连通性
python -c "import torch; torch.distributed.init_process_group('nccl'); print('OK')"
```

检查 InfiniBand 连通性：

```bash
# 列出InfiniBand设备
ibdev2netdev
# 可选：原始IB带宽
ib_write_bw  # 在一个节点上
ib_write_bw <other_node_ip>  # 在另一个节点上
# 对DDP推荐：NCCL集合通信测试（nccl-tests）
```

关于何时应优先选择 [nccl-tests](https://github.com/NVIDIA/nccl-tests)，而不是原始 `ib_write_bw` 测试，参见前面的“网络配置”部分。

## DDP 性能分析

优化 DDP 前，需要理解时间花在哪里。PyTorch profiler 可以深入揭示 DDP 的计算与通信重叠、梯度同步开销和数据加载瓶颈。

### 使用 torch.profiler.profile 分析 DDP

`torch.profiler.profile` 上下文管理器捕获 CPU 和 CUDA 操作的详细计时信息。对于 DDP，需要分析：

- 前向传播耗时。
- 反向传播耗时，即梯度计算耗时。
- AllReduce 通信耗时。
- 计算与通信之间的重叠。
- 数据加载耗时。

<!-- PDF page 179 -->

下面是分析 DDP 训练的完整示例。代码跨原 PDF 第 179–180 页：

<!-- PDF page 180 -->

```python
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, record_function, ProfilerActivity
import torch.distributed as dist

def train_with_profiling(model, dataloader, optimizer, criterion, num_iterations=10):
    """在训练时进行性能分析，以分析DDP性能。"""
    rank = dist.get_rank()
    # 创建profiler
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,  # 启用堆栈信息，进行更深入的分析
    ) as prof:
        with record_function("training_loop"):
            for i, (data, target) in enumerate(dataloader):
                if i >= num_iterations:
                    break
                data = data.cuda(rank, non_blocking=True)
                target = target.cuda(rank, non_blocking=True)
                # 前向传播
                with record_function("forward_pass"):
                    output = model(data)
                    loss = criterion(output, target)
                # 反向传播（DDP通信在此发生）
                with record_function("backward_pass"):
                    loss.backward()
                # 优化器更新
                with record_function("optimizer_step"):
                    optimizer.step()
                    optimizer.zero_grad()
    # 仅在rank 0打印性能结果，避免重复输出
    if rank == 0:
        # 按CUDA时间排序，打印主要操作的平均值
        print("=" * 20)
        print("DDP Performance Profile - Key Averages")
        print("=" * 20)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=30
        ))
        # 按self CUDA时间打印事件（不含子操作）
        print("\n" + "=" * 80)
        print("Top Operations by Self CUDA Time")
        print("=" * 20)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=20
        ))
        # 导出为Chrome trace格式以便可视化
        prof.export_chrome_trace("ddp_trace.json")
        print("\nChrome trace exported to ddp_trace.json")
        print("Open chrome://tracing or https://ui.perfetto.dev/ to visualize")
    return prof
```

> 译注：上述代码将全局 rank 传给 cuda()，只能在 rank 恰好对应本机设备编号的布局下使用；多节点设备选择应区分 LOCAL_RANK，见本章前文。第二张表的标题写 self CUDA time，实际 sort_by 仍为 cuda_time_total；这里保留原书的不一致。

可运行脚本位于 `code/profile_ddp.py`。从本章目录运行，使用至少两张 GPU；如果有多张 GPU，也可以不设置 `CUDA_VISIBLE_DEVICES`：

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 code/profile_ddp.py
```

Rank 0 打印主要性能分析表，并在当前工作目录写入 `ddp_trace.json`。PyTorch 的 `export_chrome_trace()` 生成 Chrome trace JSON 文件，即 CPU 和 CUDA 事件的时间线。图 3.10 展示了一次典型 DDP 运行。使用这些查看器，足以识别 AllReduce 重叠和数据加载间隙；对于 kernel 级 NCCL 分析，或需要在多 GPU、多节点运行中跨 rank 观察的情况，应改用 NVIDIA Nsight Systems（nsys），参见第 10 章。

查看时间线的方法：

1. 在 Chrome 中打开 `chrome://tracing`，或在任意浏览器中打开 [Perfetto UI](https://ui.perfetto.dev/)。
2. 加载导出的 `.json` 文件；在 Perfetto 中，可将文件拖到页面上。

Chrome 和 Perfetto 按 stream 组织 CUDA 事件。DDP 在默认 stream 上执行反向计算，并在独立通信 stream 上启动 NCCL AllReduce，参见本章前面的重叠机制说明。

<!-- PDF page 181 -->

处于不同 stream 行、但在时间上相互重叠的条形，表明发生了重叠；同一 stream 上的事件则依次执行，无论水平方向如何对齐。

- **AllReduce 操作**：`nccl:all_reduce` 或类似的跨 rank 梯度同步操作。
- **重叠迹象**：反向计算 kernel，例如 `ConvolutionBackward0`、`LinearBackward`，与另一条 stream 上的 AllReduce 同时运行。
- **通信开销**：AllReduce 时间占完整训练步时间的比例。低于 20% 较好，20–40% 可以接受，超过 40% 则可能存在瓶颈。这些区间取决于模型大小和集群拓扑：NVLink 上的小模型可能约为 5%，而 Ethernet 上的大模型可能接近 50%，也仍属预期情况。
- **桶边界**：反向传播过程中出现多次 AllReduce，每个梯度桶对应一次。

![图3.10：DDP运行的Chrome Tracing视图](../assets/original/page-181-image-01.png)

**图 3.10：一次 DDP 运行的 Chrome Tracing 视图。** 图中 `training_loop`、`forward_pass`、`backward_pass` 分别表示训练循环、前向传播和反向传播；CPU 线程行展示调用层次。下方所选事件的信息包括 Title（标题）、Category（类别）、Start（开始时间）、Wall Duration（墙钟持续时间）和 Self Time（自身时间）。原截图保留函数名、时间及线程标识。

<!-- PDF page 182 -->

### 分析计算与通信的重叠

DDP 性能的关键指标是通信是否与计算重叠。在 trace 中，应寻找通信 stream 上的 AllReduce 与计算 stream 上的反向 kernel 同时运行的情况，而不只是同一行上相邻的方框。

下面的例子只分析反向传播，以检查重叠。代码跨原 PDF 第 182–183 页：

<!-- PDF page 183 -->

```python
def analyze_ddp_overlap(model, loss):
    """分析DDP反向传播中的计算与通信重叠。"""
    rank = dist.get_rank()
    with profile(
        activities=[ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        with record_function("backward_with_ddp"):
            loss.backward()
    if rank == 0:
        # 查找AllReduce操作
        events = prof.key_averages()
        # 筛选NCCL AllReduce操作
        allreduce_ops = [e for e in events if 'nccl' in e.key.lower() and
                         'allreduce' in e.key.lower()]
        backward_ops = [e for e in events if 'backward' in e.key.lower() or
                        'gradient' in e.key.lower()]
        print("=" * 20)
        print("DDP Overlap Analysis")
        print("=" * 20)
        print(f"AllReduce operations found: {len(allreduce_ops)}")
        print(f"Backward operations found: {len(backward_ops)}")
        # 检查AllReduce是否与反向计算重叠
        total_allreduce_time = sum(e.cuda_time_total for e in allreduce_ops)
        total_backward_time = sum(e.cuda_time_total for e in backward_ops)
        print(f"\nTotal AllReduce time: {total_allreduce_time / 1000:.2f} ms")
        print(f"Total backward compute time: {total_backward_time / 1000:.2f} ms")
        # 若反向耗时远大于AllReduce耗时，则重叠有效
        if total_backward_time > total_allreduce_time * 1.5:
            print("✓ Good overlap: Computation time exceeds communication time")
            print("  This indicates AllReduce is happening concurrently with gradient computation")
        else:
            print("⚠ Limited overlap: Communication time is significant")
            print("  Consider: larger bucket size, faster interconnects, or larger models")
        # 导出trace，以便详细可视化
        prof.export_chrome_trace("ddp_overlap_trace.json")
```

> 译注：原书用汇总耗时之比判断重叠，这只能比较计算与通信的量级，不能证明二者在时间上并发；仍须按本节开头所述检查不同 stream 的时间线。代码及示例输出照录。

专门执行这一重叠分析的可运行脚本位于 `code/profile_ddp_overlap.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_overlap.py
```

Rank 0 打印 AllReduce 与反向传播的时间，并写入 `ddp_overlap_trace.json`。该脚本使用最小模型，即单个线性层，反向计算量可以忽略，因此通常会看到“Total backward compute time: 0.00 ms”和“Limited overlap”，这是预期情况。模型较大时，反向传播耗时占主导，就能看到重叠。

示例输出：

```text
DDP Overlap Analysis
=====================
AllReduce operations found: 1
Backward operations found: 1
Total AllReduce time: 1.06 ms
Total backward compute time: 0.00 ms
⚠ Limited overlap: Communication time is significant
  Consider: larger bucket size, faster interconnects, or larger models
...
```

### 多节点 DDP 性能分析

多节点训练中，需要将节点间通信与节点内通信分开分析。代码跨原 PDF 第 183–184 页：

<!-- PDF page 184 -->

```python
def profile_multi_node_ddp(model, dataloader, optimizer, criterion):
    """分析DDP，重点关注节点间与节点内通信。"""
    rank = dist.get_rank()
    local_rank = rank % torch.cuda.device_count()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        # 训练步骤
        for data, target in dataloader:
            data = data.cuda(local_rank)
            target = target.cuda(local_rank)
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            break  # 仅分析一次迭代
    if rank == 0:
        events = prof.key_averages()
        # 分析NCCL操作
        nccl_ops = [e for e in events if 'nccl' in e.key.lower()]
        print("=" * 20)
        print("Multi-Node DDP Communication Analysis")
        print("=" * 20)
        for op in nccl_ops[:10]:  # 前10个NCCL操作
            print(f"{op.key}: {op.cuda_time_total / 1000:.2f} ms")
        # 导出以便详细分析
        prof.export_chrome_trace(f"ddp_multinode_rank{rank}.json")
```

可运行脚本位于 `code/profile_ddp_multinode.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_multinode.py
```

Rank 0 打印前 10 个 NCCL 操作，并写入 `ddp_multinode_rank0.json`。

示例输出：

```text
Multi-Node DDP Communication Analysis
====================================
nccl:all_reduce: 0.18 ms
ncclKernel_AllReduce_Sum_f32_RING_LL: 0.18 ms
```

### 示例：在 CIFAR-10 上分析 ResNet50

<!-- PDF page 185 -->

要练习分析更大的模型，可以使用 `code/profile_ddp_resnet50.py`。它在 CIFAR-10 上以 DDP 运行 ResNet50，并使用 profiler 记录 5 次迭代。Rank 0 会打印一个表格，列出耗时最多的操作（按 CUDA 时间排序），并在当前工作目录导出 `resnet50_ddp_trace.json`。首次运行时，CIFAR-10 会下载到 `./data`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/profile_ddp_resnet50.py
```

在 `chrome://tracing` 或 [Perfetto UI](https://ui.perfetto.dev/) 中打开 `resnet50_ddp_trace.json`，使用与前文相同的检查清单：寻找 AllReduce 操作，检查它们是否与反向计算重叠，以及通信时间占整个训练步的比例。相比前面脚本中的最小线性模型，ResNet50 应有更多反向计算，也更容易观察到重叠。

## 优化 DDP 性能

完成性能分析并确定瓶颈后，按以下顺序优化：如果限制来自内存或有效 batch size，先使用混合精度和梯度累积；然后调优 DataLoader 并改善重叠条件，例如使用 `no_sync()`、避免反向传播中的阻塞同步；最后，当性能分析表明反向传播受通信限制时，再调整 `bucket_cap_mb`。

### 混合精度训练

混合精度（FP16 或 BF16）减少内存使用，并可提高吞吐量。PyTorch 的 Automatic Mixed Precision（AMP）提供了简单的使用方式：

```python
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
for epoch in range(10):
    for data, target in dataloader:
        optimizer.zero_grad()
        # 使用混合精度进行前向传播
        with autocast():
            output = model(data)
            loss = criterion(output, target)
        # 缩放后的反向传播
        scaler.scale(loss).backward()
        # 还原缩放并进行优化器更新
        scaler.step(optimizer)
        scaler.update()
```

GradScaler 在反向传播前缩放 loss，防止较小梯度下溢；它还检测溢出（inf 或 NaN），发现溢出时跳过优化器更新，并随时间调整缩放因子。FP16 使用 5 位指数和 10 位尾数，容易发生下溢。

<!-- PDF page 186 -->

BF16 使用与 FP32 相同的 8 位指数，以及 7 位尾数，因此更稳定，精度损失更少。训练通常优先使用 BF16；推理常用 FP16，而且可能更快。在硬件支持时，使用 BF16 的方式如下：

```python
# 使用BF16（如果支持）
with autocast(dtype=torch.bfloat16):
    output = model(data)
```

使用 DDP 时，应在用 DDP 包装模型之前创建 scaler，并在每个进程上调用 `scaler.step()` 和 `scaler.update()`。scaler 检测到溢出时，会跳过优化器更新。

### 梯度累积

梯度累积在不增加内存使用量的情况下模拟更大的 batch size：每隔若干步才更新参数，同时累积这些步骤中的梯度。模式如下：

```python
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps
    # 仅在每个窗口的最后一个micro-batch执行AllReduce
    if (i + 1) % accumulation_steps != 0:
        with model.no_sync():
            loss.backward()
    else:
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
# 若epoch结束时窗口未满，对剩余梯度更新一次
if (i + 1) % accumulation_steps != 0:
    optimizer.step()
    optimizer.zero_grad()
```

> 译注：原代码的 no_sync() 只包住 backward()，未包含前向传播；[DDP 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync)明确要求前向传播也在上下文内，否则仍会同步梯度。末尾不足一个窗口时仍按完整 accumulation_steps 缩放，也需另行核对。这里保留原代码，不将其改写成新的训练实现。

当期望的 batch size 无法放入内存、需要更大的有效 batch size 以提升训练稳定性，或数据集大小不能被每步 batch size 整除时，梯度累积很有用。DDP 中，`backward()` 默认会触发 AllReduce，因此用 `model.no_sync()` 包住中间的 micro-batch，只在每个累积窗口最后一次反向传播时执行 AllReduce。

<!-- PDF page 187 -->

否则，每次优化器更新就要付出 `accumulation_steps` 次集合通信的成本，而不是一次。

### 优化通信重叠

DDP 旨在将通信（AllReduce）与反向计算重叠，使梯度同步的全部成本不必都增加到训练步耗时中。实际能获得多少重叠，取决于训练循环和数据流水线的配置。以下三个方面值得关注。

1. **避免在反向传播中使用阻塞操作**：不要在反向传播期间调用 `synchronize()` 或其他阻塞操作。

```python
# 错误：阻塞并妨碍重叠
loss.backward()
torch.cuda.synchronize()  # 阻塞！
optimizer.step()
# 正确：让DDP处理同步
loss.backward()
optimizer.step()  # DDP自动同步
```

2. **异步加载数据**：让数据加载流水线保持忙碌。

```python
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=8,  # 并行加载数据
    pin_memory=True,  # 更快的CPU->GPU传输
    prefetch_factor=2  # 预取batch
)
```

3. **通过性能分析验证重叠**：使用 profiler 查看 AllReduce 是否与计算重叠。

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    loss.backward()
# 检查AllReduce是否与反向计算重叠
print(prof.key_averages().table())
```

<!-- PDF page 188 -->

### 调整桶大小

DDP 将梯度分组为桶，用于 AllReduce。默认桶大小为 25 MB，也可以调整：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=50  # 从默认25 MB增大
)
```

桶越大，AllReduce 调用越少，通信开销越低，但梯度要到反向传播的较晚阶段才同步。桶越小，同步开始得越早，可以改善慢速互连上的重叠，代价是更多次 AllReduce 调用。较大的桶往往适合大型模型、NVLink 等快速互连，或性能分析显示通信占主导的场景。较小的桶更适合小模型、较慢或跨节点链路，以及通信缓冲区内存受限的情况。

可以测试几个取值，例如 10、25、50、100 MB，各运行一小段训练并比较吞吐量，以选择合适的值。默认的 25 MB 对大多数配置而言是合理起点。

```python
bucket_sizes = [10, 25, 50, 100]  # MB
for bucket_size in bucket_sizes:
    model = DDP(model, device_ids=[local_rank], bucket_cap_mb=bucket_size)
    # 训练若干次迭代
    # 测量吞吐量
    # 记录结果
```

### 查找未使用参数

默认情况下，DDP 假设所有参数都会获得梯度。如果某些参数没有梯度，例如条件模型中的参数，DDP 就会挂起，等待永远不会出现的梯度。

启用 `find_unused_parameters=True`：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    find_unused_parameters=True  # 较慢，但可处理未使用参数
)
```

<!-- PDF page 189 -->

设置 `find_unused_parameters=True` 会增加开销，因为 DDP 必须遍历计算图，确定哪些参数收到梯度。因此，最好只在模型确实存在未使用参数时启用。若能组织模型，使所有参数都获得梯度，就可以避免这种开销；对于条件模型，可能需要调整模型结构。

### 静态图优化

计算图在不同迭代间保持不变时，将 `static_graph` 设置为 `True`，可让 DDP 优化通信：

```python
model = DDP(
    model,
    device_ids=[local_rank],
    static_graph=True  # 图结构固定
)
```

使用 `static_graph=True` 时，DDP 假设已使用和未使用的参数集合固定，并且每次迭代的图结构相同，从而可以相应地优化通信模式。这自然适用于没有条件逻辑的模型，也适用于已经验证计算图固定的其他模型。训练若干次迭代后，可以通过 DDP 的内部日志检查某个模型是否适合启用静态图：

```python
# 训练若干次迭代之后
ddp_logging_data = model._get_ddp_logging_data()
can_set_static_graph = ddp_logging_data.get("can_set_static_graph", False)
if can_set_static_graph:
    print("Can enable static_graph=True")
```

## 保存检查点并恢复分布式作业

优化 DDP 训练之后，还需要定期保存进度。长时间训练任务需要检查点；使用 DDP 时，必须正确保存和恢复模型状态、优化器状态及随机数生成器状态。下面的模式只在 rank 0 调用 `torch.save`，适合复制式 DDP 权重。规模进一步增大时，将完整状态汇集到一个 rank 会形成写入瓶颈。对于并行分片保存，PyTorch 提供 `torch.distributed.checkpoint`（DCP），由每个 rank 写入自己的分片，详见第 4 章。

<!-- PDF page 190 -->

### 保存检查点

只有 rank 0 应写入检查点，以避免竞态条件：

```python
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    rank = dist.get_rank()
    if rank == 0:
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),  # 注意.module
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss,
        }
        # 使用AMP时也保存scaler状态
        if scaler is not None:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        torch.save(checkpoint, filepath)
        print(f'Checkpoint saved: {filepath}')
    # 所有进程等待rank 0完成
    dist.barrier()
```

保存 DDP 模型状态时，必须使用底层模块的 `model.module.state_dict()`，而不是 DDP 包装器本身的 `model.state_dict()`，因为 DDP 包装器通过 `.module` 属性暴露实际模型。

> 译注：上述 save_checkpoint 使用了函数参数中未提供的 scaler，依赖外部变量；后续加载示例以全局 rank 作为 CUDA 设备号，在多节点布局下与前文的 LOCAL_RANK 规则不一致。代码按原书保留。

### 加载检查点

每个进程加载相同的检查点文件，使所有副本从相同状态恢复。代码跨原 PDF 第 190–191 页：

<!-- PDF page 191 -->

```python
def load_checkpoint(model, optimizer, filepath, scaler=None):
    rank = dist.get_rank()
    # 所有进程从同一个文件加载
    checkpoint = torch.load(filepath, map_location=f'cuda:{rank}')
    # 加载模型状态
    model.module.load_state_dict(checkpoint['model_state_dict'])
    # 加载优化器状态
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    # 使用AMP时加载scaler状态
    if scaler is not None and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_loss = checkpoint['loss']
    if rank == 0:
        print(f'Checkpoint loaded: {filepath}')
        print(f'Resuming from epoch {start_epoch}')
    return start_epoch, best_loss
```

### 保存 RNG 状态以实现可复现恢复

要实现完全可复现的恢复，需要保存和还原随机数生成器状态，包括 PyTorch、CUDA，以及可选的 Python 和 NumPy。下面将 RNG 状态存入检查点：

```python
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
        # 如果使用Python和NumPy的RNG，也保存它们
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
    # 恢复RNG状态
    torch.set_rng_state(checkpoint['rng_state'])
    torch.cuda.set_rng_state_all(checkpoint['cuda_rng_state'])
    import random
    import numpy as np
    random.setstate(checkpoint['python_rng_state'])
    np.random.set_state(checkpoint['numpy_rng_state'])
    return checkpoint['epoch']
```

> 译注：上述 RNG 检查点只保存 rank 0 的状态，不能据此保证恢复每个 rank 原有的独立随机数序列。map_location 又将张量映射到 CUDA，CPU RNG 状态的恢复也需核对。此处保留原书示例，不代表已验证完全可复现的恢复。

<!-- PDF page 192 -->

### 原子检查点

如果进程在写入时崩溃，只写入部分内容的文件可能损坏检查点。原子写入先写临时文件，再重命名为最终路径，确保磁盘上的检查点要么完整，要么不存在：

```python
import os
import tempfile

def save_checkpoint_atomic(model, optimizer, epoch, filepath):
    rank = dist.get_rank()
    if rank == 0:
        # 先写临时文件
        temp_file = filepath + '.tmp'
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint, temp_file)
        # 原子重命名
        os.rename(temp_file, filepath)
        print(f'Checkpoint saved: {filepath}')
    dist.barrier()
```

### 检查点最佳实践

应定期写入检查点，例如每 N 个 epoch 或每 N 次迭代保存一次，并保留多个检查点，而不是反复覆盖同一个文件。只有 rank 0 应写入存储，以避免竞态条件；完成后，通过 `dist.barrier()` 确保所有进程看到检查点，再继续训练。定期验证检查点可以正确加载，能够避免在恢复训练或故障恢复时遇到意外。

这些检查点模式——仅 rank 0 写入、barrier、原子保存和启动时加载——也会用于容错与弹性训练，在这些场景下 worker 可能因故障而重启，参见“弹性数据并行”。

至此，我们已介绍 DDP 配置、调试、性能分析、优化和检查点的基本内容。接下来探讨 DDP 为特殊使用场景提供的一些高级功能。

<!-- PDF page 193 -->

## DDP 高级功能

DDP 为特殊使用场景提供了多种高级功能：梯度钩子、通信钩子，以及用于不均衡输入的 `join()`。当需要自定义梯度同步或处理边界情况时，这些功能可以让你精细控制 DDP 的行为。

### 梯度钩子

可以在参数上注册钩子，在反向传播期间检查或修改梯度。钩子接收梯度张量，并且必须返回一个梯度，可以是原梯度，也可以是修改后的梯度。由于模型由 DDP 包装，应通过 `model.module.*` 访问参数：

```python
def gradient_hook(grad):
    # 检查或修改梯度
    print(f'Gradient norm: {grad.norm().item()}')
    return grad  # 必须返回梯度
# 在参数上注册钩子
model.module.fc.weight.register_hook(gradient_hook)
```

运行一个小示例：

```bash
torchrun --nproc_per_node=2 code/ddp_gradient_hook.py
```

会产生类似输出：

```text
  [rank 0] gradient norm: 5.7640
Gradient hook ran during backward.
```

这类钩子通常用于裁剪梯度、在训练期间记录或监控梯度范数，或在优化器更新权重之前，对各参数应用其他修改。

### 通信钩子

通信钩子用自定义逻辑替换 DDP 默认的梯度同步。每个桶调用一次钩子；钩子接收桶的缓冲区，执行所需的归约或变换，并且必须返回一个 future，该 future 完成后提供可能经过修改的张量，使 DDP 能够继续。注册一个执行普通 AllReduce 的钩子如下，代码跨原 PDF 第 193–194 页：

<!-- PDF page 194 -->

```python
def allreduce_hook(state, bucket):
    """对梯度桶执行AllReduce的自定义钩子。"""
    tensor = bucket.buffer()
    # 自定义AllReduce，例如结合压缩
    dist.all_reduce(tensor, async_op=False)
    # 返回future，这是DDP要求的返回形式
    fut = torch.futures.Future()
    fut.set_result(tensor)
    return fut
# 注册钩子
model.register_comm_hook(state=None, hook=allreduce_hook)
```

> 译注：该钩子只做 SUM，没有除以 world_size，结果不同于本章前文所述默认 DDP 的平均梯度。自定义通信钩子不会自动替使用者完成这一步，参见 [DDP 通信钩子说明](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.register_comm_hook)。原代码保持不变。

可运行示例位于 `code/ddp_comm_hook.py`。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/ddp_comm_hook.py
```

每个桶被归约时，钩子内部会打印输出，例如：

```text
  [rank 0] comm hook: AllReduce on bucket (numel=2048)
  [rank 0] comm hook: AllReduce on bucket (numel=1024)
  [rank 0] comm hook: AllReduce on bucket (numel=64)
```

典型应用包括梯度压缩，例如量化或稀疏化、自定义归约操作，以及梯度过滤。通信钩子属于高级功能：错误实现可能破坏 DDP 或导致训练错误，因此最好在充分理解同步语义后再使用。

### 使用 join() 处理不均衡输入

不同进程拥有不同数量的数据，即输入不均衡时，某些 rank 会比其他 rank 提前完成迭代；剩余进程仍在集合通信中等待，导致 DDP 挂起。`join()` 上下文管理器通过让提前完成的进程参与占位 AllReduce 操作，保持它们与仍在训练的 rank 同步，从而避免这个问题。用 `model.join()` 包裹训练循环，代码跨原 PDF 第 194–195 页：

<!-- PDF page 195 -->

```python
from torch.nn.parallel import DistributedDataParallel as DDP
model = DDP(model, device_ids=[local_rank])
# 用join()包裹训练循环
with model.join():
    for data, target in dataloader:
        # 训练步骤
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
```

可运行示例位于 `code/ddp_join_demo.py`：rank 0 有两个 batch，rank 1 有三个，因此如果没有 `join()`，rank 0 提前完成时，运行就会挂起。从本章目录运行：

```bash
torchrun --nproc_per_node=2 code/ddp_join_demo.py
```

示例输出：

```text
Running with join(): rank 0 has 2 batches, rank 1 has 3 batches.
  [rank 0] step 1 done.
  [rank 0] step 2 done.
join() demo finished (no hang).
```

Rank 0 完成自己的两步后，会为 rank 1 的第三步参与占位 AllReduce，之后双方才退出。

当数据集大小无法被 `batch size × world_size` 整除、不同进程的数据集大小不同，或使用动态批处理时，适合使用 `join()`。

## 最佳实践与常见模式

以下实践有助于保持 DDP 训练的可靠性和效率：验证顺序、启动方式选择、可复现性、数据加载、性能分析及检查点。

**始终先验证单进程。** 扩展到多张 GPU 之前，应先验证单 GPU 训练：

```bash
# 先测试不使用DDP的情况
CUDA_VISIBLE_DEVICES=0 python code/train_ddp_multi_mini.py
# 再测试单进程DDP
torchrun --nproc_per_node=1 code/train_ddp_multi_mini.py
# 然后扩大规模
torchrun --nproc_per_node=4 code/train_ddp_multi_mini.py
```

**使用 torchrun 启动。** torchrun 是推荐的启动器：它负责进程创建和清理、设置必需的环境变量，例如 `RANK`、`LOCAL_RANK` 和 `WORLD_SIZE`；相较手动创建进程，能提供更清晰的错误消息，并在需要重启时支持弹性训练。

<!-- PDF page 196 -->

只有启动器无法满足特定部署或调度要求时，才需要手动创建进程。

**设置种子以实现可复现性。** 所有进程都应设置随机种子：

```python
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
set_seed(42)  # setup()之后、创建模型之前
```

**先分析性能，再优化。** 猜测哪里慢并不可靠，性能分析能够识别瓶颈：

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    # 训练步骤
    pass
print(prof.key_averages().table(sort_by="cuda_time_total"))
```

**监测 GPU 利用率。** 可以使用 `watch -n 1 nvidia-smi` 或 dstat 等工具实时观察 GPU 利用率：

```bash
# 实时监测
watch -n 1 nvidia-smi
# 或使用dstat
dstat -cdngy
```

利用率低往往表明存在数据加载或通信瓶颈。

**使用混合精度。** 对大多数训练而言，混合精度（FP16/BF16）可以减少内存使用，且只需极少的代码修改，吞吐量就往往可以翻倍。除非有明确理由不使用，否则值得启用。

**保留检查点。** 长时间训练作业经常会失败；应定期保存检查点，并测试加载过程。

**尽早测试多节点。** 多节点训练与单节点有不同的故障模式，例如网络问题、硬件差异。如果计划使用多节点，应尽早测试。

<!-- PDF page 197 -->

## 弹性数据并行

弹性数据并行为数据并行训练增加了容错能力和可选的弹性能力。在标准 DDP 中，单个节点或进程发生故障，会使整个作业失败。对于在共享或可抢占集群上运行很长时间、乃至数天的训练，通常无法承受这样的结果：你希望运行能够从故障中恢复，在某些环境下，还希望随着节点加入或离开而增减 worker 数量。弹性数据并行通过在 DDP 原有的梯度同步逻辑外增加进程管理与容错层，满足这些需求。

在 PyTorch 中，这一进程层内置于 torchrun。它启动并监控 worker 进程、检测崩溃，并重新执行称为 rendezvous（会合）的协调步骤，使新的 worker 组得以形成，节点数可以与原来相同，也可以不同。梯度同步仍由各 worker 内的 DDP 执行；弹性层不实现 AllReduce，也不实现任何训练逻辑，它只管理进程生命周期和恢复。因此，实际上的弹性数据并行，是 DDP 的梯度同步加上启用后由 torchrun 提供的容错进程管理。

你仍使用之前的工具 torchrun 启动。不指定任何弹性或会合选项时，它作为静态启动器运行，作业就是普通 DDP。添加 `--max-restarts`、`--rdzv-id`、`--rdzv-backend`、`--rdzv-endpoint`，并可选地使用 `--nnodes=MIN:MAX` 这样的节点范围，就会启用容错或弹性能力。如果某个 rank 崩溃，启动器停止所有 worker，重新会合，重新创建 worker 组，再次调用训练脚本。如果脚本会加载和保存检查点，训练就能从上次保存的状态继续；DDP 本身并不知道发生了重启。

两种模式分别为：**容错模式**，节点数固定，worker 最多重启 `--max-restarts` 次，world size 不变；**弹性模式**，使用 `--nnodes=MIN:MAX`，允许节点离开或加入，world size 可在重新运行时变化。完整 API、启动选项和实现细节参见官方 Torch Distributed Elastic（TDE）文档。[1]

### 弹性训练如何工作

Worker 通过 rendezvous 组成组。各节点联系会合端点，例如运行 c10d 后端的主机和端口，并等待参与者达到要求数量；弹性作业允许数量处于 MIN 与 MAX 之间。会合完成后，各进程获得全局 `RANK` 和 `WORLD_SIZE`。这些值可能在重启或成员变化后改变，因此训练脚本不应将相关假设硬编码。World size 改变时，有效全局 batch size 也会改变，即每 rank 的 batch 乘以 world size，从而改变梯度噪声和按步数执行的学习率调度。调整规模后立即出现的 loss 尖峰，往往来自这种训练动态变化，而不是 DDP 的 bug。

<!-- PDF page 198 -->

每个节点运行一个 elastic agent，负责启动和监控本地 worker、参与会合，并在节点失败或离开时重启 worker 组。Agent 停止所有 worker，执行新一轮会合，再重新启动。各 agent 通过 rendezvous backend 协调。c10d 后端使用 TCP store，无须额外服务；传入 `--rdzv-backend=c10d` 和 `--rdzv-endpoint=host:port` 即可，默认端口为 29400。etcd 和 etcd-v2 后端使用 etcd server，且必须启用 v2 API。应优先使用 etcd-v2，因为 etcd 后端属于旧实现，将来可能移除。

### 启动弹性训练

在每个节点运行相同的 torchrun 命令，也可以交由作业调度器完成。在单节点上，将会合端点设置为 localhost，即可按下面的命令运行容错训练：

```bash
torchrun --nnodes=1 --nproc_per_node=2 --max_restarts=2 \
    --rdzv_id=elastic_one_node --rdzv_backend=c10d \
    --rdzv_endpoint=127.0.0.1:29400 \
    code/train_elastic_checkpoint.py
```

每张 GPU 启动一个进程。如果某个进程失败，启动器最多重启整个组 `--max_restarts` 次。`train_elastic_checkpoint.py` 会加载和保存检查点，使训练在重启后从上次保存的 epoch 继续。

多节点弹性训练配置为 2–4 个节点、每节点两张 GPU、最多重启三次时，在每个节点上运行相同命令，并将端点替换为主节点的主机名或 IP：

```bash
torchrun --nnodes=2:4 --nproc_per_node=2 --max_restarts=3 \
    --rdzv_id=my_job --rdzv_backend=c10d \
    --rdzv_endpoint=MASTER_HOST:29400 \
    code/train_elastic_checkpoint.py
```

所有节点的 `--rdzv_id` 必须相同；`--rdzv_endpoint` 是 c10d store 所在主节点的主机名和端口。如果需要固定节点数的容错模式，而不需要弹性，将 `--nnodes=2:4` 改为 `--nnodes=2`。

只有训练脚本保存检查点，才能在重启后保留进度：启动时加载已有的最新检查点，然后训练并定期保存，例如每个 epoch 保存一次。只有 rank 0 应写入；先写临时文件，再重命名，实现原子写入，参见本章前面的检查点部分。上述命令使用的 `code/train_elastic_checkpoint.py` 遵循这一模式。当 worker 失败时，为获得更清晰的错误摘要，包括 traceback，可以用 `torch.distributed.elastic.multiprocessing.errors` 中的 `@record` 装饰入口函数。[2]

<!-- PDF page 199 -->

### 何时使用弹性训练

弹性或容错训练适合以下情况：训练持续数天或数周，无法承受单节点故障导致全部进度丢失；集群不可靠或由多方共享，节点故障或抢占频繁；或者需要在运行期间增减节点数，最后一种情况仅适用于弹性模式。对于短作业，或稳定的专用集群，普通 torchrun 配合标准 DDP 更简单，而且通常足够。

## 完整示例：DDP 与 Transformer

`code/train_transformer_ddp.py` 将 DDP 配置、配合 `set_epoch()` 的 DistributedSampler、混合精度（autocast 与 GradScaler），以及由 rank 0 每个 epoch 保存检查点的逻辑组合起来，使用一个小型 GPT 风格 Transformer，包括 embedding、位置编码、Transformer block 和下一 token 预测。它使用随机 token ID 组成的模拟数据集，因此无须下载真实数据即可运行；换成真实数据集后，同样的连接方式依然适用。要尝试真实数据，可以接入已经 tokenization 的语料，例如 NanoGPT[3] 的数据流水线、C4 或 OpenWebText 等公开数据集的一小部分，或任何返回整数 token 序列的 Dataset。

从本章目录启动脚本：

```bash
torchrun --nproc_per_node=8 code/train_transformer_ddp.py
```

脚本中的模拟数据集或模型可以替换为真实数据或更大的模型架构，DDP、AMP 和检查点逻辑不变。这种模式——单一入口、torchrun 启动、训练循环加载和保存检查点——能够扩展到大量 GPU，并支持故障恢复，也可以直接应用于生产工作负载。

## 小结

DDP 是 PyTorch 分布式训练的基础。本章介绍了 DDP 的内部工作机制、单节点与多节点配置、常见问题调试、性能分析与优化，以及检查点、异步训练、弹性扩展等高级场景的处理方法。

<!-- PDF page 200 -->

理解 DDP 的工作方式——梯度同步、分桶和重叠——有助于编写高效的训练代码，并在出现问题时进行调试。本章探讨的核心概念包括：

- **梯度同步**：DDP 使用 AllReduce 聚合所有进程的梯度，确保模型一致性。
- **计算与通信重叠**：DDP 将梯度同步与计算重叠，以隐藏通信延迟。
- **进程管理**：使用 torchrun 启动并管理 DDP 进程。
- **数据分片**：使用 DistributedSampler，确保各进程看到不同的数据。
- **性能优化**：性能分析、混合精度、梯度累积、改善重叠条件和调节桶大小。
- **容错**：为长时间作业使用检查点和弹性训练。

DDP 成熟且经过充分优化，适合大多数分布式训练场景。不过，对于单张 GPU 无法容纳的超大模型，需要采用超越 DDP 的技术，例如下一章介绍的 FSDP（Fully Sharded Data Parallel）。FSDP 通过在 GPU 之间分片模型参数扩展 DDP，使超过任意单张 GPU 显存容量的模型也能够训练。

## 代码摘要

- `torch.distributed.init_process_group()`：初始化用于分布式通信的进程组。
- `DistributedDataParallel`：PyTorch 数据并行分布式训练包装器。
- `DistributedSampler`：在多个进程间划分数据集的采样器。
- `torch.distributed.all_reduce()`：对所有 rank 的张量求和的集合通信操作。
- `torch.distributed.barrier()`：同步组内所有进程。
- `torch.distributed.get_rank()`：获取当前进程的 rank。
- `torch.distributed.get_world_size()`：获取进程总数。
- `torchrun`：PyTorch 分布式训练启动器。
- `torch.nn.parallel.DistributedDataParallel`：DDP 包装类。
- `torch.distributed.destroy_process_group()`：清理进程组。

<!-- PDF page 201 -->

## 参考资料

1. <https://docs.pytorch.org/docs/stable/distributed.elastic.html>
2. PyTorch Elastic 错误处理文档：<https://pytorch.org/docs/stable/elastic/errors.html>
3. <https://github.com/karpathy/nanoGPT>

## 练习

### 实现手动梯度同步

使用 `torch.distributed` 原语手动实现梯度同步，以理解 DDP 内部的工作方式。

要求：

- 函数签名：

```python
def sync_gradients(model: nn.Module, world_size: int) -> None:
    """使用AllReduce在所有rank间同步梯度。"""
    pass
```

- 遍历模型中所有 `requires_grad=True` 的参数。
- 使用 `dist.all_reduce()` 和 `ReduceOp.SUM` 对梯度求和。
- 除以 `world_size` 得到平均值。
- 处理梯度为 `None` 的参数，跳过它们。

测试你的实现，代码跨原 PDF 第 201–202 页：

<!-- PDF page 202 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist

# 简单模型
model = nn.Linear(100, 10).cuda()
# 前向与反向传播
x = torch.randn(32, 100).cuda()
y = torch.randn(32, 10).cuda()
loss = nn.MSELoss()(model(x), y)
loss.backward()
# 手动同步梯度
sync_gradients(model, world_size=dist.get_world_size())
# 验证：所有rank上的梯度应相同
print(f"Rank {dist.get_rank()}: weight grad sum = {model.weight.grad.sum().item():.4f}")
```

### 比较 DP 与 DDP 的性能

编写基准测试脚本，比较 DataParallel（DP）与 DistributedDataParallel（DDP）的性能。

要求：

- 创建 ResNet-50 模型用于基准测试。
- 分别实现 DP 和 DDP 的训练循环。
- 测量吞吐量（样本／秒）、每个设备的 GPU 显存使用量，以及 GPU 利用率百分比。
- 在硬件可用时，分别使用 2、4、8 张 GPU 运行。
- 绘制扩展效率：`efficiency = (N_gpu * throughput_N) / (1 * throughput_1)`。

测试你的实现，代码跨原 PDF 第 202–203 页：

<!-- PDF page 203 -->

```python
import torch
import torch.nn as nn
from torchvision.models import resnet50
import time

def benchmark_dp(model, batch_size, num_iterations):
    """对DataParallel进行基准测试。"""
    model = nn.DataParallel(model)
    # ……训练循环
    return throughput

def benchmark_ddp(model, batch_size, num_iterations, rank, world_size):
    """对DistributedDataParallel进行基准测试。"""
    model = DDP(model, device_ids=[rank])
    # ……训练循环
    return throughput

# 比较结果
dp_throughput = benchmark_dp(resnet50().cuda(), batch_size=64, num_iterations=100)
ddp_throughput = benchmark_ddp(resnet50().cuda(), batch_size=64,
                             num_iterations=100, rank, world_size)
print(f"DP throughput: {dp_throughput:.1f} samples/sec")
print(f"DDP throughput: {ddp_throughput:.1f} samples/sec")
print(f"DDP speedup: {ddp_throughput/dp_throughput:.2f}x")
```

> 译注：原书 `benchmark_ddp` 调用在关键字参数之后又使用位置参数，存在 Python 语法错误；这里保留原式并标明。训练循环和 `throughput` 的计算也由原书省略，仍需读者完成。原题的扩展效率公式同样照录，不能未经核对就与前文的效率定义混用。

### 实现梯度分桶

实现 DDP 梯度分桶的简化版本，以理解通信优化。

要求：

- 类签名：

```python
class GradientBucketer:
    def __init__(self, model: nn.Module, bucket_size_mb: float = 25.0):
        """使用模型和桶大小初始化分桶器。"""
        pass

    def create_buckets(self) -> list[list[nn.Parameter]]:
        """按大小将参数分组到桶中。"""
        pass

    def sync_bucket(self, bucket: list[nn.Parameter]) -> None:
        """同步一个桶的梯度。"""
        pass

    def sync_all(self) -> None:
        """按逆序同步所有桶。"""
        pass
```

- 将参数分组到大小约为 `bucket_size_mb` MB 的桶中。
- 展平每个桶内的梯度，以便高效执行 AllReduce。

<!-- PDF page 204 -->

- 按逆序同步桶，即像 DDP 一样先处理最后一层。
- 测量并报告每个桶的通信时间。

测试你的实现：

```python
from torchvision.models import resnet50
model = resnet50().cuda()
bucketer = GradientBucketer(model, bucket_size_mb=25.0)
# 显示桶结构
buckets = bucketer.create_buckets()
for i, bucket in enumerate(buckets):
    size_mb = sum(p.numel() * 4 / 1e6 for p in bucket)
    print(f"Bucket {i}: {len(bucket)} params, {size_mb:.1f} MB")
# 前向/反向传播
x = torch.randn(32, 3, 224, 224).cuda()
loss = model(x).sum()
loss.backward()
# 同步并计时
import time
start = time.time()
bucketer.sync_all()
print(f"Total sync time: {(time.time() - start) * 1000:.1f} ms")
```

### 实现容错 DDP 训练

创建一个支持检查点和故障自动恢复的训练脚本。

要求：

- 定期保存检查点，每 N 步一次。
- 检查点应包含模型 state dict、优化器 state dict、学习率调度器状态、当前 epoch 和 step，以及 torch、NumPy、Python 的随机状态。
- 实现从最新检查点自动恢复。

<!-- PDF page 205 -->

- 由 rank 0 保存，并使用 barrier 同步。
- 通过终止并重新启动训练来测试恢复。

测试你的实现：

```python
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
        """保存检查点，仅由rank 0执行。"""
        pass

    def load_checkpoint(self) -> bool:
        """若有最新检查点则加载；已加载时返回True。"""
        pass

    def train_step(self, batch):
        """执行一个训练步骤，并定期保存检查点。"""
        pass

# 用法
trainer = FaultTolerantTrainer(model, optimizer, "./checkpoints")
if trainer.load_checkpoint():
    print(f"Resumed from step {trainer.step}")
for epoch in range(trainer.epoch, num_epochs):
    for batch in dataloader:
        trainer.train_step(batch)
```

### 使用 NCCL 分析通信模式

编写一个脚本，对 DDP 训练期间的 NCCL 通信模式进行性能分析。

<!-- PDF page 206 -->

要求：

- 使用 `torch.cuda.Event` 测量通信时间。
- 分析不同的集合通信操作：AllReduce（梯度同步）、Broadcast（参数同步），以及使用时的 AllGather。
- 测量带宽利用情况：`bandwidth = data_size / time`。
- 与理论峰值带宽比较。
- 生成展示通信瓶颈的报告。

测试你的实现，代码跨原 PDF 第 206–207 页：

<!-- PDF page 207 -->

```python
import torch
import torch.distributed as dist

def profile_allreduce(tensor_size_mb: float, num_iterations: int = 10):
    """分析AllReduce性能。"""
    tensor = torch.randn(int(tensor_size_mb * 1e6 / 4)).cuda()
    # 预热
    for _ in range(3):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    # 性能分析
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(num_iterations):
        dist.all_reduce(tensor)
    end.record()
    torch.cuda.synchronize()
    time_ms = start.elapsed_time(end) / num_iterations
    bandwidth_gbps = (tensor_size_mb * 2 / 1000) / (time_ms / 1000)  # Ring AllReduce：2倍数据量
    return time_ms, bandwidth_gbps

# 测试不同大小
for size_mb in [1, 10, 100, 500]:
    time_ms, bw = profile_allreduce(size_mb)
    print(f"Size: {size_mb:4d} MB, Time: {time_ms:6.2f} ms, Bandwidth: {bw:.1f} GB/s")
```

> 译注：上述带宽计算照录原书，使用了“2 倍数据量”近似；前文给出的 ring 传输系数为 2·(N−1)/N，两者不可在有限 rank 数时直接等同。变量名 bandwidth_gbps 与输出 GB/s 的大小写也有差异，阅读时应以实际计算单位为准。

## 预期学习成果

完成这些练习后，你应该能够：

- 从底层理解梯度同步的工作方式。
- 比较 DP 和 DDP 的性能特点。
- 实现梯度分桶，优化通信。
- 构建容错分布式训练系统。
- 分析 NCCL 的通信模式和性能。
- 识别并解决 DDP 训练中的通信瓶颈。

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按页面步骤操作。

![原书资源解锁二维码](../assets/original/page-207-image-01.png)

![立即解锁（UNLOCK NOW）](../assets/original/page-207-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

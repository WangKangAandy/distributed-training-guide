<!-- PDF page 254 -->

# 第 5 章 使用 DeepSpeed 与 Megatron：超越状态分片

*为超大模型扩展内存容量并对计算进行分片*

> 未来已来，只是分布得还不均匀。
>
> ——作家 William Gibson

## 超越状态分片

上一章，我们探讨了 FSDP——PyTorch 将参数、梯度和优化器状态分片到多张 GPU 上的方法。FSDP2 的完全分片在功能上等同于 DeepSpeed 的 ZeRO Stage 3[1]：两者都通过确保每张 GPU 只持有训练状态的 1/N 来消除内存冗余。

状态分片解决了内存问题，却没有改变计算的执行方式。每张 GPU 仍然在相同的模型架构上执行相同的运算，只是处理不同的数据批次。对于最大的模型（参数量超过 100B），这就会成为限制：单个层可能太大，无法在单张 GPU 上高效执行；或者模型太深，即使使用检查点技术，内存也容纳不下激活值。

这正是 Megatron 发挥作用的地方[2]。Megatron 的张量并行将大型矩阵运算拆分到多张 GPU 上，而流水线并行则沿深度维度对模型进行分片。这些技术对计算本身进行分片，而不仅仅是训练状态。它们对于训练前沿模型至关重要，至今仍是 NVIDIA、Meta 等机构大规模训练基础设施的骨干。

<!-- PDF page 255 -->

我们将首先介绍 DeepSpeed ZeRO。完整了解 ZeRO 家族（阶段 1–3、卸载、ZeRO++）很有必要，因为许多代码库仍在使用它。不过，本章真正的重点是 Megatron 风格的并行：张量并行、流水线并行，以及它们如何与状态分片结合，形成多维并行。

![图 5.1：ZeRO 各阶段对比：DDP 与 ZeRO-1/2/3](../assets/original/page-255-image-01.png)

*图 5.1：ZeRO 各阶段对比：DDP 与 ZeRO-1/2/3。图中文字：DDP (Baseline)＝DDP（基线）；Params／P＝参数；Grads／G＝梯度；Optim／Optimizer／O＝优化器状态；smaller = sharded＝块越小，表示已分片。R0、R1 表示两个 rank。*

图 5.1 展示了 DDP 和各个 ZeRO 阶段在两个 rank（R0–R1）上的内存布局。每一行代表一张 GPU，三个彩色块表示该 GPU 存储的内容：P（参数，蓝色）、G（梯度，红色）和 O（优化器状态，绿色）。在 DDP 中，所有块都是完整宽度，因为每张 GPU 都持有所有内容的完整副本，这正是我们要消除的内存冗余。ZeRO-1 保留参数和梯度的副本，但对优化器状态进行分片（注意较小的 O 块）。ZeRO-2 进一步对梯度进行分片，因此 G 和 O 块都缩小了。ZeRO-3 则对全部三个组成部分进行分片：使用 2 张 GPU 时，每个块都变为原来的一半。从左到右的变化直观展示了每个阶段如何减少每张 GPU 的内存用量，代价是在需要时重建完整张量所需的通信增加。

## ZeRO 阶段 1：优化器状态分区

回顾上一章的内存构成：对于使用 Adam 的模型，优化器状态占据了内存用量的大头。每个参数需要将动量和方差存储为两个 FP32 副本，总计每个参数 8 字节。一个 7B 参数模型仅优化器状态就需要 56GB。混合精度训练还保留一份 FP32 主权重副本（每个参数再增加 4 字节），因此完整的优化器侧内存开销更接近 12 字节；本章后面的 70B 示例将采用这种计算口径。在 DDP 中，每张 GPU 都持有这些状态的完整副本，造成了巨大的浪费。

ZeRO-1 的思路很直接：既然每张 GPU 最终只更新分配给自己的那部分参数，为什么还要存储完整的优化器状态？使用 2 张 GPU 时，每张只存储一半的优化器状态。前向和反向传播照常进行；梯度同步之后，每张 GPU 只使用自己的本地优化器状态来更新相应的参数分片。56GB 的优化器状态分摊到 2 张 GPU 上，每张 GPU 的负担便降为 28GB。

<!-- PDF page 256 -->

PyTorch 原生 DDP 只需少量设置，而 DeepSpeed 使用配置字典（或 JSON 文件）控制所有训练设置，包括优化器、精度、ZeRO 阶段等。为了便于移植，示例启用了 FP16；在 Hopper 及更新的 GPU 上，BF16 通常是更好的默认选择（动态范围更大，无需损失缩放）。将配置传入 `deepspeed.initialize()`，它会返回一个包装后的模型引擎，自动处理分布式训练：

```python
import deepspeed

ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {"stage": 1}  # 启用 ZeRO-1
}

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=ds_config
)

# 训练循环使用 model_engine，而不是 model
for batch in dataloader:
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()
```

与 DDP 的关键区别在于：DeepSpeed 根据你的配置构建优化器，而不会使用你此前可能单独创建的 `torch.optim.Adam(...)`；那个外部优化器会被忽略。`model_engine` 包装你的模型，并提供 `backward()` 和 `step()` 方法。

ZeRO-1 适用于模型本身能装入 GPU 显存、但加上优化器状态就会超出容量的场景。它对训练循环的修改很少，也最容易调试，因此是从 DDP 迁移到 ZeRO 时很自然的第一步。

要体验 DeepSpeed API，可以运行这个最小示例：

```bash
pip install deepspeed
# 单张 GPU（用于熟悉 API）
deepspeed --num_gpus=1 code/zero_minimal.py --zero_stage 1
```

<!-- PDF page 257 -->

```bash
# 多张 GPU（观察实际的分片收益）
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
```

你应该看到类似以下的输出：

```text
ZeRO Stage 1 Demo
Model: 5,248,000 parameters
...
Step 1/10, Loss: 1.0342, Peak Memory: 1.06 GB
...
ZeRO Stage 1 training complete!
Final peak memory: 1.10 GB
```

只有一张 GPU 时，分片的效果有限（毕竟只有一个分区）。使用 2 张 GPU 时，每张 GPU 只存储一半的优化器状态，你会观察到单卡内存用量降低。

## ZeRO 阶段 2：优化器状态和梯度分区

ZeRO-1 对优化器状态进行分片，但梯度仍然完整复制。对于一个 7B 模型，这意味着每张 GPU 上仍驻留着 14GB 的梯度（FP16）。ZeRO-2 更进一步：也对梯度进行分片。

关键在于，梯度和优化器状态一样，只对每张 GPU 负责更新的那些参数才有必要。在反向传播期间，ZeRO-2 不使用 `all_reduce`（它让每张 GPU 都获得完整的平均梯度），而是使用 `reduce_scatter`：每张 GPU 只接收分配给自己的平均梯度切片。其余部分立即丢弃，随着计算进行释放内存。

使用 2 张 GPU 时，每张现在持有：完整参数 + 一半梯度 + 一半优化器状态。对于我们的 7B 模型，每张 GPU 的梯度内存从 14GB 降至 7GB。

配置中增加了桶大小参数，用来控制通信之前如何将梯度合并成批：

<!-- PDF page 258 -->

<!-- 以下代码或输出跨原 PDF 第 257–258 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "allgather_bucket_size": 5e8,
        "reduce_bucket_size": 5e8
    }
}
```

较大的桶可以摊薄每次集合通信操作的开销，从而提高通信效率，但会使用更多内存。默认的 5 亿个元素适合大多数情况。

要对比 ZeRO-1 和 ZeRO-2：

```bash
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 2
```

当梯度内存成为瓶颈，而你又希望保留参数副本以加快前向传播时，ZeRO-2 是一个不错的选择。

## ZeRO 阶段 3：完全分片（类似 FSDP）

ZeRO-2 仍在每张 GPU 上保留参数副本。对于一个 7B 模型，这意味着 14GB（FP16）的参数在所有 rank 上重复存储。ZeRO-3 通过进一步对参数进行分片，消除了最后这部分冗余：现在每个组成部分（参数、梯度、优化器状态）都被分布式存储。

这在功能上等同于 PyTorch FSDP。每张 GPU 只持有所有内容的 1/N。对于运行在 2 张 GPU 上的 7B 模型，每张 GPU 的内存为：7GB 参数 + 7GB 梯度 + 28GB 优化器状态 = 42GB，而 DDP 为 14GB + 14GB + 56GB = 84GB。

代价是通信。由于参数现在已经分片，每一层在前向计算之前都需要执行一次 `all_gather` 来重建完整权重，收集后的参数在使用完毕后立即释放。反向传播也要这样做，此外还要对梯度执行一次 `reduce_scatter`。这意味着每次迭代的通信量是模型大小的 3 倍（1 倍用于前向 all-gather，1 倍用于反向 all-gather，1 倍用于梯度 reduce-scatter）。

DeepSpeed 通过让通信与计算重叠来缓解这一开销：一层正在计算时，下一层的参数便在后台收集。`overlap_comm` 和 `stage3_prefetch_bucket_size` 参数控制这种行为：

<!-- PDF page 259 -->

<!-- 以下代码或输出跨原 PDF 第 258–259 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "stage3_prefetch_bucket_size": 5e8,
        "stage3_max_live_parameters": 1e9
    }
}
```

要观察从 ZeRO-1 到 ZeRO-3 的完整演进：

```bash
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 1
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 2
deepspeed --num_gpus=2 code/zero_minimal.py --zero_stage 3
```

如果连参数副本本身都无法装入 GPU 显存，或者你希望获得最高的内存效率，并且能够容忍一些通信开销，那么 ZeRO-3 就是合适的选择。在具有 NVLink 的单个节点内，它与 ZeRO-2 的性能差距通常不大（10–20%）；扩展到多个节点时，all-gather 成本上升，差距也随之扩大。

## ZeRO-Offload：通过 CPU 扩展内存

即使使用 ZeRO-3，你仍然可能耗尽 GPU 显存，尤其是在 RTX 4090 这类只有 24GB 显存的消费级硬件上。ZeRO-Offload 将优化器状态（以及可选择卸载的参数）移至 CPU 内存，以此解决问题；CPU 内存通常容量更大、成本更低。

思路很简单：将前向和反向传播放在 GPU 上，利用其计算速度；将内存需求庞大的优化器状态卸载到 CPU RAM。梯度计算完成后，通过 PCIe 传到 CPU，在 CPU 上执行优化器步骤，再将更新后的参数传回 GPU。DeepSpeed 让这些传输与计算重叠：GPU 处理下一个批次的前向传播时，CPU 同时运行上一个批次的优化器步骤。

瓶颈在于 PCIe 带宽（PCIe 4.0 约为 32 GB/s，而 GPU HBM 约为 2 TB/s）。与纯 GPU 训练相比，预计吞吐量会下降 20–40%。这不是一种性能优化，而是一种可行性解决方案，使原本装不下的模型也能训练。

<!-- PDF page 260 -->

<!-- 以下代码或输出跨原 PDF 第 259–260 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True
        }
    }
}
```

`pin_memory: True` 设置使用固定（页锁定）内存，以加快 CPU–GPU 传输。要尝试 CPU 卸载：

```bash
deepspeed --num_gpus=1 code/zero_offload_example.py --offload_device cpu
```

你应该看到类似以下的输出：

```text
Model: 354.3M parameters (0.71 GB in FP16)
Offload device: cpu
...
Step 0, Loss: 11.0607, GPU Memory: 3.41 GB
Step 10, Loss: 11.0829, GPU Memory: 3.52 GB
...
Training complete with CPU offloading!
Peak GPU memory: 3.52 GB
```

请注意，尽管模型有这样的规模，GPU 内存用量仍保持在较低水平（3.5GB），因为优化器状态存放在 CPU 上。对于显存有限、但系统 RAM 充足的消费级 GPU，ZeRO-Offload 非常适合用来训练。

## ZeRO-Infinity：面向超大模型的 NVMe 卸载

ZeRO-Offload 将优化器状态移到 CPU，但 CPU RAM 也有上限，工作站通常为 256–512GB。对于真正庞大的模型（数千亿参数），即便 CPU 内存也不够。ZeRO-Infinity 进一步推进卸载，通过 NVMe SSD 增加一个内存层级。

<!-- PDF page 261 -->

![图 5.2：ZeRO-Infinity 内存层次结构](../assets/original/page-261-image-01.png)

*图 5.2：ZeRO-Infinity 内存层次结构。图中文字：GPU HBM（80 GB）保存活跃参数和激活值（Active params + activations）；CPU RAM（512 GB）保存优化器状态和参数缓冲区（Optimizer states + param buffer）；NVMe SSD（4+ TB）保存冷参数和检查点（Cold params + checkpoints）。GPU 与 CPU 之间标注 PCIe 32 GB/s，CPU 与 SSD 之间标注 NVMe 7 GB/s。*

图 5.2 展示了三级层次结构：GPU HBM（最快、最小）、CPU RAM（居中）和 NVMe（最慢、最大）。Infinity Engine 管理各层之间的数据移动，在需要参数之前，沿 NVMe → CPU → GPU 的路径预取参数，并让传输与计算重叠。

现代 NVMe SSD 可提供 5–7 GB/s 的顺序读取速度（PCIe Gen4），虽然低于 CPU 内存带宽，却能以较低成本提供 TB 级容量。一种典型配置是将活跃层参数和激活值放在 GPU 上，将优化器状态和参数缓冲区放在 CPU 上，将冷参数放在 NVMe 上。

配置中增加了 NVMe 专用设置：

<!-- PDF page 262 -->

<!-- 以下代码或输出跨原 PDF 第 261–262 页，合并列出。 -->

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu", "pin_memory": True},
        "offload_param": {
            "device": "nvme",
            "nvme_path": "/local_nvme",
            "buffer_count": 5,
            "buffer_size": 1e8
        }
    },
    "aio": {
        "block_size": 1048576,
        "queue_depth": 16,
        "thread_count": 2
    }
}
```

`aio` 部分为 NVMe 配置异步 I/O；`queue_depth` 和 `thread_count` 控制并行度，使读写能够与计算重叠。

要检查是否拥有 NVMe SSD，并查找其挂载位置：

```bash
# 列出 NVMe 设备、分区及挂载点
lsblk -o NAME,SIZE,MOUNTPOINT | grep nvme
# 示例输出：
# nvme0n1       1.9T
# └─nvme0n1p7   1.8T /home
```

`nvme_path` 必须是已挂载文件系统上的目录，不能是原始设备路径（例如 `/dev/nvme0n1p7`）。NVMe 卸载还需要 `libaio` 库来提供异步 I/O：

```bash
# 安装 libaio（NVMe 卸载所必需）
sudo apt install libaio-dev  # Ubuntu/Debian
# 或：sudo yum install libaio-devel  # CentOS/RHEL

# 提高打开文件数限制（NVMe 卸载会打开许多文件句柄）
ulimit -n 65535

# 使用目录路径，不要使用 /dev/nvme*
deepspeed --num_gpus=1 code/zero_offload_example.py \
    --offload_device nvme --nvme_path /home/$USER/nvme_offload
```

请将 `/home/$USER/nvme_offload` 替换为你的 NVMe 文件系统上的一个目录。示例默认训练一个 354M 参数模型；可以调整 `--hidden_size` 和 `--num_layers` 来试验更大的模型。确保所选路径具有足够的可用空间（优化器状态和参数缓冲区大约需要模型大小的 2–4 倍空间）。

NVMe 卸载比 CPU 卸载更慢（预计吞吐量下降 30–50%），而 CPU 卸载又比纯 GPU 训练慢。ZeRO-Infinity 的价值在于可行性，而不是性能：它让你能够训练原本根本装不下的模型。

<!-- PDF page 263 -->

## ZeRO++：优化通信的 ZeRO

ZeRO-3 消除了内存冗余，却引入了显著的通信开销[3]。

ZeRO++ 使用三种互补技术解决这一问题（命名沿用论文的记法：“q”代表量化，“hp”代表分层分区，“Z”代表 ZeRO）。第一种是量化权重（quantized weights，qwZ）：在传输参数时使用 INT8 代替 FP16，接收后再反量化，从而将 all-gather 通信量降低一半。INT8 仅用于 all-gather 期间传输中的参数；优化器步骤使用的主权重仍保持全精度，因此舍入误差不会跨迭代累积。

第二种技术是分层分区（hierarchical partitioning，hpZ），它利用了节点内通信（NVLink，约 600 GB/s）远快于节点间通信（InfiniBand，约 400 GB/s）这一事实。hpZ 不再将参数均匀分片到所有 GPU 上，而是在每个节点内复制参数，仅在节点之间分片。这意味着节点内 all-gather 使用高速 NVLink，而节点间流量则减少到每个节点只需一个代表参与。

![图 5.3：hpZ 分层分区：ZeRO-3 与 hpZ](../assets/original/page-263-image-01.png)

*图 5.3：hpZ 分层分区：ZeRO-3 与 hpZ。图中文字：ZeRO-3 (Full Sharding)＝ZeRO-3（完全分片）；hpZ (Hierarchical)＝hpZ（分层分区）；Node 0／Node 1＝节点 0／节点 1；S0–S3 为分片编号。红色箭头表示 ZeRO-3 的跨节点通信，绿色箭头表示 hpZ 简化后的跨节点交换。*

图 5.3 对比了在 2 个节点、每节点 2 张 GPU（共 4 张 GPU）的配置中，ZeRO-3 与 hpZ 的差异。在左侧的 ZeRO-3 中，每张 GPU 持有一个独有的分片（S0–S3），因此重建完整参数需要在全部 4 张 GPU 之间执行 all-gather。红色箭头表示，每张 GPU 都必须跨越节点边界与另一节点的所有 GPU 通信：节点 0 中的 S0 和 S1 各自都需要从节点 1 获取 S2 和 S3，反过来也一样。这种跨节点流量使用速度较慢的 InfiniBand 互连。

在右侧的 hpZ 中，节点 0 内的两张 GPU 都持有相同的分片（S0），节点 1 内的两张 GPU 都持有分片 S1。单条绿色箭头表示简化后的通信模式：<!-- PDF page 264 -->只需在节点之间交换一次，就能共享 S0 和 S1。每个节点内部的 GPU 已经拥有相同的数据，因此复制的那部分不需要节点内通信。这大幅减少了慢速节点间流量。

第三种技术是量化梯度（quantized gradients，qgZ），它在 reduce-scatter 期间对梯度应用同样的 INT8 量化。

配置可以选择性地启用这些优化：

```python
ds_config = {
    "train_batch_size": 32,
    "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {
        "stage": 3,
        "zero_quantized_weights": True,      # qwZ
        "zero_hpz_partition_size": 2,        # hpZ（每个节点的 GPU 数量）
        "zero_quantized_gradients": True     # qgZ
    }
}
```

`zero_hpz_partition_size` 应与集群中每个节点的 GPU 数量一致。要分别试验各项优化：

```bash
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_qwz
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_hpz
```

要同时启用全部三项优化：

```bash
deepspeed --num_gpus=2 code/zero_pp_example.py --enable_qwz --enable_hpz --enable_qgz
```

你应该看到类似以下的输出：

<!-- PDF page 265 -->

<!-- 以下代码或输出跨原 PDF 第 264–265 页，合并列出。 -->

```text
Model: 124.0M parameters
World size: 2
ZeRO++ features:
  qwZ (Quantized Weights): True
  hpZ (Hierarchical Partitioning): True
  qgZ (Quantized Gradients): True
...
Using quantizer for weights: CUDAQuantizer
...
Step 0, Loss: 10.9776
...
ZeRO++ training complete!
Peak GPU memory: 4.00 GB
```

`CUDAQuantizer` 消息确认 INT8 量化已启用。注意，ZeRO++ 要求使用 FP16 精度：这些量化功能会反量化为 FP16，因此使用 BF16 会导致 dtype 不匹配。

对于节点间通信成为瓶颈的大规模多节点训练，ZeRO++ 最有价值。对于单节点训练或小型集群，由于节点内通信已经很快，收益相对有限。

## Megatron：作为第二个维度的计算并行

到目前为止，我们一直关注状态分片，即如何将参数、梯度和优化器状态分布到多张 GPU 上，以减少内存占用。FSDP2 和 DeepSpeed ZeRO 等技术从根本上解决的是内存冗余问题：消除重复的模型状态，让更大的模型能够装入 GPU 内存的总容量预算内。

然而，对于最大的模型，仅有状态分片还不够。随着模型规模不断增长，第二个与之正交的限制逐渐显现：即使内存已经完全分片，计算本身也大到无法在单张 GPU 上高效执行。这正是 Megatron 的用武之地。

Megatron-LM 于 2019 年诞生于 NVIDIA 的应用深度学习研究团队，并在论文《Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism》中提出[4]。当时，拥有 1.5B 参数的 GPT-2 已经算是大型模型，研究界才刚开始探索如何突破单张 GPU 的处理能力。NVIDIA 团队认识到，简单地增加 GPU 来进行数据并行，无法解决根本问题：有些层实在太大，无法在一台设备上计算。他们的解决方案是把单个矩阵运算拆分到多张 GPU 上，他们将其称为张量并行。最初的 Megatron 论文展示了一个 8.3B 参数模型的训练，在当时前所未有。此后，Megatron 的技术成为了训练 GPT-3（175B）、Llama（最高 405B）以及如今几乎所有前沿模型的基础设施。

### 状态分片与计算分片

要理解 Megatron 带来了什么，不妨退一步，想想 FSDP 和 ZeRO 实际上在做什么。这些技术解决的是存储问题：它们把<!-- PDF page 266 -->模型的参数、梯度和优化器状态分布到多张 GPU 上，使任何单个设备都不必容纳全部内容。需要计算某一层时，从其他 GPU all-gather 该层参数，执行前向和反向传播，然后丢弃收集到的参数。这里的关键假设是：一旦拿到了参数，计算本身就能够轻松地在一张 GPU 上完成。

对于参数量达到数百亿的模型，这一假设仍然非常有效。一个 7B 模型最大的层可能具有形状为 4096×16384 的权重矩阵，约为 2.7 亿个参数，采用 FP16 时约占 500MB。这完全处于现代 GPU 单次矩阵乘法的处理能力之内。

> 译注：上段的矩阵形状、参数量和内存数值均照录原文，但三者并不一致。4096×16384 实际为 67,108,864 个参数；若每个 FP16 参数占 2 字节，矩阵本身占 134,217,728 字节，约 134MB（128MiB），不含其他训练状态。

但当模型增长到数千亿参数时，会发生什么？考虑一个假想的 175B 模型，其隐藏维度为 12,288，MLP 中间维度为 49,152。MLP 中的单个权重矩阵可能达到 12,288×49,152，超过 6 亿个参数，仅这一矩阵就需要 1.2GB。激活值也会以类似方式增长。达到某个规模时，即使状态分片已经完美，单层计算仍会变得过大：矩阵乘法本身超出单张 GPU 高效执行的能力，或者中间激活值超出 GPU 显存容量。

这就是状态分片的极限。你可以随意细分存储，但如果计算本身容纳不下，再巧妙的内存管理也无济于事。Megatron 针对的恰恰是这种失效情况，它顺理成章地迈出了下一步：不仅对模型的存放位置分片，也对模型的计算方式分片。

### 张量并行：对层进行分片

Megatron 的核心贡献是张量并行（Tensor Parallelism，TP），这项技术将单个矩阵运算拆分到多张 GPU 上。其关键思路十分巧妙：矩阵乘法天然可以沿某些维度并行，我们可以利用这一点同时分散计算和内存占用。

考虑一个简单的线性层 $Y = XW$，其中 $X$ 是输入，$W$ 是权重矩阵。如果 $W$ 的形状为 $d \times 4d$（这是 MLP 第一次投影的典型形状），可以沿列将它分成两半：$W = [W_0 \mid W_1]$。此时 GPU 0 持有 $W_0$，GPU 1 持有 $W_1$。给两张 GPU 提供相同的输入 $X$，各自计算自己的部分：$Y_0 = XW_0$ 和 $Y_1 = XW_1$。完整输出就是 $Y = [Y_0 \mid Y_1]$，无需通信，只需在逻辑上拼接。这称为列并行线性层（column-parallel linear）。

那么下一层怎么办？它期望的是完整输入，而不是拆分后的输入。这时就要用到行并行线性层（row-parallel linear）。如果将第二层权重矩阵按行拆分为 $W' = [W'_0; W'_1]$（沿竖直方向堆叠），那么每张 GPU 就可以使用其本地的<!-- PDF page 267 -->那部分输入计算部分结果：GPU 0 计算 $Y'_0 = Y_0 W'_0$，GPU 1 计算 $Y'_1 = Y_1 W'_1$。最终输出为 $Y' = Y'_0 + Y'_1$，即通过一次 all-reduce 操作将部分结果相加。

图 5.4 展示了这种两步模式。列并行线性层（上）按列拆分权重矩阵，因此每张 GPU 无需通信就能计算输出的一个切片。行并行线性层（下）按行拆分权重矩阵，再通过一次 all-reduce 合并部分结果。将这两种操作配对，即先列并行、后行并行，一个完整的 MLP 块就只需要一次 all-reduce。这正是 Megatron 高效的关键：将通信压缩为每层一个同步点，而不是每个操作都同步。

![图 5.4：张量并行——列并行与行并行线性层](../assets/original/page-267-image-01.png)

*图 5.4：张量并行——列并行与行并行线性层。*

图中，Column-Parallel Linear 表示列并行线性层，Row-Parallel Linear 表示行并行线性层；full 为完整张量，split 为拆分后的张量，columns/rows 分别为列/行，No comm 表示无需通信，All-Reduce 表示全归约。蓝色、红色分别表示 GPU 0、GPU 1 的部分。

同样的原则也适用于自注意力。Q、K、V 投影矩阵在 GPU 之间按列拆分，因此每张 GPU 计算一部分注意力头的注意力。由于注意力头彼此独立，注意力计算本身不需要通信。只有输出投影使用行并行线性层，需要一次 all-reduce 来合并结果。

这里有个重要的细节：与状态分片相比，张量并行从根本上改变了通信模式。在 FSDP 或 ZeRO 中，通信发生在层与层之间：先 all-gather 参数，再计算一层，然后继续下一层。而张量并行的通信发生在层内部：每个 MLP 块和注意力块都需要一次 all-reduce。这意味着张量并行对互连带宽敏感得多。实践中，应尽量把 TP 组放在同一节点内，通过快速的 NVLink（约 600 GB/s）连接，而不是通过较慢的 InfiniBand（约 400 GB/s）跨节点连接。

> 译注：本章的互连带宽数值、单位均照录原文；原文未给出具体硬件代际及带宽统计口径，不宜直接作为设备选型基准。

<!-- PDF page 268 -->

现代实现通过 Megatron 的 `--tp-comm-overlap` 等技术让通信与计算重叠。某一层的 all-reduce 尚在进行时，下一层的计算就可以开始，从而隐藏大部分延迟。

启用张量并行后，序列并行就成为一种自然的扩展。序列并行不会在所有 TP rank 上复制激活，而是沿序列维度拆分激活。这使激活内存占用降低为原来的 TP 并行度分之一，对于激活内存可能占据主导地位的长上下文训练至关重要。

典型配置如下：

```bash
--tensor-model-parallel-size 2    # 2 路张量并行
--sequence-parallel              # 启用序列并行（建议与 TP 一同使用）
--tp-comm-overlap                # 将 TP 通信与计算重叠
```

要从更底层观察张量并行的运行方式，可以运行代码示例中的纯 PyTorch 实现：

```bash
# 使用 2 张 GPU 演示张量并行
torchrun --nproc_per_node=2 code/tensor_parallel_mlp.py
```

该示例从零实现列并行和行并行线性层，准确展示如何拆分权重矩阵，以及 all-reduce 如何合并部分结果。运行它有助于直观理解 Megatron 内部的工作。示例日志位于 `code/tensor_parallel_mlp.log`。

### 流水线并行：沿深度进行分片

张量并行将单个层拆分到多张 GPU 上，但我们还可以利用另一个维度：模型深度。一个有 32 层的 Transformer，并不需要在每张 GPU 上都放置全部 32 层。可以将第 0–15 层分配给一张 GPU，将第 16–31 层分配给另一张 GPU。这就是流水线并行（Pipeline Parallelism，PP）。

这个思路很直观：数据流经模型，就像水流过管道一样。GPU 0 处理前一半层，然后把中间激活传给 GPU 1，由后者处理后一半层。但问题在于，如果简单地一次处理一个批次，那么 GPU 0 工作时 GPU 1 会闲置，反之亦然。这种“流水线气泡”最多会浪费 50% 的算力。

解决办法是将批次拆成更小的微批次，以流水线方式处理。当 GPU 1 在第 16–31 层处理微批次 1 时，GPU 0 可以开始在第 0–15 层处理微批次 2。只要同时在途的微批次足够多，就能让所有 GPU 在大部分<!-- PDF page 269 -->时间里保持忙碌。这种方式称为 **1F1B（One Forward One Backward，一次前向、一次反向）**：每张 GPU 交替执行前向传播与反向传播，维持所有阶段都处于活动状态的稳态。

![图 5.5：流水线并行——朴素调度与 1F1B 调度](../assets/original/page-269-image-01.png)

*图 5.5：流水线并行——朴素调度与 1F1B 调度。*

图中上半部为“朴素流水线（大气泡）”，下半部为“1F1B 流水线（微批次）”；横轴为时间，纵轴为 GPU。GPU 0–3 分别对应第 0–7、8–15、16–23、24–31 层。绿色 F/Forward 表示前向传播，红色 B/Backward 表示反向传播；F1–F4 和 B1–B4 表示相应微批次的前向、反向计算。

图 5.5 对比了朴素方式与 1F1B 调度。在朴素流水线（上）中，单个批次依次流经全部 4 张 GPU：GPU 0 执行前向传播（F），传给 GPU 1，依此类推，直到 GPU 3 完成前向传播，然后再反向传播（B）。白色空白代表空闲时间，即气泡。在 1F1B 调度（下）中，我们将批次拆成 4 个微批次（F1–F4、B1–B4）。每张 GPU 以交错方式处理多个微批次，从而大幅减少空闲时间。

Megatron 支持多种流水线调度。上图所示的 1F1B 是最常见的一种。最初的 GPipe 调度[6]先执行全部前向传播，再执行全部反向传播，方式更简单，但气泡更大。交错流水线[5]（也称为虚拟流水线并行）更进一步，将多个不连续的层块分配给每张 GPU，以更多通信为代价来缩小气泡。

虚拟流水线并行值得特别说明。我们可以不再把第 0–15 层分配给 GPU 0、第 16–31 层分配给 GPU 1，而是将第 0–7 层和第 16–23 层分配给 GPU 0，将第 8–15 层和第 24–31 层分配给 GPU 1。此时每张 GPU 都运行两个“虚拟阶段”。这种交错方式让微批次更快地轮转经过各阶段，从而减少流水线气泡，代价是阶段间增加点对点通信。

> 译注：原图下半部虽标为 1F1B，但 GPU 0–2 的时间线画成先连续执行 F1–F4、再连续执行 B1–B4；GPU 3 的部分前向、反向色块还有重叠。这与正文所述“交替执行”的典型 1F1B 稳态并不完全一致。此处保留原图与原文，供复核。

<!-- PDF page 270 -->

典型配置如下：

```bash
--pipeline-model-parallel-size 4          # 4 个流水线阶段
--num-layers-per-virtual-pipeline-stage 2 # VPP：每个虚拟阶段包含 2 层
```

流水线并行在一个特定场景中表现突出：多节点训练。节点内的 GPU 通过快速 NVLink（约 600 GB/s）连接。跨节点时，则受限于 InfiniBand（约 400 GB/s）或更慢的互连。张量并行需要在每层内部频繁执行 all-reduce，在 NVLink 上尚可，在 InfiniBand 上则代价高昂。流水线并行仅需在阶段间通过点对点通信传输激活，对较慢互连的容忍度高得多。

实际指导原则是：在节点内部使用张量并行，利用 NVLink 保持快速通信；在节点之间使用流水线并行，其通信模式对互连要求更宽松。这种“节点内 TP、节点间 PP”的组合，是训练千亿参数以上模型的标准方式。

要通过一个简化实现观察流水线并行的运行方式：

```bash
# 演示包含 2 个阶段的流水线并行
torchrun --nproc_per_node=2 code/pipeline_parallel_simple.py
```

这个示例演示了模型划分、微批次调度，以及流水线阶段间前向传播与反向传播的协调。

### 序列并行与上下文并行：长上下文

到目前为止，我们讨论的并行策略都在解决模型规模问题，即对参数、梯度、优化器状态和计算进行分片。但还有一个日益重要的维度：序列长度。现代模型训练时使用的上下文窗口可达 8K、32K，甚至 128K 个 token。在这种长度下，激活内存，即前向传播时保存、供反向传播使用的中间值所占内存，可能超过模型本身所需的内存。

考虑一个隐藏维度为 4096 的 Transformer，正在处理一个含 32K 个 token 的序列。每层都要存储形状为 `(batch, 32K, 4096)` 的激活；当模型有 32 层时，每张 GPU 的激活内存很容易达到数十 GB。这正是序列并行和上下文并行发挥作用的地方。

<!-- PDF page 271 -->

序列并行[7]是两者中更简单的一种。启用张量并行时，LayerNorm 和 Dropout 等某些操作并不参与 TP 通信，而是在本地对完整的隐藏维度进行操作。序列并行沿序列维度拆分激活，将分片扩展到这些操作。若 TP=4，序列并行就意味着每张 GPU 仅需为这些操作存储序列激活的 1/4。它通常与张量并行一起启用，额外开销很小。

上下文并行（Context Parallelism，CP）[8]采取了更彻底的方式。序列并行仅对 LayerNorm 和 Dropout 的激活分片，而上下文并行沿序列维度划分所有内容，包括输入、全部中间激活，以及注意力计算本身。对于 8K 序列，若 CP=2，那么在整个前向传播和反向传播过程中，每张 GPU 都只处理 4K 个 token。

难点在于注意力。在标准自注意力中，每个 token 的查询都必须关注序列中的所有键和值。如果 GPU 0 持有 token 0–3999，而 GPU 1 持有 token 4000–7999，那么 GPU 0 上的查询如何关注 GPU 1 上的键？上下文并行通过一种称为环形注意力（ring attention）的技术解决这个问题。其思路很巧妙：不把所有 KV 对收集到每张 GPU 上，因为那样就失去了节省内存的意义，而是让 KV 块沿环传递。GPU 0 先针对本地 KV 计算其查询的注意力，然后把自己的 KV 发给 GPU 1，并接收 GPU 1 的 KV。接着，GPU 0 针对新的 KV 块计算注意力，并累积结果。沿环完整轮转一次后，每个查询都见过每个键值对，但没有任何 GPU 曾经持有完整序列。

通信模式经过了精心优化。现代实现会将 KV 传输与注意力计算重叠：针对当前 KV 块计算注意力时，下一个块已经在传输途中。再结合分组查询注意力（Grouped-Query Attention，GQA），让多个查询头共享 KV 头，可以显著减少通信量。

收益相当可观。不使用 CP 时，超长序列训练往往需要激活检查点，即在反向传播时重新计算激活，这会增加约 30% 的开销。使用 CP 后，只需把激活内存分散到更多 GPU，就能完全消除这部分重计算。代价是通信，但对于长序列，计算与通信之比仍然有利。

<!-- PDF page 272 -->

![图 5.6：序列并行与上下文并行（环形注意力）](../assets/original/page-272-image-01.png)

*图 5.6：序列并行与上下文并行（环形注意力）。*

图左的完整序列为 8K 个 token，激活形状为 `(batch, 8K, hidden)`；沿序列维度拆分后，GPU 0 保存 token 0–4K，GPU 1 保存 token 4K–8K，各自的形状为 `(batch, 4K, hidden)`。图右是环形拓扑：GPU 0–3 各持有本地的 $Q_i,K_i,V_i$，红色箭头表示 K、V 块沿环传递。

图 5.6 展示了这两种技术。序列并行（左）沿序列维度拆分激活，每张 GPU 只为 LayerNorm 和 Dropout 操作存储自己那部分序列。上下文并行（右）使用环形注意力：每张 GPU 持有本地 Q、K、V 块，K、V 对沿环轮转，使每个查询都能关注所有键，而任何 GPU 都无需持有完整序列。

长上下文训练的典型配置如下：

```bash
--tensor-model-parallel-size 2
--context-parallel-size 4        # 将 32K 序列拆到 4 张 GPU 上，每张 GPU 为 8K
--sequence-parallel              # 同时启用序列并行
```

经验法则是：当序列长度超过 8K 个 token，且激活内存成为瓶颈时，使用上下文并行。对于较短序列，张量并行和序列并行通常已经足够。

配套的 `code/sp_demo.py` 展示了这些概念。`memory` 模式计算各种序列长度下的激活内存。你会看到，32 层模型处理 32K 序列时，激活内存可能超过 40GB，这说明了为什么需要并行。`sequence_parallel` 模式展示每张 GPU 如何只保存序列的一部分，并在本地应用 LayerNorm 而无需通信。`ring_attention` 模式演示环形注意力的核心<!-- PDF page 273 -->模式：每张 GPU 起初持有本地 Q、K、V 块，随后 K 和 V 沿环轮转。完整轮转一次后，每个查询都关注过全部键，但没有任何 GPU 曾持有完整序列。

```bash
# 展示激活内存的扩展趋势（单张 GPU）
python code/sp_demo.py --mode memory

# 序列并行：沿序列维度拆分激活（2 张 GPU）
torchrun --nproc_per_node=2 code/sp_demo.py --mode sequence_parallel

# 通过环形注意力实现上下文并行（2 张 GPU）
torchrun --nproc_per_node=2 code/sp_demo.py --mode ring_attention
```

这些运行的示例日志位于 `code/sequence_parallel.log` 和 `code/ring_attention.log`。

### DeepSpeed-Ulysses：环形注意力的另一种选择

环形注意力并非在长序列上并行化注意力的唯一方式。DeepSpeed 推出了 DeepSpeed-Ulysses[9]，它采用另一种方式，通过改变通信模式来换取实现上的简洁。

Ulysses 背后的关键思路很直接：与其让 KV 块沿环轮转，为什么不在注意力计算之前收集完整序列，计算之后再将其分散回去？在环形注意力中，每张 GPU 针对不同 KV 块计算部分注意力分数并加以累积，这要求仔细维护跨块的 softmax 归一化信息。Ulysses 完全避开了这种复杂性。

它的工作过程如下。在注意力计算之前，每张 GPU 持有形状为 `(batch, local_seq, num_heads, head_dim)` 的序列块。Ulysses 执行一次 all-to-all 通信，重新组织数据：原本每张 GPU 持有部分序列的全部注意力头，现在变成持有部分注意力头的全部序列位置。完成这种转置后，形状变为 `(batch, full_seq, local_heads, head_dim)`。此时每张 GPU 都能对自己的那部分注意力头计算标准自注意力：没有部分分数，也无需累积，就是常规注意力。计算结束后，再用一次 all-to-all 逆转该变换，恢复原来的划分方式。

<!-- PDF page 274 -->

![图 5.7：DeepSpeed-Ulysses——通过 all-to-all 完成二维转置](../assets/original/page-274-image-01.png)

*图 5.7：DeepSpeed-Ulysses——通过 all-to-all 完成二维转置。*

图左为序列并行（Sequence-Parallel），GPU 0–3 分别保存 $S_0$–$S_3$ 与全部注意力头 $H_{all}$ 的组合，形状为 `(local_seq, all_heads)`。图右为头并行（Head-Parallel），各 GPU 保存完整序列 $S_{all}$ 与本地注意力头 $H_0$–$H_3$ 的组合，形状为 `(full_seq, local_heads)`。中间箭头表示 all-to-all 实现的二维转置。

图 5.7 展示了这种二维转置。在左侧（序列并行），每张 GPU 保存本地序列块 $S_i$ 的全部注意力头 $H_{all}$，张量形状为 `(local_seq, all_heads)`。all-to-all 协同地转置这些数据：在右侧（头并行），每张 GPU 保存完整序列 $S_{all}$，但只保存本地注意力头 $H_i$，形状变为 `(full_seq, local_heads)`。现在，每张 GPU 都能独立地在自己那部分头上计算标准自注意力。注意力计算之后，再通过一次 all-to-all 逆转该变换。

这里权衡的是通信量与通信模式。环形注意力让 KV 块在由 $P$ 张 GPU 构成的环上传送 $P$ 次，每次传输都与计算重叠。Ulysses 则执行两次 all-to-all 集合通信，分别位于注意力计算之前和之后，所有 GPU 同时参与。当并行度较小（$P \leq 8$）时，Ulysses 往往占优，因为 NVLink 等现代互连上的 all-to-all 已经过高度优化。当 $P$ 更大或互连带宽受限时，环形注意力的通信重叠可能更高效。

<!-- PDF page 275 -->

实践中，如果希望实现序列并行，又不想处理环形注意力中部分 softmax 的复杂性，DeepSpeed-Ulysses 很有优势。它能够与 ZeRO 及其他 DeepSpeed 优化顺畅集成。

配套的 `code/ulysses_demo.py` 从零实现了 Ulysses 的核心算法。它演示了两次 all-to-all 操作：`all_to_all_seq_to_head` 将形状从 `(batch, local_seq, num_heads, head_dim)` 转置为 `(batch, full_seq, local_heads, head_dim)`，`all_to_all_head_to_seq` 则逆转该变换。在这两个操作之间，每张 GPU 在自己的那部分注意力头上执行标准自注意力，无需进行部分 softmax 累积。

```bash
torchrun --nproc_per_node=2 code/ulysses_demo.py
```

示例运行记录位于 `code/ulysses_demo.log`。什么时候应该选择 Ulysses 而非环形注意力？如果你已经在 DeepSpeed 生态中，希望在适中的并行度下直接实现序列并行，Ulysses 是更简单的选择。如果要在较大的并行度下扩展到超长序列（100K 个 token 以上），环形注意力的通信重叠可能效率更高。

### 专家并行：扩展 MoE 模型

混合专家（Mixture-of-Experts，MoE）模型提供了一种独特的扩展机会：不必让每层都变得更宽，而是增加多个“专家”子网络，并将每个 token 仅路由到其中的一部分。Mixtral 8x7B 这样的模型，每个 MoE 层有 8 个专家，但每个 token 只激活其中 2 个。这意味着模型拥有大得多的网络容量，同时每个 token 的计算量仍然可控。但如何将这些专家分布到多张 GPU 上呢？

这就需要专家并行（Expert Parallelism，EP）。其思路很自然：如果有 8 个专家和 8 张 GPU，就在每张 GPU 上放一个专家。当某个 token 需要由专家 3 处理时，就将它路由到 GPU 3，处理后再把结果发回。通信模式是 all-to-all：来自所有 GPU 的 token 都可能需要发送到任意一个专家，结果再流回各自的来源。图 5.8 展示了这种分布模式。

<!-- PDF page 276 -->

![图 5.8：专家并行将专家分布到多张 GPU 上](../assets/original/page-276-image-01.png)

*图 5.8：专家并行将专家分布到多张 GPU 上。*

图中输入 token $t_1$–$t_8$ 进入路由器（门控网络）。GPU 0 保存专家 1、2，GPU 1 保存专家 3、4，GPU 2 保存专家 5、6，GPU 3 保存专家 7、8。彩色箭头表示 token 的路由决策；all-to-all 通信之后得到合并的专家输出。图下注明 Top-2 路由：每个 token 由 2 个专家处理。

难点在于负载均衡。如果路由器将 80% 的 token 发给专家 0，却只将 2% 发给专家 7，那么 GPU 0 就会过载，而 GPU 7 则处于空闲。MoE 训练通常包含辅助损失，鼓励路由器更均匀地分配 token。Megatron 支持多种负载均衡策略：辅助损失（对不均衡路由施加惩罚）、Sinkhorn（通过迭代归一化强制均衡），以及通过架构约束实现均衡的无辅助损失方法。

专家并行可以自然地与其他并行维度结合。典型的大规模 MoE 训练可以对专家使用 EP=8，对流水线阶段使用 PP=4，再使用 DP 在节点之间进行数据并行。非专家层（注意力、LayerNorm）可以独立使用张量并行。这种灵活性对于 DeepSeek-V3 或 Qwen-MoE 等拥有数百个专家的模型至关重要。

<!-- PDF page 277 -->

Mixtral 8x7B 的训练配置可能如下：

```bash
--num-experts 8
--expert-model-parallel-size 8   # 每张 GPU 一个专家
--moe-router-topk 2              # 每个 token 激活 2 个专家
--moe-router-load-balancing-type aux_loss
--moe-grouped-gemm               # 将专家计算成批处理
--pipeline-model-parallel-size 4
```

`--moe-grouped-gemm` 标志值得关注：当一张 GPU 上放置多个专家（`EP < num_experts`）时，它会将各专家的计算合并为一次分组矩阵乘法，显著提升 GPU 利用率。对于极大的专家数量，DeepEP[10]等专用通信库使用低延迟 GPU 内核和高效的跨节点传输来优化 all-to-all token 分发。

配套的 `code/expert_parallel_demo.py` 是一个从零编写、不依赖 Megatron 的实现，用于展示 EP 的核心机制。它展示了路由器如何将 token 分配给专家，all-to-all 通信如何将 token 分发到目标 GPU，各张 GPU 如何用本地专家处理 token，以及另一次 all-to-all 如何返回结果。演示程序会打印 token 分布统计信息，便于观察路由决策如何影响负载均衡。

```bash
torchrun --nproc_per_node=2 code/expert_parallel_demo.py
```

示例运行记录位于 `code/expert_parallel_demo.log`。

### 为什么 FSDP2 无法替代 Megatron

一种常见误解是：FSDP2（或 ZeRO）与 Megatron 可以互相替代，只需按照偏好二选一。这误解了各系统实际承担的工作。

FSDP2 和 ZeRO 对状态分片：参数、梯度和优化器状态分布在各张 GPU 上，在计算需要时再收集起来。关键假设是，每一层的前向传播和反向传播都能放在单张 GPU 上执行。当 GPU 0 需要计算第 5 层时，它从所有 GPU 收集第 5 层的参数，在本地执行计算，然后释放内存。被分布的只是存储，计算本身并未被分布。

Megatron 对计算分片：单层的矩阵乘法拆分到多张 GPU 上，每张 GPU 计算部分结果。通信发生在层的内部，而非层的前后。这与计算前收集参数有着根本区别。

<!-- PDF page 278 -->

为什么这种区别很重要？考虑一个模型，其中单个注意力层具有一个 $16K \times 16K$ 的权重矩阵。即使通过 FSDP2 将参数分片到 8 张 GPU 上，到了计算时，仍然必须由一张 GPU 收集完整矩阵并完成乘法。如果这个矩阵放不进一张 GPU 的内存，或者单张 GPU 上的计算太慢，FSDP2 就帮不上忙，因为它只对存储分片，不对计算分片。

这时就需要 Megatron。通过张量并行，这个 $16K \times 16K$ 矩阵可以拆分到 8 张 GPU 上，每张 GPU 持有一个 $16K \times 2K$ 的切片。计算并行进行，只需通信传输结果。没有任何一张 GPU 需要持有完整矩阵，或用完整矩阵进行计算。

实际意义在于：FSDP2 与 Megatron 是互补的，而不是竞争关系。可以用 Megatron 的张量并行将大层拆分到节点内的多张 GPU 上，同时跨节点使用 FSDP2 风格的分片来提高内存效率。选择的重点不是“用哪一个”，而是“如何组合”。

### 混合并行：结合状态分片与计算分片

既然 FSDP2/ZeRO 与 Megatron 解决的是不同问题，一个自然的问题就是：能否同时使用两者？答案是可以，而大规模训练系统正是这样做的。

考虑在 8 个节点、共 64 张 GPU 上训练一个 700 亿参数的模型。在每个节点内部，8 张 GPU 通过 NVLink 连接，可以使用 Megatron 的张量并行，设置 TP=8，拆分大型矩阵乘法。节点之间通过较慢的 InfiniBand 连接，则使用 ZeRO-3 或 FSDP2 对优化器状态和梯度进行分片。这既能缓解内存压力，又不需要张量并行所要求的高带宽通信。如果模型很深，还可以加入流水线并行，将各层分布到不同节点组上。

这种分层方式发挥了各项技术的长处。张量并行需要高带宽，因此使用节点内 NVLink，但它能完成单张 GPU 容纳不下的计算。状态分片能容忍较高延迟，因此适合跨节点，同时能大幅减少每张 GPU 的内存占用。流水线并行则以相对适度的通信量增加了另一个扩展维度。

状态分片这一层选择 FSDP2 还是 ZeRO-3，取决于所处生态。FSDP2 与 PyTorch 的编译器技术栈（`torch.compile`）紧密集成，是 PyTorch 原生方案。ZeRO-3 通过 DeepSpeed 提供 CPU、NVMe 卸载等额外功能，适合内存受限的配置，并拥有成熟的优化生态。两者都可以与 Megatron 风格的计算分片顺畅结合，因为它们作用于相互正交的轴。如果已经在 Megatron Core 中运行张量并行或流水线并行，那么使用 Megatron 的分布式优化器或 Megatron-FSDP，通常比在同一个作业上再接入 DeepSpeed ZeRO-3 更容易；后一种方式要求各进程组严格<!-- PDF page 279 -->互不相交。不希望手动组装 Megatron 与 DeepSpeed 的团队，也可以评估 Colossal-AI[11]等集成框架。它将混合并行（DP + TP + PP）、ZeRO 风格的分片，以及 Gemini[12]异构内存管理（GPU、CPU 和 NVMe）整合在一起。

> 译注：“进程组严格互不相交”为原文表述。不同并行维度的组在 rank 成员上可能相交；这里保留原文，不将其改写为具体的组构造规则，使用时应另行核对框架的组语义及集成约束。

### Megatron Core：可用于生产的库

本章一直从概念上讨论 Megatron 的并行策略。但在实践中究竟如何使用它们？答案是 Megatron Core，这是从最初的 Megatron-LM 研究代码库中提取出来、并为生产使用而改进的库。

Megatron Core 提供针对 GPU 优化的构建模块：内置张量并行的注意力层、了解流水线边界的 MLP 块，以及处理词表并行的嵌入层。无需自己实现列并行和行并行模式，只需使用库中的 `ColumnParallelLinear` 和 `RowParallelLinear`，通信就会自动处理。

除了这些基本模块，Megatron Core 还提供大规模训练所需的基础设施：以计算换内存的激活重计算、高效保存和加载分片模型状态的分布式检查点，以及针对 NVIDIA 最新 GPU（Hopper、Ada、Blackwell）优化的 FP8 精度支持。分布式优化器在数据并行 rank 之间对优化器状态分片，与前面讨论的计算分片相互补充。

Megatron Core 需要 Python 包 `pybind11`，以及系统库 cuDNN 和 NCCL。先安装它们，然后执行：

```bash
pip install --no-build-isolation megatron-core[mlm,dev] pybind11

# 或者使用预装了 cuDNN 和 NCCL 的 NVIDIA 容器
docker run --gpus all -it nvcr.io/nvidia/pytorch:25.04-py3
```

本章代码目录中的 `code/megatron_gpt_pretrain.sh` 脚本展示了一套生产配置：跨 GPU 的张量并行、用于提高内存效率的分布式优化器、用于提速的 Flash Attention，以及本章讨论过的各种标志。

### Megatron-FSDP：优化的状态分片

我们已经说明，状态分片（FSDP/ZeRO）与计算分片（Megatron）是互补的。但将它们结合时，实现细节很重要。PyTorch 的 FSDP2 是一种通用方案，并不了解 Megatron 的张量并行，也不了解其中涉及的具体通信模式。这正是 Megatron-FSDP 发挥作用的地方。

<!-- PDF page 280 -->

Megatron-FSDP 是 NVIDIA 实现的全分片数据并行，旨在与 Megatron 的其他并行维度无缝协同。在 NVIDIA 公布的基准测试中，与 PyTorch FSDP2 相比，它的吞吐量约高 15–25%，内存占用约节省 23%。[13] 这些收益来自只有 FSDP 实现了解周围上下文时才能进行的优化：更合理的参数分桶、更智能的缓冲区管理，以及更充分的通信与计算重叠。

有一个技术细节值得注意：Megatron-FSDP 使用 NCCL 的 userbuffer 功能，减少通信过程中对 GPU 流式多处理器（SM）的占用。在大规模训练中，用于通信的 SM 就无法用于计算。这项优化为实际的矩阵乘法保留了更多空闲 SM。

在训练脚本中启用 Megatron-FSDP 如下所示：

```bash
--use-megatron-fsdp
--data-parallel-sharding-strategy optim_grads_params  # 等价于 ZeRO-3
--overlap-grad-reduce
--overlap-param-gather
```

什么时候应该选择 Megatron-FSDP 而非 PyTorch FSDP2？如果你已经在使用 Megatron 的张量并行、上下文并行或专家并行，Megatron-FSDP 能自然集成，并提供更好的性能。如果你需要使用 Transformer Engine 进行 FP8 训练，Megatron-FSDP 提供原生支持。另一方面，如果你希望采用支持 `torch.compile` 且没有外部依赖的纯 PyTorch 技术栈，PyTorch FSDP2 是更简洁的选择。

### 分布式优化器：节省内存的优化

即使使用张量并行和流水线并行来处理计算，优化器状态仍会带来显著的内存负担。例如，Adam 会为每个参数额外存储两个张量（动量和方差），也就是在参数和梯度本身之外，每个参数还需 8 字节。对于一个 70B 模型，仅优化器状态就可能占用超过 500GB。

Megatron 的分布式优化器通过在数据并行 rank 之间分片优化器状态来解决这一问题，在概念上类似于 ZeRO Stage 1。每个 GPU 只存储一部分参数的优化器状态。在优化器更新步骤中，先对梯度执行 reduce-scatter（每个 GPU 获得其分片归约后的梯度），再由本地优化器更新自己的分片，最后通过 all-gather 重新收集更新后的参数。

<!-- PDF page 281 -->

内存节省幅度随数据并行规模而变化。在采用 bf16 参数和 fp32 梯度的 8 路数据并行中，每个 GPU 的内存占用从每参数 18 字节降到约 7.5 字节，即降至原来的 1/2.4。确切公式取决于精度配置：

| 配置 | 不使用分布式优化器 | 使用分布式优化器（d 个 GPU） |
|---|---|---|
| fp16 参数、fp16 梯度 | 20 字节/参数 | 4 + 16/d 字节/参数 |
| bf16 参数、fp32 梯度 | 18 字节/参数 | 6 + 12/d 字节/参数 |
| fp32 参数、fp32 梯度 | 16 字节/参数 | 8 + 8/d 字节/参数 |

除基本分片外，该实现还包含多项优化。梯度在计算产生时被复制到连续缓冲区中，以便高效执行 reduce-scatter。通信可以与反向计算（`--overlap-grad-reduce`）以及下一次前向传播（`--overlap-param-gather`）重叠，从而隐藏大部分延迟。

```bash
--use-distributed-optimizer
--overlap-grad-reduce
--overlap-param-gather
```

### FP8 训练：下一代精度

从 FP32 演进到 FP16/BF16 带来了显著的加速和内存节省。NVIDIA 最新的 GPU（Hopper、Ada、Blackwell）通过原生 FP8 支持更进一步：与 FP16 相比，8 位浮点数使内存占用减半、吞吐量翻倍。

FP8 训练并不像更改 dtype 标志那样简单。8 位浮点数的动态范围远窄于 16 位，因此必须仔细缩放数值，避免上溢和下溢。Megatron 通过 Transformer Engine 处理这一问题；它跟踪张量的最大绝对值（amax），并动态调整缩放因子。`--fp8-amax-history-len` 参数控制计算缩放因子时要考虑多少个最近的 amax 值。

```bash
--fp8-format hybrid
--fp8-amax-history-len 1024
--fp8-amax-compute-algo max
--fp8-param-gather          # 以 FP8 格式收集参数，以节省通信量
```

<!-- PDF page 282 -->

`hybrid` 格式在前向传播中使用 E4M3（4 位指数、3 位尾数），在反向传播中使用 E5M2（5 位指数、2 位尾数），在范围与精度之间取得实践中表现良好的平衡。`--fp8-param-gather` 标志与分布式优化器配合时尤其有用：以 FP8 格式收集参数，可使 all-gather 的通信量减半。

FP8 需要硬件支持：NVIDIA H100、RTX 4090 或更新的 GPU，以及 Transformer Engine 1.1 或更高版本。如果具备这些硬件，加速效果相当可观：对大型矩阵乘法而言，速度通常是 BF16 的 1.5–2 倍。

### 什么时候需要 Megatron？

讨论了这么多张量并行、流水线并行、上下文并行和专家并行之后，一个自然的问题是：究竟什么时候才需要这些技术？答案取决于模型和硬件。

如果一个 Transformer 层能够轻松放进单个 GPU，而且计算速度足够快，就不需要 Megatron。状态分片（FSDP2 或 ZeRO）负责解决内存问题，数据并行负责扩展规模。在现代 GPU 上，大多数参数量低于 10B 的模型都属于这一类。

当遇到以下某个瓶颈时，就有必要使用 Megatron。第一，层的大小：如果隐藏维度为 16K 或更大，单个注意力层的权重矩阵可能无法放进一个 GPU，或者计算速度过慢。张量并行可以解决这个问题。第二，序列长度：如果训练使用 8K+ token 的上下文，激活内存会急剧增长，上下文并行或序列并行便不可或缺。第三，MoE 模型：专家并行是分布数百个专家的自然方式。第四，规模：当使用数百个 GPU 时，Megatron 优化后的通信模式所带来的效率收益会显著叠加。

如果这些情况都不适用——各层能放得下、序列长度适中、不使用 MoE，而且只在少量 GPU 上训练——单独使用状态分片就更简单，也已经足够。

### 实际训练配置

具体配置有助于巩固理解。以下示例基于真实的 Megatron 训练脚本。`pretrain_gpt.py` 脚本属于 Megatron-LM 仓库：

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git && cd Megatron-LM
```

该仓库在 `docs/` 中提供文档，在 `examples/` 中按模型组织示例脚本（例如 `examples/llama/`、`examples/gpt3/`、`examples/mixtral/`）。

**长上下文 LLaMA-3 8B（8 × 80GB GPU）：**

<!-- PDF page 283 -->

此配置在一个配备 8 个 GPU 的节点（A100-80GB、H100、H200 等）上，以 8K 上下文训练 LLaMA-3 8B 模型。

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 32 \
    --hidden-size 4096 \
    --ffn-hidden-size 14336 \
    --num-attention-heads 32 \
    --group-query-attention \
    --num-query-groups 8 \
    --seq-length 8192 \
    --tensor-model-parallel-size 1 \
    --context-parallel-size 2 \
    --sequence-parallel \
    --fp8-format hybrid \
    --fp8-param-gather \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --micro-batch-size 1 \
    --global-batch-size 128 \
    --max-position-embeddings 8192 \
    --mock-data \
    --bf16
```

模型架构标志定义了 LLaMA-3 8B 的结构。`--group-query-attention` 与 `--num-query-groups 8` 配合启用分组查询注意力（Grouped-Query Attention），让 32 个查询头共享 8 个 KV 头，显著减少 KV 缓存内存。对于并行配置，由于每一层都能放进一个 GPU，我们不使用张量并行（`--tensor-model-parallel-size 1`），而使用上下文并行（`--context-parallel-size 2`）将 8K 序列分布到 2 个 GPU 上。总共有 8 个 GPU，因此有效数据并行规模为 8 / (1 × 1 × 2) = 4；三个因子分别为张量、流水线（此处二者均为 1）和上下文并行度。这使得 `--global-batch-size 128` 对应每个数据并行副本 128 / 4 = 32 个样本，即每个梯度累积周期有 32 / `--micro-batch-size 1` = 32 个微批次。FP8 标志（`--fp8-format`、`--fp8-param-gather`）可在 Hopper 及更新的 GPU 上提供加速；对于 A100，应移除它们。对于 40GB GPU，可通过降低 `--num-layers`、`--hidden-size` 和 `--ffn-hidden-size` 来缩小模型。

**GPT-3 175B 规模（128 个 GPU）：**

<!-- PDF page 284 -->

此配置在 16 个节点（共 128 个 GPU）上扩展至 175B 参数，需要同时使用张量并行和流水线并行。

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 --nnodes=16 \
    pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 96 \
    --hidden-size 12288 \
    --num-attention-heads 96 \
    --seq-length 2048 \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 16 \
    --micro-batch-size 1 \
    --global-batch-size 1536 \
    --use-distributed-optimizer \
    --mock-data \
    --bf16
```

在这一规模下，隐藏维度为 12288 的单层可以受益于在节点内全部 8 个 GPU 上进行张量并行（`--tensor-model-parallel-size 8`）。96 层被分布到 16 个流水线阶段（`--pipeline-model-parallel-size 16`），每个阶段处理 6 层。有效数据并行度为 128 / (8 × 16) = 1，意味着所有 GPU 都专用于模型并行。较大的 `--global-batch-size 1536` 通过跨多个微批次的梯度累积实现。

**Mixtral 8x7B MoE（64 个 GPU）：**

此配置训练一个混合专家模型，将 8 个专家分布到 GPU 上。

<!-- PDF page 285 -->

<!-- 以下代码或输出跨原 PDF 第 284–285 页，合并列出。 -->

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=8 --nnodes=8 \
    pretrain_gpt.py \
    --use-mcore-models \
    --num-layers 32 \
    --hidden-size 4096 \
    --num-experts 8 \
    --expert-model-parallel-size 8 \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 4 \
    --moe-router-topk 2 \
    --moe-grouped-gemm \
    --moe-permute-fusion \
    --sequence-parallel \
    --use-distributed-optimizer \
    --overlap-grad-reduce \
    --overlap-param-gather \
    --micro-batch-size 1 \
    --global-batch-size 256 \
    --mock-data \
    --bf16
```

MoE 专用标志定义了稀疏架构：`--num-experts 8` 在每个 MoE 层创建 8 个专家网络，`--expert-model-parallel-size 8` 将它们分布到专家并行组内的 GPU 上，每个 GPU 一个专家。`--moe-router-topk 2` 表示每个 token 被路由到 2 个专家。优化标志 `--moe-grouped-gemm` 和 `--moe-permute-fusion` 分别对专家计算进行批处理、融合 token 重排操作，以提高效率。流水线并行（`--pipeline-model-parallel-size 4`）将 32 层分布到 4 个阶段。由于专家并行已经分散了计算，张量并行度设置为 1。

### 使用 Megatron 的完整训练示例

为了将所有内容串联起来，我们来看如何实际运行一个 Megatron 训练作业。本章的 `code/train_megatron_mcore.py` 脚本展示了几个关键部分：初始化分布式状态、使用 `TransformerConfig` 创建模型、用 Megatron 的 `DistributedDataParallel` 封装模型，以及运行具有正确梯度同步的训练循环。

在配备 4 个 GPU 的单节点上运行：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 \
code/train_megatron_mcore.py
```

对于多节点训练，需要指定集群拓扑。在节点 0 上运行：

```bash
CUDA_DEVICE_MAX_CONNECTIONS=1 torchrun --nproc_per_node=4 --nnodes=2 \
    --node_rank=0 \
    --master_addr=node0 --master_port=29500 \
    code/train_megatron_mcore.py
```

在节点 1 上运行相同命令，但改为 `--node_rank=1`。脚本使用 Megatron Core 的 `GPTModel`，其中已经内置张量并行，因此不必手动实现列并行和行并行模式。Megatron 的 DDP 包装器通过优化后的通信重叠来处理梯度同步，分布式优化器则自动分片优化器状态。

<!-- PDF page 286 -->

对于既需要计算分片又需要充分进行状态分片的模型，可以添加以下标志，将 Megatron 的张量并行与 Megatron-FSDP 结合起来：

```bash
--use-megatron-fsdp \
--data-parallel-sharding-strategy optim_grads_params \
--tensor-model-parallel-size 4 \
--overlap-grad-reduce \
--overlap-param-gather
```

这种组合兼具二者的优点：张量并行将大型矩阵乘法拆分到多个 GPU，而 FSDP 沿数据并行维度对参数、梯度和优化器状态进行分片。重叠标志确保通信尽可能与计算并发进行。

还有一些优化值得在生产环境中启用。`--tp-comm-overlap` 使张量并行的 all-reduce 与计算重叠。`--sequence-parallel` 沿序列维度对 LayerNorm 和 Dropout 进行分片，以减少激活内存。`--calculate-per-token-loss` 优化变长序列的梯度缩放。

除这些标志外，Megatron 还提供多项高级功能。虚拟流水线并行（交错调度）让每个 GPU 处理多个不连续的阶段，从而减少流水线气泡。分布式检查点保存和加载分片模型状态的速度最高可达朴素 PyTorch 检查点的 50 倍，并支持重新分片：可以保存一次 64 GPU 运行的检查点，再在 128 个 GPU 上加载。CUDA graphs 捕获整个训练迭代，并以极低的 CPU 开销重放。激活重计算允许在需要时，于反向传播中选择性地重新计算激活，以计算换取内存。

## 混合并行实践

我们已经介绍了各项并行技术：ZeRO 的状态分片、Megatron 的张量并行和流水线并行、用于长序列的序列并行和上下文并行，以及用于 MoE 模型的专家并行。但真实训练系统很少只使用其中一种。一个 70B 模型可能同时在节点内使用张量并行、跨节点使用流水线并行，并使用 FSDP 对优化器状态进行分片。这些部分如何组合起来？

### 双轴视角

关键在于，状态分片与计算分片作用于两个正交的轴。状态分片（FSDP、ZeRO）解决内存冗余：每个 GPU 只存储一部分参数和优化器状态，而不是存储全部内容。计算分片（张量<!-- PDF page 287 -->并行、流水线并行）解决计算负载问题：由多个 GPU 分担工作，而不是让一个 GPU 计算整层。

这两个轴彼此独立。可以只进行状态分片而不进行计算分片（采用 ZeRO-3 的 7B 模型），也可以只进行计算分片而不进行状态分片（采用 TP=8 且完整复制参数的 70B 模型），或者二者兼用（采用 TP、PP 和 FSDP 的 405B 模型）。选择取决于所遇到的瓶颈。

### 构建混合配置

下面逐步说明如何配置一个在 8 个节点、共 64 个 GPU 上训练的 70B 模型。每个节点有 8 个通过 NVLink 连接的 GPU；节点之间通过 InfiniBand 连接。

首先是张量并行。模型的隐藏维度为 8192，每个注意力层都有大型权重矩阵。我们设置 TP=4，将每层计算拆分到节点内的 4 个 GPU。这需要高带宽通信（NVLink），因此将 TP 组限制在单个节点内。

接下来考虑流水线并行。模型有 80 层，即使采用 TP=4，存储所有层的激活仍然很困难。我们设置 PP=2，将模型拆分成两个流水线阶段，每个阶段 40 层。流水线通信（在阶段之间发送激活）的频率低于 TP 通信，因此能够容忍较慢的节点间 InfiniBand。

最后是数据并行。采用 TP=4、PP=2 时，每个“模型副本”使用 8 个 GPU。总共有 64 个 GPU，因此 DP=8：八个副本并行处理不同的微批次。我们启用 FSDP，将优化器状态分片到这 8 个副本，以减少每个 GPU 的内存占用。

计算关系为：GPU 总数 = TP × PP × DP = 4 × 2 × 8 = 64。从单个 GPU 的角度看，它存储 1/8 的优化器状态（FSDP），计算每层的 1/4（TP），并负责模型深度的 1/2（PP）。

### 为什么有效

这种分层方法之所以有效，是因为每项技术针对不同的约束。FSDP 消除了冗余的优化器状态存储，这对于 Adam 的动量和方差张量至关重要。张量并行使那些无法放入单个 GPU，或者在单个 GPU 上执行过慢的矩阵乘法成为可能。流水线并行通过限制同时活跃的层数，约束激活内存。每项技术都有代价（通信开销、流水线气泡），但只要针对正确的瓶颈应用，收益就会超过成本。

### 选择配置

决策过程应当循序渐进。从简单方案开始，仅在需要时增加复杂度。

<!-- PDF page 288 -->

如果模型的各层能放进单个 GPU 且计算高效，只使用状态分片（FSDP 或 ZeRO-3）。这是最简单的配置，适用于现代 GPU 上大多数参数量低于 10–15B 的模型。

如果各层对于单个 GPU 来说过大或过慢，就加入张量并行。将 TP 保持在节点内，以利用 NVLink。根据层的大小，TP=2、4 或 8 是常见选择。

如果模型很深，或者需要扩展到许多节点，就加入流水线并行。PP 会引入气泡，因此应在必要时使用，而不要默认启用。

如果序列长度是瓶颈（8K+ token），就启用序列并行或上下文并行。它们可按并行度成比例地降低激活内存。

如果训练的是 MoE 模型，专家并行能够自然地分布专家。对于专家层，EP 通常会取代 TP，因为各个专家本身就是独立的计算。

### 运维中的实际问题

混合并行增加了运维复杂度。张量并行组必须放置在具有高速互连的 GPU 上；把一个 TP 组跨节点放置会严重损害性能。流水线并行需要调节微批次数，以尽量减少气泡开销。检查点处理也更加复杂：TP=4、PP=2 配置产生的检查点，未经重新分片就无法直接加载到 TP=8、PP=1 的配置中。

调试也变得更加困难。某个缺陷可能只在特定并行配置下出现，因而难以复现。因此，应从满足需求的最简单配置起步，逐步增加并行维度。

### 性能优化最佳实践

有了能够运行的混合配置之后，还有几项优化可以显著提高吞吐量。

影响最大的是通信重叠。默认情况下，通信与计算按顺序发生：GPU 先计算，再通信，然后继续计算。启用重叠之后，后续计算进行的同时，通信在后台进行。Megatron 提供了多个重叠标志：

```bash
--overlap-grad-reduce          # 将梯度 all-reduce 与反向传播重叠
--overlap-param-gather         # 将参数收集与前向传播重叠
--tp-comm-overlap              # 重叠张量并行的 all-reduce
```

对于内存优化，序列并行沿序列维度对 LayerNorm 和 Dropout 进行分片，从而减少激活内存。分布式优化器将<!-- PDF page 289 -->优化器状态分片到数据并行 rank。激活重计算通过在反向传播时重新计算激活而非保存激活，以计算换取内存。

```bash
--sequence-parallel
--use-distributed-optimizer
--recompute-activations        # 内存受限时使用
```

根据通信特征，有几条拓扑配置原则：张量并行和专家并行的通信密集，应将其保持在 NVLink 域内（同一节点）。流水线并行能够容忍较高延迟，可以跨节点。长序列的上下文并行在节点内效果最佳，但必要时也可以扩展到节点之间。

### 配置模式

生产训练配置中呈现出几种模式。对于参数量低于 10B 的稠密模型，张量并行通常没有必要：各层能放进单个 GPU，因此状态分片（FSDP 或 ZeRO）处理内存问题，数据并行负责规模扩展。对于更大的稠密模型（70B+），张量并行对于大型矩阵乘法变得不可或缺，通常在节点内采用 TP=4 或 TP=8。当所需 GPU 数超过一个 TP 组所能容纳的数量时，流水线并行提供另一个扩展维度。

MoE 模型遵循不同的模式。专家并行自然地分布专家，对于专家层往往完全取代张量并行。Mixtral 风格的 8x7B 模型可以使用 EP=8（每个 GPU 一个专家），不使用张量并行，再通过流水线并行划分深度。

当序列长度主导内存用量时，就需要上下文并行。对于 8K+ token 序列，CP=2 或 CP=4 可将激活内存减半或减至四分之一，而不必引入完整模型并行的复杂度。

## 选择正确的策略

有这么多并行技术可供选择，应该如何决定使用哪一种？答案取决于具体约束：模型大小、层的大小、序列长度、可用硬件，以及训练的是稠密模型还是 MoE 模型。

<!-- PDF page 290 -->

### 决策框架

![图 5.9：并行策略决策树](../assets/original/page-290-image-01.png)

*图 5.9：并行策略决策树。*

> 图中文字与分支说明：首先判断“模型大小 < 10B？”：是 → “DDP 或 ZeRO-1（最简单、最快）”；否 → 判断“模型大小 < 50B？”。此处是 → “ZeRO-2 或 FSDP2（对梯度分片）”；否 → 判断“单层能放进一个 GPU 吗？”。单层能放入时 → “ZeRO-3 或 FSDP2（完整状态分片）”；不能放入时 → 判断“序列长度 >= 8K？”。长序列分支是 → “FSDP2 + TP + CP（长序列）”；否 → 判断“模型大小 < 200B？”。此处是 → “FSDP2 + TP（50B–200B 模型）”；否 → 判断“多个节点？”。多节点分支是 → “FSDP2 + TP + PP（多节点扩展）”；否 → 判断“MoE 模型？”。MoE 分支是 → “FSDP2 + TP + EP（MoE 模型）”；否 → “FSDP2 + TP + PP（单节点，>200B）”。

图 5.9 提供了可视化指南。决策过程从最简单的问题开始：使用标准数据并行时，模型能否放入单个 GPU？如果可以，就使用 DDP，它最简单、也最高效。如果不行，下一个问题是单层能否放进单个 GPU。如果各层能放下而整个模型放不下，状态分片（FSDP2 或 ZeRO-3）就是答案。如果单个<!-- PDF page 291 -->层过大，就需要计算分片（张量并行）。在此基础上，流水线并行、上下文并行和专家并行等额外维度用于解决特定瓶颈。

### 理解权衡

各项技术在内存节省与通信开销之间采取不同的权衡。DDP 复制所有内容，通信效率最高，但不节省内存。ZeRO-1 只分片优化器状态，以极小的开销将内存占用大致减半。ZeRO-2 增加梯度分片，ZeRO-3 则分片所有内容，使内存占用随 GPU 数量增加而近乎线性缩减，但需要在每层计算之前执行 all-gather。

张量并行分片的是计算，而不只是存储。它按 TP 并行度成比例地减少每个 GPU 的内存占用和计算量，但要求每层内部进行高带宽通信（all-reduce）。因此，TP 最适合在节点内运行，利用 NVLink 提供带宽。

流水线并行按深度而非宽度分片。它会引入流水线气泡（空闲时间），但能够容忍延迟更高的通信，因此适合跨节点扩展。

### 具体的内存示例

为了更具体地说明，考虑一个使用 Adam 优化器、参数量为 70B 的模型。在 FP16 下，参数占用 140GB，梯度再占用 140GB，Adam 的优化器状态（FP32 主权重、动量、方差）占用 840GB，总计超过 1TB。

在 8 个 GPU 上使用 DDP 时，每个 GPU 都存储全部 1TB+ 内容。采用 ZeRO-1 时，优化器状态被分片：每个 GPU 存储 140GB 参数 + 140GB 梯度 + 105GB 优化器状态 = 385GB。采用 ZeRO-3 时，所有内容都被分片：每个 GPU 总共存储约 140GB（每种组成部分的 1/8）。内存随 GPU 数量线性缩放：增加 GPU，就能降低每个 GPU 的内存占用。

代价在于通信。ZeRO-3 必须在每层计算前对参数执行 all-gather，并在之后对梯度执行 reduce-scatter。对于层计算量相对于通信延迟较小的模型，这种开销可能很大。对于每层计算量可观的大模型，开销得到摊薄，ZeRO-3 的效果就很好。

## 总结

本章介绍了两种互补的方法，用于将模型训练扩展到超出单个 GPU 容量的规模。

状态分片（ZeRO、FSDP2）通过将参数、梯度和优化器状态分布到多个 GPU，消除内存冗余。ZeRO 的逐级阶段——从只对优化器分片（Stage 1），到完整参数分片（Stage 3）——允许你用通信<!-- PDF page 292 -->开销换取内存节省。ZeRO-Offload 和 ZeRO-Infinity 等扩展，在 GPU 显存耗尽时将数据转移到 CPU 内存和 NVMe，但会牺牲吞吐量。ZeRO++ 通过量化和分层分区优化多节点通信。

计算分片（Megatron）解决的是另一个问题：单层对单张 GPU 而言过大或过慢。张量并行将层内矩阵乘法拆分到多个 GPU；流水线并行将模型深度分布到不同流水线阶段；上下文并行和序列并行通过分片激活处理长序列；专家并行则自然地分布 MoE 专家。

关键在于这些方法彼此正交。状态分片减少内存冗余，计算分片减少每张 GPU 的计算负担。现代大规模训练会结合两者：节点内使用张量并行，利用 NVLink 提供的带宽；节点间使用流水线并行，容忍通信延迟；通过状态分片高效利用优化器内存。

决策框架是逐步增加复杂度。从能满足需求的最简单方案开始：对于低于 30B 参数的模型，通常仅状态分片即可。当层成为瓶颈时，加入张量并行；模型很深或需要多节点扩展时，加入流水线并行；序列很长时，加入上下文并行；MoE 模型则加入专家并行。每个维度都会增加复杂度，所以仅在需要时才添加。

至此，我们一直聚焦分布式训练，但训练只是问题的一半。模型训练完成后，还需要高效提供服务。本书下一部分转向分布式推理：如何大规模运行大模型、处理高吞吐工作负载，以及在生产环境中提供模型服务。

## 代码摘要

- `deepspeed.initialize()`：使用 ZeRO 配置初始化 DeepSpeed engine。
- `deepspeed.DeepSpeedEngine`：用于模型训练的 DeepSpeed engine 包装器。
- `megatron.core.parallel_state`：Megatron 并行状态管理。
- `megatron.core.tensor_parallel`：Megatron 张量并行工具。
- `megatron.core.pipeline_parallel`：Megatron 流水线并行工具。
- `deepspeed.zero.Init()`：DeepSpeed ZeRO 初始化上下文管理器。
- `deepspeed.zero.OffloadOptimizerConfig`：ZeRO-Offload 配置。
- `deepspeed.zero.OffloadParamConfig`：ZeRO-Infinity 参数卸载配置。

<!-- PDF page 293 -->

- `megatron.model.parallel.layers.ColumnParallelLinear`：用于张量并行的列并行线性层。
- `megatron.model.parallel.layers.RowParallelLinear`：用于张量并行的行并行线性层。

## 有用链接

### DeepSpeed 与 ZeRO

- ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（2020）：<https://arxiv.org/abs/1910.02054>
- ZeRO-Offload: Democratizing Billion-Scale Model Training（2021）：<https://arxiv.org/abs/2101.06840>
- ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning（2021）：<https://arxiv.org/abs/2104.07857>
- ZeRO++: Extremely Efficient Collective Communication for Giant Model Training（2023）：<https://arxiv.org/abs/2306.10209>
- DeepSpeed 文档：<https://www.deepspeed.ai/>
- DeepSpeed GitHub：<https://github.com/microsoft/DeepSpeed>

### Megatron-LM

- Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism（2019）：<https://arxiv.org/abs/1909.08053>
- Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM（2021）：<https://arxiv.org/abs/2104.04473>
- Reducing Activation Recomputation in Large Transformer Models（2023）：<https://arxiv.org/abs/2205.05198>
- Megatron-LM GitHub：<https://github.com/NVIDIA/Megatron-LM>
- Megatron Core 文档：<https://docs.nvidia.com/megatron-core/>

### 集成框架

- Colossal-AI：<https://colossalai.org/>
- NVIDIA NeMo：<https://docs.nvidia.com/nemo-framework/>

<!-- PDF page 294 -->

### 研究

- Arctic Long Sequence Training: Scalable Training for Multi-Million Token Sequences（2025）：<https://arxiv.org/abs/2507.19845>
- SuperOffload: Large-Scale LLM Training on Superchips（2025）：<https://arxiv.org/abs/2502.19811>
- ZenFlow: Stall-Free Offloading Engine（2025）：<https://arxiv.org/abs/2502.07846>
- DeepCompile: Compiler Optimization for Distributed Training（2025）：<https://arxiv.org/abs/2505.11432>
- Universal Checkpointing for Large-Scale Training（2024）：<https://arxiv.org/abs/2503.15758>
- Ring Attention with Blockwise Transformers for Near-Infinite Context（2024）：<https://arxiv.org/abs/2310.01889>
- DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models（2023）：<https://arxiv.org/abs/2309.14509>

## 参考资料

1. Rajbhandari 等，"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"（2020）。<https://arxiv.org/abs/1910.02054>
2. Shoeybi 等，"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"（2019）。<https://arxiv.org/abs/1909.08053>
3. Wang 等，"ZeRO++: Extremely Efficient Collective Communication for Giant Model Training"（2023）。<https://arxiv.org/abs/2306.10209>。每次前向传播都需要 all-gather 来重建参数；每次反向传播也一样，并额外使用 reduce-scatter 处理梯度。对于多节点集群上的大模型，这些通信可能占据训练耗时的主要部分。
4. Shoeybi 等，"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"，arXiv:1909.08053，2019。<https://arxiv.org/abs/1909.08053>
5. Narayanan 等，"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"，SC 2021。<https://arxiv.org/abs/2104.04473>
6. Huang 等，"GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism"，NeurIPS 2019。<https://arxiv.org/abs/1811.06965>

<!-- PDF page 295 -->

7. Korthikanti 等，"Reducing Activation Recomputation in Large Transformer Models"，MLSys 2023。<https://arxiv.org/abs/2205.05198>
8. Liu 等，"Ring Attention with Blockwise Transformers for Near-Infinite Context"，ICLR 2024。<https://arxiv.org/abs/2310.01889>
9. Jacobs 等，"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"，arXiv 2023。<https://arxiv.org/abs/2309.14509>
10. DeepEP 是 DeepSeek 开源的专家并行通信库。<https://github.com/deepseek-ai/DeepEP>
11. Colossal-AI：<https://colossalai.org/>
12. Colossal-AI 的 Gemini 异构内存管理器，不是 Google 的 Gemini：<https://colossalai.org/docs/advanced_tutorials/meet_gemini/>
13. NVIDIA Megatron Core，"Megatron-FSDP"。<https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/megatron_fsdp.html>

## 练习

### 比较 ZeRO 各阶段

实现基准测试，在相同模型上比较 DeepSpeed ZeRO 阶段 1、2 和 3。

要求：

- 训练一个 7B 参数模型，GPU 受限时可使用更小模型。
- 测试 ZeRO Stage 1，即优化器状态分区。
- 测试 ZeRO Stage 2，进一步加入梯度分区。
- 测试 ZeRO Stage 3，再加入参数分区。
- 对每个阶段测量每个设备的 GPU 显存峰值、训练吞吐量（token／秒）和通信开销。
- 生成比较表和内存用量分解。

测试你的实现，代码跨原 PDF 第 295–296 页：

<!-- PDF page 296 -->

```python
import deepspeed
import torch

def benchmark_zero_stage(model, stage: int, num_steps: int = 100):
    """对指定ZeRO阶段进行基准测试。"""
    ds_config = {
        "train_batch_size": 32,
        "zero_optimization": {
            "stage": stage,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
        },
        "bf16": {"enabled": True},
    }
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config=ds_config,
    )
    # 对训练进行基准测试
    memory, throughput = run_training(model_engine, num_steps)
    return memory, throughput

# 比较各阶段
results = {}
for stage in [1, 2, 3]:
    model = create_model()  # 每个阶段创建新模型
    memory, throughput = benchmark_zero_stage(model, stage)
    results[f"ZeRO-{stage}"] = {"memory_gb": memory, "throughput": throughput}
print("Stage | Memory (GB) | Throughput (tok/s)")
for name, metrics in results.items():
    print(f"{name} | {metrics['memory_gb']:.1f} | {metrics['throughput']:.1f}")
```

### 实现 CPU 卸载

配置并测试 DeepSpeed ZeRO-Offload，用于训练超过 GPU 显存容量的模型。

要求：

- 配置带 CPU 卸载的 ZeRO Stage 3。
- 测试优化器状态卸载。

<!-- PDF page 297 -->

- 测试参数卸载。
- 测量最大可训练模型大小、相对于纯 GPU 方案的训练吞吐量、CPU 内存使用量和 PCIe 带宽利用率。

测试你的实现，代码跨原 PDF 第 297–298 页：

<!-- PDF page 298 -->

```python
import deepspeed
# 带完整CPU卸载的ZeRO-3
offload_config = {
    "train_batch_size": 8,
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True,
        },
        "offload_param": {
            "device": "cpu",
            "pin_memory": True,
        },
        "overlap_comm": True,
        "contiguous_gradients": True,
    },
    "bf16": {"enabled": True},
}
# 测试逐渐增大的模型
model_sizes = ["1B", "3B", "7B", "13B"]
for size in model_sizes:
    try:
        model = create_model(size)
        engine, _, _, _ = deepspeed.initialize(model=model, config=offload_config)
        # 测量内存与吞吐量
        gpu_mem = torch.cuda.max_memory_allocated() / 1e9
        cpu_mem = get_cpu_memory_usage()
        throughput = benchmark_throughput(engine, num_steps=10)
        print(f"{size}: GPU={gpu_mem:.1f}GB, CPU={cpu_mem:.1f}GB, {throughput:.1f} tok/s")
    except RuntimeError as e:
        print(f"{size}: OOM - {e}")
        break
```

### 实现张量并行

实现简化的张量并行线性层，理解 Megatron 风格的并行方式。

要求：

- 类签名：

```python
class ColumnParallelLinear(nn.Module):
    """采用列并行的线性层。"""
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

class RowParallelLinear(nn.Module):
    """采用行并行的线性层。"""
    def __init__(self, in_features: int, out_features: int, world_size: int, rank: int):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
```

- 列并行：在 rank 之间切分输出特征。
- 行并行：在 rank 之间切分输入特征。
- 为行并行输出实现 AllReduce。
- 与标准线性层比较，验证正确性。

<!-- PDF page 299 -->

测试你的实现：

```python
import torch
import torch.distributed as dist
# 创建并行层
world_size = dist.get_world_size()
rank = dist.get_rank()
col_linear = ColumnParallelLinear(1024, 4096, world_size, rank).cuda()
row_linear = RowParallelLinear(4096, 1024, world_size, rank).cuda()
# 测试前向传播
x = torch.randn(32, 1024).cuda()
y = col_linear(x)  # 形状：(32, 4096 // world_size)
z = row_linear(y)  # AllReduce后形状：(32, 1024)
print(f"Rank {rank}: input={x.shape}, after col={y.shape}, after row={z.shape}")
# 验证正确性：收集输出并与标准线性层比较
```

### 实现流水线并行

创建一个使用 micro-batch 的简单流水线并行训练循环。

要求：

- 将模型拆分为 N 个流水线阶段。
- 实现 1F1B（一次前向、一次反向）调度。
- 处理 micro-batch 累积。
- 测量流水线气泡开销。
- 与数据并行基线比较。

测试你的实现，代码跨原 PDF 第 299–300 页：

<!-- PDF page 300 -->

```python
class PipelineStage(nn.Module):
    """一个流水线阶段。"""
    def __init__(self, layers: nn.ModuleList, stage_id: int):
        super().__init__()
        self.layers = layers
        self.stage_id = stage_id

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class PipelineParallel:
    def __init__(self, model: nn.Module, num_stages: int, num_microbatches: int):
        self.stages = self.split_model(model, num_stages)
        self.num_microbatches = num_microbatches

    def split_model(self, model, num_stages) -> list:
        """将模型拆分为流水线阶段。"""
        pass

    def forward_backward(self, batch):
        """执行1F1B调度。"""
        pass

# 测试流水线并行
model = create_transformer(num_layers=24)
pp = PipelineParallel(model, num_stages=4, num_microbatches=8)
batch = torch.randn(64, 512, 1024).cuda()
loss = pp.forward_backward(batch)
print(f"Pipeline loss: {loss.item():.4f}")
```

### 配置混合并行

设置结合数据并行、张量并行和流水线并行的训练配置。

要求：

- 配置 3D 并行，即 DP × TP × PP。
- 示例：8 张 GPU，DP=2、TP=2、PP=2。
- 验证进程组设置正确。
- 测量相对于单一维度并行的扩展效率。
- 记录各个维度的通信模式。

测试你的实现，代码跨原 PDF 第 300–301 页：

<!-- PDF page 301 -->

```python
import torch.distributed as dist

def setup_3d_parallelism(world_size: int, dp: int, tp: int, pp: int):
    """设置3D并行的进程组。"""
    assert dp * tp * pp == world_size, "DP × TP × PP must equal world_size"
    rank = dist.get_rank()
    # 计算在三维网格中的位置
    dp_rank = rank // (tp * pp)
    tp_rank = (rank // pp) % tp
    pp_rank = rank % pp
    # 创建进程组
    # 数据并行组：TP和PP位置相同
    # 张量并行组：DP和PP位置相同
    # 流水线并行组：DP和TP位置相同
    return dp_rank, tp_rank, pp_rank, dp_group, tp_group, pp_group

# 使用8张GPU测试：DP=2、TP=2、PP=2
dp_rank, tp_rank, pp_rank, dp_group, tp_group, pp_group = setup_3d_parallelism(
    world_size=8, dp=2, tp=2, pp=2
)
print(f"Rank {dist.get_rank()}: DP={dp_rank}, TP={tp_rank}, PP={pp_rank}")
print(f"DP group size: {dist.get_world_size(dp_group)}")
print(f"TP group size: {dist.get_world_size(tp_group)}")
print(f"PP group size: {dist.get_world_size(pp_group)}")
```

> 译注：原书仅以注释提示创建进程组，并未定义返回的 `dp_group`、`tp_group`、`pp_group`；这里保留练习的不完整实现，不代为补全。

## 预期学习成果

完成这些练习后，你应该能够：

- 比较并选择适合自己工作负载的 ZeRO 阶段。
- 配置 CPU 卸载，在 GPU 显存有限时训练大模型。
- 理解张量并行并实现并行线性层。
- 实现具有高效调度的流水线并行。
- 配置混合 3D 并行，尽可能扩大规模。
- 分析不同并行策略的通信模式。

<!-- PDF page 302 -->

## 获取本书 PDF 版本及更多资源

扫描二维码，或访问 <https://packtpub.com/unlock>。按书名搜索本书，确认版本，然后按照页面步骤操作。

![原书资源解锁二维码](../assets/original/page-302-image-01.png)

![立即解锁（UNLOCK NOW）](../assets/original/page-302-image-02.png)

注意：请备好购买发票。直接从 Packt 购买时不需要发票。

<!-- PDF page 303 -->

<!-- 原PDF此页为空白，已实际查看源页渲染确认，保留物理页标。 -->

<!-- source: PDF pages 208–253; chapter 04 -->

<!-- PDF page 208 -->

# 第 4 章 使用全分片数据并行（FSDP）扩展训练规模

*通过参数分片，训练超出单张 GPU 显存容量的模型*

> 数据中心是新的计算单元。
>
> ——NVIDIA 首席执行官黄仁勋

## 从 DDP 到 FSDP

全分片数据并行（Fully Sharded Data Parallel，FSDP）是一种训练策略：它将模型参数、梯度和优化器状态分片到多个设备上，使每个设备只持有完整模型的一部分。在第 3 章中，我们使用了 DDP，它在每张 GPU 上复制整个模型；当模型能够装入单张 GPU 的显存时，这种方法很有效。当模型（加上梯度和优化器状态）超过该显存容量时，DDP 就不再可行。FSDP 通过将模型及其训练状态分布到多张 GPU 上来解决这一问题，从而使你能够训练超过任一单独设备显存容量的模型。

PyTorch 为 GPU 训练提供了两种主要的 FSDP API，此外还为 TPU 提供了单独的实现：

- **FSDP1（`FullyShardedDataParallel`）**：最初的包装类，采用扁平参数方法。

<!-- PDF page 209 -->

- **FSDP2（`fully_shard()`）**：较新的逐参数分片设计，通过 `fully_shard()` 使用。它更简单、更灵活，也是 PyTorch 的发展方向。
- **通过 SPMD 实现的 FSDP（`SpmdFullyShardedDataParallel`）**：面向 XLA/TPU 设备，使用 GSPMD 进行自动并行化。

本章讨论参数分片、all-gather 和 reduce-scatter 等同时适用于这两种 API 的通用技术时，统一使用不带数字的 FSDP 名称。需要区分时，则明确写作 FSDP1 或 FSDP2。

本章重点介绍用于 GPU 训练的 FSDP2；对于 CUDA 设备上的新项目，这是推荐采用的方法。FSDP1 仍然可用，也仍用于生产代码库；例如，Wan2.2 将 PyTorch FSDP 与 DeepSpeed Ulysses 结合，用于多 GPU 推理。[1] 下文先概述 FSDP1，然后重点介绍 FSDP2。有关 TPU 训练，请参阅“通过 SPMD 为 TPU/XLA 实现 FSDP”一节。

## 为什么 FSDP 能支持超出显存容量的模型

基本思路很直接：不再让每张 GPU 都保存完整模型，而是将模型拆分。每张 GPU 持有一份参数分片。在前向传播期间，通过 all-gather 收集所需参数。在反向传播期间，计算本地分片上的梯度，然后通过 reduce-scatter 在 GPU 之间进行聚合。

> 译注（原书表述差异）：这里的“在本地分片上计算梯度”沿用原文措辞；原书随后在图 4.2 及其正文中明确描述为先基于临时收集的完整参数计算梯度，再将归约后的梯度分片。两处表述应结合阅读。

下面进一步分析其重要性。使用 DDP 训练大型模型时，每张 GPU 都需要存储：

1. **模型参数**：即权重本身。对于以 BF16 表示的 7B 参数模型，大小为 7B × 2 字节 = 14 GB。
2. **梯度**：与参数大小相同。BF16 梯度还需要 14 GB。
3. **优化器状态**：对于 Adam，以 FP32 存储的动量和方差占用相当于两份 FP32 参数的空间，即 7B × 4 字节 × 2 = 56 GB。
4. **激活值**：取决于批大小和序列长度，但对于大型模型，很容易达到数十 GB。

因此，对于使用 Adam 的 7B 模型，仅参数、梯度和优化器状态，每张 GPU 就需要 14 + 14 + 56 = 84 GB，已经超过一张 80 GB H100 的容量，而且这还没有计入激活值。混合精度 Adam 还会保留一份 FP32 主权重副本（7B 模型额外需要约 28 GB），因此实际的 DDP 占用更接近 112 GB。使用 FSDP 时，这些组成部分会分片到各张 GPU：每个设备持有每一部分的 1/N（N 为 GPU 数量）。使用 8 张 GPU 时，上述三项在每张 GPU 上的占用为 84 / 8 = 10.5 GB，从而为激活值留出空间。在实践中，这意味着同一个 7B 模型可以通过 FSDP 装入 8 张 GPU，而使用 DDP 时却无法装入单张 80 GB GPU。

<!-- PDF page 210 -->

![图 4.1：7B 模型的每 GPU 显存占用：DDP 与 FSDP](../assets/original/page-210-image-01.png)

*图 4.1：7B 模型的每 GPU 显存占用：DDP 与 FSDP。*

图中文字对照：Number of GPUs＝GPU 数量；Memory per GPU (GB)＝每 GPU 显存占用（GB）；DDP (full model/opt per GPU)＝DDP（每张 GPU 保存完整模型／优化器状态）；FSDP (sharded per GPU)＝FSDP（每张 GPU 保存分片）；80 GB GPU (e.g. H100)＝80 GB GPU（例如 H100）；Memory (GB)＝显存占用（GB）；80 GB limit＝80 GB 容量上限；Parameters＝参数；Gradients＝梯度；Optimizer states＝优化器状态；FSDP (N=8)＝FSDP（N=8）。

图 4.1 展示了这一比较：使用 DDP 时，每张 GPU 都持有完整的 84 GB 数据（参数、梯度和优化器状态），超出 80 GB 设备的容量；使用 FSDP 时，每张 GPU 的显存占用按 84/N 下降，使用 8 张 GPU 时，每张仅占用 10.5 GB，能够为激活值留出空间。

> **注意：激活值不参与分片**
>
> FSDP 只对参数、梯度和优化器状态进行分片，不对激活值分片。在前向和反向传播期间，每张 GPU 仍然需要为自己处理的那部分批次存储激活值，因此激活值显存仍是每张 GPU 都要承担的开销。激活检查点等技术（在反向传播期间重新计算激活值，而不是存储它们）通常会与 FSDP 结合使用，为临时通过 all-gather 收集的参数腾出空间。

## FSDP 如何工作

FSDP 的核心思想源于微软研究院在 2019 年发表的 ZeRO（Zero Redundancy Optimizer，零冗余优化器）论文。[2] ZeRO 指出，在数据并行训练中，每张 GPU 都保存完整的模型、梯度和优化器状态副本，其中大部分是冗余的。将它们划分到各张 GPU，并仅在需要时进行收集，就可以在不改变底层数据并行算法的前提下，训练大得多的模型。第 5 章将详细介绍 ZeRO；这里重点介绍 PyTorch 对这些思想的原生实现。

PyTorch 的 FSDP 通过两种集合通信操作实现这一思想。前向传播期间，当某一层需要其参数时，FSDP 会从所有 GPU 通过 all-gather 收集这些参数，临时重建完整的参数张量（参见第 1 章）。该层完成计算后，收集得到的

<!-- PDF page 211 -->

参数便会被释放。反向传播期间，先在本地基于完整的（临时收集的）参数计算梯度，然后在 GPU 之间执行 reduce-scatter，使每张 GPU 最终持有聚合后梯度中属于自己的分片（参见第 1 章）。

![图 4.2：FSDP：前向传播中的 All-Gather 与反向传播中的 Reduce-Scatter](../assets/original/page-211-image-01.png)

*图 4.2：FSDP：前向传播中的 All-Gather 与反向传播中的 Reduce-Scatter。*

图中文字对照：Forward Pass: All-Gather＝前向传播：全收集；Backward Pass: Reduce-Scatter＝反向传播：归约散播；1. Parameters are Sharded (1/N)＝1. 参数已分片（1/N）；2. Parameters Reconstructed for Forward＝2. 为前向传播重建参数；1. Gradients Computed for Full Layer＝1. 计算完整层的梯度；2. Gradients Reduced & Sharded (1/N)＝2. 梯度经归约后分片（1/N）；Collectives＝集合通信；Rank 0–3＝进程秩 0–3；Full P＝完整参数 P；P0–P3 为参数分片；∇Full 表示完整梯度；ΣG₀–ΣG₃ 表示归约后的各梯度分片。

图 4.2 展示了这两个步骤。在左图（前向传播）中，每个 rank 持有一份参数分片（1/N）；执行 All-Gather 后，每个 rank 都会临时拥有完整参数。在右图（反向传播）中，每个 rank 都有完整梯度；执行 Reduce-Scatter 后，每个 rank 只保留归约后梯度中属于自己的分片（1/N）。

关键在于，并不需要同时持有所有参数。神经网络按顺序处理各层：先前向计算第 1 层，再计算第 2 层，依此类推。FSDP 利用这一点，通过 all-gather 收集当前层的参数，使用后释放，再进入下一层。这也是激活检查点与 FSDP 很适合配合使用的原因：它降低了激活值占用的显存，为临时通过 all-gather 收集的参数留出空间。

## FSDP1 与 FSDP2：演进历程

PyTorch 最初的 FSDP（2021 年发布，通常称为 FSDP1）采用了借鉴 FairScale 实现的扁平参数设计。它将被包装模块中的所有参数展平为一个连续的 `FlatParameter` 张量，然后在 GPU 之间对该张量进行分片。这种方法有效，但存在局限：同一组中的所有参数必须具有相同的 dtype，冻结参数需要单独分组，而且展平操作使编译器更难优化通信模式。

<!-- PDF page 212 -->

FSDP2（于 2024 年通过 PyTorch RFC #114299 引入[3]）采用了不同的方法：使用带有 `Shard(0)` 的 `DTensor` 进行逐参数分片。它不再展平参数，而是独立地沿第 0 维对每个参数张量分片。在 4 张 GPU 上，形状为 `(4096, 1024)` 的线性层权重会变为 4 个形状为 `(1024, 1024)` 的分片，每个 rank 持有四分之一的行。不再需要展平，也不再有 `FlatParameter` 类。当第 0 维不能被 world size 整除时，FSDP2 会填充张量；对于非常小的参数，则可能采用复制而不是分片。

![图 4.3：FSDP1 与 FSDP2 的参数布局](../assets/original/page-212-image-01.png)

*图 4.3：FSDP1 与 FSDP2 的参数布局。*

图中文字对照：FSDP1: FlatParameter＝FSDP1：扁平参数；FSDP2: Per-Parameter Sharding＝FSDP2：逐参数分片；Original Parameters＝原始参数；Flatten & Concatenate＝展平并拼接；Shard across N ranks＝跨 N 个 rank 分片；Sharded (N=4)＝分片后（N=4）；Each rank holds 1/N of FlatParameter＝每个 rank 持有 FlatParameter 的 1/N；Shard each on dim 0＝分别沿第 0 维分片；Per-Parameter Sharding (N=4)＝逐参数分片（N=4）；Each rank holds dim-0 shard of every parameter＝每个 rank 持有每个参数沿第 0 维切出的分片；Rank 0–3＝进程秩 0–3。原始参数形状为 W1 `(4096,1024)`、W2 `(1024,)`、W3 `(1024,4096)`；逐参数分片后依次为 `(1024,1024) ×4`、`(256,) ×4`、`(256,4096) ×4`。

图 4.3 展示了二者的区别。FSDP1（左）先将参数 W1、W2、W3 拼接为一个扁平张量，再跨 rank 分片。FSDP2（右）独立地沿第 0 维对每个参数进行分片，每个 rank 持有每个参数的一部分。

逐参数设计更简单（约 3 千行代码，而 FSDP1 约为 1.4 万行），也更灵活。你可以混用不同 dtype（部分参数为 fp8，其他参数为 bf16），将冻结参数和可训练参数放在同一组，不经过收集就保存分片检查点，并让编译器能够看到各个参数，从而更好地优化。集合通信操作仍然相同，即 All-Gather 和 Reduce-Scatter，但参数布局有了根本变化。

## 原始 FSDP（FSDP1）

原始 FSDP（通常称为 FSDP1）是 `torch.distributed.fsdp` 中的包装类 `FullyShardedDataParallel`。它将每个被包装模块的参数展平为单个 `FlatParameter` 对象（该类的一个实例），再跨 rank 对其进行分片；同样的 all-gather 和

<!-- PDF page 213 -->

reduce-scatter 思想也适用。使用方式类似于 DDP：先包装模型（或通过 `wrap()` 包装子模块），然后照常训练。

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3 风格
    device_id=torch.cuda.current_device(),
)
```

可以使用 `FSDP.set_state_dict_type()` 以及 `StateDictConfig` / `OptimStateDictConfig` 处理检查点；混合精度通过 `MixedPrecision` 配置。

尽管 FSDP2 是新项目推荐采用的 API，但 FSDP1 仍然具有价值，其技术原因并不只是旧项目的惯性。以开源视频生成模型 Wan2.2 为例，它仍在使用 FSDP1。[1]

首先，Wan2.2 依靠 DeepSpeed Ulysses 实现序列并行，以处理高分辨率视频帧。Ulysses 使用特定的 all-to-all 模式分配注意力头，这些模式已围绕 FSDP1 接口经过充分打磨。虽然 FSDP2 的 `DeviceMesh` 面向多维并行设计，但在 FSDP + Ulysses 的混合配置中，FSDP1 接入 `distributed_c10d` 进程组调用的钩子往往更加稳定、可预测。

其次，混合专家架构（总参数量 27B／激活参数量 14B）要求对非均匀分片进行精确控制。当专家在不同时间步之间动态换入换出或卸载时，FSDP1 通过 `ModuleWrapPolicy` 提供的手动包装策略能让开发者进行细粒度控制；对于这种用例，它往往比 FSDP2 的 `fully_shard` 标注更容易调试。

第三，该模型使用 UMT5-XXL 进行文本编码，这是一个庞大的冻结参数块。Hugging Face 生态中的许多优化 T5 包装器都是为 FSDP1 的 `ShardedGradScaler` 和自动包装策略构建的。将整个流水线（编码器 + DiT + VAE）迁移到 FSDP2，需要重写 T5 集成，以避免混合版本带来的分布式错误。

当你接触或扩展这类项目时，理解 FSDP1 的包装类风格和扁平参数行为就十分必要。

<!-- PDF page 214 -->

## FSDP2：逐参数分片 API

对于新项目，FSDP2 提供了更清晰的设计。它不再通过一个类来包装模块，而是使用 `fully_shard()` 函数原地修改模块，因此更偏向函数式，也更易组合。这与最初采用类似 DDP 包装类的 FSDP 有显著区别。

以下展示了 API 的形式。完整可运行示例位于 `code/train_fsdp2.py`：

```bash
torchrun --nproc_per_node=2 code/train_fsdp2.py
```

核心模式如下：

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.device_mesh import init_device_mesh

# 初始化设备网格
mesh = init_device_mesh("cuda", (world_size,))

# 对模型应用 FSDP
fully_shard(
    model,
    mesh=mesh,
    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
)
```

与原始 FSDP 的关键区别在于，`fully_shard()` 原地修改模型。它不会返回一个经过包装的模型；你的模型本身就成为 FSDP 模型。这使其更容易与其他变换组合，也能更好地配合 `torch.compile`。

使用分层分片（每个块单独包装）的最简 Transformer 示例见 `code/fsdp2_basic.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_basic.py
```

<!-- PDF page 215 -->

## 设备网格：基础

`DeviceMesh` 是 PyTorch 中的一种新抽象，用于表示设备的逻辑排列。对于 FSDP，通常使用一维网格（所有 GPU 都在同一个维度上）：

```python
from torch.distributed.device_mesh import init_device_mesh

# 标准 FSDP 使用的一维网格（4 张 GPU）
mesh = init_device_mesh("cuda", (4,))
```

这样会创建一个将所有 GPU 排列在单个维度上的网格。对于 4 张 GPU，这个排列就是 `[0, 1, 2, 3]`。

在超大规模集群中，跨所有 GPU 进行完全分片可能产生过多的跨节点通信。混合分片数据并行（Hybrid Sharded Data Parallel，HSDP）通过仅在每个节点内对参数分片、在节点之间进行复制来解决这一问题，以部分显存换取节点间流量的减少。我们将在“混合分片”一节详细介绍 HSDP；这里先展示如何设置二维网格：

```python
# 用于混合分片的二维网格
# 2 个节点 × 每节点 4 张 GPU = 共 8 张 GPU
mesh = init_device_mesh("cuda", (2, 4))
```

这样会将 GPU 排列为二维网格，适用于希望在节点内分片、在节点间复制的超大规模训练。

![图 4.4：设备网格：一维（FSDP）与二维（HSDP）](../assets/original/page-215-image-01.png)

*图 4.4：设备网格：一维（FSDP）与二维（HSDP）。*

图中文字对照：1D Mesh (FSDP)＝一维网格（FSDP）；2D Mesh (HSDP)＝二维网格（HSDP）；N0、N1＝节点 0、节点 1；R0–R7＝进程秩 0–7。

图 4.4 展示了这两种网格配置。在一维网格（左图）中，标记为 R0–R3 的四张 GPU 构成一个分片组，每张 GPU 持有每个参数的不同分片。在二维网格（右图）中，N0 和 N1 表示两个物理节点（例如，通过 InfiniBand 连接的两台服务器）。

<!-- PDF page 216 -->

在每个节点内，GPU 沿第 1 维（绿色箭头）进行分片，因此 N0 中的 R0–R3 各自持有不同的参数分片。在节点之间，位于相同位置的 GPU 沿第 0 维（红色箭头）共享相同的分片，即 N0 中的 R0 与 N1 中的 R4 持有相同数据。这种混合方法将大量 all-gather 流量保留在高速节点内互连（NVLink）上，只通过较慢的节点间网络交换梯度。

## 关键参数

`fully_shard()` 函数接受多个控制分片行为的参数。`mesh` 参数指定用于分片的 `DeviceMesh`，标准 FSDP 通常使用一维网格，混合分片（HSDP）则使用二维网格。

最重要的参数是 `reshard_after_forward`，它控制显存与通信之间的权衡。设置为 `True`（默认值）时，每层前向传播结束后立即重新对参数分片，以释放显存，但反向传播期间需要额外执行一次 all-gather。这对应 ZeRO-3 的行为。设置为 `False` 时，前向传播之后仍将参数保留在显存中，虽然占用更多显存，但省去了反向传播中的 all-gather，类似于 ZeRO-2。还可以传入整数，将参数重新分片到一个中间规模；例如，`reshard_after_forward=2` 只在 2 张 GPU 上分片，而非所有 GPU，其行为模仿了 ZeRO++ 的 hybrid parameter zero（hpZ）。

对于大多数显存受限场景，默认值 `True` 是合适的选择。如果显存仍有余量，而通信是瓶颈，可以尝试 `False`。

![图 4.5：reshard_after_forward：True 与 False](../assets/original/page-216-image-01.png)

*图 4.5：`reshard_after_forward`：`True` 与 `False`。*

图中文字对照：Fwd＝前向传播；Bwd＝反向传播；AG＝All-Gather（全收集）；RS＝Reduce-Scatter（归约散播）；L1、L2＝第 1、2 层计算；free＝释放；keep＝保留。上下两幅分别对应 `reshard_after_forward=True` 和 `reshard_after_forward=False`。

<!-- PDF page 217 -->

图 4.5 比较了这两种模式。每行展示一个两层模型的前向（Fwd）或反向（Bwd）传播。彩色块的含义如下：AG（All-Gather，紫色）用于收集分片参数，L1/L2（Compute，黄色）表示层计算，RS（Reduce-Scatter，红色）用于分发梯度。当 `reshard_after_forward=True`（上图）时，每层前向传播后都会释放参数（标记为“free”），反向传播时必须再次通过 all-gather 收集参数；这能保持较低的显存占用，但会使 all-gather 通信量翻倍。当设置为 `False`（下图）时，前向传播之后参数仍保留在显存中（标记为“keep”），因此反向传播完全跳过 all-gather；峰值显存占用更高，但通信量更少。

混合精度通过 `mp_policy` 配置。需要指定参数存储使用的 `param_dtype`（例如 `torch.bfloat16`）、梯度归约使用的 `reduce_dtype`（为保证数值稳定性，通常使用 `torch.float32`），还可以选择指定层输出的 `output_dtype`：

```python
mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
)
```

由于 FSDP2 对每个参数单独分片，而不是展平到单个缓冲区中，因此可以自由混用 dtype，例如某些层使用 fp8，另一些层使用 bf16。原始 FSDP 则要求同一组中的所有参数具有相同的 dtype。

最后，在 GPU 显存耗尽时，可以通过 `offload_policy` 启用 CPU 卸载：

```python
from torch.distributed.fsdp import CPUOffloadPolicy

fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
```

卸载会带来性能开销，因此应在其他显存优化方法都用尽之后，将它作为最后的手段。减速幅度因 PCIe 代际、CPU 内存带宽和优化器状态大小而异；CPU 卸载的粗略经验范围是降低 20%–50%。

<!-- PDF page 218 -->

## 分层分片

除了这些每次调用时的参数之外，FSDP2 还允许控制分片边界位于模型层级结构中的什么位置。你可以在不同层级应用 `fully_shard()`，例如，逐个包装 Transformer 块，同时让嵌入层保持不分片：

```python
# 分别对每个 Transformer 层进行分片
for layer in model.transformer.layers:
    fully_shard(layer, mesh=mesh)

# 不对嵌入层分片（它很小）
# fully_shard(model.embedding, mesh=mesh)  # 跳过此项
```

这样就可以细粒度控制哪些部分进行分片。小型层（例如嵌入层）可能无法从分片中获益，反而增加通信开销，因此可以让它们保持不分片。

图 4.6 对比了这两种方法。两幅图都展示了一个 Transformer 模型，其中包含嵌入层（Embed）、四个 Transformer 块（Block 0–3）和输出头（Head）。红色虚线框表示 FSDP 单元的边界。对于分层分片（左），通过在循环中调用 `fully_shard(block)`，将每个 Transformer 块包装为一个单独的 FSDP 单元，而嵌入层和输出头保持不分片。这意味着 all-gather 和 reduce-scatter 发生在块的边界，从而支持预取（在当前块计算时收集下一个块的参数）以及细粒度显存管理（任一时刻只需在显存中保留一个块的完整参数）。对于整体分片（右），只调用一次 `fully_shard(model)`，将整个模型包装成一个 FSDP 单元。这种方法更简单，但需要一次性收集所有参数，导致更高的峰值显存占用。

<!-- PDF page 219 -->

![图 4.6：分层分片与整体分片](../assets/original/page-219-image-01.png)

*图 4.6：分层分片与整体分片。*

图中文字对照：Hierarchical Sharding＝分层分片；Flat Sharding＝整体分片；Embed＝嵌入层；Block 0–3＝第 0–3 个 Transformer 块；Head＝输出头。左图四个块各有独立的红色虚线边界；右图整个模型位于同一个红色虚线边界内。

## 完整工作示例：使用 FSDP 进行 T5 摘要训练

`code/FSDP/` 中的完整可运行示例使用 FSDP1 和 FSDP2 训练 T5（FLAN-T5）[4] 进行文本摘要，并包含检查点、混合精度和示例训练日志。

该示例提供三个入口，便于在相同任务和模型上比较单 GPU 训练、FSDP1 与 FSDP2：

- **FSDP1**：`T5_training_FSDP1.py` 使用 `FullyShardedDataParallel`、`ShardingStrategy.FULL_SHARD`、混合精度以及 FSDP1 风格的状态字典处理来包装 FLAN-T5。在处理仍然依赖原始 FSDP API 的代码库时，使用该脚本。
- **FSDP2**：`T5_training_FSDP2.py` 使用 `fully_shard()` 和分布式检查点（Distributed Checkpoint，DCP）API；这是新项目推荐使用的脚本。
- **单 GPU 基线**：`T5_training_Single.py` 在一张 GPU 上训练同一个模型（不使用 FSDP），可用于检查正确性，并比较显存占用与吞吐量。

所有脚本都位于 `code/FSDP/`。运行训练脚本之前，请在 `code/FSDP/` 目录下运行以下命令下载 WikiHow 数据集：

```bash
bash download_dataset.sh
```

<!-- PDF page 220 -->

将 CSV 文件下载到 `data/` 目录。该目录中的 README 介绍了可选模型（从 `flan-t5-small` 到 `flan-t5-xxl`）、显存要求以及命令行选项。

**运行示例。** 单 GPU 基线：

```bash
python code/FSDP/T5_training_Single.py
```

在 2 块 GPU 上运行 FSDP1：

```bash
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP1.py
```

在 2 块 GPU 上运行 FSDP2：

```bash
torchrun --nnodes 1 --nproc_per_node 2 code/FSDP/T5_training_FSDP2.py
```

较大的模型（例如 `--model-name google/flan-t5-xl` 或 `google/flan-t5-xxl`）可能需要更小的批大小。

**比较。** 以下数据来自在 H200 GPU 上运行示例的结果。单 GPU 训练将完整模型保存在一块设备上；当模型能够放入显存时，它的每 GPU 迭代吞吐量（it/s）可能最高。不过，使用 2 块 GPU 时，批次会分布到两块 GPU 上，因此每轮训练的实际耗时更短（例如，XL 模型为 49 秒，而不是 91 秒）。单 GPU 训练无法扩展到超过单块 GPU 显存容量的模型，例如 FLAN-T5-XXL。FSDP1 和 FSDP2 将参数、梯度以及优化器状态分片到多块 GPU 上，从而降低每块 GPU 的显存占用，并支持训练更大的模型。

对于较小的 FLAN-T5-XL（3B）模型，单块 H200 的显存足以容纳单 GPU 训练；使用 2 块 GPU 时，FSDP1 将每 GPU 显存占用大致减半，并缩短了每轮训练的实际耗时（49 秒，而不是 91 秒）。这一加速主要来自将批次分摊到两块 GPU 上；每 GPU 的迭代速率（it/s）几乎没有变化，并不是 FSDP 让每一步运行得更快。表 4.1 给出了具体数据。

| 模式 | GPU 数量 | 每 GPU 显存占用 | 每 GPU 峰值显存占用 | 吞吐量 | 每轮耗时 |
| --- | --- | --- | --- | --- | --- |
| 单 GPU | 1 | 约 43 GB | 约 58 GB | 约 4.36 it/s | 约 91 s |
| FSDP1 | 2 | 约 22 GB | 约 33 GB | 约 4.09 it/s | 约 49 s |

表 4.1：FLAN-T5-XL（3B）的单 GPU 与 FSDP1（2 块 GPU）对比。数据来自 H200 GPU 上的示例运行。

<!-- PDF page 221 -->

对于 FLAN-T5-XXL（110 亿参数），即便使用 H200（140 GB），单 GPU 训练也会发生显存不足（OOM）。表 4.2 比较了在 2 块 GPU 上运行 FSDP1 和 FSDP2 的情况。

| 模式 | GPU 数量 | 每 GPU 显存占用 | 每 GPU 峰值显存占用 | 吞吐量 | 每轮耗时 |
| --- | --- | --- | --- | --- | --- |
| 单 GPU | 1 | OOM | OOM | — | — |
| FSDP1 | 2 | 约 84 GB | 约 105 GB | 约 1.96 it/s | 约 101 s |
| FSDP2 | 2 | 约 84 GB | 约 105 GB | 约 1.86 it/s | 约 106 s |

表 4.2：FLAN-T5-XXL（11B）上的单 GPU、FSDP1 和 FSDP2 对比。数据来自 H200 GPU 上的示例运行。

表中显示，在这一配置下，FSDP1 和 FSDP2 的显存占用与吞吐量几乎相同。这里选择 FSDP2 的理由并非单纯的速度，而是更简单的 API、与 `torch.compile` 更紧密的集成，以及通过 DCP 实现的分片检查点。随着作业和代码库规模扩大，这些因素会变得更加重要。

**代码分析：** 以下片段展示 T5 示例如何实现模型加载、分层分片以及混合精度。

**FSDP1：策略与包装器。** 在 FSDP1 中，策略是传给包装器的配置对象：混合精度策略指定参数和梯度的数据类型（例如 `bfloat16`），以节省显存并加速计算；包装策略则是一个可调用对象，用来告诉 FSDP 应将哪些子模块包装成独立的 FSDP 单元（此处为每个 `T5Block`）。这样，分片便具有层次结构，而 all-gather/reduce-scatter 会在块边界执行。脚本通过 `get_policies` 获取这两种策略，然后用 FSDP 包装器类包装已经加载的模型。以下代码片段来自 `T5_training_FSDP1.py` 和 `policies/wrapping.py`。

<!-- PDF page 222 -->

```python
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
```

**FSDP2：混合精度策略。** FSDP2 使用 `MixedPrecisionPolicy`，而不是 FSDP1 的 `MixedPrecision` 对象。脚本调用 `get_policies(train_config, rank)`，根据配置构建策略；随后通过 `fsdp_kwargs["mp_policy"]` 将这一策略传入每次 `fully_shard(...)` 调用。以下代码片段来自 `T5_training_FSDP2.py`。

<!-- PDF page 223 -->

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
def get_policies(cfg, rank):
    """Establish mixed precision policy for FSDP2 (no wrap policy; sharding is explicit)."""
    mp_policy = None
    if cfg.mixed_precision:
        bfloat_available = bfloat_support()
        if bfloat_available and not cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
            )
            if rank == 0:
                print("bFloat16 enabled for mixed precision - using MixedPrecisionPolicy")
        elif cfg.use_fp16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
            )
    return mp_policy
# In fsdp_main: get policy once, then pass into every fully_shard call
mp_policy = get_policies(train_config, rank)
fsdp_kwargs = {}
if mp_policy is not None:
    fsdp_kwargs["mp_policy"] = mp_policy
# ... later: fully_shard(block, **fsdp_kwargs) and fully_shard(model, **fsdp_kwargs)
```

**FSDP2：加载模型，再对每个块和根模块进行分片。** 模型通过 `from_pretrained` 加载，然后移动到设备上。这里没有自动包装策略：脚本显式遍历 `model.encoder.block` 和 `model.decoder.block`（每个元素都是一个 `T5Block`），并调用 `fully_shard(block, **fsdp_kwargs)`，使每个块成为独立的分片单元；随后调用 `fully_shard(model, **fsdp_kwargs)` 包装根模块。顺序很重要：必须先对子模块分片，再对根模块分片。

注意，这个示例省略了 `mesh` 参数。使用单个进程组运行时（这是常见情况），`fully_shard()` 会根据 world size 推断默认网格。对于多维并行（例如 HSDP），则需要像前面章节所示那样显式传入 `mesh`。以下代码片段来自 `T5_training_FSDP2.py`。

```python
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
```

<!-- PDF page 224 -->

对于连加载时都无法放入内存的模型，请参阅“初始化最佳实践”（meta 设备、`to_empty` 和 `reset_parameters`）。

## 使用 FSDP2 保存检查点

模型完成分片并开始训练后，就需要保存检查点。长时间运行的训练可能因为硬件错误、抢占或程序缺陷而失败，丢失数天的进度会令人痛苦。FSDP2 让检查点处理比以前更简单：由于分片状态字典与训练时的表示形式一致，每个 rank 只需直接保存自己的分片。无需汇集到 rank 0，也无需在加载时重新分片。保存和加载都在本地进行，因此更快、占用的内存也更少。

> 译注（适用范围）：上文“无需在加载时重新分片”未明确加载时是否改变 world size。章节末尾练习另行要求支持不同 world size 的加载；不要把这里的简述理解为任意 world size 下均不需要重新分片。

有两种方法：使用 Distributed Checkpoint（DCP，分布式检查点）API，或手动处理分片状态字典。

### 使用 DCP API（推荐）

推荐使用 DCP API 保存和加载 FSDP2 检查点。它负责处理分片状态字典的全部复杂细节。完整的可运行示例位于 `code/fsdp2_checkpoint_dcp.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_checkpoint_dcp.py
```

关键函数是 `save_checkpoint_dcp` 和 `load_checkpoint_dcp`：

<!-- PDF page 225 -->

```python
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
    dcp.save({"model": model_state_dict, "optimizer": optim_state_dict, "epoch": epoch},
             checkpoint_id=checkpoint_path)
def load_checkpoint_dcp(model, optimizer, checkpoint_dir, epoch):
    """Load checkpoint using DCP API."""
    checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}")
    opt = get_optimizer_state_dict(model, optimizers=optimizer, options=StateDictOptions(full_state_dict=False))
    state_dict = {"model": get_model_state_dict(model, options=StateDictOptions(full_state_dict=False)),
                  "optimizer": opt,
                  "epoch": 0}
    dcp.load(state_dict, checkpoint_id=checkpoint_path)
    set_model_state_dict(model, state_dict["model"], options=StateDictOptions(full_state_dict=False))
    set_optimizer_state_dict(model, optimizers=optimizer, optim_state_dict=state_dict["optimizer"],
                             options=StateDictOptions(full_state_dict=False))
    return state_dict["epoch"]
```

保存流程很直接：每个 rank 使用 `dcp.save` 写入自己的分片。加载过程则没有那么直观：`dcp.load` 不会返回新的状态字典。你需要先在当前 rank 上已经初始化并完成分片的模型及其优化器上调用 `get_model_state_dict` 和 `get_optimizer_state_dict`，构建一个模板。将这个字典传给 `dcp.load`，DCP 就会根据检查点分片就地填充每个条目。模板告诉 DCP 预期的键、形状和分片布局；跳过这一步，也就是在各 rank 尚未构建模型并完成分片前就加载检查点，往往会导致形状不匹配或参数未初始化错误。最后的 `set_model_state_dict` 和 `set_optimizer_state_dict` 调用完成了 PyTorch 文档规定的加载流程；即便模型参数已经通过模板中的引用就地更新，这些调用对于优化器状态仍然尤其必要。整个过程无需汇集到 rank 0，也无需广播：每个 rank 只读取自己的分片。

### 手动保存分片检查点

如果需要更强的控制能力，可以手动处理分片状态字典。方法如下：

<!-- PDF page 226 -->

```python
def save_checkpoint_manual(model, optimizer, epoch, checkpoint_dir):
    """Manually save sharded checkpoint."""
    rank = torch.distributed.get_rank()
    # Get sharded state dict
    model_sd = model.state_dict()  # Already sharded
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
        metadata = {"epoch": epoch, "world_size": torch.distributed.get_world_size()}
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
        print(f"Checkpoint loaded from {checkpoint_path}, epoch {metadata['epoch']}")
    return epoch
```

手动方式提供了更强的控制能力，但需要谨慎处理分片状态字典。对于大多数使用场景，推荐使用 DCP API。

<!-- PDF page 227 -->

### 用于评估的完整状态字典

有时需要完整的（未分片的）状态字典，例如保存最终模型以供推理，或与他人共享。可以将所有分片汇集到 rank 0：

```python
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
```

这种方式将所有分片汇集到 rank 0，虽然占用更多内存，但会得到一个单独的检查点文件，可以在任意数量的 GPU 上加载。

<!-- PDF page 228 -->

## 预取：优化通信

解决检查点问题后，接下来要关注性能。FSDP 会引入通信开销：每次前向传播都需要通过 all-gather 重建参数，每次反向传播都需要对梯度执行 reduce-scatter。NVLink 等高速互连能够降低这种开销，却无法消除它。

隐藏这一延迟的方法之一是预取：在当前层仍在计算时，就开始获取下一层的参数。关键在于，现代 GPU 可以利用不同的硬件单元并发执行计算和通信（使用 CUDA 流进行计算，通过 NVLink/PCIe 传输）。如果计算耗时长于通信耗时，all-gather 就能在需要参数之前完成，不会带来延迟代价。

![图 4.7：不使用预取与使用预取的时间线对比](../assets/original/page-228-image-01.png)

图 4.7：预取时间线：不使用预取与使用预取的对比。

图中文字：Without Prefetching＝不使用预取；With Prefetching＝使用预取；time＝时间；AG₀、AG₁、AG₂ 表示相应层的 all-gather；L₀、L₁、L₂ 表示相应层的计算。

图 4.7 展示了两者的差异。不使用预取时（上图），每一层都必须等待自己的 all-gather（AG）完成后才能计算，各操作依次执行。使用预取时（下图），在 L₀ 层计算的同时，L₁ 的 all-gather 会在另一个流上并行运行。到 L₀ 完成时，L₁ 的参数已经就绪。由于通信被计算所掩盖，总耗时也随之缩短。

### 前向预取

前向预取在处理当前层的同时，对后续层的参数执行 all-gather：

<!-- PDF page 229 -->

```python
def set_modules_to_forward_prefetch(model, num_to_forward_prefetch):
    """Set forward prefetching for transformer layers."""
    for i, layer in enumerate(model.layers):
        if i >= len(model.layers) - num_to_forward_prefetch:
            break
        layers_to_prefetch = [
            model.layers[i + j] for j in range(1, num_to_forward_prefetch + 1)
        ]
        layer.set_modules_to_forward_prefetch(layers_to_prefetch)
```

这会让每一层预取后续 `num_to_forward_prefetch` 层的参数。在第 `i` 层计算时，就已经在对第 `i+1`、`i+2` 等层的参数执行 all-gather。

### 反向预取

反向预取与前向预取类似，只是用于反向传播。它预取梯度计算所需的参数：

```python
def set_modules_to_backward_prefetch(model, num_to_backward_prefetch):
    """Set backward prefetching for transformer layers."""
    for i, layer in enumerate(model.layers):
        if i < num_to_backward_prefetch:
            continue
        layers_to_prefetch = [
            model.layers[i - j] for j in range(1, num_to_backward_prefetch + 1)
        ]
        layer.set_modules_to_backward_prefetch(layers_to_prefetch)
```

这样就能在计算当前层梯度的同时，预取前面各层的参数。

### 何时使用预取

当模型层数较多（10 层以上），而且每层的计算量足以掩盖通信延迟时，预取效果最好。如果层很小，或者互连已经很快（如 NVLink、高带宽 InfiniBand），收益就会减小，甚至可能因为额外的调度逻辑而增加开销。

实际建议是：先不启用预取，对训练循环进行性能分析；如果发现通信是瓶颈，再尝试设置 `num_to_forward_prefetch=2` 和 `num_to_backward_prefetch=2` 来启用预取，然后根据性能分析器提供的信息继续调整。

## 激活检查点与卸载

激活检查点几乎总是与 FSDP 配合使用。它不在前向传播时存储所有激活，而是在反向传播时重新计算这些激活。这可以将激活的显存占用降低 50%–80%，对于已经受到显存限制的场景至关重要。

<!-- PDF page 230 -->

### 为什么激活检查点对 FSDP 很重要

使用 FSDP 时，参数、梯度和优化器状态已经进行了分片。不过，激活仍可能成为显存瓶颈，尤其是在批大小较大或序列较长时。激活检查点用计算换取内存：在反向传播时重新计算激活，而不是保存它们。

激活的内存占用随模型架构和批大小而变化。对于 Transformer，可以用下面的公式粗略估算：

$$
\text{激活内存占用} \approx L \times B \times S \times H \times \text{每个元素的字节数} \times k
$$

其中，`L` 为层数，`B` 为批大小，`S` 为序列长度，`H` 为隐藏维度，`k` 是一个系数（通常为 10–20），用于计入注意力和 MLP 块中的中间张量。这不是精确公式：实际内存占用取决于是否显式存储注意力分数、MLP 扩展比例、框架开销等实现细节，但它能给出正确的数量级。对于一个采用 fp16 的 7B 模型（`L=32`、`H=4096`），若序列长度为 2048、批大小为 8，则：

$$
32 \times 8 \times 2048 \times 4096 \times 2 \times 12 \approx 52\ \text{GB}
$$

启用激活检查点后，只需保存每个应用了检查点的块的输入，而不必保存全部中间张量，因此可将内存占用降低 50%–80%。代价是在反向传播时重新计算激活（前向传播大约慢 30%，而反向传播耗时相近，因为无论如何都要计算梯度）。

> 译注（原书疑点）：上句括号中的性能描述按原文保留。原文一方面说重计算发生在反向传播阶段，另一方面却将约 30% 的减速归于前向传播，并称反向传播耗时相近；这一表述需要进一步核实，不能直接作为性能保证。

### 使用激活检查点

最简单的方法是对整个模型应用检查点：

```python
from torch.utils.checkpoint import checkpoint
# After applying FSDP
fully_shard(model, mesh=mesh)
# Wrap forward pass with checkpointing
def forward_with_checkpoint(x):
    return checkpoint(model, x)
```

也可以更有选择地使用检查点。对于 Transformer，通常针对单独的层应用检查点：

<!-- PDF page 231 -->

```python
class TransformerBlockWithCheckpoint(nn.Module):
    def __init__(self, args: ModelArgs, use_checkpoint=False):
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
```

然后，为部分层启用检查点：

```python
# Checkpoint every other layer to balance memory and speed
for i, layer in enumerate(model.layers):
    layer.use_checkpoint = (i % 2 == 0)
```

### CPU 卸载

CPU 卸载将参数、梯度和优化器状态移到 CPU 内存中，以训练速度下降为代价释放 GPU 显存。FSDP2 API 支持这一功能：

```python
from torch.distributed.fsdp import CPUOffloadPolicy
fully_shard(
    model,
    mesh=mesh,
    offload_policy=CPUOffloadPolicy(pin_memory=True),
)
```

<!-- PDF page 232 -->

每次执行 all-gather 之前，都会将分片参数复制到 GPU；梯度和优化器更新步骤则在 CPU 端处理。这会带来显著开销，但对非常大的模型而言，可能是必要的。实际减速程度取决于 PCIe 代际（3.0、4.0 或 5.0）、CPU 内存带宽、NUMA 拓扑以及优化器状态的大小。根据经验，减速 20%–50% 很常见，但具体情况会有所不同。如果 CPU 内存也已耗尽，可以使用 DeepSpeed ZeRO-Infinity 提供的 NVMe 卸载功能（第 5 章），FSDP2 本身并不原生提供这一功能。

> 译注（原书措辞）：本段原文称“gradients and the optimizer step run on the CPU”，未区分梯度的计算与卸载后的处理；不宜据此将整段反向传播理解为在 CPU 上执行。

### 何时使用卸载

CPU 卸载应放在优化流程的较后阶段。如果已经启用完全分片和激活检查点，尽可能减小了批大小和序列长度，却仍然遇到内存不足（OOM），那么使用卸载就有意义了。对大多数模型而言，完全分片加上激活检查点已经足够，无须使用卸载。

## 性能优化

让 FSDP 正常运行后，接下来就需要优化性能。主要瓶颈是通信（all-gather/reduce-scatter）和激活内存。下面介绍如何进行性能分析和优化。

### 分析 FSDP 训练性能

使用 PyTorch 的性能分析器了解时间花在了哪里。完整的可运行示例位于 `code/fsdp2_profile.py`：

```bash
torchrun --nproc_per_node=2 code/fsdp2_profile.py
```

核心做法是用 `profile()` 包裹训练循环，并用 `record_function()` 标记不同阶段：

<!-- PDF page 233 -->

```python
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
            loss.backward()
        with record_function("optimizer"):
            optimizer.step()
            optimizer.zero_grad()
if rank == 0:
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
    prof.export_chrome_trace(f"fsdp_trace_rank{rank}.json")
```

只有 rank 0 会打印结果并导出跟踪记录。由于 FSDP 在所有 rank 上同步执行相同操作，各个 rank 的耗时模式几乎一致，因此通常只需检查一个 rank 的跟踪记录。如果怀疑存在负载不均衡或落后进程，可以去掉 `if rank == 0` 条件，导出所有 rank 的跟踪记录并进行比较。

跟踪文件 `fsdp_trace_rank0.json` 采用 Chrome trace 格式。有关如何打开和解读这些跟踪记录，请参阅第 3 章。简要步骤是：在 Chrome 中打开 `chrome://tracing`，点击“Load”，然后选择 `.json` 文件。在时间线上查找 all-gather 和 reduce-scatter 操作；理想情况下，它们应与计算重叠。如果发现它们阻塞了执行，预取可能会有所帮助。还应检查峰值内存占用（通过 `profile_memory=True` 启用），看看激活是否消耗了超出预期的内存。

### 优化通信

如果性能分析器显示通信是瓶颈，可以尝试几种方法。前面介绍过的预取可以让通信与计算重叠。如果还有内存余量，设置 `reshard_after_forward=False` 可以避免反向传播中的 all-gather：前向传播后，参数保持未分片状态，因此反向传播时无须再次获取它们：

```python
fully_shard(model, mesh=mesh, reshard_after_forward=False)
```

这是以内存换速度。只有在性能分析确认存在内存余量时才应使用。

硬件同样重要。节点内使用 NVLink、节点间使用 InfiniBand，会产生很大影响。请检查 NCCL 是否确实在使用它们：

```bash
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
```

调试输出会显示 NCCL 检测到了哪些互连。

<!-- PDF page 234 -->

### 优化激活内存

如果激活内存是瓶颈，最简单的办法是减小批大小或序列长度：输入越小，需要存储的激活就越少。但如果为了收敛而需要较大的有效批大小，梯度累积可以在不承担相应内存开销的情况下实现这一目标：

```python
accumulation_steps = 4
optimizer.zero_grad()
for i, (data, target) in enumerate(dataloader):
    loss = criterion(model(data), target) / accumulation_steps
    loss.backward()
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

这样得到的有效批大小为 `batch_size * accumulation_steps`，内存占用却只相当于一个大小为 `batch_size` 的批次。也可以尝试选择性检查点：只对部分层而非所有层使用检查点，通过实验找到内存占用与重计算开销之间的合适平衡。

### 内存分析

要了解内存用在了哪里，可以在代码的不同位置插入一些打印语句：

```python
def print_memory_usage(step_name):
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    print(f"{step_name}: allocated={allocated:.2f}GB, reserved={reserved:.2f}GB")
print_memory_usage("Before model")
print_memory_usage("After FSDP")
print_memory_usage("After forward")
print_memory_usage("After backward")
```

这些语句会显示每个阶段使用了多少内存。如果“After forward”（前向传播后）的数值远高于“After FSDP”（应用 FSDP 后），问题就出在激活上。如果“After backward”（反向传播后）的数值仍然很高，可能是梯度或优化器状态导致的。要进一步查看明细，`nvidia-smi` 可以显示 GPU 总显存占用，而 PyTorch 的 `torch.cuda.memory_summary()` 可以提供完整的分配报告。

## 多节点 FSDP 训练

多节点 FSDP 的工作方式与多节点 DDP 相同：需要初始化进程组，并正确配置网络。主要区别在于检查点：使用 FSDP2 时，

<!-- PDF page 235 -->

分片状态字典的处理很直接：每个 rank 写入自己的分片，加载这些分片时也无须执行 all-gather。

### 设置多节点 FSDP

设置过程与多节点 DDP 类似。在每个节点上，需要：

1. 设置用于初始化进程组的环境变量。
2. 使用 `torchrun` 启动训练。
3. 确保节点间网络连通。

在主节点（节点 0）上：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 --master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
```

在工作节点（节点 1）上：

```bash
torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 --master_addr=<master_ip> --master_port=29500 code/train_fsdp2.py
```

将 `<master_ip>` 替换为主节点的实际 IP 地址。可以使用以下命令查找该地址：

```bash
hostname -I
```

### 多节点网络配置

对于多节点 FSDP，网络带宽和延迟至关重要。FSDP 的通信量比 DDP 更大（涉及 all-gather 和 reduce-scatter），因此高速互连也就更加重要。

相比以太网，更推荐 InfiniBand，原因如下：

- 带宽更高：每条链路为 200–400 Gb/s，而以太网为 10–100 Gb/s。
- 延迟更低：亚微秒级，而以太网为微秒级。
- 支持 RDMA：可直接进行 GPU 到 GPU 的内存访问。

确保 NCCL 正在使用 InfiniBand：

```bash
export NCCL_IB_DISABLE=0 && export NCCL_DEBUG=INFO
```

检查 NCCL 日志，确认其正在使用 InfiniBand。应当能看到类似以下内容的消息：

```text
NCCL INFO NET/IB: Using [device] for node [rank]
```

<!-- PDF page 236 -->

### 多节点检查点

使用 FSDP2 时，即便在多节点环境下，保存检查点也很直接。每个 rank 保存自己的分片，因此需要所有节点都能访问的共享存储。

**方案 1：共享文件系统（NFS、Lustre 等）**

如果所有节点都挂载了同一个文件系统，每个 rank 就可以直接写入：

```python
checkpoint_dir = "/shared/checkpoints"
# 已在所有节点上挂载
save_checkpoint_dcp(model, optimizer, epoch, checkpoint_dir)
```

**方案 2：并行写入本地存储**

每个节点先写入本地，之后再进行同步：

```python
# 每个节点写入本地存储
local_checkpoint_dir = f"/local/checkpoints/node_{node_rank}"
save_checkpoint_dcp(model, optimizer, epoch, local_checkpoint_dir)
```

随后在训练结束后同步到共享存储（或者使用分布式文件系统）。

**方案 3：对象存储（S3 等）**

使用 `s3fs` 之类的库直接写入 S3：

```python
import s3fs
fs = s3fs.S3FileSystem()
checkpoint_path = f"s3://bucket/checkpoints/epoch_{epoch}"
# 使用带 S3 后端的 DCP 保存
```

分片方式在这里很有帮助，因为每个 rank 只写入自己的分片，文件更小，所需带宽也更少。

### 集成 SLURM

大多数高性能计算（HPC）集群使用 SLURM 进行作业调度。下面是一个多节点 FSDP 的最小示例：

<!-- PDF page 237 -->

```bash
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# 获取节点列表
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
```

也可以直接将 `torchrun` 与 SLURM 配合使用：

```bash
#!/bin/bash
#SBATCH --job-name=fsdp_train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=8 --node_rank=$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train_fsdp2.py
```

第 8 章将详细介绍 SLURM。

### 扩展时的注意事项

扩展到更多节点时，通信开销也会增大。应确保模型足够大，使计算仍占主导地位，否则付费使用的 GPU 就会把大部分时间花在等待网络上。

检查点处理也会变得更加复杂。节点很多时，会产生大量分片文件。能够良好处理小文件的分布式文件系统或对象存储（例如 Lustre 或 S3）可以提供帮助。此外，硬件越多，故障也越多：应频繁保存检查点，并在集群支持的情况下考虑弹性训练。

网络拓扑同样重要。位于同一网段、通过 InfiniBand 连接的节点，其性能会优于分散在不同机架上、通过较慢链路连接的节点。

<!-- PDF page 238 -->

## 调试 FSDP 问题

FSDP 增加了复杂性，出错时的错误消息也并不总是有帮助。下面介绍常见问题的处理方法。

### 内存不足（OOM）

初次设置 FSDP 时，OOM 错误很常见。一个快速的基本检查是确认参数是否真的进行了分片。在 FSDP2 中，参数是 DTensor，`param.shape` 表示全局形状，因此应查看本地张量来了解自己的分片：

```python
for name, param in model.named_parameters():
    local = param.to_local() if hasattr(param, "to_local") else param
    print(f"{name}: local_shape={local.shape}, device={param.device}")
```

如果参数看起来没有问题，却仍然 OOM，那么很可能是激活导致的。使用前面介绍的内存分析方法进行确认，然后减小批大小、缩短序列长度，或者启用激活检查点。还应留意内存泄漏：如果忘记分离或删除张量，它们可能会在迭代之间不断累积。

### 挂起或死锁

进程失去同步时，FSDP 就会挂起。最常见的原因是只有部分 rank 执行了某些条件逻辑：

```python
# 错误：只有 rank 0 执行这段会触发集合通信的代码
if rank == 0:
    model.some_operation()
# 正确：所有 rank 执行相同的代码
model.some_operation()
```

其他原因包括数据不均衡（某个 rank 比其他 rank 更早用完批次）、部分 rank 加载检查点失败，或 NCCL 问题。遇到 NCCL 问题时，可通过 `export NCCL_DEBUG=INFO` 启用调试日志，并在输出中查找错误。

### 训练缓慢

如果训练速度低于预期，应先进行性能分析，凭空猜测只会浪费时间。检查通信是否与计算重叠；如果没有，就尝试预取。在多节点环境下，确认正在使用 InfiniBand（`NCCL_DEBUG=INFO` 会显示相关信息）。激活检查点会增加约 30% 的

<!-- PDF page 239 -->

开销，因此应确保节省的内存值得付出这部分代价。如果硬件支持混合精度，还应确认确实已经启用它。

### 结果不正确

结果不正确通常源于几个方面。首先，检查所有 rank 是否使用了相同的随机种子：

```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
```

其次，确认 `DistributedSampler` 设置正确，而且每个 epoch 都调用了 `sampler.set_epoch(epoch)`；忘记调用会使所有 epoch 使用同样的打乱顺序。第三，打印各个 rank 的梯度范数，检查梯度是否进行了同步。如果其他方法都无效，可以先在单个 GPU 上运行相同的模型建立基线，然后扩大规模并比较结果。

### 调试工具

有几种工具可以帮助调试 FSDP。对于 NCCL 问题，`export NCCL_DEBUG=INFO`（或者使用 `NCCL_DEBUG_SUBSYS=ALL` 获取更多细节）可以显示通信层正在发生什么。前面介绍过的 PyTorch 性能分析器可以揭示通信模式和瓶颈。对于内存问题，`torch.cuda.memory_summary()` 可以提供详细明细。而对于分布式运行特有的问题，`torch.distributed.set_debug_level(torch.distributed.DebugLevel.DETAIL)` 可以启用分布式运行时的详细日志。

## 比较 FSDP2、ZeRO 与 DDP

如何在 DDP、ZeRO（DeepSpeed）和 FSDP2 之间选择，取决于模型大小以及对生态系统的偏好。

DDP 是最简单的选择。每个 GPU 都保存模型、梯度和优化器状态的完整副本。通信仅用于梯度同步（AllReduce），而这一操作已经得到了良好的优化。如果模型可以放入单个 GPU，就使用 DDP；在采用混合精度的现代 GPU 上，这涵盖了大多数参数量不超过约 70 亿的模型。

DeepSpeed 的 ZeRO 采用分阶段分片：ZeRO-1 对优化器状态分片，ZeRO-2 进一步对梯度分片，ZeRO-3 则对包括参数在内的所有内容分片。它经过了生产环境验证，并能与 DeepSpeed 的其他功能集成，例如 ZeRO-Offload（CPU）和 ZeRO-Infinity（NVMe）。代价是需要增加 DeepSpeed 这一依赖，并学习其 API。

<!-- PDF page 240 -->

FSDP2 是 PyTorch 原生方案，与 ZeRO-3 一样执行完全分片。按参数处理的设计更简单（约 3,000 行代码，而 FSDP1 约为 14,000 行），能够很好地集成 `torch.compile`，而且无须外部依赖。它比 ZeRO 更新，因此经过实战检验的示例较少，但它代表了 PyTorch 的发展方向。

### 内存与性能

举一个具体例子：一个使用 Adam 优化器、拥有 70 亿参数的模型，在 DDP 下每个 GPU 需要约 84 GB 内存（参数、梯度和优化器状态全部复制）。如果在 8 个 GPU 上使用 FSDP2 或 ZeRO-3，每个 GPU 的需求会降至约 10.5 GB，因为所有内容都被分成了 8 份。

在性能方面，只要模型放得下，DDP 就是最快的，因为通信更少。对于放不下的模型，FSDP2 和 ZeRO-3 的性能相近：二者都会执行 all-gather 和 reduce-scatter，差异归根结底来自实现细节和网络拓扑，而非基本设计。应根据生态系统的适配程度进行选择，而不是根据性能。

### 何时选择哪种方案

如果模型能够放入单个 GPU，就使用 DDP，它更简单，也更快。如果放不下，先尝试优化（混合精度、激活检查点和梯度累积）。仍然 OOM？那就切换到 FSDP2；由于 API 相似，迁移过程很直接。如果需要 ZeRO-Offload 或 ZeRO-Infinity 等 DeepSpeed 专有功能，或者已经在使用 DeepSpeed 生态系统，则使用 ZeRO。

## 实用建议

实际使用 FSDP 的一些经验值得特别强调。

使用 FSDP2 保存检查点时，分片状态字典与训练时的表示方式一致，每个 rank 只保存自己的分片。前面介绍的 DCP API 可以高效地处理这一过程。除非推理时明确需要完整检查点，否则应避免将所有分片收集到 rank 0；这种收集操作很慢，而且大模型可能因此发生 OOM。

共享参数需要谨慎处理。如果同一个张量出现在模型的多个位置（例如权重绑定的嵌入），这些使用位置必须位于同一个 FSDP 组内。FSDP 的参数替换机制无法保留跨组的共享关系，因此应调整模型结构，将共享参数保留在同一个模块层级结构中，或者完全避免共享。

内存分析经常会揭示出人意料的问题，瓶颈并不总是在预想的位置。可以用 `torch.profiler` 或 `nvidia-smi` 进行调查。常见原因包括激活（通过检查点解决）、在迭代之间不断累积的临时张量（将其分离或显式删除），以及在内存受限系统上设置了 `pin_memory=True` 的 DataLoader。

<!-- PDF page 241 -->

最后，记住 `reshard_after_forward` 默认为 `True`：它通过在前向传播后重新分片来节省内存，但会要求在反向传播中额外执行一次 all-gather。如果还有内存余量，而且通信是瓶颈，可以尝试将其设为 `False`，让参数在前向传播与反向传播之间保持未分片状态。

### 初始化最佳实践

对于非常大的模型，先在 `meta` 设备上创建模型，应用 FSDP，再移到实际设备上并初始化：

```python
with torch.device("meta"):
    model = Transformer(args)
fully_shard(model, mesh=mesh)
model.to_empty(device=device)
model.reset_parameters()
```

这样可以避免在任何时刻都将完整模型物化到单个设备上。确保所有 rank 使用相同的随机种子，以便参数的初始化结果一致。

### 数据加载与梯度裁剪

使用 `DistributedSampler`，并在每个 epoch 调用 `sampler.set_epoch(epoch)`；忘记调用会使所有 epoch 使用相同的打乱顺序。梯度裁剪可以与 FSDP 配合使用，只需像平常一样调用 `torch.nn.utils.clip_grad_norm_`，FSDP 就会自动处理取消分片和重新分片。

### 混合精度

对于参数而言，BF16 通常优于 FP16，因为它的动态范围更大，溢出风险更低。为保证数值稳定性，应将梯度归约保持为 FP32（`reduce_dtype=torch.float32`）。先在不使用混合精度的情况下让 FSDP 正常运行，再加入混合精度。

### 渐进式优化

从简单方案开始：使用 FSDP2 加混合精度。如果遇到 OOM，就加入激活检查点。仍然 OOM？减小批大小或缩短序列长度。CPU 卸载是最后的手段：它确实有效，但减速十分明显。不要过早优化，先让系统运行起来。

<!-- PDF page 242 -->

## 高级主题

### 混合分片（HSDP）

在非常大的规模下，可以在节点内分片、在节点间复制。这能减少节点间通信，而节点间通信通常比节点内通信慢（InfiniBand 相对于 NVLink）。可以使用二维网格：

```python
mesh = init_device_mesh("cuda", (4, 8))  # 4 个节点，每个节点 8 个 GPU
fully_shard(model, mesh=mesh)  # 二维网格：沿第 0 维复制，沿第 1 维分片（HSDP）
```

这样会将参数分片到每个节点内的 8 个 GPU 上，同时在 4 个节点之间复制这些参数。其取舍是：内存占用更大（复制 4 份），但跨节点通信量更少。

### 编译器集成

FSDP2 能够很好地与 `torch.compile` 配合使用：先应用 FSDP，再编译：

```python
fully_shard(model, mesh=mesh)
model = torch.compile(model)
```

按参数处理的设计在这里很有帮助。编译器能看到各个独立参数，而不是一个展平的缓冲区，因此可以更有效地优化 all-gather 和 reduce-scatter 模式。

### 其他集成

FSDP2 可以自然地与梯度累积和学习率调度配合使用，无须特殊处理。对于混合精度，应使用 `MixedPrecisionPolicy`，而不是标准的 AMP 上下文管理器。此外，还可以使用自定义通信钩子进行细粒度控制，不过大多数用户都不需要它们。

### 面向 TPU/XLA、通过 SPMD 实现的 FSDP

本章主要介绍了在 CUDA 设备上使用 FSDP2 进行 GPU 训练。不过，PyTorch 也为 TPU/XLA 设备提供了通过 SPMD 实现的 FSDP。它采用不同的方法，基于 GSPMD（Generalized Single-Program Multiple-Data，广义单程序多数据）实现自动并行化。

它与 GPU FSDP2 的主要区别如下：

- 使用 SPMD 模式：XLA 编译器根据分片标注自动划分计算，而不是显式执行 all-gather/reduce-scatter 操作。

<!-- PDF page 243 -->

- 基于网格的分片：使用 PyTorch/XLA 的 `Mesh` 抽象，并为维度命名，例如 `('fsdp', 'model')`。
- 由编译器驱动：XLA 编译器负责通信优化，与 JAX 的 `pmap` 工作方式类似。

完整示例位于 `code/fsdp_spmd_tpu.py`。请注意，这需要 TPU 硬件，无法在 GPU 上运行：

```bash
# 在 TPU 虚拟机上：
python code/fsdp_spmd_tpu.py
```

核心模式如下：

```python
import torch_xla.runtime as xr
import torch_xla.distributed.spmd as xs
from torch_xla.experimental.spmd_fully_sharded_data_parallel import (
    SpmdFullyShardedDataParallel as FSDPv2
)
xr.use_spmd()  # 启用 SPMD 模式
# 创建带有 'fsdp' 轴的网格
num_devices = xr.global_runtime_device_count()
mesh = xs.Mesh(np.array(range(num_devices)), (num_devices, 1), ('fsdp', 'model'))
# 对输入进行分片并包装模型
x = xs.mark_sharding(x, mesh, ('fsdp', None))
model = FSDPv2(model, mesh)
```

在 TPU 设备上训练，或者希望采用由编译器优化的通信模式时，可以使用通过 SPMD 实现的 FSDP。XLA 编译器会自动处理通信优化，与 JAX 的 `pmap` 类似。对于 GPU 训练，应使用本章介绍的 `fully_shard()` API；它能让你显式控制通信模式，而且不需要 XLA。

更多详情，请参阅 PyTorch/XLA SPMD 文档。[5]

<!-- PDF page 244 -->

## 小结

FSDP2 是 PyTorch 为单张 GPU 无法容纳的模型训练提供的方案。它将参数、梯度和优化器状态分片到多张 GPU，使你能训练比单张 GPU 容量大 8 倍、16 倍乃至更大的模型。

值得退一步理解 FSDP 改变了什么，以及没有改变什么。FSDP 将内存上限从单 GPU 约束转变为整个集群的约束。一个需要 160 GB 内存（参数、梯度和优化器状态）的模型，可以在 8 张各有 24 GB 显存的 GPU 上运行，因为每张 GPU 只持有总量的 1/8。这是根本性的转变：限制不再是你能买到的最大 GPU，而是能连接多少张 GPU。

不过，FSDP 的核心仍然是数据并行。每张 GPU 处理不同的数据 batch，模型计算本身并不在设备间拆分。所有 GPU 执行相同操作，只是针对不同分片，并在需要时通过 all-gather 汇集。这与模型并行（张量并行、流水线并行）不同，后者由不同 GPU 同时计算模型的不同部分。FSDP 扩展的是内存，而非单个样本的计算。要扩展计算，仍需像 DDP 一样，在更多 GPU 上使用更大的 batch size。

选择并行策略时，这种架构差别很重要。单独使用 FSDP 就能走得很远，例如在大型集群上训练数千亿参数模型。但对于最大的模型（万亿以上参数），或需要降低单样本延迟时，应将 FSDP 与张量并行或流水线并行结合。后续章节会介绍这些组合。

实用建议很简单：DDP 能满足需求，就使用 DDP，因为它更快、更简单。模型超出单 GPU 容量时，先尝试混合精度、激活检查点、梯度累积等优化。如果仍然 OOM，再切换到 FSDP2。从完全分片和 DCP 检查点 API 开始，通过性能分析寻找瓶颈；扩展到多节点前，先在 2–4 张 GPU 上测试。不要盲目优化，让 profiler 指引你。

本章代码示例完整且可运行。可以在自己的硬件上尝试，观察分片如何工作：每个 rank 只持有模型中属于自己的部分，all-gather/reduce-scatter 自动发生。

FSDP2 能很好地处理大多数大模型训练场景。但如果完全分片仍然不够呢？如果需要 CPU 或 NVMe 卸载以进一步突破内存限制，或需要针对多节点训练优化的通信模式呢？这时就轮到 DeepSpeed ZeRO。下一章将介绍 ZeRO-Offload、ZeRO-Infinity 和 ZeRO++，这些功能超出了 FSDP2 当前提供的范围。

<!-- PDF page 245 -->

我们还会讨论何时应选择 DeepSpeed，而不是 PyTorch 原生方案。

## 代码摘要

- `torch.distributed.fsdp.fully_shard(module, mesh=..., mp_policy=...)`：使用逐参数分片（DTensor）就地分片模块。
- `torch.distributed.fsdp.MixedPrecisionPolicy`：FSDP2 混合精度配置。
- `torch.distributed.device_mesh.init_device_mesh("cuda", (world_size,))`：为分片创建设备网格。
- `torch.distributed.checkpoint`：用于保存／加载分片 state dict 的 Distributed Checkpoint（DCP）API。
- `torch.distributed.fsdp.FullyShardedDataParallel(module, ...)`：使用 FlatParameter 进行分片的包装类。
- `torch.distributed.fsdp.wrap()`：使用 FSDP1 包装子模块。
- `torch.distributed.fsdp.MixedPrecision`：FSDP1 混合精度配置。
- `torch.distributed.fsdp.set_state_dict_type()`：为检查点配置 state dict 类型。
- `torch.distributed.fsdp.StateDictConfig / OptimStateDictConfig`：state dict 配置。

## 有用链接

### PyTorch FSDP 文档

- PyTorch FSDP 文档：<https://pytorch.org/docs/stable/fsdp.html>
- PyTorch FSDP 教程：<https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html>
- Per-Parameter-Sharding FSDP RFC：<https://github.com/pytorch/pytorch/issues/114299>
- TorchTitan FSDP 指南：<https://github.com/pytorch/torchtitan/blob/main/docs/fsdp.md>
- PyTorch XLA SPMD：<https://docs.pytorch.org/xla/master/spmd.html>

<!-- PDF page 246 -->

### 教程与指南

- UvA Deep Learning - Data Parallel FSDP（JAX）：<https://uvadlc-notebooks.readthedocs.io/en/latest/tutorial_notebooks/scaling/JAX/data_parallel_fsdp.html>
- Hugging Face - FSDP and DeepSpeed：<https://huggingface.co/docs/accelerate/concept_guides/fsdp_and_deepspeed>
- Hugging Face - FSDP1 vs FSDP2：<https://huggingface.co/docs/accelerate/en/concept_guides/fsdp1_vs_fsdp2>
- Introduction to Parallelism：<https://ggrigorev.me/posts/introduction-to-parallelism/>

### 研究

- PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel（2023）：<https://arxiv.org/abs/2304.11277>
- Distributed Training Optimization（2024）：<https://arxiv.org/abs/2411.00284>

### 项目

- Wan2.2（使用 FSDP + DeepSpeed Ulysses 进行多 GPU 推理）：<https://github.com/Wan-Video/Wan2.2>

## 注释与参考资料

1. <https://github.com/Wan-Video/Wan2.2>
2. Rajbhandari 等，"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"，SC 2020。<https://arxiv.org/abs/1910.02054>
3. <https://github.com/pytorch/pytorch/issues/114299>
4. T5（Text-to-Text Transfer Transformer）是 Google 的编码器—解码器模型，将 NLP 任务统一表述为文本到文本任务。FLAN-T5 是经过指令微调的 T5 模型系列，例如 flan-t5-small、flan-t5-xl、flan-t5-xxl，可用于摘要和问答等任务。
5. <https://docs.pytorch.org/xla/master/spmd.html>

<!-- PDF page 247 -->

## 练习

### 实现手动参数分片

实现 FSDP 参数分片的简化版本，理解它如何支持训练超过 GPU 显存容量的模型。

要求：

- 函数签名：

```python
def shard_parameters(model: nn.Module, world_size: int, rank: int) -> dict:
    """在rank之间分片模型参数，仅保留本地分片。"""
    pass

def gather_parameters(sharded_params: dict, world_size: int) -> dict:
    """收集全部参数分片，重建完整参数。"""
    pass
```

- 将所有参数展平为一个张量。
- 将展平张量分成 `world_size` 个相等分片。
- 每个 rank 仅保留自己的分片，即总参数量的 `1/world_size`。
- 实现 gather，为前向传播重建完整参数。

测试你的实现，代码跨原 PDF 第 247–248 页：

<!-- PDF page 248 -->

```python
import torch
import torch.nn as nn
import torch.distributed as dist
model = nn.Sequential(
    nn.Linear(1000, 1000),
    nn.ReLU(),
    nn.Linear(1000, 100)
)
# 分片参数
sharded = shard_parameters(model, world_size=4, rank=dist.get_rank())
print(f"Rank {dist.get_rank()}: sharded size = {sharded['shard'].numel()} elements")
# 为前向传播汇集参数
full_params = gather_parameters(sharded, world_size=4)
print(f"Full params size: {sum(p.numel() for p in full_params.values())} elements")
```

### 比较 FSDP 分片策略

编写基准测试，比较不同 FSDP 分片策略在内存与性能之间的取舍。

要求：

- 测试三种分片策略：FULL_SHARD，分片参数、梯度和优化器状态；SHARD_GRAD_OP，只分片梯度和优化器状态；NO_SHARD，不分片，类似 DDP。
- 分别测量 GPU 显存峰值、训练吞吐量（样本／秒）和通信量。
- 使用在 NO_SHARD 模式下无法装入单张 GPU 显存的模型。
- 生成比较表和图表。

测试你的实现，代码跨原 PDF 第 248–249 页：

<!-- PDF page 249 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
strategies = [
    ShardingStrategy.FULL_SHARD,
    ShardingStrategy.SHARD_GRAD_OP,
    ShardingStrategy.NO_SHARD,
]
results = {}
for strategy in strategies:
    model = create_large_model()  # 例如7B参数模型
    fsdp_model = FSDP(model, sharding_strategy=strategy)
    memory, throughput = benchmark_training(fsdp_model, num_steps=100)
    results[strategy.name] = {"memory_gb": memory, "throughput": throughput}
# 打印比较表
print("Strategy | Memory (GB) | Throughput (samples/s)")
for name, metrics in results.items():
    print(f"{name:15} | {metrics['memory_gb']:10.1f} | {metrics['throughput']:10.1f}")
```

### 实现自定义 FSDP 包装策略

创建自定义 auto-wrap policy，分别包装各个 Transformer 层，以获得最佳内存效率。

要求：

- 类签名（原书此处展示的是函数签名）：

```python
def transformer_auto_wrap_policy(
    module: nn.Module,
    recurse: bool,
    nonwrapped_numel: int,
    min_num_params: int = 1e6
) -> bool:
    """Transformer模型的自定义包装策略。"""
    pass
```

- 将每个 Transformer block（attention + FFN）包装为一个 FSDP 单元。
- 不单独包装 embedding 层，它们应位于根 FSDP 中。
- 不包装最终输出投影。
- 允许配置最小参数量阈值。

测试你的实现，代码跨原 PDF 第 249–250 页：

<!-- PDF page 250 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import _module_wrap_policy
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
fsdp_model = FSDP(
    model,
    auto_wrap_policy=functools.partial(
        transformer_auto_wrap_policy,
        min_num_params=1e6
    )
)
# 验证包装
def count_fsdp_units(module, depth=0):
    count = 1 if isinstance(module, FSDP) else 0
    for child in module.children():
        count += count_fsdp_units(child, depth + 1)
    return count
print(f"Number of FSDP units: {count_fsdp_units(fsdp_model)}")
```

### 使用 FSDP 实现混合精度

配置 FSDP，并对不同混合精度策略进行基准测试。

要求：

- 测试三种精度配置：全 FP32（基线）；BF16 计算配合 FP32 参数；BF16 计算配合 BF16 参数和梯度。
- 测量相对于 FP32 的内存节省、训练 loss 收敛情况和吞吐量提升。
- 如适用，为 FP16 处理梯度缩放。

测试你的实现，代码跨原 PDF 第 250–251 页：

<!-- PDF page 251 -->

```python
from torch.distributed.fsdp import MixedPrecision
import torch
# 定义精度策略
fp32_policy = MixedPrecision()
bf16_compute_policy = MixedPrecision(
    param_dtype=torch.float32,
    reduce_dtype=torch.float32,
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
    print(f"{name}: Memory={memory:.1f}GB, Loss={loss:.4f}, Throughput={throughput:.1f}")
```

> 译注：原书名为 `bf16_compute_policy` 的配置，其三个 dtype 实际均设置为 `torch.float32`，与“BF16 Compute”名称和练习要求不一致。本译文保留原代码，不擅自替换配置。

### 实现 FSDP 检查点

为 FSDP 模型创建稳健的检查点系统，并支持重新分片。

要求：

- 保存能够以不同 world size 加载的检查点。
- 同时支持完整 state dict 和分片 state dict 格式。
- 实现检查点验证，确认保存与加载的内容相同。
- 处理优化器状态的保存与加载。
- 支持从检查点恢复训练。

测试你的实现，代码跨原 PDF 第 251–252 页：

<!-- PDF page 252 -->

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

class FSDPCheckpointer:
    def __init__(self, model: FSDP, optimizer, checkpoint_dir: str):
        self.model = model
        self.optimizer = optimizer
        self.checkpoint_dir = checkpoint_dir

    def save(self, step: int, full_state: bool = True):
        """保存检查点。"""
        pass

    def load(self, step: int) -> dict:
        """加载检查点并返回元数据。"""
        pass

    def validate(self, step: int) -> bool:
        """验证检查点完整性。"""
        pass

# 测试保存和加载
checkpointer = FSDPCheckpointer(fsdp_model, optimizer, "./checkpoints")
# 训练若干步
train_steps(fsdp_model, optimizer, num_steps=10)
# 保存检查点
checkpointer.save(step=10)
# 验证
assert checkpointer.validate(step=10), "Checkpoint validation failed!"
# 加载并恢复
metadata = checkpointer.load(step=10)
print(f"Resumed from step {metadata['step']}")
```

## 预期学习成果

完成这些练习后，你应该能够：

- 理解 FSDP 如何在 GPU 之间分片参数。
- 比较并为自己的工作负载选择合适的分片策略。
- 为 Transformer 模型实现自定义包装策略。
- 配置 FSDP 混合精度训练。
- 为分布式训练构建稳健的检查点系统。
- 在保持训练吞吐量的同时优化内存使用。

<!-- PDF page 253 -->

<!-- 原PDF此页为空白，已实际查看源页渲染确认；保留物理页标。 -->

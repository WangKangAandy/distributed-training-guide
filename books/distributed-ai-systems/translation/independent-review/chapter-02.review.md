# 第2章独立中英文复审

## 范围与证据

- 原始 PDF：`C:/Users/andy.wang/Desktop/Personal/Distributed AI Systems A practical guide to building scalable training, inference, and serving systems for production AI .pdf`
- 审阅范围：PDF 物理页 **94–147**，已逐页逐段阅读；物理页 147 已渲染确认为空白页。
- 对照文本：`translation/source/pages/page-094.txt` 至 `page-147.txt`，并回看 PDF 页面核对图表、公式、代码和版式。
- 被审译文：[chapter-02.zh-CN.md](../chapters/chapter-02.zh-CN.md)
- 被审译文 SHA256：`546902101B65ECDB9BF0375BE131FE604BFF1D2698ACE380A6AAA8B7ADFA3B01`
- 被审译文行数：1556（报告中的 MD 行号为该文件当前行号）。
- 覆盖过程证据：[chapter-02.coverage.md](chapter-02.coverage.md)，记录了 94–147 的小页段、图表/代码核对项和发现 ID。

## 结论

**通过（无需因中英文对照而修改译文）**。本次未发现达到“需修改”的漏译、增译、误译、数字/单位错译、表格漏行、公式上下标错译或代码标识符误改。以下列出已核对的原书技术疑点/原文简化，均不判为译文错误；译文已通过译注或保留原书口径明确提示。

## 原书疑点与低严重度核对记录

### C2-N1 — 原书把 GPU 间通信路径概括为经过 CPU

- 严重度：低；类别：原书技术简化，不是译文错误。
- PDF 物理页：102；MD 行号：207–213。
- 英文证据：`The CPU sends these to the GPU via PCIe.`；`This is why you want GPUs to communicate directly via NVLink, not through the CPU.`
- 现译：`CPU通过PCIe将它们发送给GPU`；`因此应让GPU通过NVLink直接通信，而不是经CPU中转。`
- 结论/理由：语义忠实。原书将内核启动、CPU协调通信与数据路径混为简化叙述，不能普遍推导为通信数据一定经 CPU 内存中转；译文第 213 行已明确说明这是概念性描述并取决于硬件与后端。无需改译文。

### C2-N2 — 图2.4的层级容量/带宽/延迟是代表性数字

- 严重度：低；类别：图表口径风险，不是译文错误。
- PDF 物理页：104；MD 行号：250–263。
- 英文证据：`registers provide the highest bandwidth and lowest latency but have minimal capacity`；图表给出 `Registers ... ~256 KB/SM`、`VRAM ... 1–3.5 TB/s`。
- 现译：完整保留图2.4并译为“寄存器带宽最高、延迟最低……VRAM容量最大”，同时第 261 行注明“数值逐项保留自原图，不代表某个型号的统一规格”。
- 结论/理由：图表所有层级、单位和解释均已核对；译注已防止读者把代表性数字理解为所有 GPU 的统一规格。无需改译文。

### C2-N3 — “NODE 或 SYS”被原书合并解释为跨 NUMA 边界

- 严重度：低；类别：原书疑点，译文已纠偏。
- PDF 物理页：105；MD 行号：300–306、1154–1158。
- 英文证据：`You might also see NODE or SYS, which means the connection crosses NUMA boundaries`。
- 现译：第 304 行保留原书表述，第 306 行补充 `NODE实际表示跨越同一NUMA节点内的PCIe主桥；SYS表示还需跨越NUMA节点之间的互连`。
- 结论/理由：没有把原书过度概括误当成精确事实；补充说明提高了技术准确性。无需改译文。

### C2-N4 — AllReduce 延迟阈值缺少消息大小和拓扑条件

- 严重度：低；类别：原书经验阈值，不是译文错误。
- PDF 物理页：100；MD 行号：167–175。
- 英文证据：`AllReduce latency should be: Intra-node (NVLink): < 1 ms ... Inter-node (InfiniBand): < 5 ms`。
- 现译：准确译为“节点内小于1 ms、节点间小于5 ms”，并在第 175 行注明耗时依赖消息大小、GPU 数量、算法和拓扑，不能当作通用验收阈值。
- 结论/理由：数值、单位和限定语均完整；译注正确地区分原书经验描述与普适规范。无需改译文。

### C2-N5 — 练习“显存需求计算器”签名缺少激活公式所需参数

- 严重度：低；类别：原题设计不完整，不是译文错误。
- PDF 物理页：143；MD 行号：1417–1454。
- 英文证据：`Activations: approximate as batch_size × seq_length × hidden_size × num_layers × bytes_per_element`，但签名仅为 `calculate_training_memory(num_params, precision='bf16', optimizer='adam', batch_size=1, seq_length=2048)`。
- 现译：完整保留函数签名和激活公式；第 1452 行明确指出 `hidden_size` 与 `num_layers` 未出现在签名中，未擅自补实现假设。
- 结论/理由：没有漏译；译注准确暴露原题约束。无需改译文。

### C2-N6 — AllReduce 微基准代码存在原书换行疑点

- 严重度：低；类别：原书代码排版疑点，不是译文错误。
- PDF 物理页：138；MD 行号：1261–1282。
- 英文证据：`bus_bytes = size_bytes * 2 * (n - 1) * iterations  # ring: 2*(n-1)/n per rank × n`，下一行单独出现 `ranks`。
- 现译：按 PDF 原样保留独立的 `ranks` 行，并在第 1282 行说明疑似换行错误、可能导致片段运行失败；同时保留公式口径。
- 结论/理由：代码、注释、公式及警告均忠实；没有将原书疑点误修成“已验证可运行”的代码。无需改译文。

### C2-N7 — PagedAttention 不增加物理显存容量

- 严重度：低；类别：原书表述需限定，不是译文错误。
- PDF 物理页：132；MD 行号：1040–1046。
- 英文证据：`Virtualize KV cache memory, allowing you to serve more concurrent requests than would fit in GPU memory.`
- 现译：保留原文策略说明，并在第 1046 行说明分页管理不会增加物理显存，只表示更有效使用既有容量。
- 结论/理由：中文没有把“虚拟化”夸大为突破物理容量；译注已给出必要边界。无需改译文。

### C2-N8 — 代码示例与示例输出字段不完全一致

- 严重度：低；类别：原书示例不一致，不是译文错误。
- PDF 物理页：135；MD 行号：1104–1142。
- 英文证据：示例输出包含 `CUDA version: 12.1`，而代码片段仅打印 `CUDA available`、GPU 数量、名称、显存、计算能力和多处理器数量。
- 现译：第 1142 行明确说明“示例输出包含 CUDA version，而本页展示的代码片段没有打印该字段”；并说明 `1024**3` 严格对应 GiB。
- 结论/理由：译文完整保留了输出和代码的差异，没有擅自修改原代码。无需改译文。

## 复核结论边界

- 图表：图2.1、2.2、2.3、2.4、2.5、2.6均已回看 PDF；图2.5/2.6已单独渲染目视核对分支、标签和图注。
- 公式：FLOPS换算、MFU、线性扩展、吞吐量、FLOPS/Watt、PUE、AllReduce bus/algorithm bandwidth均已逐项核对。
- 代码：CUDA vectorAdd、线程索引、PyTorch/CUDA检查、显存带宽、AllReduce微基准、NCCL环境变量和四项练习测试代码均已逐项核对。
- 表格：GPU内存层次表、并行分类表、混合并行表、带宽分析表均已逐行逐列核对。
- 未审项目：无。

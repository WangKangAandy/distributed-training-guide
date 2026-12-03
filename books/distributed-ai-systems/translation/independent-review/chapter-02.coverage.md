# Chapter 2 coverage log

审阅对象：`translation/chapters/chapter-02.zh-CN.md`；PDF 物理页 94–147。以下仅记录已经实际逐段阅读并回看 PDF 的页段，不代表未列页段已审。

| PDF物理页 | 对照主题 | 图表/公式/代码核对项 | 发现ID |
|---|---|---|---|
| 94–95 | 章节标题；计算能力、FLOPS/TFLOPS/PFLOPS/EFLOPS、精度差异、模型需求增长 | 图2.1；等式与精度、单位逐项核对 | C2-OK-01 |
| 96–97 | 单GPU容量限制；集群节点、内存/计算/存储扩展；训练与推理集群要求；拓扑对并行策略影响 | 图2.2；NVSwitch/NVLink 与 InfiniBand 数字、图注逐项核对 | C2-OK-02 |
| 98–100 | MFU、线性扩展、GPU利用率、通信效率、吞吐量、资源时间分解、能效、可靠性与延迟 | 公式、命令、数值例子逐项核对 | C2-OK-03 |
| 101–103 | CPU架构、CPU职责、CPU-GPU协同、NUMA亲和性、8-GPU节点资源建议 | 图2.3、`numactl`、CPU/RAM/PCIe/NVMe 数值逐项核对 | C2-OK-04 |
| 104–105 | GPU吞吐架构、内存层次、内存受限；GPU规格与PCIe/NVLink拓扑 | 图2.4、两条 `nvidia-smi` 命令、H200/RTX4090示例逐项核对 | C2-OK-05 |
| 106–108 | GPU拓扑与NUMA；Volta/Ampere/Hopper/Blackwell；显存、算力、互连；HGX/DGX/SuperPOD/GB200；选型 | NV18矩阵、产品规格数字和选型结论逐项核对 | C2-OK-06 |
| 109–110 | MIG、NVLink-C2C、Grace Hopper；TPU动机、MXU/脉动阵列、TPU世代与Pod架构起始 | TPU 256×256/65,536 PEs/700 MHz/92 TOPS、世代与互连逐项核对 | C2-OK-07 |
| 111–113 | TPU Pod拓扑、TPU/GPU选择、XLA、Sparse Core、NPU引入 | 3D torus/OCS与性能数字；无图表/代码遗漏 | C2-OK-08 |
| 114–116 | NPU架构、训练/推理差异、软件栈、生态与互连拓扑 | AI Core组成、HBM/TFLOPS、MindSpore/CANN与厂商例子；无图表/代码遗漏 | C2-OK-09 |
| 117–118 | PCIe/NVLink/NVSwitch、InfiniBand/RDMA/GPUDirect、Ethernet/RoCE、SPMD引入 | 带宽/延迟单位、NCCL与 `code/bandwidth_test.py`；无图表遗漏 | C2-OK-10 |
| 119–123 | CUDA SPMD/SIMT、线程层级/索引、内存层级、PyTorch库、AMD/ROCm、集合通信/NCCL | CUDA 内核、启动语法、二维索引、AllReduce/NCCL环境变量代码逐项核对 | C2-OK-11 |
| 124–128 | 并行分类表、三问法、DP/FSDP/ZeRO、TP/序列/上下文/PP/EP及混合组合 | 两段表格全部行列；术语、章节交叉引用；无图表遗漏 | C2-OK-12 |
| 128–133 | 训练/推理策略决策树与关键考量 | 图2.5、图2.6已渲染目视核对；分支文字与图中文字逐项对照 | C2-OK-13 |
| 134–141 | 实用建议、GPU检查/拓扑/带宽/NCCL实操、代码总结与参考资料 | 所有命令、Python代码、带宽公式/表格、参考资料逐项核对 | C2-OK-14 |
| 142–146 | 四项练习与预期学习成果 | 函数签名、字段、代码测试、练习约束和学习成果逐项核对 | C2-OK-15 |
| 147 | 原PDF空白页 | 已渲染并目视确认空白；译文仅保留页标记 | C2-OK-16 |

已完成物理页 94–147 全覆盖。未审项目：无。coverage 是过程证据，语义结论见 `chapter-02.review.md`。

# Chapter 04 复审覆盖记录

- PDF 物理页：208–253（逐页完整阅读；253 为空白页）
- 对照状态：完成

| 页段 | 对照主题 | 图表/代码/公式核对 | 发现 |
|---|---|---|---|
| 208–214 | DDP→FSDP、显存计算、FSDP1/FSDP2、all-gather/reduce-scatter | 图 4.1–4.3；FSDP API 代码、参数形状和数字 | 209-A（译注，原书表述差异） |
| 215–219 | DeviceMesh、HSDP、reshard、分层分片、T5 示例入口 | 图 4.4–4.6；`init_device_mesh`、`fully_shard`、torchrun 命令 | 无 |
| 220–227 | T5 基准、DCP 与手动检查点、完整 state dict | 表 4.1–4.2；FSDP1/FSDP2 代码、state-dict 参数 | 无 |
| 228–234 | 预取、激活检查点、CPU 卸载、性能分析 | 图 4.7；公式、profile 代码、内存代码 | 230-A（原书性能疑点）；232-A（范围译注） |
| 235–243 | 多节点、SLURM、调试、DDP/ZeRO/FSDP2、TPU/XLA SPMD | torchrun/SLURM/NCCL 命令；TPU 代码 | 无 |
| 244–246 | 小结、代码摘要、链接与参考资料 | API 名称、URL、脚注 | 无 |
| 247–252 | 练习与预期学习成果 | 函数签名、策略枚举、代码块和要求清单 | 251-A（原书 dtype 疑点） |
| 253 | 空白物理页 | PDF 渲染确认 | 无 |


# Chapter 08 复审 coverage

| PDF 页段 | 对照主题/项目 | 图表/代码/表格核对 | 发现 |
|---|---|---|---|
| 402–405 | HPC/AI 集群、作业调度器、SLURM 优势与守护进程架构 | 图 8.1、GRES、环境变量、SLURM 守护进程说明 | — |
| 406–408 | 单机模拟多节点、slurm.conf/gres.conf、验证、srun | 虚拟节点端口 17016/17017、GPU 映射、图 8.2、sinfo/srun 命令 | — |
| 409–410 | sbatch 批处理、资源指令、作业状态 | train_ddp.sh、MASTER_ADDR/PORT、图 8.3、squeue/sacct | — |
| 411–413 | SLURM 环境变量及到 PyTorch 的映射 | rank/world size、CUDA_VISIBLE_DEVICES、图 8.4、变量导出脚本 | — |
| 414–417 | DDP/FSDP 启动与多节点训练 | 图 8.5、torchrun/srun 启动命令、框架对照表 | — |
| 418–421 | DeepSpeed 与 SLURM | 配置 JSON、CPU offload、启动脚本和变量 | — |
| 422–426 | Megatron-LM 与 SLURM、多节点参数 | 安装边界、megatron-core/training 说明、sbatch 脚本 | — |
| 427–430 | 调试、日志、检查点、作业依赖 | 命令、参数、状态处理和恢复流程 | — |
| 431–434 | 性能/通信与资源配置 | NCCL、网络、GPU/CPU 绑定及示例 | — |
| 435–438 | 生产作业实践 | 多节点作业脚本、输出和故障处理 | — |
| 439–443 | 小结、代码/资源、练习与附录内容 | 练习命令、表格/链接、页末内容 | — |

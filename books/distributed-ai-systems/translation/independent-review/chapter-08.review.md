# Chapter 08 独立中英文复审报告

- 被审译文：`translation/chapters/chapter-08.zh-CN.md`
- 被审译文 SHA256：`D67D4F40419885621849BA969E9A11BC67B584FBA77DAA35C16F24EA18A42879`
- PDF 物理页：402–443。已逐页、逐段对照 `translation/source/pages/page-402.txt` 至 `page-443.txt`，并核对图表、SLURM 配置、命令、环境变量、框架启动脚本、表格、练习和链接。

## 结论

**通过。** 未发现归因于译文的漏译、增译、否定/条件/数值/单位错误，或命令、环境变量、代码、表格和图注错配。`SLURM`/`slurm`、GRES、rank/world size、NCCL、DDP/FSDP/DeepSpeed/Megatron 术语在全章语义一致。原文关于 `torchrun` 与 SLURM 环境变量的说明、随机 `MASTER_PORT`、模拟节点及多框架启动方式均被忠实保留；未将示例脚本误报为已运行验证。

## 原书/示例边界

本轮未发现需要单独登记的译文问题。原文示例中的集群配置、端口、GPU 设备路径和环境变量均按原文翻译；其是否适用于特定集群属于部署条件，不构成翻译错误。

## 覆盖边界

PDF 402–443 全部完成；未审项目：无。


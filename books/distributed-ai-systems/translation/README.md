# 中文 Markdown 对照阅读

> 本轮逐章独立复审见 [独立复审总览](independent-review/README.md)；下表保留此前的审校记录链接。

全书逐章 Markdown 及独立评审已完成。[完整中文 Markdown 汇总稿](Distributed-AI-Systems-zh-CN.md)可直接阅读。最后阶段生成的[完整中文 PDF（454 页）](../output/pdf/Distributed-AI-Systems-zh-CN.pdf)已完成排版检查；验收依据见 [PDF 验收记录](reviews/final-pdf.review.md)，完整进度和限制见 [STATUS.md](STATUS.md)。

## Markdown 对照入口

| 章节 | 原 PDF 物理页 | 中文译稿 | 英文源稿 | 独立评审 |
| --- | --- | --- | --- | --- |
| 书前资料与原书目录 | 1–31 | [中文 Markdown](chapters/frontmatter.zh-CN.md) | [英文源稿](source/frontmatter-source.md) | [评审记录](reviews/frontmatter.review.md) |
| 前言 | 32–37 | [中文 Markdown](chapters/preface.zh-CN.md) | [英文源稿](source/preface-source.md) | [评审记录](reviews/preface.review.md) |
| 第 1 章：现代分布式 AI 导论 | 38–93 | [中文 Markdown](chapters/chapter-01.zh-CN.md) | [英文源稿](source/chapter-01-source.md) | [评审记录](reviews/chapter-01.review.md) |
| 第 2 章：GPU 硬件、网络与并行策略 | 94–147 | [中文 Markdown](chapters/chapter-02.zh-CN.md) | [英文源稿](source/chapter-02-source.md) | [评审记录](reviews/chapter-02.review.md) |
| 第 3 章：使用 PyTorch DDP 进行分布式训练 | 148–207 | [中文 Markdown](chapters/chapter-03.zh-CN.md) | [英文源稿](source/chapter-03-source.md) | [评审记录](reviews/chapter-03.review.md) |
| 第 4 章：使用 FSDP 扩展训练 | 208–253 | [中文 Markdown](chapters/chapter-04.zh-CN.md) | [英文源稿](source/chapter-04-source.md) | [评审记录](reviews/chapter-04.review.md) |
| 第 5 章：DeepSpeed 与 Megatron | 254–303 | [中文 Markdown](chapters/chapter-05.zh-CN.md) | [英文源稿](source/chapter-05-source.md) | [评审记录](reviews/chapter-05.review.md) |
| 第 6 章：分布式推理与 vLLM | 304–355 | [中文 Markdown](chapters/chapter-06.zh-CN.md) | [英文源稿](source/chapter-06-source.md) | [评审记录](reviews/chapter-06.review.md) |
| 第 7 章：使用 SGLang 进行跨请求优化 | 356–401 | [中文 Markdown](chapters/chapter-07.zh-CN.md) | [英文源稿](source/chapter-07-source.md) | [评审记录](reviews/chapter-07.review.md) |
| 第 8 章：使用 SLURM 运行分布式训练 | 402–443 | [中文 Markdown](chapters/chapter-08.zh-CN.md) | [英文源稿](source/chapter-08-source.md) | [评审记录](reviews/chapter-08.review.md) |
| 第 9 章：生产级 LLM 服务栈 | 444–487 | [中文 Markdown](chapters/chapter-09.zh-CN.md) | [英文源稿](source/chapter-09-source.md) | [评审记录](reviews/chapter-09.review.md) |
| 第 10 章：分布式基准测试与性能优化 | 488–509 | [中文 Markdown](chapters/chapter-10.zh-CN.md) | [英文源稿](source/chapter-10-source.md) | [评审记录](reviews/chapter-10.review.md) |
| 第 11 章：分布式 AI 的演进 | 510–535 | [中文 Markdown](chapters/chapter-11.zh-CN.md) | [英文源稿](source/chapter-11-source.md) | [评审记录](reviews/chapter-11.review.md) |
| 第 12 章：解锁你的专属权益 | 536–538 | [中文 Markdown](chapters/chapter-12.zh-CN.md) | [英文源稿](source/chapter-12-source.md) | [评审记录](reviews/chapter-12.review.md) |
| 附录：OpenAI 兼容 API 端点 | 539–541 | [中文 Markdown](chapters/appendix.zh-CN.md) | [英文源稿](source/appendix-source.md) | [评审记录](reviews/appendix.review.md) |
| 书后资料与双语索引 | 542–560 | [中文 Markdown](chapters/backmatter.zh-CN.md) | [英文源稿](source/backmatter-source.md) | [评审记录](reviews/backmatter.review.md) |

## 对照方式

译稿源文件中的 `<!-- PDF page N -->` 对应原 PDF 的物理页码，与书内印刷页码可能不同。英文源稿和 `source/pages/page-NNN.txt` 可用于按页查找；图片、公式布局与提取文本存在疑问时，以原 PDF 为准。

跨页代码合并为连续代码块，相关页标可能集中在代码块前；具体范围见每章评审记录。原图保留英文标注，中文图注和必要标签对照放在图片附近。译注与原文分开，原书练习中的 TODO、pass 和测试代码均按原文保留。

评审通过表示译文已完成相应的忠实性和完整性核对，不表示原书代码已在实际集群运行验证。最终校验值见评审记录，后续修改译稿时需重新核验。

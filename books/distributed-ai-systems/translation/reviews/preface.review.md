# 前言独立复核

- 结论：**PASS**。
- 范围：前言，原 PDF 第 32–37 页；译稿 `translation/chapters/preface.zh-CN.md`。
- 方法：逐页完整对照六页源文、六页原 PDF 渲染与四张实际嵌入图片，并核对页面链接清单；本轮为独立对照复核。
- 来源：`translation/source/pages/page-032.txt` 至 `page-037.txt`、`translation/source/book_metadata.json` 指定的原 PDF、`translation/source/page-assets.json`。
- 视觉证据：`tmp/pdfs/source-page-032.png` 至 `source-page-037.png`；原图为 `translation/assets/original/page-036-image-01.png` 及 `page-037-image-01.png` 至 `page-037-image-03.png`。

## 逐页证据

| 原 PDF 页 | 完整对照结果 |
| --- | --- |
| 32 | 两段引言、目标读者与先修知识、第 1–2 章简介完整；参数规模、分布式系统问题、FSDP/DDP 与 PagedAttention 等要点一致。 |
| 33 | 第 3–11 章简介和“如何充分利用本书”两段完整；分片、检查点、并行类型、vLLM/SGLang、SLURM/Kubernetes、基准测试与边缘云方向均保留。GPU、Linux、Python/PyTorch、学习顺序、Kaggle 和集群条件一致。 |
| 34 | 两个代码仓库链接、Support 说明、彩色图片下载链接和排版约定完整。逐行核对 Python 代码及 Docker 命令，保留模型路径、JSON schema 字段与类型、代码空行、WebStorm 和 wordByWord 例句。 |
| 35 | 注意框实际位于本页顶部、联系我们之前，译文位置正确。一般反馈、邮件主题要求、勘误表单、盗版联系和作者邀请完整。原页作者邀请确以“please visit .”结尾，无网址；译注明确缺项，没有补造链接。 |
| 36 | 随书权益引导、三项权益图及全部图内文字对照、解锁步骤完整。图片细字确认是首次试用 Packt+ 用户；无 DRM 的 PDF/ePub、7 天、8,000 多本图书和视频、无须信用卡、阅读进度同步、深色模式及笔记均保留。 |
| 37 | 解锁二维码、UNLOCK NOW 图片、发票提示、分享看法文字、Amazon 评价二维码和评论链接完整；直接向 Packt 购买无须发票的条件一致。 |

## 本轮修订

1. 恢复 Python 导入语句之后原有的空行，恢复 wordByWord 例句中原有的斜体提示。
2. 将权益图细字中的“首次试用 Packt”修正为“首次试用 Packt+”。
3. 将盗版反馈对象从“本书”修正为“我们的作品”，保留原文 our works 的范围。

## 最终核验

- 六页正文、章节简介、代码、注框、链接、四张原图及图内可读文字均完成对照，无遗留的实质漏译、错译或未核对内容。
- 译稿最终 SHA256：`4277c75ac5b28267d547d62517a042b41f6b3cc41b6f25e0e939df837f9a8c5e`。
- PASS 仅针对上述最终 Markdown 的源文忠实性与完整性；合并后的中文 PDF 尚需另行检查字体、分页、图片与链接呈现。本轮未生成中文 PDF。
- 二维码按原图保留，未解码或访问网络；不将源书权益说明视为对服务现状的验证。

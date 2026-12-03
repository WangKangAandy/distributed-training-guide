# 书后资料独立审校

- 审校范围：合章 `translation/chapters/backmatter.zh-CN.md`，PDF 542–560，19 页。
- 结论：PASS（书后资料翻译与来源忠实度审校；不表示译文 PDF 排版已验收）。
- 日期：2026-12-03。
- 原件：`translation/source/book_metadata.json` 指向的原 PDF；逐页文本与 `translation/source/page-assets.json` 交叉核对。
- 方法：实际打开原 PDF，以 PyMuPDF 坐标和字体布局重建左右栏索引，逐条比较英文、原页码与父子关系；逐页目视原图，逐条阅读中文释义。不是只检查页标，也不是以条目数相等代替内容比对。

## 逐页证据

| PDF 页 | 实际核查内容 | 结果 |
| --- | --- | --- |
| 542 | Packt 标志，7,000 多本、4,000 多位专业人士，五项订阅利益及两种 packtpub.com 链接 | 全部保留；1 图实际查看 |
| 543 | GPU Programming with C++ and CUDA，Paulo Motta，9781805124542，六项内容；封面第 1 版与副标题 | 对应完整；封面实际查看 |
| 544 | Hands-On Software Engineering with Python，Brian Allbee，9781835888018，八项内容；封面第 2 版与副标题 | 对应完整；封面实际查看 |
| 545 | Python Illustrated，两位 van Putten 作者，9781836646334，七项内容；封面 Expert Insight、Python、Packt 及副标题 | 对应完整；封面实际查看 |
| 546 | 作者招募两段主题，Amazon 评论请求及末段，authors.packt.com、packt.link/r/1807301710 | 按 specific hot topic 保留特定与热门两个限定；二维码实际查看 |
| 547 | Deep Engineering 两段介绍、免费订阅提示与完整 newsletter 链接 | 对应完整；二维码实际查看 |
| 548 | 59 条：1F1B 至 buffers；右栏开头 job arrays 等四项继续属于左栏末 advanced SLURM features | 英文、中文、层级、页码通过 |
| 549 | 68 条：bus bandwidth 至 Data Parallelism (DP)／combining, with other strategies；CUDA 与 collective operations 子项及 DDP 性能换行 | 英文、中文、层级、页码通过 |
| 550 | 70 条：Data Parallelism (DP) 三个跨页子项至 elastic training／working；右栏 emerging trends、evolution 续接 distributed AI | 英文、中文、层级、页码通过 |
| 551 | 76 条：energy efficiency 至 gradient scaling；FSDP1、FSDP2、Fully Sharded Data Parallel、GPU 的全部子项 | 英文、中文、层级、页码通过 |
| 552 | 63 条：grid 至 llm-d／Hardware Support；右栏 custom inference benchmarks 等属于 inference benchmarking | 英文、中文、层级、页码通过 |
| 553 | 76 条：llm-d／Intelligent Inference Scheduling 至 multi-agent patterns／sequential processing；llm-d 九个跨页子项 | 英文、中文、层级、页码通过 |
| 554 | 72 条：multi-node DDP 至 percentile latencies；SGLang、NPU、observability、PagedAttention、parallelism 层级 | 英文、中文、层级、页码通过 |
| 555 | 67 条：performance benchmarking 至 SGLang／MoE model, with EP+TP；prefetching、PD、production serving stack、routing 层级 | 英文、中文、层级、页码通过 |
| 556 | 72 条：SGLang／operator fusion 至 systolic arrays；SGLang 十三个跨页子项；右栏 checkpointing strategy 等三项续接 SLURM, best practices | 英文、中文、层级、页码通过 |
| 557 | 70 条：T5 至 vLLM production-stack；右栏首 using 属于左栏末 torchrun；TP、TPU、training benchmarking、vLLM 子项 | 英文、中文、层级、页码通过 |
| 558 | 20 条：von Neumann architecture 至 zero-overhead scheduler；右栏 structured output decoding 属于左栏末 XGrammar | 英文、中文、层级、页码通过 |
| 559 | 打开 `tmp/pdfs/backreview-559.png` 实际目视；页面纯白，文本为空、绘图命令为 0 | 确认空白 |
| 560 | 打开 `tmp/pdfs/backreview-560.png` 实际目视；页面纯白，文本为空、绘图命令为 0 | 确认空白 |

## 审计数据与边界

- 索引共 713 条带页码记录。逐页原件/译稿记录数分别为 59/59、68/68、70/70、76/76、63/63、76/76、72/72、67/67、72/72、70/70、20/20；逐条差异为 0。
- 可复现程序：`backmatter.index-audit.py`；完整的原件条目、译稿三列和差异清单：`backmatter.index-audit.json`。在仓库根目录执行 `python translation/reviews/backmatter.index-audit.py`。
- 程序将原 PDF 两栏分别按阅读顺序提取，以 x 坐标区分主项与缩进子项，以 y 坐标配对页码，并合并正文换行和页码续行；保留跨栏及跨页父项。仅规范化空白和页码范围短横线，不模糊匹配名称或数字。无独立页码的父项通过每个子项的完整路径保留。
- 逐条阅读中文释义；名称和 API 可以保持英文。对 `activation table` 额外回看 PDF 48（原书 11），确为激活函数表约定，当前中文无误；对 `power-of-two-choices policy` 回看 PDF 382（原书 345），随机取两工作进程后选轻载者，二选一释义可接受；对 `expert for MoE models` 回看 PDF 383（原书 346），保持原索引 wording，不擅自改原英文。
- 六张图均核查实际文件并实际打开观看；文件路径与 source/page-assets.json 一致，三封面文字对照完整，二维码保留原图。链接按原 PDF 的五个不同 URI 核对；PDF 重复 link annotation 不重复渲染成两份。未访问外部站点，也未更新出版时数字或事实。
- 原 PDF 559–560 虽可枚举到共享 image resources，但页内并未绘制这些图；空白判定来自实际渲染目视和空文本/无绘图，而非仅数资源。
- 19 个页标连续且唯一。原书索引页码未改成 PDF 文件页序，也未编造译本新页码。
- 所有 19 页的原图均已实际查看：548–550 使用 `tmp/pdfs/index-source-NNN.png`；其余使用本轮生成的 `tmp/pdfs/backreview-NNN.png`。没有生成译文 PDF。

## 修正与未关闭问题

- 本轮修正 PDF 546：初次审校将“某个热门主题”改为“某个特定主题”有误。主线程再次对照原文“a specific hot topic”，且独立审阅者确认该句包含 hot；现修为“某个特定热门主题”，完整保留两个限定，仅修改合章，parts未动。
- 原件自身的 `Megatron ／ Tensor Parallelism (TP` 与 `SIMT (Single Instruction, Multiple Thread` 均缺右括号；原英文如实保留，中文已注明原索引缺括号。这是明确标注的原件瑕疵，不是遗漏。
- 未关闭的翻译/遗漏/索引关系问题：无。

## 最终文件指纹

`translation/chapters/backmatter.zh-CN.md`

`ff165d50dd9a16375fd2d4ecbc2047154b4eee65973abcd35dbc7bd540b4c7dc`

追加复核：546页该词由主线程复验发现审阅误改后恢复；其余正文、713条索引与原图未改。最终指纹已重新计算。

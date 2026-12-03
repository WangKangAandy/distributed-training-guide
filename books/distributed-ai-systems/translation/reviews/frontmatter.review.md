# Frontmatter 独立复核

结论：PASS（PDF物理页1–31对应的完整中文Markdown内容、图片保留、目录条目/层级/原书页码核验）。本结论不包含中文PDF排版或可点击目录验收；未生成中文PDF。

## 输入与最终指纹

- 审阅对象：`translation/chapters/frontmatter.zh-CN.md`。
- 最终SHA256：`57246fdbb67c0ad87fc1bafa38053b629fb058088bad063084188dd942e2cb06`。
- 源PDF SHA256：`004bb6ccf8353c77c066bb90acfacb2766bed383c36a380ed804a2d0577d1ed0`（实际重新计算，匹配素材索引）。
- 对照材料：源PDF重新提取的31页文字及行坐标、`source/pages/page-001.txt`至`page-031.txt`、`source/page-assets.json`；31页文本去除空白后全部与重新提取文本一致。
- 逐条证据：[frontmatter.toc-audit.json](frontmatter.toc-audit.json)，记录591条原文、最终中文标题、层级、原页码、nameddest、PDF目标物理页，并绑定以上两个哈希。

## 核验方法与完整性

已逐段阅读前11页原文与译文，逐条阅读并对齐20页目录全部591条（309+282），没有以章名列表替代目录。按原PDF横坐标72/77.5/88.5/105识别章/节/小节/下级层次，逐条对照最终Markdown的2–5级标题；591条页码与层级检查零差异。原PDF28页第10章标题跨两行，作为一个目录条目合并核对，未误计为两条。

31个PDF页标记连续且唯一。三个图片引用均存在，封面、标志与书法未丢失。实际查看了原PDF渲染页1、2、3、4、11、12、21、22、25、28、30、31，以及独立书法原图；其中3与11目视为空白。未声称目视检查其余19页版面；其余页使用完整源文和目录行坐标核对。审阅渲染证据位于仓库`tmp/pdfs/frontmatter-review/`，均来自原PDF。

## 31页覆盖证据

| PDF物理页 | 内容 | 完整性与结果 | 证据方式 |
|---|---|---|---|
| 1 | 封面 | 原图、书名、副标题、Gang Zhao/NVIDIA/Staff Engineer、作者、Packt均保留；逐项中文释文。 | 原图与PDF渲染目视 |
| 2 | 扉页 | 书名、副标题、Fuheng Wu及Packt标志对应；原图路径有效。 | PDF渲染目视 |
| 3 | 空白页 | 提取文本为空；目视全白；仅保留空白页说明。 | PDF渲染目视 |
| 4 | 书法页 | 完整原图保留Distributed AI Systems、玄心署名和印章；中文释文齐全。 | 独立原图与PDF渲染目视 |
| 5 | 版权页 | 2026版权、三段权利/保证/商标声明完整；9项出版岗位、姓名、日期、制作号1290626、地址、ISBN978-1-80730-171-2与网站逐项核对。 | 源PDF重新提取文本＋译文逐段 |
| 6 | 献词 | 父母Chuntao He、Zongyuan Wu及Fuheng Wu署名对应。 | 源PDF重新提取文本＋译文逐段 |
| 7 | 序首页 | 4段完整；任职经历、系统挑战、利用率和知识碎片化论述无跳段。 | 源PDF重新提取文本＋译文逐段 |
| 8 | 序续页 | 5段完整；训练/推理/集群管理、DDP/FSDP/ZeRO/Megatron/vLLM/SGLang/SLURM/Kubernetes、读者对象、Gang Zhao署名和2026年6月日期对应。 | 源PDF重新提取文本＋译文逐段 |
| 9 | 作者与致谢 | 作者2段完整；履历、项目、著作、音乐/书法等均保留；9位早期反馈者姓名、机构、岗位/奖项逐项核对。 | 源PDF重新提取文本＋译文逐段 |
| 10 | 审阅者 | Xuanyu Zhang简介3段完整；技术领域、Apple/Together AI/Mistral AI任职和审阅重点对应。 | 源PDF重新提取文本＋译文逐段 |
| 11 | 空白页 | 提取文本为空；目视全白；将原在该页标记内的目录引言移至PDF12标记后。 | PDF渲染目视 |
| 12 | 目录（逻辑xi，首张未印页码） | 26条；起：Preface xxxi；止：Distributed AI fundamentals with PyTorch 31；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 13 | 目录xii | 31条；起：The distributed AI stack • 31；止：Key metrics for AI clusters • 61；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 14 | 目录xiii | 32条；起：Central Processing Unit (CPU) 64；止：SPMD: single program, multiple data • 81；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 15 | 目录xiv | 32条；起：CUDA's execution model: SIMT • 82；止：GPU hardware inspector • 104；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 16 | 目录xv | 31条；起：Memory requirement calculator • 105；止：Hangs: the most common problem • 134；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 17 | 目录xvi | 32条；起：Wrong results or inconsistent gradients • 136；止：Summary 162；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 18 | 目录xvii | 31条；起：Code summary 163；止：Using activation checkpointing • 193；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 19 | 目录xviii | 32条；起：CPU offloading • 194；止：FSDP via SPMD for TPU/XLA • 205；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 20 | 目录xix | 31条；起：Summary 207；止：Distributed optimizer: Memory-Efficient optimization • 243；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 21 | 目录xx | 31条；起：FP8 training: Next-Generation precision • 244；止：Prerequisites • 268；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 22 | 目录xxi | 32条；起：Installation • 268；止：Understanding MoE architecture • 300；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 23 | 目录xxii | 31条；起：Decoder layer structure • 301；止：Installation • 320；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 24 | 目录xxiii | 32条；起：Docker Setup • 320；止：Basic multi-node deployment • 349；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 25 | 目录xxiv | 31条；起：PD disaggregation with Mooncake • 350；止：Advanced SLURM features for training 387；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 26 | 目录xxv | 31条；起：Job arrays for hyperparameter tuning • 387；止：Routing strategies • 412；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 27 | 目录xxvi | 32条；起：Load balancing • 412；止：Add distributed tracing with OpenTelemetry • 447；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 28 | 目录xxvii | 30条；起：Deploy multi-model serving on k3d • 449；止：Exercises 469；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 29 | 目录xxviii | 31条；起：Multiple choice questions • 469；止：Modern federated techniques • 484；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON |
| 30 | 目录xxix | 29条；起：Federated learning for LLMs • 485；止：OpenAI-Compatible API Endpoints 502；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |
| 31 | 目录xxx | 3条；起：Other Books You May Enjoy 506；止：Index 511；数量/顺序/标题语义/层级/页码全部核对。 | 源PDF文字与行坐标；逐条证据JSON；渲染目视 |

目录共591条，对应591个去重内部目标。每页目标数均等于条目数。xxxi→PDF32、xxxv→PDF36；其余589条原书阿拉伯页码+37均等于实际PDF目标物理页，零差异。目录页眉/页脚罗马数字从xii至xxx连续；目录首张未印xi，未虚构可见页码。

## 复核中修复的问题

1. 完整目录被说明成“摘录”：改为“完整目录”。
2. 前半目录用缩进列表、后半用标题，页标记可能打断跨页列表层级：前半全部转成与后半一致的明确2–5级标题，并按源PDF确认前言及随书福利层级。
3. PDF21→22第6章延续说明模糊：“安装”与“前置要求”均在“vLLM简介”之下且同级，Docker/包安装/源码安装/离线/在线为安装下级；修正说明并核验最终标题层级。第6章没有截断。
4. PDF11空白页标记内出现目录引言：移至PDF12标记内，空白页说明独立。
5. 补足少数目录技术名的中文：Process Groups and Ranks→进程组与秩，DP与DDP对比→数据并行与分布式数据并行，Fully Sharded Data Parallel→全分片数据并行，Device mesh→设备网格；保留英文/缩写以便核对。
6. 明示当前目录为原书页码，尚未重建中文Markdown各节跳转链接；原PDF目标继续保存在素材索引与逐条审阅证据中。

## 保留的源书特征与本次边界

- 源PDF16的“Multi-Node rchitecture”拼写缺字在英文括注中保留，中文为多节点架构；未用新资料替换原书。
- 源PDF25可见的`{#sec:slurm-fsdp-example}`原样保留；已查看渲染，确认它本来就在原目录中。
- API、库、集合通信操作名等保留英文拼写；人物任职、产品版本与出版日期均按原书，未联网更新事实。
- 后半目录只含中文标题而前半保留英文括注，属于呈现样式差异，不影响591条信息覆盖。
- 可点击中文目录及未来中文PDF分页/书签仍属后续装配工作。本次只对完整Markdown与源图/原书页码作出PASS，不把元数据中的原PDF链接冒充已实现的中文跳转。

未解决的本范围内容错误：未发现。此结论仅对上述最终SHA256有效；合章若再改动，需重新校验并更新哈希。

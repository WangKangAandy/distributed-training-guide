# 第1章独立中英文复审报告

## 范围与证据

- 对照译文：`translation/chapters/chapter-01.zh-CN.md`
- 已审 PDF 物理页：38–93，连续完整覆盖，无未审页段。
- 译文 SHA256：`9EC545E690B450C17D356C7F0D76A7408C872BC3526ECCE447CBD53F7BA2F313`
- 原始 PDF SHA256：`004BB6CCF8353C77C066BB90ACFACB2766BED383C36A380ED804A2D0577D1ED0`
- 译文文件共 1555 行（报告中的 MD 行号按该版本计）。逐页阅读 `translation/source/pages/page-038.txt`–`page-093.txt`，图、表、公式、代码均回看原 PDF；未读取旧 reviews/STATUS。

## 结论

**通过（本轮未发现确定性的实质性译文错误）。**

模型规模、内存估算、生命周期、决策框架、实验结果、技术栈、8 类集合通信、DDP/Sampler、代码摘要、参考资料、练习和 PDF 解锁页均有对应译文。图 1.1–1.20、训练内存时间线、公式、表格和第 93 页两张二维码均已核对。原书自身的估算口径、通信语义简化和示例代码可运行性不作为译文错误；译文已用译注明确标识。

## 复核发现与边界备注

以下条目不是需修改的译文错误，而是复核时确认译文正确保留、且应继续保持可定位的原书疑点/译注。严重度 `INFO` 表示不阻断通过；`NOTE` 表示读者应知晓原书前提。

### CH1-N01（INFO，原书估算口径已正确保留）

- PDF 物理页：52–55；MD：429–465、477–484。
- 英文证据： “assuming BF16 throughout—weights, gradients, and optimizer states ... all stored at 2 bytes per parameter”; “a 13B parameter model ... base memory requirement is approximately 72 GB per GPU”; quick table “13B ... ~110–130 GB”.
- 现译：第 429 行明确译为“假设全程采用 BF16”，第 461–465 行保留 13B 的 72 GB/85 GB 估算并以译注指出与速查表不一致，第 479–484 行逐项保留速查表。
- 结论：没有把互相矛盾的原书数值擅自统一或改写；译注足以提示读者，不构成译文错误。

### CH1-N02（INFO，通信公式/步数疑点已标出）

- PDF 物理页：73–75；MD：952–1019。
- 英文证据： “the ring algorithm ... requires only (world_size - 1) communication steps”; “total data movement is world_size² × N”.
- 现译：第 1017 行说明环形 ReduceScatter+AllGather 的常见两阶段步数口径；第 1019 行区分每 rank 输出量与跨设备实际传输量。
- 结论：正文忠实翻译，译注明确边界；无应改的漏译/误译。

### CH1-N03（INFO，FSDP 参数/梯度表述疑点已标出）

- PDF 物理页：75、82–84；MD：986–988、1182–1188、1222–1246。
- 英文证据： “After computation, the shards are redistributed using ReduceScatter”; “each rank computes gradients for its local parameter shard”.
- 现译：第 1018 行指出原书可能混淆参数分片与梯度分片；正文第 1184 行按原文叙述并未冒充实现验证；第 1254 行进一步说明分片、dtype 和完整运行前提。
- 结论：这是原书技术表述边界，不是中文翻译偏差。

### CH1-N04（NOTE，练习示例的实现前提已保留并说明）

- PDF 物理页：89–93；MD：1389–1444、1459–1534。
- 英文证据：Broadcast 练习要求非 root “create a zero tensor of the same shape”，但测试片段非 root 为 `data = None`；计时练习的 `create_model` 注释称 approximate parameters。
- 现译：第 1444 行说明 `None` 与“同形状接收张量”的未规定元数据问题；第 1534 行计算两层线性模型实际参数为 `1011 * h + 10`，指出打印目标大小不等于实测参数量。
- 结论：译文没有把练习伪代码包装为可直接运行的保证，处理恰当。

## 逐页覆盖摘要

- 38–45：引言、模型规模/表1.1、精度与资源、SGD/Adam、优化器表。
- 46–55：SimpleDNN、反向传播和激活函数公式、训练内存时间线、KV cache、GPU估算、速查表。
- 56–60：生命周期图、训练/推理/服务、决策树。
- 61–68：Kaggle、CUDA 检查、FashionMNIST/CIFAR-10 训练与推理吞吐表/图。
- 69–73：技术栈、进程组/rank、初始化、AllReduce。
- 74–85：AllGather、Broadcast、Reduce、Gather、Scatter、ReduceScatter、AlltoAll 及操作选择。
- 86–88：DDP、DistributedSampler、torchrun、代码摘要、参考资料。
- 89–93：全部练习、预期学习成果、资源解锁二维码。

## 未发现项

未发现确定性的漏译、增译导致语义改变、数字/单位错译、表格行列遗漏、图注缺失、公式上下标错译、代码参数或命令错译。未执行原书代码或基准，因此不对原书运行结果作外部验证结论。

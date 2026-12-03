# Chapter 07 复审 coverage

| PDF 页段 | 对照主题/项目 | 图表、代码、表格核对 | 发现 |
|---|---|---|---|
| 356–360 | SGLang 动机、前置条件、Docker 安装、模型类型、健康检查与 OpenAI 端点 | Docker 命令、模型表、curl 补全/chat/temperature=0 | — |
| 361–363 | frontend/backend 架构、SRT、Router/Model Gateway、vLLM 对比 | 图 7.1、7.2 及图注和组件顺序 | — |
| 364–366 | RadixAttention、radix tree、LRU、内存池 | 图 7.3–7.6、缓存维度 `[num_layers, max_tokens, num_heads, head_dim]` | 原书形式语言表述疑点（INFO） |
| 367–369 | XGrammar、算子融合、零开销调度、路由扩展 | JSON schema curl/Python、图 7.7、TP/PP/EP 术语 | — |
| 370–374 | Model Gateway、PD disaggregation、传输引擎与设置 | 图 7.8–7.9、Mooncake/NIXL/ASCEND、启动命令 | 原书 router 端口冲突（INFO） |
| 375–379 | TP、PP、DP、混合并行和通信模式 | 多节点命令、DP/TP 表、通信参数 | — |
| 380–384 | 路由器多节点、策略、会话亲和、容错、MoE、推测解码 | 图 7.10、router 命令、MoE/TBO/SBO、draft 命令 | — |
| 385–390 | DP Attention、生产部署、实践配置 | DP Attention 命令、Mooncake/EP+TP 代码 | session 示例前缀局限（INFO） |
| 391–393 | 总结、代码汇总、实用链接、参考文献 | 全部链接与参考文献 | — |
| 394–399 | RadixCache、benchmark、约束解码、多轮、fork 练习 | 类签名、Python 代码、练习要求与译注 | 原书练习接口/范围疑点（INFO） |
| 400–401 | Packt 解锁页、二维码/按钮、空白页 | 两张原图；401 无正文 | — |

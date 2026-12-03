# Chapter 09 复审 coverage

| PDF 页段 | 对照主题/项目 | 图表/代码/表格核对 | 发现 |
|---|---|---|---|
| 444–448 | 生产 LLM 栈、API gateway、model runner、tokenizer、基础服务 | 图 9.1、FastAPI/uvicorn/curl、依赖版本与端点 | — |
| 449–451 | 请求路由、负载均衡、金丝雀、A/B | routing.py/load_balancer.py/canary.py、流量百分比和一致性哈希 | — |
| 452–454 | 可观测性、可靠性、背压、成本、Kubernetes 原语 | OpenTelemetry/Prometheus、阈值与成本百分比、表 9.1 | — |
| 455–457 | Kubernetes 架构与 k3d 本地开发 | 图 9.2、k3d/k3s 命令、GPU 设备插件 | — |
| 458–461 | k3d GPU 集群、节点检查与 vLLM 部署 | 图 9.3–9.6、kubectl、Secret、Deployment/Service YAML | — |
| 462–465 | Kubernetes vLLM 路由、多模型服务 | 图 9.7–9.8、gateway 端点、模型选择字段 | — |
| 466–470 | llm-d 架构、推理池、prefill/decode 与 KV 传输 | 图 9.9、llm-d 配置、GPU 利用率/带宽说明 | — |
| 471–474 | llm-d 多模型与生产扩展 | 图 9.10、ModelService、路由和伸缩配置 | — |
| 475–479 | 生产部署操作、监控、故障处理 | shell/kubectl 脚本、日志、探针和回滚流程 | — |
| 480–483 | 多模型/多引擎与成本策略 | 服务地址、引擎选择、GPU/CPU 约束和示例 | — |
| 484–487 | 练习、预期学习成果、资源/解锁页 | 练习代码、错误处理、限流/金丝雀逻辑、二维码/链接 | — |

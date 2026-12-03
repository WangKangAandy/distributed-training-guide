# 第 9 章独立审校报告

- 审校结论：**PASS（中文 Markdown 完整性与忠实性审校）**。
- 范围：原 PDF 444–487 页，共 44 页；最终文件 `translation/chapters/chapter-09.zh-CN.md`。
- SHA256：`29dc479ee56f73f254a69234a6cf8cf01f0269bf8fe2f63e0cd54288d9927e9d`。
- 依据：`translation/source/pages/page-444.txt` 至 `page-487.txt`、`chapter-09-source.md`、`page-assets.json`，以及 `book_metadata.json` 指向的原 PDF。全文逐页比较；12 张原图实际查看；所有代码所在原 PDF 页均渲染查看并核对缩进/换行。原页渲染证据保存在 `tmp/pdfs/ch09-review/`。
- 这是译文审校，不是软件运行验证；未训练、部署或生成新 PDF，未根据新版本 API 重写原书。最终中文 PDF 的排版验收应在全书末轮进行。

## 逐页证据

“通过”表示已与该页源文核对并保留正文、数字、代码、图表及练习要素；跨页代码按完整块检查，页标仅为溯源标记。

| PDF 页 | 核对证据及结果 |
| --- | --- |
| 444 | 章名、副标题、Vogels 引语、传统 ML/CV/扩散模型区别和自回归输出；2 token 开头与次页 2,000 衔接。通过。 |
| 445 | KV cache、流式输出、四类组件与 tokenizer 可选性全部保留。通过。 |
| 446 | 实看图 9.1 的网关/运行器/监控与图例；Qwen2.5-1.5B、8GB、两种替代模型与依赖引入齐全。通过。 |
| 447 | 原版 shell 块逐项核对 conda/Python/六个依赖版本、HF_TOKEN、8002/8000、curl 及许可说明。通过。 |
| 448 | tokenizer_service 8001、CLIP 标识、两种 tokenize 与 count 请求、监控边界与路由引入。通过。 |
| 449 | 三种路由、三种负载均衡、所有类名与四个代码文件路径齐全。通过。 |
| 450 | 金丝雀 10%、错误率/延迟 10%/20%、两倍回滚及 10→25→50→75→100；Python 初始化与后页连续。通过。 |
| 451 | 原版确认 if/elif 缩进；指标、TrafficShifter、ABTestConfig、用户一致性及运维引入无漏项。通过。 |
| 452 | 三类可观测性、p50/p95/p99、5 秒、冷启动 30–60 秒、120%/50% 与 503 背压完整。通过。 |
| 453 | Spot 60%–90%/50%、7B 对 13B 成本说明、fault_tolerance 路径、Kubernetes 声明式/自愈段完整。通过。 |
| 454 | 表 9.1 七行三列核对，含 HPA/KEDA/PDB 链接与 nvidia.com/gpu: 1。保留源表 PDB 表述。通过。 |
| 455 | 实看图 9.2、90%/10%、两 Deployment 与 HPA；k3d/llm-d 链接、跨页末句完整。通过。 |
| 456 | 三步脚本、Dockerfile/DaemonSet、K3S_TAG/CUDA_TAG 逐项核对原版；k3s URL 完整。通过。 |
| 457 | 实看图 9.3，k3s-cuda 标签、控制平面/worker、GPU 透传；节点 Ready 输出与时间版本保留。通过。 |
| 458 | 实看图 9.4 的 8/8/0/0 两组数值；Capacity/Allocatable/Allocated 释义、Secret 命令与 gated 模型说明。通过。 |
| 459 | llama YAML、kubectl watch/logs、图 9.5 启动日志、2–5 分钟；跨页 curl 起始保留。通过。 |
| 460 | curl 续行与 JSON、图 9.6 的响应；0.2/20%/0.85/0.8–0.9、120–180 秒、failureThreshold≥3、64MB 完整。通过。 |
| 461 | 共享内存续句、多 GPU 配置、清理命令、两个管理脚本及 model 路由正文。通过。 |
| 462 | 实看图 9.7 的两个服务与 8000 端口；start/status、输出前半与次页拼接。通过。 |
| 463 | 原版核对节点/Pod/Service 输出与 IP/AGE，routing YAML 层级、两个 FQDN 和域名模板。通过。 |
| 464 | 原版核对两组 curl/节选响应、8080、stop 与多引擎引入；响应本身的缺引号/省略按原书保留。通过。 |
| 465 | start/status 命令及 multi-engines、两引擎 Pod/Service/IP/AGE 全量保留。通过。 |
| 466 | 实看图 9.8 并确认 owned_by 与 inference_server 不一致，译注准确；三条 YAML 路由及 null 默认项完整。通过。 |
| 467 | 两组 curl、显式 SGLang 字段、token 用量、模型聚合与生产中间件建议齐全。通过。 |
| 468 | 四种框架比较、引用 [1]–[8]、llm-d 定义、10,000 对 100 token 与 SLA 跨页句。通过。 |
| 469 | 调度续句、预填充/解码分离、N/S/E/W 缓存、变体自动伸缩和四厂商硬件型号完整。通过。 |
| 470 | 实看图 9.9 的 Envoy/IGW/Prefill/Decode/NIXL-NVMe 结构、入口职责与跨页疑问句。通过。 |
| 471 | KV 传输、共享 NVMe、K8s 1.29、70B+、NVLink/IB/RoCE/TPU 网络、Helm/values 与四 GPU/90% 完整。通过。 |
| 472 | QPS 续句、两个代码目录、三种 well-lit paths、70B/10,000、TTFT/TPOT、MoE 续句完整；修正专家并行与 TPOT 译名。通过。 |
| 473 | MoE 续句、监控指标/缓存命中率、路径选择、min/max/QPS、ModelService/InferencePool 自动发现完整。通过。 |
| 474 | 实看图 9.10，两个 ModelService 各 2 Pod；0.14.1/0.5.0/0.15.1 与命令连排译注均按原 PDF 核验。通过。 |
| 475 | Pod 状态、modelArtifacts YAML 层级、两个模型 8001/8002 请求与节选响应完整。通过。 |
| 476 | --with-gateway、统一 8000、两组请求、example.log 与自动路由解释完整。通过。 |
| 477 | 表 9.2 七行三列与比较正文全部保留；vLLM-first、SGLang issue #403 与自定义网关限定完整。通过。 |
| 478 | 迁移说明、小结四段、下一章引导及九项代码摘要齐全。通过。 |
| 479 | 五组有用链接与参考 1–2；损坏 llm-d 链接按 PDF 可见文字恢复，而非复制损坏 annotation。通过。 |
| 480 | 参考 3–12、RDMA/NVMe 解释；ModelRouter 两方法骨架、前三项要求，含 404。通过。 |
| 481 | 路由练习后两要求、完整测试/异常分支；RateLimiter 起始骨架已并入连续块。通过。 |
| 482 | RateLimiter 三方法、五项要求及两段循环测试，10/5/5/10 与响应头准确；原版缩进核验。通过。 |
| 483 | CanaryDeployment 六个接口（含 property）、五项要求、0–100/0.05/10→25→50→100 保留。通过。 |
| 484 | 模拟测试所有行、两种错误率/50–200/100 次循环；原版确有两行顶格错误，修正已明确译注；追踪前两 span 要求。通过。 |
| 485 | 追踪其余四 span、五属性、上下文传播/导出要求；导入与处理函数前半并入连续块。通过。 |
| 486 | 追踪后半与示例请求；外部依赖未补实现；k3d 四要求、三个 flags、两模型端口及验证起始全部保留。通过。 |
| 487 | 第二模型验证、四项交付物、六项学习成果、资源访问流程/发票说明、二维码及按钮两图全部保留。通过。 |

## 本轮修正

1. 将 Wide Expert-Parallelism 的“广泛专家并行”改为“大规模专家并行（Wide Expert-Parallelism）”，避免把部署规模误解为应用范围。
2. TPOT 译名补足“每个输出 token”的单位含义。
3. 明确 OpenTelemetry 片段本身未导入 asyncio，不推定各独立练习共享运行环境；保留未实现的练习边界。
4. 翻译 p466 默认路由与 p475–476 请求示例的说明性注释，补充 p487 按钮的中文替代文字“立即解锁”。
5. 审校确认译者已有 p484 两行缩进修正及说明、p474 连排命令分隔说明合理。未修改表达式或代做练习。

## 源书疑点及处理

- p466 图上方使用 owned_by，下方及正文代码使用 inference_server；原图保留并明确译注。
- p472 将多引擎示例描述为引擎无关路由，p477 则明确原生引擎选择尚不支持、需自定义网关；两处均忠实保留，不能把前者理解为对原生路由能力的无条件保证。
- p474 原 PDF 实际将 cdcode/k3d&&./build.sh.vLLMandllm-dmovequickly 连排；依句意分隔并说明，不改版本或操作。
- p484 is_canary、success 在原 PDF 确实顶格；只将这两行放入循环并保留译注。
- p485–486 OpenTelemetry 测试并不实现全部要求，依赖外部 tokenize/detokenize/model，且没有本段 asyncio 导入；未补全。
- p464/467/475/476 响应为源书节选，含省略号，p464 第一段 prompt_logprobs 前还缺引号；不是完整可解析 JSON，照录不扩写。
- p479 两类 llm-d PDF 链接 annotation 损坏（每类两条记录）。已按可见文字恢复 https://github.com/llm-d/llm-d 与 https://www.llm-d.ai/；其余非空源 URI 均在译文中找到。
- p454 将 Pod restart 与 PodDisruptionBudget 并列等原书概括、p460 的约 0.85 默认值和各 llm-d 能力描述按原书保留；没有借审校更新成新版本技术指南。

## 合章及最终验证

- 44 个 PDF 页标严格覆盖 444–487、唯一且递增。
- 12 个图片链接全部存在；10 幅编号图与末页 2 张资源图无漏项。
- 49 个代码块（98 个围栏）；8 个完整 Python 块全部通过 ast.parse。此检查只验证语法结构，不验证导入、外部服务或练习运行正确性。
- p450–451、459–460、462–463、481–482、485–486、486–487 的跨页代码连续核对；合章仅搬动页标/围栏，没有丢失代码行。页标已置于完整代码块之前，因而不应据页标机械推断每行代码的原页归属。
- 文本段落、表格、五道练习的要求/骨架/测试/交付物均已逐项核对；无摘要替代正文。
- 剩余译文阻断问题：无。上述源书问题、外部链接当前可达性和软件实际运行不属于本次 PASS 的保证；最终 PDF 尚待全书完成后单独验证。

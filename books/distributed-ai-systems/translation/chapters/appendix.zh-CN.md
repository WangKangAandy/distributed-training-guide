<!-- PDF page 539 -->

# 附录

## OpenAI 兼容 API 端点

vLLM 和 SGLang 都提供与 OpenAI 兼容的 API。

下表列出了常用端点及其用法：

| 端点 | 方法 | 说明 | 用法 |
| --- | --- | --- | --- |
| `/v1/models` | GET | 列出可用模型 | `curl http://localhost:8000/v1/models` |
| `/v1/completions` | POST | 为基础模型提供文本补全 | 用于基础模型，配合 `prompt` 参数使用 |
| `/v1/chat/completions` | POST | 为指令微调模型提供聊天补全 | 用于聊天模型，配合 `messages` 参数使用 |
| `/v1/embeddings` | POST | 根据文本生成嵌入 | 用于嵌入模型，配合 `input` 参数使用 |
| `/v1/rerank` | POST | 按照与查询的相关性对文档重新排序 | 配合 `query` 和 `documents` 参数使用（仅限 SGLang） |
| `/v1/classify` | POST | 对文本输入进行分类 | 用于分类模型，配合 `input` 参数使用 |
| `/generate` | POST | 使用扩散模型生成文本 | 用于扩散语言模型，配合 `text` 参数使用（仅限 SGLang） |

<!-- PDF page 540 -->

| 端点 | 方法 | 说明 | 用法 |
| --- | --- | --- | --- |
| `/health` | GET | 健康检查端点 | `curl http://localhost:8000/health` |
| `/metrics` | GET | Prometheus 指标 | `curl http://localhost:8000/metrics` |
| `/docs` | GET | API 文档（Swagger UI） | 在浏览器中打开：`http://localhost:8000/docs` |

**注意**：vLLM 的默认端口是 8000，SGLang 的默认端口是 30000。请相应调整上述示例中的端口。有关详细的 API 文档及各模型的特定要求，请参阅相应文档：

- vLLM API 参考
- SGLang 文档

<!-- PDF page 541 -->

![原书书法：人工智能之分布式系统](../assets/original/page-541-image-01.png)

图中文字说明：书法主体为“人工智能之分布式系统”（原图“系统”写作“系統”）。右侧有书法落款，图中另有印章；原图予以完整保留。

> **译注**：落款及印章中的部分字形无法可靠辨认，未作推测性转写。

2026

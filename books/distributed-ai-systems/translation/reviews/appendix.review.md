# 附录独立复核

- 结论：PASS（Markdown 对原书的完整性与忠实性）。
- 实际译者为独立分工代理，复核由主线程完成；本记录不是译者自检的改名。
- 范围：原 PDF 539–541 页，译稿 `translation/chapters/appendix.zh-CN.md`。
- 证据：逐页源文本、source/page-assets.json、三页原 PDF 渲染（系统临时目录 appendix-source-539.png 至541.png），以及 assets/original/page-541-image-01.png。主审实际查看三页与原图并读回译稿。

| 原 PDF 页 | 独立核对结果 |
| --- | --- |
| 539 | 附录/端点标题及两句说明完整；表格前7行 models/completions/chat/completions/embeddings/rerank/classify/generate 的路径、GET/POST、用途与参数逐格对应；SGLang-only 两处限制保留。curl 与被排版拆开的路径恢复为单行，未改变API。 |
| 540 | 表格余3行 health/metrics/docs、两条curl与浏览器URL完整；默认端口8000/30000及调整说明、模型特定要求、两项文档名称均保留。原PDF此处没有链接注释，也未显示目标URL，译稿未自行添加网址。 |
| 541 | 整幅中文书法及图下2026完整保留。主体“人工智能之分布式系统”含繁体“統”已经说明；落款与印章保持原图，不以猜测性转录替代。页眉/页脚属于重复排版信息，不混入正文。 |

无待补译的正文、表格、命令或图像。原书端点对引擎的支持范围和默认参数按原文翻译，不把本次复核当作当前API兼容性测试。书法细字的可靠转录仍有限，但原图完整保留且原本就是中文，不存在删去原始内容的情况。

最终译稿SHA256：`07cc6524d11358c8e1fb27f57bdb85ddf2c646a5077b4833b37c7b481ac49128`。

未修改译稿，未生成新PDF。该结论仅适用于上述指纹的文件。

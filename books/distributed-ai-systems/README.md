# Distributed AI Systems 学习资料

本目录整理《Distributed AI Systems》的英文原书、简体中文译本、逐章对照材料、原图及评审记录。原书由 Fuheng Wu 著、Packt 出版；书籍内容及图片的权利归原权利人所有，仓库根目录的代码许可证不改变其权利状态。

## 阅读入口

- [英文原书 PDF](pdf/Distributed-AI-Systems-en.pdf)（560 页）
- [中文 PDF](output/pdf/Distributed-AI-Systems-zh-CN.pdf)（454 页，已有构建版本）
- [中文 Markdown 全文](translation/Distributed-AI-Systems-zh-CN.md)
- [逐章中英文对照目录](translation/README.md)
- [独立复审总览](translation/independent-review/README.md)

中文 Markdown 按原书物理页使用 HTML 注释标记；原书目录和索引中的页码是英文书内页码。英文页级提取文本见 [source/pages](translation/source/pages/)，原始图像及公式素材见 [assets/original](translation/assets/original/)。英文提取文本可能存在阅读顺序或公式识别问题，以英文 PDF 页面为准。

## 文件组织

- translation/chapters：16 份中文章节及前后材料。
- translation/source：逐章英文提取稿、560 页文本、原图映射及元数据。
- translation/assets：原图和公式渲染所需资源。
- translation/independent-review：本轮独立代理逐章复审、覆盖记录和抽核报告。
- translation/reviews：此前的翻译、Markdown 和 PDF 验收记录。
- translation/*.py：整理与 PDF 构建脚本；运行环境和限制见 [进度及验收记录](translation/STATUS.md)。

中文 PDF 为已有构建版本，其 SHA256 与此前 PDF 验收记录一致；后续独立复审未改动章节正文。评审是 AI 代理的静态中英文对照，并非外部机构或人工专家认证；原书代码与性能数据未在 GPU 集群执行验证。

如需重新构建 PDF，请在本目录运行 translation/render_book.py。脚本使用 Windows 的 Noto 中文字体路径，并依赖 Python、Markdown、pymdown-extensions、BeautifulSoup、PyMuPDF、Pillow、Playwright 和 Chrome；更换环境须调整字体与依赖。英文原书及译本的使用和分发须遵循适用的权利许可。

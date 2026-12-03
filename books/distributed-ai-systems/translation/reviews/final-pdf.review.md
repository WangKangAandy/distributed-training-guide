# 最终 PDF 排版与完整性验收

结论：PASS（翻译独立审校以各章报告为准，本报告验收PDF构建与排版）。

文件：`output/pdf/Distributed-AI-Systems-zh-CN.pdf`，454页，27,332,769字节。

SHA256：`5169d533ebd7a699265e3c2393ad21325feac177653fc7ee4031d9d5be5b58e5`。

## 输入与范围

- 输入为16份独立审校后的最终Markdown，包括12章、书前资料、前言、附录、书后资料。构建前再次运行 audit_markdown.py，所有结构检查和审校报告SHA256匹配。
- assemble_markdown.py生成合并稿；render_book.py通过本地HTML、中文字体、MathJax SVG及Chrome打印生成PDF，再加入16个章节书签。
- 专业名称、代码标识和原图中的英文保留。原书目录与索引继续使用原书页码；PDF提供单独的中文章节跳转导航。

## 检查结果

- 164个HTML图片全部成功加载，PDF绘制图像出现次数也是164。
- 445处公式已渲染；MathJax错误和JavaScript错误均为0。
- 16个PDF章节书签，页码与中文导航的内部链接目标一致。
- 按章节对比HTML与PDF提取文本：9,500个长度至少12字符的非公式文本节点无缺失。比较忽略空白和软连字符，排除SVG公式。
- 扫描全部454页的文本边界：0条越界告警；0个空白页。
- 全部页面渲染为13张总览图后进行目视检查；并对公式/表格、长代码和索引页进行高清检查。中文显示正常，未发现裁切、表格重叠或乱码。
- 修复二维码与按钮/链接说明拆页问题，限制高图最大高度，为图下说明保留空间。已审Markdown未因此改动。

## 复现与证据

在仓库根目录执行 `python translation/render_book.py`，再执行 `python translation/verify_pdf.py`。构建依赖Python Markdown、pymdown-extensions、BeautifulSoup、PyMuPDF、Pillow、Playwright、Chrome及本机Noto中文字体；MathJax脚本存放于assets/vendor。

持久证据：final-pdf-build-result.json、final-pdf-browser-checks.json、final-pdf-checks.json。渲染检查图保存在tmp/pdfs/final-build/rendered。

## 验证边界

文本提取检查不证明原书技术论断或示例运行正确；逐章忠实性和源书疑点见对应独立报告。没有运行GPU训练、推理服务或练习；没有验证外部链接的在线可用性。矢量公式依靠渲染与视觉检查，原图内英文由相邻中文图注/说明辅助阅读。

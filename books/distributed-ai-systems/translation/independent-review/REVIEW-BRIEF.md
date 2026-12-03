# 独立中英文复审执行要求

用户要求：对每个章节进行完整中英文对照独立审阅，由主任务持续监控、指导直至全书复审完成。本目录只用于本轮独立复审，不修改既有译文或旧评审。

原始PDF：`C:/Users/andy.wang/Desktop/Personal/Distributed AI Systems A practical guide to building scalable training, inference, and serving systems for production AI .pdf`

最终中文：`translation/chapters/<key>.zh-CN.md`。英文辅助文本：`translation/source/pages/page-NNN.txt`和`translation/source/<key>-source.md`。图片映射：`translation/source/page-assets.json`。PDF是最终证据，提取异常和图表公式需要回到PDF。

1. 不读取或继承旧reviews、STATUS中的PASS。不要修改chapters、parts、旧reviews或PDF。
2. 按原PDF页、段逐项阅读对照所有内容，不能以摘要、字数、hash或抽查替代语义审阅。允许分小段读取以防工具输出截断；每次阅读输出必须完整。
3. 检查漏译/增译/误译、专业术语、条件/否定/单位/数字、表格所有行列、图表与图注、公式上下标、代码/参数、练习/参考资料及中文表达。
4. 区分译文错误、原书疑点、合理译注、纯风格建议。不因原书错误直接判译文错误；不把原书代码视为已运行验证。
5. 各章报告写本目录 `<key>.review.md`，附被审MD的SHA256；记录完整已读PDF页范围以及任何未审项目。每个实质问题含严重度、PDF物理页、MD行号、简短英文原句、现译、理由、建议修订。结论为通过/需修改/未完成。
6. 同时维护自己负责章的 `<key>.coverage.md`，以小页段列出对照主题、图表/代码核对项、发现ID；进度必须实际发生才记录。coverage是过程证据而非语义检查的替代。
7. 每完成1–2章提交进度与报告，继续已分配章节直到结束。遇到工具问题先缩小输出/改用UTF-8文本或PDF渲染；不可把输出省略误认为用户无请求。报告未完成时保留明确续读位置。

主任务负责抽核发现的原文与译文、检查全560页覆盖、全书术语一致性与证据可定位性。最终总报告保留存在问题，不以“全部通过”为目标。

# 第 12 章独立复核

- 结论：**PASS**
- 复核日期：2026-12-02
- 范围：`translation/chapters/chapter-12.zh-CN.md`；原 PDF 第 536–538 页（537、538 页印刷页码为 500、501）。
- 方法：独立逐段阅读三个源文本；按 `translation/source/book_metadata.json` 的路径直接打开原 PDF，以 PyMuPDF 重新抽取三页文本，与已存提取文本逐页比较，三页均完全相同（忽略首尾空白）；将三页渲染为 PNG 并实际逐页查看；另实际查看全部四张原图，逐项对照中文表格；直接读取原 PDF 链接注释并核对 `translation/source/page-assets.json`。未联网查询或更新原书权益。
- 原 PDF：`C:\Users\andy.wang\Desktop\Personal\Distributed AI Systems A practical guide to building scalable training, inference, and serving systems for production AI .pdf`。
- 页面视觉证据：`tmp/pdfs/ch12-review/page-536.png`、`page-537.png`、`page-538.png`。

## 逐页证据

| 原 PDF 页 | 完整性与关键事实核对 | 图片实际查看与中文核对 | 结论 |
| --- | --- | --- | --- |
| 536 | 章号 12、专属权益标题、购买图书附带权益的引句、只需几分钟且只需完成一次的说明均已译出。 | `translation/assets/original/page-536-image-01.png` 三个面板均已查看。PDF/ePub 无 DRM；7 天不限量访问 8,000+ 图书与视频；无须信用卡；仅首次 Packt+ 试用者适用；Packt Reader 的进度同步、深色模式、笔记功能，全部在中文表格保留。 | PASS |
| 537 | 三步解锁标题；第 1 步备好发票供第 3 步使用，纸质发票手机扫描，PDF/JPG/PNG；查找发票 URL；第 2 步扫码或访问网址；按书名选择正确版本及图 12.1 引用；直接从 Packt 购买免发票且第 2 步后立即访问的注意事项均准确。 | `translation/assets/original/page-537-image-01.png` 为原二维码，已查看，保留完整；无需要另译的图中文字。整页渲染确认注意事项位于第 1 步与第 2 步之间，已修正译稿顺序。 | PASS |
| 538 | 图 12.1 图注；第 3 步登录或免费建账号、上传 PDF/PNG/JPG 发票、最大 10 MB、按屏幕指引完成；帮助页面 FAQ、二维码指向帮助页的说明及联系客服邮箱均保留。 | 实际查看 `translation/assets/original/page-538-image-01.png`：标题、Amazon/渠道伙伴说明、查找图书/注册登录/上传凭证三步、帮助文字、搜索箭头标注、书名或 ISBN 提示及免费注册均有中文对照；重复出现的界面标签合并为一行翻译，无语义遗漏。`page-538-image-02.png` 为帮助二维码，已查看并完整保留。 | PASS |

## 修正与链接处理

1. 修正一处顺序：将第 537 页“直接从 Packt 购买无须发票”的注意事项移至第 1 步之后、第 2 步之前，与原 PDF 可见版面一致。提取文本把该说明放在第 2 步之后，因此仅凭提取文本不能发现此问题。
2. 第 537 页发票帮助链接保留 `https://www.packtpub.com/en-us/unlock?step=1`。PDF 链接注释错误地把句末英文句号也纳入 URI（`step=1.`）；译稿将句末标点与地址分开，符合可见正文含义。
3. 解锁链接 `https://packtpub.com/unlock` 与原 PDF 注释一致；帮助链接 `https://www.packtpub.com/unlock-benefits/help` 完整保留。
4. 第 538 页可见正文为邮箱 `customercare@packt.com`；原 PDF 注释将其标为 `https://customercare@packt.com`。译稿准确保留可见邮箱文本，不复制这一错误的网页链接。
5. 二维码未另行解码或联网访问；本次检查为实际查看原图、核对源页面位置及译稿引用，未宣称验证二维码当前目的站点或权益当前有效性。

## 最终核验

- 三页正文、步骤、两条注意事项、一条图注、四张原图及两组图内文字译表全部覆盖；未发现尚未解决的错译、漏译或数字/条件偏差。
- 译稿最终 SHA256：`0d48809b5004498aa679378c7afca9d6c4ba8fe8c82347f52d241625e8db615a`。
- PASS 仅适用于以上哈希对应的章节文件与原书内容忠实度；没有生成译文 PDF，也未修改其他章节。


## 本轮针对性复核

独立查看并比较原图 `translation/assets/original/page-536-image-01.png` 与前言的 `page-036-image-01.png`，两图的资格限制均为“Available for first-time Packt+ trial users only.”。据此仅将第 12 章对应译文中的“首次试用 Packt”改为“首次试用 Packt+”，其余译稿内容保持不变。上方最终 SHA256 已更新为本次修订后的文件值，原有完整复核结论仍为 **PASS**；本次补充复核仅覆盖这一图中文字更正及最终文件哈希，不宣称重新审查整章。

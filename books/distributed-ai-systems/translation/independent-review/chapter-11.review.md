# Chapter 11 independent review

- Reviewed PDF physical pages: 510–535 (page 535 visually confirmed blank/terminal).
- Compared source evidence: `translation/source/pages/page-510.txt`–`page-535.txt`; PDF used for figures, tables, formula, QR and page 535.
- Reviewed Markdown: `translation/chapters/chapter-11.zh-CN.md`; SHA256 `748030D2C16A177F094893D4D6903A03090E35A82B5438F47E9FB8AB4612D7C5`.

## Findings

### CH11-001 — P2, source caveat should be retained for fast-changing claims

- PDF pages: 510–512, 528–530; MD lines 19, 23–47, 360–390 (claims about current GPU counts, market share/spend, model cost, SGLang/vLLM performance and hardware support).
- English evidence: “SGLang now powers more than 400,000 GPUs worldwide”, “Inference workloads now consume over 55%”, “DeepSeek-V3 ... trained for just $5.5 million”, “SGLang achieves 16,215 tok/s on H100”.
- Current translation accurately preserves the quantities and includes a chapter-level translator note at MD line 7 stating that time-sensitive figures are historical-at-writing claims. No mistranslation found. This is recorded as a review caveat, not a translation error; if the note is intentionally kept, no revision is required.

### CH11-002 — P2, figure/text discrepancy is correctly surfaced

- PDF page: 520; MD lines 270–280.
- English evidence: prose lists “a hospital ... a bank ... a mobile app, and IoT devices”, while Figure 11.2 visibly contains two hospitals, a bank and a mobile client.
- Current translation preserves the source prose and adds an explicit translator note explaining the mismatch rather than silently normalizing the figure. No error.

### CH11-003 — P3, QR block and exercise content retained

- PDF page: 534; MD lines 650–669.
- English evidence: “Scan the QR code (or go to packtpub.com/unlock)...” plus invoice note and hands-on MoE routing exercise.
- Current translation retains the QR asset, URL, invoice note, and all exercise requirements. No omission found.

## Conclusion

通过（no substantive translation defect found in pages 510–535). All prose, numeric claims, tables, code/class names, formulas, figures, references, exercises and QR block were checked; CH11-001/002 are evidence notes only.

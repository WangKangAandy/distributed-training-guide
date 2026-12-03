from __future__ import annotations

import argparse
import json
import subprocess
import re
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parent
CHAPTER_DIR = ROOT / "chapters"
REVIEW_DIR = ROOT / "reviews"
MERGED_MD = ROOT / "Distributed-AI-Systems-zh-CN.md"
MERGED_HTML = ROOT / "Distributed-AI-Systems-zh-CN.html"
OUTPUT_PDF = ROOT.parent / "output" / "pdf" / "Distributed-AI-Systems-zh-CN.pdf"

ORDER = [
    ("preface", "preface.zh-CN.md", "前言"),
    ("chapter-01", "chapter-01.zh-CN.md", "第 1 章"),
    ("chapter-02", "chapter-02.zh-CN.md", "第 2 章"),
    ("chapter-03", "chapter-03.zh-CN.md", "第 3 章"),
    ("chapter-04", "chapter-04.zh-CN.md", "第 4 章"),
    ("chapter-05", "chapter-05.zh-CN.md", "第 5 章"),
    ("chapter-06", "chapter-06.zh-CN.md", "第 6 章"),
    ("chapter-07", "chapter-07.zh-CN.md", "第 7 章"),
    ("chapter-08", "chapter-08.zh-CN.md", "第 8 章"),
    ("chapter-09", "chapter-09.zh-CN.md", "第 9 章"),
    ("chapter-10", "chapter-10.zh-CN.md", "第 10 章"),
    ("chapter-11", "chapter-11.zh-CN.md", "第 11 章"),
    ("chapter-12", "chapter-12.zh-CN.md", "第 12 章"),
    ("appendix", "appendix.zh-CN.md", "附录"),
    ("backmatter", "backmatter.zh-CN.md", "书后资料与索引"),
]
ORDER.insert(0, ("frontmatter", "frontmatter.zh-CN.md", "书前资料"))


def review_status(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"(?:状态|Status)[*\s]*[:：][*\s]*`?([A-Z_]+)", text)
    return match.group(1) if match else "UNKNOWN"


def collect(allow_incomplete: bool) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    missing: list[str] = []
    blocked: list[str] = []
    for key, filename, label in ORDER:
        chapter = CHAPTER_DIR / filename
        review = REVIEW_DIR / f"{key}.review.md"
        if not chapter.exists() or not review.exists():
            missing.append(key)
            continue
        status = review_status(review)
        if status != "PASS":
            blocked.append(f"{key}={status}")
        rows.append((key, filename, label))
    if missing and not allow_incomplete:
        raise SystemExit(f"missing chapter/review files: {', '.join(missing)}")
    if blocked and not allow_incomplete:
        raise SystemExit(f"non-PASS chapters cannot enter final PDF: {', '.join(blocked)}")
    return rows


def build_markdown(rows: list[tuple[str, str, str]]) -> str:
    parts = [
        "# Distributed AI Systems：中文译本",
        "",
        "> 基于用户提供的英文 PDF 翻译。API、代码、命令、模型名、论文名和关键英文专业术语保留原文。",
        "",
        "## 目录",
        "",
    ]
    parts.extend(f"- [{label}](#{key})" for key, _, label in rows)
    parts.append("")
    for key, filename, _ in rows:
        text = (CHAPTER_DIR / filename).read_text(encoding="utf-8").strip()
        parts.extend([f'<a id="{key}"></a>', text, ""])
    return "\n".join(parts)


def build_html(md_text: str) -> str:
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "footnotes", "toc"],
        output_format="html",
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
@font-face {{ font-family: 'Noto Sans SC'; src: url('file:///C:/Windows/Fonts/NotoSansSC-VF.ttf'); }}
@font-face {{ font-family: 'Noto Serif SC'; src: url('file:///C:/Windows/Fonts/NotoSerifSC-VF.ttf'); }}
@page {{ size: A4; margin: 20mm 17mm 18mm 17mm;
  @bottom-center {{ content: counter(page); font-family: 'Noto Sans SC'; font-size: 9pt; color: #666; }}
}}
body {{ font-family: 'Noto Sans SC', sans-serif; color: #1f2937; line-height: 1.65; font-size: 10.5pt; }}
h1 {{ font-family: 'Noto Serif SC', serif; font-size: 25pt; color: #102a43; page-break-before: always; border-bottom: 1px solid #bcccdc; padding-bottom: 4mm; }}
h1:first-child {{ page-break-before: auto; text-align: center; margin-top: 80mm; border: 0; }}
h2 {{ color: #243b53; margin-top: 1.5em; page-break-after: avoid; }}
h3 {{ color: #334e68; page-break-after: avoid; }}
p {{ text-align: justify; orphans: 3; widows: 3; }}
pre {{ background: #f4f7f9; border: 1px solid #d9e2ec; padding: 3mm; white-space: pre-wrap; font-family: Consolas, 'Noto Sans SC', monospace; font-size: 8.3pt; line-height: 1.35; }}
code {{ font-family: Consolas, 'Noto Sans SC', monospace; background: #f4f7f9; padding: 0.5mm 1mm; }}
table {{ width: 100%; border-collapse: collapse; margin: 4mm 0; font-size: 9pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #bcccdc; padding: 1.5mm 2mm; vertical-align: top; }}
th {{ background: #e6f0f7; }}
blockquote {{ border-left: 3px solid #627d98; margin-left: 0; padding-left: 4mm; color: #486581; }}
img {{ max-width: 100%; height: auto; }}
li {{ margin: 1mm 0; }}
</style></head><body>{body}</body></html>"""


def main() -> None:
    global MERGED_MD, MERGED_HTML, OUTPUT_PDF
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.allow_incomplete:
        preview = ROOT.parent / "tmp" / "pdfs"
        preview.mkdir(parents=True, exist_ok=True)
        MERGED_MD = preview / "DRAFT-incomplete.zh-CN.md"
        MERGED_HTML = preview / "DRAFT-incomplete.zh-CN.html"
        OUTPUT_PDF = preview / "DRAFT-incomplete.zh-CN.pdf"
    rows = collect(args.allow_incomplete)
    md_text = build_markdown(rows)
    if args.allow_incomplete:
        md_text = "# 未完成草稿：仅用于排版检查\n\n此版本未经全书独立评审，存在遗漏，请勿视为最终译本。\n\n" + md_text
    MERGED_MD.write_text(md_text, encoding="utf-8")
    MERGED_HTML.write_text(build_html(md_text), encoding="utf-8")
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    try:
        from weasyprint import HTML
        HTML(string=MERGED_HTML.read_text(encoding="utf-8"), base_url=str(ROOT)).write_pdf(str(OUTPUT_PDF))
    except Exception as exc:
        chrome = next((p for p in (
            Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
            Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        ) if p.exists()), None)
        if chrome is None:
            raise RuntimeError("WeasyPrint unavailable and no Chrome/Edge fallback found") from exc
        subprocess.run([
            str(chrome), "--headless", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={OUTPUT_PDF}", str(MERGED_HTML),
        ], check=True)
    print(json.dumps({"chapters": [x[0] for x in rows], "pdf": str(OUTPUT_PDF), "bytes": OUTPUT_PDF.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()

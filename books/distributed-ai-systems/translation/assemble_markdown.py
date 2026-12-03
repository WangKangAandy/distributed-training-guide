"""Assemble reviewed chapter files without invoking a PDF renderer."""
import json
import re
from pathlib import Path
from audit_markdown import audit

ROOT = Path(__file__).resolve().parent


def rebase_links(text, known):
    output = []
    fence = None
    for line in text.splitlines():
        match = re.match(r'^\s{0,3}(`{3,}|~{3,})(.*)$', line)
        if match:
            if fence is None:
                fence = (match[1][0], len(match[1]))
            elif match[1][0] == fence[0] and len(match[1]) >= fence[1] and not match[2].strip():
                fence = None
            output.append(line)
            continue
        if fence is None:
            line = line.replace('](../assets/', '](assets/')
            for key in known:
                line = line.replace(f']({key}.zh-CN.md)', f'](#{key})')
                line = line.replace(f'](../chapters/{key}.zh-CN.md)', f'](#{key})')
        output.append(line)
    return '\n'.join(output)


def main():
    result = audit()
    failures = [x for x in result['chapters'] if x['problems']]
    if failures:
        raise SystemExit('Cannot assemble: ' + '; '.join(x['key'] + ': ' + ','.join(x['problems']) for x in failures))
    known = [x['key'] for x in result['chapters']]
    parts = ['# Distributed AI Systems：中文译本', '',
             '> 各章依据用户提供的英文 PDF 翻译，保留专业名称、原始代码和原图。译注与原文分开。各章已进行独立内容复核；代码未在 GPU 集群实际运行。', '',
             '> 本汇总文件中的原书目录与索引页码沿用英文原书页码；不是未来中文 PDF 页码。', '',
             '## 章节导航', '']
    for row in result['chapters']:
        source = ROOT / 'chapters' / f"{row['key']}.zh-CN.md"
        heading = next((x.lstrip('# ').strip() for x in source.read_text(encoding='utf-8-sig').splitlines() if x.startswith('# ')), row['title'])
        parts.append(f"- [{heading}](#{row['key']})")
    for row in result['chapters']:
        text = (ROOT / 'chapters' / f"{row['key']}.zh-CN.md").read_text(encoding='utf-8-sig')
        parts.extend(['', f'<a id="{row["key"]}"></a>', '', rebase_links(text.strip(), known), ''])
    target = ROOT / 'Distributed-AI-Systems-zh-CN.md'
    target.write_text('\n'.join(parts), encoding='utf-8')
    (ROOT / 'reviews/assembled-inputs.json').write_text(json.dumps({
        'output': target.name,
        'inputs': [{'key': x['key'], 'sha256': x['sha256']} for x in result['chapters']],
        'transformations': ['Concatenate in source order', 'Add chapter navigation anchors',
                            'Rebase image paths and direct chapter links outside code fences'],
        'pdf_generated': False,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Assembled {len(known)} reviewed documents: {target}')


if __name__ == '__main__':
    main()

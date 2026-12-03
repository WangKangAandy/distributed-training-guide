"""Structural delivery audit; does not substitute for independent content review."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent


def audit():
    metadata = json.loads((ROOT / 'source/book_metadata.json').read_text(encoding='utf-8-sig'))
    assets = json.loads((ROOT / 'source/page-assets.json').read_text(encoding='utf-8-sig'))
    rows = []
    for key, first, last, title in metadata['source_pages']:
        chapter = ROOT / 'chapters' / f'{key}.zh-CN.md'
        review = ROOT / 'reviews' / f'{key}.review.md'
        problems = []
        if not chapter.exists() or not review.exists():
            rows.append({'key': key, 'problems': ['chapter_or_review_missing']})
            continue
        raw = chapter.read_bytes()
        text = raw.decode('utf-8-sig')
        report = review.read_text(encoding='utf-8-sig')
        digest = hashlib.sha256(raw).hexdigest()
        # Current content fingerprint must appear explicitly in the actual report.
        hash_matches = digest in report.lower()
        if not hash_matches:
            problems.append('review_hash_missing_or_stale')
        pass_present = bool(re.search(r'\bPASS\b', report))
        if not pass_present:
            problems.append('no_PASS_in_report')
        ids = [int(n) for n in re.findall(r'<!--\s*PDF page (\d+)\s*-->', text)]
        if ids != list(range(first, last + 1)):
            problems.append('source_page_mapping_mismatch')
        image_refs = [im['path'] for page in assets['pages'][first-1:last] for im in page['images']]
        missing_refs = [p for p in image_refs if p not in text]
        missing_files = [p for p in image_refs if not (chapter.parent / p).is_file()]
        if missing_refs:
            problems.append('missing_source_image_references')
        if missing_files:
            problems.append('missing_source_image_files')
        fences = []
        for number, line in enumerate(text.splitlines(), 1):
            m = re.match(r'^\s{0,3}(`{3,}|~{3,})(.*)$', line)
            if not m:
                continue
            if not fences:
                fences.append((m[1][0], len(m[1]), number))
            elif m[1][0] == fences[0][0] and len(m[1]) >= fences[0][1] and not m[2].strip():
                fences.clear()
        if fences:
            problems.append('unclosed_fence')
        leftover = re.findall(r'ASSET_PENDING|idx_[0-9a-f]{6,}|NEEDS_REVIEW|DRAFT / PARTIAL', text)
        if leftover:
            problems.append('draft_or_extraction_markers')
        rows.append({'key': key, 'title': title, 'source_pages': [first, last],
                     'sha256': digest, 'review_hash_matches': hash_matches,
                     'PASS_text_present': pass_present, 'page_markers': len(ids),
                     'source_image_count': len(image_refs), 'missing_image_refs': missing_refs,
                     'missing_image_files': missing_files, 'leftover_markers': leftover,
                     'problems': problems})
    result = {'scope': 'Structural checks only; read reports for review scope and acceptance.',
              'chapter_count': len(rows), 'all_checks_pass': all(not r['problems'] for r in rows),
              'chapters': rows}
    destination = ROOT / 'reviews/markdown-delivery-audit.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    result = audit()
    for row in result['chapters']:
        print(row['key'], ':', ', '.join(row['problems']) or 'structural checks pass')
    raise SystemExit(0 if result['all_checks_pass'] else 1)

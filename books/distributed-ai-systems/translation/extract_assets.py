"""Extract actual painted images, page text, and links for source verification.

The PDF shares its image resource dictionary between pages; get_images() is
therefore not a list of figures actually appearing on a page. get_image_info()
provides painted occurrences. Render their bounding boxes to preserve masks.
"""
import hashlib
import json
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parent
source = ROOT / 'source'
meta = json.loads((source / 'book_metadata.json').read_text(encoding='utf-8-sig'))
pdf = Path(meta['pdf_path'])
doc = fitz.open(pdf)
out = ROOT / 'assets' / 'original'
out.mkdir(parents=True, exist_ok=True)
pages = source / 'pages'
pages.mkdir(exist_ok=True)
manifest = {'source_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(), 'pages': []}
for n, page in enumerate(doc, 1):
    text = page.get_text('text')
    (pages / f'page-{n:03}.txt').write_text(text, encoding='utf-8')
    row = {'pdf_page': n, 'text_file': f'pages/page-{n:03}.txt', 'images': [],
           'links': [{k: str(v) if isinstance(v, (fitz.Rect, fitz.Point)) else v
                      for k, v in link.items()} for link in page.get_links()]}
    for j, info in enumerate(page.get_image_info(), 1):
        box = fitz.Rect(info['bbox']) & page.rect
        if box.is_empty:
            continue
        name = f'page-{n:03}-image-{j:02}.png'
        target = out / name
        # A bounded 3x crop keeps tiny equations readable and large diagrams sharp.
        if not target.exists():
            page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=box, alpha=False).save(target)
        row['images'].append({'path': f'../assets/original/{name}',
                              'bbox': list(box), 'source_width': info['width'],
                              'source_height': info['height']})
    manifest['pages'].append(row)
    if n % 50 == 0:
        print(f'Indexed {n}/{len(doc)} pages', flush=True)
(source / 'page-assets.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'pages': len(doc), 'image_occurrences': sum(len(x['images']) for x in manifest['pages'])}))

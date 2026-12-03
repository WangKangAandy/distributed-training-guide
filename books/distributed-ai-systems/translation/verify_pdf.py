"""Check printed text coverage/bounds and prepare visual review sheets."""
import json,re,hashlib
from pathlib import Path
import fitz
from bs4 import BeautifulSoup,Comment
from PIL import Image,ImageDraw

BASE=Path(__file__).resolve().parent.parent
TMP=BASE/'tmp/pdfs/final-build'
PDF=BASE/'output/pdf/Distributed-AI-Systems-zh-CN.pdf'
def norm(t):return re.sub(r'\s+','',t).replace('\u00ad','')
def main():
    d=fitz.open(PDF)
    html=BeautifulSoup((BASE/'translation/Distributed-AI-Systems-zh-CN.html').read_text(encoding='utf-8'),'html.parser')
    meta=json.loads((TMP/'build-result.json').read_text(encoding='utf-8'))
    texts=[];bounds=[];blank=[]
    for i,p in enumerate(d):
        text=p.get_text();texts.append(text)
        if not re.sub(r'[\s\d/]','',text) and not p.get_images():blank.append(i+1)
        for block in p.get_text('dict')['blocks']:
            if 'lines' not in block:continue
            for line in block['lines']:
                for s in line['spans']:
                    x0,y0,x1,y1=s['bbox']
                    if x0<35 or x1>p.rect.width-35 or y0<30 or y1>p.rect.height-14:
                        bounds.append({'page':i+1,'text':s['text'],'bbox':s['bbox']})
    coverage=[]
    for i,ch in enumerate(meta['chapters']):
        start=ch['page']-1;end=meta['chapters'][i+1]['page']-1 if i+1<len(meta['chapters']) else len(d)
        hay=norm(''.join(re.sub(r'\n\d+ / \d+\n?$', '',t)for t in texts[start:end]))
        sec=html.find('section',id=ch['key'])
        for m in sec.select('.arithmatex'):m.decompose()
        missing=[];count=0
        for node in sec.find_all(string=True):
            if isinstance(node,Comment):continue
            s=norm(str(node))
            if len(s)<12:continue
            count+=1
            if s not in hay:missing.append(s)
        coverage.append({'key':ch['key'],'text_nodes_checked':count,'missing':missing})
    result={'pdf_sha256':hashlib.sha256(PDF.read_bytes()).hexdigest(),'pages':len(d),'bookmarks':d.get_toc(),'text_bounds_flags':bounds,'blank_pages':blank,'text_coverage':coverage}
    (TMP/'pdf-checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    thumbs=TMP/'rendered';thumbs.mkdir(exist_ok=True)
    for first in range(0,len(d),36):
        sheet=Image.new('RGB',(1260,1920),'#d9dfe5');draw=ImageDraw.Draw(sheet)
        for offset,pno in enumerate(range(first,min(first+36,len(d)))):
            p=d[pno];pix=p.get_pixmap(matrix=fitz.Matrix(.32,.32),alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            x=(offset%6)*210+8;y=(offset//6)*320+25
            sheet.paste(im,(x,y));draw.text((x,y-18),str(pno+1),fill='black')
        sheet.save(thumbs/f'sheet-{first//36+1:02d}.jpg',quality=92)
    print(json.dumps({'pages':len(d),'bounds_flags':len(bounds),'blank':blank,'coverage_missing':{r['key']:len(r['missing'])for r in coverage},'sheets':13}))
if __name__=='__main__':main()

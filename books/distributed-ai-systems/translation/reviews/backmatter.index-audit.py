import fitz,json,re,hashlib
from pathlib import Path
pdf=fitz.open(json.loads(Path('translation/source/book_metadata.json').read_text())['pdf_path'])
md=Path('translation/chapters/backmatter.zh-CN.md').read_text(encoding='utf-8')
norm=lambda s:re.sub(r'\s+','',s).replace('–','-')
allrows=[];parent=''; audits=[]
for n in range(548,559):
 entries=[]
 for col,base in enumerate([72,285]):
  lines=[];nums={}
  for b in pdf[n-1].get_text('dict')['blocks']:
   for l in b.get('lines',[]):
    x,y,_,_=l['bbox'];t=''.join(s['text'] for s in l['spans']).strip()
    if y<60 or t=='Index' or (x<270)!=(col==0):continue
    if re.fullmatch(r'[\d\s,–-]+',t) and x>base+30:
     nums[round(y,1)]=t
    else:lines.append((x,y,t))
  for x,y,t in lines:
   if t=='Symbols' or re.fullmatch('[A-Z]',t):continue
   sub=x>base+5
   num=nums.pop(round(y,1),'')
   if entries and not num and ((not sub and not entries[-1]['sub'] and abs(y-entries[-1]['lasty']-9)<.2) or (sub and entries[-1]['sub'])):
    entries[-1]['text']+=('' if entries[-1]['text'].endswith('-') else ' ')+t
    entries[-1]['lasty']=y
   else: entries.append(dict(text=t,nums=num,sub=sub,y=y,lasty=y,col=col))
  for y,num in nums.items():
   candidates=[e for e in entries if e['col']==col and e['y']<y]
   if candidates:candidates[-1]['nums']+=' '+num
   else:print('ORPHAN',n,y,num)
 rows=[]
 for e in entries:
  if not e['sub']: parent=e['text']
  if e['nums']:rows.append([parent+' ／ '+e['text'] if e['sub'] else e['text'],e['nums']])
 sec=re.search(rf'<!-- PDF page {n} -->(.*?)(?=<!-- PDF page|\Z)',md,re.S)[1]
 tr=[ [a.strip() for a in l.strip('|').split('|')] for l in sec.splitlines() if l.startswith('|') and not l.startswith('| ---') and '原索引条目' not in l]
 dif=[]
 if len(rows)!=len(tr):dif.append(['COUNT',len(rows),len(tr)])
 for i,(a,b) in enumerate(zip(rows,tr)):
  if norm(a[0])!=norm(b[0]) or norm(a[1])!=norm(b[2]):dif.append([i,a,b])
 print(n,len(rows),len(tr),'DIFF',json.dumps(dif,ensure_ascii=False))
 audits.append(dict(page=n,source_rows=rows,translation_rows=tr,differences=dif))
Path('translation/reviews/backmatter.index-audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')

"""Print reviewed Markdown with local math rendering and embedded CJK fonts."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import fitz
import markdown
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from assemble_markdown import main as assemble

ROOT = Path(__file__).resolve().parent
TMP = ROOT.parent / 'tmp/pdfs/final-build'
OUTPUT = ROOT.parent / 'output/pdf/Distributed-AI-Systems-zh-CN.pdf'

CSS = r'''
@font-face {font-family:BookSans;src:url("file:///C:/Windows/Fonts/NotoSansSC-VF.ttf");font-weight:100 900;}
@font-face {font-family:BookSerif;src:url("file:///C:/Windows/Fonts/NotoSerifSC-VF.ttf");font-weight:100 900;}
@page {size:A4; margin:19mm 17mm 20mm;}
html {font-size:10pt;}
body {margin:0;color:#202b38;font-family:BookSans,sans-serif;line-height:1.65;overflow-wrap:anywhere;}
h1,h2,h3,h4,h5 {line-height:1.35;color:#183e57;break-after:avoid;font-weight:650;}
h1 {font-size:24pt;font-family:BookSerif,serif;}
h2 {font-size:16pt;margin:1.5em 0 .6em;}
h3 {font-size:12.5pt;margin:1.3em 0 .5em;}
h4,h5 {font-size:10.5pt;margin:1em 0 .4em;}
p,li {orphans:3;widows:3;}
a {color:#185a86;text-decoration:none;}
section.chapter {break-before:page;}
section.cover {height:245mm;box-sizing:border-box;padding-top:55mm;}
.cover h1 {font-size:34pt;line-height:1.5;}
.cover .subtitle {font-size:17pt;color:#486273;}
.cover .note {margin-top:35mm;font-size:10pt;}
.navigation {break-before:page;}
.navigation ul {list-style:none;padding:0;line-height:2;}
pre {background:#f3f6f8;border-left:2pt solid #9db3c2;padding:8pt;white-space:pre-wrap;overflow-wrap:anywhere;font:8pt/1.45 Consolas,BookSans,monospace;tab-size:4;}
code {font-family:Consolas,BookSans,monospace;font-size:.9em;}
pre code {font-size:inherit;}
.highlight {break-inside:auto;}
table {width:100%;border-collapse:collapse;font-size:8.5pt;line-height:1.45;margin:10pt 0;table-layout:auto;}
th,td {border:0.5pt solid #b8c5cd;padding:5pt;vertical-align:top;overflow-wrap:anywhere;}
th {background:#e7eff4;font-weight:650;}
thead {display:table-header-group;}
tr {break-inside:avoid;}
blockquote {margin:9pt 0;padding:6pt 11pt;border-left:3pt solid #7b9db3;background:#f5f8fa;font-size:9pt;}
img {max-width:100%;max-height:200mm;width:auto;height:auto;object-fit:contain;}
p:has(>img) {text-align:center;break-inside:avoid;break-after:avoid;}
svg {max-width:100%;}
mjx-container[display="true"] {break-inside:avoid;overflow:visible;}
.source-directory h2,.source-directory h3,.source-directory h4,.source-directory h5 {font-family:BookSans;font-size:9pt;line-height:1.45;margin:.35em 0;break-after:auto;}
.source-directory h3 {margin-left:10pt;}
.source-directory h4 {margin-left:20pt;}
.source-directory h5 {margin-left:30pt;}
'''


def make_html():
    assemble()
    inputs = json.loads((ROOT/'reviews/assembled-inputs.json').read_text(encoding='utf-8'))['inputs']
    sections, titles = [], []
    for row in inputs:
        key = row['key']
        text = (ROOT/f'chapters/{key}.zh-CN.md').read_text(encoding='utf-8-sig')
        # Source-page markers are editorial metadata, not printed content.
        text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
        body = markdown.markdown(text, extensions=['tables','pymdownx.superfences','pymdownx.arithmatex','attr_list'],
                                 extension_configs={'pymdownx.arithmatex':{'generic':True}})
        soup = BeautifulSoup(body, 'html.parser')
        first = soup.find('h1')
        title = first.get_text(' ', strip=True) if first else key
        titles.append((key,title))
        for im in soup.find_all('img'):
            im['src'] = (ROOT/'chapters'/im['src']).resolve().as_uri()
        for link in soup.find_all('a',href=True):
            if link['href'].endswith('.zh-CN.md'):
                dest = Path(link['href']).name.removesuffix('.zh-CN.md')
                if any(x['key']==dest for x in inputs): link['href']='#'+dest
        if key == 'frontmatter':
            toc = next((h for h in soup.find_all(['h1','h2']) if '目录' in h.get_text()),None)
            if toc:
                wrapper=soup.new_tag('div',attrs={'class':'source-directory'})
                for sibling in list(toc.next_siblings):wrapper.append(sibling.extract())
                toc.insert_after(wrapper)
        sections.append(f'<section class="chapter" id="{key}">{soup}</section>')
    nav='<ul>'+''.join(f'<li><a href="#{key}">{title}</a></li>' for key,title in titles)+'</ul>'
    cover='''<section class="cover"><p>Distributed AI Systems</p><h1>分布式 AI 系统</h1><p class="subtitle">面向生产 AI 的可扩展训练、推理与服务系统实用指南</p><p>Fuheng Wu 著 · 简体中文阅读版</p><div class="note"><p>基于所提供的英文 PDF 完整翻译。专业名称、代码标识与原图保留；译注与原文区分。</p><p>本译本附逐章 Markdown 与独立审校记录。原书目录和索引沿用原书页码；下方章节导航可跳转到中文章节。代码为原书示例，未在 GPU 集群执行验证。</p></div></section>'''
    mathconfig="window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},svg:{fontCache:'none'},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}};"
    vendor=(ROOT/'assets/vendor/tex-svg-full.js').as_uri()
    html=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>分布式 AI 系统 · 中文版</title><style>{CSS}</style><script>{mathconfig}</script><script src="{vendor}"></script></head><body>{cover}<section class="navigation"><h1>中文章节导航</h1>{nav}</section>'+''.join(sections)+'</body></html>'
    target=ROOT/'Distributed-AI-Systems-zh-CN.html'
    target.write_text(html,encoding='utf-8')
    return target, titles


def main():
    TMP.mkdir(parents=True,exist_ok=True)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    target,titles=make_html()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',headless=True,
                                  args=['--allow-file-access-from-files'])
        page=browser.new_page()
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(target.as_uri(),wait_until='load',timeout=120000)
        page.evaluate('async () => {await document.fonts.ready; if(!window.MathJax?.startup?.promise) throw new Error("MathJax unavailable");await MathJax.startup.promise;}')
        check=page.evaluate('''() => ({images:[...document.images].map(i=>({src:i.src,ok:i.complete&&i.naturalWidth>0})), math:document.querySelectorAll('mjx-container').length, mathErrors:[...document.querySelectorAll('[data-mjx-error]')].map(e=>e.getAttribute('data-mjx-error')), chapters:[...document.querySelectorAll('section.chapter')].map(s=>({id:s.id,text:s.innerText.length,code:s.querySelectorAll('pre').length,tables:s.querySelectorAll('table').length}))})''')
        check['javascript_errors']=errors
        (TMP/'browser-checks.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
        if errors or check['mathErrors'] or not all(x['ok'] for x in check['images']):
            raise RuntimeError('HTML asset/math verification failed; see browser-checks.json')
        page.pdf(path=str(TMP/'book-print.pdf'),format='A4',print_background=True,display_header_footer=True,
                 header_template='<div></div>',footer_template='<div style="width:100%;text-align:center;font:8px sans-serif;color:#667788"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
                 prefer_css_page_size=True,outline=True)
        browser.close()
    doc=fitz.open(TMP/'book-print.pdf')
    # Existing links on the navigation page have precise chapter destinations.
    starts=[]
    for p in doc:
        if '中文章节导航' in p.get_text():
            for link in p.get_links():
                if link.get('page',-1)>=0 and link.get('nameddest') in dict(titles): starts.append(link['page']+1)
            if len(starts)>=len(titles):break
    if len(starts)!=len(titles):raise RuntimeError(f'Navigation destinations: {len(starts)} vs {len(titles)}')
    doc.set_toc([[1,title,start] for (_,title),start in zip(titles,starts)])
    doc.set_metadata({'title':'分布式 AI 系统：中文译本','author':'Fuheng Wu','subject':'Distributed AI Systems 简体中文阅读版'})
    doc.save(OUTPUT,garbage=3,deflate=True)
    evidence={'pages':len(doc),'chapters':[{'key':key,'title':title,'page':n}for (key,title),n in zip(titles,starts)],'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),'pdf':str(OUTPUT)}
    (TMP/'build-result.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'pages':len(doc),'bytes':OUTPUT.stat().st_size,'math':check['math'],'images':len(check['images'])}))


if __name__=='__main__':main()

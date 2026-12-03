import sys, re, html
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(s):
        super().__init__(); s.out=[]; s.skip=0
    def handle_starttag(s,t,a):
        if t in ('script','style'): s.skip+=1
        if t in ('p','div','tr','br','h1','h2','h3','h4','li','table','figcaption','section'): s.out.append('\n')
        if t in ('td','th'): s.out.append(' | ')
        if t=='math':
            d=dict(a); 
            if 'alttext' in d: s.out.append(' $'+d['alttext']+'$ '); s.skip+=1; s.mathskip=True
    def handle_endtag(s,t):
        if t in ('script','style'): s.skip-=1
        if t=='math' and getattr(s,'mathskip',False): s.skip-=1; s.mathskip=False
    def handle_data(s,d):
        if not s.skip: s.out.append(d)
for f in sys.argv[1:]:
    p=P(); p.feed(open(f,encoding='utf-8',errors='replace').read())
    t=''.join(p.out); t=re.sub(r'[ \t]+',' ',t); t=re.sub(r'\n\s*\n+','\n',t)
    open(sys.argv[0].rsplit('/',1)[0]+'/../fi2010_text_2026-12-02/'+f.rsplit('/',1)[1].replace('.html','.txt'),'w').write(t)
    print(f,len(t))

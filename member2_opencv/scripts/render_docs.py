"""Render the current local Markdown guides as standalone offline HTML."""
from pathlib import Path
import html,re
import markdown
ROOT=Path(__file__).resolve().parents[1]
files=[ROOT/'README_中文.md',ROOT/'README.md',*sorted((ROOT/'docs').glob('*.md'))]
css='''body{font:17px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#1b3443;background:#f4f7f7;margin:0}main{max-width:1080px;margin:35px auto;padding:35px 45px;background:white;border:1px solid #d8e4e6;border-radius:12px}h1{font-size:32px;line-height:1.35}h2{font-size:24px;border-top:1px solid #d8e4e6;padding-top:28px;margin-top:35px}h3{font-size:20px}a{color:#006f78;text-underline-offset:3px}pre{padding:20px;background:#edf3f4;overflow:auto;font:14px/1.6 ui-monospace,monospace;border-radius:8px}code{font:14px ui-monospace,monospace}table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow:auto}td,th{padding:10px 12px;border:1px solid #d8e4e6;text-align:left}th{background:#edf3f4}blockquote{border-left:4px solid #9bb;padding-left:18px}img{max-width:100%}nav{font-size:14px;color:#526a77}li{margin:7px 0}@media(max-width:700px){main{margin:0;padding:22px 18px;border:0}h1{font-size:27px}}'''
for p in files:
    source=p.read_text();body=markdown.markdown(source,extensions=['tables','fenced_code','toc'])
    def local_link(match):
        target=match.group(1)
        if '://' not in target and (p.parent/target).exists():return 'href="'+target[:-3]+'.html'+(match.group(2) or '')+'"'
        return match.group(0)
    body=re.sub(r'href="([^"#]+\.md)(#[^"]*)?"',local_link,body)
    home='../START_HERE.html' if p.parent.name=='docs' else 'START_HERE.html'
    title=html.escape(source.splitlines()[0].lstrip('# '))
    doc=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><main><nav><a href="{home}">返回项目总入口</a> · 离线说明文档</nav>{body}</main></html>'
    p.with_suffix('.html').write_text(doc,encoding='utf-8')
print(f'Rendered {len(files)} offline HTML guides.')

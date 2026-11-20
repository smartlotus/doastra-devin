from pathlib import Path
import re,base64,json
import markdown
OUT=Path(__file__).resolve().parent
md=(OUT/"manuscript_en.md").read_text(encoding="utf-8-sig")
assert "<!-- VERIFIED_" not in md, "Literature not integrated"
assert not re.search(r"[\u3400-\u9fff]",md), "Non-English CJK text remains"
content=markdown.markdown(md,extensions=["tables","fenced_code"])
def embed(m):
 p=OUT/m.group(1)
 assert p.is_file(),p
 return 'src="data:image/svg+xml;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
content=re.sub(r'src="(figures/[^"]+\.svg)"',embed,content)
# Keep figures and captions together for print.
content=re.sub(r'<p>(<img.*? />)</p>\s*<p><em>(.*?)</em></p>',
 lambda m:'<figure>'+m.group(1)+'<figcaption>'+m.group(2)+'</figcaption></figure>',content,flags=re.S)
content=re.sub(r'(<table>.*?</table>)\s*<p><em>(.*?)</em></p>', lambda m:'<div class="table-block">'+m.group(1)+'<p><em>'+m.group(2)+'</em></p></div>',content,flags=re.S)
css="""
@page { size:A4; margin:19mm 19mm 20mm; @bottom-center { content:counter(page); font-size:9pt; } }
* {box-sizing:border-box}
body {margin:0;background:#e8ebef;color:#171717;font:15px/1.85 "Times New Roman",Georgia,serif}
main{max-width:900px;margin:32px auto;background:white;padding:58px 66px;box-shadow:0 3px 20px #0001}
h1{font-size:27px;line-height:1.55;text-align:center;margin:0 0 22px}
h2{font-size:20px;border-bottom:1px solid #aaa;margin:30px 0 13px;break-after:avoid}
h3{font-size:17px;margin:22px 0 9px;break-after:avoid}
p{margin:10px 0;text-align:justify;orphans:3;widows:3}
h1+p,p:has(>strong:only-child){text-align:center}
blockquote{margin:18px 0;padding:10px 16px;border-left:3px solid #53667b;background:#f4f6f8;font-size:13px}
table{border-collapse:collapse;width:100%;margin:18px 0 9px;font-size:12px;border-top:1.5px solid #333;border-bottom:1.5px solid #333}
th{border-bottom:1px solid #444;font-weight:600}
th,td{padding:7px 6px;text-align:left;vertical-align:top}
thead{display:table-header-group}tr{break-inside:avoid} table,.table-block{break-inside:avoid}
figure{margin:24px 0;break-inside:avoid}
figure img{width:100%;height:auto}
figcaption{font-size:12px;line-height:1.6;margin-top:8px;text-align:justify}
a{color:#1c4f7d;text-decoration:none;overflow-wrap:anywhere}
code{font:12px Consolas,monospace;overflow-wrap:anywhere}
li{margin:4px 0}
@media print{body{background:white;font-size:10.5pt;line-height:1.65}main{margin:0;padding:0;max-width:none;box-shadow:none}
 h1{font-size:19pt}h2{font-size:14pt}h3{font-size:12pt}table{font-size:8.2pt}figure{margin:16px 0}
 figcaption{font-size:8.5pt}blockquote{font-size:9pt}a{color:inherit}}
"""
page='<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Spatially Conditional Performance of Visuomotor Imitation Policies</title><style>'+css+'</style></head><body><main>'+content+'</main></body></html>'
(OUT/"manuscript_en.html").write_text(page,encoding="utf8")
assert page.count("<figure>")==6
assert "<table>" in page
print(json.dumps({"figures_embedded":6,"tables":page.count("<table>"),"markdown_characters":len(md)},ensure_ascii=False))




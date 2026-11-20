from pathlib import Path
import json
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
O=Path(__file__).resolve().parent
d=pdfium.PdfDocument(str(O/"manuscript_en.pdf"));(O/"qa_en").mkdir(exist_ok=True)
rows=[]
thumbs=[]
for i,p in enumerate(d):
 text=p.get_textpage().get_text_range();pix=p.render(scale=1.3).to_pil()
 pix.save(str(O/"qa_en"/f"page_{i+1:02d}.png"))
 rows.append({"page":i+1,"characters":len(text),"width":p.get_width(),"height":p.get_height()})
 im=Image.open(O/"qa_en"/f"page_{i+1:02d}.png").convert("RGB");im.thumbnail((300,424))
 canvas=Image.new("RGB",(320,454),"#e8ebef");canvas.paste(im,((320-im.width)//2,20))
 ImageDraw.Draw(canvas).text((12,435),f"Page {i+1}",fill="black");thumbs.append(canvas)
sheet=Image.new("RGB",(320*3,454*((len(thumbs)+2)//3)),"white")
for i,im in enumerate(thumbs):sheet.paste(im,((i%3)*320,(i//3)*454))
sheet.save(O/"qa_en"/"contact_sheet.png")
full="\n".join(p.get_textpage().get_text_range() for p in d)
assert "11700" in full and "63/398" in full
assert len(d)>5
(O/"qa_en"/"pdf_qa.json").write_text(json.dumps({"pages":len(d),"page_details":rows,"text_characters":len(full)},ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps({"pages":len(d),"characters":len(full),"page_character_counts":[r["characters"] for r in rows]}))




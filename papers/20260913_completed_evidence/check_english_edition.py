from pathlib import Path
import re,json,hashlib
O=Path(__file__).resolve().parent
en=(O/"manuscript_en.md").read_text(encoding="utf-8-sig")
assert not re.search(r"[\u3400-\u9fff]",en)
assert hashlib.sha256((O/"manuscript_zh.md").read_bytes()).hexdigest()=="b76a13aab2be4aa5f8b5d0f973a560fdfd84a7a50be4082e7a2c911c59888e9f"
images=re.findall(r"!\[.*?\]\((figures/[^)]+)\)",en)
assert len(images)==6
for p in images:assert (O/p).is_file()
tables=re.findall(r"(?m)^\|[^\n]*\n\|[\s:|\-]+\|",en)
assert len(tables)==9,len(tables)
for n in ["22/100","29/100","70/100","13/100","35/100","63/100","63/398","33/398","36/398"]:
 assert n in en,n
assert "12380" in en or "12,380" in en
assert "exploratory" in en.lower() and "101" in en
result={"status":"PASS","language":"English","cjk_characters":0,"figures":6,"tables":9,
"chinese_original_unchanged":True,"critical_primary_and_student_counts":"PASS",
"manuscript_sha256":hashlib.sha256((O/"manuscript_en.md").read_bytes()).hexdigest()}
(O/"evidence/english_edition_checks.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(json.dumps(result))


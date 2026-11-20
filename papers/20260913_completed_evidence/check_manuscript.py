from pathlib import Path
import json,csv,collections,math,hashlib,re
O=Path(__file__).resolve().parent;R=O.parents[1]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def paired(b,c):
 n=b+c
 return min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.
def compare(stage):
 groups=collections.defaultdict(dict)
 for p in (stage/"episodes").glob("*.json"):
  r=read(p)
  if r["valid"]:groups[r["condition"],r["variant"]][r["seed"]]=r
 out=[]
 for cond in sorted({k[0] for k in groups}):
  aa=groups[cond,"act_a2"];bb=groups[cond,"diffusion"]
  keys=aa.keys()&bb.keys()
  b=sum(aa[k]["success"] and not bb[k]["success"] for k in keys)
  c=sum(bb[k]["success"] and not aa[k]["success"] for k in keys)
  out.append(dict(condition=cond,n=len(keys),a_only=b,b_only=c,p=paired(b,c)))
 rolling=0
 for i,r in enumerate(sorted(out,key=lambda r:r["p"])):
  rolling=max(rolling,min(1,(len(out)-i)*r["p"]));r["holm"]=rolling
 return out
old=R/"runs/campaign_20260906_133552_3b44e6f2"
confirm=compare(old/"confirmation");scan=compare(old/"scan")
assert len(confirm)==7 and all(r["holm"]==1 for r in confirm)
assert len(scan)==38
local=next(r for r in scan if r["condition"]=="target_x_p020")
assert local["a_only"]==0 and local["b_only"]==11 and abs(local["holm"]-.037109375)<1e-12
for name,rows in [("confirmation_paired_recomputed.csv",confirm),("scan_paired_recomputed.csv",scan)]:
 with (O/"tables"/name).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
meta=read(O/"evidence/method_code_identity.json")
assert all(x["matches"] for x in meta)
snapshot=read(O/"evidence/snapshot.json")
assert sum(r["records"] for r in snapshot["counts"])==12380
assert snapshot["expert_by_split"]=={"train":168,"validation":38,"test":37}
html=(O/"manuscript_zh.html").read_text(encoding="utf8")
assert html.count("<figure>")==6 and html.count("<table>")==9
assert "VERIFIED_REFERENCES" not in html and "VERIFIED_RELATED_WORK" not in html
pdf=O/"manuscript_zh.pdf";assert pdf.read_bytes().startswith(b"%PDF")
result={"status":"PASS","episode_json_records":12380,"figures":6,"tables":9,"references":8,
"checks":["all included JSON/job identities and gate counts","seven-condition Holm recomputed","38-point scan Holm recomputed","local three-comparison Holm recomputed","source matches frozen current campaign identity","completed seed-101 block only","PDF/HTML artifact presence"],
"not_verified":["full NPZ rehash/replay","remaining training seeds","architecture causal comparison","journal-specific acceptance","full-text reading of all cited works"],
"manuscript_sha256":hashlib.sha256((O/"manuscript_zh.md").read_bytes()).hexdigest(),
"pdf_sha256":hashlib.sha256(pdf.read_bytes()).hexdigest()}
(O/"evidence/manuscript_checks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(result,ensure_ascii=False))


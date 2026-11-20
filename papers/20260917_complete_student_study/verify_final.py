from pathlib import Path
import json,csv,re,hashlib
R=Path(r"C:\Users\28389\Desktop\doastraforgpt");O=R/"papers/20260917_complete_student_study";REP=R/"reports/final_review_20260917"
D=json.loads((REP/"complete_analysis.json").read_text());S=json.loads((REP/"snapshot.json").read_text())
m=(O/"manuscript_en.md").read_text(encoding="utf-8-sig");page=(O/"manuscript_en.html").read_text()
assert S["recorded"]==23400 and all(r["gate_pass"] for r in S["stages"])
assert all(r["a0_recorded"]==r["a2_recorded"]==1300 for r in S["stages"])
assert D["totals"]=={"act_a0":{"success":2133,"valid":11556},"act_a2":{"success":1591,"valid":11556}}
assert D["higher_a0_models"]==7
assert "'verdict': 'PASS'" in (REP/"suite_verification.log").read_text(encoding="utf-8-sig")
assert len(S["training"])==9
assert not re.search(r"[\u3400-\u9fff]",m)
assert page.count("<figure>")==8 and page.count("<table>")==10
for r in D["summary"]:assert f'{100*r["mean_macro"]:.2f}' in m
for p in re.findall(r'!\[.*?\]\(([^)]+)\)',m):assert (O/p).is_file()
for phrase in ["935 of 1300","365 A2","final A2 evaluation remains incomplete","Random has the highest means at ±20 and ±30"]:assert phrase not in m,phrase
assert (O/"evidence/expert_figure_source.json").exists()
assert (O/"manuscript_en.pdf").read_bytes().startswith(b"%PDF")
C=(R/"copyright_plans/软著申报与材料生成计划书.md").read_text(encoding="utf-8-sig")
assert C.startswith("# 2026-09-17") and "23112" in C
result=dict(status="PASS",full_evaluation_stages=9,records=23400,valid=23112,figures=8,tables=10,
 a0_better_checkpoints=7,a2_better_checkpoints=2,
 manuscript_sha256=hashlib.sha256((O/"manuscript_en.md").read_bytes()).hexdigest(),
 pdf_sha256=hashlib.sha256((O/"manuscript_en.pdf").read_bytes()).hexdigest())
(O/"evidence/final_checks.json").write_text(json.dumps(result,indent=2),encoding="utf8")
print(json.dumps(result))


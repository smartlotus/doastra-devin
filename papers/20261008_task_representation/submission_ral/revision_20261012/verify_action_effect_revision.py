"""Verify only this editorial revision, reusing unchanged raw audit evidence."""
from pathlib import Path
import hashlib,json,re
from datetime import datetime,timezone
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')

def main():
    old=read(ROOT/'reports/action_effect_20261013/paper_before/BUILD_RECEIPT.json')
    pdf=HERE/'manuscript.pdf';reader=PdfReader(pdf);assert len(reader.pages)==8
    assert all(abs(float(p.mediabox.width)-612)<1 and abs(float(p.mediabox.height)-792)<1 for p in reader.pages)
    text='\n'.join(p.extract_text() for p in reader.pages)
    for s in ('0.082135','0.065641','0.020061','0.030675','0.002295','7,193','1,650'):assert s in text,s
    for s in ('0.227385','0.216585','0.006960','0.071314','23/23','20/23'):assert s in text,s
    assert 'strengthen the coverage limitation' not in text
    assert '??' not in text
    log=(HERE/'manuscript.log').read_text(encoding='utf-8',errors='replace')
    assert not re.search(r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error',log,re.I)
    # Scientific inputs/tables/figures were not edited by this revision.
    unchanged=[n for n in old['artifact_hashes'] if n.startswith(('figure_','table_')) or n in ('audited_episodes.csv','ieeeconf.cls')]
    for n in unchanged:assert sha(HERE/n)==old['artifact_hashes'][n],n
    audits=('EVIDENCE_AUDIT.json','CORRECTION_AUDIT.json','SAMPLER_AUDIT.json','ROBOT_PRIOR_AUDIT.json','REVIEW_PACKAGE_AUDIT.json')
    previous_visual=read(ROOT/'reports/action_effect_20261013/paper_before/VISUAL_REVIEW.json')
    for n in audits[:-1]:assert sha(HERE/n)==previous_visual['numerical_audits'][n],n
    assert read(HERE/'REVIEW_PACKAGE_AUDIT.json')['action_effect_prediction_reproduction']
    # Human visual review must already bind these exact PDF and render bytes.
    visual=read(HERE/'VISUAL_REVIEW.json')
    assert visual['pdf_sha256']==sha(pdf) and visual['status']=='PASS'
    for path,h in visual['rendered_pages'].items():assert sha(HERE/path)==h,path
    assert visual['paired_effect_raw_audit_sha256']==sha(ROOT/'reports/paired_effect_20261013/RAW_AUDIT.json')
    for n in audits:assert visual['numerical_audits'][n]==sha(HERE/n),n
    assert read(HERE/'REVIEW_PACKAGE_AUDIT.json')['paired_effect_validation_contexts']==6
    assert read(HERE/'REVIEW_PACKAGE_AUDIT.json')['paired_effect_archived_script_executed']
    out=dict(old,pages=8,visual_review_complete=True,visual_review_sha256=sha(HERE/'VISUAL_REVIEW.json'),
             artifact_hashes={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.tex','.cls','.pdf','.png','.csv')},
             remaining='Contribution review;paired-effect version closed;human fields deferred',
             scientific_submission_ready=False,
             verification_command='python verify_action_effect_revision.py',
             reused_unchanged_raw_audits=True)
    write(HERE/'BUILD_RECEIPT.json',out)
    print('Eight-page revision checked;PDF SHA256',sha(pdf))

if __name__=='__main__':main()

"""Verify final prepared paper and actual archived numerical/source artifacts."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,re,subprocess,sys,tempfile,zipfile
import fitz
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PRIOR=ROOT/'papers/20261008_task_representation/submission_ral/revision_20261012'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,label):
    if not x:raise ValueError(label)

def main():
    control=read(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json')
    package=read(HERE/'REVIEW_PACKAGE_AUDIT.json');build=read(HERE/'BUILD_RECEIPT.json');visual=read(HERE/'VISUAL_REVIEW.json')
    require(control['status']=='PASS' and control['episodes']==200,'complete200 raw audit')
    require(package['status']=='PASS' and package['outcomes']==1300 and package['contrasts']==15 and package['cost_records']==11,'review package membership')
    require(package['source_control_audit_sha256']==sha(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json'),'package raw audit binding')
    require(package['archive_sha256']==sha(HERE/'anonymous_review_data.zip'),'package archive binding')
    require(build['pdf_sha256']==sha(HERE/'manuscript.pdf') and build['stage_one_source_sha256']==sha(HERE/'manuscript.tex'),'build PDF/source binding')
    require(build['encoder_audit_sha256']==package['source_control_audit_sha256'] and build['numerical_package_audit_sha256']==sha(HERE/'REVIEW_PACKAGE_AUDIT.json'),'build evidence binding')
    require(visual['status']=='PASS' and visual['pdf_sha256']==sha(HERE/'manuscript.pdf') and visual['pages_inspected']==list(range(1,9)),'actual eight-page visual inspection')
    for p,h in visual['rendered_pages'].items():require(sha(HERE/p)==h,'render identity:'+p)
    with fitz.open(HERE/'manuscript.pdf') as doc:
        require(len(doc)==8 and all(abs(p.rect.width-612)<1 and abs(p.rect.height-792)<1 for p in doc),'eight US Letter pages')
        fonts={f[0]:f for p in doc for f in p.get_fonts(full=True)}
        require(all(doc.extract_font(k)[3] and v[2]!='Type3' for k,v in fonts.items()),'embedded non-Type3 fonts')
        text='\n'.join(p.get_text() for p in doc)
        require(not any(s in text.lower() for s in ('28389','smartlotus','institution.edu','??','c:\\users')),'PDF identity/placeholder')
    source=(HERE/'manuscript.tex').read_text(encoding='utf-8')
    citation_order=list(dict.fromkeys(k.strip() for g in re.findall(r'\\cite\{([^}]+)\}',source) for k in g.split(',')))
    reference_order=re.findall(r'\\bibitem\{([^}]+)\}',source)
    require(citation_order==reference_order and len(reference_order)==14,'14 references in first-citation order')
    for entry in re.findall(r'\\bibitem\{[^}]+\}.*?(?=\\bibitem|\\end\{thebibliography\})',source,re.S):
        require(entry.count('``')==1 and entry.count("''")==1,'balanced bibliography title quotation')
    require('10.1177/02783649241273668' in source and 'real-world Push-T experiments' in source,'checked journal-version precedent and setting')
    require(r'\author{\vspace{1.2em}}' in source,'anonymous byline')
    require(source.count(r'\begin{abstract}')==1 and source.count(r'\end{abstract}')==1,'single abstract')
    require(all(s in text for s in ('1,300','42001','3.4794','1.1858','TABLE VI')),'required evidence in PDF')
    require('original FTE--ImageNet/R3M comparisons' in source and 'same-graph intervention separately tests' in source,'distinct attribution scopes')
    require('no cost value is imputed from FTE' in source and 'not independent confirmation' in source,'control timing/confirmation limits')
    require(not re.search(r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error',(HERE/'manuscript.log').read_text(errors='replace'),re.I),'TeX layout/reference warnings')
    table=(HERE/'table_encoder_control.tex').read_text()
    original=read(PRIOR/'EVIDENCE_AUDIT.json')
    for seed in (6101,6102):
        n=control['summary'][f'untrained_{seed}']['successes'];v=control['trained_minus_untrained'][str(seed)];ci=v['paired_bootstrap_95_pp']
        expected=f"{seed} & {original['models'][f'fte_{seed}']['successes']}/100 & {n}/100 & {v['difference_pp']:+.0f} & [{ci[0]:.0f},{ci[1]:.0f}] & {v['holm_two_encoder_control_p']:.3g}"
        require(expected in table,'controlled table numeric agreement')
    for p in PRIOR.glob('table_*.tex'):require(sha(HERE/p.name)==sha(p),'unchanged original table:'+p.name)
    manifest=read(HERE/'review_data/MANIFEST.json')['files']
    with tempfile.TemporaryDirectory(prefix='final_review_',dir=HERE) as tmp:
        with zipfile.ZipFile(HERE/'anonymous_review_data.zip') as z:
            require(set(z.namelist())=={'review_data/'+n for n in manifest}|{'review_data/MANIFEST.json'},'data archive exact membership')
            for name,h in manifest.items():
                raw=z.read('review_data/'+name)
                require(hashlib.sha256(raw).hexdigest()==h and raw==(HERE/'review_data'/name).read_bytes(),'data archive hash:'+name)
                if not name.startswith('reproduced_'):Path(tmp,name).write_bytes(raw)
        for script in ('statistics','development','fresh','shared_cut'):
            subprocess.run([sys.executable,'-B',f'reproduce_{script}.py'],cwd=tmp,capture_output=True,check=True,timeout=120)
            require(read(Path(tmp)/f'reproduced_{script}.json')==read(HERE/'review_data'/f'reproduced_{script}.json'),'actual archived script:'+script)
    source_files=['manuscript.tex','ieeeconf.cls','SOURCE_README.md']
    source_files += sorted(p.name for p in HERE.glob('table_*.tex'))
    source_files += sorted(p.name for p in HERE.glob('figure_*') if p.suffix in ('.pdf','.png'))
    with zipfile.ZipFile(HERE/'source_bundle.zip') as z:
        require(set(z.namelist())==set(source_files),'source bundle exact membership')
        for name in source_files:require(z.read(name)==(HERE/name).read_bytes(),'source bundle bytes:'+name)
    for name in ('README.md','SCIENTIFIC_ASSESSMENT.md','SUBMISSION_GUIDE.md','COVER_LETTER_DRAFT.md'):
        require((HERE/name).is_file() and (HERE/name).stat().st_size>200,'handoff document:'+name)
    receipt={'status':'PASS_PREPARED_STAGE_ONE_PACKAGE','verified_utc':datetime.now(timezone.utc).isoformat(),
        'pages':8,'outcomes':1300,'models':13,'contrasts':15,'measured_cost_records':11,
        'bibliography_references':14,'first_citation_order_checked':True,'bibliography_title_quotes_checked':True,
        'fonts_embedded':True,'no_type3_fonts':True,'all_four_actual_archived_scripts_executed':True,
        'all_tables_source_checked':True,'all_eight_pages_visually_inspected':True,
        'stage_one_submission_preparation_ready':True,'human_factual_fields_complete':False,
        'independent_peer_review_claimed':False,'journal_acceptance_claimed':False,'actual_submission_performed':False,
        'scientific_scope':'bounded single-task empirical capability-cost and fixed same-graph complete-visual-weight comparison',
        'artifact_sha256':{n:sha(HERE/n) for n in ('manuscript.pdf','manuscript.tex','anonymous_review_data.zip','source_bundle.zip','REVIEW_PACKAGE_AUDIT.json','VISUAL_REVIEW.json','SCIENTIFIC_ASSESSMENT.md','SUBMISSION_GUIDE.md','COVER_LETTER_DRAFT.md')}}
    (HERE/'FINAL_VERIFICATION.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('Final prepared stage-one package PASS:8 pages,1300 outcomes,15 contrasts,11 measured timings;human fields deferred.')
    return receipt

if __name__=='__main__':main()

"""Create a separate stage-one manuscript from complete audited study evidence.

No experimental source/state is edited. The original expanded draft is kept.
Run only after audit_completed.py and export_stage_one_data.py have passed.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
OUT=ROOT/'papers/20261013_stage_one_encoder_study'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('manuscript anchor changed:'+old[:70])
    return text.replace(old,new,1)
def section_replace(text,start,end,body):
    if text.count(start)!=1 or text.count(end)!=1:raise ValueError('section boundaries changed')
    i=text.index(start);j=text.index(end,i)
    return text[:i]+body+'\n\n'+text[j:]

def build(engine):
    control=read(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json')
    package=read(OUT/'REVIEW_PACKAGE_AUDIT.json')
    if control['status']!='PASS' or control['episodes']!=200 or package['status']!='PASS':raise ValueError('complete raw and reviewer-package audits required')
    if package['source_control_audit_sha256']!=sha(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json') or package['archive_sha256']!=sha(OUT/'anonymous_review_data.zip'):
        raise ValueError('stage-one package evidence drift')
    original=read(HERE/'EVIDENCE_AUDIT.json')
    successes=[control['summary'][f'untrained_{s}']['successes'] for s in (6101,6102)]
    effects=[control['trained_minus_untrained'][str(s)] for s in (6101,6102)]
    supported=control['reading']=='trained_weights_supported_at_fixed_comparator'
    if control['reading'] not in ('trained_weights_supported_at_fixed_comparator','trained_weight_attribution_unresolved_or_weakened'):raise ValueError('unknown registered reading')
    text=(HERE/'manuscript.tex').read_text(encoding='utf-8')
    text=replace_once(text,
        "Human-author verification and the final factual declarations remain required before submission.",
        "ChatGPT additionally provided archived citation and pre-submission scientific reviews that informed related-work and scope corrections. Human-author verification and the final factual declarations remain required before submission.")
    text=replace_once(text,
        "their readouts and preprocessing differ.",
        "their readouts, preprocessing and aspects of head optimization differ. Matching additional demonstrations does not match total inherited information or training cost.")
    text=replace_once(text,
        "FTE instead retains the conditioning pathway of an already task-trained policy.",
        "The expanded Diffusion Policy journal article also evaluates frozen ImageNet and R3M encoders in real-world Push-T experiments (Sec. 6.1.2, Table 6)~\\cite{diffusionijrr}. Those generative-policy ablations provide relevant precedent; their scores are not directly comparable to this custom SO100 task. FTE instead retains the conditioning pathway of an already task-trained policy.")
    text=replace_once(text,
        "Eight original policy instances, three later retained-pool instances, and four original paired contrasts. Reset uncertainty is conditional on these endpoints; no seed-pooled population interval is claimed.",
        "Capability of eight original and three later sampler/robot-prior instances, plus four original FTE--BC contrasts. The two additional untrained controls are reported separately in Table~\\ref{tab:encoder}. Reset uncertainty conditions on fixed endpoints.")
    text=replace_once(text,r'\bibitem{robotdift}',
        r"""\bibitem{diffusionijrr} C. Chi \emph{et al.}, ``Diffusion policy: Visuomotor policy learning via action diffusion,'' \emph{Int. J. Robot. Res.}, vol. 44, no. 10--11, pp. 1684--1704, 2025, doi: 10.1177/02783649241273668."""+'\n'+r'\bibitem{robotdift}')
    text=replace_once(text,
        "Robot-DIFT distills a diffusion-derived perception teacher into a deterministic backbone and exposes spatial--semantic features to the control policy~\\cite{robotdift}. Its feature distillation and readout interventions differ from directly retaining an existing policy's conditioning encoder. This related work motivates measuring perception and readout jointly; it also prevents treating diffusion-derived compact perception as a novel concept in our study.",
        "Robot-DIFT trains a deterministic visual student by manifold distillation from a frozen image-diffusion teacher and exposes multi-scale spatial--semantic features through S2-FPN~\\cite{robotdift}. This differs from directly retaining an existing task-trained policy's conditioning encoder. Its backbone/readout controls motivate evaluating representation interfaces jointly; single-pass inference does not by itself establish parameter compression.")
    text=replace_once(text,
        "DDIM offers alternative, shorter sampling trajectories for diffusion models~\\cite{ddim}. Consistency Policy uses teacher-guided consistency training to generate action sequences with fewer inference evaluations~\\cite{consistency}. One-Step Diffusion Policy aligns a compact generator with a pretrained policy distribution~\\cite{onedp}. These methods retain a generative training objective, whereas FTE fits recorded executed commands with deterministic regression. Their reported scores and latencies arise from different tasks and implementations and are not numerical baselines for this simulator.",
        "DDIM changes diffusion sampling without requiring a separately distilled student~\\cite{ddim}. Consistency Policy uses teacher-guided consistency distillation to reduce action-generation evaluations~\\cite{consistency}. One-Step Diffusion Policy aligns a one-step action generator with a pretrained policy distribution and includes stochastic and deterministic variants~\\cite{onedp}. FTE instead trains its deterministic head by supervised regression on recorded executed commands; output determinism alone does not distinguish these objectives. Their reported scores and latencies arise from different tasks and implementations and are not numerical baselines for this simulator.")
    text=replace_once(text,
        "Freeze, Share, Shrink routes adaptation through conditioning while retaining a pretrained action prior; it also studies smaller action backbones~\\cite{freeze}.",
        "Freeze, Share, Shrink pretrains an action backbone on observation-free kinematic trajectories, freezes it during downstream adaptation, and trains the conditioning pathway; it also studies smaller diffusion action backbones~\\cite{freeze}.")
    text=replace_once(text,r'\title{Reusing Task-Trained Visual Representations for Compact\newline Visuomotor Policies: Capability, Cost, and Recovery Limits}',
        r'\title{Task-Trained Visual Encoders for Compact Visuomotor Control:\newline A Paired Capability--Cost Study}')
    interpretation=('support a contribution from inherited complete visual weights relative to this fixed same-graph comparator'
                    if supported else 'leave the contribution of inherited visual weights unresolved at this fixed same-graph comparator')
    abstract=r'''An existing task-trained diffusion policy may retain useful perception after its action denoiser is removed. We evaluate a frozen teacher encoder (FTE) with a deterministic six-action head in one custom SO100 planar pushing simulator. With 24 additional successful trajectories, two fixed heads achieve 50\% and 41\% success on 100 shared home states. ImageNet behavioral cloning trained on the same additional data achieves 10--19\% when frozen and 15--16\% when fine-tuned; later frozen-R3M heads achieve 3\% and 5\%. A later same-graph intervention reuses this previously inspected pool, keeping the conditioning graph, preprocessing, action labels and training schedules fixed. One fixed untrained visual initialization yields '''+f'{successes[0]}'+r'\% and '+f'{successes[1]}'+r'''\%; trained-minus-untrained differences are '''+f"{effects[0]['difference_pp']:.0f} and {effects[1]['difference_pp']:.0f}"+r''' percentage points (pointwise 95\% paired-bootstrap intervals '''+f"[{effects[0]['paired_bootstrap_95_pp'][0]:.0f},{effects[0]['paired_bootstrap_95_pp'][1]:.0f}] and [{effects[1]['paired_bootstrap_95_pp'][0]:.0f},{effects[1]['paired_bootstrap_95_pp'][1]:.0f}]"+r'''). These contrasts '''+interpretation+r''', without comparing pretraining sources or estimating encoder-initialization populations. FTE deploys 11.34 versus 266.55 million parameters. On one fixed observation window, synchronized warm-generation medians of 4.68--4.95\,ms versus DDIM25's 411.24\,ms accompany 24--33 points lower success. Correction improves label fitting without improving success counts; a later frozen residual edit rescues no baseline failure in 120 fresh-reset episodes. The result is a bounded capability--cost study, not a new distillation algorithm, cross-task generalization or physical control-loop acceleration.'''
    text=section_replace(text,r'\begin{abstract}',r'\end{abstract}',r'\begin{abstract}'+'\n'+abstract)
    intro_anchor='The study is useful as a reproducible deployment baseline when a task teacher already exists.'
    text=replace_once(text,intro_anchor,
        'A later, prospectively fixed same-graph control replaces only the complete visual encoder weights while sharing observation processors, joint conditioning, action labels and head-training schedules. Its two seed-matched paired contrasts test whether inherited visual weights add capability beyond this fixed untrained realization. This narrower intervention does not make FTE versus ImageNet or R3M a matched pretraining-source comparison.\n\n'+intro_anchor)
    text=replace_once(text,'All policies are measured on the same RTX 5060 Laptop GPU',
                     'All timed policies are measured on the same RTX 5060 Laptop GPU')
    text=replace_once(text,r'Table~\ref{tab:main} retains every model.',
                     r'Table~\ref{tab:main} summarizes the original, sampler and robot-prior policies; the same-graph control is reported separately in Table~\ref{tab:encoder}.')
    text=replace_once(text,'The revision independently reopens all 800 NPZ trajectory units',
                     'The primary evidence audit reopens all 800 NPZ trajectory units')
    item=r'\item A separately fixed frozen-R3M comparison tests whether a broader robot-oriented visual prior improves the original globally pooled BC recipe. Both fixed endpoints and all outcomes are retained.'
    text=replace_once(text,item,item+'\n'+r'\item A same-graph visual-weight control adds two paired contrasts, separating inherited complete visual weights from the conditioning architecture for one fixed untrained initialization.')
    methods=r'''\subsection{A same-graph untrained visual control}
The additional control reconstructs the teacher's complete RGB encoder, including its spatial-softmax projection, with one fixed initialization seed42001. All visual parameters remain frozen. GroupNorm, shared two-camera ResNet18, pooling,64-dimensional projection/ReLU, teacher observation processors and joint coordinates are unchanged. Conditioning remains266-dimensional: each of two frames concatenates five joints and two64-dimensional camera features. Both arms therefore retain inherited observation normalization; the comparator is not a system trained from scratch with no inherited resources.

Two new heads use optimizer seeds6101/6102 and the original FTE trainer: the same945/223 window/label split, training-only action normalization, independently reset head RNG, shuffled sampling,3,000 AdamW updates, batch64, learning rate$3\times10^{-4}$, zero weight decay, SmoothL1$\beta=0.02$ and gradient clipping10. Saved endpoint sampler order/cursor/RNG match the corresponding original FTE schedules. Initial head construction is deterministically reconstructed; historical step-zero weights were not archived. Eight genuine original conditioning windows reproduce exactly on the same CUDA path, and labels, window order and all joint coordinates are unchanged over the complete cache.

Both endpoints execute on the retained100 P1 physical states with the original H6/1,000-control task predicate:200 further episodes, no teacher action queries, no new resets or endpoint selection. The original trained-FTE records supply the references after physical pairing and source checks. This is a later retained-pool weight intervention, not independent confirmation. One untrained encoder realization and two heads do not estimate a population of initialization effects. The control is not timed; no cost value is imputed from FTE.'''
    text=replace_once(text,r'\section{Evaluation and Reproducibility}',methods+'\n\n'+r'\section{Evaluation and Reproducibility}')
    stats_anchor='Bootstrap intervals are pointwise, not simultaneous intervals.'
    text=replace_once(text,stats_anchor,stats_anchor+' The later trained-minus-untrained contrasts use the same reset-bootstrap/McNemar procedure and a separate two-test Holm family. Their prospectively fixed interpretation requires both pointwise lower bounds above zero; it neither asserts population-wide visual-weight superiority nor turns a null result into equivalence.')
    text=replace_once(text,
        'The four BC contrast tests additionally receive Holm correction.',
        'Separate Holm families cover four original BC, three later sampler, four later robot-prior and two later visual-weight contrasts; the two FTE--DDPM100 reference tests are unadjusted. No manuscript-wide simultaneous inference across all 15 contrasts is claimed.')
    rows=[]
    for s,k,v in zip((6101,6102),successes,effects):
        ci=v['paired_bootstrap_95_pp'];p=v['holm_two_encoder_control_p']
        rows.append(f"{s} & {original['models'][f'fte_{s}']['successes']}/100 & {k}/100 & {v['difference_pp']:+.0f} & [{ci[0]:.0f},{ci[1]:.0f}] & {p:.3g} \\\\")
    (OUT/'table_encoder_control.tex').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    outcome_text=('Both pointwise paired intervals exclude zero in favor of trained FTE. This supports the inherited complete visual weights over the fixed untrained realization under this graph and training schedule.'
                  if supported else 'The fixed requirement that both pointwise paired intervals lie above zero is not met. Visual-weight attribution remains unresolved or is weakened at this graph, initialization and budget, while the original complete-recipe contrasts retain their own estimands.')
    results=r'''\subsection{What survives a same-graph weight intervention}
The two untrained-encoder heads achieve '''+f'{successes[0]}/100 and {successes[1]}/100'+r''', compared with the retained trained-FTE heads'50/100 and41/100. Table~\ref{tab:encoder} reports both trained-minus-untrained effects, without pooling optimizer seeds. '''+outcome_text+r''' It does not identify a specific layer, isolate task-specific versus generic pretraining, or remove FTE--BC readout/normalization confounds.

\begin{table}[t]
\caption{Later trained FTE minus the fixed same-graph untrained encoder. CI: pointwise paired reset bootstrap in percentage points; separate two-test Holm family. No untrained-control latency was measured.}
\label{tab:encoder}\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrr}\toprule
Seed & Trained & Untrained & Diff. & CI & Holm $p$\\\midrule
\tablerows{table_encoder_control.tex}
\bottomrule\end{tabular}
\end{table}

The original and three later supplements together contain1,300 episodes across13 policy instances sharing100 physical resets. They are not1,300 independent initial states or13 pretraining replications. Every new physical fingerprint, first task attainment, served six-action lane and cumulative attempt ledger is checked against raw receipts. Interrupted attempts remain charged within the fixed allowance. Parameter counts remain11.34million for these same-graph compact policies; timing comparisons remain limited to the11 actually measured policy instances.'''
    text=replace_once(text,r'\subsection{What the failure trajectories establish}',results+'\n\n'+r'\subsection{What the failure trajectories establish}')
    representation=r'''\subsection{What the visual-weight control identifies}
The original FTE--BC contrasts compare complete recipes with matched additional demonstrations. The later control holds the complete conditioning graph and task-head training schedule fixed while changing the complete visual encoder weights. The resulting contrasts '''+interpretation+r'''. The intervention includes the encoder's learned spatial projection; it does not identify backbone convolutions alone. Sharing the teacher's observation normalizer also leaves inherited information in both arms. Neither this control nor the negative R3M GAP recipe establishes that task-specific pretraining generally beats generic visual pretraining under matched readouts. Encoder reuse and deterministic regression are established practices; the contribution is an empirical capability--cost comparison and its bounded attribution.'''
    text=section_replace(text,r'\subsection{Representation reuse is useful but not isolated}',r'\subsection{Recoverability does not diagnose action collapse}',representation)
    recovery=r'''\subsection{Local correction does not imply full-reset transfer}
Later recovery probes concern corrective-trained FTE heads, not the original P1 endpoints. DDPM100 recovers two outcome-selected cut600 states in268 and45 actions within their400-action windows; the students fail. This shows those states are recoverable, not that all109 P1 failures share one cause.

Retrieval-based visual imitation is established~\cite{vinn}. A frozen residual memory uses53 genuine recovery contexts and313 executed teacher labels, distinct from the52 proposed correction labels. Two later3,800-update heads are held fixed. Always-on correction recovers4/4 selected continuations but retains1/2 old completions; soft protection gives2/4 and2/2; hard nearest-support arbitration gives4/4 and2/2. Teacher-support and successful-learner-support hard variants have identical outcomes. These36 developmental continuations are correlated selected cases, not a population recovery rate.

A prospectively fixed fresh-reset comparison then evaluates base/soft-self/hard-self on20 resets per head,120 episodes. Success counts are14/13/14 and11/11/10. Neither edit rescues a base failure; hard correction is inactive in12/15 base failures. Equal counts and a degenerate empirical interval do not prove equivalence. At one later common cut, complete simulator state, input and first prediction are shared: base finishes in3 controls, while one corrected chunk and persistent correction both fail180. After the common3 controls, yaw is4.590degrees for base versus7.145degrees after correction. This isolates local first-command harm, not a population effect or encoder diagnosis.

These adverse results constrain recovery claims. They do not refute corrective imitation generally or establish multimodal action collapse. SmoothL1 does not universally target a conditional mean, and an averaged absolute target need not be zero displacement. Broader mechanism and method development remain separate research questions; no new recovery algorithm is claimed here.'''
    text=section_replace(text,r'\subsection{Recoverability does not diagnose action collapse}',r'\subsection{Remaining scope and publication evidence}',recovery)
    old_limit='The R3M supplement adds a robot-oriented prior but keeps a globally pooled readout; a matched spatial-readout intervention remains necessary for representation attribution.'
    text=replace_once(text,old_limit,'The R3M supplement uses a globally pooled readout. The new same-graph trained-versus-untrained comparison addresses complete inherited visual weights within one graph, but does not compare task-specific and generic pretraining under a shared spatial readout.')
    conclusion_anchor='Corrective fitting improved without a task-success-count advantage at its fixed budget.'
    text=replace_once(text,conclusion_anchor,'The later same-graph contrasts '+interpretation+'. '+conclusion_anchor)
    disclosure=r'''\section*{Reproducibility and Disclosure}
The anonymous numerical archive supplies1,300 primary/supplement outcomes,15 paired contrasts with separate Holm families,11 raw timing records and52-label correction predictions. Four standalone scripts actually run from the extracted archive without cached outputs. Separate36 known-state continuations,120 prospective residual-edit outcomes and three common-cut branches retain their own denominators and supplied source arrays. All endpoints and raw trajectory receipts are locally checksum-bound. This supports numerical reproduction, not a complete training/simulator rerun or independent scientific replication. Every serving pixel and the teacher's historical pretraining data/cost are not available. The experiment has no human teleoperation or physical-robot intervention. Author identities, funding, conflicts and release permissions remain factual author responsibilities and are not fabricated.'''
    text=section_replace(text,r'\section*{Reproducibility and Disclosure}',r'\section*{Acknowledgment and AI Disclosure}',disclosure)
    text=replace_once(text,
        r"``Consistency Policy: Accelerated visuomotor policies via consistency distillation,'' in \emph{Robotics: Science and Systems}, 2024.",
        r"``Consistency Policy: Accelerated visuomotor policies via consistency distillation,'' in \emph{Robotics: Science and Systems}, 2024, doi: 10.15607/RSS.2024.XX.071.")
    # Preserve numeric identifiers and thousands separators, while separating
    # prose words from the numeric values introduced by generated sections.
    words=('seed','seeds','batch','same','two','across','sharing','not','or','remain',
           'cut','in','and','their','all','uses','the','later','recovers','retains',
           'gives','These','on','head','finishes','fail','common','yaw','versus',
           'supplies','outcomes','families','records','Separate','continuations',
           'remains','retained','clipping','Seed','at','are','contain','is')
    text=re.sub(r'\b('+'|'.join(words)+r')(?=\d)',r'\1 ',text)
    text=re.sub(r'(?<=\d)(?=million\b|degrees\b)', ' ',text)
    text=re.sub(r'(?<!\\),(?=[A-Za-z])', ', ',text)
    text=re.sub(r'(?<=[A-Za-z]),(?=\d)', ', ',text)
    text=re.sub(r'\bFTE(?=610[12])', 'FTE ',text)
    text=text.replace("heads'50/100", "heads' 50/100")
    text=text.replace('predicate:200','predicate: 200')
    text=text.replace('learning rate$','learning rate $').replace('SmoothL1$','SmoothL1 $')
    text=text.replace('Our comparison measures complete recipes with different spatial readouts and normalizations, not the isolated effect of pretraining weights.',
                      'The original FTE--ImageNet/R3M comparisons measure complete recipes with different spatial readouts and normalizations. The later same-graph intervention separately tests complete inherited visual weights against one fixed untrained realization.')
    text=text.replace('The experiment has no human teleoperation or physical-robot intervention.',
                      'All additional demonstrations and evaluations reported here were simulated; no human teleoperation or physical-robot intervention was performed in these experiments.')
    text=text.replace("Every serving pixel and the teacher's historical pretraining data/cost are not available.",
                      "Not all serving images were archived; the teacher's full historical pretraining data and cost remain unavailable.")
    # IEEE numeric references follow first citation, while each entry's content is retained.
    body, bibliography = text.split(r'\begin{thebibliography}{99}', 1)
    entries, ending = bibliography.split(r'\end{thebibliography}', 1)
    matches = list(re.finditer(r'\\bibitem\{([^}]+)\}.*?(?=\\bibitem|\Z)', entries, re.S))
    by_key = {m.group(1): m.group(0).strip() for m in matches}
    order = list(dict.fromkeys(key.strip() for group in re.findall(r'\\cite\{([^}]+)\}', body) for key in group.split(',')))
    if len(by_key) != len(matches) or set(order) != set(by_key): raise ValueError('bibliography membership/duplicate mismatch')
    text = body + r'\begin{thebibliography}{99}' + '\n' + '\n'.join(by_key[key] for key in order) + '\n' + r'\end{thebibliography}' + ending
    OUT.mkdir(exist_ok=True)
    for p in HERE.iterdir():
        if p.name.startswith(('figure_','table_')) and p.suffix in ('.pdf','.png','.tex') or p.name=='ieeeconf.cls':shutil.copy2(p,OUT/p.name)
    (OUT/'manuscript.tex').write_text(text,encoding='utf-8')
    command=[str(Path(engine).resolve()),'--keep-logs','--keep-intermediates','manuscript.tex']
    env=dict(os.environ,TECTONIC_CACHE_DIR=str(ROOT/'tmp/paper_toolchain/cache'))
    result=subprocess.run(command,cwd=OUT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (OUT/'build_console.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('stage-one TeX compilation failed; see build_console.log')
    pdf=PdfReader(OUT/'manuscript.pdf');flat='\n'.join(p.extract_text() for p in pdf.pages)
    if not 1<=len(pdf.pages)<=8 or not all(abs(float(p.mediabox.width)-612)<1 and abs(float(p.mediabox.height)-792)<1 for p in pdf.pages):raise ValueError('page ceiling/US Letter')
    if any(s in flat for s in ('??','[Author','institution.edu')):raise ValueError('unresolved reference/author placeholder')
    if not all(s in flat for s in ('1,300','42001','3.4794','1.1858','same-graph','266')):raise ValueError('required study content missing')
    logs=(OUT/'manuscript.log').read_text(encoding='utf-8',errors='replace')
    if re.search(r'Overfull \\[hv]box|undefined|Missing character|LaTeX Error',logs,re.I):raise ValueError('layout/reference error')
    for old_tex in HERE.glob('table_*.tex'):
        if sha(OUT/old_tex.name)!=sha(old_tex):raise ValueError('unchanged original table differs')
    receipt={'status':'COMPILED_MECHANICAL_CHECKS_PASS','pages':len(pdf.pages),'pdf_sha256':sha(OUT/'manuscript.pdf'),
        'source_manuscript_sha256':sha(HERE/'manuscript.tex'),'stage_one_source_sha256':sha(OUT/'manuscript.tex'),
        'encoder_audit_sha256':sha(ROOT/'reports/paper_encoder_control_20261013/RAW_AUDIT.json'),
        'numerical_package_audit_sha256':sha(OUT/'REVIEW_PACKAGE_AUDIT.json'),'engine_sha256':sha(engine),
        'visual_review_complete':False,'scientific_submission_ready':False,
        'remaining':'Inspect exact rendered PDF, check all generated claims/tables, assess stage-one contribution and prepare source/cover-letter/submission handoff; human fields deferred.'}
    (OUT/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('Separate stage-one manuscript compiled:',len(pdf.pages),'pages; visual/scientific closeout remains.')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tectonic',required=True);build(p.parse_args().tectonic)

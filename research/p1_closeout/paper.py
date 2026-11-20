"""Evidence-driven English manuscript, tables and four main figures."""
from pathlib import Path
import csv
import json
from .contract import ROOT, PAPER, read

HISTORICAL = [
    {'experiment': 'FTE development seed6101', 'successes': 11, 'count': 20},
    {'experiment': 'FTE development seed6102', 'successes': 11, 'count': 20},
    {'experiment': 'Historical BC seed5101', 'successes': 4, 'count': 20},
    {'experiment': 'Historical BC seed5102', 'successes': 6, 'count': 20},
    {'experiment': 'FTE original in correction comparison', 'successes': 12, 'count': 20},
    {'experiment': 'Teacher-only continuation', 'successes': 10, 'count': 20},
    {'experiment': 'Student-state correction', 'successes': 10, 'count': 20},
    {'experiment': 'FTE new-state recovery screen', 'successes': 20, 'count': 40},
    {'experiment': 'Repeated deterministic student call', 'successes': 20, 'count': 40},
    {'experiment': 'Short teacher assistance', 'successes': 20, 'count': 40}]


def build(cfg, run=None, *, output=PAPER):
    from research.skill_recovery import common
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    run = Path(run) if run else None
    analysis = read(run / 'ANALYSIS.json') if run and (run / 'ANALYSIS.json').exists() else None
    costs = {p.parent.name: read(p) for p in (run / 'cost').glob('*/RESULT.json')} if run else {}
    if analysis and len(costs) != 8: raise ValueError('final paper requires all eight cost records')
    with (output / 'historical_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['experiment', 'successes', 'count'])
        writer.writeheader(); writer.writerows(HISTORICAL)
    table = '| Policy / training seed | Successes / states | Success rate (95% Wilson interval) | Total parameters | Warm p50 / p95 (ms) |\n|---|---:|---:|---:|---:|\n'
    if analysis:
        records = []
        for name, summary in analysis['summary'].items():
            c = costs[name]; lo, hi = summary['wilson_95']
            table += f"| {name} | {summary['successes']}/{summary['count']} | {100*summary['success_rate']:.1f}% ({100*lo:.1f}–{100*hi:.1f}%) | {c['parameters_total']:,} | {c['warm_ms_p50']:.2f} / {c['warm_ms_p95']:.2f} |\n"
            records.append(dict(model=name, **summary, **{k:c[k] for k in ('parameters_total','warm_ms_p50','warm_ms_p95')}))
        common.write_json(output / 'main_results.json', {'summary': records, 'paired': analysis['paired']})
        with (output / 'paired_results.csv').open('w', newline='', encoding='utf-8') as f:
            fields = ['contrast', 'pairs', 'candidate_only_wins', 'reference_only_wins', 'difference_pp', 'exact_two_sided_mcnemar_p']
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for key, v in analysis['paired'].items(): w.writerow({'contrast':key, **{k:v[k] for k in fields[1:]}})
        contrasts = '\n'.join(f"- {k}: {v['difference_pp']:+.1f} percentage points, {v['candidate_only_wins']} wins and {v['reference_only_wins']} losses; paired bootstrap 95% interval {v['paired_bootstrap_95_percent_interval_pp'][0]:.1f} to {v['paired_bootstrap_95_percent_interval_pp'][1]:.1f} pp." for k,v in analysis['paired'].items())
        gain = all(v['difference_pp'] > 0 for k,v in analysis['paired'].items() if 'imagenet_' in k)
        conclusion = ('The fixed FTE recipes achieved higher observed success than both same-data BC recipes at both training seeds. Intervals and the small number of trained models limit the strength of this comparison.' if gain else
            'A consistent advantage over both reasonable same-data BC recipes was not established. The results therefore support a bounded technical report on capability and cost, rather than a general method-superiority claim.')
        hold = analysis['summary']['hold']
        hold_text = f"The fixed-target hold policy succeeded on {hold['successes']}/{hold['count']} final states. All outcomes are retained; FTE–hold paired differences are reported below."
        raw=[];examples=[]
        for name,values in analysis['rows'].items():
            raw.extend({**r,'model':name} for r in values)
            for outcome in (True,False):
                chosen=next((r for r in sorted(values,key=lambda r:r['reset_seed']) if r['success']==outcome),None)
                if chosen:
                    import hashlib
                    key=f'{name}|home|{chosen["reset_seed"]}'
                    stem=hashlib.sha256(key.encode()).hexdigest()
                    examples.append({'model':name,'row':chosen,'selection':'lowest fixed reset seed with this outcome',
                        'trace':str(run/'evaluation'/name/'units/evaluation'/f'{stem}.npz')})
        with (output/'episodes.csv').open('w',newline='',encoding='utf-8') as f:
            fields=list(raw[0]);writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(raw)
        common.write_json(output/'behavior_examples.json',{'selection_rule':'lowest reset seed for each outcome per model; all attempts in episodes.csv','examples':examples})
        diagnostic=read(run/'diagnostic/hold/RESULT.json')['summary']
        hold_text+=f" On the historical diagnostic states, hold succeeded on {diagnostic['successes']}/{diagnostic['count']}; the paired comparison with the preserved historical FTE is {analysis['hold_diagnostic_vs_historical_fte']['difference_pp']:+.1f} pp."
        training_records={p.parent.name:read(p) for p in (run/'training').glob('*/RESULT.json')}
        common.write_json(output/'training_costs.json',training_records)
    else:
        table += '| All eight final policy instances | Pending | Pending | Pending unified measurement | Pending |\n'
        contrasts = 'The fixed common-state evaluation has not been executed. No final comparison is available.'
        conclusion = 'Existing results establish useful home-task behavior under the retained recipe, but do not establish an advantage over matched competitive BC. The four fixed BC trainings and the final evaluation remain pending user dispatch.'
        hold_text = 'The 40-state diagnostic and 100-state final hold controls are prepared but have not been executed.'
    status = 'Complete fixed-cycle empirical manuscript' if analysis else 'Development manuscript: existing results complete; planned measurements explicitly pending'
    manuscript = f'''# Reusing Task-Trained Visual Representations for Compact Visuomotor Policies: Gains and Limitations

**Status:** {status}. Author names, affiliations, funding and declarations await the authors. This document does not claim submission readiness or algorithmic novelty.

## Abstract

Compressing a visuomotor policy requires balancing deployment cost against closed-loop capability. We study reuse of a task-trained diffusion teacher's frozen visual representation with a deterministic head that predicts six absolute planar control targets. Given an existing trained teacher, the head is trained using 24 additional successful teacher trajectories, with four trajectories reserved for diagnostic validation. Two retained training seeds achieved 11/20 successes on the same development states, compared with 4/20 and 6/20 for historical compact behavioral cloning policies. Student-state correction reduced label error without outperforming equal-budget continuation. On a separate 40-state home screen, the original student, repeated deterministic student calls and short teacher assistance each achieved 20/40 successes. {conclusion} These findings concern one simulated task and the tested recipes; task-teacher training knowledge is an inherited resource rather than a zero-cost prior.

## 1. Introduction

Large visuomotor policies can supply useful task representations while imposing deployment costs. A compact action head may reuse those representations without retaining the diffusion denoiser. The practical question is whether this combination offers useful closed-loop behavior compared with reasonable compact BC recipes trained on the same additional demonstrations. We also ask whether improved action fitting predicts task improvement, and what parameter, inference and online-teacher costs accompany each policy. We report recipe-level comparisons and bounded negative results. We do not claim a new diffusion-distribution distillation objective.

## 2. Related work

R3M studies transferable visual representations for manipulation [1]; frozen visual encoders with downstream policies are established practice. Diffusion Policy [2] motivates action-sequence generation. One-Step Diffusion Policy [3] explicitly studies one-step diffusion distillation, whereas our deterministic head regresses executed teacher trajectories. Freeze, Share, Shrink [4] examines compact action backbones; From Flow to One Step [5] addresses distribution preservation. Robot-DIFT [6] is relevant to contact-sensitive representations; its supplied abstract/version information supports only a high-level comparison. DAgger [7] addresses policy-induced distribution shift through structured data aggregation. Our small, phase-imbalanced correction test should not be generalized into a rejection of DAgger or teacher correction.

## 3. Task, data and policies

### 3.1 Task and success

The task is the existing SO100 planar PushT MuJoCo environment. Actions are absolute XY mocap targets in metres. Six targets execute before a fresh two-frame observation is used. Success is first simultaneous attainment of planar error ≤15 mm and yaw error ≤5°. Episodes last at most 1,000 steps. Valid evaluation resets start beyond both tolerances and without the specified end-effector contact. The historical contact field measures T_block–Fixed_Jaw contact after each environment step; absence of this record does not prove absence of manipulation or other robot contacts.

### 3.2 Demonstrations and inherited knowledge

The fixed split contains 24 training and four diagnostic validation teacher-success episodes. Labels are the six truly executed actions at anchors 0,6,12,… with a full six-step target remaining. Anchor zero repeats the first observation; the terminal pseudo action is excluded. Action statistics use training episodes only and are shared across recipes. Evaluation states are never used for training or checkpoint selection. The task-trained teacher and its original training data/cost are inherited resources. Their complete historical training provenance remains unverified and is reported as unknown, not zero.

### 3.3 FTE and competitive BC

FTE freezes the teacher conditioning encoder, removes the denoising U-Net from student residency, and uses the retained two-layer 256-wide LayerNorm/GELU MLP to predict six 2D actions. Both existing FTE seeds are reused without further tuning. ImageNet-Frozen BC and ImageNet-Finetuned BC share one ImageNet ResNet18, global-average-pooled features from two cameras and two frames, both joint states, and the same two-layer 256-wide MLP design. RGB inputs are resized to 224 pixels and normalized using ImageNet statistics. BN running statistics stay in evaluation mode in both BC arms; fine-tuning updates backbone parameters including BN affine parameters. Generic GAP and teacher conditioning readouts differ, so the comparison is not a teacher-weight-only causal intervention.

Both new recipes use seeds 6101 and 6102, 3,000 AdamW updates, effective batch 64 via eight microbatches of eight, float32, head learning rate 3e-4, fine-tuned-backbone learning rate 1e-5, zero weight decay, and normalized SmoothL1 beta 0.02. The fixed endpoint is selected regardless of validation or final-test score. No hyperparameter sweep is performed.

## 4. Experimental protocol

### 4.1 Existing development and negative comparisons

The historical FTE development scores are 11/20 for each retained seed. Historical BC scores are 4/20 and 6/20; these comparisons change multiple factors and provide context. The correction comparison yielded 10/20 for correction and 10/20 for teacher-only continuation, against 12/20 for the original FTE in that round. The 52 correction labels were phase-imbalanced; the label-coordinate MAE reduction from about 3.48 to 1.19 mm did not imply improved closed-loop success. In the 40-state recovery screen, all three policies achieved 20/40; teacher assistance used 91 queries and had one exclusive win and one exclusive loss against the repeated-call control. The latter repeats the same deterministic student at the same observation and is not an increased-feedback-frequency replanner. The unqualified reserved confirmation was correctly not run.

### 4.2 Hold and unified final evaluation

{hold_text} The hold controller captures the initial mocap XY target and repeats it throughout the episode. It does not send a zero vector. Object and end-effector displacements and first success steps are recorded. The final protocol fixes 100 new valid home initial states shared by eight policy instances: two FTE, two frozen BC, two fine-tuned BC, the DDPM-100 teacher and hold, for 800 episodes. Initial physics fingerprints are checked for every policy/reset pair. Technical interruption creates a missing unit to resume, never a policy failure. No result-dependent sample expansion is allowed.

### 4.3 Statistics and costs

We report each trained model separately, Wilson intervals over reset outcomes, paired win/loss counts, exact two-sided McNemar tests and fixed-seed paired bootstrap intervals. Reset intervals are conditional on two specific trained models per recipe and do not provide population inference over training seeds. Two seeds ×100 states are not 200 independent trained-model replicates. Cost measurements use the same hardware, float32, raw input shapes and synchronized raw-observation-to-physical-action-array scope. Model load, first call and warm p50/p95 are separate. Total parameters include visual encoders; original teacher training cost and historical assistance query cost are disclosed. These timings are not robot-loop control frequencies or full experiment wall time.

## 5. Results

### 5.1 Main fixed comparison

{table}

### 5.2 Paired outcomes

{contrasts}

### 5.3 Action fitting and intervention limits

The correction and recovery comparisons demonstrate limits of the tested local interventions. Label fitting improved without a net task gain, and the tested short assistance added teacher cost without net success improvement. Neither result establishes that all correction or assistance methods fail. Unrecorded specified contact and coarse trajectory stages are descriptive diagnostics, not causal mechanism evidence.

## 6. Discussion and limitations

{conclusion} The work is restricted to one custom simulation, successful teacher-generated demonstrations, two training seeds per recipe and a home-state test. It does not establish broad spatial generalization, real-robot transfer, a universal compression advantage or algorithmic novelty. Differences in encoders, pooling, normalization and head inputs preclude attribution to task-trained weights alone. Unknown original teacher-training cost limits whole-system efficiency conclusions. Small effect differences may remain unresolved at the fixed sample size. Hold successes, negative outcomes and interrupted units remain visible. Conditional long-term experiments are separate and cannot become prerequisites for completing this P1 report.

## 7. Conclusion

{conclusion} A complete fixed-cycle report is delivered regardless of the sign of the final comparison. Future work may compare a compact conditional generative head, test equal-magnitude perturbations with different directions and temporal structures, and examine a second contact task, but these are hypotheses rather than established findings.

## Data and reproducibility

The recipe, exact local input checksums, common reset-state records, full training-state checkpoints, per-unit trajectories and analysis code are retained locally. Public dataset/checkpoint release has not been authorized. Preparation is separated from launch. `scripts/run.ps1 fte-module research.p1_closeout.pipeline status` is read-only. Named BAT launch/pause/resume/monitor entries control the fixed run. Final artifacts are rebuilt from committed unit receipts; incomplete comparisons stop rather than fabricate rows. The accompanying evidence map lists original reports and pending stages.

## References

1. R3M: A Universal Visual Representation for Robot Manipulation. CoRL 2022. https://arxiv.org/abs/2203.12601
2. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. https://arxiv.org/abs/2303.04137
3. One-Step Diffusion Policy. https://arxiv.org/abs/2410.21257
4. Freeze, Share, Shrink. Supplied plan cites arXiv version 2511.12101v3. https://arxiv.org/abs/2511.12101
5. From Flow to One Step. https://arxiv.org/abs/2603.09415
6. Robot-DIFT. https://arxiv.org/abs/2602.11934
7. Ross et al. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. https://proceedings.mlr.press/v15/ross11a.html

Bibliographic details and full-text novelty comparisons require verification before submission; cited positioning is inherited from the supplied research plan.
'''
    (output / 'manuscript_en.md').write_text(manuscript, encoding='utf-8')
    (output / 'main_table.md').write_text(table, encoding='utf-8')
    (output/'figure_captions_en.md').write_text('''# Main figure captions

**Figure 1. Knowledge sources and execution.** The task-trained teacher provides frozen visual conditioning. The new MLP uses additional teacher trajectories and predicts six absolute XY controls. Teacher training is an inherited resource; the denoiser is excluded from student residency.

**Figure 2. Fixed common-state task outcomes.** Each bar represents one fixed trained model or control on the shared 100-state set. Whiskers are 95% Wilson intervals conditional on the evaluated models. Exact same-state paired comparisons appear in paired_results.csv. In the prelaunch draft, this figure is a pending-results template.

**Figure 3. Measured deployment cost and task capability.** The horizontal axis is synchronized warm p50 raw-observation-to-action-array time; the vertical axis is fixed-state success. Legend labels include the full encoder-inclusive parameter count. Hardware and precision are common. These values are not robot-loop rates. In the prelaunch draft, this figure is a pending-results template.

**Figure 4. Improved fitting without correction benefit.** Teacher-only continuation and student-state correction have coordinate MAE of 3.4794 and 1.1858 mm on the same 52 collected correction labels. Both equal-budget trained arms achieved 10/20 successes. The unchanged original FTE achieved 12/20 in the same round and is shown separately as a reference; its correction-label error is not inferred from the continuation arm. The labels were small and phase-imbalanced. This figure does not establish a causal relationship between action error and success, or general failure of correction methods.
''',encoding='utf-8')
    common.write_json(output / 'EVIDENCE_MAP.json', {'status':status,
        'historical_development': 'reports/fte_launch_audit_20261008/CYCLE_REPORT_20261008.md',
        'correction': 'reports/fte_plan_d_20261008/RESULT_REPORT.md',
        'recovery': 'reports/recovery_validation_20261008/RESULT_REPORT.md',
        'final': str(run / 'ANALYSIS.json') if analysis else 'NOT_EXECUTED',
        'contract_digest': cfg['digest']})
    figures(output, analysis, costs)
    common.write_json(output / 'BUILD.json', {'status':status, 'final_results_present':bool(analysis),
        'manuscript_sha256': common.sha256_file(output / 'manuscript_en.md'),
        'figures': [f'figure_{i}.png' for i in range(1,5)], 'contract_digest':cfg['digest']})
    return {'status':'COMPLETE' if analysis else 'DRAFT_PREPARED', 'output':str(output)}


def figures(output, analysis, costs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    for number in range(1,5):
        fig, ax = plt.subplots(figsize=(9,4.5), constrained_layout=True)
        if number == 1:
            ax.axis('off')
            labels = ['Existing task-trained\ndiffusion teacher', 'Frozen visual\nconditioning encoder', '24 new teacher\ntraining trajectories', 'Two-layer 256-wide\nsix-action MLP', 'Six absolute XY targets\nthen fresh observation']
            xy = [(0.05,.65),(.37,.65),(.05,.2),(.65,.65),(.65,.2)]
            for text,(x,y) in zip(labels,xy):
                ax.text(x,y,text,transform=ax.transAxes,bbox={'boxstyle':'round,pad=.6','fc':'#eef3f5','ec':'#435866'})
            for start,end in [((.25,.68),(.35,.68)),((.57,.68),(.63,.68)),((.3,.25),(.7,.59)),((.78,.57),(.78,.36))]:
                ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
            ax.set_title('Inherited task knowledge and newly trained control')
        elif number in (2,3) and not analysis:
            ax.axis('off'); ax.text(.5,.5,'Unified final evaluation and cost measurement pending user dispatch\nNo final results are plotted',ha='center',va='center',transform=ax.transAxes)
            ax.set_title('Prepared figure template — not experimental evidence')
        elif number == 2:
            names=list(analysis['summary']); vals=[analysis['summary'][n] for n in names]
            y=np.array([v['success_rate']*100 for v in vals]); ci=np.array([v['wilson_95'] for v in vals])*100
            ax.bar(range(len(names)),y,color=['#315a71' if n.startswith('fte') else '#a1adb5' for n in names])
            ax.errorbar(range(len(names)),y,yerr=np.maximum(0,np.stack([y-ci[:,0],ci[:,1]-y])),fmt='none',color='black',capsize=3)
            ax.set_xticks(range(len(names)),names,rotation=30,ha='right'); ax.set_ylim(0,100);ax.set_ylabel('Success (%)');ax.set_title('Fixed 100-state comparison; reset-conditional 95% Wilson intervals')
        elif number == 3:
            for name,v in analysis['summary'].items():
                if name=='hold': continue
                c=costs[name];ax.scatter(c['warm_ms_p50'],v['success_rate']*100,s=40+40*np.log10(max(1,c['parameters_total'])),label=f"{name} ({c['parameters_total']/1e6:.2f}M)")
            ax.set_xscale('log');ax.set_xlabel('Warm raw-observation-to-action p50 (ms)');ax.set_ylabel('Success (%)');ax.legend(fontsize=7);ax.set_title('Measured deployment cost and conditional task capability')
        else:
            # Historical values; final same-data experiment is not mixed into this contrast.
            ax.bar([0,1],[3.4794,1.1858],color=['#98a9b3','#315a71'])
            ax.set_xticks([0,1],['Teacher-only continuation','Student-state correction']);ax.set_ylabel('Correction-label coordinate MAE (mm)')
            other=ax.twinx();other.plot([0,1],[50,50],'o--',color='#9a5033');other.set_ylim(0,100);other.set_ylabel('Same-round closed-loop success (%)')
            ax.set_title('Historical equal-budget comparison: better label fit, tied success\nUnchanged original FTE reference: 12/20 (not an MAE bar)')
        fig.savefig(output / f'figure_{number}.png',dpi=180)
        fig.savefig(output / f'figure_{number}.pdf')
        plt.close(fig)

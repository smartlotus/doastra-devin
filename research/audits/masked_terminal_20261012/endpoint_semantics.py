"""Audit retained-control semantics beyond JSON update counters."""
from research.skill_recovery import common
from research.masked_terminal_v2 import config
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest

def audit():
    cfg=config.load(); cfg_run=config.RUN
    controls={}
    for model in ('control_6101','control_6102'):
        actual,_=load_checkpoint(cfg_run/'training'/model)
        retained,_=load_checkpoint(cfg['controls'][model]['run'])
        ah,rh=state_digest(actual['head']),state_digest(retained['head'])
        ao,ro=state_digest(actual['optimizer']),state_digest(retained['optimizer'])
        astep=int(next(iter(actual['optimizer']['state'].values()))['step'].item())
        rstep=int(next(iter(retained['optimizer']['state'].values()))['step'].item())
        controls[model]={'actual_head_sha256':ah,'retained_N18_head_sha256':rh,
            'head_equal':ah==rh,'actual_optimizer_sha256':ao,'retained_optimizer_sha256':ro,
            'actual_optimizer_step':astep,'retained_optimizer_step':rstep,'unplanned_extra_updates':astep-rstep}
    report={'status':'SCIENTIFIC_DESIGN_DEVIATION','run':str(cfg_run),'controls':controls,
        'finding':'both controls were trained for 200 additional updates rather than retained unchanged',
        'consequence':'N20 repair execution integrity PASS is insufficient to prove intended scientific comparison; its matrix is descriptive only. N21 compares fixed actual endpoints under a new execution schedule and cannot repair this learning comparison.'}
    out=common.ROOT/'reports/masked_terminal_20261011'
    common.write_json(out/'N20_ENDPOINT_SEMANTICS_AUDIT.json',report)
    (out/'N20_ENDPOINT_SEMANTICS_CORRECTION.md').write_text(
        '# N20 endpoint semantics correction\n\n'
        'Both actual controls differ from the retained N18 heads. Their AdamW step counters are 3400, compared with 3200 in the retained heads. The N20 repair loop trained each control for 200 further dense updates. This violates the plan requirement to retain full-window controls unchanged. The stored `updates: 200` field describes the extra loop, not a matched total optimizer history.\n\n'
        'The earlier raw audit PASS covers file hashes, masks, episode commits, provenance, and time caps. It does not establish plan conformance or a valid matched training comparison. All N20 outputs remain intact. The four observed outcomes are descriptive, and no conclusion about the intended terminal-supervision intervention is supported.\n\n'
        'N21 freezes the actual four endpoints. Its execution-schedule comparison can describe those checkpoints but cannot restore a missing matched learning comparison. H5 changes replan timing and removes lane five together, so even a rescue cannot isolate a causal effect of that lane.\n',encoding='utf-8')
    return report

if __name__=='__main__': print(audit()['status'])

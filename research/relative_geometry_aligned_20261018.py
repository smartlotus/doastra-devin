"""Single source-precision alignment after a pre-training numerical mismatch."""
from pathlib import Path
import copy
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research import relative_geometry_20261017 as g

PARENT=g.RUN
PLAN=ROOT/'plans/20261018_relative_geometry_aligned'
RUN=ROOT/'runs/relative_geometry_aligned_20261018'
ORIGINAL=g.assets.VerifiedServer


def prepare():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists() or (RUN/'BUDGET.json').exists():raise FileExistsError('Preserve the existing aligned lineage')
    old=g.read(g.PLAN/'CONTRACT.json');budget=g.read(PARENT/'BUDGET.json')
    if budget['status']!='INCOMPLETE' or budget['actual']['updates'] or g.common.owner_alive(PARENT):raise ValueError('Unexpected parent state')
    diagnostic=g.read(g.REPORT/'NUMERICAL_FLAG_DIAGNOSTIC.json')
    if diagnostic['rows'][1]['cudnn_allow_tf32'] is not True or diagnostic['rows'][1]['coordinate_maxabs']!=0 or diagnostic['rows'][1]['backbone_maxabs']!=0:
        raise ValueError('Exact source-precision diagnosis missing')
    c=copy.deepcopy(old);c.pop('contract_sha256')
    # Keep all original source bytes except the dispatcher, which now exposes
    # only this additional named public module. Parent archive is retained.
    sources=dict(c['source_manifest']);dispatch=str(ROOT/'scripts/run.ps1')
    g.verify_sources({p:h for p,h in sources.items() if p!=dispatch})
    sources[dispatch]=g.runtime.data.sha(ROOT/'scripts/run.ps1')
    for p in (Path(__file__),g.REPORT/'DIAGNOSTIC_SCOPE.json',g.REPORT/'NUMERICAL_FLAG_DIAGNOSTIC.json',PARENT/'BUDGET.json',PARENT/'INCOMPLETE.json'):
        sources[str(p)]=g.runtime.data.sha(p)
    c.update(schema='relative-geometry-source-precision-aligned-v1',source_manifest=sources,
             parent_contract_digest=old['contract_sha256'],parent_unknown_preserved=budget['pending'],
             convolution_precision='cudnn.allow_tf32=True, matching frozen historical cache path; matmul.allow_tf32=False unchanged',
             no_method_seed_data_root_tolerance_budget_time_change=True)
    c['counter_caps'].update(coordinate_prep_windows=3295,backbone_prep_windows=7)
    c['contract_sha256']=g.runtime.digest(c)
    PLAN.mkdir(parents=True,exist_ok=True);g.atomic(PLAN/'CONTRACT.json',c)
    state=copy.deepcopy(budget);state.update(contract_digest=c['contract_sha256'],pending=None,session_open=None,status='PREPARED',parent_unknown_preserved=budget['pending'])
    state['spent_s']['preparation']+=diagnostic['measured_activity_s']+time.monotonic()-start
    state['actual']['coordinate_prep_windows']+=4;state['actual']['backbone_prep_windows']+=2
    RUN.mkdir(exist_ok=True);g.atomic(RUN/'BUDGET.json',state)
    g.atomic(RUN/'LINEAGE_RECEIPT.json',dict(parent_run=str(PARENT),parent_contract_digest=old['contract_sha256'],diagnostic=diagnostic,
             original_unknown_retained=True,new_heads_start_from_zero=True,source_precision_matches_frozen_cache=True))
    print(json.dumps(dict(status='SOURCE_ALIGNED_PREPARED',contract_digest=c['contract_sha256'])))


class AlignedServer(ORIGINAL):
    def __init__(self,*args,**kwargs):
        import torch
        torch.backends.cudnn.allow_tf32=True
        super().__init__(*args,**kwargs)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','resume','status','monitor','pause'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    else:
        g.PLAN=PLAN;g.RUN=RUN
        if args.command in ('run','resume'):
            g.assets.VerifiedServer=AlignedServer;g.run(resume=args.command=='resume')
        elif args.command=='pause':g.atomic(RUN/'STOP',dict(source='explicit alignedG3operator pause',utc=g.common.now_utc()))
        else:g.runtime.RUN=RUN;g.runtime.status(watch=args.command=='monitor')

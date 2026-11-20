"""Freeze executed corrective H6 windows into the unchanged266-feature interface."""
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.student636_points_run import make_encoder,release_encoder,window
from research.rotation_reference.runner import arrays_digest
from research.p1_closeout.runtime import progress
from . import config,selection

def extract(c,ledger,gate,fragment_loader=None):
    if not gate['admitted']:raise ValueError('correction-root feasibility gate did not pass')
    complete=common.episode_unit(ledger.run,'feature_pool','correction')
    if complete:
        if complete[0]['contract_digest']!=c['digest']:raise ValueError('foreign feature pool')
        return complete[1]
    ledger.phase('features');stats=bridge.ActionStats(common.read_json(c['historical_training']['action_stats']))
    encoder=None;rows=[];values=[];groups=[]
    try:
        for key in gate['eligible']:
            fragment=fragment_loader(key) if fragment_loader else common.episode_unit(ledger.run,'corrective_fragments',key)
            if fragment is None:raise ValueError('qualified fragment is missing')
            meta,a=fragment
            if meta['contract_digest']!=c['digest'] or not meta['qualified']:raise ValueError('foreign/unqualified fragment')
            for offset,raw,physical in selection.h6_windows(a):
                ledger.boundary();name=key+'|'+str(offset)
                identity=dict(contract_digest=c['digest'],root_seed=meta['root_seed'],offset=offset,
                    input_sha256=arrays_digest(raw),action_sha256=arrays_digest(dict(action=physical)))
                if 'read_only_reference' in meta:identity['read_only_reference']=meta['read_only_reference']
                unit=common.episode_unit(ledger.run,'features',name)
                if unit is None:
                    if encoder is None:
                        ledger.reserve(backends=1,encoder_loads=1);encoder=make_encoder(ledger.run)
                    ledger.begin_forward('features',name,'conditioning_windows',identity)
                    z=np.asarray(encoder.conditioning(window(raw)),dtype=np.float32)
                    if z.shape!=(266,) or not np.isfinite(z).all():raise ValueError('finite266conditioning required')
                    common.episode_unit(ledger.run,'features',name,row=identity,arrays=dict(z=z,
                        labels=stats.normalize(physical).astype(np.float32),masks=np.ones((6,2),np.float32)))
                    ledger.finish_forward();unit=common.episode_unit(ledger.run,'features',name)
                row,value=unit
                if any(row.get(k)!=v for k,v in identity.items()) or not np.array_equal(value['labels'],stats.normalize(physical).astype(np.float32)):
                    raise ValueError('cached corrective feature/label changed')
                rows.append(row);values.append(value);groups.append(meta['root_seed'])
                progress(ledger.run,'corrective conditioning',contexts_done=len(rows),contexts_cap=c['phase_caps']['features']['conditioning_windows'])
        pool={n:np.stack([v[n] for v in values]) for n in ('z','labels','masks')};pool['groups']=np.asarray(groups,np.int64)
        if len(np.unique(pool['groups']))<6:raise ValueError('feature windows cannot substitute for six roots')
        common.episode_unit(ledger.run,'feature_pool','correction',row=dict(contract_digest=c['digest'],contexts=len(rows)),arrays=pool)
        return pool
    finally:release_encoder(encoder)

"""Fixed scientific004 paired estimand, including incomplete-design bounds."""
import math
import numpy as np

ENDPOINTS=('official_Base_common_stats','adapted_final250_common_stats')
CONDITIONS=('home','target_x_p030')
VALID=('VALID_SUCCESS','VALID_FAILURE')
STATES=(*VALID,'INVALID','UNKNOWN','NOT_RUN','RUNNING')


def summarize(rows,roots):
    if len(roots)!=6 or len(set(roots))!=6:raise ValueError('Six registered root clusters required')
    index={}
    for row in rows:
        key=(row['endpoint'],row['root'],row['condition'])
        if key in index or key[0] not in ENDPOINTS or key[1] not in roots or key[2] not in CONDITIONS:
            raise ValueError('Duplicate or unregistered scientific unit')
        if row['status'] not in STATES:raise ValueError('Unknown disposition')
        if row['status'] in VALID and (type(row.get('success')) is not bool
                or row['success']!=(row['status']=='VALID_SUCCESS')):
            raise ValueError('Success/status differs')
        index[key]=row
    for endpoint in ENDPOINTS:
        for root in roots:
            for condition in CONDITIONS:
                index.setdefault((endpoint,root,condition),dict(endpoint=endpoint,root=root,condition=condition,status='NOT_RUN'))
    summaries={};all_valid=all(r['status'] in VALID for r in index.values())
    for endpoint in ENDPOINTS:
        selected=[index[endpoint,root,c] for root in roots for c in CONDITIONS]
        valid=[r for r in selected if r['status'] in VALID];successes=sum(r['success'] for r in valid)
        proposals=[];refusals=[];latencies=[];distances=[];yaws=[]
        for row in selected:
            for proposal in row.get('proposals',[]):
                if type(proposal['legal']) is not bool:raise ValueError('Explicit envelope flag required')
                proposals.append(proposal)
                if not proposal['legal']:
                    refusals.append(dict(root=row['root'],condition=row['condition'],step=proposal['step'],
                      query_step=proposal['query_step'],lane=proposal['lane'],action=proposal['action'],
                      reason='ENVELOPE_REFUSAL'))
            latencies.extend(row.get('inference_ms',[]))
            if row['status'] in VALID and row.get('states'):
                last=row['states'][-1];distances.append(float(last['dxy']));yaws.append(float(last['yaw_error_deg']))
        if not all(math.isfinite(float(v)) for v in (*latencies,*distances,*yaws)):
            raise ValueError('Nonfinite recorded metric')
        compliance=sum(p['legal'] for p in proposals)/len(proposals) if proposals else None
        summaries[endpoint]=dict(registered=12,attempted=sum(r['status']!='NOT_RUN' for r in selected),
          dispositions={status:sum(r['status']==status for r in selected) for status in STATES},
          successes=successes,valid_n=len(valid),success_rate_valid=successes/len(valid) if valid else None,
          successes_over_registered=successes/12,
          registered_success_bounds=[successes/12,(successes+12-len(valid))/12],
          per_condition={c:dict(registered=6,valid_n=sum(r['status'] in VALID for r in selected if r['condition']==c),
            successes=sum(r.get('success',False) for r in selected if r['condition']==c and r['status'] in VALID)) for c in CONDITIONS},
          proposed_actions=len(proposals),envelope_compliance=compliance,
          envelope_compliance_scope='Observed proposals only; zero proposals UNDEFINED; not physical safety or World validity',
          first_envelope_refusal=refusals[0] if refusals else None,envelope_refusals=refusals,
          inference_ms=dict(n=len(latencies),p50=float(np.percentile(latencies,50)) if latencies else None,
             p95=float(np.percentile(latencies,95)) if latencies else None,scope='Observed queries; no extrapolated lifecycle budget'),
          final_distance_mean_valid=float(np.mean(distances)) if distances else None,
          final_yaw_mean_valid=float(np.mean(yaws)) if yaws else None,
          actual_controls=sum(r.get('controls_completed',0) for r in selected),
          actual_physics_completed=sum(r.get('physics_completed',0) for r in selected),
          actual_queries=sum(r.get('queries',0) for r in selected))
    lower=upper=0.;paired=0;discordant={c:dict(adapted_only=0,base_only=0,both=0,neither=0) for c in CONDITIONS}
    root_effects=[]
    for root in roots:
        effects=[]
        for condition in CONDITIONS:
            b,a=(index[e,root,condition] for e in ENDPOINTS)
            bvalid,avalid=b['status'] in VALID,a['status'] in VALID
            blo,bhi=(int(b['success']),int(b['success'])) if bvalid else (0,1)
            alo,ahi=(int(a['success']),int(a['success'])) if avalid else (0,1)
            lower+=alo-bhi;upper+=ahi-blo
            if bvalid and avalid:
                paired+=1;effects.append(int(a['success'])-int(b['success']))
                category='both' if a['success'] and b['success'] else 'adapted_only' if a['success'] else 'base_only' if b['success'] else 'neither'
                discordant[condition][category]+=1
        if len(effects)==2:root_effects.append(float(np.mean(effects)))
    delta=interval=None
    if all_valid:
        values=np.asarray(root_effects);delta=float(values.mean())
        rng=np.random.default_rng(7301);draws=values[rng.integers(0,6,size=(10000,6))].mean(1)
        interval=[float(x) for x in np.percentile(draws,[2.5,97.5])]
    base,adapted=(summaries[e] for e in ENDPOINTS)
    signal=(all_valid and adapted['successes']-base['successes']>=2
      and all(adapted['per_condition'][c]['successes']>=base['per_condition'][c]['successes'] for c in CONDITIONS)
      and all(s['envelope_compliance'] is not None and s['envelope_compliance']>=.95 for s in (base,adapted)))
    return dict(status='COMPLETE_DEVELOPMENT_DESIGN' if all_valid else 'INCOMPLETE_DESIGN_NO_POINT_ESTIMATE',
      registered_episodes=24,registered_root_clusters=6,complete_valid_pairs=paired,endpoints=summaries,
      paired_success_difference=delta,paired_success_difference_bounds=[lower/12,upper/12],
      per_condition_discordant_pairs=discordant,root_effects=root_effects if all_valid else None,
      descriptive_cluster_bootstrap=dict(seed=7301,draws=10000,percentile95=interval,
         scope='Six root clusters resampled with both conditions/endpoints; unstable descriptive interval, no significance or independent confirmation'),
      development_signal=bool(signal),automatic_extra_work=False,
      scientific_scope='Task completion within expert action envelope; fixed250 adaptation; possible imitation-distribution advantage; no ACT/MX ranking or unrestricted capacity/generalization claim')


def completed_from_proofs(proofs,roots):
    rows=[]
    for endpoint in ENDPOINTS:
        values=proofs.load_phase(endpoint)['rows']
        rows.extend(dict(row,endpoint=endpoint) for row in values)
    return summarize(rows,roots)

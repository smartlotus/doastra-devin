"""Matched-RMS, pre-action contact-phase interventions on the frozen FTE."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.p1_closeout.long_term import perturbations, fte_server
from research.p1_closeout.evaluation import close,summarize
from research.p1_closeout.runtime import Budget,Paused,bind,progress
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from .config import axis_gate


def phase_enabled(phase,*,contact,dxy,near,had_contact=False):
    if phase=='all':return True
    if phase=='pre_contact':return not contact and not had_contact
    if phase=='contact':return contact
    if phase=='near_target':return dxy<=near
    raise ValueError('unknown intervention phase')


class Intervention:
    def __init__(self,server,backend,structure,phase,spec):
        self.server=server;self.backend=backend;self.structure=structure;self.phase=phase;self.spec=spec;self.events=[];self.seen_contact=False
    def synchronize(self):self.server.synchronize()
    def chunk(self,window):
        base=self.server.chunk(window)
        contact=any(rollout._contact_flags(self.backend,self.backend.env.model.body('T_block').id,self.backend.ee))
        truth=self.backend.truth(window[-1])
        applied=self.structure!='baseline' and phase_enabled(self.phase,contact=contact,dxy=truth['dxy'],near=self.spec['near_target_m'],had_contact=self.seen_contact)
        self.seen_contact=self.seen_contact or contact
        noise=perturbations(self.structure,np.random,self.spec['rms_mm']/1000) if applied else np.zeros((6,2),dtype='float32')
        self.events.append({'contact':bool(contact),'dxy':float(truth['dxy']),'applied':bool(applied),'noise':noise})
        return base+noise


def evaluate(cfg,run,seed,*,backend_factory=None,server_factory=None):
    from spatial.backend import RealBackend
    spec=cfg['suite']['g2'];run=Path(run);budget=Budget(run,spec['cap_hours_per_seed'])
    backend=(backend_factory or RealBackend)('cuda');server=None;rows={}
    try:
        path=run/'RESETS_MATERIALIZED.json'
        if path.exists():payload=common.read_json(path)
        else:
            payload=rollout.materialize_dev_resets(backend,count=spec['states'],base_seed=spec['base_seed'],max_probe=500)
            for entry in payload['resets']:
                backend.reset(common.condition_for_cell('home'),entry['seed']);entry['initial_state_sha256']=physical_initial_state(backend)[0]
            common.write_json(path,payload)
        bind(run,cfg,extra={'seed':seed,'resets':payload})
        variants=[('baseline','baseline','all')]+[(f'{phase}_{structure}',structure,phase) for phase in spec['phases'] for structure in spec['structures']]
        for name,structure,phase in variants:
            rows[name]=[]
            for entry in payload['resets']:
                key=f'{name}|{entry["seed"]}';saved=common.episode_unit(run,'mechanism',key)
                if saved:rows[name].append(saved[0]);continue
                budget.tick()
                if server is None:server=(server_factory or fte_server)(cfg,seed)
                intervention=Intervention(server,backend,structure,phase,spec)
                guard=ResetGuard(backend,entry['initial_state_sha256'])
                def callback(event):
                    budget.tick();progress(run,'G2 '+name,seed=entry['seed'],episode_step=event['step'],
                        episodes_done=sum(map(len,rows.values())),episodes_planned=len(variants)*spec['states'])
                row,arrays=rollout.trajectory(guard,intervention,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                    inference_seed=1000000+entry['seed'],mode='h6',horizon=6,max_steps=1000,on_replan=callback)
                noise=np.asarray([e['noise'] for e in intervention.events]);applied=np.asarray([e['applied'] for e in intervention.events])
                arrays.update(noise_chunks=noise,intervention_applied=applied,pre_action_contact=np.asarray([e['contact'] for e in intervention.events]))
                executed=noise.reshape(-1,2)[:row['steps']];mask=np.repeat(applied,6)[:row['steps']]
                arrays['executed_noise_xy']=executed
                row.update(initial_state_sha256=entry['initial_state_sha256'],applied_chunks=int(applied.sum()),total_chunks=len(applied),
                    applied_chunk_vector_rms_mm=float(np.sqrt(np.square(noise[applied]).sum(-1).mean())*1000) if applied.any() else 0.,
                    executed_applied_vector_rms_mm=float(np.sqrt(np.square(executed[mask]).sum(-1).mean())*1000) if mask.any() else 0.,
                    structure=structure,intervention_phase=phase,phase_is_pre_action=True)
                common.episode_unit(run,'mechanism',key,row=row,arrays=arrays);rows[name].append(row)
        result={'status':'COMPLETE','rows':rows,'summary':{name:summarize(value) for name,value in rows.items()},'seed':seed,
            'contract_digest':cfg['digest'],'scope':'phase-triggered policy interventions; total exposure differs by phase and is disclosed'}
        common.write_json(run/'RESULT.json',result);return result
    except Paused:return None
    finally:
        if server is not None:close(server)
        backend.close()


def summarize_phase(cfg,run):
    run=Path(run);results={str(seed):common.read_json(run/f'seed_{seed}/RESULT.json') for seed in cfg['suite']['g2']['seeds']}
    rows={seed:r['rows'] for seed,r in results.items()}
    physical_reference=None
    for seed,r in results.items():
        for name,value in r['rows'].items():
            if len(value)!=20:raise ValueError('mechanism cells incomplete')
            fingerprints={row['reset_seed']:row['initial_state_sha256'] for row in value}
            if len(fingerprints)!=20 or (physical_reference is not None and fingerprints!=physical_reference):raise ValueError('mechanism physical pairing differs')
            physical_reference=fingerprints
            for row in value:
                saved=common.episode_unit(run/f'seed_{seed}','mechanism',f'{name}|{row["reset_seed"]}')
                if not saved or saved[0]!=row:raise ValueError('mechanism raw receipt drift')
    result={'status':'COMPLETE','gate':axis_gate(rows),'per_seed':{seed:r['summary'] for seed,r in results.items()},
            'total_episodes':cfg['suite']['g2']['episodes'],'contract_digest':cfg['digest']}
    common.write_json(run/'RESULT.json',result)
    (run/'RESULT_REPORT.md').write_text('# Structured-error mechanism result\n\n'+str(result['gate'])+
        '\n\nProposed full chunks have matched vector RMS. Executed noise, terminal partial chunks, whole-episode dose and phase occupancy remain separately reported; this does not isolate one actual student-error cause.\n',encoding='utf-8')
    return result

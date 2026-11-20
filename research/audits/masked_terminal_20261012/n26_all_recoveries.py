"""Write a new manifest of every successful complete N26 teacher recovery."""
import hashlib
import numpy as np
from research.skill_recovery import common
from research.banked_rotation import config
from .n26_result import require

OUT = common.ROOT / 'reports/banked_rotation_20261012/authorized_completion'


def main():
    cfg=config.load();config.validate(cfg)
    audit=common.read_json(OUT/'N26_RAW_AUDIT.json')
    require(audit['matrix_complete'] and audit['reading']['reading']=='bounded_reference_recovery_gap','full recovery-gap audit required')
    selections=[];samples=[];labels=[];masks=[];reset_seeds=[]
    for cell in cfg['cells']:
        teacher,trace=common.episode_unit(config.RUN/'evaluation','evaluation',cell['id']+'|teacher')
        student,_=common.episode_unit(config.RUN/'evaluation','evaluation',cell['id']+'|student')
        if not teacher['success']:
            continue
        require(not student['success'],'source is not a paired teacher-only recovery')
        selections.append(dict(cell,teacher_steps=teacher['steps'],executed_lanes=teacher['steps']-cell['cut_step']))
        for q in teacher['queries']:
            row,a=common.episode_unit(config.RUN/'evaluation','teacher_queries',q['key'])
            mask=np.zeros((6,2),dtype=np.float32);mask[:q['valid_lanes']]=1
            stem=hashlib.sha256(q['key'].encode()).hexdigest();folder=config.RUN/'evaluation/units/teacher_queries'
            samples.append({'key':q['key'],'step':q['step'],'valid_lanes':q['valid_lanes'],'reset_seed':cell['seed'],
                'query_file':str(folder/(stem+'.npz')),'query_sha256':q['sha256'],
                'receipt_file':str(folder/(stem+'.json')),'receipt_sha256':common.sha256_file(folder/(stem+'.json')),
                'input_sha256':row['input_sha256'],'input_source':row['input_source'],
                'yaw_error_deg':float(trace['yaw_error_deg'][q['step']]),'distance_mm':float(trace['dxy'][q['step']]*1000)})
            labels.append(a['label']);masks.append(mask);reset_seeds.append(cell['seed'])
    require(len(selections)==2 and len(samples)==104 and sum(s['valid_lanes'] for s in samples)==616,'fixed full recovery inventory changed')
    report={'status':'QUALIFIED_ALL_COMPLETE_RECOVERIES','source_audit_sha256':common.sha256_file(OUT/'N26_RAW_AUDIT.json'),
        'selection_rule':'all physically successful teacher continuations in the complete fixed N26 matrix; no best-trajectory selection',
        'selection':selections,'samples':samples,'contexts':len(samples),'executed_lanes':616,
        'last_valid_lanes_by_recovery':[1,3],'new_teacher_action_queries':0,'training_updates':0,
        'scope':'two reused development recovery demonstrations, not104 independent demonstrations or a generalization dataset'}
    target=OUT/'ANGULAR_EXECUTED_LABELS.npz'
    if target.exists():raise ValueError('qualified complete source already archived; preserve it')
    common.atomic_npz(target,labels=np.asarray(labels),masks=np.asarray(masks),reset_seeds=np.asarray(reset_seeds,dtype=np.int64))
    report['labels_file_sha256']=common.sha256_file(target)
    common.write_json(OUT/'ANGULAR_LEARNING_SUPPORT.json',report)
    print({'status':report['status'],'contexts':104,'executed_lanes':616,'selected':[(c['seed'],c['cut_step']) for c in selections]})


if __name__=='__main__':main()

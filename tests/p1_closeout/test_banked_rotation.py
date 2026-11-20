from research.banked_rotation import config

def test_reference_gap_requires_a_teacher_only_win_for_each_case():
    cells=[{'id':f'{seed}|{cut}','seed':seed} for seed in (1,2) for cut in ('early','late')]
    labels=('bounded_reference_recovery_gap','bounded_teacher_recovery_not_demonstrated','both_policies_recoverable','mixed_reference_outcomes')
    cfg={'cells':cells,'arms':['student','teacher'],'reading_rules':{k:k for k in labels}}
    rows=[{'cell_id':c['id'],'arm':a,'success':a=='teacher','valid':True,'camera_health_all_valid':True} for c in cells for a in cfg['arms']]
    assert config.decide(cfg,rows)['reading']=='bounded_reference_recovery_gap'
    for r in rows:
        if r['cell_id'].startswith('2|'):r['success']=False
    assert config.decide(cfg,rows)['reading']=='mixed_reference_outcomes'
    for r in rows:r['success']=False
    assert config.decide(cfg,rows)['reading']=='bounded_teacher_recovery_not_demonstrated'

"""Exact remaining B1 operation schedule, including original step-zero saves.

This is a preparation artifact, not a launcher or provider acceptance record.
"""
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic, digest, sha
from research.b1_exposure_screen_20261025.staging import CONTRACT_ID

ORDER=[dict(id=f'dose{dose}_seed{seed}',dose=dose,seed=seed)
       for seed in (886102,886103) for dose in (30,120)]


def build(contract, prefix):
    if (contract['contract_id']!=CONTRACT_ID
            or digest({k:v for k,v in contract.items() if k!='contract_id'})!=CONTRACT_ID):
        raise ValueError('Original scientific contract required')
    if (prefix['status']!='TWO_EXTERNAL_MODELS_VERIFIED_NOT_LAUNCH_ADMISSION'
            or prefix['remaining_models']!=ORDER or prefix['historical_formal_updates']!=20000
            or prefix['remaining_formal_updates']!=40000
            or prefix['new_run_completed'] or prefix['new_run_optimizer_updates']!=0
            or contract['experiment']['model_order'][2:]!=ORDER):
        raise ValueError('Only original four remaining models may be scheduled')
    result=[];previous=None
    for model in ORDER:
        initial=model['id']+'/initial0'
        result.append(dict(id=initial,model=dict(model),kind='INITIALIZE_VALIDATE_SAVE',
            start_step=0,end_step=0,optimizer_updates=0,validation_steps=[0],
            predecessor=None,restore_from=None,fresh_initialization=True,
            required_history_before=[],required_history_after=[0]))
        previous=initial
        for end in range(1000,10001,1000):
            unit=model['id']+'/step'+str(end)
            result.append(dict(id=unit,model=dict(model),kind='RESTORE_TRAIN_VALIDATE_SAVE',
                start_step=end-1000,end_step=end,optimizer_updates=1000,
                validation_steps=[end],predecessor=previous,restore_from=previous,
                fresh_initialization=False,required_history_before=list(range(0,end,1000)),
                required_history_after=list(range(0,end+1,1000))))
            previous=unit
    if len(result)!=44 or sum(row['optimizer_updates'] for row in result)!=40000:
        raise AssertionError('Exact scientific schedule violated')
    return dict(status='SCHEDULE_PREPARED_NOT_LAUNCH_ADMISSION',contract_id=CONTRACT_ID,
        model_order=ORDER,units=result,initialization_units=4,training_units=40,
        optimizer_updates=40000,validation_calls=44,
        selection='FIXED_FINAL_STEP10000_NO_VALIDATION_SELECTION',
        provider_predecessor_required=True,automatic_replay=False,
        formal_controller_implemented=False)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2];report=root/'reports/b1_remaining_kaggle_20261025'
    prefix=report/'COMPLETED_PREFIX_001.json'
    result=build(read(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_contract.json'),read(prefix))
    result['completed_prefix_sha256']=sha(prefix)
    atomic(report/'SEGMENT_SCHEDULE_001.json',result)
    print('44 units, 40000 updates, 44 validation boundaries; not admitted')

"""Read actual ACT/ACT-TIME identities without credentials or scientific imports.

This is a read-only reconciliation command, not a Kaggle launcher. The output
pins the missing prerequisites rather than fabricating an executable admission.
"""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]

def inspect(root=ROOT):
    root=Path(root);evidence={}
    def raw(name):
        data=(root/name).read_bytes()
        evidence[name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
        return data
    def read(name):return json.loads(raw(name))
    cold='.runtime/act_eval_suffix_20261024/single_chat_revision001/packet/cold/'
    resume=read('reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')
    config=read(cold+'CONFIG.json')
    plan=read(cold+'BOOTSTRAP_PLAN.json')
    prepared=read('.runtime/act_eval_suffix_20261024/single_chat_revision001/packet/SUFFIX_PREPARED.json')
    environment=read(cold+plan['environment_metadata']['path'])
    training=read('.runtime/kaggle_adapter_20261024/qualification_output011/environment_evidence/DEPENDENCIES.json')
    parent=resume['predecessor_run']+'/RETURNED/work/'
    qual=read(parent+'qualification/RESULT.json');receipt=read(parent+'QUALIFICATION_PROVIDER.json')
    assert resume['expected_counts']==dict(FAILURE=7,INVALID_INITIAL=0,NOT_RUN=376,SUCCESS=0,UNKNOWN_OPEN_NO_REPLAY=1)
    assert len(resume['completed_units'])==7 and prepared['remaining_episodes']==376
    assert qual['counts']['query_returned']==4 and qual['status']=='FOUR_MODEL_NATIVE_PREFIX_PASS'
    time_decision=read('plans/act_time_20261021/FORMAL36_QUALIFICATION_DECISION_001.json')
    time_runs={}
    for number in ('032','035'):
        base='reports/kaggle_adapter_20261024/act_time_output'+number+'/act_time_result'+number+'/'
        events=[json.loads(line) for line in raw(base+'MODEL_EVENTS.jsonl').splitlines()]
        opened=read(base+'qualification/OPEN.json')
        time_runs[number]={'events':events,'qualification_open':opened,
            'qualification_result_present':(root/base/'qualification/RESULT.json').exists()}
        assert sum(row['kind']=='strict_model_load_returned' for row in events)==1
    for name in ('research/pusht_formal_eval_20261024/restore_environment.py',
                 'research/pusht_formal_eval_20261024/persistence.py',
                 'research/act_eval_suffix_20261024/worker.py',
                 'research/act_eval_suffix_20261024/run_worker.py',
                 'research/act_eval_suffix_20261024/deployment.py',
                 'research/kaggle_adapter_20261024/act_time_local.py'):
        raw(name)
    return dict(status='BLOCKED_EXACT_ENVIRONMENT_PRIVATE_PERSISTENCE_AND_QUALIFICATION_RECONCILIATION',
        cloud_admission=False,provider_calls=0,scientific_calls=0,credentials_read=False,
        scope=dict(line='ACT_MAIN_384_SUFFIX376',counts=resume['expected_counts'],models=sorted(config['models']),
                   source_packet_sha256=prepared['source_packet_sha256'],resume_plan_sha256=prepared['resume_plan_sha256']),
        native_environment=dict(required_python=environment['python'],observed_kaggle_training_python=training['python'],
            exact_match=environment['python']==training['python'],versions=environment['versions'],
            training_archive=plan['training_environment'],native_archive=plan['native_environment']),
        act_qualification=dict(status=qual['status'],counts=qual['counts'],
            deployment_identity=receipt['deployment_identity'],provider_tier=receipt['provider']['tier'],
            replay_allowed=False,reason='Receipt is bound to original continuation and notebook_uuid/boot_id; a new Kaggle boot cannot reuse it or silently rerun the prefix.'),
        act_time_qualification=dict(decision=time_decision['neural_calls'],consumed_runs=time_runs,
            applies_to_act_suffix=False,reason='One 96_7101 model / three serving arms differs from four-model ACT prefix. Consumed operations remain retained on ACT-TIME.'),
        existing_kaggle_candidate=dict(path='research/kaggle_adapter_20261024/act_time_local.py',compatible=False,
            reasons=['Calls ACT-TIME formal_evaluate, not ACT suffix ledger/restored prefix.',
                     'Patches receipt acceptance to KAGGLE_LOCAL_FULL_BYTE_SHA256; cannot satisfy unchanged synchronous provider OPEN/result readback.',
                     'Unconditionally calls formal_qualify and cannot erase consumed qualification openings.']),
        minimal_prerequisites=[
            'Provide the exact frozen Python build plus original joint wheelhouses/OSMesa/libmujoco identities; installed training versions alone fail restore_environment before model load.',
            'Implement a real private host-to-Kaggle short-access exchange at existing complete-unit boundaries, retaining original Drive Store publication/readback before each episode. Do not upload refresh/master credentials.',
            'Explicitly reconcile new deployment qualification against original accepted/consumed identities before invoking unchanged worker; do not fabricate prior notebook_uuid/boot_id or suppress qualification.',
            'Bind actual provider run identity and exact stop/terminal/release route. B1 CLI/manual-cancel authorization does not automatically grant other lines its exception.'],
        next_executable='python -B -m research.act_eval_suffix_kaggle_20261026.reconcile',
        implementation_decision='No scientific Kaggle launcher/config emitted: existing candidate changes scientific persistence and no verified exact runtime/private exchange is available. This command rechecks actual retained evidence without importing model/provider code.',
        evidence=evidence)

if __name__=='__main__':
    print(json.dumps(inspect(),indent=2,sort_keys=True))

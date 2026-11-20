"""Qualification -> provider-verified Base12 ->250 -> candidate12, one writer."""
from pathlib import Path
from research.pi0_min_train_20261021.core import read,sha
from research.pi0_min_train_20261021.science_next.durable import write,run_unit,integrated_qualification
from research.pi0_min_train_20261021.science_next.adapter import Server
from research.pi0_min_train_20261021.science_train_v1.caller import admitted_data,prepare_base,validate_base_rows,seed_training
from research.pi0_min_train_20261021.science_train_v1.backend import Pi0Backend
from research.pi0_min_train_20261021.science_train_v1.state import REAL,Provider,Checkpoints,digest
from research.pi0_min_train_20261021.science_train_v1.engine import run as train
from research.pi0_min_train_20261021.science_phase_v1.proofs import Proofs,writer
from research.pi0_min_train_20261021.science_phase_v1.runtime import bind


def base_ready(proofs,roots,identity):
    rows=proofs.load_phase('official_Base_common_stats')['rows']
    validate_base_rows(rows,roots,identity)
    return rows


def terminal(proofs,value):
    path=proofs.root/'TERMINAL.json';write(path,value)
    ref=proofs.publish(path,'science_terminal')
    write(proofs.root/'TERMINAL_PROVIDER.json',ref)
    return dict(value,terminal_provider_commit=True,provider=ref['provider'],
                runtime_release='HOST_EXACT_OWNER_CLOSEOUT_REQUIRED_NOT_PERFORMED_BY_SCIENCE')


def endpoint(proofs,name,world,server,identity,roots,bounds,boundary,paired=None):
    directory=proofs.root/name;directory.mkdir(exist_ok=False)
    write(directory/'OPENED.json',dict(identity=identity,endpoint=name))
    rows=[];files=[]
    for root in roots:
        for condition,delta in (('home',[0.,0.]),('target_x_p030',[.03,0.])):
            boundary.before_phase()
            unit=directory/(str(root)+'_'+condition)
            run_unit(unit,dict(identity,endpoint=name),world,server,root=root,delta=delta,
                     inference_seed=root+1000000+7101,bounds=bounds,
                     paired_initial=None if paired is None else paired[(root,condition)])
            expected=dict(root=root,condition=condition,identity=dict(identity,endpoint=name))
            # Always re-read CLOSED/result/provider proof from disk before next unit.
            row=proofs.unit(unit,expected);rows.append(row);files.extend(unit/n for n in ('RESULT.json','CLOSED.json','EVENTS.jsonl','PROVIDER_COMMITTED.json'))
    return proofs.seal(name,files,dict(endpoint=name,rows=rows))


def execute(root,runtime_binding,contract_path,*,boundary_factory=bind,on_storage=None):
    """Future admitted worker entry. No CLI defaults, no implicit new runtime.

    A second process may reconcile persistence, but cannot rerun this compute
    entry against any already-opened pipeline. Cross-VM compute is unqualified.
    """
    root=Path(root).resolve();contract_path=Path(contract_path).resolve()
    c=read(contract_path);b=read(runtime_binding);boundary=boundary_factory(root,b,contract_path)
    identity=dict(scientific_contract_sha256=sha(contract_path),
      data_manifest_sha256=b['data_manifest_sha256'],stats_sha256=b['stats_sha256'],
      base_sha256=c['model']['base_sha256'],source_sha256=digest(b['source_and_asset_sha256']),
      recipe_sha256=digest(c['training']),tokenizer_sha256=sha(root/'TOKENIZER_FILES.json'),
      config_sha256=sha(root/'base/config.json'))
    from research.pi0_min_train_20261021.storage import Storage
    runroot=root/'science_run';runroot.mkdir(exist_ok=True)
    with writer(runroot,identity):
        if (runroot/'OPENED.json').exists():raise FileExistsError('Opened science: persistence reconciliation only; no compute replay')
        boundary.before_phase()
        data_root=(root/b['data_root']).resolve();data_root.relative_to(root)
        data=admitted_data(data_root,b['data_manifest_sha256'])
        if digest(data.stats)!=b['stats_sha256']:raise ValueError('Actual common statistics differ')
        storage=Storage(root)
        if on_storage is not None:on_storage(storage)
        provider=Provider(storage);proofs=Proofs(runroot,identity,provider)
        write(runroot/'OPENED.json',dict(identity=identity,runtime=dict(endpoint=b['endpoint'],notebook_uuid=b['notebook_uuid'])))
        world=None;base={};phase='PROBE'
        try:
            probe=runroot/'PROBE.json';write(probe,dict(identity=identity))
            proofs.publish(probe,'storage_probe')
            phase='QUALIFICATION';boundary.before_phase()
            def factory():
                base.update(prepare_base(root,data))
                write(runroot/'qualification/STRICT_LOADING.json',base['loading'])
                return Server(base['model'],data.stats,base['processor'].tokenizer,'cuda')
            native_binding=read(root/'BACKEND_BINDING.json')
            # Credential deadline bounds this attempt; token TTL is not VM lease.
            deadline=read(root/'.private/access.json')['expires_at_epoch']-b['closeout_reserve_seconds']
            world,server,ledger=integrated_qualification(root,runroot/'qualification',
              read(root/'OBSERVATION_CONTRACT.json'),native_binding,identity,deadline,factory)
            boundary.follow_credentials(ledger)
            qual=runroot/'qualification'
            # The ledger is live and will change during evaluation. Publish only
            # immutable gate/prefix/final qualification records at this phase.
            qualfiles=[p for p in qual.rglob('*') if p.is_file() and p.name!='EVALUATION_LEDGER.json']
            proofs.seal('qualification',qualfiles,dict(status='QUALIFICATION_COMPLETE_NOT_SCIENCE'))
            roots=c['evaluation']['development_roots_proposed']
            bounds=(native_binding['action_policy']['low'],native_binding['action_policy']['high'])
            phase='BASE12'
            endpoint(proofs,'official_Base_common_stats',world,server,identity,roots,bounds,boundary)
            base_rows=base_ready(proofs,roots,identity)
            phase='TRAIN250';boundary.before_phase()
            from research.pi0_min_train_20261021.worker import tensor_sha
            if {n:tensor_sha(p) for n,p in base['model'].named_parameters() if p.requires_grad}!=base['official_trainable_hashes']:
                raise ValueError('Base weights changed before formal adaptation')
            seed_training();backend=Pi0Backend(base['model'],base['processor'],identity,base['loading'])
            checkpoints=Checkpoints(runroot/'checkpoints',identity,REAL,provider)
            result=train(runroot/'training',backend,data,checkpoints,stop_requested=boundary.stop_requested)
            checkpoint=checkpoints.check(result['checkpoint_receipt'])[0]
            if checkpoint['step']!=result['step']:raise ValueError('Training result/checkpoint step differs')
            trainfiles=[runroot/'training/RESULT.json',Path(result['checkpoint_receipt'])]
            if (runroot/'training/CALLS.jsonl').exists():trainfiles.append(runroot/'training/CALLS.jsonl')
            proofs.seal('training',trainfiles,result)
            durable_training=proofs.load_phase('training')
            if durable_training['status']!='TRAINING250_DURABLE':
                world.close();world=None
                return terminal(proofs,dict(status='PAUSED_NO_CANDIDATE',identity=identity,training=durable_training,
                      cross_vm_compute_resume='NOT_QUALIFIED'))
            phase='CANDIDATE12';boundary.before_phase()
            paired={(r['root'],r['condition']):r['initial_fingerprint'] for r in base_rows}
            endpoint(proofs,'adapted_final250_common_stats',world,server,identity,roots,bounds,boundary,paired)
            proofs.load_phase('adapted_final250_common_stats')
            world.close();world=None
            return terminal(proofs,dict(status='SCIENCE_PHASES_DURABLE_PENDING_FINAL_HOST_CLOSEOUT',identity=identity,
                  formal_optimizer_updates=250,registered_scientific_episodes=24,
                  runtime_release='HOST_EXACT_OWNER_CLOSEOUT_REQUIRED_NOT_PERFORMED_BY_SCIENCE'))
        except BaseException as error:
            write(runroot/'FAILED.json',dict(status='STOPPED_PRESERVE_PHASE_NO_REPLAY',phase=phase,
                  identity=identity,error_type=type(error).__name__,cross_vm_compute_resume='NOT_QUALIFIED'))
            raise
        finally:
            if world is not None:world.close()


def reconcile_only(root,identity,storage,name):
    """Existing host/runtime owner must be reconciled separately; zero compute."""
    runroot=Path(root)/'science_run'
    with writer(runroot,identity):
        return Proofs(runroot,identity,Provider(storage)).reconcile_phase(name)


def reconcile_terminal(root,identity,storage):
    """Publish an already-written terminal only; no restore or computation."""
    runroot=Path(root)/'science_run'
    with writer(runroot,identity):
        proofs=Proofs(runroot,identity,Provider(storage))
        value=read(runroot/'TERMINAL.json')
        if value['identity']!=identity:raise ValueError('Terminal identity differs')
        receipt=runroot/'TERMINAL_PROVIDER.json'
        if receipt.exists():
            ref=read(receipt);proofs.validate_files([ref])
        else:
            ref=proofs.publish(runroot/'TERMINAL.json','science_terminal');write(receipt,ref)
        return dict(value,terminal_provider_commit=True,provider=ref['provider'])

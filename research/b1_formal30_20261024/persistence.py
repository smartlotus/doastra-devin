"""Prospective B1 full-state persistence through the original Drive Store."""
from pathlib import Path
import os
import shutil
import tarfile
import uuid
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import validate, receipt_metadata
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit
from research.pusht_formal_eval_20261024.ledger import durable_new,read,digest
from research.pusht_formal_eval_20261024.models import sha

TIER='PROVIDER_API_FULL_BYTE_SHA256_READBACK'


class PersistenceUnknown(RuntimeError):pass


class Checkpoints:
    def __init__(self,store,namespace,boundary,binding):
        if namespace.get('line')!='b1' or not namespace.get('parent_id'):
            raise ValueError('Original B1 namespace required')
        if (not binding.get('identity') or set(binding.get('run',{}))!={'outer_contract','cubeplace_contract','platform','formal'}
                or type(binding['run']['formal']) is not bool):
            raise ValueError('Explicit actual worker identity and RUN binding required')
        self.store,self.namespace,self.boundary=store,namespace,boundary
        self.binding=binding

    def validate_input(self,receipt,run_manifest,verify_object=True):
        if verify_object:
            local,obj=validate(receipt,self.binding['identity'])
        else:
            local=receipt_metadata(receipt,self.binding['identity']);obj=None
        if read(run_manifest)!=self.binding['run'] or local['platform']!=self.binding['run']['platform']:
            raise ValueError('RUN and checkpoint do not match the actual worker binding')
        return local,obj

    def publish(self,receipt,run_manifest):
        receipt=Path(receipt);run_manifest=Path(run_manifest)
        local,obj=self.validate_input(receipt,run_manifest)
        # Each original generation gets one immutable attempt, including failures.
        folder=receipt.parent.parent/'provider'/receipt.stem;folder.mkdir(parents=True,exist_ok=False)
        generation='b1train_'+digest([local['identity'],sha(receipt)])
        archive=archive_files(folder/'full_state.tar',
            {obj.name:obj,'FINAL_COMMITTED.json':receipt,'RUN.json':run_manifest})
        expected=dict(line='b1',generation=generation,sha256=sha(archive),bytes=archive.stat().st_size,
                      tier=TIER,parent_id=self.namespace['parent_id'])
        journal=Path(self.store.private)/'uploads'/('b1-'+generation+'.json')
        durable_new(folder/'INTENT.json',dict(expected,local_receipt_sha256=sha(receipt),
            run_manifest_sha256=sha(run_manifest),identity=local['identity'],step=local['step']))
        if journal.exists():raise PersistenceUnknown('Existing original Store journal; reconcile without upload replay')
        try:
            with complete_unit(self.boundary,closeout=True):
                self.store.bind_namespace(self.namespace,'b1')
                result=self.store.put(archive,'b1',generation,expected['sha256'],expected['bytes'])
            if any(result.get(k)!=v for k,v in expected.items()) or not result.get('file_id'):
                raise ValueError('Original B1 provider identity differs')
            if (sha(receipt)!=read(folder/'INTENT.json')['local_receipt_sha256']
                    or sha(run_manifest)!=read(folder/'INTENT.json')['run_manifest_sha256']
                    or sha(archive)!=expected['sha256']):raise ValueError('Checkpoint bytes changed during publication')
            value=dict(result,status='B1_FULL_STATE_PROVIDER_VERIFIED',local_receipt_sha256=sha(receipt),
                run_manifest_sha256=sha(run_manifest),checkpoint_sha256=local['sha256'],
                checkpoint_bytes=local['bytes'],identity=local['identity'],step=local['step'])
            durable_new(folder/'PROVIDER.json',value)
            return value
        except BaseException as error:
            durable_new(folder/'ERROR.json',dict(error_type=type(error).__name__,
                original_journal_present=journal.exists(),automatic_upload_replay=False))
            raise PersistenceUnknown('B1 checkpoint provider outcome requires original journal reconciliation') from None

    def require(self,receipt,run_manifest):
        receipt=Path(receipt);local,_=self.validate_input(receipt,run_manifest,verify_object=False)
        folder=receipt.parent.parent/'provider'/receipt.stem
        value=read(folder/'PROVIDER.json');intent=read(folder/'INTENT.json')
        expected=dict(status='B1_FULL_STATE_PROVIDER_VERIFIED',line='b1',tier=TIER,
            generation='b1train_'+digest([local['identity'],sha(receipt)]),
            parent_id=self.namespace['parent_id'],identity=local['identity'],step=local['step'],
            checkpoint_sha256=local['sha256'],checkpoint_bytes=local['bytes'],
            local_receipt_sha256=sha(receipt),run_manifest_sha256=sha(run_manifest))
        if (any(value.get(k)!=v for k,v in expected.items()) or not value.get('file_id')
                or any(value.get(k)!=intent.get(k) for k in ('generation','sha256','bytes','local_receipt_sha256','run_manifest_sha256'))):
            raise ValueError('Exact B1 provider checkpoint evidence required')
        return value

    def restore(self,receipt,run_manifest):
        """Restore only freshly verified provider bytes, even without a local capsule."""
        receipt,run_manifest=Path(receipt),Path(run_manifest)
        proof=self.require(receipt,run_manifest)
        local=receipt_metadata(receipt,self.binding['identity'])
        name=local['object']
        if Path(name).name!=name or '/' in name or '\\' in name:
            raise ValueError('Checkpoint object must be a single archive member')
        folder=receipt.parent.parent/'restore'/uuid.uuid4().hex
        folder.mkdir(parents=True,exist_ok=False)
        archive=folder/'provider.tar'
        with archive.open('xb') as out:
            with complete_unit(self.boundary):
                count=self.store.api.verify_bytes(proof['file_id'],proof['sha256'],proof['bytes'],output=out)
            out.flush();os.fsync(out.fileno())
        if count!=proof['bytes'] or archive.stat().st_size!=proof['bytes'] or sha(archive)!=proof['sha256']:
            raise ValueError('Fresh B1 provider archive differs')
        expected={name:local['bytes'],'FINAL_COMMITTED.json':receipt.stat().st_size,
                  'RUN.json':run_manifest.stat().st_size}
        with tarfile.open(archive) as tf:
            members=tf.getmembers()
            if (len(members)!=3 or {m.name for m in members}!=set(expected)
                    or any(not m.isfile() or m.size!=expected[m.name] for m in members)):
                raise ValueError('Exact B1 checkpoint archive members required')
            for member in members:
                with tf.extractfile(member) as src,(folder/member.name).open('xb') as out:
                    shutil.copyfileobj(src,out,1024**2)
                    out.flush();os.fsync(out.fileno())
        if ((folder/'FINAL_COMMITTED.json').read_bytes()!=receipt.read_bytes()
                or (folder/'RUN.json').read_bytes()!=run_manifest.read_bytes()):
            raise ValueError('Original B1 receipt/RUN bytes differ')
        self.require(receipt,run_manifest)
        _,obj=validate(folder/'FINAL_COMMITTED.json',self.binding['identity'])
        durable_new(folder/'RESTORED.json',dict(status='B1_FRESH_PROVIDER_STATE_VERIFIED',
            file_id=proof['file_id'],archive_sha256=proof['sha256'],identity=local['identity'],step=local['step']))
        return obj

    def reconcile(self,receipt,run_manifest):
        """Read only the original stable provider ID; never issue another put."""
        receipt=Path(receipt);local,_=self.validate_input(receipt,run_manifest)
        folder=receipt.parent.parent/'provider'/receipt.stem
        if (folder/'PROVIDER.json').exists():return self.require(receipt,run_manifest)
        intent=read(folder/'INTENT.json');archive=folder/'full_state.tar'
        generation='b1train_'+digest([local['identity'],sha(receipt)])
        expected=dict(line='b1',generation=generation,parent_id=self.namespace['parent_id'],tier=TIER,
            local_receipt_sha256=sha(receipt),run_manifest_sha256=sha(run_manifest),
            identity=local['identity'],step=local['step'],sha256=sha(archive),bytes=archive.stat().st_size)
        if any(intent.get(k)!=v for k,v in expected.items()):raise ValueError('Original B1 transfer changed')
        journal=read(Path(self.store.private)/'uploads'/('b1-'+generation+'.json'))
        binding=dict(line='b1',generation=generation,parent=self.namespace['parent_id'],sha256=intent['sha256'],bytes=intent['bytes'])
        if any(journal.get(k)!=v for k,v in binding.items()) or not journal.get('file_id'):
            raise ValueError('Exact original stable provider journal required')
        with complete_unit(self.boundary,closeout=True):
            count=self.store.api.verify_bytes(journal['file_id'],intent['sha256'],intent['bytes'])
        if count!=intent['bytes']:raise ValueError('Original provider readback byte count differs')
        value=dict(expected,file_id=journal['file_id'],status='B1_FULL_STATE_PROVIDER_VERIFIED',
            checkpoint_sha256=local['sha256'],checkpoint_bytes=local['bytes'])
        durable_new(folder/'PROVIDER.json',value)
        return self.require(receipt,run_manifest)

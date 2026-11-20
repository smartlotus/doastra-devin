"""Episode persistence using the existing mainline Store and credential boundary."""
from pathlib import Path
import time
import hashlib
import tarfile
from contextlib import contextmanager
from .ledger import Ledger, digest, durable_new, read, file_sha
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import archive_files, TIER

@contextmanager
def existing_access_only(boundary):
    """No exchange/probe writes; credential renewal must finish separately."""
    if boundary is None:
        yield
        return
    if boundary.inflight:raise ValueError('Concurrent boundary work')
    if read(boundary.access)['expires_at_epoch']-time.time()<120:
        raise ValueError('Prepare valid credentials separately before GET-only reconciliation')
    boundary.inflight=True
    try:yield
    finally:boundary.inflight=False

FILES=('OPEN.json','OPEN_PROVIDER.json','INITIAL.json','INITIAL_PIXELS.npz',
       'TRAJECTORY.json','EVENTS.jsonl','PIXELS.npz','RESULT.json')


class EpisodePublisher:
    def __init__(self, folder, contract, publisher):
        self.ledger=Ledger(folder,contract)
        self.publisher=publisher

    def _paths(self,unit,kind):
        if self.ledger.units.get(unit['id'])!=unit:raise ValueError('Exact registered episode required')
        d=self.ledger.directory(unit['id'])
        generation='eval384_'+digest([self.ledger.identity,unit['id'],kind])
        return d,generation,d/(kind+'_UPLOAD_INTENT.json'),d/(kind+'_READBACK.json')

    def _send(self,path,unit,kind):
        d,generation,intent,receipt=self._paths(unit,kind)
        expected=dict(contract_sha256=self.ledger.identity,unit=unit,kind=kind,
            generation=generation,sha256=file_sha(path),bytes=path.stat().st_size,path=path.name)
        # No upload replay even when a previous caller lost its response.
        durable_new(intent,expected)
        journal=Path(self.publisher.store.private)/'uploads'/('mainline-'+generation+'.json')
        if journal.exists():raise ValueError('Original provider journal exists; explicit reconciliation required')
        result=self.publisher.publish(path,generation)
        if (result.get('sha256')!=expected['sha256'] or result.get('bytes')!=expected['bytes']
                or result.get('tier')!=TIER or not result.get('file_id')):
            raise ValueError('Exact episode provider readback required')
        durable_new(receipt,result)
        return result

    def publish_open(self,path,unit):
        d,_,_,_=self._paths(unit,'OPEN')
        if Path(path).resolve()!=(d/'OPEN.json').resolve():raise ValueError('Original OPEN path required')
        if read(path)!=dict(unit=unit['id'],contract_sha256=self.ledger.identity,status='OPEN'):
            raise ValueError('Original OPEN identity differs')
        return self._send(Path(path),unit,'OPEN')

    def publish_unit(self,folder,unit):
        d,_,_,_=self._paths(unit,'RESULT')
        if Path(folder).resolve()!=d.resolve():raise ValueError('Original episode directory required')
        row=read(d/'RESULT.json')
        if any(row.get(k)!=v for k,v in unit.items()):raise ValueError('Original result identity differs')
        archive=archive_files(d/'EPISODE.tar',{name:d/name for name in FILES})
        return self._send(archive,unit,'RESULT')

    def reconcile(self,unit,kind):
        """GET-only original upload reconciliation; does not replay or commit native work."""
        if kind not in ('OPEN','RESULT'):raise ValueError('Unknown publication kind')
        d,generation,intent,receipt=self._paths(unit,kind)
        original=read(intent)
        path=d/('OPEN.json' if kind=='OPEN' else 'EPISODE.tar')
        expected=dict(contract_sha256=self.ledger.identity,unit=unit,kind=kind,
            generation=generation,sha256=file_sha(path),bytes=path.stat().st_size,path=path.name)
        if original!=expected:raise ValueError('Original upload intent differs')
        p=self.publisher
        journal=read(Path(p.store.private)/'uploads'/('mainline-'+generation+'.json'))
        snapshot=dict(line='mainline',generation=generation,parent=p.namespace['parent_id'],
                      sha256=original['sha256'],bytes=original['bytes'])
        if any(journal.get(k)!=v for k,v in snapshot.items()) or not journal.get('file_id'):
            raise ValueError('Original stable provider ID missing or mismatched')
        with existing_access_only(p.boundary):
            meta=p.store.api.metadata(journal['file_id'])
            if (int(meta.get('size',-1))!=original['bytes'] or snapshot['parent'] not in meta.get('parents',[])
                    or meta.get('appProperties',{}).get('sha256')!=original['sha256']):
                raise ValueError('Original provider object remains incomplete')
            count=p.store.api.verify_bytes(journal['file_id'],original['sha256'],original['bytes'])
        if count!=original['bytes']:raise ValueError('Provider byte count differs')
        result=dict(tier=TIER,file_id=journal['file_id'],parent_id=snapshot['parent'],line='mainline',
            generation=generation,sha256=original['sha256'],bytes=count,reconciliation='GET_ONLY_ORIGINAL_STABLE_ID')
        if receipt.exists():
            saved=read(receipt)
            if any(saved.get(k)!=result[k] for k in ('file_id','sha256','bytes','tier')):
                raise ValueError('Previously recorded receipt differs')
            return saved
        durable_new(receipt,result)
        return result

    def recover_completed(self,unit):
        """Commit only the original complete provider archive; never execute native work."""
        d,_,_,_=self._paths(unit,'RESULT')
        if self.ledger.state(unit['id'])!='UNKNOWN_OPEN_NO_REPLAY':
            raise ValueError('Original unresolved OPEN required')
        opened=self.reconcile(unit,'OPEN')
        result=self.reconcile(unit,'RESULT')
        if read(d/'OPEN_PROVIDER.json')!=opened:raise ValueError('Original OPEN proof differs')
        with tarfile.open(d/'EPISODE.tar') as archive:
            if len(archive.getmembers())!=len(FILES) or set(archive.getnames())!=set(FILES):
                raise ValueError('Original completed archive inventory differs')
            for name in FILES:
                member=archive.getmember(name);path=d/name
                if not member.isfile() or member.size!=path.stat().st_size:
                    raise ValueError('Original completed archive member differs')
                h=hashlib.sha256()
                with archive.extractfile(member) as stream:
                    for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
                if h.hexdigest()!=file_sha(path):raise ValueError('Original completed evidence changed')
        row=read(d/'RESULT.json');outcome=row['outcome']
        if outcome not in ('SUCCESS','FAILURE','INVALID_INITIAL') or row.get('success')!=(outcome=='SUCCESS'):
            raise ValueError('Original completed outcome missing or inconsistent')
        path=d/'PROVIDER.json'
        if path.exists():
            saved=read(path)
            if any(saved.get(k)!=result[k] for k in ('file_id','sha256','bytes','tier')):
                raise ValueError('Original result provider proof differs')
        else:durable_new(path,result)
        self.ledger.commit(unit['id'],outcome,row,[n for n in FILES if n!='OPEN.json']+['PROVIDER.json'])
        return self.ledger.state(unit['id'])

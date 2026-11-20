"""Evidence-bound suffix scheduling without invented historical run journals."""
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import Ledger,read,file_sha,digest,durable_new
from research.pusht_formal_eval_20261024.design import matrix

CONTRACT='eb8a581f884ffc46fd17104bb66052d80c517e24bbf8c0a4d0c7a9513eb91af0'
ORIGINAL_UUID='9b5addce-124c-4db0-8816-0d83e11ccb3a'
FIRST='2036103200/home/24_7101'
PARENT='1Ss9vx_ny_PLJc7ZaIiZV7fQJS0HwMaTr'
OPEN_SHA='e4761fa2eb7f953b12aec69fb2b45bb2c21e6f291be9379c1c16ff6e0b9728e4'
QUAL_SHA='63e0b6932c8ed64330bc10e9be312246a8bedb3ff4cbc5226c3e6b7ead66c65f'
SOURCE_BINDING_SHA='e6c1e9a6f25b57327e92bbc3d05ac9ac310266d9aa2a2ce6826f7bdd0bb2c242'


def validate(root,contract,manifest):
    root=Path(root).resolve()
    if (digest(contract)!=CONTRACT or manifest.get('contract_sha256')!=CONTRACT
            or manifest.get('historical_unknown')!=[FIRST]
            or manifest.get('suffix')!=matrix()[1:]
            or manifest.get('denominator')!=384
            or manifest.get('status')!='FROZEN_SUFFIX383_WITH_HISTORICAL_UNKNOWN'):
        raise ValueError('Exact original384 and untouched383 continuation required')
    attempt=manifest.get('continuation_id','')
    if not isinstance(attempt,str) or not attempt.startswith('act384-suffix-') or not attempt.replace('-','').isalnum():
        raise ValueError('Distinct portable continuation identity required')
    def asset(key):
        row=manifest['evidence'][key];p=(root/row['path']).resolve();p.relative_to(root)
        if p.stat().st_size!=row['bytes'] or file_sha(p)!=row['sha256']:
            raise ValueError('Continuation evidence bytes changed: '+key)
        return p
    opened=asset('open');qualification=asset('qualification')
    if file_sha(opened)!=OPEN_SHA or file_sha(qualification)!=QUAL_SHA:
        raise ValueError('Exact recovered original provider objects required')
    if read(opened)!=dict(contract_sha256=CONTRACT,status='OPEN',unit=FIRST):
        raise ValueError('Recovered original OPEN differs')
    binding=asset('original_source_binding')
    if file_sha(binding)!=SOURCE_BINDING_SHA:raise ValueError('Original source binding differs')
    source=read(binding)['source_sha256']
    for name in ('ledger','evaluate','worker','persistence','run_worker'):
        relative='research/pusht_formal_eval_20261024/'+name+'.py'
        p=(root/relative).resolve();p.relative_to(root)
        if file_sha(p)!=source[relative]:raise ValueError('Original sequential implementation changed')
    snapshot=read(asset('reconciliation'));owner=snapshot['original_writer']
    if (snapshot.get('status')!='GET_ONLY_ORIGINAL_WRITER_CLOSED_LIST_COMPLETE'
            or snapshot.get('parent_id')!=PARENT or snapshot.get('filter_name_contains')!='eval384'
            or owner.get('uuid')!=ORIGINAL_UUID or owner.get('is_assignment') is not False
            or any(owner.get(k,{}).get('status') not in ('ABSENT','MISMATCH') for k in ('guard','controller'))):
        raise ValueError('Closed original writer and complete namespace inventory required')
    expected={}
    for key,raw in [('open_provider',opened),('qualification_provider',qualification)]:
        provider=read(asset(key))
        if (provider.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
                or provider.get('sha256')!=file_sha(raw) or provider.get('bytes')!=raw.stat().st_size):
            raise ValueError('Actual recovered bytes and provider identity differ')
        expected[provider['file_id']]=provider
    objects=snapshot.get('objects',[])
    if len(objects)!=2 or {v['id'] for v in objects}!=set(expected):
        raise ValueError('Intervening or ambiguous provider objects require new reconciliation')
    for obj in objects:
        ref=expected[obj['id']]
        if (obj['name']!=ref['name'] or int(obj['size'])!=ref['bytes'] or PARENT not in obj['parents']
                or obj.get('appProperties',{}).get('sha256')!=ref['sha256']):
            raise ValueError('Listed provider object differs from recovered evidence')
    return digest(manifest)


class SuffixLedger(Ledger):
    def __init__(self,folder,contract,manifest,*,root):
        identity=validate(root,contract,manifest)
        super().__init__(folder,contract)
        self.continuation_id=manifest['continuation_id']
        path=self.folder/'CONTINUATION.json'
        record=dict(manifest_sha256=identity,continuation_id=self.continuation_id,
                    historical_unknown=[FIRST],denominator=384)
        if path.exists():
            if read(path)!=record:raise ValueError('Continuation identity changed')
        else:durable_new(path,record)
        self.state(FIRST)

    def state(self,unit):
        if unit==FIRST:
            if self.directory(unit).exists():raise ValueError('Historical journals must not be fabricated')
            return 'UNKNOWN_OPEN_NO_REPLAY'
        return super().state(unit)

    def open(self,unit):
        if unit==FIRST:raise ValueError('Historical UNKNOWN cannot replay')
        expected=self.next_unit()  # Also rejects any unresolved suffix unit.
        if expected is None or expected['id']!=unit:raise ValueError('Exact next suffix unit required')
        return super().open(unit)

    def commit(self,unit,*args,**kwargs):
        if unit==FIRST:raise ValueError('Historical UNKNOWN cannot be invented as a result')
        return super().commit(unit,*args,**kwargs)

    def next_unit(self):
        rows=self.summary()['rows']
        if any(r['status']=='UNKNOWN_OPEN_NO_REPLAY' and r['id']!=FIRST for r in rows):
            raise ValueError('New suffix UNKNOWN blocks further work')
        return next((self.units[r['id']] for r in rows if r['status']=='NOT_RUN'),None)

    def summary(self):
        value=super().summary()
        value.update(historical_unknown=[FIRST],continuation_id=self.continuation_id,
                     confirmatory_statistics_allowed=False)
        return value


def factory(root,contract,manifest):
    """Validate before model construction and every actual ledger creation."""
    validate(root,contract,manifest)
    def create(folder,actual_contract):
        return SuffixLedger(folder,actual_contract,manifest,root=root)
    return create

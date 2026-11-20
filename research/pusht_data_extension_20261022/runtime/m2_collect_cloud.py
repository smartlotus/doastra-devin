"""One M2 VM owner: provider barriers, immutable access slots and frozen native children."""
from pathlib import Path
from contextlib import contextmanager
from collections import Counter
import ctypes.util
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

from m2_common import read, write, sha, require, digest, message, verify_message, short_credential, may_open, root_reservation
from cloud_saved_timing import unpack, stop_owned_child

ROOT = Path('/content/pusht_data_extension_20261022')


class BoundaryPause(RuntimeError):pass


@contextmanager
def until(deadline):
    remaining = deadline - time.time()
    require(remaining > 0, 'No time for bounded phase')
    old_timer, started = signal.getitimer(signal.ITIMER_REAL), time.monotonic()
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('M2 phase deadline')))
    signal.setitimer(signal.ITIMER_REAL, min(remaining, old_timer[0]) if old_timer[0] > 0 else remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, max(.001, old_timer[0] - (time.monotonic()-started)), old_timer[1])


class Collector:
    def __init__(self, config):
        self.config = config
        self.contract = read(config['contract_path'])
        self.auth = read(config['authorization_path'])
        self.cid = self.contract['contract_id']
        require(self.cid == digest({k:v for k,v in self.contract.items() if k!='contract_id'})
                and self.cid == self.auth['contract_id'], 'Executable contract identity differs')
        require(self.auth['maximum_cpu_assignments']==1 and self.auth['maximum_gpu_assignments']==0
                and self.contract['execution_authorized'] is True and self.auth['policy_mode']=='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS',
                'Exact approved new CPU scope required')
        require(not ROOT.exists(), 'Existing M2 VM owner; no duplicate or resume')
        ROOT.mkdir()
        self.deadline = float('inf') if self.auth.get('hard_deadline') is None else self.auth['hard_deadline']
        self.preparation_deadline=min(self.auth['allocated_wall']+600,self.deadline-600)
        self.phase = 'BOOTSTRAP_PROVIDER'
        self.rows, self.opened, self.committed, self.pending = [], set(), {}, []
        self.seen = set()
        self.collection_started = None
        self.root_sync_remaining = None
        self.active_child = None
        self.sequence = 0
        self.stop_new_work = False
        self.selected = dict(path=config['bootstrap_access_path'], sha256=config['bootstrap_access_sha256'])
        self.cost = dict(continue_work=True, allow_root=True, policy='NO_USER_CAP', own_exact_fee='UNKNOWN_SHARED_ACCOUNT')
        spec = importlib.util.spec_from_file_location('m2_drive_transport', config['transport_path'])
        self.transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.transport)
        require(sha(config['transport_path']) == self.contract['public_source_sha256']['drive_transport.py'],
                'Provider transport source drift')
        owner = self
        class Access:
            def bearer(self, force=False):
                require(not force, 'Only local master may refresh credentials')
                path = Path(owner.selected['path'])
                path.chmod(0o600)
                short_credential(path, owner.selected['sha256'], time.time()+60)
                return owner.transport.ShortAuth(path).bearer()
        self.api = self.transport.DriveAPI(Access())
        self.store = self.transport.Store(self.api, private=ROOT/'private/provider')
        namespace = read(config['namespace_path'])
        require(sha(config['namespace_path']) == self.contract['namespace_sha256'], 'Mainline namespace drift')
        self.store.bind_namespace(namespace, 'mainline')
        self.boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        write(ROOT/'OWNER.json',dict(pid=os.getpid(),boot_id=self.boot_id,contract_id=self.cid,
            endpoint=self.auth['endpoint'],started_wall=time.time(),hard_deadline=self.auth.get('hard_deadline'),provider_VM_lease='NOT_EXPOSED_BY_INSTALLED_SDK'))

    def state(self, phase=None):
        if phase: self.phase = phase
        write(ROOT/'STATE.json',dict(contract_id=self.cid,endpoint=self.auth['endpoint'],
            phase=self.phase,wall=time.time(),opened=sorted(self.opened),committed=len(self.committed),
            pending=self.pending,formal_updates=0,scientific_roots_opened=len(self.opened)),replace=True)

    def guard(self, closeout=False):
        require(time.time() < self.deadline-(60 if closeout else 600), 'Lease closeout boundary')
        if closeout: return
        if self.collection_started is None:
            require(time.time()<self.preparation_deadline,'Bounded preparation/source qualification600s')
        require(not Path(self.config['stop_path']).exists(), 'Scoped M2 STOP')
        candidates=[]
        for path in self.config['heartbeat_paths']:
            try:
                item=verify_message(read(path),self.cid,self.auth['endpoint'])
                if item['valid_until']>=time.time():candidates.append(item)
            except (OSError,ValueError,KeyError,json.JSONDecodeError):pass
        require(candidates, 'No live original-owner heartbeat; stop owned work')
        heartbeat=max(candidates,key=lambda x:x['sequence'])
        self.stop_new_work=bool(heartbeat.get('stop_new_work'))
        if (not heartbeat['cost']['continue_work'] or
                heartbeat['cost'].get('sample_epoch',0)>=self.cost.get('sample_epoch',0)):
            self.cost=heartbeat['cost']
        require(self.cost['continue_work'], 'Shared cost guard stopped M2')

    def put(self, path, generation, maximum, closeout=False, root_budget=True):
        self.guard(closeout)
        budget = min(180,self.root_sync_remaining) if root_budget and self.root_sync_remaining is not None else 180
        require(budget>0,'Cumulative per-root provider180s exhausted')
        started=time.time()
        try:
            with until(min(time.time()+budget,self.deadline-(60 if closeout else 600))):
                receipt=self.store.put(path,'mainline','EXT32-'+self.cid[:12]+'-'+generation,sha(path),maximum)
        finally:
            if root_budget and self.root_sync_remaining is not None:
                self.root_sync_remaining-=time.time()-started
        require(receipt['tier']=='PROVIDER_API_FULL_BYTE_SHA256_READBACK', 'No provider commit proof')
        write(ROOT/'provider_receipts'/(generation+'.json'),receipt)
        return receipt

    def get(self, reference, output):
        self.guard()
        require(not output.exists(),'No input overwrite')
        with until(min(time.time()+180,self.deadline-600)),output.open('xb') as stream:
            count=self.api.verify_bytes(reference['file_id'],reference['sha256'],reference['bytes'],stream)
        require(count==reference['bytes'] and sha(output)==reference['sha256'],'Provider input bytes differ')
        return dict(file_id=reference['file_id'],bytes=count,sha256=reference['sha256'],
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')

    def exchange(self, kind, root=None, pending=(), force=False):
        self.guard()
        self.sequence+=1
        request_id=kind+'_'+str(root if root is not None else self.sequence)
        request=message(dict(contract_id=self.cid,endpoint=self.auth['endpoint'],request_id=request_id,
            kind=kind,root=root,force_refresh=force,unit_seconds=1 if pending else 2400,
            sync_seconds=180,pending=list(pending),wall=time.time()))
        write(ROOT/'REQUEST.json',request,replace=True)
        self.state('WAIT_T1_'+kind)
        end=min(time.time()+180,self.deadline-600)
        response_path=Path('/content/m2_response_'+request_id+'.json')
        while time.time()<end:
            self.guard()
            if self.stop_new_work and not pending:raise BoundaryPause('Safe boundary pause')
            try:
                response=verify_message(read(response_path),self.cid,self.auth['endpoint'])
                require(response['request_id']==request_id and response['valid_until']>=time.time(), 'Stale response')
            except (OSError,ValueError,KeyError,json.JSONDecodeError):
                time.sleep(.5);continue
            write(ROOT/'t1_receipts'/(request_id+'.json'),response)
            if response.get('stop_new_work') and not pending:raise BoundaryPause('Safe boundary pause')
            require(response['t1']['decision']['sync_allowed'], 'T1 renewal/publication failed')
            if not pending:require(response['t1']['decision']['start_new_work'], 'T1 blocks new work')
            selected=response['t1']['selected']
            require(selected and selected['path']=='/content/m2_access_'+selected['sha256']+'.json',
                    'Invalid immutable credential slot')
            actual=short_credential(selected['path'],selected['sha256'],time.time()+(210 if pending else 2700))
            require(actual['expires_at_epoch']==selected['expires_at_epoch'],'Actual expiry/response differ')
            # Atomic in-process selection only after full candidate/readback response.
            self.selected=selected
            self.cost=response['cost']
            return response
        raise TimeoutError('Bounded T1 boundary admission')

    def child(self,args,name,maximum,native_root=None):
        self.guard()
        require(maximum>0,'No remaining owned-child budget')
        with (ROOT/(name+'.log')).open('x') as log:
            child=subprocess.Popen(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',
                         OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),start_new_session=True)
            self.active_child=child
            started=time.time();end=min(started+maximum,self.deadline-600)
            write(ROOT/'children'/(name+'.json'),dict(pid=child.pid,boot_id=self.boot_id,
                contract_id=self.cid,started_wall=started,deadline=end,native_root=native_root))
            try:
                while child.poll() is None:
                    self.guard();require(time.time()<end,'Owned child phase deadline:'+name)
                    if native_root is not None and time.time()>=started+1800:
                        marker=ROOT/'raw_work'/('root_'+str(native_root))/'UNIT_RESULT.json'
                        require(marker.exists() and marker.stat().st_mtime<=started+1800,
                                'Original native1800s boundary exceeded')
                        row=read(marker)
                        require(row['root']==native_root and row['source_contract']==self.cid,
                                'Native-ended marker identity differs')
                    time.sleep(.25)
            finally:
                if child.poll() is None:stop_owned_child(child)
                self.active_child=None
                write(ROOT/'children'/(name+'-exit.json'),dict(pid=child.pid,returncode=child.poll(),
                    exited_wall=time.time(),contract_id=self.cid,native_root=native_root))
        require(child.returncode==0,'Owned child failed:'+name)
        return started

    def install(self):
        self.state('SOURCE_ENVIRONMENT_RESTORE')
        require(sys.platform=='linux' and sys.version_info[:2]==(3,13), 'Frozen Linux CPython3.13')
        write(ROOT/'PROBE.json',dict(contract_id=self.cid,endpoint=self.auth['endpoint'],boot_id=self.boot_id))
        self.put(ROOT/'PROBE.json','bootstrap-probe',4096)
        source=ROOT/'science.tar';source_receipt=self.get(self.contract['science_ref'],source)
        unpack(source,ROOT/'science',32*1024**2)
        self.package=ROOT/'science/fixture_package'
        for relative,checksum in self.contract['production_assets'].items():
            path=self.package/relative;path.resolve().relative_to(self.package)
            require(sha(path)==checksum,'Production input drift')
        environment=ROOT/'environment.tar'
        env_receipt=self.get(self.contract['environment_ref'],environment)
        unpack(environment,ROOT/'wheels',128*1024**2)
        old=read(ROOT/'science/NATIVE_ENVIRONMENT_ARCHIVE.json')
        require(sha(ROOT/'wheels/manifest.json')==old['manifest_sha256'],'Frozen wheelhouse manifest drift')
        for asset in read(ROOT/'wheels/manifest.json')['assets']:
            path=ROOT/'wheels'/asset['path'];path.resolve().relative_to(ROOT/'wheels')
            require(path.stat().st_size==asset['bytes'] and sha(path)==asset['sha256'],'Wheelhouse input drift')
        self.child([sys.executable,'-m','venv','--without-pip',ROOT/'venv'],'venv',30)
        self.python=ROOT/'venv/bin/python'
        self.child([sys.executable,'-m','pip','--python',self.python,'install','--no-index','--require-hashes',
            '--find-links',ROOT/'wheels','-r',ROOT/'wheels/requirements.lock'],'install',90)
        self.child([sys.executable,'-m','pip','--python',self.python,'check'],'pip_check',20)
        if ctypes.util.find_library('OSMesa') is None:
            self.child(['apt-get','update','-qq'],'apt_index',45)
            self.child(['apt-get','install','-y','--no-install-recommends','libosmesa6'],'osmesa',45)
        history=ROOT/'HISTORY.json';shutil.copyfile(self.config['history_path'],history)
        require(sha(history)==self.contract['history_sha256'] and history.stat().st_size==self.contract['history_bytes'],'Full historical payload differs')
        self.put(history,'historical160',2*1024**2)
        self.history=read(history)
        require(len(self.history['rows'])==160,'Historical denominator drift')
        self.seen=set(self.history['initial_fingerprints'])
        for directory in ('raw_work','core_commits','audits'): (ROOT/directory).mkdir()
        self.child_config=dict(contract_path=self.config['contract_path'],package_path=str(self.package),
            gate_path=self.config['gate_path'],observation_contract_path=self.config['observation_contract_path'],
            qualification_output=str(ROOT/'qualification'),raw_work=str(ROOT/'raw_work'),
            core_commits=str(ROOT/'core_commits'),seen_path=str(ROOT/'SEEN.json'),
            auditor_path=self.config['auditor_path'])
        write(ROOT/'CHILD_CONFIG.json',self.child_config)
        write(ROOT/'ENVIRONMENT_RESTORED.json',dict(source=source_receipt,environment=env_receipt,
            native_qualification='NOT_YET_RUN',contract_id=self.cid))
        self.put(ROOT/'ENVIRONMENT_RESTORED.json','environment',8192)

    def qualify(self):
        self.guard()
        if self.stop_new_work:raise BoundaryPause('No qualification after requested pause')
        response=self.exchange('qualify',force=True)
        require(response['t1']['refresh_forced'] and response['t1']['refresh_completed'],
                'Actual forced master refresh not established on this VM')
        write(ROOT/'T1_PROBE.json',dict(contract_id=self.cid,endpoint=self.auth['endpoint'],
            refresh_forced=True,refresh_completed=True,private_readback_sha256=self.selected['sha256']))
        receipt=self.put(ROOT/'T1_PROBE.json','t1-qualification-probe',4096)
        write(ROOT/'T1_QUALIFICATION.json',dict(response=response,provider_probe=receipt,
            proof='Actual refresh/private immutable candidate readback/selection/provider call on this VM'))
        self.state('PRODUCTION_OBSERVATION_QUALIFICATION')
        self.child([self.python,'-B',self.config['child_path'],ROOT/'CHILD_CONFIG.json','qualify',
            min(time.time()+180,self.deadline-600)],'qualification',180)
        result=read(ROOT/'qualification/RESULT.json')
        require(result['status']=='PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION'
                and result['pending'] is None and result['contract_id']==self.contract['observation_contract']['contract_id']
                and result['charged']==self.contract['observation_contract']['native_caps']
                and result['public_api_calls']==self.contract['observation_contract']['public_api_caps'],
                'New source observation qualification failed')
        self.put(ROOT/'qualification/RESULT.json','source-qualification',65536)
        self.put(ROOT/'T1_QUALIFICATION.json','t1-qualification',65536)

    def collect(self):
        self.collection_started=time.time()
        total=self.contract['historical_raw_bytes']
        for unit in self.contract['collection_units']:
            self.guard()
            if self.stop_new_work:raise BoundaryPause('Safe root boundary pause')
            before=root_reservation(now=time.time(),collection_started=self.collection_started,
                lease_deadline=self.deadline,pending=self.pending,cost=self.cost)
            require(before=='ADMIT',before)
            response=self.exchange('root',root=unit['root'])
            admission=may_open(now=time.time(),collection_started=self.collection_started,
                lease_deadline=self.deadline,token_expiry=self.selected['expires_at_epoch'],pending=self.pending,cost=self.cost)
            require(admission=='ADMIT',admission)
            require(total+2*1024**3<=16*1024**3,'Aggregate old+new raw reservation cap')
            # The old local sealer temporarily holds directory/archive/copy.
            require(shutil.disk_usage(ROOT).free>=8*1024**3+3*2*1024**3,'Native raw peak plus floor reservation')
            root=str(unit['root']);write(ROOT/'SEEN.json',sorted(self.seen),replace=True)
            self.root_sync_remaining=180
            unit_path=ROOT/('UNIT_'+root+'.json');write(unit_path,unit)
            opened=dict(contract_id=self.cid,unit=unit,opened_wall=time.time(),no_replay=True)
            write(ROOT/('OPENED_'+root+'.json'),opened)
            self.opened.add(unit['root'])  # Ambiguous OPENED publication is never silently refunded.
            self.put(ROOT/('OPENED_'+root+'.json'),'root-'+root+'-opened',8192)
            self.state('COLLECT_'+root)
            require(may_open(now=time.time(),collection_started=self.collection_started,lease_deadline=self.deadline,
                token_expiry=self.selected['expires_at_epoch'],pending=self.pending,cost=self.cost)=='ADMIT',
                'Opening publication used remaining full-unit reservation')
            began=self.child([self.python,'-B',self.config['child_path'],ROOT/'CHILD_CONFIG.json','unit',unit_path],
                              'root-'+root,2400,native_root=unit['root'])
            core=read(ROOT/'core_commits'/('root_'+root+'.COMMITTED.json'))
            archive=ROOT/'core_commits'/core['archive']
            require(archive.name==core['archive'] and archive.stat().st_size==core['bytes']
                    and sha(archive)==core['sha256'] and core['bytes']<=2*1024**3,'Local producer seal differs')
            self.pending=[dict(id=root,created_epoch=archive.stat().st_mtime)];self.state('SYNC_'+root)
            until_sync=min(self.pending[0]['created_epoch']+180,self.deadline-600)
            # Root admission covered native+audit+sync. A late/expired token fails
            # closed and cannot start another root or extend this180s raw lag.
            short_credential(self.selected['path'],self.selected['sha256'],until_sync+30)
            sync_started=time.time()
            with until(until_sync):
                raw_receipt=self.put(archive,'root-'+root+'-raw',2*1024**3)
            sync_elapsed=time.time()-sync_started
            self.pending=[];self.state('AUDIT_RAW_CONFIRMED_'+root)
            native_marker=ROOT/'raw_work'/('root_'+root)/'UNIT_RESULT.json'
            audit_remaining=min(600,native_marker.stat().st_mtime+600+sync_elapsed-time.time())
            self.child([self.python,'-B',self.config['child_path'],ROOT/'CHILD_CONFIG.json','audit',archive,root,
                ROOT/'audits'/(root+'.json')],'audit-'+root,audit_remaining)
            audit=read(ROOT/'audits'/(root+'.json'));row=core['row']
            require(audit['root']==unit['root'] and audit['source_contract']==self.cid
                    and audit['original_status']==row['status'] and audit['label_qualified']==row['label_qualified'],
                    'Independent raw audit and producer disagree')
            commit=dict(contract_id=self.cid,unit=unit,row=row,raw_provider=raw_receipt,
                raw_audit=audit,producer_commit_sha256=sha(ROOT/'core_commits'/('root_'+root+'.COMMITTED.json')))
            commit_path=ROOT/('COMMITTED_'+root+'.json');write(commit_path,commit)
            self.put(commit_path,'root-'+root+'-commit',2*1024**2)
            self.committed[unit['root']]=commit
            self.root_sync_remaining=None
            total+=core['bytes']
            if row.get('initial_fingerprint'):self.seen.add(row['initial_fingerprint'])
            self.state('ROOT_COMMITTED_'+root)
            require(row['status']!='UNKNOWN','UNKNOWN unit committed for quarantine; stop cohort')

    def salvage(self):
        records={}
        for root in sorted(self.opened-set(self.committed)):
            folder=ROOT/'raw_work'/('root_'+str(root))
            snapshots={}
            for name in ['NATIVE_BUDGET.json','UNIT_RESULT.json']:
                try:snapshots[name]=read(folder/name)
                except (OSError,ValueError):snapshots[name]='UNKNOWN_OR_ABSENT'
            records[str(root)]=dict(native_snapshots=snapshots,raw_prefix_provider='NOT_CONFIRMED')
            path=ROOT/('PARTIAL_NATIVE_'+str(root)+'.json')
            write(path,dict(root=root,contract_id=self.cid,**records[str(root)]))
            try:
                existing=ROOT/'provider_receipts'/('root-'+str(root)+'-raw.json')
                if existing.exists():
                    records[str(root)]['raw_prefix_provider']=read(existing)
                    continue  # Confirmed raw needs no second full-prefix upload.
                if folder.exists() and self.root_sync_remaining is not None and self.root_sync_remaining>0:
                    # Retained native child is already gone. Preserve its actual
                    # closed prefix once; never rerun or pretend it is qualified.
                    members=[p for p in folder.rglob('*') if p.is_file() and not p.is_symlink()]
                    require(sum(p.stat().st_size for p in members)+1024**2<=2*1024**3,'Partial root cap')
                    archive=ROOT/('QUARANTINE_'+str(root)+'.tar')
                    with until(min(time.time()+60,self.deadline-120)),tarfile.open(archive,'x') as tar:
                        for member in members:tar.add(member,arcname=member.relative_to(folder).as_posix(),recursive=False)
                    require(archive.stat().st_size<=2*1024**3,'Partial archive cap')
                    records[str(root)]['raw_prefix_provider']=self.put(archive,'root-'+str(root)+'-quarantine',
                                                                     2*1024**3,closeout=True)
            except BaseException as exc:records[str(root)]['salvage_error_type']=type(exc).__name__
        return records

    def close(self,error):
        if self.active_child is not None and self.active_child.poll() is None:stop_owned_child(self.active_child)
        unknown_records=self.salvage()
        rows=list(self.history['rows']) if hasattr(self,'history') else list(self.contract['historical_rows_fallback'])
        for unit in self.contract['collection_units']:
            if unit['root'] in self.committed:row=self.committed[unit['root']]['row']
            else:row=dict(unit,status='UNKNOWN' if unit['root'] in self.opened else 'NOT_RUN',
                          label_qualified=False,source_contract=self.cid,no_replay=True)
            rows.append(row)
        require(len(rows)==192,'Full registered denominator required')
        result=dict(contract_id=self.cid,all32_attempted_and_audited=(len(self.committed)==32 and not self.pending and not unknown_records and error is None),dataset_admission='PENDING_OFFLINE_FULL_AUDIT' if len(self.committed)==32 and not self.pending and not unknown_records and error is None else 'INCOMPLETE_NOT_ADMITTED',status='CLOSED_NEW32_DISPOSITIONS' if error is None else
                    ('PAUSED_AT_SAFE_ROOT_BOUNDARY_RELEASED' if error=='BoundaryPause' else 'CLOSED_BOUNDED_OR_FAILED'),
            error_type=error,last_phase=self.phase,units=rows,registered=192,outcomes=dict(Counter(row['status'] for row in rows)),
            opened_new=len(self.opened),committed_new=len(self.committed),pending=self.pending,
            unknown_native_costs_and_salvage=unknown_records,
            formal_updates=0,dataset_export='NOT_RUN',completed_wall=time.time())
        write(ROOT/'RESULT.json',result)
        write(ROOT/'OWNER_EXIT.json',dict(pid=os.getpid(),boot_id=self.boot_id,contract_id=self.cid,
                                         status=result['status'],exited_wall=time.time()))
        try:
            archive=ROOT/'FINAL_EVIDENCE.tar'
            files=[ROOT/'RESULT.json',ROOT/'OWNER_EXIT.json',ROOT/'OWNER.json']
            files += [ROOT/name for name in ['ENVIRONMENT_RESTORED.json','T1_QUALIFICATION.json'] if (ROOT/name).exists()]
            files += list((ROOT/'provider_receipts').glob('*.json'))
            files += list((ROOT/'t1_receipts').glob('*.json'))
            files += list((ROOT/'children').glob('*.json'))
            files += list(ROOT.glob('PARTIAL_NATIVE_*.json'))
            if (ROOT/'qualification').exists():files += list((ROOT/'qualification').glob('*.json'))
            with tarfile.open(archive,'x') as tar:
                for path in files:tar.add(path,arcname=path.relative_to(ROOT).as_posix(),recursive=False)
            require(archive.stat().st_size<=8*1024**2,'Small final evidence cap')
            receipt=self.put(archive,'final-evidence',8*1024**2,closeout=True,root_budget=False)
            write(ROOT/'FINAL_PROVIDER_RECEIPT.json',receipt)
        except BaseException as exc:
            write(ROOT/'FINAL_PERSISTENCE_ERROR.json',dict(error_type=type(exc).__name__,unconfirmed=True))
        print(json.dumps(dict(status=result['status'],opened_new=len(self.opened),committed_new=len(self.committed),
                              error_type=error)),flush=True)


def main(config_path):
    config=read(config_path)
    require(sha(config_path)==os.environ['M2_CONFIG_SHA256'],'Deployment config identity differs')
    collector=None
    error=None
    try:
        collector=Collector(config)
        collector.install();collector.qualify();collector.collect()
    except BaseException as exc:error=type(exc).__name__
    finally:
        try:
            if collector is not None:collector.close(error)
            else:
                ROOT.mkdir(parents=True,exist_ok=True)
                contract=read(config['contract_path'])
                rows=list(contract['historical_rows_fallback'])+[dict(u,status='NOT_RUN',label_qualified=False)
                                                               for u in contract['collection_units']]
                write(ROOT/'RESULT.json',dict(status='PRE_NATIVE_BOOTSTRAP_FAILURE',error_type=error,
                    contract_id=contract['contract_id'],registered=192,units=rows,opened_new=0,committed_new=0,
                    formal_updates=0,historical_payload_sha256=contract['history_sha256']))
                write(ROOT/'OWNER_EXIT.json',dict(status='PRE_NATIVE_BOOTSTRAP_FAILURE',exited_wall=time.time(),
                                                  contract_id=contract['contract_id'],pid=os.getpid()))

        finally:
            ROOT.mkdir(parents=True,exist_ok=True)
            contract=read(config['contract_path'])
            write(ROOT/'TERMINAL.json',dict(contract_id=contract['contract_id'],wall=time.time(),
                result_recorded=(ROOT/'RESULT.json').exists(),provider_commit_recorded=(ROOT/'FINAL_PROVIDER_RECEIPT.json').exists(),
                closeout_error_recorded=(ROOT/'FINAL_PERSISTENCE_ERROR.json').exists()))


if __name__=='__main__':main(sys.argv[1])

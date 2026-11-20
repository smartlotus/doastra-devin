"""Offline evidence closeout; no target imports or network."""
from pathlib import Path
import hashlib,json,shutil,zipfile,ast
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/b1_second_task_20261028/smol_cpu050'
CODE=Path(__file__).parent
RUN=ROOT/'.runtime/smol_cpu050'
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def dump(n,d): (OUT/n).write_text(json.dumps(d,indent=2)+'\n',encoding='utf8')
d=json.loads((OUT/'DOWNLOAD.json').read_text())
assert d['status']=='STOPPED' and len(d['attempts'])==4
assert d['network_charge_bytes']==44079001
assert d['elapsed_seconds']<300
for r in d['verified']:
    p=ROOT/r['path']; assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
    with zipfile.ZipFile(p) as z: assert sum(i.file_size for i in z.infolist())==r['zip_expanded_bytes']
p=RUN/'wheels/transformers-4.57.6-py3-none-any.whl'
sources=[]
with zipfile.ZipFile(p) as z:
    for n in ['transformers/models/smolvlm/modeling_smolvlm.py','transformers/processing_utils.py','transformers/audio_utils.py','transformers/image_utils.py','transformers/utils/import_utils.py']:
        raw=z.read(n); txt=raw.decode(); tree=ast.parse(txt)
        imports=[dict(line=v.lineno,text=ast.get_source_segment(txt,v)) for v in ast.walk(tree) if isinstance(v,(ast.Import,ast.ImportFrom))]
        sources.append(dict(path=n,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),imports=imports))
dump('LAZY_INSPECTION.json',dict(wheel_sha256=sha(p),sources=sources,scope='Static selected source only. Imports include conditional/deferred nodes, not an execution trace.',findings=['modeling_smolvlm imports processing_utils.Unpack at module scope.','processing_utils imports audio_utils, image_utils, video_utils and chat_template_utils at module scope.','audio_utils conditionally imports soundfile and librosa based on availability; the librosa branch also imports soxr. Optional host installation may therefore activate extra dependencies.','image_utils conditionally imports PIL and torchvision transforms.'],unknowns=['No actual target import or native ABI execution.','Remaining20 candidate wheels not verified; total expanded bytes and install staging upper bound unknown.','Requested extras closure remains unknown: fsspec[http] wheel not obtained.','Full third-party lazy execution closure and availability-dependent host paths remain unknown.']))
original=ROOT/'research/b1_second_task_20261028/smol_cpu047/probe.py'
probe=original.read_text().replace('new047','new050').replace('New047','New050').replace('smol_cpu047','smol_cpu050')
(CODE/'probe.py').write_text(probe,encoding='utf8')
assert [ast.dump(x) for x in ast.walk(ast.parse(original.read_text())) if isinstance(x,ast.Assert)]==[ast.dump(x) for x in ast.walk(ast.parse(probe)) if isinstance(x,ast.Assert)]
dump('VERIFICATION.json',dict(downloaded_wheel_hashes='PASS',download_bounds='PASS',historical047_four_requests='FAIL_PRESERVED',probe_assertions_ast_identical='PASS',native_ops='NOT_RUN',pyarrow='NOT_RUN',config_11_4_H16_H4_identity='NOT_RUN',processor_tokenizer='NOT_RUN',policy_class_import='NOT_RUN',installation_attempts=0,download_stderr_capture='PARTIAL_FAILURE: accelerate first attempt stderr lost to UTF-8 reader thread decode error; returncode56 and stdout8268 retained',original_probe_sha256=sha(original),new_probe_sha256=sha(CODE/'probe.py')))
dump('RUNTIME_SHA256.json',dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(RUN.rglob('*')) if p.is_file()]))
for _ in range(4):
    files=[p for base in (CODE,OUT,RUN) for p in base.rglob('*') if p.is_file()]
    logical=sum(p.stat().st_size for p in files);rounded=sum(((p.stat().st_size+4095)//4096)*4096 for p in files)
    budget=dict(original_limit_bytes=536870912,inherited_remaining_bytes=491366903,inherited_charge_bytes=45504009,new_network_charged_upper_bytes=44079001,new_disk_logical_bytes=logical,new_disk_cluster_rounded_estimate_bytes=rounded,remaining_conservative_bytes=491366903-44079001-rounded,new_network_remaining_bytes=89128960-44079001,remaining_unobtained_candidate_wheel_bytes=82794529-11993498-374909,zip_verified_expanded_bytes=53885945,complete_candidate_expansion_bytes=None,install_temporary_space_bound_bytes=None,installation_bytes=0,installation_attempts=0,root_output_reserve_bytes=36450000,disk_floor_bytes=3221225472,observed_free_bytes=shutil.disk_usage('C:/').free,note='Failures charged entire expected artifact size plus one byte. Payload bound excludes unmeasured network protocol overhead. Partial files retained. Cluster rounding is estimate, not measured physical allocation.')
    assert budget['remaining_conservative_bytes']>0 and budget['observed_free_bytes']>=3221225472+36450000
    dump('BUDGET.json',budget)
    dump('DELIVERY_SHA256.json',dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for base in (CODE,OUT) for p in sorted(base.rglob('*')) if p.is_file() and p.name!='DELIVERY_SHA256.json'],excluded=['.runtime/smol_cpu050 (all wheel/partial files; locally retained)','all old environments and wheel sources']))
print(json.dumps(budget,indent=2))

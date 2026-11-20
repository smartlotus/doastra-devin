"""Build an additive prospective source packet; old frozen source stays intact."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).parent
BASE = HERE.parent
OLD_PREFIX = '3bba7d0ae02148c67de70af939bf7567301e36f7f4f3f679a4846ba91c58dffa'
NEW_PREFIX = '5cdc7f95305f6bb34d89733c8d40f6d5e1044686f352314a6f7b4435c1755c16'
OLD_REVISION = 'e9c1c3ec7ec0d452af9b982785ebfd3d6167c79869fabb8be29137c0f2cd1fcc'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def replace(raw, old, new):
    if raw.count(old) != 1: raise ValueError('Expected exactly one source expression: '+old)
    return raw.replace(old, new)
def write(path, raw):
    with Path(path).open('xb') as out: out.write(raw)

BINDING = '''
@contextmanager
def prefix_binding():
    # Additional admitted runtime source, like the existing mailbox/timing binding.
    # All original on-disk source validators still execute unchanged.
    import ast
    from research.act_time_mix_20261021.formal_v1 import prefix
    candidate = Path(__file__).with_name('prefix_prospective.py')
    if sha(prefix.__file__) != OLD_PREFIX or sha(candidate) != NEW_PREFIX:
        raise ValueError('Exact old and prospective prefix source required')
    old = Path(prefix.__file__).read_bytes()
    if old.count(OLD_EXPRESSION) != 1 or candidate.read_bytes() != old.replace(OLD_EXPRESSION, NEW_EXPRESSION):
        raise ValueError('Only the admitted publication expression may differ')
    saved = prefix.run
    if saved.__code__.co_filename != prefix.__file__:
        raise ValueError('Original prefix function already replaced')
    function = next(n for n in ast.parse(candidate.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'run')
    namespace = dict(prefix.__dict__)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(candidate), 'exec'), namespace)
    prefix.run = namespace['run']
    try: yield
    finally: prefix.run = saved

'''

def build(output):
    output = Path(output).resolve(); output.relative_to(ROOT)
    if output != (HERE/'source').resolve(): raise ValueError('Exact new source directory required')
    output.mkdir(parents=True, exist_ok=False)
    packet = ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/MX_EXECUTION_PACKET.tar'
    if sha(packet) != '3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9':
        raise ValueError('Original packet010 changed')
    prospective = BASE/'launch007_repair001/prefix_prospective.py'
    if sha(prospective) != NEW_PREFIX: raise ValueError('Reviewed candidate changed')
    previous = BASE/'profile_binding001/continuation002/entry.py'
    if sha(previous) != '3937dd62b8f3741bc8a49f1fbac1b12874d9ed7ec681776e47ac45c82bfc6c9e':
        raise ValueError('Original continuation changed')
    original_revision = BASE/'profile_binding001/continuation003/runtime.py'
    if sha(original_revision) != OLD_REVISION: raise ValueError('Original revision changed')
    revision = original_revision.read_text(encoding='utf-8')
    revision = replace(revision, "continuation003'", "continuation008'")
    revision = replace(revision, "schema='mx.operational-envelope003'", "schema='mx.operational-envelope008-prefix-publication'")
    revision = replace(revision, 'root explicit continuation003 operational revision', 'root explicit continuation008 prefix publication revision')
    revision = replace(revision, "PREVIOUS=", "OLD_PREFIX="+repr(OLD_PREFIX)+"\nNEW_PREFIX="+repr(NEW_PREFIX)+"\nOLD_EXPRESSION=b\"'PREFIX-'+item.relative_to(directory).as_posix().replace('/','-')\"\nNEW_EXPRESSION=b\"'PREFIX-'+digest(item.relative_to(directory).as_posix())\"\nPREVIOUS=")
    revision = replace(revision, '    measured_profile_pass=False)', "    prefix_original_sha256=OLD_PREFIX,prefix_prospective_sha256=NEW_PREFIX,\n    prior_attempt='MX007_FAILED_NO_AUTOMATIC_REPLAY',\n    prior_consumed=dict(controls=49,physics=2450,renders=6,updates=0,episodes=0),\n    measured_profile_pass=False)")
    revision = replace(revision, '\ndef worker(config,digest):', BINDING+'\ndef worker(config,digest):')
    revision = replace(revision, '    with timing():return original.worker(config,digest)', '    with timing(), prefix_binding():return original.worker(config,digest)')
    revision = replace(revision, "        old['operational_revision']=values['operational_revision']", "        candidate=Path(__file__).with_name('prefix_prospective.py')\n        if sha(candidate)!=NEW_PREFIX:raise ValueError('Prospective prefix changed')\n        with target.with_name('prefix_prospective.py').open('xb') as out:out.write(candidate.read_bytes())\n        old['operational_revision']=values['operational_revision']")
    revision = revision.replace('RUNTIME_OPERATIONAL003.json','RUNTIME_OPERATIONAL008.json')
    compile(revision, 'continuation008.py', 'exec')
    write(output/'continuation008.py', revision.encode())
    for name, source in [('packet010.tar.bin',packet),('continuation002.py',previous),('prefix_prospective.py',prospective)]:
        with (output/name).open('xb') as dest, source.open('rb') as src: shutil.copyfileobj(src,dest)
    job = (BASE/'launch004/job.py').read_text(encoding='utf-8')
    if sha(BASE/'launch004/job.py') != '49786d157ae7a2ce949f64824545e6060428a7dda2f6df7c7f025a23cccf1472':
        raise ValueError('Original job changed')
    job = replace(job, OLD_REVISION, sha(output/'continuation008.py'))
    write(output/'job.py',job.encode())
    files = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(output.iterdir())}
    packet_info = dict(schema='mx.prospective-source-packet008',files=files,
        base_packet_unchanged=True,original_validators_unchanged=True,provider_calls=0,
        science=dict(updates=500,episodes=24,provider_seconds=4800,worker_seconds=2400,
                     publication_seconds=600,drain_seconds=600),
        prior007=dict(status='FAILED_NO_AUTOMATIC_REPLAY',controls=49,physics=2450,renders=6,updates=0,episodes=0))
    write(output/'SOURCE_PACKET.json',(json.dumps(packet_info,indent=2)+'\n').encode())
    launch = (BASE/'launch006_queue_compat/launch.py').read_text(encoding='utf-8')
    launch = replace(launch,'ORIGINAL=HERE.parent/"launch004"','ORIGINAL=HERE/"source"')
    launch = replace(launch,"'continuation003.py':'"+OLD_REVISION+"'", "'continuation008.py':"+repr(sha(output/'continuation008.py'))+",'prefix_prospective.py':"+repr(NEW_PREFIX))
    launch = launch.replace("base+'/continuation003.py'", "base+'/continuation008.py'")
    launch = launch.replace('Exact source quartet required', 'Exact prospective source packet008 required')
    compile(launch, 'launch.py', 'exec')
    # This module is imported from the explicit new directory, preserving __file__ binding.
    write(HERE/'launch.py',launch.encode())
    return packet_info

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(HERE/'source'))
    args=parser.parse_args();print(json.dumps(build(args.output),indent=2))

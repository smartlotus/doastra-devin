"""Verify/stage the Can source packet offline; never dispatch an experiment.

Staging keeps contracts under reference/, never at NATIVE_CONTRACT.json.
The root coordinator must integrate the shared Kaggle lifecycle and private
access interface before the original supervisor may be admitted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import tarfile
from prepare import safe, read, sha


def verify(package):
    package = Path(package)
    manifest = read(package / 'MEMBERS.json')
    with tarfile.open(package / 'CAN_SOURCE_EVIDENCE.tar') as tf:
        members = tf.getmembers()
        if len(members) != len(manifest) or {m.name for m in members} != set(manifest):
            raise ValueError('Archive member set differs')
        for member in members:
            safe(package, member.name)
            if not member.isfile():
                raise ValueError('Only regular source/evidence files allowed')
            raw = tf.extractfile(member).read()
            ref = manifest[member.name]
            if len(raw) != ref['bytes'] or hashlib.sha256(raw).hexdigest() != ref['sha256']:
                raise ValueError('Archive bytes differ: ' + member.name)
    return manifest


def stage(package, destination):
    manifest = verify(package)
    destination = Path(destination).resolve()
    # Local development writes are scoped to the assigned report directory.
    root = Path(__file__).resolve().parents[2]
    destination.relative_to((root / 'reports/can_kaggle_20261026').resolve())
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(Path(package) / 'CAN_SOURCE_EVIDENCE.tar') as tf:
        for name in manifest:
            target = safe(destination, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(tf.extractfile(name).read())
            if sha(target) != manifest[name]['sha256']:
                raise ValueError('Staged bytes differ')
    return destination


def preflight(package):
    manifest = verify(package)
    plan = read(Path(package) / 'DEPLOYMENT_PLAN.json')
    return dict(source_integrity='PASS', files=len(manifest),
                environment_observation=dict(system=platform.system(), python=platform.python_version()),
                original_python_family_present=platform.system() == 'Linux' and sys.version_info[:2] == (3, 13),
                native_dispatch_allowed=False, optimizer_dispatch_allowed=False,
                consumed_qualification_remaining_updates=0, blockers=plan['blockers'],
                native_argv_template=plan['original_native_entry']['supervisor_argv'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--stage', type=Path)
    args = parser.parse_args()
    result = preflight(args.package)
    if args.stage:
        result['staged'] = str(stage(args.package, args.stage))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

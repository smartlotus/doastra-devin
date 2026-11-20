"""Proof that revision002 changed nothing in the existing Objective017 tree.

Three independent layers, so the claim does not rest on a self-issued record:

* ``FROZEN_TREE_BASELINE.json`` — every file of ``research/b1_objective017_deployment``
  outside ``revision002`` plus attempt 001's closed journal, hashed and stamped at
  the moment revision002 was authored;
* hashes published by earlier reports
  (``reports/b1_objective017_deployment/host091/RESULT.json`` ``files_sha256``,
  ``reports/project_status_20261028/b1_objective017_deployment/PACKET_RECEIPT.json``
  ``source_members``) and the test count recorded in
  ``reports/project_status_20261029/continuation093/B1_ROOT_VERIFICATION.json``
  (that file records a command and ``tests_run``, not file hashes, so the count
  is re-collected here rather than compared as a hash);
* attempt 001's journal binding, which still names the original frozen kernel.

Run with ``--record`` only to (re)create the baseline; recording refuses to
rewrite an existing entry with a different hash, so it cannot launder a change.
"""
import hashlib
import json
import os
from pathlib import Path
import unittest
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
TREE = ROOT/'research/b1_objective017_deployment'
REVISION = TREE/'revision002'
JOURNAL = ROOT/'.runtime/b1_objective017_deployment/host091/objective017-pair001'
BASELINE = REVISION/'FROZEN_TREE_BASELINE.json'
HOST091_RECORD = ROOT/'reports/b1_objective017_deployment/host091/RESULT.json'
PACKET_RECORD = ROOT/'reports/project_status_20261028/b1_objective017_deployment/PACKET_RECEIPT.json'
ROOT_VERIFICATION = ROOT/'reports/project_status_20261029/continuation093/B1_ROOT_VERIFICATION.json'
ORIGINAL_FROZEN_KERNEL = 'lotus30/doastra-b1-objective017-pair001'
ORIGINAL_PAIR001_NOTEBOOK_SHA = ('b48bf29d54cb878093c1ac99e10b8e25645439f1813a7c86'
                                 'cd243d75bf70cf07')


def identity(path):
    raw = path.read_bytes()
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw),
            'mtime_utc': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            .isoformat(timespec='seconds')}


def live_tree():
    found = {}
    for folder, dirs, files in os.walk(TREE):
        current = Path(folder)
        dirs[:] = [d for d in dirs if d not in ('__pycache__', 'revision002')
                   and not (current == TREE and d == 'revision002')]
        for name in files:
            path = current/name
            found[path.relative_to(ROOT).as_posix()] = identity(path)
    return found


def live_journal():
    return {(JOURNAL/name).relative_to(ROOT).as_posix(): identity(JOURNAL/name)
            for name in sorted(p.name for p in JOURNAL.iterdir())
            if (JOURNAL/name).is_file()}


def record():
    """Write the baseline; never silently replaces a recorded hash."""
    existing = {}
    if BASELINE.exists():
        existing = json.loads(BASELINE.read_bytes())['files']
    published = set(json.loads(HOST091_RECORD.read_bytes())['files_sha256'])
    files = {}
    changed = []
    for name, value in {**live_tree(), **live_journal()}.items():
        if name in existing and existing[name]['sha256'] != value['sha256']:
            changed.append(name)
        files[name] = {**value, 'externally_recorded_hash': name in published}
    if changed:
        raise ValueError('Baseline would overwrite existing identities: ' + ', '.join(sorted(changed)))
    payload = {'schema': 'doastra.b1.objective017.revision002.frozen-tree-baseline.v1',
               'recorded_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
               'recorded_by': ('.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe -B -m '
                               'research.b1_objective017_deployment.revision002.test_tree_unmodified'
                               ' --record'),
               'provider_calls': 0,
               'external_records': {
                   'host091_files_sha256': json.loads(HOST091_RECORD.read_bytes())['files_sha256'],
                   'root_verification_tests_run': json.loads(ROOT_VERIFICATION.read_bytes())['tests_run'],
                   'attempt_001_binding': {
                       'kernel_ref': ORIGINAL_FROZEN_KERNEL,
                       'notebook_sha256': ORIGINAL_PAIR001_NOTEBOOK_SHA}},
               'scope': ('every file under research/b1_objective017_deployment except revision002, '
                         'plus the closed attempt 001 host journal under .runtime'),
               'invariant': ('attempt 001 is a consumed transaction; its kernel_ref, notebook hash '
                             'and budget binding must keep pointing at the original frozen values'),
               'files': files}
    BASELINE.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return payload


class TreeUnmodifiedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = json.loads(BASELINE.read_bytes())

    def test_baseline_covers_the_whole_existing_tree(self):
        live = {**live_tree(), **live_journal()}
        self.assertEqual(set(live), set(self.baseline['files']),
                         'a file appeared in or left the existing tree')

    def test_recorded_hashes_are_unchanged(self):
        drifted = {name: (self.baseline['files'][name]['sha256'], live['sha256'])
                   for name, live in {**live_tree(), **live_journal()}.items()
                   if self.baseline['files'].get(name, {}).get('sha256') != live['sha256']}
        self.assertEqual(drifted, {}, 'revision002 must not modify existing files')

    def test_no_existing_file_was_touched_after_the_baseline(self):
        deadline = datetime.fromisoformat(self.baseline['recorded_at_utc']).timestamp()
        touched = [name for name, value in live_tree().items() if value['bytes']
                   and datetime.fromisoformat(value['mtime_utc']).timestamp() > deadline + 1]
        self.assertEqual(touched, [], 'existing source mtimes moved')

    def test_host091_matches_the_hash_record_published_with_its_report(self):
        recorded = json.loads(HOST091_RECORD.read_bytes())['files_sha256']
        for name, expected in recorded.items():
            if not (ROOT/name).exists():
                continue
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), expected, name)

    def test_packet_frozen_research_sources_are_unchanged(self):
        members = json.loads(PACKET_RECORD.read_bytes())['source_members']
        checked = 0
        for name, expected in members.items():
            candidate = ROOT/'research'/name.removeprefix('research/')
            if name.startswith('research/') and candidate.is_file():
                self.assertEqual(hashlib.sha256(candidate.read_bytes()).hexdigest(), expected, name)
                checked += 1
        self.assertGreaterEqual(checked, 15, 'expected the frozen pair sources on disk')

    def test_attempt_001_binding_still_names_the_original_frozen_constant(self):
        binding = json.loads((JOURNAL/'HOST_BINDING.json').read_bytes())
        intent = json.loads((JOURNAL/'INTENT.json').read_bytes())
        state = json.loads((JOURNAL/'STATE.json').read_bytes())
        self.assertEqual(binding['kernel_ref'], ORIGINAL_FROZEN_KERNEL)
        self.assertEqual(intent['kernel_ref'], ORIGINAL_FROZEN_KERNEL)
        self.assertEqual(state['kernel_ref'], ORIGINAL_FROZEN_KERNEL)
        self.assertEqual(binding['notebook_sha256'], ORIGINAL_PAIR001_NOTEBOOK_SHA)
        self.assertEqual(state['budget_seconds'], 2400)
        self.assertIs(state['automatic_replay'], False)
        from research.b1_objective017_deployment import request as request001
        from research.b1_objective017_deployment.revision002 import host002, request002
        self.assertEqual(request001.KERNEL, ORIGINAL_FROZEN_KERNEL)
        self.assertEqual(host002.request001.KERNEL, ORIGINAL_FROZEN_KERNEL)
        self.assertNotEqual(request002.KERNEL, ORIGINAL_FROZEN_KERNEL)
        self.assertFalse((JOURNAL.parent/'STOP').exists())

    def test_root_verification_recorded_test_count_still_collected(self):
        recorded = json.loads(ROOT_VERIFICATION.read_bytes())
        loader = unittest.TestLoader()
        collected = loader.loadTestsFromNames(
            ['research.b1_objective017_deployment.host091.test_host',
             'research.b1_objective017_deployment.test_readback']).countTestCases()
        self.assertEqual(collected, recorded['tests_run'], recorded['command'])
        self.assertEqual(collected, 18)

    def test_revision002_wrote_only_inside_its_own_two_directories(self):
        allowed = {REVISION.as_posix(), (ROOT/'reports/project_status_20261029/revision002').as_posix()}
        # Scope the sweep to the closure this revision must not touch. Walking all of
        # research/ made this witness assert that no other work line wrote anything
        # after its baseline, which is false by design: the single-conversation
        # workflow runs the B2, ACT and Smol lines concurrently, and their commits were
        # tripping this test as if they were tampering. Coverage over the frozen B1
        # source closure is unchanged.
        roots = [ROOT/'research/b1_objective017_deployment',
                 ROOT/'research/b1_objective_pair_20261028']
        recent = []
        for root in roots:
            for folder, dirs, files in os.walk(root):
                dirs[:] = [d for d in dirs if d != '__pycache__']
                current = Path(folder)
                if current.as_posix() in allowed:
                    continue
                for name in files:
                    path = current/name
                    if path.stat().st_mtime > datetime.fromisoformat(
                            self.baseline['recorded_at_utc']).timestamp():
                        recent.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(recent, [], 'frozen B1 sources were written after the baseline')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    arguments, remaining = parser.parse_known_args()
    if arguments.record:
        payload = record()
        print(json.dumps({'recorded_at_utc': payload['recorded_at_utc'],
                          'files': len(payload['files'])}))
    else:
        unittest.main(argv=['revision002.test_tree_unmodified'] + remaining)

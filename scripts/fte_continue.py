"""Verify reset-screen repair and register it without rewriting frozen runs."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--register-repair', action='store_true')
    args = parser.parse_args()
    proof = ROOT / 'reports/fte_launch_audit_20261008/RESET_REPAIR_VERIFICATION.json'
    if not args.register_repair:
        from spatial.backend import RealBackend
        from research.skill_recovery.rollout import materialize_dev_resets
        backend = RealBackend('cpu')
        try:
            resets = materialize_dev_resets(backend, count=20)
            assert len(resets['resets']) == 20
            assert all(row['block_other_contacts'] > 0 for row in resets['resets'])
            common.write_json(proof, {'status': 'PASS', 'resets': resets,
                              'scope': 'real simulator reset screening, no policy rollout'})
            print('Real 20-reset screen PASS')
        finally:
            backend.close()
        return
    if common.read_json(proof)['status'] != 'PASS':
        raise SystemExit('reset proof not PASS')
    import xml.etree.ElementTree as ET
    tests = ROOT / 'reports/fte_launch_audit_20261008/tests_continuation_final.xml'
    tree = ET.parse(tests)
    if any(int(node.get('failures', '0')) or int(node.get('errors', '0'))
           for node in tree.iter('testsuite')):
        raise SystemExit('related regression tests failed')
    commit = __import__('subprocess').check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    verification = ROOT / f'reports/fte_launch_audit_20261008/CONTINUATION_VERIFICATION_{commit[:12]}.json'
    common.write_json(verification, {'status': 'PASS', 'reset_proof': str(proof),
                     'reset_sha256': common.sha256_file(proof), 'tests': str(tests),
                     'tests_sha256': common.sha256_file(tests),
                     'followup_tests': str(ROOT / 'reports/fte_launch_audit_20261008/tests_followup_final.xml'),
                     'followup_tests_sha256': common.sha256_file(ROOT / 'reports/fte_launch_audit_20261008/tests_followup_final.xml'),
                     'code_commit': commit})
    for name in ('fte_chain_20261007', 'fte_bridge_20261007', 'fte_bridge_20261007_dev'):
        run = ROOT / 'runs' / name
        revision = common.append_runtime_repair(run,
            reason='Development reset screen excluded resting table contacts; '
                   'repair counts only block/end-effector contact and preserves all prior work.',
            user_authorization='2026-10-08 user: continue launch and execute the complete plan',
            verification_file=verification)
        print(f'Recorded repair: {revision}')


if __name__ == '__main__':
    main()

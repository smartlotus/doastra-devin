"""Run bounded CPU adapter tests and save exact local evidence, no launch."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'reports/b1_second_task_20261028/smol_adapter041'
SOURCES = [
    'research/b1_formal30_20261024/cubeplace_unit/adapter.py',
    'research/b1_formal30_20261024/cubeplace_unit/vendor_data.py',
    'research/b1_formal30_20261024/cubeplace_unit/control_memory.py',
    'research/pusht_formal_act_20261024/portable_unit/manifest.py',
    'research/smolvla_repair_20261018/core.py',
    'research/b1_fresh_dataset_20261021/fresh.py',
    'extensions/manipulation_lab/src/manipulation_lab/env.py',
    'extensions/manipulation_lab/src/manipulation_lab/specs.py',
    'reports/project_status_20261028/comparison040/inputs/REPORT.md',
    '.runtime/b1_remaining_20261024/integration003/package/evidence/STATS.json',
    '.runtime/b1_remaining_20261024/integration003/package/evidence/BASE30_IDS.json',
    '.runtime/b1_remaining_20261024/integration003/package/evidence/TRANSFORM_RESULT.json',
]


def record(relative):
    data = (ROOT / relative).read_bytes()
    return dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before = [record(p) for p in SOURCES]
    command = [sys.executable, '-B', '-m', 'research.b1_second_task_20261028.smol_adapter041.test_adapter']
    result = subprocess.run(command, cwd=ROOT, capture_output=True)
    (OUT / 'TEST_LOG.txt').write_bytes(result.stdout + result.stderr)
    after = [record(p) for p in SOURCES]
    unchanged = before == after
    evidence = dict(observed_utc=datetime.now(timezone.utc).isoformat(), command=command,
        exit_code=result.returncode, source_unchanged_during_tests=unchanged,
        test_scope='Synthetic 30-train/1-validation reader fixture; no real120 raw admission',
        real_model_forward=False, real_lerobot_configuration=False,
        real_small_action_qualification=False, training=False, simulation=False,
        sources=after, test_log=record('reports/b1_second_task_20261028/smol_adapter041/TEST_LOG.txt'))
    (OUT / 'VERIFICATION.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf8')
    print(json.dumps(dict(exit_code=result.returncode, source_unchanged=unchanged,
                         evidence=str(OUT / 'VERIFICATION.json'))))
    return result.returncode if unchanged else 1


if __name__ == '__main__':
    raise SystemExit(main())

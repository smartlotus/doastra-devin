# Exact commands — CubePlace D1, Stage04

All commands run from the CubePlace task root. Nothing here was executed against a GPU; only the
marked CPU commands were run in this session.

```
cd C:/Users/28389/Desktop/doastraforgpt/extensions/manipulation_lab
```

## 1. Read-only status (safe, no state written)

```bash
# attempt record as it grows (the r1 driver rewrites this file on every event)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -c "import json,pathlib;e=json.loads(pathlib.Path('reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json').read_text(encoding='utf-8-sig'));print(len(e));print([x['event'] for x in e][-12:])"

# did any candidate actually start? expected answer while the pool is failing: nothing
ls runs/training | grep -c '^d1_' ; ls runs/evaluation 2>/dev/null | grep -c 'd1_' ; ls -la .runtime/d1/

# who holds the GPU and who is blocking the render preflight
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
powershell -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "d1_deepline|manipulation_lab|l1_visual" } | Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | Format-List'
```

## 2. CPU verification of this delivery (executed in this session, all green)

```bash
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/test_d1_execution_r2.py -q
# 46 passed
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/ -q
# 191 passed, 83 subtests passed  (145 pre-existing + 46 new)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/ -q --ignore=tests/test_d1_execution_r2.py
# 145 passed, 83 subtests passed
```

## 3. Existing D1 entry points (user-operated; unchanged by this task)

| Gesture | File | What it actually does |
|---|---|---|
| Launch pool 1 | `发车D1池1.bat` | refuses if `runs/training/d1_pool1_seed881001_20260928_001` exists, otherwise runs the r1 driver for pool 1 |
| Launch pool 2 | `发车D1池2.bat` | same for pool 2 — **do not treat as a retry of pool 1** |
| Resume | `恢复D1.bat` | deletes `.runtime/d1/STOP`, then asks which pool and re-invokes the r1 driver for it |
| Pause | `暂停D1.bat` | writes `.runtime/d1/STOP` and a per-run STOP inside every existing `runs/training/d1_*_seed*_20260928_001` (none exist yet, so today it only sets the task-domain marker) |
| Monitor | `监控D1.bat` | `manipulation_lab sampling-monitor --spec configs/d1_monitor_spec_20260928_001.json`; read-only, and whitelisted as an observer by `runtime.is_observer`, so it does not itself block the render preflight |
| Status | `查看D1状态.bat` | prints the last six DECISION_LOG entries per pool |

Two consequences of the r1 monitor spec worth knowing: it registers **training run paths only**, so
home-evaluation and diagnostic directories never appear in the TUI; and because r2 writes runs named
`_20260928_002`, an r2 pool would not be visible to `监控D1.bat` until that spec is extended — see
`RUNTIME_HANDOFF.md`.

Caveat that matters right now: the r1 driver checks the STOP marker only at seed boundaries, before
the second window and before the final resume — **not inside its 240-retry loop**
(`scripts/run_d1_deepline_arm_20260928.py:49-55`). A pause requested while a candidate is queueing
on resources takes effect only when that loop ends, which is roughly three hours later. The r2
wait loop checks the marker on every iteration.

## 4. The r2 driver (prepared, NOT run by this task)

```bash
# dry inspection of what r2 would resolve and validate, CPU-only, no subprocess
PYTHONPATH=src ./.venv-train/Scripts/python.exe -c "
import importlib.util as u, pathlib
s=u.spec_from_file_location('r2','scripts/run_d1_deepline_arm_20260928_r2.py'); m=u.module_from_spec(s); s.loader.exec_module(m)
for seed in m.POOLS['d1_pool1']:
    p=m.paths_for('d1_pool1',seed)
    print(seed, m.d1x.preflight_candidate(m.ROOT,p,dataset_rel=m.DATASET,home_seeds=m.HOME_SEEDS) or 'OK', p['train_rel'])"

# execution — requires an explicit user instruction for this exact pool and revision
PYTHONPATH=src ./.venv-train/Scripts/python.exe -B scripts/run_d1_deepline_arm_20260928_r2.py d1_pool1 --resource-budget-seconds 21600
# continuation of the same revision group only (refuses a foreign driver identity in the log)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -B scripts/run_d1_deepline_arm_20260928_r2.py d1_pool1 --resume
```

r2 writes only under `reports/d1_deepline_20260928_r2/<pool>/` and run names ending
`_20260928_002`; it exits 0 only when every registered candidate reached a scientific disposition.
Its first action per candidate is `reclaim_worker_lock`, which refuses to touch any lock it cannot
identify, so it will not clear another worker's lock to get itself started.

## 5. Reproducing the adjudication numbers

```bash
# fold the live decision log into candidate accounts (this is how ATTEMPT_LEDGER.csv was built)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -c "
import json,pathlib
from manipulation_lab import d1_execution as d
e=json.loads(pathlib.Path('reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json').read_text(encoding='utf-8-sig'))
print(len(e), [(r['seed'],r['disposition'],r['occurrences']) for r in d.ledger_from_log(e)])"

# path construction evidence
grep -n "d1_d1_pool1" reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json | head
ls configs/d1_pool1_seed88100?_20260928_001.json | wc -l   # 12 single-prefix configs exist
ls configs/d1_d1_pool1* 2>&1 | head -1                      # none
```

## 6. Re-verifying the hashes quoted in this delivery

```bash
sha256sum scripts/run_d1_deepline_arm_20260928.py scripts/run_d1_deepline_arm_20260928_r2.py \
  src/manipulation_lab/d1_execution.py src/manipulation_lab/adjudication.py \
  plans/20260928_d1_deepline/D1_PREREGISTRATION.md \
  reports/d1_deepline_20260928/d1_pool1/DECISION_LOG.json | cut -c1-16,66-
git rev-parse --short HEAD     # 08854a2b1 at takeover
```

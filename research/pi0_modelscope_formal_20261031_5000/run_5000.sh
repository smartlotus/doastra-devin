#!/usr/bin/env bash
# Pi0 5000-update driver for a ModelScope AMD DSW instance.
#
#   ./run_5000.sh --preflight-only    # measure + admit, start nothing
#   ./run_5000.sh                     # fresh attempt (builds a new binding)
#   BINDING_PATH=... ./run_5000.sh --resume
#   ./run_5000.sh --index-only        # regenerate indexes/receipt only
#
# Required layout (all overridable):
#   PKG_ROOT (default /mnt/workspace/pi0_5000_root_20261031)
#     research/ plans/ reports/ ...     a copy of this repository at PROJECT_ROOT
#     base/model.safetensors            the recorded 14,005,618,584 B Base weights
#     base/config.json base/policy_*.json ASSET_REVISIONS.json TOKENIZER_FILES.json
#     tokenizer/                        the five PaliGemma tokenizer files
#     common96/                         manifest.json + episode arrays (DATA_ROOT)
#     contract_5000_20261031/           the three gate documents, binding, preflight
#     science_run/                      training output (created by the worker)
#   DATA_TAR (default /mnt/workspace/pi0_dl/dataset.tar)  the recorded 2,723,082,240 B tar
#   DURABLE_ROOT (default /mnt/workspace/pi0_durable_20261031)
#   QUAL_DIR (default /mnt/workspace/pi0_qual_cloud_001)
#   AMD_BINDING (default /mnt/workspace/AMD_NATIVE_BINDING.json)
#   GRANT (default /mnt/workspace/pi0_5000_grant.json)
#
# Required session values for a fresh binding: SESSION_ID, SESSION_START_EPOCH,
# SESSION_START_SOURCE, DEADLINE_EPOCH.  A grant is the owner's act; this script
# never creates one.  The preflight refuses an unmeasured budget unless
# ALLOW_UNVERIFIED_BUDGET=1 (COSTS points at a measured-cost JSON).
set -euo pipefail
umask 022

PROJECT_ROOT=${PROJECT_ROOT:-/mnt/workspace/pi0_5000_root_20261031}
PKG_ROOT=${PKG_ROOT:-/mnt/workspace/pi0_5000_root_20261031}
CONTRACT_DIR=${CONTRACT_DIR:-$PKG_ROOT/contract_5000_20261031}
DATA_ROOT=${DATA_ROOT:-$PKG_ROOT/common96}
DATA_TAR=${DATA_TAR:-/mnt/workspace/pi0_dl/dataset.tar}
BASE_MODEL=${BASE_MODEL:-$PKG_ROOT/base/model.safetensors}
BASE_SOURCE=${BASE_SOURCE:-/mnt/workspace/pi0_dl/model.safetensors}
TOKENIZER_DIR=${TOKENIZER_DIR:-$PKG_ROOT/tokenizer}
QUAL_DIR=${QUAL_DIR:-/mnt/workspace/pi0_qual_cloud_001}
AMD_BINDING=${AMD_BINDING:-/mnt/workspace/AMD_NATIVE_BINDING.json}
GRANT=${GRANT:-/mnt/workspace/pi0_5000_grant.json}
DURABLE_ROOT=${DURABLE_ROOT:-/mnt/workspace/pi0_durable_20261031}
COSTS=${COSTS:-$CONTRACT_DIR/MEASURED_COSTS.json}
UPDATES=${UPDATES:-5000}
SCHEDULE=${SCHEDULE:-0,250,500,1000,2000,3000,4000,5000}
RESERVE=${RESERVE:-1200}
PYTHON=${PYTHON:-python3}
ALLOW_UNVERIFIED_BUDGET=${ALLOW_UNVERIFIED_BUDGET:-0}
export MUJOCO_GL=${MUJOCO_GL:-osmesa}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export PYTHONPATH=/mnt/workspace/pi0_overlay_20261101${PYTHONPATH:+:$PYTHONPATH}
MODE=fresh
ACTION=run
for arg in "$@"; do
  case "$arg" in
    --resume) MODE=resume ;;
    --preflight-only) ACTION=preflight ;;
    --index-only) ACTION=index ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
ATTEMPT_ID=${ATTEMPT_ID:-${MODE}_$(date -u +%Y%m%dT%H%M%SZ)_$$}
export MODE ATTEMPT_ID PKG_ROOT PROJECT_ROOT
cd "$PROJECT_ROOT"
LOG=${LOG:-$PKG_ROOT/run_5000_${ATTEMPT_ID}.log}
mkdir -p "$PKG_ROOT" "$CONTRACT_DIR" "$DURABLE_ROOT" "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1
echo "== Pi0 5000 driver =="
echo "attempt=$ATTEMPT_ID mode=$MODE action=$ACTION"
echo "package=$PKG_ROOT project=$PROJECT_ROOT"
echo "data=$DATA_ROOT tokenizer=$TOKENIZER_DIR"
echo "contract=$CONTRACT_DIR durable=$DURABLE_ROOT"
echo "log=$LOG"

REL_GATE=reports/pi0_modelscope_amd_20261028/contract_5000_20261031
for file in CONTRACT_5000.json DATA_BINDING.json SOURCE_MANIFEST.json README.md; do
  if [ ! -f "$CONTRACT_DIR/$file" ]; then
    if [ -f "$PROJECT_ROOT/$REL_GATE/$file" ]; then
      cp "$PROJECT_ROOT/$REL_GATE/$file" "$CONTRACT_DIR/$file"
      echo "staged $file"
    else
      echo "missing gate file: $CONTRACT_DIR/$file (and no repo copy)" >&2
      exit 2
    fi
  fi
done

# Addendum gates: hardware/precision (H0-H6) and the unknown-provider launch guard.
REL_ADDENDUM=reports/pi0_modelscope_amd_20261028/contract_addendum_20261031
STAGE_ADDENDUM=$CONTRACT_DIR/addendum
export STAGE_ADDENDUM
mkdir -p "$STAGE_ADDENDUM"
for file in ADDENDUM_5000_20261031.json check_hardware.py provider_guard.py; do
  if [ ! -f "$STAGE_ADDENDUM/$file" ]; then
    if [ -f "$PROJECT_ROOT/$REL_ADDENDUM/$file" ]; then
      cp "$PROJECT_ROOT/$REL_ADDENDUM/$file" "$STAGE_ADDENDUM/$file"
      echo "staged addendum/$file"
    else
      echo "missing addendum file: $STAGE_ADDENDUM/$file (and no repo copy)" >&2
      exit 2
    fi
  fi
done

sha_of() {
  "$PYTHON" -B - "$1" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], 'rb') as f:
    for b in iter(lambda: f.read(16 << 20), b''):
        h.update(b)
print(h.hexdigest())
PY
}

check_sha() {
  local file=$1 expected=$2 got
  got=$(sha_of "$file")
  if [ "$got" != "$expected" ]; then
    echo "gate hash mismatch: $file expected $expected got $got" >&2
    exit 2
  fi
}
check_sha "$CONTRACT_DIR/CONTRACT_5000.json" 658f93e9fbb1f23093cd4e2954c77f8b3fd25093705bff3bc47c2f6dedbcbfe8
check_sha "$CONTRACT_DIR/DATA_BINDING.json" 7d9047a6bce38fbcfb19f1fa8530e7614b8b66e184696bca74d68d0bdb1a5f69
check_sha "$CONTRACT_DIR/SOURCE_MANIFEST.json" 0ad6dcd46122e769813138347dd2752e5a2904ec49d6f898ee9104474f3f3204
check_sha "$STAGE_ADDENDUM/ADDENDUM_5000_20261031.json" a1a9f3142cc21f0d754e04e06d4e2f92ce3ff7b0e80e5df07224e2cdaa14622c
check_sha "$STAGE_ADDENDUM/check_hardware.py" bccb04f32caefe974e5329c30ce404d31ee885959ff9c098ddb60faef8fd0bde
check_sha "$STAGE_ADDENDUM/provider_guard.py" 4ba326d761f91e6c29397f4a30b06351d1b99672a62414e3fd95be043a54f46e

# Freeze the gate bytes, hardware verdict, admission preflight and (for a launch)
# the permit into the output root before any compute starts.
write_precheck() {
  PRECHECK_VERDICT=$1 PRECHECK_CANONICAL=$2 "$PYTHON" -B - <<'PY'
import hashlib, json, os, time
from pathlib import Path

def row(path):
    if not path or not Path(path).is_file():
        return dict(path=str(path), bytes='UNAVAILABLE', sha256='UNAVAILABLE')
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            digest.update(block)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size,
                sha256=digest.hexdigest())

run_root = Path(os.environ['PKG_ROOT']) / 'science_run'
run_root.mkdir(parents=True, exist_ok=True)
contract_dir = Path(os.environ['CONTRACT_DIR'])
addendum_dir = Path(os.environ['STAGE_ADDENDUM'])
record = dict(
    schema='pi0.modelscope.5000.precheck.v1', attempt_id=os.environ['ATTEMPT_ID'],
    mode=os.environ['MODE'], epoch=time.time(), verdict=os.environ['PRECHECK_VERDICT'],
    gate_documents=dict(
        contract=row(contract_dir / 'CONTRACT_5000.json'),
        data_binding=row(contract_dir / 'DATA_BINDING.json'),
        source_manifest=row(contract_dir / 'SOURCE_MANIFEST.json'),
        addendum=row(addendum_dir / 'ADDENDUM_5000_20261031.json'),
        hardware_gate=row(addendum_dir / 'check_hardware.py'),
        launch_guard=row(addendum_dir / 'provider_guard.py')),
    records=dict(measured=row(os.environ['MEASURED']),
                 hardware_precheck=row(os.environ['HW_PRECHECK']),
                 admission_preflight=row(os.environ['PREFLIGHT']),
                 launch_permit=row(os.environ.get('LAUNCH_PERMIT', '')),
                 binding=row(os.environ['BINDING_PATH'])),
    note='Frozen before training: gate bytes, hardware verdict, admission preflight and '
         'the launch permit. Any failing gate exits before this file is written.')
path = run_root / ('PRECHECK_' + os.environ['ATTEMPT_ID'] + '.json')
with path.open('x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2, sort_keys=True)
    stream.flush()
    os.fsync(stream.fileno())
if os.environ.get('PRECHECK_CANONICAL') == 'yes':
    canonical = run_root / 'PRECHECK.json'
    try:
        with canonical.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        pass
print('wrote ' + str(path))
PY
}

if [ "$ACTION" = index ]; then
  "$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000 index \
    --root "$PKG_ROOT" --updates 5000 \
    --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
    --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
    --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
    --checkpoint-schedule "$SCHEDULE"
  exit 0
fi

export MEASURED=$CONTRACT_DIR/PREFLIGHT_MEASURED_${ATTEMPT_ID}.json
if [ -e "$MEASURED" ]; then
  echo "measured record already exists: $MEASURED" >&2
  exit 2
fi
export HW_PRECHECK=$CONTRACT_DIR/HW_PRECHECK_${ATTEMPT_ID}.json
if [ -e "$HW_PRECHECK" ]; then
  echo "hardware receipt already exists: $HW_PRECHECK" >&2
  exit 2
fi
echo "== hardware/precision gate (addendum H0-H6; no model import) =="
set +e
"$PYTHON" -B "$STAGE_ADDENDUM/check_hardware.py" \
  --addendum "$STAGE_ADDENDUM/ADDENDUM_5000_20261031.json" \
  --receipt "$HW_PRECHECK" --python "$PYTHON"
HW_RC=$?
set -e
if [ "$HW_RC" -ne 0 ]; then
  echo "HARDWARE_MISMATCH or unavailable probe (rc=$HW_RC): stopping before any training; see $HW_PRECHECK" >&2
  exit 2
fi
echo "== read-only measurements (rocm-smi, disk, full-byte hashes) =="
export PKG_ROOT PROJECT_ROOT CONTRACT_DIR DATA_ROOT DATA_TAR BASE_MODEL BASE_SOURCE
export TOKENIZER_DIR DURABLE_ROOT SESSION_ID SESSION_START_EPOCH SESSION_START_SOURCE
export DEADLINE_EPOCH MEASURED ATTEMPT_ID
"$PYTHON" -B - <<'PY'
import hashlib, json, os, shutil, subprocess, sys, time

def hash_file(path):
    if not path or not os.path.isfile(path):
        return dict(path=str(path), bytes='UNAVAILABLE', sha256='UNAVAILABLE',
                    status='MISSING')
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            h.update(block)
    return dict(path=os.path.realpath(path), bytes=os.path.getsize(path),
                sha256=h.hexdigest(), status='MEASURED')

def env_number(name):
    value = os.environ.get(name)
    if not value:
        return 'UNAVAILABLE'
    try:
        return float(value)
    except ValueError:
        return 'UNAVAILABLE'

contract_dir = os.environ['CONTRACT_DIR']
binding_path = os.path.join(contract_dir, 'DATA_BINDING.json')
binding = json.load(open(binding_path, encoding='utf-8-sig')) if os.path.isfile(binding_path) else {}
tokenizer_expected = list((binding.get('inputs', {}).get('tokenizer', {}).get('files', {}) or {}).keys())
tokenizer_files = {name: hash_file(os.path.join(os.environ['TOKENIZER_DIR'], name))
                   for name in sorted(tokenizer_expected)}
manifest_path = os.path.join(os.environ['DATA_ROOT'], 'manifest.json')
stats_sha = 'UNAVAILABLE'
if os.path.isfile(manifest_path):
    try:
        manifest = json.load(open(manifest_path, encoding='utf-8-sig'))
        stats_sha = hashlib.sha256(json.dumps(manifest['stats'], sort_keys=True,
                                              separators=(',', ':')).encode()).hexdigest()
    except Exception:
        stats_sha = 'UNAVAILABLE'
engine_root = os.environ['PKG_ROOT'] if os.path.isdir(
    os.path.join(os.environ['PKG_ROOT'], 'research')) else os.environ['PROJECT_ROOT']
tracked = [
 'research/pi0_min_train_20261021/science_train_v1/engine.py',
 'research/pi0_min_train_20261021/science_train_v1/state.py',
 'research/pi0_min_train_20261021/science_train_v1/backend.py',
 'research/pi0_min_train_20261021/science_train_v1/caller.py',
 'research/pi0_min_train_20261021/science_next/data.py',
 'research/pi0_min_train_20261021/worker.py',
 'research/pi0_min_train_20261021/core.py',
 'research/pusht_act_pool_20261021/portable_unit/dataset_adapter.py',
 'research/pusht_act_pool_20261021/portable_unit/manifest.py',
]
engine_files = {rel: hash_file(os.path.join(engine_root, rel)) for rel in tracked}
gate_files = {name: hash_file(os.path.join(contract_dir, name))
              for name in ('CONTRACT_5000.json', 'DATA_BINDING.json', 'SOURCE_MANIFEST.json')}
try:
    rocm = subprocess.run(['rocm-smi', '--showproductname', '--showmeminfo', 'vram'],
                          capture_output=True, text=True, timeout=60)
    rocm_text, rocm_rc = rocm.stdout + rocm.stderr, rocm.returncode
except BaseException as error:
    rocm_text, rocm_rc = 'UNAVAILABLE: ' + type(error).__name__, 127
product_names = [line.strip() for line in rocm_text.splitlines()
                 if any(token in line for token in ('GPU[', 'Card series', 'gfx'))]
try:
    package_free = shutil.disk_usage(os.environ['PKG_ROOT']).free
except OSError:
    package_free = 'UNAVAILABLE'
try:
    durable_free = shutil.disk_usage(os.environ['DURABLE_ROOT']).free
except OSError:
    durable_free = 'UNAVAILABLE'
record = dict(
    schema='pi0.modelscope.5000.preflight_measured.v1', attempt_id=os.environ['ATTEMPT_ID'],
    measured_epoch=time.time(), root=os.path.realpath(os.environ['PKG_ROOT']),
    rocm_smi=dict(returncode=rocm_rc, product_names=product_names, vram_total_bytes='UNAVAILABLE',
                  text=rocm_text[-8000:]),
    disk=dict(package_root=os.environ['PKG_ROOT'], package_free_bytes=package_free,
              durable_root=os.environ['DURABLE_ROOT'], durable_free_bytes=durable_free),
    session=dict(session_id=os.environ.get('SESSION_ID', 'UNAVAILABLE'),
                 session_start_epoch=env_number('SESSION_START_EPOCH'),
                 deadline_epoch=env_number('DEADLINE_EPOCH'),
                 source=os.environ.get('SESSION_START_SOURCE', 'UNAVAILABLE')),
    files=dict(
        base_model=hash_file(os.environ['BASE_MODEL']),
        base_source=hash_file(os.environ['BASE_SOURCE']),
        data_tar=hash_file(os.environ['DATA_TAR']),
        data_manifest=hash_file(manifest_path),
        stats_sha256=stats_sha,
        config=hash_file(os.path.join(os.environ['PKG_ROOT'], 'base/config.json')),
        tokenizer_files=tokenizer_files, gate_files=gate_files, engine_files=engine_files),
    note='Measured read-only; no provider call, no model import, no training.')
path = os.environ['MEASURED']
with open(path, 'x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2)
    stream.flush()
    os.fsync(stream.fileno())
print('wrote ' + path)
PY

if [ "$MODE" = resume ]; then
  if [ -z "${BINDING_PATH:-}" ] || [ ! -f "$BINDING_PATH" ]; then
    echo "resume requires BINDING_PATH pointing at the binding of the opened run" >&2
    exit 2
  fi
else
  for name in SESSION_ID SESSION_START_EPOCH SESSION_START_SOURCE DEADLINE_EPOCH; do
    if [ -z "${!name:-}" ]; then
      echo "fresh attempt requires $name (no value is fabricated)" >&2
      exit 2
    fi
  done
  if [ ! -f "$GRANT" ]; then
    echo "missing owner grant: $GRANT" >&2
    exit 2
  fi
  export BINDING_PATH=${BINDING_PATH:-$CONTRACT_DIR/FORMAL_BINDING_5000_${ATTEMPT_ID}.json}
  if [ -e "$BINDING_PATH" ]; then
    echo "binding already exists: $BINDING_PATH" >&2
    exit 2
  fi
  case "$DATA_ROOT/" in
    "$PKG_ROOT"/*) DATA_REL=${DATA_ROOT#"$PKG_ROOT"/} ;;
    *) echo "DATA_ROOT must be inside PKG_ROOT" >&2; exit 2 ;;
  esac
  echo "== build v3 binding =="
  "$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000.build_formal_5000 \
    --package "$PKG_ROOT" --project "$PROJECT_ROOT" \
    --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
    --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
    --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
    --qualification "$QUAL_DIR" --amd-binding "$AMD_BINDING" --grant "$GRANT" \
    --data-root "$DATA_REL" --session-id "$SESSION_ID" \
    --session-start-epoch "$SESSION_START_EPOCH" \
    --session-start-source "$SESSION_START_SOURCE" \
    --deadline-epoch "$DEADLINE_EPOCH" --reserve "$RESERVE" \
    --minimum-free-bytes 46000000000 --output "$BINDING_PATH"
fi

export PREFLIGHT=$CONTRACT_DIR/PREFLIGHT_5000_${ATTEMPT_ID}.json
if [ -e "$PREFLIGHT" ]; then
  echo "preflight record already exists: $PREFLIGHT" >&2
  exit 2
fi
echo "== admission preflight (zero compute) =="
PREFLIGHT_EXTRA=()
if [ -f "$COSTS" ]; then
  PREFLIGHT_EXTRA+=(--costs "$COSTS")
fi
if [ "$ALLOW_UNVERIFIED_BUDGET" = 1 ]; then
  PREFLIGHT_EXTRA+=(--allow-unverified-budget)
fi
set +e
"$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000 preflight \
  --root "$PKG_ROOT" --binding "$BINDING_PATH" \
  --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
  --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
  --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
  --updates 5000 --checkpoint-schedule "$SCHEDULE" \
  --measured "$MEASURED" --output "$PREFLIGHT" \
  "${PREFLIGHT_EXTRA[@]}"
PREFLIGHT_RC=$?
set -e
if [ "$PREFLIGHT_RC" -ne 0 ]; then
  echo "preflight refused; read $PREFLIGHT" >&2
  exit "$PREFLIGHT_RC"
fi
if [ "$ACTION" = preflight ]; then
  write_precheck PREFLIGHT_GREEN_NO_LAUNCH no
  echo "preflight green: $PREFLIGHT"
  exit 0
fi

echo "== launch guard (unknown provider state -> no new attempt) =="
LAUNCH_PERMIT=$CONTRACT_DIR/LAUNCH_PERMIT_${ATTEMPT_ID}.json
export LAUNCH_PERMIT
mkdir -p "$DURABLE_ROOT"
BINDING_SHA=$(sha_of "$BINDING_PATH")
set +e
"$PYTHON" -B "$STAGE_ADDENDUM/provider_guard.py" permit \
  --mode "$MODE" --run-root "$PKG_ROOT/science_run" --durable-root "$DURABLE_ROOT" \
  --attempt-id "$ATTEMPT_ID" \
  --contract-sha256 658f93e9fbb1f23093cd4e2954c77f8b3fd25093705bff3bc47c2f6dedbcbfe8 \
  --binding-sha256 "$BINDING_SHA" --output "$LAUNCH_PERMIT"
GUARD_RC=$?
set -e
if [ "$GUARD_RC" -ne 0 ]; then
  echo "provider guard refused this $MODE launch (see $LAUNCH_PERMIT or the reconciliation above); nothing was trained" >&2
  exit 2
fi
write_precheck PREFLIGHT_GREEN yes

echo "== training launch (worker detached; run mode waits and enforces the deadline) =="
set +e
if [ "$MODE" = resume ]; then
  "$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000 run \
    --root "$PKG_ROOT" --binding "$BINDING_PATH" \
    --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
    --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
    --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
    --updates 5000 --checkpoint-schedule "$SCHEDULE" --resume --attempt-id "$ATTEMPT_ID"
else
  "$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000 run \
    --root "$PKG_ROOT" --binding "$BINDING_PATH" \
    --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
    --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
    --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
    --updates 5000 --checkpoint-schedule "$SCHEDULE" --attempt-id "$ATTEMPT_ID"
fi
RUN_RC=$?
set -e

echo "== indexes and receipt =="
set +e
"$PYTHON" -B -m research.pi0_modelscope_formal_20261031_5000 index \
  --root "$PKG_ROOT" --updates 5000 \
  --contract "$CONTRACT_DIR/CONTRACT_5000.json" \
  --data-binding "$CONTRACT_DIR/DATA_BINDING.json" \
  --source-manifest "$CONTRACT_DIR/SOURCE_MANIFEST.json" \
  --checkpoint-schedule "$SCHEDULE"
INDEX_RC=$?
set -e
RUN_RECEIPT=$CONTRACT_DIR/RUN_RECEIPT_${ATTEMPT_ID}.json
export RUN_RC INDEX_RC PREFLIGHT PREFLIGHT_RC BINDING_PATH MEASURED RUN_RECEIPT
export HW_PRECHECK LAUNCH_PERMIT HW_RC GUARD_RC
"$PYTHON" -B - <<'PY'
import hashlib, json, os, time

def row(path):
    if not path or not os.path.isfile(path):
        return dict(path=str(path), bytes='UNAVAILABLE', sha256='UNAVAILABLE')
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            h.update(block)
    return dict(path=os.path.realpath(path), bytes=os.path.getsize(path),
                sha256=h.hexdigest())

root = os.environ['PKG_ROOT']
runroot = os.path.join(root, 'science_run')
record = dict(
    schema='pi0.modelscope.5000.run_receipt.v1', attempt_id=os.environ['ATTEMPT_ID'],
    mode=os.environ['MODE'], run_returncode=int(os.environ['RUN_RC']),
    index_returncode=int(os.environ['INDEX_RC']),
    preflight_returncode=int(os.environ['PREFLIGHT_RC']),
    hardware_returncode=int(os.environ['HW_RC']),
    launch_guard_returncode=int(os.environ['GUARD_RC']),
    hardware_precheck=row(os.environ['HW_PRECHECK']),
    launch_permit=row(os.environ['LAUNCH_PERMIT']),
    preflight=row(os.environ['PREFLIGHT']), binding=row(os.environ['BINDING_PATH']),
    measured=row(os.environ['MEASURED']),
    indexes=dict(training_ledger=row(os.path.join(runroot, 'TRAINING_LEDGER.json')),
                 checkpoint_index=row(os.path.join(runroot, 'CHECKPOINT_INDEX.json')),
                 output_index=row(os.path.join(runroot, 'OUTPUT_INDEX.json')),
                 final_result=row(os.path.join(runroot, 'FINAL_RESULT.md'))),
    training_result=row(os.path.join(runroot, 'training', 'RESULT.json')),
    training_failed=row(os.path.join(runroot, 'training', 'FAILED.json')),
    epoch=time.time(),
    note='Generated by run_5000.sh; UNAVAILABLE means the file does not exist.')
path = os.environ['RUN_RECEIPT']
with open(path, 'x', encoding='utf-8') as stream:
    json.dump(record, stream, indent=2)
    stream.flush()
    os.fsync(stream.fileno())
print('wrote ' + path)
PY
echo "run rc=$RUN_RC index rc=$INDEX_RC; receipt=$RUN_RECEIPT"
if [ "$RUN_RC" -ne 0 ]; then
  exit "$RUN_RC"
fi
exit "$INDEX_RC"

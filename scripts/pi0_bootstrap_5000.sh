#!/usr/bin/env bash
# Bootstrap the Pi0 5000-update attempt on a ModelScope AMD DSW instance.
#
#   bash pi0_bootstrap_5000.sh --probe        # read-only inventory + hashes, trains nothing
#   bash pi0_bootstrap_5000.sh --preflight    # assemble + run the driver's preflight only
#   bash pi0_bootstrap_5000.sh                # preflight then start training under nohup
#
# It never downloads anything, never fabricates a hash, and refuses when a required
# input cannot be found or does not match the recorded size. Every discovery step is
# printed so the transcript itself is evidence.
set -euo pipefail
umask 022

MODE=start
for arg in "$@"; do
  case "$arg" in
    --probe) MODE=probe ;;
    --preflight) MODE=preflight ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

WS=${WS:-/mnt/workspace}
PKG_ROOT=${PKG_ROOT:-$WS/pi0_5000_root_20261031}
DRIVER_REL=research/pi0_modelscope_formal_20261031_5000/run_5000.sh

say() { printf '%s\n' "$*"; }
fail() { printf 'REFUSED: %s\n' "$*" >&2; exit 1; }
sha() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }
size() { stat -c %s "$1" 2>/dev/null || echo 0; }

say "== Pi0 5000 bootstrap =="
say "workspace=$WS package=$PKG_ROOT mode=$MODE"
say
say "-- step 1: inventory --"
for dir in "$WS"; do
  say "top-level entries under $dir:"
  ls -1 "$dir" 2>/dev/null | sed 's/^/  /' || true
done

say
say "-- step 2: locate a repository copy containing the 5000 driver --"
PROJECT_ROOT=""
while IFS= read -r candidate; do
  root=$(dirname "$(dirname "$(dirname "$(dirname "$candidate")")")")
  if [ -f "$root/$DRIVER_REL" ]; then PROJECT_ROOT=$root; break; fi
done < <(find "$WS" -maxdepth 6 -type f -name run_5000.sh 2>/dev/null | sort)
if [ -z "$PROJECT_ROOT" ]; then
  fail "no repository copy with $DRIVER_REL under $WS; pull the repo first
  hint: cd <existing project copy> && git pull --ff-only"
fi
say "project root: $PROJECT_ROOT"

say
say "-- step 3: locate the recorded inputs by size --"
find_by_size() {
  local want=$1 name=$2 found=""
  while IFS= read -r path; do
    if [ "$(size "$path")" = "$want" ]; then found=$path; break; fi
  done < <(find "$WS" -maxdepth 5 -type f -name "$name" 2>/dev/null | sort)
  [ -n "$found" ] && printf '%s' "$found"
}
BASE_WANT=14005618584
TAR_WANT=2723082240
BASE_SOURCE=$(find_by_size "$BASE_WANT" 'model.safetensors' || true)
DATA_TAR=$(find_by_size "$TAR_WANT" 'dataset.tar' || true)
[ -n "$BASE_SOURCE" ] || fail "no model.safetensors of $BASE_WANT bytes under $WS (Base recorded as UNAVAILABLE)"
[ -n "$DATA_TAR" ] || fail "no dataset.tar of $TAR_WANT bytes under $WS"
say "base weights : $BASE_SOURCE ($(size "$BASE_SOURCE") B)"
say "base sha256  : $(sha "$BASE_SOURCE")"
say "dataset tar  : $DATA_TAR ($(size "$DATA_TAR") B)"
say "dataset sha  : $(sha "$DATA_TAR")"

TOKENIZER_DIR=""
for name in tokenizer_config.json special_tokens_map.json tokenizer.json; do
  hit=$(find "$WS" -maxdepth 5 -type f -name "$name" 2>/dev/null | head -1)
  if [ -n "$hit" ]; then TOKENIZER_DIR=$(dirname "$hit"); break; fi
done
[ -n "$TOKENIZER_DIR" ] || fail "no tokenizer files under $WS"
say "tokenizer dir: $TOKENIZER_DIR"

DATA_ROOT=""
for manifest in $(find "$WS" -maxdepth 5 -type f -name manifest.json 2>/dev/null); do
  if head -c 200000 "$manifest" 2>/dev/null | grep -q '8934'; then DATA_ROOT=$(dirname "$manifest"); break; fi
done
if [ -z "$DATA_ROOT" ]; then
  for manifest in $(find "$WS" -maxdepth 5 -type f -name manifest.json 2>/dev/null); do
    DATA_ROOT=$(dirname "$manifest"); break
  done
fi
[ -n "$DATA_ROOT" ] || fail "no common96 manifest.json under $WS"
say "common96 dir : $DATA_ROOT"

say
say "-- step 4: hardware and space (read-only) --"
command -v rocm-smi >/dev/null && { rocm-smi --showproductname 2>&1 | sed -n '1,8p' | sed 's/^/  /' || true; } || say "  rocm-smi: absent"
command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | sed 's/^/  /' || true; } || true
df -h "$WS" | sed 's/^/  /'
python3 - <<'PY' || true
import sys
print('  python', sys.version.split()[0])
try:
    import torch
    print('  torch', torch.__version__, 'cuda', torch.cuda.is_available())
except Exception as exc:
    print('  torch unavailable:', type(exc).__name__)
PY

if [ "$MODE" = probe ]; then
  say
  say "PROBE COMPLETE (nothing written, nothing launched)"
  exit 0
fi

say
say "-- step 5: assemble the package root (symlinks, no copies) --"
mkdir -p "$PKG_ROOT/base" "$PKG_ROOT/common96" "$PKG_ROOT/tokenizer" "$PKG_ROOT/science_run" "$PKG_ROOT/contract_5000_20261031"
ln -sfn "$BASE_SOURCE" "$PKG_ROOT/base/model.safetensors"
for name in config.json policy_*.json ASSET_REVISIONS.json TOKENIZER_FILES.json; do
  src=$(find "$WS" -maxdepth 5 -type f -name "$name" 2>/dev/null | head -1)
  [ -n "$src" ] && ln -sfn "$src" "$PKG_ROOT/base/$name"
done
for name in tokenizer_config.json special_tokens_map.json tokenizer.json tokenizer.model added_tokens.json; do
  src=$(find "$TOKENIZER_DIR" -maxdepth 1 -type f -name "$name" 2>/dev/null | head -1)
  [ -n "$src" ] && ln -sfn "$src" "$PKG_ROOT/tokenizer/$name"
done
for entry in "$DATA_ROOT"/*; do ln -sfn "$entry" "$PKG_ROOT/common96/$(basename "$entry")"; done

say "package assembled:"
find "$PKG_ROOT" -maxdepth 2 -mindepth 1 | sed 's/^/  /' | sort | head -40

export PROJECT_ROOT PKG_ROOT DATA_ROOT TOKENIZER_DIR DATA_TAR BASE_MODEL="$PKG_ROOT/base/model.safetensors" BASE_SOURCE
say
say "-- step 6: driver preflight --"
cd "$PROJECT_ROOT"
if ! bash "$DRIVER_REL" --preflight-only; then
  fail "driver preflight refused (see the log printed above); nothing was trained"
fi

if [ "$MODE" = preflight ]; then
  say
  say "PREFLIGHT COMPLETE (nothing launched)"
  exit 0
fi

say
say "-- step 7: start 5000 updates under nohup --"
LOG_STEM="$PKG_ROOT/train_$(date -u +%Y%m%dT%H%M%SZ)"
nohup bash "$DRIVER_REL" >"$LOG_STEM.log" 2>&1 &
pid=$!
say "started pid=$pid"
say "log=$LOG_STEM.log"
say "resume later with: BINDING_PATH=<binding.json> bash $DRIVER_REL --resume"
say "watch with: tail -n 40 $LOG_STEM.log"

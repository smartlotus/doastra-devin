# Actual Pi0 AMD qualification runner — prepared, not executed

Owner: root-delegated `pi0_amd_audit`. This directory alone is writable for this component. No old source, contract, run, preflight or shared state is modified. Root owns provider upload, source packaging and backup. This is a CLI qualification tool, not the formal 250-update scientific workflow and not a cloud resource controller.

## Inputs and deployment

Requires an already restored local **official** Pi0 Base, tokenizer, source locks, common96 data, and project source tree. There are no downloads or installs. Use the actual Linux HIP Python environment after installing reviewed pinned dependencies. Rerun the independent AMD preflight in that exact interpreter after environment preparation; this runner compares the complete installed `pip freeze --all` with its captured output. The preflight must say `SMALL_TENSOR_PASS_NOT_PI0` and supply matching real GPU gfx architecture, device name, Torch and HIP versions.

The asset directory layout is `base/config.json`, `base/model.safetensors`, `tokenizer/`, `TOKENIZER_FILES.json`, `ASSET_REVISIONS.json`, `ENVIRONMENT_SOURCE_LOCK.json`. The data directory contains the original verified `manifest.json` and its complete arrays/provenance files. CommonData performs full original data admission. No engineering R3 checkpoint is accepted as initialization.

Run on the cloud only (binding hashes all 14GB official Base bytes):

```bash
python -B runner.py bind --project /absolute/project --assets /absolute/assets --data /absolute/common96 --environment /absolute/amd_preflight_after_install --output /absolute/new_binding.json --updates 10 --wall-seconds "$REMAINING_WORKER_SECONDS"
python -B runner.py run --binding /absolute/new_binding.json --run /absolute/persistent/parent/new_qualification_001 --session-start-epoch "$ORIGINAL_SESSION_START_EPOCH" --overall-deadline-epoch "$ORIGINAL_OVERALL_DEADLINE_EPOCH"
```

The shell variables above must be supplied from the existing session's original clock: earliest observed allocation/probe epoch, not reset at runner launch. The overall deadline must be no more than7200 seconds after that original start, including preflight, dependencies and data preparation. Worker deadline is the earlier of launch+explicit worker budget and overall deadline minus1200 seconds reserved for closeout; less than120 seconds remaining refuses execution. There is no additional default7200-second grant. The internal120-second checkpoint save margin is inside that worker window, separate from provider closeout.

Output and run must be new. Parent directories must already exist. Binding snapshots all original Pi0 and portable data-consumer Python sources, all runner sources, asset identities and preflight output hashes. Existing imports remain unchanged. The user-supplied source tree must be trusted and inspected; snapshots establish its execution identity, not upstream provenance of arbitrary project modifications. The original `core.verify_environment` additionally enforces upstream LeRobot0.4.4/Pi0 source SHA, Transformers special commit and siglip replacement check.

## Real execution semantics

Both supplied assets and the canonical project `plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json` must have historical byte SHA `6f604e5bdd623bf7da0ede099b2e4ac7a96ae5defe142b89b6c728c2dd523f99`. This constant is independently pinned rather than accepting two coherently edited copies. Binding creation and every worker admission check it.

The new initialization is narrow: require Linux HIP/native BF16, enable deterministic algorithms with errors retained, use `core.make_config`, exact tokenizer/processor, `policy_class` and `strict_load` of official Base. It does not invoke the old NVIDIA-bound `prepare_base`, set a fake CUBLAS configuration or monkeypatch any gate. `Pi0Backend` is reused without changes: expert-only parameters and projections, frozen census, BF16 configuration, flow loss, AdamW betas(.9,.95), eps1e-8, weight decay.01, clip1, foreach/fused disabled, gradient clearing and full-state snapshot/restore. HIP legitimately uses PyTorch's `cuda` device API. Deterministic HIP support is **unverified** until actual execution passes; unsupported operators stop qualification.

Process one initializes fresh official Base, samples the original CommonData condition/episode/anchor stream with seed7101, performs update1, commits step1, then performs update2 and commits the reference state. That process exits completely. Process two constructs and strictly loads official Base afresh, restores step1 trainable weights, optimizer, RNG and sampler, compares full restored state, performs update2, and compares against the independent reference. Comparisons use rtol1e-5/atol1e-6 for floating values and exact identity for shapes/dtypes, input hashes, frozen tensors, sample sequence and RNG arrays. No thresholds are changed after a mismatch.

Only after replay comparison passes does process two continue to the bound 10–20 lineage updates. Total actual optimizer returns are at most lineage cap+1 because update2 is deliberately replayed once. This uses the **prefix** of the original 250-update LR schedule; it is not an alternate scientific recipe. No Base12/candidate12/native simulation runs, no new formal result and no generalization claim are produced. `formal_updates=0` distinguishes actual qualification optimization from scientific endpoint execution, not from real compute.

## Persistence, stopping and limits

Checkpoints contain trainable parameters plus exact immutable official Base identity/frozen hashes (reconstructing the full model), optimizer, full Python/NumPy/Torch/device RNG, original sampler state/exposure, schedule next index/LR, counters, metrics, precision/scaler and cleared-gradient boundary. The schedule is deterministic functional state, not an omitted scheduler object. Temporary files are fsynced, read back through original state validation, atomically linked without overwrite and SHA-receipted. Incomplete `.pending` files are preserved. Final independent model reload is not claimed: actual fresh-process restoration is proven at step1 and next-update comparison at step2; final snapshot has local structural readback.

Create `STOP` inside the run to request a checkpoint at the next completed update boundary. A 120-second save reserve triggers the same path. Long imports/model initialization/update/checkpoint calls cannot be interrupted safely at arbitrary instructions. The controller enforces the remaining worker deadline described above, preserving the overall1200-second closeout reserve, kills the owned process group on expiry and marks the run stopped/failed; the last committed checkpoint is preserved and in-flight work is unknown. It never restarts a failed/STOP/UNKNOWN run. This initial qualification tool intentionally provides no automatic resume command. Read exact event journals and receipts for partial counts.

Checkpoint comparison detaches both tensor operands and copies them to CPU before comparing. This handles CPU-deserialized state versus live HIP optimizer moments without modifying either original. Float64 comparisons retain float64; lower floating types use float32; exact RNG/counter tensors retain their original dtype.

Independent per-process `*.TELEMETRY.jsonl` records real host MemAvailable/MemTotal, GPU free/total bytes, peak Torch allocated/reserved bytes, Linux process peakRSS, disk free bytes and elapsed time before model initialization, after initialization and after each update. Update timing includes a device synchronization. These observations stay outside the deterministic checkpoint/metrics comparison. No threshold is inferred from the advertised192G; capacity remains explicitly unestablished until the actual run. Child OMP/MKL threads and Torch CPU threads are capped at2. This telemetry supports measured estimates later, without turning short qualification throughput into a claim that formal work fits the remaining session.

Admission reserves 12GiB above the 3GiB disk floor for checkpoints; each save requires 3GiB above that floor. Estimates are based on historical approximately2.44GB training states and are not a hard disk reservation. Full model reconstruction, reference and snapshots require substantial host RAM; no model is resident concurrently across worker processes. All checkpoints are **local only**. Provider persistence, artifact transfer verification and resource release are root responsibilities and are not implied by PASS.

## Local validation

```powershell
python -B -m unittest discover -s research/pi0_modelscope_runner_20261028 -p test_state.py -v
```

Standard-library synthetic scalar model tests cover schedule/counters/sampler state, immutable checkpoint commit, corruption refusal and failed-readback preservation. They do not import Torch, construct Pi0, access GPU, download or install. Real HIP deterministic operations, original model/data integration, training recovery, wall-time save margin and result retrieval remain untested until the actual cloud run. Qualification checkpoints must never initialize the later formal run; that run starts fresh official Base and its separately bound scientific contract.

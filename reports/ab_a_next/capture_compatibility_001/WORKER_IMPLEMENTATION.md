# Conditional capture compatibility worker

Scope: only `research/ab_a_next/capture_compatibility_worker.py`, its focused test file and this note. Root owns staging, the finite cloud contract, provider transactions, full-byte Drive archive acceptance, shared handoff and Git. No new A2 roots, outcomes or scientific admission are selected here.

Read and applied: root AGENTS; project doastra-research skill, science-first and runtime-capabilities references; current PROJECT and portable PROTOCOL; pipeline-ops; cloud-direct-write and Kaggle operations. Existing task ownership is retained; no competing tracker is introduced.

## Interface

`execute(payload, process_directory)` is compatible with qualification_process child entry. All simulator/runtime imports are inside execute; pure comparison imports NumPy only when called. Production execution requires `/kaggle/working`, NumPy 2.2.6, MuJoCo 3.3.7, matching native library and NVIDIA EGL. The original historical `RealBackend.reset` method AST is compiled unchanged and called on a tiny stand-in containing only env, np and a local MuJoCo proxy. Full backend initialization and policy loading are never used. The environment source itself remains byte-identical.

`payload.spec` contains run_id, binding, deadline_monotonic, stop_root, source_root, modules, historical_backend_sha256, env_source, scene, runtime and observation_directory. runtime uses the existing native_paths env/scene pins and mujoco_library_sha256. Optional environment_files is a list of absolute path/bytes/sha256 pins for the entire staged helper/XML/mesh closure. Parent's already verified native input archive remains required provenance when this list is omitted.

cohorts is the ordered two-item list G03 then G04. Each item has name, npz `{name,bytes,sha256}` and observation_manifest `{name,bytes,sha256,document}`. Names for NPZ are exactly G03.npz/G04.npz. The original manifest JSON bytes must also be staged in observation_directory; parsed document must equal those original bytes parsed as JSON. Each original manifest has count=25 and its exact ordered manifest list of reset_seed/observation_id records. No contiguous seed interval is substituted.

All module, original NPZ/manifest and available environment pins, all 350 NPZ array layouts and finite values, and reset AST are verified before environment construction. The worker creates an exclusive capture_compatibility subdirectory and never resumes it. Native operations have fsynced reserve/intents before invocation and commit records afterwards. Nested operations retain parent pending intents. Failed/uncertain calls remain pending and prevent further calls. Scoped/global STOP and the deadline block each new native operation. Renderer cleanup is separately journaled and permitted after STOP/deadline.

Fixed caps: one model compilation, one MjData, one renderer, 50 env resets, 50 keyframe resets, 100 forwards, 200 renders and 200 scene updates; native name lookups have a bounded cap of32. The original backend reset renders twice within env.reset and twice after the second forward, so the full workload produces200 rendered images and compares the final100. There are no physics steps, policy queries, optimizer updates or Y labels.

## Evidence and interpretation

Stable outputs under process_directory/capture_compatibility: INPUT_VERIFICATION.json, OPERATION_LEDGER.json, OPERATIONS.jsonl, RENDERER.json, COMPILED_MODEL.json, COMPARISONS.jsonl, SUMMARY.json and rows/000_G03_SEED.npz through rows/049_G04_SEED.npz. Failure before a particular phase may leave its later files absent; the ledger and failure summary preserve the reached boundary. Per-row NPZ contains candidate observations and numeric native state/camera transforms; originals remain in the parent's cloud evidence inputs. Complete process artifacts must be retained and archived in Drive by Root.

Every original image has dtype/shape and original/candidate C-order payload hashes, exact byte equality, per-channel maximum absolute error, total maximum absolute error, MAE, RMSE and differing-pixel fraction. Every scalar has exact byte and numeric equality, original/candidate value and compiled actuator/joint/qpos mapping, units, limits and actual named joint readback. All rows are retained regardless of mismatch. There is no fitted calibration, image threshold, mask selection, outcome filter or pixel-tolerance PASS.

Renderer evidence records vendor/renderer/GL version, runtime versions, EGL vendor config hash and image dimensions. Compiled evidence records camera names, world-parent pose inputs, fovy/intrinsics/resolution/defaults where available, joint mappings and model dimensions; each row records actual camera world transforms. Original capture renderer identity remains UNKNOWN.

Return status is CAPTURE_COMPATIBILITY_COMPUTED or CAPTURE_COMPATIBILITY_INCOMPLETE. Return includes summary and artifact path/size/SHA list, bounded to64KiB. Even perfect agreement remains conditional compatibility with this pinned source/runtime candidate, with source_attestation=false, physical_exclusions_admitted=false and formal_A2_execution_enabled=false. It cannot retroactively attest historical execution or remove UNKNOWNs.

## Verification

`python -m pytest tests/ab_a_next/test_capture_compatibility_worker.py -q`:15 passed. Tests cover unsigned pixel errors, exact bytes versus numeric scalar equality, invalid layouts, reserve-before-effect, nested intents, pending failure/no replay, STOP/deadline/caps, scoped STOP, exact manifest binding, AST-only compilation and local proxy isolation. No local native imports, simulator/model construction, rendering, provider actions or scientific computation were performed. Actual cloud execution, installed EGL/compiled-model attributes, staged input closure and full archive acceptance remain Root's integration checks.

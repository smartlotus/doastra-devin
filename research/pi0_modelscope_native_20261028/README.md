# Versioned AMD native Python binding

This is the user-authorized Python execution-binding migration for the original
Pi0 native observation gate. Historical gate, contract, environment metadata,
fixture and native sources are never modified or reclassified. No actual AMD
binding, MuJoCo replay, model call or cloud acceptance was executed locally.

The old observation contract ID remains
`836b7e59ca2f9c5f3e949e4be3a08ba6ad888bbffcb6077d53883b98cc3c4471`.
Its metadata SHA remains
`0be10a33afb24d2605f859521799129d339b36b05f6d78ad4307438149e0161b`.
The historical exact Python build stays in the metadata; this new binding records
that original build separately and binds the actual Linux Python3.12 full version,
interpreter, prefix and HIP device identity. This is not a fabricated old-environment
match and does not relax any native package/library or replay requirement.

Native requirements remain MuJoCo3.3.7, NumPy2.2.6, Pillow11.3.0,
PyOpenGL3.1.10 and GLFW2.11.0. The actual `libmujoco.so.3.3.7` SHA must still be
`23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d`.
A different CP312 wheel with a different library is a blocker, not an accepted
migration. Linux `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` are mandatory.

## Cloud binding interface

Run after the exact chosen HIP interpreter has passed
`pi0_modelscope_amd_20261028/prepare.py`. The package must contain all original
`OBSERVATION_CONTRACT.production_assets` at their original package-relative paths,
including native metadata and the exact fixture, plus the reviewed source tree.
The source closure is enumerated in `gate.SOURCE_PATHS`; missing or changed files
refuse. Original gate/M1 helper hashes must match the unchanged contract.

```sh
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python -B -m research.pi0_modelscope_native_20261028.gate bind --package /project/native_package --contract /project/plans/pusht_observation_m2_20261021/OBSERVATION_CONTRACT.json --preflight /task/actual_hip_preflight --output /task/new_amd_native_binding.json
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python -B -m research.pi0_modelscope_native_20261028.gate check --package /project/native_package --contract /project/plans/pusht_observation_m2_20261021/OBSERVATION_CONTRACT.json --binding /task/new_amd_native_binding.json
```

Binding output is exclusive-create with schema `pi0.amd.native.python.binding.v1`.
It retains the original contract and metadata identities, all source hashes,
actual runtime metadata, successful preflight root and five receipt hashes,
and a canonical `binding_sha256`. Runtime metadata is observed directly from the
current interpreter, installed package metadata, actual library bytes and HIP
device properties. No JSON fixture can be supplied as a replacement for that
observation. Tests use mocks only in their isolated Python process.

Binding and checking import Torch for device identity only; they perform no
tensor operation, model construction, MuJoCo import or simulation. They report
`AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED`, never replay acceptance.
The provider/controller must retain its original cumulative deadline around
binding, checking, setup and native qualification. This module does not allocate
a VM, reset budgets, renew credentials, or run a background controller.

## Formal integration

```python
from research.pi0_modelscope_native_20261028.gate import precompute, integrated_qualification

precompute(package, original_observation_contract, amd_binding)
# Before provider/model/native calls; compares live runtime again.
world, server, ledger = integrated_qualification(
    package, fresh_output, original_observation_contract, original_backend_binding,
    identity, existing_absolute_deadline, server_factory, amd_binding=amd_binding,
)
```

The formal caller must bind the same `amd_binding['preflight']` as its qualified
HIP preflight root and retain `binding_sha256` in its source/runtime identity.
It also owns exact original backend-binding, scientific contract and fresh
official Base provenance. Changing this module invalidates its source-bound
binding; bind only after the final reviewed source package is staged.

Observation replay directly reuses the frozen gate's `replay_observations`,
`LimitedCalls` and elapsed-parent-timer restoration, plus the frozen M1 fixture
loader/Ledger and original `pusht_r2.rules.replay_errors`. No frozen module is
monkeypatched. The existing `LimitedCalls` context temporarily instruments and
restores MuJoCo's public API exactly as the original gate does.
Before calling these helpers, the actual loaded original gate, M1 helper, its
packet/common dependencies, and integrated native/durable/adapter modules must
have `__file__` resolving to their exact project paths and matching bound hashes.
An already imported same-name module from another location is refused, even when
the correct source file is also present on disk.

Same fixture root2036102999,49actions/50states, frames0/1/49, two224x224 uint8
cameras compared byte-for-byte, unchanged field numeric tolerances, reset/step/read
ordering,2450mj_step/1mj_forward/6renders,180-second native cap and parent deadline.
There is no alternate root, relaxed threshold, hidden extra forward, fallback
renderer, retry or existing-output reuse. A mismatch leaves INCOMPLETE evidence.
Success is the versioned status
`PASS_AMD_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION`.

Integration then invokes original `construct_world`, `Ledger` and `qualify_prefix`
with the unchanged second-world caps, prefix root2036305999, seed2037313100 and six
controls, returning those objects for Base12. The original49-control world closes
first. It does not add an extra model, render, forward or physics call. Integrated
success status is `AMD_QUALIFICATION_COMPLETE_NOT_SCIENCE`; no dataset admission,
250-update training, closed-loop success or provider durability is implied.

## Local verification and remaining evidence

`python -B -m unittest discover -s research/pi0_modelscope_native_20261028 -p test_gate.py -v`
uses stdlib fixtures only: exact historical contract/source checks, drift rejection,
actual-runtime binding checks, no-overwrite, fail-before-GPU on Windows, original
replay sequence and byte mismatch, cumulative timer preservation, unchanged
integration caps/roots and failed-observation refusal before model/world factories.
No native package/GPU/model import or actual fixture-array read is performed.
Actual local result: all **13 tests passed**, including preloaded shadow-module
path rejection, missing module-file identity and mismatched imported-source hash.

Actual CP312 native binary identity, OSMesa pixel equality, numerical replay,
HIP Pi0 prefix and formal scientific execution remain unverified until cloud runs.
Scope is only this directory; root owns Git backup/provider/shared handoff.

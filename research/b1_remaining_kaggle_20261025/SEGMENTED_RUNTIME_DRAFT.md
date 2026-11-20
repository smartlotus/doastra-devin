# Prospective Kaggle host-commit runtime revision

Status: DRAFT_NOT_ADMITTED. This is a proposed replacement runtime for the four
remaining original models, not a modification or reopening of historical runs.

The scientific contract remains
`8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795`:
fresh initialization for each original seed/dose, original sampler/FP32/AdamW,
10,000 updates per model and fixed-final selection. The two completed models
and all consumed evaluation roots remain untouched. Full four-model scope is
40,000 updates, divided into forty 1,000-update segments plus four zero-update
initialization units. Each model first performs original validation0 and publishes
initial0; no first update starts until that artifact is accepted. Qualification is
separate. `segment_schedule.py` produces the exact44-unit schedule, preserving
validation at0,1000,...,10000 and fresh initialization between models.

Each kernel stops after a unit and publishes the full optimizer/RNG/sampler
capsule. The current prospective route uses private, versioned Kaggle kernel
outputs. The host checks exact kernel ID/version/executable source, terminal
state, the complete downloaded archive and every member hash, then independently
checks the scientific capsule and operation journals. A successor is forbidden
until this evidence is accepted. It consumes the exact accepted provider output
and verifies the full predecessor SHA before restoring. Every initialization and
training generation remains retained. This is a distinct Kaggle persistence tier,
not a Drive receipt or a claim to meet the original synchronous storage contract.

The earlier Drive-host route is preserved in host_commit.py and the provider
fixture evidence. Its original upload and one same-session continuation stopped
with TransportError, leaving8MiB confirmed of145,507,185 bytes. Do not replay or
reset that bounded fixture. It is not a prerequisite for the prospective native
Kaggle storage route. Colab and historical Drive-backed runs stay unchanged.

This changes the old synchronous 180-second cloud-lag rule: during provider
queue/finalization/transfer delay there is no training process advancing. The
local-pending state is not a provider commit. An unrecoverable kernel termination
can lose at most the current 1,000-update segment; no automatic replay is admitted
by this draft. Unknown submissions/uploads retain their identities for read-only
reconciliation, and STOP forbids successor dispatch. Provider transfer time and
all kernel startup/qualification costs remain accounted, never reset by segments.

Before launch, freeze actual finite per-kernel/whole-run resource bounds from
measurements and quota. Cross-process qualification140710099/v1 and cross-kernel
qualification140714677/v1 now passed independent raw-capsule acceptance. The latter
actually consumed the former's persisted Kaggle output on a different VM and
reproduced the next update; the host downloaded and verified both full archives.
This is engineering recovery evidence, not formal model completion.

Still implement source-bound formal output acceptance, worker, controller, STOP
and operator integration. Validation must reuse the original RNG-preserving
function and carry the exact history across segments. The exporter must explicitly
map new accepted provider artifacts to its local object/COMMITTED-receipt interface,
referencing the two historical models without modifying their runs or pretending
they were newly trained. A bare Kaggle URL or COMPLETE status is insufficient.

The alternative direct Secrets/T1 route remains unqualified. User authorization
for Kaggle adaptation and standing experiments permits preparation of this new
runtime; it does not change old manifests or turn this draft into admission.
No claim is made that final-only Kaggle output meets the old persistence contract.

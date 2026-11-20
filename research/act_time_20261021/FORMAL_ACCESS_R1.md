# ACT formal36 access boundary R1

Delivery: `reports/act_time_20261021/ACCESS_R1_DELIVERY_001.json`.
Evidence: `reports/act_time_20261021/ACCESS_R1_VERIFICATION_001.json`.

`formal_access.Worker.boundary(unit)` runs before an episode OPEN. The original
host observation loop calls `formal_access.service()` for the matching request.
The producer callback must use S's pinned ACT-only export target and source.
The host adapter still needs this callback and its original guard/Contents/Drive
objects; this module does not allocate a runtime or run a separate observer.

The exchange is REQUEST → immutable candidate upload and full-byte readback →
OFFER → worker selection and request-bound namespace probe → ACTIVE → host
probe/slot readback and guard access update → CONFIRM → worker CONFIRMED → host
COMPLETE. Host COMPLETE is written only after consuming CONFIRMED. Every envelope
binds the task, owner, contract, data/model manifests, endpoint, UUID and namespace.

The host persists the exact request before entering the exporter. Repeated
identical requests reuse their recorded state. Reusing an id with different
content fails. Ambiguous exporter/upload/confirmation outcomes block progress;
they do not invoke another refresh or repeat a mutation. Only the original
read-only observation path may be retried by its existing transport policy.

The minimum lifetime must cover the next frozen unit and its save allowance.
R1 accepts an explicitly configured 120–3300 seconds and asks the existing S
exporter for another 60 seconds of exchange margin, within that exporter's
actual grant limit. These are access-admission checks, not a VM or user time cap.
The final host configuration must justify the value before live qualification.

Local tests use real temporary files with synthetic exporter, Contents and Drive
participants. They verify deduplication, confirmation order, probe binding,
wrong-owner/open/pending refusal, damaged bytes, atomic envelopes, and private
archive exclusion. The evaluator test checks that access failure leaves all36
episodes NOT_RUN. No actual grant refresh, provider call, VM, neural model or
native simulation is exercised by these tests. The test protection callback is
synthetic; actual Windows ACL and live ACT exchange qualification remain pending.

Current whole-task blockers are the formal host execute/bootstrap integration,
live ACT access qualification, DATA192's actual three delivery files, and the
formal96_7101 fixed5000 model. The completed historical engineering006 stays
closed. Next component delivery is
`reports/act_time_20261021/FORMAL_HOST_R1_DELIVERY_001.json`.

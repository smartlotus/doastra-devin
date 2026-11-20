# Training budget contract v2

This contract applies to newly frozen training runs. Experiment `sampling_20260924_002` remains a historical v1 run with its original 300-second cap, reports, checkpoints and comparison refusal.

## Evidence behind the admission margins

`TIMING_RECONCILIATION.json` records the v1 observations. The largest elapsed value at the step-0 checkpoint entry was 11.390 seconds. The balanced arm entered its final checkpoint at 316.578 seconds, 16.578 seconds beyond its cap. The largest final-checkpoint-entry-to-report interval was 7.625 seconds. These are observations from two runs, not worst-case guarantees.

V2 freezes three margins inside each run's existing `max_seconds` cap:

| Margin | Seconds | Admission use |
|---|---:|---|
| Initialization | 15 | Model setup or recovery begins only with more than initialization plus finalization margin remaining. |
| One update | 20 | A new update begins only with more than update plus finalization margin remaining. |
| Finalization | 10 | Reserve for committing the last full step and finishing allowed validation. |

The 15/20/10 values exceed the corresponding observed 11.390/16.578/7.625-second quantities. A longer indivisible operation can still exceed a cap. The run then records its real `overrun_seconds` and ends `BUDGET_OVERRUN`; no elapsed value is clipped and no extra seconds are added to the cap. A later microprofile must check whether these margins suit a new paired protocol.

## Clock scope and files

- `wall_seconds` starts at the first training worker process creation timestamp. It includes input preparation and clean pause waits across processes. UTC epoch timestamps locate sessions; wall time is observational because system time can change.
- `active_total_seconds` sums each worker session's monotonic duration. It starts after dataset verification, data wrapper and identity creation, resource preflight, source archive and manifest freeze. It includes model and optimizer setup, checkpoint restoration, initial validation, sampling, batch preparation, forward/backward/optimizer work, periodic telemetry, committed checkpoints and any final validation. This keeps the old `max_seconds` billing start and training-result cutoff. The terminal trace/report/ledger flush occurs after the active snapshot and is recorded in the ledger's `terminal_artifact_flush_outside_active_cutoff` stage and in wall time.
- Clean `PAUSED` time between worker sessions is excluded from active time. An interrupted `RUNNING` session has an unknown last interval; resume charges the wall gap since its latest durable heartbeat as a conservative active-time upper bound. If this consumes the cap, resume is refused.
- `BUDGET_LEDGER.json` is the worker's atomic, versioned timer record. `elapsed.json` retains the `seconds` compatibility field. The checkpoint stores the matching budget contract and an at-save-entry timer snapshot. The manifest and `TrainSpec` bind the contract and three margins to the run identity. Missing or unknown v2 fields fail closed.
- Aggregated stage seconds are recorded at stage boundaries and every ten updates or checkpoint. The ledger stores `accounted_active_stage_seconds` and `unattributed_active_seconds`; their sum must equal active time. Stage timers measure host-observed duration and include only CUDA synchronization already present in the numerical path. They do not claim isolated GPU kernel duration.
- New timing groups include model setup, initial/final validation, sample selection, batch materialization, host-observed forward/backward/optimizer work, checkpoint state serialization and commit, trace/pointer persistence, and telemetry persistence. The terminal report flush is measured separately outside active billing.

## Exit and acceptance

Before model setup, initial validation, each optimizer update, periodic checkpoint and final validation, the worker checks remaining active budget. Initial and final validation are optional when their admission margin is unavailable. A completed optimizer update is committed through a checksum-verified `.pending` checkpoint before `LATEST.json` moves. If that mandatory save begins below its margin or after the deadline, the worker records an event and completes the save; it does not interrupt a partial file to simulate a hard deadline.

On a budget or user-pause exit, final validation is skipped. `final_validation_l1` is `null` with a reason. The report separates `updates_complete`, `checkpoint_committed`, `budget_compliant`, `validation_complete` and final `status`. `COMPLETE` requires all four true. `BUDGET_OVERRUN` takes precedence if actual active time exceeds the cap, even when every planned update was performed. A terminal budget status cannot be resumed under the same run identity.

The two-arm comparator requires the v2 contract, complete checkpoint budget snapshot, matching active time, reconciled stage totals, final validation and `COMPLETE` status before inference. Historical v1 runs remain readable only when their legacy update, elapsed and final-validation fields are present and within their frozen cap. Future unknown versions are rejected. The old `500` versus `249` run stays non-comparable.

The frozen experiment specification also carries an independent total active-time cap and total update cap. The comparator checks both before prediction; each worker enforces its own arm cap. A later launch controller must also track any engineering wall-window cap before starting its second arm. No new pair has been launched under this contract.

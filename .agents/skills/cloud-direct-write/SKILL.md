---
name: cloud-direct-write
description: Run or recover Kaggle and Colab training, evaluation, and data pipelines. Covers saved versions, checkpoints, model export including KModel, cloud-side archival, and Drive full-byte readback.
---

# Cloud direct write

Keep the producer in the cloud. The compute runtime creates process artifacts in its working volume. It or a separately authorized cloud publisher uploads the complete artifact to durable storage, reads every stored byte back, and returns a small receipt. The local host keeps manifests, compact metrics, acceptance records, hashes, and cloud pointers.

For Kaggle submission, queue diagnosis, Secrets, Windows networking, environment pins, and cloud-to-cloud publication, read [Kaggle operations](references/kaggle-operations.md). For other providers, read [provider patterns](references/provider-patterns.md). For checkpoint selection, deployment exports including KModel, and offline evaluation, read [Kaggle model delivery](references/kaggle-model-delivery.md). Resolve the current run and owner from the project's handoff when available.

## Use this skill when

- A training or evaluation produces checkpoints, traces, archives, or datasets larger than the local result budget.
- A cloud notebook or VM can reach Drive, S3, GCS, Azure Blob, or another durable object store.
- A run must pause and resume without replaying completed scientific work.
- Multiple cloud runs must share a destination without overwriting each other's evidence.

## Required invariants

1. Store credentials in the provider's secret manager or runtime environment. Never put OAuth values, API keys, or refresh tokens in source, notebooks, receipts, logs, Git, or command arguments.
2. Give every run a unique immutable object name containing the experiment line, revision, and archive digest prefix.
3. Create the archive inside the cloud runtime. Do not download the archive to the local host before upload.
4. Record the archive byte count and SHA-256 before upload. Use a resumable upload for large objects.
5. Read every uploaded byte back through the provider API and independently compute its SHA-256. Require matching object identity, destination, size, and digest. Metadata checks complement this full readback.
6. Write the receipt atomically. A receipt is valid only when it contains the provider file ID, object name, size, digest, provider readback status, run identity, and `automatic_replay: false`.
7. Collect bounded receipts and compact results on the host. Collect named, size-bounded model files or a deployment package when verification or delivery requires them. Keep bulk artifacts and complete run archives in cloud storage.
8. Use one writer for each run. Independent runs may execute in parallel when they have unique object names and isolated working directories. Never let two workers mutate the same archive or acceptance ledger.
9. A retry after an uncertain upload must reconcile the same run identity and any recorded upload session. Completed scientific work stays closed. Refreshing credentials or a signed source URL retains the original archive identity and reserved destination object.
10. Preserve frozen run order, seeds, finite budgets, UNKNOWN exclusions, and ledger ownership across compute, publication, and recovery. Record compute completion, durable acceptance, and scientific qualification independently.

## Operating sequence

1. Freeze the run identity, inputs, split, seed, budget, expected outputs, destination folder, and stopping condition.
2. Verify cloud prerequisites. Check network access, destination identity, secret availability, free cloud working space, and the provider's runtime limit.
3. Qualify a new or materially changed route with a tiny upload and full readback probe. Reuse applicable accepted route evidence when its relevant identity and permissions still match. Keep probe work separate from scientific evaluation.
4. Build the training or evaluation package in the cloud working directory. Include a manifest with every member's relative path, byte count, and SHA-256.
5. Run the scientific workload once. Write native evidence and compact summaries into the same cloud working directory.
6. Create and upload one archive. Use a resumable session, validate the upload endpoint, and retain the provider file ID.
7. Perform full byte readback. Withhold archive acceptance if the provider returns a different size or digest, if the destination folder is wrong, or if the provider identity is ambiguous. Keep completed computation closed while reconciling publication.
8. Emit a small receipt and compact result files. The local collector verifies the exact saved provider version, receipt hashes, archive metadata, and acceptance ledger before changing local state.
9. Reclaim local staging after the cloud receipt, local results, and recovery pointer are persisted. At a meaningful delivery or handoff, fold verified reusable fixes into the closest skill reference and keep the run-specific evidence in the project.

## Provider routing

- **Kaggle notebooks**. Choose the existing qualified route. Direct notebook publication needs Internet and a runtime-attached Secret. Offline compute can use versioned cloud inputs and a separately authorized cloud publisher that sends the original saved archive to Drive. `UserSecretsClient` is runtime-only, and API Save attachment behavior needs actual verification. Follow the [Kaggle operations reference](references/kaggle-operations.md) for both routes.
- **Colab**. Prefer a native Drive mount when the notebook is owned by the intended account. Otherwise use a runtime secret and the Drive API. Verify the mounted destination and perform the same size and SHA-256 readback.
- **Generic cloud VM or container**. Use the provider's workload identity, secret manager, or short-lived environment credential. Keep the archive in the cloud bucket and return a stable object pointer plus the compact receipt. Deliver any temporary signed access separately through the authorized protected channel.

## Receipt contract

Use a schema equivalent to:

```json
{
  "schema": "cloud-direct-write-v1",
  "status": "FULL_BYTE_SHA256_PASS",
  "run_id": "line-revision-attempt",
  "archive": {"name": "...", "bytes": 0, "sha256": "..."},
  "uploaded": {"file_id": "...", "name": "...", "bytes": 0, "sha256": "...", "provider_readback": "FULL_BYTE_SHA256_PASS"},
  "compact_results": [{"name": "...", "bytes": 0, "sha256": "..."}],
  "automatic_replay": false
}
```

Keep provider-specific fields alongside this contract. A provider status, notebook completion badge, or local copy alone does not prove durable storage.

## Update operational knowledge

At a verified delivery, handoff, or recovered incident, review the run's outcome and effective fix. Fold reusable decisions into the closest existing reference and replace stale advice at its source. Keep account details, run IDs, full logs and project-only constraints in the project evidence.

Use a small delegated evidence review when it saves context. Give it the relevant paths and symptoms, ask for compact findings, and keep one writer for the skill. Review proposed changes against the original receipts, validate links and behavior affected by the change, and include the skill update in the existing checkpoint. Leave the skill unchanged when the run adds no verified reusable lesson.

## When another AI takes over

Tell it to read this skill and provide the run identity, provider reference, destination folder, receipt path, compact-result path, and current provider status. Ask it to reconcile the same run before retrying, preserve accepted ledger order and unknown exclusions, verify the cloud object by ID and full digest, and keep raw archives in cloud storage.

## Stop conditions

Before starting a workload that depends on durable publication, verify the selected route's destination, required credential access, inputs and resource budget. Apply a failed prerequisite to the affected step and continue independent preparation within its authorization. A separate cloud publisher uses its own authorized credential path. Preserve staging until the upload receipt and full byte readback are available, and retain failed records and provider identity for reconciliation. A user's pause remains effective during documentation, skill maintenance and read-only closeout.

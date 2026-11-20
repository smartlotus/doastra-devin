# T1 safe-boundary handoff proposal

Status: OFFLINE_INTERFACE_PROPOSAL_NOT_CLOUD_QUALIFIED. Original public source and active contracts remain frozen. See observations/T1_INTERFACE_DIAGNOSIS_20261021.json for original evidence.

B1 initial publication passed; qualification renewal forced refresh passed but nested kernel activation CLI exceeded its local wait. Its remote activation outcome is not known. The existing hook correctly returned no-new-work and no-sync; 35 committed demonstrations were retained. This does not establish a Google authorization failure or a circular wait.

## New version interface

1. Original controller uploads an immutable access-only candidate through Contents, downloads it and verifies all bytes/SHA. Emit an offer with request ID, exact endpoint, owned private path, SHA and actual expiry. Status is CANDIDATE_READBACK_ONLY. No refresh/client secret or credential text appears in evidence.
2. Original worker at a closed safe boundary validates request/endpoint/path/SHA/expiry and refuses open roots or in-flight scientific writes. It performs the same-filesystem atomic slot activation inside its existing process, preserving the prior slot until validation. No new notebook/kernel execution is requested.
3. The existing ShortAuth object reads the replaced slot and completes a provider write/readback probe. Only then emit ACTIVE_AND_PROVIDER_VERIFIED and allow the next unit. Corruption, missing acknowledgment or insufficient lifetime leaves admission closed.

A candidate readback alone MUST NOT satisfy the old controller_access.tick publisher contract. This requires an explicit versioned handshake; it is not a drop-in change to frozen controller_access.py. B1 owns its worker integration; public owns a future shared offer/receipt interface. No extra daemon, scheduler or VM is part of this proposal.

M2 already uses immutable slot selection via a complete verified response, so the failing B1 activation exec is not in its publisher. Smol uses a related promotion RPC but actual publication succeeded; do not infer the same fault without its logs.

Next verification: bounded local real-file/same-client tests for corrupt hash, expiry, open-root/in-flight refusal and lost acknowledgment; then a separately authorized real-VM acceptance. No cloud recovery guarantee is claimed here.

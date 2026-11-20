# Prospective MX prefix publication repair

This is a local, source-bound repair candidate, not an admitted packet or a new launch. Old packet010, launch004/005/006 sources, MX007 and its failed run are unchanged.

The first prefix publication generates `MX-FORMAL-f6060a1f5ef8-PREFIX-MODEL_CALLS.json`. The exact transport rejects the period before source digest or provider access. Replace only the prefix publication label expression with `PREFIX-` plus the existing canonical-JSON SHA256 `digest(relative_path)`. Original relative paths remain the keys of `provider_receipts`; file bytes, sorting, publication count and full provider readback requirements remain unchanged. Hashing the entire relative path avoids flattening collisions and gives fixed 94-character full generation identifiers.

`repair.py` requires original prefix SHA256 `3bba7d0ae02148c67de70af939bf7567301e36f7f4f3f679a4846ba91c58dffa`, changes exactly one expression, and writes exclusively to a new path. Generated `prefix_prospective.py` SHA256 is `5cdc7f95305f6bb34d89733c8d40f6d5e1044686f352314a6f7b4435c1755c16`. It is not imported or executed by any live worker.

Validation: `python -B -m unittest research.mx_kaggle_20261026.private_exchange001.launch007_repair001.test_repair -v` passed 4 tests on Windows. Tests extract and execute the actual old/new publication loop AST against all nine archived prefix files and the exact original identifier function. Old Store.put fails before any source/provider access; new labels validate and preserve every receipt key; source drift and output overwrite are refused. No model, GPU, native simulation, credentials or network is used. Stub publication acceptance is not real provider acceptance.

Root next reentry:

1. Retain MX007 `FAILED_NO_AUTOMATIC_REPLAY`, its consumed prefix and all older FAIL/UNKNOWN records. Do not resume MX007 or manufacture PREFIX_ACCEPTANCE.
2. Independently review this one-expression change. Integrate it only as an explicit new prospective source revision using the existing admission/source-binding mechanism. The original frozen packet and source validators must remain intact; this candidate alone is not launch-ready. Do not replace a file in packet010 or rewrite old hashes to pass validation.
3. Freeze a new run identity with original scientific scope: C0/C1 250 updates each, 24 development episodes, same inputs/seeds/thresholds. A fresh prerequisite prefix has its original 49-control/2450-physics/2-neural-call cost; account for MX007's already consumed prefix separately. Preserve the existing finite 4800-second provider envelope, 2400-second worker envelope, 600-second publication/600-second drain reserves and launch006 queue bound unless separately justified as a new revision.
4. Root alone publishes/adopts new source and grants, checks actual capacity and performs the original entry/observer flow. Required next evidence is real prefix provider receipts plus PREFIX_ACCEPTANCE, followed by genuine training/episode records; source tests cannot establish these.

Stop after this concrete defect is fixed and verified. No added diagnostic training/native workload, no broader transport relaxation, no extra seeds or budget expansion.

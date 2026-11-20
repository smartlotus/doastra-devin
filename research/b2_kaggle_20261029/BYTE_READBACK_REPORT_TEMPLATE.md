# B2 byte-level readback report (081)

Status: `PLANNED` / `BYTE_READBACK_PASS` / `BYTE_READBACK_INCOMPLETE_OR_MISMATCH`

## Inputs

- Materialization: `reports/b2_kaggle_20261026/student_forward073/revision002/final001/MATERIALIZATION.json`
- Packet dataset/version/file: `lotus30/b1-paired-inputs-20261027-g002-bin` / `1` / `INPUT_PACKET.tar.bin`
- Trace dataset/version/file: `lotus30/b1-historical886101-input008` / `1` / `historical_evidence.bin`
- Local readback root: `<operator supplied path>`
- Model expected bytes/SHA-256: `48,525,176` / `48bb02e...31513`

## Verification

Record the JSON output from `byte_readback081.py --root ...`. Every declared file and every one of the 120 packet members must have exact size and SHA-256 equality. Extra archive members are a mismatch.

## Space and stop boundary

Before any provider download, record free bytes and require at least `min_free_after_bytes` plus the declared payload and overhead. Stop before extraction or execution if version, file size, or hash is unknown/mismatched; preserve the bytes and report `UNKNOWN` rather than retrying. This draft performs zero provider calls, reads no credentials, launches no cloud task, and does not alter frozen source or old run state.

## Evidence limits

Passing byte checks proves materialized bytes match the frozen manifest. It does not prove provider release identity, runtime compatibility, model execution, or scientific success. Provider identity and release evidence must be attached separately by the authorized root writer.

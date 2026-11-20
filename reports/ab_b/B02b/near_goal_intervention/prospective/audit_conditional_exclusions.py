"""Compare sealed B roots with the accepted historical reconstruction vetoes."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile

import seal_roots as seal


ROLE = "CONDITIONAL_PINNED_RECONSTRUCTION_VETO_ONLY"
SOURCE_RUNS = {"G03": "g03_peval_v2_92059f43fbd0", "G04": "g04_fewstep_9efc1be07c05"}


def compare(payload, manifests, native, expected_source, comparator):
    assert payload["role"] == ROLE and payload["original_native_state"] == "UNKNOWN"
    assert payload["preserved_UNKNOWN_ids"] == list(seal.ACT_UNKNOWN)
    assert payload["historical_physical_states_admitted"] is False and payload["physical_exclusions_admitted"] is False
    seen = {}
    original_order = [(cohort, *slot) for cohort, slots in manifests.items() for slot in slots]
    for order, (row, original) in enumerate(zip(payload["rows"], original_order, strict=True)):
        assert row["order"] == order and row["role"] == ROLE and row["original_native_state"] == "UNKNOWN"
        cohort = row["cohort"]
        slot = (row["reset_seed"], row["observation_id"])
        assert (cohort, *slot) == original
        assert (cohort, slot) not in seen
        assert row["source_pin"]["archive_sha256"] == expected_source
        assert row["source_pin"]["member"] == f"worker/capture_compatibility/rows/{order:03}_{cohort}_{slot[0]}.npz"
        seen[cohort, slot] = row["configuration"]
    assert len(seen) == 50 and Counter(key[0] for key in seen) == {"G03": 25, "G04": 25}
    assert {(cohort, slot) for cohort, slots in manifests.items() for slot in slots} == set(seen)
    candidates = {}
    for row in native["rows"]:
        if row["role"] != "REGISTERED_PROSPECTIVE_SEED":
            continue
        fields = row["native_fields"]
        candidates[row["id"]] = fields
    assert len(candidates) == 168
    collisions = [(key[0], key[1][0], candidate) for key, original in seen.items()
                  for candidate, config in candidates.items() if comparator(original, config)]
    return dict(status="CONDITIONAL_RECONSTRUCTIONS_COMPARED", comparison_count=50*len(candidates),
                sealed_candidates=len(candidates), archived_vetoes=len(seen),
                unknown_original_states=50, original_state_scope_unchanged=True,
                collisions=collisions, v1_physical_exclusions_passed=False,
                omitted_goal_rotation_is_conservative=True, prospective_outcomes_opened=0)


def main():
    area = seal.RUNTIME / "near_goal_conditional_exclusion_001"
    assert not area.exists()
    sys.path.insert(0, str(seal.HERE.parent/"colab"))
    import operate_native_prefix as op

    source = seal.A_WORK / "reports/ab_a_next/capture_projection_cloud_001"
    acceptance = seal.read(source/"VERIFICATION.json")
    archive = acceptance["durable"]
    assert archive["provider_readback"] == "FULL_BYTE_SHA256_PASS" and 0 < archive["bytes"] < 64000
    pin = acceptance["configuration_file"]
    drive = op.relay.drive_session(op.ROOT)
    with drive.request("GET", f"{op.relay.DRIVE}/{archive['file_id']}", params={"alt": "media"}, stream=True) as response:
        raw = response.raw.read(archive["bytes"]+1, decode_content=True)
    assert len(raw) == archive["bytes"] and sha256(raw).hexdigest() == archive["sha256"]
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as package:
        record = package.getmember(pin["name"])
        assert record.isfile() and record.size == pin["bytes"]
        payload = package.extractfile(record).read(pin["bytes"]+1)
    assert len(payload) == pin["bytes"] and sha256(payload).hexdigest() == pin["sha256"]
    manifests = {cohort: seal.ROOT/"runs"/name/"OBSERVATION_MANIFEST.json" for cohort, name in SOURCE_RUNS.items()}
    states = seal.TARGET / "NATIVE_RESET_RECORDS.json"
    sealed = seal.read(seal.TARGET/"INDEPENDENT_AUDIT.json")
    assert seal.proof(states) == sealed["full_native_records"]
    order = {cohort: [(row["reset_seed"], row["observation_id"]) for row in seal.read(path)["manifest"]]
             for cohort, path in manifests.items()}
    comparator = seal.HELPERS / "reset_configuration_cpu.py"
    sys.path.insert(0, str(comparator.parent))
    from reset_configuration_cpu import same_configuration, TOLERANCES

    result = compare(json.loads(payload), order, seal.read(states), acceptance["original_capture_archive_sha256"],
                     same_configuration)
    result.update(source_configuration=pin, archive=archive, resolved_original_manifests={
        cohort: seal.proof(path) for cohort, path in manifests.items()}, sealed_records=seal.proof(states),
        historical_original_observations_used_only_for_identity=True,
        conservative_comparator=seal.proof(comparator), comparison_tolerances=TOLERANCES)
    area.mkdir()
    seal.write(area/"INDEPENDENT_AUDIT.json", result)
    print(json.dumps({key: result[key] for key in ("status", "comparison_count", "collisions", "unknown_original_states")}))


if __name__ == "__main__":
    main()

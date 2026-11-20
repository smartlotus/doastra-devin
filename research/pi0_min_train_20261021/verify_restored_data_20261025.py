"""Re-audit the already restored Pi0 data without provider or model access.

This is deliberately read-only: it consumes the existing delivery, transport
receipt, unpacked dataset, and DATA_BOUND case/host files.  It never downloads,
refreshes credentials, constructs a model, or changes the bound artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path

from .core import read, sha, write
from .platform_v1.binding import bind_delivered_data


EXPECTED_STATUS = "DATA_BOUND_NOT_TRAINING"
EXPECTED_CASE_STATUS = "DATA_BOUND_WAIT_OPERATIONAL_ADMISSION"


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit(project: Path, report: Path) -> dict:
    final_path = report / "FINAL.json"
    final = read(final_path)
    if final.get("status") != EXPECTED_STATUS:
        raise ValueError("unexpected restore status: " + str(final.get("status")))

    delivery = project / "reports/pi0_min_train_20261021/mainline_delivery_20261025_001"
    unpacked = project / ".runtime/pi0_data_restore_20261025_001/unpacked"
    # finalize_data records the actual extracted root in its bound data section.
    archive = Path(final["data"]["transport_verification"]["archive_path"])
    descriptor = Path(final["data"]["transport_verification"]["descriptor_path"])
    receipt = report / "TRANSPORT.json"
    case = Path(final["case"])
    host = Path(final["host"])
    if not archive.is_file() or not descriptor.is_file() or not receipt.is_file():
        raise FileNotFoundError("restored transport artifacts are incomplete")
    if not case.is_file() or not host.is_file():
        raise FileNotFoundError("bound case/host artifacts are incomplete")

    case_data = read(case)
    host_data = read(host)
    if case_data.get("status") != EXPECTED_CASE_STATUS:
        raise ValueError("unexpected case status: " + str(case_data.get("status")))
    if host_data.get("status") != EXPECTED_CASE_STATUS:
        raise ValueError("unexpected host status: " + str(host_data.get("status")))
    if final.get("execution_authorized") is not False:
        raise ValueError("restored data unexpectedly authorizes execution")
    if final.get("credential_refreshes") != 0 or final.get("VM_requests") != 0:
        raise ValueError("offline audit found runtime side effects in final receipt")

    # Re-run the exact binding checks against the existing unpacked root.  The
    # transport receipt is required, so host JSON cannot masquerade as proof.
    result = bind_delivered_data(
        delivery,
        unpacked,
        read(delivery / "INTERFACE.json"),
        receipt,
    )
    expected_archive = final["data"]["provider_ref"]["artifact"]
    archive_sha = _digest(archive)
    if archive.stat().st_size != expected_archive["bytes"] or archive_sha != expected_archive["sha256"]:
        raise ValueError("restored archive differs from bound provider artifact")
    if result["manifest_sha256"] != final["data"]["manifest_sha256"]:
        raise ValueError("re-audited manifest differs from final receipt")
    return {
        "status": "PI0_RESTORED_DATA_OFFLINE_REAUDIT_PASS",
        "source_final": str(final_path.relative_to(project)),
        "delivery": str(delivery.relative_to(project)),
        "case_status": case_data["status"],
        "host_status": host_data["status"],
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha,
        "descriptor_sha256": sha(descriptor),
        "manifest_sha256": result["manifest_sha256"],
        "stats_sha256": result["stats_sha256"],
        "selection_sha256": result["provider_ref"]["selection_sha256"],
        "provider_parts": len(result["provider_ref"]["parts"]),
        "execution_authorized": False,
        "actual_provider_calls": 0,
        "actual_model_loads": 0,
        "actual_optimizer_updates": 0,
        "actual_native_steps": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/pi0_min_train_20261021/data_restore_20261025_001"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    report = (project / args.report).resolve() if not args.report.is_absolute() else args.report.resolve()
    output = (project / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    result = audit(project, report)
    write(output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Keep long pilot leases within short-lived private Drive credentials."""
import json
from pathlib import Path
import time


MIN_UPLOAD_REMAINING = 90
RENEWAL_LEAD = 2700
TOKEN_FILE = "PILOT_DRIVE_ACCESS.once.json"


def plan(expiry, lease_end, now):
    if expiry >= lease_end + MIN_UPLOAD_REMAINING:
        return None
    renew_at = lease_end - RENEWAL_LEAD
    if not now < renew_at < expiry - MIN_UPLOAD_REMAINING:
        raise TimeoutError("Initial short-lived Drive access cannot cover the renewal window")
    return renew_at


def deliver_if_due(content, drive, run, scope, renewal_epoch, epoch=None):
    """Send one renewed short-lived credential through the exact owned Contents path."""
    if epoch is None:
        epoch = time.time()
    receipt = run / "PILOT_DRIVE_RENEWAL.json"
    if renewal_epoch is None or epoch < renewal_epoch or receipt.exists():
        return
    intent = run / "PILOT_DRIVE_RENEWAL_INTENT.json"
    with intent.open("x", encoding="utf-8") as f:
        json.dump(dict(issued_epoch=epoch, maximum_provider_puts=1), f)
    drive.access_token = ""
    drive._refresh_if_needed()
    if drive.expiry < scope["lease_end_epoch"] + MIN_UPLOAD_REMAINING:
        raise TimeoutError("Renewed Drive access expires before the exact lease release window")
    target = f"content/{scope['run_id']}/{TOKEN_FILE}"
    access = json.dumps(dict(access_token=drive.access_token, expiry_epoch=drive.expiry), allow_nan=False)
    content._request("PUT", target, json_data=dict(name=TOKEN_FILE, path=target, type="file",
                                                   format="text", content=access))
    with receipt.open("x", encoding="utf-8") as f:
        json.dump(dict(issued_epoch=epoch, expiry_epoch=drive.expiry, scoped_contents_puts=1,
                       refresh_material_sent=False), f)


def select_upload_token(directory, access, closeout_epoch, *, now=time.time, sleep=time.sleep):
    """Consume a renewed credential if the original access cannot finish the upload."""
    replacement = Path(directory) / TOKEN_FILE
    while now() < closeout_epoch - MIN_UPLOAD_REMAINING:
        if replacement.is_file():
            ticket = json.loads(replacement.read_bytes())
            replacement.unlink()
            if ticket["expiry_epoch"] < now() + MIN_UPLOAD_REMAINING:
                raise TimeoutError("Renewed upload access expires too soon")
            return ticket["access_token"]
        if access["drive_access_expiry"] >= now() + MIN_UPLOAD_REMAINING:
            return access["drive_access"]
        sleep(2)
    raise TimeoutError("No short-lived credential available before archive closeout")

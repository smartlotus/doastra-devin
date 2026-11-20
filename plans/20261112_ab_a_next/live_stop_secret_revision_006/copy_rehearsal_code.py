"""User-run helper: copy the exact A-line rehearsal code, with no credentials."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

EXPECTED_SHA256 = "4ccf96aab541e91fdf75d04e67406d251a97eb7f3942de0aaf6c554787251ba7"


def source():
    body = Path(__file__).with_name("notebook.ipynb").read_bytes()
    if hashlib.sha256(body).hexdigest() != EXPECTED_SHA256:
        raise ValueError("The frozen A-line revision changed")
    rows = [row for row in json.loads(body)["cells"] if row["cell_type"] == "code"]
    if len(rows) != 1:
        raise ValueError("Expected exactly one code cell")
    code = "".join(rows[0]["source"])
    compile(code, "A_line_rehearsal", "exec")
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        code = source()
        if args.check_only:
            print("Pinned A-line code verified. No clipboard or cloud changes.")
        else:
            subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                            "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                           input=code.encode("ascii"), capture_output=True, check=True, timeout=15)
            print("Copied the frozen A-line rehearsal CODE, not credential values.")
            print("In the existing A Notebook, click inside its single code cell.")
            print("Use Ctrl+A, then Ctrl+V to replace the code cell contents.")
            print("Keep CPU, Internet ON, Private and the A-line Secret attached.")
            print("Select Save Version > Save & Run All ONCE as version 7.")
            print("Do not click Run All first. Tell the A coordinator when version 7 starts.")
    except Exception as error:
        print("A-line code preparation failed:", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

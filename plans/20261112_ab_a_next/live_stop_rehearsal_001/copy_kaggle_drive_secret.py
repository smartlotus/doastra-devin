"""User-run clipboard helper for the A-line Secret and existing Drive authorization."""

import argparse
import configparser
import json
import os
from pathlib import Path
import subprocess

SECRET_NAME = "DOASTRA_GDRIVE_OAUTH_JSON02FORALINE"


def existing_credential():
    config = configparser.ConfigParser(interpolation=None)
    config.read(Path(os.environ["APPDATA"]) / "rclone/rclone.conf", encoding="utf-8")
    remote = config["gdrive"]
    if remote["type"] != "drive" or remote["scope"] != "drive.file":
        raise ValueError("The existing Drive remote has a different type or scope")
    token = json.loads(remote["token"])
    result = {
        "client_id": remote["client_id"],
        "client_secret": remote["client_secret"],
        "refresh_token": token["refresh_token"],
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    if any(not isinstance(value, str) or not value.strip() for value in result.values()):
        raise ValueError("The existing authorization has an empty field")
    return json.dumps(result, ensure_ascii=True, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        credential = existing_credential()
        if args.check_only:
            print("The rclone gdrive authorization has the expected fields and scope.")
        else:
            subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", "Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                input=credential.encode("ascii"), check=True, capture_output=True, timeout=15,
            )
            print("Copied the current rclone authorization to the clipboard.")
            print("A-line target Secret:", SECRET_NAME)
            print("Leave the shared DOASTRA_GDRIVE_OAUTH_JSON secret unchanged.")
            print("This helper does not modify any Kaggle Secret or Google authorization.")
            print("After saving, copy ordinary text to replace the clipboard contents.")
    except Exception as error:
        print("Could not prepare the existing rclone authorization:", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

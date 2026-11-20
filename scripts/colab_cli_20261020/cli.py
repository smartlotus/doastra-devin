"""Run the official Colab CLI with project-local credentials and session state."""
from pathlib import Path
import os
import sys
import logging
import json
import builtins
import io
import re


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / ".runtime" / "colab_cli_20261020"
PRIVATE = RUNTIME / "private"
OWN_SESSION = "pusht-mainline-env-cpu-20261020"
COLLECTION_SESSION = "pusht-mainline-collect-cpu-20261020"
RECONCILE_SESSION = "pusht-mainline-reconcile-cpu-20261021"
POOL_A_SESSION = "pusht-mainline-pool-a160-cpu-20261021"
POOL_A_RECOVERY_SESSION = "pusht-mainline-pool-a160-recovery-cpu-20261021"
OWN_CPU_SESSIONS = {OWN_SESSION, COLLECTION_SESSION, RECONCILE_SESSION, POOL_A_SESSION, POOL_A_RECOVERY_SESSION}


class RedactedOutput:
    def __init__(self,stream):self.stream=stream
    def write(self,value):
        safe=re.sub(r'(?i)(colab-runtime-proxy-token|access_token|refresh_token|authorization_code)=([^&\s\"\'<>]+)',
                    lambda match:match.group(1)+'=[REDACTED]',value)
        return self.stream.write(safe)
    def flush(self):return self.stream.flush()
    def __getattr__(self,name):return getattr(self.stream,name)


def check_scope(arguments):
    """Control only explicitly named PushT mainline CPU preparation/collection VMs."""
    if not arguments or arguments[0] in {"help", "version", "sessions", "usage"}:
        return
    if "--help" in arguments or "-h" in arguments:
        return
    allowed = {"new", "status", "stop", "exec", "upload", "download", "ls", "drivemount", "url"}
    if arguments[0] not in allowed:
        raise SystemExit("This project wrapper is restricted to PushT mainline preparation commands.")
    names = []
    for index, argument in enumerate(arguments):
        if argument in {"-s", "--session"} and index + 1 < len(arguments):
            names.append(arguments[index + 1])
        elif argument.startswith("--session="):
            names.append(argument.split("=", 1)[1])
    if len(names)!=1 or names[0] not in OWN_CPU_SESSIONS:
        raise SystemExit("Specify exactly one named PushT CPU session; other projects/branches are outside this executor's scope.")
    if arguments[0] == "new":
        if any(arg.startswith(("--gpu", "--tpu")) for arg in arguments):
            raise SystemExit("This environment-preparation entry creates a CPU VM only; formal training needs its own qualified contract.")
        sessions = PRIVATE / "sessions.json"
        if sessions.exists():
            data = json.loads(sessions.read_text())
            if names[0] in data.get("sessions", data):
                raise SystemExit("The named session is already registered; inspect status instead of allocating a duplicate.")
    return names[0]


def main():
    if sys.platform != "linux":
        raise SystemExit("Use Colab_CLI.bat to run this official Linux CLI through Ubuntu WSL.")
    sys.stdout=RedactedOutput(sys.stdout);sys.stderr=RedactedOutput(sys.stderr)
    consent_confirmed = "--drive-consent-confirmed" in sys.argv
    if consent_confirmed:
        sys.argv.remove("--drive-consent-confirmed")
        if sys.argv[1:2] != ["drivemount"]:
            raise SystemExit("Drive confirmation acknowledgement is valid only for drivemount.")
    requested_session=check_scope(sys.argv[1:])
    os.umask(0o077)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    for key, relative in {
        "XDG_CONFIG_HOME": "config",
        "XDG_CACHE_HOME": "cache",
        "PIP_CACHE_DIR": "cache/pip",
        "JUPYTER_CONFIG_DIR": "jupyter/config",
        "JUPYTER_DATA_DIR": "jupyter/data",
        "JUPYTER_RUNTIME_DIR": "jupyter/runtime",
        "IPYTHONDIR": "ipython",
    }.items():
        destination = RUNTIME / relative
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(destination)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import colab_cli.auth as auth
    # The official package otherwise hard-codes ~/.config/colab-cli/token.json.
    # Redirect storage only; OAuth scopes and exchange behavior remain upstream.
    auth.TOKEN_CONFIG_PATH = str(PRIVATE / "token.json")
    import colab_cli.common as common
    from colab_cli.history import HistoryLogger
    from colab_cli.state import SettingsStore, Settings
    common.state._settings_store = SettingsStore(str(PRIVATE / "settings.json"))
    if not (PRIVATE / "settings.json").exists():
        common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history = HistoryLogger(str(PRIVATE / "history"))

    def local_logging(log_to_stderr):
        handlers = [logging.FileHandler(PRIVATE / "colab.log")]
        if log_to_stderr:
            handlers.append(logging.StreamHandler())
        logging.basicConfig(level=logging.WARNING, handlers=handlers, force=True)

    import colab_cli.cli as upstream
    upstream.setup_logging = local_logging
    if consent_confirmed:
        from colab_cli.commands import automation

        def acknowledged_terminal(path, *args, **kwargs):
            # User has already completed Google's consent page and confirmed it
            # in chat. A newline acknowledges that fact; the Google backend
            # still checks consent before it propagates any credentials.
            if path == "/dev/tty":
                return io.StringIO("\n")
            return builtins.open(path, *args, **kwargs)

        automation.open = acknowledged_terminal
    history_file = PRIVATE / "history" / ((requested_session or OWN_SESSION) + ".jsonl")
    history_offset = history_file.stat().st_size if history_file.exists() else 0
    command = sys.argv[1:2]
    sys.argv = ["colab", "--auth=oauth2", "--config", str(PRIVATE / "sessions.json"), *sys.argv[1:]]
    try:
        upstream.main()
    except SystemExit as exit_status:
        if exit_status.code not in (0, None):
            raise
    # Upstream exec prints remote tracebacks but may still exit zero. Check only
    # records appended by this invocation, so an earlier failure stays historical.
    if command and command[0] in {"exec", "drivemount"} and history_file.exists():
        with history_file.open("rb") as history:
            history.seek(history_offset)
            for line in history:
                record = json.loads(line)
                if any(output.get("output_type") == "error" for output in record.get("outputs", [])):
                    raise SystemExit("Remote Python failed; see the displayed traceback and preserve its receipts.")


if __name__ == "__main__":
    main()

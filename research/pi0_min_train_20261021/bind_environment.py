"""Capture exact upstream small sources without installing into any environment."""
from pathlib import Path
import hashlib
import urllib.request
from .core import sha, write

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/pi0_min_train_20261021"
LEROBOT = "8fff0fde7c79f23a93d845d1a50e985de01f8b8a"
TRANSFORMERS = "dcddb970176382c0fcf4521b0c0e6fc15894dfe0"


def main():
    requests = [("huggingface/lerobot", LEROBOT, "pyproject.toml"),
        ("huggingface/transformers", TRANSFORMERS, "setup.py"),
        ("huggingface/transformers", TRANSFORMERS, "src/transformers/models/siglip/check.py")]
    requests += [("huggingface/lerobot", LEROBOT, "src/lerobot/policies/pi0/" + name)
                 for name in ("configuration_pi0.py", "modeling_pi0.py", "processor_pi0.py")]
    receipts = []
    for repo, revision, name in requests:
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response: data = response.read()
        dest = REPORT / "upstream_sources" / repo.split("/")[-1] / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream: stream.write(data)
        row = dict(url=url, revision=revision, path=dest.relative_to(ROOT).as_posix(), sha256=sha(dest), bytes=len(data))
        if repo.endswith("lerobot") and "/pi0/" in name:
            installed = Path("C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/Lib/site-packages") / name.removeprefix("src/")
            row.update(installed_sha256=sha(installed), exact_installed_match=sha(installed)==sha(dest))
            if not row["exact_installed_match"]: raise ValueError("Installed pi0 source differs from frozen tag")
        receipts.append(row)
    write(ROOT / "plans/pi0_min_train_20261021/ENVIRONMENT_SOURCE_LOCK.json",
        dict(lerobot_commit=LEROBOT, transformers_commit=TRANSFORMERS, receipts=receipts,
             isolation="TASK_LOCAL_RESTORED_ENV_ONLY", shared_environment_mutations=0,
             construct_check="transformers.models.siglip.check; no placeholder or bypass",
             actual_installation="NOT_RUN", actual_pi0_model="NOT_CONSTRUCTED"))
    print("Pinned upstream pi0 source matches all three installed core sources")


if __name__ == "__main__": main()

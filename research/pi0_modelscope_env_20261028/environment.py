"""Staged, fail-closed HIP environment preparation. No work on import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

COMMITS = {"lerobot": "8fff0fde7c79f23a93d845d1a50e985de01f8b8a",
           "transformers": "dcddb970176382c0fcf4521b0c0e6fc15894dfe0"}
VERSIONS = {"lerobot": "0.4.4", "transformers": "4.53.3", "tokenizers": "0.21.4", "scipy": "1.14.1"}
NATIVE_VERSIONS = {"numpy": "2.2.6", "mujoco": "3.3.7", "pillow": "11.3.0",
                   "pyopengl": "3.1.10", "glfw": "2.11.0"}
VERSIONS.update(NATIVE_VERSIONS)
FLOOR = 3 * 1024**3
TTL = 900


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def protected(name):
    name = canonical(name)
    return name in {"torch", "torchvision", "torchaudio"} or any(
        token in name for token in ("nvidia", "triton", "cuda", "rocm"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)


def run(argv, timeout=180, log=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PIP_CONFIG_FILE=os.devnull,
               PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1")
    # Do not let ambient pip flags alter the reviewed command.
    for key in list(env):
        if key.startswith("PIP_") and key not in {"PIP_CONFIG_FILE", "PIP_NO_INPUT", "PIP_DISABLE_PIP_VERSION_CHECK", "PIP_NO_CACHE_DIR"}:
            del env[key]
    stream = Path(log).open("x", encoding="utf-8") if log else None
    try:
        process = subprocess.Popen(list(map(str, argv)), env=env, text=True,
                    start_new_session=(sys.platform == "linux"),
                    stdout=stream if stream else subprocess.PIPE,
                    stderr=subprocess.STDOUT if stream else subprocess.PIPE)
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # This process group was created by this call; never target a shared group.
            if sys.platform == "linux":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv, stdout, stderr)
        return None if stream else json.loads(stdout)
    finally:
        if stream:
            stream.close()


PROBE = r'''
import hashlib, importlib.metadata as m, json, platform, re, sys
import torch
rows=[]
def row(d):
 return {'name': d.metadata['Name'], 'version': d.version,
              'location':str(d.locate_file('')),
              'metadata_sha256':hashlib.sha256((d.read_text('METADATA') or '').encode()).hexdigest(),
              'direct_url':d.read_text('direct_url.json')}
for d in m.distributions():
 rows.append(row(d))
def canonical(n): return re.sub(r'[-_.]+','-',n).lower()
names={'lerobot','transformers','tokenizers','scipy','numpy','mujoco','pillow','pyopengl','glfw'}
names.update(canonical(r['name']) for r in rows if canonical(r['name']) in {'torch','torchvision','torchaudio'} or any(t in canonical(r['name']) for t in ('nvidia','triton','cuda','rocm')))
active={}
for name in sorted(names):
 try: active[name]=row(m.distribution(name))
 except m.PackageNotFoundError: pass
print(json.dumps({'python':list(sys.version_info[:3]),'platform':sys.platform,
 'machine':platform.machine(),'executable':sys.executable,'prefix':sys.prefix,
 'base_prefix':sys.base_prefix,'torch_version':torch.__version__,
 'torch_file':torch.__file__,'hip':torch.version.hip,'cuda':torch.version.cuda,
 'available':torch.cuda.is_available(),
 'devices':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
 'active_distributions':active,
 'distributions':sorted(rows,key=lambda r:(r['name'],r['location'],r['version']))}))
'''


def validate_host(state):
    if state["platform"] != "linux" or state["python"][:2] != [3, 12]:
        raise ValueError("Actual Linux Python3.12 required")
    if not state["hip"] or state["cuda"] or not state["available"] or not state["devices"]:
        raise ValueError("Actual available HIP GPU required; CUDA/CPU receipt refused")
    if not re.match(r"^\d+\.\d+\.", state["torch_version"]):
        raise ValueError("Unrecognized actual Torch version")


def snapshot(python):
    state = run([python, "-B", "-c", PROBE])
    validate_host(state)
    return state


def space(path):
    if shutil.disk_usage(path).free < FLOOR:
        raise ValueError("Free disk below 3GiB; stop without cleanup")


def inputs(project):
    folder = Path(project) / "plans/pi0_min_train_20261021"
    lock = read(folder / "ENVIRONMENT_SOURCE_LOCK.json")
    overlay = read(folder / "ENVIRONMENT_OVERLAY_R2.json")
    for name, commit in COMMITS.items():
        if lock[name + "_commit"] != commit:
            raise ValueError("Source lock differs")
    if overlay["transformers"]["commit"] != COMMITS["transformers"]:
        raise ValueError("Overlay VCS differs")
    if {r["package"]: r["version"] for r in overlay["wheels"]} != {"tokenizers": "0.21.4", "scipy": "1.14.1"}:
        raise ValueError("Overlay package versions differ")
    source = next(r for r in lock["receipts"] if r["path"].endswith("lerobot/pyproject.toml"))
    if hashlib.sha256((Path(project) / source["path"]).read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Frozen LeRobot requirements source differs")
    return {"source_lock": digest(lock), "overlay": digest(overlay),
            "tool": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def validate_existing_venv(state, config):
    prefix = Path(state['prefix']).resolve()
    if prefix == Path(state['base_prefix']).resolve():
        raise ValueError('Existing-venv mode requires an actual isolated virtual environment')
    values = dict(line.split('=', 1) for line in config.splitlines() if '=' in line)
    values = {k.strip().lower(): v.strip().lower() for k, v in values.items()}
    if values.get('include-system-site-packages') != 'false':
        raise ValueError('Existing stack must not inherit system site-packages')
    if not Path(state['torch_file']).resolve().is_relative_to(prefix):
        raise ValueError('Existing stack Torch must reside inside its isolated venv')


def prepare(root, project, existing_venv=False):
    root = Path(root).absolute()
    if root.exists():
        raise FileExistsError(root)
    if not existing_venv:
        raise ValueError('Provider inheritance disabled after failed cloud attempt; prepare a cached independent HIP venv and use --existing-venv')
    source = inputs(project)
    host = snapshot(sys.executable)
    if existing_venv:
        validate_existing_venv(host, (Path(host['prefix'])/'pyvenv.cfg').read_text(encoding='utf-8'))
    space(root.parent)
    root.mkdir()
    write(root / "host.json", host)
    if existing_venv:
        # A nested venv inherits the base interpreter's system packages, NOT
        # its parent venv's qualified HIP stack. Adopt this exact interpreter.
        python, state = sys.executable, host
    if state["prefix"] == state["base_prefix"] or state["torch_file"] != host["torch_file"]:
        raise ValueError("Task venv did not preserve provider torch")
    write(root / "prepared.json", {"root": str(root), "project": str(Path(project).absolute()),
          "python": python, "installer": sys.executable, "inputs": source, "state": state,
          "mode": "EXISTING_ISOLATED_HIP_STACK" if existing_venv else "INHERITED_PROVIDER_STACK"})


def current(root):
    root = Path(root).absolute()
    prepared = read(root / "prepared.json")
    if prepared["root"] != str(root) or inputs(prepared["project"]) != prepared["inputs"]:
        raise ValueError("Preparation path/source changed")
    if snapshot(prepared["python"]) != prepared["state"]:
        raise ValueError("Environment changed; start a fresh preparation directory")
    space(root)
    return prepared


def pip(prepared):
    return [prepared["installer"], "-m", "pip", "--isolated", "--python", prepared["python"]]


def dry_run(root):
    root = Path(root).absolute()
    prepared = current(root)
    stage = root / "resolution"
    stage.mkdir(exist_ok=False)
    version = tuple(map(int, re.match(r"^(\d+)\.(\d+)\.(\d+)", prepared["state"]["torch_version"]).groups()))
    if version >= (2, 11, 0) or version < (2, 2, 1):
        write(stage / "conflict.json", {"actual_torch": prepared["state"]["torch_version"],
              "required": "torch>=2.2.1,<2.11.0", "source_commit": COMMITS["lerobot"],
              "resolution": "REFUSED_BEFORE_NETWORK", "protected_provider_torch": True})
        raise ValueError("Frozen LeRobot requires torch>=2.2.1,<2.11.0; actual HIP Torch conflicts")
    constraints = stage / "protected.txt"
    with constraints.open("x", encoding="utf-8") as stream:
        for row in prepared["state"]["active_distributions"].values():
            if protected(row["name"]):
                stream.write(f"{row['name']}=={row['version']}\n")
    requirements = [f"{name} @ git+https://github.com/huggingface/{name}.git@{commit}" for name, commit in COMMITS.items()]
    requirements += [name+'=='+version for name,version in VERSIONS.items() if name not in COMMITS]
    argv = pip(prepared) + ["install", "--dry-run", "--report", str(stage / "report.json"),
             "--no-build-isolation", "--index-url", "https://pypi.org/simple", "-c", str(constraints)] + requirements
    write(stage / "request.json", {"argv": argv, "prepared": digest(prepared), "created": time.time()})
    run(argv, timeout=900, log=stage / "resolver.log")
    write(stage / "completed.json", {"report": digest(read(stage / "report.json"))})


def audit_report(report, state):
    """Accept only pinned VCS projects and hashed HTTPS wheels; never core GPU packages."""
    approved = []
    seen = set()
    for row in report["install"]:
        name = canonical(row["metadata"]["name"])
        if name in seen or protected(name):
            raise ValueError("Duplicate or protected install: " + name)
        seen.add(name)
        info = row["download_info"]
        url = info["url"]
        if name in COMMITS:
            vcs = info.get("vcs_info", {})
            if url != f"https://github.com/huggingface/{name}.git" or vcs.get("vcs") != "git" or vcs.get("commit_id") != COMMITS[name] or row["metadata"]["version"] != VERSIONS[name]:
                raise ValueError("Pinned VCS identity differs: " + name)
            approved.append(f"{name} @ git+{url}@{COMMITS[name]}")
        else:
            parsed = urlsplit(url)
            sha = info.get("archive_info", {}).get("hashes", {}).get("sha256", "")
            if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org" or parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.path.endswith(".whl") or not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Only immutable hashed PyPI wheels accepted: " + name)
            if "cp313" in parsed.path or any(x in parsed.path.lower() for x in ("cuda", "cu12", "cu13")):
                raise ValueError("Wrong Python/CUDA wheel")
            if name in VERSIONS and row["metadata"]["version"] != VERSIONS[name]:
                raise ValueError("Overlay version differs")
            approved.append(url + "#sha256=" + sha)
    for name, version in VERSIONS.items():
        if name in seen:
            continue
        active = state["active_distributions"].get(name)
        if not active or active["version"] != version:
            raise ValueError("Missing required exact package: " + name)
        if name in COMMITS:
            direct = json.loads(active["direct_url"] or "{}")
            if direct.get("vcs_info", {}).get("commit_id") != COMMITS[name] or direct.get("url") != f"https://github.com/huggingface/{name}.git":
                raise ValueError("Installed VCS identity absent")
    return approved


def audit(root):
    root = Path(root).absolute()
    prepared = current(root)
    report = read(root / "resolution/report.json")
    if read(root / "resolution/completed.json")["report"] != digest(report) or read(root / "resolution/request.json")["prepared"] != digest(prepared):
        raise ValueError("Resolution receipt differs")
    approved = audit_report(report, prepared["state"])
    now = time.time()
    plan = {"prepared": digest(prepared), "report": digest(report), "requirements": approved,
            "created": now, "expires": now + TTL}
    write(root / "approved.json", plan)
    print(digest(plan))


def validate_plan(plan, expected, prepared, report, now):
    if digest(plan) != expected or plan["prepared"] != digest(prepared) or plan["report"] != digest(report):
        raise ValueError("Approved hash/state/report mismatch")
    if not plan["created"] <= now < plan["expires"] <= plan["created"] + TTL:
        raise ValueError("Approval expired or invalid")
    if plan["requirements"] != audit_report(report, prepared["state"]):
        raise ValueError("Approved requirement list differs")


def install(root, expected):
    root = Path(root).absolute()
    prepared = current(root)
    plan = read(root / "approved.json")
    report = read(root / "resolution/report.json")
    validate_plan(plan, expected, prepared, report, time.time())
    stage = root / "installation"
    stage.mkdir(exist_ok=False)  # A failed or partial installation is never retried here.
    write(stage / "attempt.json", {"approved_sha256": expected, "started": time.time()})
    if plan["requirements"]:
        run(pip(prepared) + ["install", "--no-deps", "--no-build-isolation"] + plan["requirements"],
            timeout=900, log=stage / "install.log")
    after = snapshot(prepared["python"])
    audit_report({"install": []}, after)  # Both installed VCS identities must be genuine.
    before_core = [r for r in prepared["state"]["distributions"] if protected(r["name"])]
    after_core = [r for r in after["distributions"] if protected(r["name"])]
    if before_core != after_core or after["torch_file"] != prepared["state"]["torch_file"]:
        raise ValueError("Provider GPU package identity changed")
    before_active = {n: r for n, r in prepared["state"]["active_distributions"].items() if protected(n)}
    after_active = {n: r for n, r in after["active_distributions"].items() if protected(n)}
    if before_active != after_active:
        raise ValueError("Active provider GPU package identity changed")
    run(pip(prepared) + ["check"], log=stage / "pip-check.log")
    # Native verification is executed unchanged, never simulated or patched.
    code = "import sys;sys.path.insert(0,sys.argv[1]);from research.pi0_min_train_20261021.core import verify_environment;import json;print(json.dumps(verify_environment(sys.argv[2])))"
    proof = run([prepared["python"], "-B", "-c", code, prepared["project"],
                 str(Path(prepared["project"]) / "plans/pi0_min_train_20261021")])
    write(stage / "verified.json", {"native": proof, "after": after, "model_constructed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "dry-run", "audit", "install"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--project")
    parser.add_argument("--approved-sha256")
    parser.add_argument("--existing-venv", action="store_true",
                        help="prepare only: adopt current independent qualified HIP venv without nesting")
    args = parser.parse_args()
    if args.stage == "prepare":
        if not args.project:
            parser.error("prepare needs --project")
        prepare(args.root, args.project, existing_venv=args.existing_venv)
    elif args.stage == "dry-run":
        dry_run(args.root)
    elif args.stage == "audit":
        audit(args.root)
    else:
        if not args.approved_sha256:
            parser.error("install needs --approved-sha256 printed by audit")
        install(args.root, args.approved_sha256)


if __name__ == "__main__":
    main()

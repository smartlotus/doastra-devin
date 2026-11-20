#!/usr/bin/env python3
"""S1 setup on Colab VM: restore wheelhouse venv, build SOURCE layout, launch eval child.

Run via `colab exec -f s1_job.py -s <session> --env S1_BUNDLE=<path>`.

Inputs are staged at INPUTS beforehand (in this run: Drive-API download inside the
VM, because `colab drivemount` needs interactive OAuth consent; file ids and
sha256 are in reports/S1.md). The policy actually evaluated is the registered
7-file final_model (sha256-pinned in s1_eval.py), not the act_ckpt.zip .pt:
the .pt conversion produced a degenerate policy (0/18, block never moved).
"""
import hashlib, json, os, shutil, subprocess, sys, tarfile, zipfile
from pathlib import Path

ARM = Path("/content/sprint_arm")
INPUTS = ARM / "inputs"
WHEELHOUSE = INPUTS / "wheelhouse.tar"
WHEELHOUSE_SHA = "2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f"
NATIVE = INPUTS / "native.tar"
BB_ZIP = INPUTS / "backbone.zip"
CKPT_ZIP = INPUTS / "act_ckpt.zip"
BUNDLE = Path(os.environ["S1_BUNDLE"]).resolve()
LOG = []


def log(msg):
    print(f"[s1_job] {msg}", flush=True)
    LOG.append(str(msg))


def run(*args, **kw):
    log("+ " + " ".join(str(a) for a in args))
    subprocess.run([str(a) for a in args], check=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 26), b""):
            h.update(chunk)
    return h.hexdigest()


def grab(folder, pattern):
    hits = sorted(folder.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"{folder}/{pattern}")
    return hits[0]


def main():
    pyver = sys.version_info
    log(f"python {pyver.major}.{pyver.minor}.{pyver.micro} on {sys.platform}")
    if (pyver.major, pyver.minor) != (3, 13):
        raise SystemExit(f"wheelhouse is cp313-only; python is {pyver.major}.{pyver.minor}")
    for p in (WHEELHOUSE, NATIVE):
        if not p.is_file():
            raise SystemExit(f"missing drive input: {p}")
    ARM.mkdir(parents=True, exist_ok=True)

    # 1. wheelhouse
    wtar = ARM / "wheelhouse.tar"
    if not wtar.exists():
        log(f"copy wheelhouse {WHEELHOUSE}")
        shutil.copy2(WHEELHOUSE, wtar)
    got = sha256(wtar)
    log(f"wheelhouse sha256 {got}")
    if got != WHEELHOUSE_SHA:
        raise SystemExit("wheelhouse sha256 mismatch")
    frozen = ARM / "frozen"
    if not frozen.exists():
        log("extract wheelhouse")
        with tarfile.open(wtar) as t:
            t.extractall(frozen)
    lock = next(frozen.rglob("linux_requirements.lock"))
    wheels = lock.parent / "wheels"
    log(f"lock={lock} wheels={wheels} ({sum(1 for _ in wheels.iterdir())} files)")

    # 2. venv + locked wheels
    venv = ARM / "venv"
    if not (venv / "bin/python").exists():
        run(sys.executable, "-m", "venv", "--without-pip", venv)
    run(sys.executable, "-m", "pip", "--python", str(venv / "bin/python"), "install",
        "--no-index", "--require-hashes", "--find-links", str(wheels), "-r", str(lock))

    # 3. import check; top up missing runtime deps
    probe = ("import importlib.util,sys\n"
             "mods=['torch','lerobot','mujoco','cv2','gymnasium','numpy']\n"
             "missing=[m for m in mods if importlib.util.find_spec(m) is None]\n"
             "print('MISSING='+','.join(missing) if missing else 'ALL_PRESENT')")
    r = subprocess.run([str(venv / "bin/python"), "-c", probe],
                       capture_output=True, text=True)
    log("venv probe: " + (r.stdout.strip() or r.stderr.strip()[-500:]))
    if "MISSING=" in r.stdout:
        missing = r.stdout.strip().split("MISSING=", 1)[1].split(",")
        spec = {"mujoco": "mujoco==3.3.7", "cv2": "opencv-python-headless",
                "gymnasium": "gymnasium"}
        pkgs = [spec[m] if m in spec else m for m in missing]
        log(f"installing missing from PyPI: {pkgs}")
        run(sys.executable, "-m", "pip", "--python", str(venv / "bin/python"),
            "install", *pkgs)

    # 4. SOURCE layout (the so101-workspace tree the frozen code expects)
    SRC = ARM / "source"
    if not (SRC / "work").is_dir():
        ext = ARM / "native_ext"
        ext.mkdir(exist_ok=True)
        log("extract NATIVE.tar")
        with tarfile.open(NATIVE) as t:
            t.extractall(ext)
        inner = next(ext.rglob("env_gym_ee.py")).parents[3]  # <ext>/.../source containing work/, reference/, data/
        log(f"native source root = {inner}")
        shutil.copytree(inner, SRC, dirs_exist_ok=True)
    for rel in ("work/pushT-so100/src/env_gym_ee.py",
                "work/pushT-so100/src/helper.py",
                "work/data/so100-pusht/meta/info.json",
                "work/data/so100-pusht/meta/stats.json"):
        if not (SRC / rel).is_file():
            raise SystemExit(f"missing source file {rel}")
    xmls = list((SRC / "reference").rglob("human_env.xml"))
    if not xmls:
        raise SystemExit("human_env.xml missing from NATIVE.tar")
    log(f"xml={xmls[0]}")

    # 5. resnet18 backbone cache
    bb_zip = BB_ZIP
    bbdir = ARM / "backbone_ext"
    if not (SRC / "cache/torch/hub/checkpoints/resnet18-f37072fd.pth").is_file():
        bbdir.mkdir(exist_ok=True)
        with zipfile.ZipFile(bb_zip) as z:
            z.extractall(bbdir)
        pth = next(bbdir.rglob("*.pth"))
        dst = SRC / "cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pth, dst)
    log(f"resnet18 sha256 {sha256(SRC / 'cache/torch/hub/checkpoints/resnet18-f37072fd.pth')}")

    # 5b. registered final_model (the real policy artifact; act_ckpt.zip .pt is NOT)
    final = SRC / "work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
    FINAL_SHA = "3a8218ade8800edaf03f92be53caaaa8d7e653ef202f7acaf6a89a1323d9ab3d"
    if not (final / "model.safetensors").is_file() or sha256(final / "model.safetensors") != FINAL_SHA:
        staged = INPUTS / "final_model"
        if (staged / "model.safetensors").is_file():
            shutil.copytree(staged, final, dirs_exist_ok=True)
        else:
            tok_file = ARM / "private/token.json"
            if not tok_file.is_file():
                raise SystemExit("final_model missing: stage INPUTS/final_model (7 files) "
                                 "or upload a Drive token to sprint_arm/private/token.json")
            log("download registered final_model from Drive")
            sys.path.insert(0, str(BUNDLE))
            import dl_model_files  # small downloader, file ids + sha pins inside
            dl_model_files.fetch(str(tok_file), final)
    if sha256(final / "model.safetensors") != FINAL_SHA:
        raise SystemExit("final_model/model.safetensors sha256 mismatch vs registered artifact")
    log("final_model verified (registered safetensors)")

    # 6. project ROOT with the frozen src/spatial package
    PROJ = ARM / "proj"
    (PROJ / "src").mkdir(parents=True, exist_ok=True)
    if not (PROJ / "src/spatial/core.py").exists():
        shutil.copytree(BUNDLE / "spatial", PROJ / "src/spatial", dirs_exist_ok=True)

    # 7. eval child inside the venv
    ckpt_zip = CKPT_ZIP
    log(f"checkpoint zip {ckpt_zip.name}")
    env = dict(os.environ, MUJOCO_GL="egl")
    out = ARM / "results"
    out.mkdir(exist_ok=True)
    run(str(venv / "bin/python"), "-B", str(BUNDLE / "s1_eval.py"),
        str(ckpt_zip), str(BUNDLE / "act_config.json"), str(SRC), str(PROJ), str(out),
        cwd=PROJ, env=env)
    (ARM / "s1_job_log.json").write_text(json.dumps(LOG, indent=1, ensure_ascii=False))
    log("done")


main()

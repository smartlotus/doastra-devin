#!/usr/bin/env python3
"""S5 on Colab T4: restore env, stage S4 demos, build bundle, train ACT via
student_contract_v3, upload checkpoints to Drive.

Run: colab exec -f s5_job.py -s <session> --env S5_UPDATES=N --env S5_SEED=S \
     --env S5_NAME=<run> --env S5_DEMO_FILE_ID=<drive id> --env S5_CKPT_EVERY=M

All Drive inputs pulled inside the VM via sprint_arm/private/token.json
(drive.readonly for downloads, drive.file for uploads). File ids pinned below.
"""
import hashlib, json, os, shutil, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

ARM = Path(os.environ.get("S5_ARM_ROOT", "/content/sprint_arm"))
INPUTS = ARM / "inputs"
BUNDLE_DIR = ARM / "code"          # uploaded code bundle tar contents
LOG = []

WHEELHOUSE_ID = "1ZJxTRmFnhkAkw4JtKOIc4VF9VuX4G0Us"
WHEELHOUSE_SHA = "2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f"
NATIVE_ID = "14N-w7UWie126wyzmdkj5conDLilPbhY2"
BACKBONE_ID = "1VK0EWA4GQamgTryJrFIJC7TBXrdV4LvX"
BACKBONE_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
FINAL_SHA = "3a8218ade8800edaf03f92be53caaaa8d7e653ef202f7acaf6a89a1323d9ab3d"


def log(m):
    print(f"[s5_job] {m}", flush=True)
    LOG.append(str(m))


def run(*a, **kw):
    log("+ " + " ".join(map(str, a)))
    subprocess.run([str(x) for x in a], check=True, **kw)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 26), b""):
            h.update(c)
    return h.hexdigest()


def access_token():
    tok = json.load(open(ARM / "private/token.json"))
    if tok.get("token"):
        try:
            r = urllib.request.Request("https://www.googleapis.com/drive/v3/about?fields=user")
            r.add_header("Authorization", "Bearer " + tok["token"])
            urllib.request.urlopen(r, timeout=15)
            return tok["token"]
        except Exception:
            pass
    import urllib.parse
    d = urllib.parse.urlencode({"client_id": tok["client_id"], "client_secret": tok["client_secret"],
                                "refresh_token": tok["refresh_token"], "grant_type": "refresh_token"}).encode()
    return json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", d))["access_token"]


def dl(file_id, dst, want_sha=None):
    dst = Path(dst)
    if dst.exists() and (not want_sha or sha256(dst) == want_sha):
        return dst
    at = access_token()
    tmp = dst.with_suffix(dst.suffix + ".part")
    got = tmp.stat().st_size if tmp.exists() else 0
    for _ in range(40):
        try:
            req = urllib.request.Request(
                f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&acknowledgeAbuse=true")
            req.add_header("Authorization", f"Bearer {at}")
            if got:
                req.add_header("Range", f"bytes={got}-")
            with urllib.request.urlopen(req, timeout=60) as r, tmp.open("ab") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except Exception as e:
            log(f"dl retry {file_id}: {e}")
            time.sleep(5)
            got = tmp.stat().st_size if tmp.exists() else 0
    else:
        raise SystemExit(f"download failed {file_id}")
    if want_sha and sha256(tmp) != want_sha:
        raise SystemExit(f"sha mismatch {file_id}")
    tmp.rename(dst)
    return dst


def upload(path, name):
    at = access_token()
    meta = json.dumps({"name": name})
    bnd = "s5up"
    head = (f"--{bnd}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{meta}\r\n"
            f"--{bnd}\r\nContent-Type: application/gzip\r\n\r\n").encode()
    tail = f"\r\n--{bnd}--".encode()
    body = head + Path(path).read_bytes() + tail
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,md5Checksum",
        data=body, method="POST",
        headers={"Content-Type": f"multipart/related; boundary={bnd}", "Authorization": f"Bearer {at}"})
    out = json.load(urllib.request.urlopen(req, timeout=900))
    return {"file_id": out["id"], "name": out["name"], "bytes": Path(path).stat().st_size,
            "sha256": sha256(path), "md5": out.get("md5Checksum")}


def main():
    socket.setdefaulttimeout(60)
    assert sys.version_info[:2] in ((3, 13), (3, 12)) or os.environ.get("S5_SKIP_VENV"), "wheelhouse is cp313-only"
    ARM.mkdir(parents=True, exist_ok=True)
    INPUTS.mkdir(exist_ok=True)

    code_tar = dl(os.environ["S5_CODE_FILE_ID"], INPUTS / "s5_code.tar")
    BUNDLE_DIR.mkdir(exist_ok=True)
    with tarfile.open(code_tar) as t:
        t.extractall(BUNDLE_DIR)
    sys.path.insert(0, str(BUNDLE_DIR))

    if not os.environ.get("S5_SKIP_VENV"):
        dl(WHEELHOUSE_ID, ARM / "wheelhouse.tar", WHEELHOUSE_SHA)
    dl(NATIVE_ID, INPUTS / "native.tar")
    dl(BACKBONE_ID, INPUTS / "resnet18-f37072fd.pth", BACKBONE_SHA)
    demo_id = os.environ["S5_DEMO_FILE_ID"]
    demo = dl(demo_id, INPUTS / "demos.tar.gz")

    # venv
    venv = ARM / "venv"
    frozen = ARM / "frozen"
    if not os.environ.get("S5_SKIP_VENV") and not frozen.exists():
        with tarfile.open(ARM / "wheelhouse.tar") as t:
            t.extractall(frozen)
    if os.environ.get("S5_SKIP_VENV") and not (venv / "bin/python").exists():
        (venv / "bin").mkdir(parents=True, exist_ok=True)
        # shell wrapper, not a symlink: python resolves sys.prefix through argv0
        # symlink location, which breaks site-packages discovery (hit on AMD).
        w = venv / "bin/python"
        w.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        w.chmod(0o755)
    if not os.environ.get("S5_SKIP_VENV") and not (venv / "bin/python").exists():
        run(sys.executable, "-m", "venv", "--without-pip", venv)
        lock = next(frozen.rglob("linux_requirements.lock"))
        run(sys.executable, "-m", "pip", "--python", str(venv / "bin/python"), "install",
            "--no-index", "--require-hashes", "--find-links", str(lock.parent / "wheels"),
            "-r", str(lock))
        run(sys.executable, "-m", "pip", "--python", str(venv / "bin/python"),
            "install", "mujoco==3.3.7")

    # SOURCE + PROJ
    SRC = ARM / "source"
    if not (SRC / "work").is_dir():
        ext = ARM / "native_ext"; ext.mkdir(exist_ok=True)
        with tarfile.open(INPUTS / "native.tar") as t:
            t.extractall(ext)
        inner = next(ext.rglob("env_gym_ee.py")).parents[3]
        shutil.copytree(inner, SRC, dirs_exist_ok=True)
    PROJ = ARM / "proj"
    (PROJ / "src").mkdir(parents=True, exist_ok=True)
    shutil.copytree(BUNDLE_DIR / "spatial", PROJ / "src/spatial", dirs_exist_ok=True)
    (PROJ / "research/generalization").mkdir(parents=True, exist_ok=True)
    shutil.copy2(BUNDLE_DIR / "student_contract_v3.py",
                 PROJ / "research/generalization/student_contract_v3.py")
    rel_mod = BUNDLE_DIR / "research/generalization/ee_reference_rc0.py"
    if rel_mod.exists():
        shutil.copy2(rel_mod, PROJ / "research/generalization/ee_reference_rc0.py")
    bb = PROJ / ".runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    bb.parent.mkdir(parents=True, exist_ok=True)
    if not bb.exists():
        shutil.copy2(INPUTS / "resnet18-f37072fd.pth", bb)
    srcbb = SRC / "cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    srcbb.parent.mkdir(parents=True, exist_ok=True)
    if not srcbb.exists():
        shutil.copy2(INPUTS / "resnet18-f37072fd.pth", srcbb)

    # registered ACT template (config.json for make_student)
    final = SRC / "work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model"
    if not (final / "model.safetensors").is_file() or sha256(final / "model.safetensors") != FINAL_SHA:
        import dl_model_files
        dl_model_files.fetch(str(ARM / "private/token.json"), final)

    # demos -> episodes + bundle
    dd = PROJ / "work/s4demos"
    if not (dd / "episodes").exists():
        with tarfile.open(demo) as t:
            t.extractall(dd)
    set_name = os.environ.get("S5_SET", "home")
    bdir = PROJ / "work/s5" / f"bundle_{set_name}"
    if not (bdir / "bundle.json").exists():
        env = dict(os.environ)
        run(str(venv / "bin/python"), "-B", str(BUNDLE_DIR / "s5_bundle.py"),
            str(PROJ), str(dd / f"{set_name}_dataset.json"), str(dd / "episodes"),
            str(bdir), "--valid", "10", cwd=PROJ, env=env)

    # train
    name = os.environ.get("S5_NAME", "s5")
    rdir = PROJ / "runs" / name
    # resume: fetch a prior step_*.tar.gz + write train_state.json so the
    # contract's restore path continues from that step
    resume_id = os.environ.get("S5_RESUME_CKPT_ID")
    if resume_id:
        rstep = int(os.environ["S5_RESUME_STEP"])
        tgz = dl(resume_id, INPUTS / "resume_ckpt.tar.gz")
        ck0 = rdir / "checkpoints"
        ck0.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as t:
            t.extractall(ck0)
        stepdir = ck0 / f"step_{rstep:06d}"
        assert stepdir.is_dir(), f"missing {stepdir} in resume tar"
        (rdir / "train_state.json").write_text(json.dumps(
            {"checkpoint": str(stepdir), "step": rstep, "elapsed": 0}))
        log(f"resuming from step {rstep}")
    env = dict(os.environ, S5_BUNDLE=str(bdir / "bundle.json"), S5_RUNDIR=str(rdir),
               S5_SRC=str(SRC))
    env.update({k: os.environ[k] for k in ("S5_UPDATES", "S5_SEED", "S5_CKPT_EVERY", "S5_NAME")
                if k in os.environ})
    t0 = time.time()
    want = os.environ.get("S5_UPLOAD_STEPS", "")
    want_steps = {int(s) for s in want.split(",") if s} if want else None
    uploads = []
    seen = set()
    tlog = open(ARM / f"{name}_train.log", "w")
    proc = subprocess.Popen([str(venv / "bin/python"), "-B", str(BUNDLE_DIR / "s5_runner.py"),
                             str(PROJ), str(PROJ / "research/generalization")],
                            cwd=PROJ, env=env, stdout=tlog, stderr=subprocess.STDOUT)
    ckdir = rdir / "checkpoints"

    def upload_ckpt(cp):
        tar = ARM / f"{name}_{cp.name}.tar.gz"
        run("tar", "-czf", str(tar), "-C", str(ckdir), cp.name)
        uploads.append({**upload(tar, tar.name), "step": int(cp.name.split("_")[1])})
        log(f"uploaded {cp.name}")

    # incremental upload: a step_* dir is settled when nothing inside changed for 90s
    while proc.poll() is None:
        for cp in sorted(ckdir.glob("step_*")):
            if cp.name in seen:
                continue
            try:
                step = int(cp.name.split("_")[1])
            except ValueError:
                continue
            if want_steps and step not in want_steps:
                seen.add(cp.name)
                continue
            newest = max((f.stat().st_mtime for f in cp.rglob("*") if f.is_file()), default=0)
            if newest and time.time() - newest > 90:
                upload_ckpt(cp)
                seen.add(cp.name)
        time.sleep(30)
    if proc.returncode != 0:
        raise SystemExit(f"s5_runner exited {proc.returncode}; see {tlog.name}")
    wall = round(time.time() - t0, 1)
    log(f"training done wall={wall}s")
    for cp in sorted(ckdir.glob("step_*")):
        if cp.name in seen:
            continue
        try:
            step = int(cp.name.split("_")[1])
        except ValueError:
            continue
        if want_steps and step not in want_steps:
            continue
        upload_ckpt(cp)
        seen.add(cp.name)
    term = json.loads((rdir / "terminal.json").read_text()) if (rdir / "terminal.json").exists() else {}
    meta = {"name": name, "updates": int(os.environ.get("S5_UPDATES", "5000")),
            "seed": int(os.environ.get("S5_SEED", "101")),
            "checkpoint_every": int(os.environ.get("S5_CKPT_EVERY", "5000")),
            "train_wall_s": wall, "terminal": term, "checkpoints": uploads,
            "demo_file_id": demo_id}
    (ARM / "uploads.json").write_text(json.dumps(meta, indent=1))
    r = upload(ARM / "uploads.json", f"{name}_meta.json")
    log("meta " + json.dumps(r))
    log("done")


main()

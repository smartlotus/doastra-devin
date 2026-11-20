"""Build the uploadable source archive and the matching Colab notebook. No data export."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile

BASE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import sys
    sys.path.insert(0, str(BASE))
    from portable_unit.manifest import canonical, digest
    package = sorted((BASE/"portable_unit").glob("*.py"))
    entries = [(p, "portable_unit/"+p.name) for p in package]
    entries.append((BASE/"SOURCE_PROVENANCE.json", "SOURCE_PROVENANCE.json"))
    m = dict(schema="doastra.round2.portable.v1",status="DEPLOYMENT_SOURCE_ONLY_NOT_TRAINING_INPUT",
             assets=[dict(relative_path=rel,size_bytes=p.stat().st_size,sha256=sha(p)) for p,rel in entries])
    m["contract_id"] = digest(m)
    name = "round2_colab_tools_"+m["contract_id"][:16]+".tar"
    output = BASE/"ready_to_upload"
    output.mkdir(exist_ok=True)
    tarpath = output/name
    if not tarpath.exists():
        import io
        with tarfile.open(tarpath,"x") as tf:
            for p,rel in entries:
                info=tarfile.TarInfo(rel);data=p.read_bytes();info.size=len(data);info.mtime=0
                tf.addfile(info,io.BytesIO(data))
            data=(json.dumps(m,indent=2)+"\n").encode()
            info=tarfile.TarInfo("manifest.json");info.size=len(data);info.mtime=0
            tf.addfile(info,io.BytesIO(data))
    tarhash=sha(tarpath)
    (output/(name+".sha256")).write_text(tarhash+"  "+name+"\n",encoding="utf8")
    cells=[]
    def md(s):
        cells.append(dict(cell_type="markdown",metadata={},source=s.splitlines(keepends=True)))
    def code(s):
        cells.append(dict(cell_type="code",metadata={},source=s.splitlines(keepends=True),outputs=[],execution_count=None))
    md("""# doastraforgpt 第二轮 Colab 训练单元
状态：本机工程验证；尚未完成 Colab GPU/依赖/真实数据恢复资格。先运行同目录的 COLAB_ENV_PREFLIGHT.ipynb。
此 Notebook 提供源码部署、白名单输入校验、隔离依赖安装和前台训练入口。
本 Notebook 使用 PushT 24/96、3 seeds、final5000 后端；CubePlace另用COLAB_B1_QUALIFICATION.ipynb和固定数据包，Can尚未完成适配。
默认 ACTION=prepare 且 ENABLE_WORK=False，运行全部单元不会构建模型或训练。源码包不含数据、权重、Linux环境锁或你的账号信息。
""")
    code("""from pathlib import Path
import os, sys, json, subprocess, shutil, signal
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "/content/doastra_round2/cache/torch"
LOCAL = Path("/content/doastra_round2")
LOCAL.mkdir(parents=True, exist_ok=True)
ENVIRONMENT_WORK = LOCAL / "env_attempt_01"  # COLAB_ENV_SETUP中的实际ATTEMPT
DRIVE = Path("/content/drive/MyDrive/doastra_round2")
# 首次只运行 prepare。数据包、资格与预算齐备后才修改。
ACTION = "prepare"  # prepare | qualify-start | qualify-resume | train | resume | status | pause
ENABLE_WORK = False
INSTALL_ENVIRONMENT = False
INPUT_ARCHIVE_NAME = ""  # 实施AI生成的正式 .tar，不是下面的 tools 源码包
RUN_ID = ""             # 新建时显式命名；恢复时指定同一个
MODEL_ID = ""
CHECKPOINT = ""         # 恢复使用的完整 *.COMMITTED.json 路径
QUALIFICATION = ""      # 正式训练使用的实际 QUALIFICATION.json 路径
""")
    md("## 1. 上传部署源码包\n选择与本 Notebook 配套的 tools .tar 文件。先校验固定 SHA256，再进行安全解压。它不包含训练数据。")
    # Embed the auditable stdlib staging implementation; no remote code download.
    helpers=(BASE/"portable_unit/manifest.py").read_text(encoding="utf8")
    code(helpers+"\nTOOLS_NAME = "+repr(name)+"\nTOOLS_SHA = "+repr(tarhash)+"""
uploaded = Path("/content") / TOOLS_NAME
if not uploaded.is_file():
    from google.colab import files
    print("请选择本地 ready_to_upload 中的文件：", TOOLS_NAME)
    files.upload()
TOOLS = LOCAL / ("tools_" + TOOLS_SHA[:16])
if TOOLS.exists():
    verify(TOOLS)
else:
    stage(uploaded, TOOLS_SHA, TOOLS, max_bytes=8*1024**2, max_members=200)
sys.path.insert(0, str(TOOLS))
print("部署源码校验完成；尚未安装训练环境或加载模型。")
""")
    md("## 2. 手动挂载个人 Drive\n授权后代码可访问 Drive。输入和结果位于 MyDrive/doastra_round2；不会自动上传本机项目。")
    code("""from google.colab import drive
drive.mount("/content/drive")
(DRIVE/"input").mkdir(parents=True, exist_ok=True)
(DRIVE/"results").mkdir(parents=True, exist_ok=True)
print("Drive目录：", DRIVE)
""")
    md("## 3. 复制并验证正式输入包\n没有输入时正常停在准备状态。输入必须来自白名单导出，不可使用旧 Windows 路径、旧 FAILED run 或 tools 源码包充当训练数据。")
    code("""from portable_unit.manifest import stage, verify, read, sha, inside
ROOT = None
manifest = None
if not INPUT_ARCHIVE_NAME:
    print("PREPARED：等待正式数据包、资产、环境锁与冻结合同。")
else:
    if Path(INPUT_ARCHIVE_NAME).name != INPUT_ARCHIVE_NAME:
        raise ValueError("INPUT_ARCHIVE_NAME 只填写文件名")
    archive = DRIVE/"input"/INPUT_ARCHIVE_NAME
    expected = archive.with_name(archive.name+".sha256").read_text().split()[0].lower()
    local_archive = LOCAL/INPUT_ARCHIVE_NAME
    if local_archive.exists() and sha(local_archive) != expected:
        raise ValueError("本地同名归档有不同内容；使用明确新文件名")
    if not local_archive.exists():
        shutil.copyfile(archive,local_archive)
    ROOT = LOCAL/("input_"+expected[:16])
    if ROOT.exists():
        manifest = verify(ROOT)
    else:
        stage(local_archive,expected,ROOT)
        manifest = verify(ROOT)
    if manifest["status"] == "DEPLOYMENT_SOURCE_ONLY_NOT_TRAINING_INPUT":
        raise ValueError("tools 包不能作为正式训练输入")
    print("输入已校验：", manifest["contract_id"])
""")
    md("## 4. 安装精确离线锁到隔离环境\n必须在取得 runtime_preflight.json 后生成 Linux 锁与 wheelhouse。默认不安装。禁止用 Windows venv 或未锁定的 pip install lerobot 替代。")
    code("""PYTHON = Path(sys.executable)
if INSTALL_ENVIRONMENT:
    if ROOT is None:
        raise ValueError("缺少冻结输入")
    venv = ENVIRONMENT_WORK/"venv"
    if not (venv/"bin/python").exists():
        subprocess.run([sys.executable,"-m","venv","--system-site-packages",str(venv)],check=True)
    PYTHON = venv/"bin/python"
    lock = inside(ROOT,manifest["runtime"]["dependency_lock"])
    wheels = inside(ROOT,manifest["runtime"]["wheelhouse"])
    subprocess.run([str(PYTHON),"-m","pip","install","--no-index","--require-hashes",
                    "--find-links",str(wheels),"-r",str(lock)],check=True)
    subprocess.run([str(PYTHON),"-m","pip","check"],check=True)
    print("安装完成；worker仍将核对实际版本及LeRobot完整源码hash。")
else:
    existing = ENVIRONMENT_WORK/"venv/bin/python"
    if existing.exists():
        PYTHON = existing
    print("未安装/修改依赖。")
""")
    md("""## 5. 有界资格、训练、恢复与只读状态
资格：qualify-start 完成两步连续参考并提交第一步/第二步状态，退出进程；qualify-resume 用记录中的 split_receipt 在新进程恢复第一步再做第二步。只有全状态与指标一致才写 PASS。共3次工程更新，正式效果更新为0。
正式训练还要求 BUDGET_FROZEN、三seed/六模型、观察到的CU预算和成功资格，固定final5000。一次启动一个模型。
新建用新 RUN_ID；恢复绑定明确checkpoint，只接受干净PAUSED，不自动接续FAILED/UNKNOWN/旧owner。
""")
    code("""allowed = {"prepare","qualify-start","qualify-resume","train","resume","status","pause"}
if ACTION not in allowed:
    raise ValueError("未知 ACTION")
if ACTION == "prepare":
    print("准备阶段结束；不启动模型。")
else:
    if ROOT is None or not RUN_ID or "/" in RUN_ID or chr(92) in RUN_ID or RUN_ID in {".",".."}:
        raise ValueError("输入与明确 RUN_ID 必填")
    if ACTION not in {"status","pause"} and not ENABLE_WORK:
        raise ValueError("ENABLE_WORK=False；尚未授权此单元开始实际工作")
    run = DRIVE/"results"/RUN_ID
    command = [str(PYTHON),"-B","-m","portable_unit.train_worker",
               "--root",str(ROOT),"--run",str(run),"--mode",ACTION]
    if MODEL_ID:
        command += ["--model-id",MODEL_ID]
    if CHECKPOINT:
        command += ["--checkpoint",CHECKPOINT]
    if QUALIFICATION:
        command += ["--qualification",QUALIFICATION]
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    logdir = LOCAL/"launcher_logs"
    logdir.mkdir(exist_ok=True)
    import uuid
    log = logdir/(uuid.uuid4().hex+".log")
    with log.open("x",encoding="utf8") as out:
        proc = subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in proc.stdout:
                print(line,end="");out.write(line);out.flush()
            rc = proc.wait()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            print("已请求安全暂停；等待当前optimizer边界保存，不要再次中断。")
            for line in proc.stdout:
                print(line,end="");out.write(line);out.flush()
            rc = proc.wait()
    print("退出码：",rc,"；日志：",log)
    if rc:
        raise RuntimeError("本次worker失败；保留Drive回执与错误，不自动重试。")
""")
    md("""## 暂停、重连和结果
- 活动作业每步输出进度；STATUS.json是观察结果。关闭页面后Colab VM仍可能被回收，不能保证后台持续训练。
- 最可靠的外部暂停请求：在 Google Drive 本次 results/RUN_ID 文件夹上传名为 STOP 的空文件。worker在下一optimizer边界保存并报告PAUSED。
- 干净PAUSED恢复：ACTION=resume，同一RUN_ID、MODEL_ID、完整COMMITTED回执和资格路径；worker验证后才清除本run的STOP。
- VM突然丢失、OWNER仍在或环境改变：保留UNKNOWN，交给实施AI核对原会话、耗时和迁移身份。不要手删owner绕过。
- checkpoint模型、AdamW、scheduler、Python/NumPy/Torch/CUDA RNG、三路sampler、累计耗时完整保存；Drive对象读回hash后才COMMITTED。
- 新包保留全部已提交完整checkpoint；输出预算必须覆盖全部世代。旧归档的保留规则按其历史合同处理。
- budget必须冻结checkpoint_reserve_bytes/max_output_bytes/min_free_bytes，容量不足时拒绝新增存档且保留旧提交；不会靠删除旧云存档腾空间。
- 训练完成只说明固定更新结束，不说明学生学会；推理导出/结果导入和闭环评测仍需按各线任务完成。

官方说明：[Colab FAQ](https://research.google.com/colaboratory/faq.html)。此Notebook不提供绕过会话限制的保持在线脚本。
""")
    notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3"),
                language_info=dict(name="python"),colab=dict(name="COLAB_TRAINING_UNITS.ipynb")),cells=cells)
    for p in (BASE/"COLAB_TRAINING_UNITS.ipynb",output/"COLAB_TRAINING_UNITS.ipynb"):
        p.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf8")
    shutil.copyfile(BASE/"COLAB_ENV_PREFLIGHT.ipynb",output/"COLAB_ENV_PREFLIGHT.ipynb")
    report=dict(status="SOURCE_DELIVERY_BUILT_NOT_GPU_QUALIFIED",source_archive=name,sha256=tarhash,
                bytes=tarpath.stat().st_size,source_contract=m["contract_id"])
    (BASE/"DELIVERY_BUILD.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()


"""Build the Notebook for the existing immutable CubePlace qualification bundle."""
from pathlib import Path
import json

BASE = Path(__file__).resolve().parent


def main():
    record = json.loads((BASE/"exports/b1_base30_qualification_v2.tar.COMMITTED.json").read_text())
    if record["sha256"] != "4c43f70967fbad01ba084b1b2a46f4f435d77a50a71f8cfd25b4ba12d1516a92":
        raise ValueError("This Notebook is bound to the unchanged v2 archive")
    cells = []

    def md(source):
        cells.append(dict(cell_type="markdown", metadata={}, source=source.splitlines(keepends=True)))

    def code(source):
        cells.append(dict(cell_type="code", metadata={}, source=source.splitlines(keepends=True),
                          execution_count=None, outputs=[]))

    md("""# CubePlace：Colab 真实数据恢复资格

使用已完成环境安装的同一个托管运行时。先等 COLAB_ENV_RESUME_V2.py 返回成功。
本 Notebook 固定使用 b1_base30_qualification_v2.tar（约345MB），不需要上传整个项目。
该包保留自己的原始源码快照；不要用本机当前文件覆盖包内源码。

默认 ACTION=prepare、ENABLE_WORK=False：只校验来源、缓存和统计，不构建模型或训练。
资格检查采用真实 base30/validation9 数据和 ACT，固定 seed886102，两独立进程合计3次工程更新；
总活动时间上限300秒。它检查完整状态恢复，不能证明学生学会。
本 Notebook 没有正式训练入口；120数据、六模型预算和本线实际资格尚未齐备。
""")
    code('''from pathlib import Path
import os, sys, json, subprocess, signal, time, uuid, zipfile
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
LOCAL = Path("/content/doastra_round2")
ENVIRONMENT_WORK = LOCAL / "env_attempt_01"
PYTHON = ENVIRONMENT_WORK / "venv/bin/python"
DRIVE = Path("/content/drive/MyDrive/doastra_round2")
ACTION = "prepare"  # prepare | qualify-start | qualify-resume | status
ENABLE_WORK = False
if ACTION not in ("prepare", "qualify-start", "qualify-resume", "status"):
    raise ValueError("仅接受上述4种操作；正式训练需要另一个完整合同。")
if not PYTHON.is_file():
    raise FileNotFoundError("先完成环境安装/恢复；不要重建或删除当前目录。")
environment_result = ENVIRONMENT_WORK / "ENVIRONMENT_RESULT.json"
if not environment_result.is_file():
    raise FileNotFoundError("环境验收结果尚未生成；先运行 COLAB_ENV_RESUME_V2.py。")
environment = json.loads(environment_result.read_text())
if environment.get("status") not in (
    "ENVIRONMENT_IMPORT_PASS_NOT_TRAINING_QUALIFIED",
    "CUDA_KERNEL_AND_ACT_IMPORT_PASS_NOT_TRAINING_QUALIFIED"):
    raise ValueError("环境导入尚未通过；保留日志交回实施AI。")
print("环境：", environment["status"], "操作：", ACTION, "允许工程更新：", ENABLE_WORK)
''')
    md("## 1. 挂载个人 Drive\n仅写 MyDrive/doastra_round2/b1_qualification。与主线/其他支线共用GPU时，先结束其活动作业。")
    code('''if not os.path.ismount("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
if not os.path.ismount("/content/drive") or not DRIVE.is_dir():
    raise RuntimeError("Drive未挂载或环境目录缺失；先完成环境持久保存。")
''')
    md("## 2. 上传固定数据包并校验\n选择 exports/b1_base30_qualification_v2.tar；也可先放入 Drive 的 uploads 目录。已有完整暂存目录会重新核验并复用。")
    helpers = (BASE/"portable_unit/manifest.py").read_text(encoding="utf8")
    code(helpers+"\nARCHIVE_NAME = "+repr(record["archive"])+"\nARCHIVE_SHA = "+repr(record["sha256"])+
         "\nEXPECTED_CONTRACT = "+repr(record["contract_id"])+'''
ROOT = LOCAL / ("b1_input_" + ARCHIVE_SHA[:16])
if ROOT.exists():
    outer = verify(ROOT)
else:
    candidates = (Path("/content")/ARCHIVE_NAME, DRIVE/"uploads"/ARCHIVE_NAME)
    archive = next((p for p in candidates if p.is_file()), candidates[0])
    if not archive.is_file():
        from google.colab import files
        print("请选择：", ARCHIVE_NAME)
        files.upload()
    stage(archive, ARCHIVE_SHA, ROOT, max_bytes=512*1024**2, max_members=500)
    outer = verify(ROOT)
if outer["contract_id"] != EXPECTED_CONTRACT:
    raise ValueError("包身份不同；请勿改manifest或哈希。")
RUN = DRIVE / "b1_qualification" / outer["qualification"]["run_name"]
print("固定输入：", ROOT, "\\n固定资格目录：", RUN)
''')
    md("## 3. 校验合法输入与来源链\n使用包内原始快照及隔离 Python；不从本机路径/旧研究目录读取数据。")
    code('''CHILD_ENV = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
CHILD_ENV.pop("PYTHONHOME", None)
check_code = """import json,sys
from pathlib import Path
from cubeplace_unit.worker import load_inputs
outer,c = load_inputs(Path(sys.argv[1]), formal=False)
print(json.dumps({"status":"SOURCE_AND_DATA_PASS_NOT_GPU_QUALIFIED",
"contract_id":outer["contract_id"],"train":len(c["data"]["base30_ids"]),
"validation":len(c["data"]["validation_ids"]),"formal_updates":0}))
"""
subprocess.run([str(PYTHON), "-B", "-c", check_code, str(ROOT)],
               cwd=ROOT, env=CHILD_ENV, check=True, timeout=120)
print("准备校验完成。ACTION=prepare 不启动模型。")
''')
    md("""## 4. 执行所选操作

首次运行：ACTION=qualify-start、ENABLE_WORK=True，再从第0步运行。它做连续两次更新并保存step1/step2。
成功显示 QUALIFICATION_STAGE1_SAVED 后：改为 ACTION=qualify-resume，仍启用 ENABLE_WORK，再运行。
第二个独立进程自动读取同一目录的明确 step1 回执，再做一次更新，与连续step2逐字段比较。

不要同时运行主线、CLI或其他 Notebook 的GPU任务。重复运行启动会被拒绝；FAILED/UNKNOWN/暂停中断的资格不自动重试。
中断按钮会请求安全保存；等待子进程结束，避免再次中断或删除运行时。
""")
    code('''LOG = None
if ACTION == "prepare":
    print("仅完成准备；工程更新0，正式训练0。")
elif ACTION == "status":
    status = RUN / "STATUS.json"
    print(status.read_text() if status.is_file() else "该固定资格尚未启动。")
elif not ENABLE_WORK:
    print("ENABLE_WORK=False：未启动资格检查。")
else:
    if (RUN/"OWNER.json").exists():
        raise RuntimeError("存在运行所有者；先核对原会话，不能删OWNER绕过。")
    if (RUN/"TERMINAL.json").exists():
        raise RuntimeError("该固定资格已封口；只允许读取结果。")
    args = [str(PYTHON), "-B", "-m", "cubeplace_unit.worker",
            "--root", str(ROOT), "--run", str(RUN), "--mode", ACTION]
    if ACTION == "qualify-resume":
        record = json.loads((RUN/"QUALIFICATION_STAGE1.json").read_text())
        checkpoint = Path(record["split_receipt"])
        if checkpoint.parent.resolve() != (RUN/"checkpoints").resolve():
            raise ValueError("step1回执不属于本次固定run。")
        args += ["--checkpoint", str(checkpoint)]
    LOGS = DRIVE / "b1_qualification_logs"
    LOGS.mkdir(parents=True, exist_ok=True)
    LOG = LOGS / (ACTION + "_" + time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8] + ".log")
    with LOG.open("x", encoding="utf8") as out:
        proc = subprocess.Popen(args, cwd=ROOT, env=CHILD_ENV, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        try:
            for line in proc.stdout:
                print(line, end=""); out.write(line); out.flush()
        except KeyboardInterrupt:
            proc.send_signal(signal.SIGINT)
            print("已请求安全保存。等待原进程结束，不要重复中断。")
            for line in proc.stdout:
                print(line, end=""); out.write(line); out.flush()
        returncode = proc.wait()
    print("退出码：", returncode, "日志：", LOG)
    if returncode:
        raise RuntimeError("资格失败，保留现场；运行下一单元下载诊断，不重新启动。")
''')
    md("""## 5. 下载结果或诊断

资格通过须同时看到 QUALIFICATION.json 的 status=PASS、actual_optimizer_updates=3、
formal_optimizer_updates=0，以及 model/optimizer/sampler/rng/stats/recipe 全部一致。
将下载的 ZIP 交回实施AI。只有这次真实运行才能证明云端完整恢复；本机合成测试不能替代它。
""")
    code('''if ACTION != "prepare":
    export_dir = LOCAL / "b1_diagnostics"
    export_dir.mkdir(parents=True, exist_ok=True)
    report_zip = export_dir / ("B1_QUALIFICATION_" + uuid.uuid4().hex[:12] + ".zip")
    paths = []
    if RUN.exists():
        paths += [p for p in RUN.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl")]
    if LOG is not None and LOG.is_file():
        paths.append(LOG)
    if sum(p.stat().st_size for p in paths) > 32*1024**2:
        raise RuntimeError("诊断超出32MiB；保留原文件交由实施AI处理。")
    with zipfile.ZipFile(report_zip, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("INPUT_IDENTITY.json", json.dumps(dict(archive_sha256=ARCHIVE_SHA,
                   contract_id=EXPECTED_CONTRACT,run=str(RUN),action=ACTION)))
        for p in paths:
            z.write(p, "run/"+p.relative_to(RUN).as_posix() if p.is_relative_to(RUN) else "logs/"+p.name)
    print("结果/诊断：", report_zip)
    from google.colab import files
    files.download(str(report_zip))
else:
    print("尚未执行资格；无需下载结果。")
''')
    md("""## 下一步与资源释放

- 本轮只提供工程恢复资格，不能用validation loss代替闭环成功率。
- 30/120三seed六模型正式训练仍需新90条合格示范和实际CU/速度/磁盘预算；当前包拒绝正式训练。
- 检查Drive中完整状态及COMMITTED回执后，再断开并删除运行时；不要在worker运行时释放VM。
- 需要暂停资格时可在固定run目录放空文件STOP；它会封为未完成，不把该尝试改名后重跑。
- 固定包自带的旧environment_setup helper不参与本资格的环境安装，不能替换其文件破坏包身份。
""")
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"),
                      language_info=dict(name="python"), colab=dict(name="COLAB_B1_QUALIFICATION.ipynb")), cells=cells)
    for path in (BASE/"COLAB_B1_QUALIFICATION.ipynb", BASE/"ready_to_upload/COLAB_B1_QUALIFICATION.ipynb"):
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n", encoding="utf8")
    print(json.dumps(dict(notebook="COLAB_B1_QUALIFICATION.ipynb", archive=record["archive"],
                         sha256=record["sha256"], status="BUILT_NOT_CLOUD_EXECUTED")))


if __name__ == "__main__":
    main()

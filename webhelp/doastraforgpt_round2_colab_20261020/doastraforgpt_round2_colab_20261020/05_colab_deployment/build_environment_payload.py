"""Export only the explicitly read-only installed LeRobot source, including its licenses."""
from pathlib import Path
import base64
import csv
import hashlib
import io
import json
import shutil
import tarfile
import zipfile
from portable_unit.manifest import atomic,digest,sha

BASE=Path(__file__).resolve().parent
SITE=Path("C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/Lib/site-packages")


def main():
    package=SITE/"lerobot";dist=SITE/"lerobot-0.4.4.dist-info"
    inputs=[p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc"]
    if any(p.suffix.lower() in (".pyd",".dll",".so") for p in inputs):
        raise ValueError("Cannot repack a platform-native package as pure Python")
    sources={p.relative_to(package).as_posix():sha(p) for p in inputs if p.suffix==".py"}
    codehash=digest(sources)
    out=BASE/"environment_payload"
    if out.exists():
        # Only rebuild when this exact local exporter owns all existing regular files.
        previous=out/"EXPORT_OWNERSHIP.json"
        if not previous.is_file():raise FileExistsError("Unowned export directory")
    out.mkdir(exist_ok=True)
    wheel=out/("lerobot-0.4.4-1doastra"+codehash[:12]+"-py3-none-any.whl")
    records=[]
    if not wheel.exists():
        with zipfile.ZipFile(wheel,"x",compression=zipfile.ZIP_DEFLATED) as z:
            files=[(p,"lerobot/"+p.relative_to(package).as_posix()) for p in inputs]
            files += [(p,"lerobot-0.4.4.dist-info/"+p.relative_to(dist).as_posix()) for p in dist.rglob("*")
                      if p.is_file() and p.name not in ("RECORD","INSTALLER","REQUESTED")]
            for p,name in sorted(files,key=lambda row:row[1]):
                data=p.read_bytes();z.writestr(name,data)
                h=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                records.append([name,"sha256="+h,str(len(data))])
            records.append(["lerobot-0.4.4.dist-info/RECORD","",""])
            text=io.StringIO(newline="");csv.writer(text).writerows(records)
            z.writestr("lerobot-0.4.4.dist-info/RECORD",text.getvalue())
    with zipfile.ZipFile(wheel) as z:
        for name,h in sources.items():
            if hashlib.sha256(z.read("lerobot/"+name)).hexdigest()!=h:raise ValueError("Wheel source mismatch")
    (out/"lerobot_source_hashes.json").write_text(json.dumps(sources,indent=2)+"\n",encoding="utf8")
    ownership=dict(exporter="build_environment_payload.py",source_identity=codehash,
                   original_readonly_root=str(package),wheel=wheel.name)
    (out/"EXPORT_OWNERSHIP.json").write_text(json.dumps(ownership,indent=2)+"\n",encoding="utf8")
    entries=[(p,"portable_unit/"+p.name) for p in sorted((BASE/"portable_unit").glob("*.py"))]
    entries += [(wheel,wheel.name),(out/"lerobot_source_hashes.json","lerobot_source_hashes.json"),
                (out/"EXPORT_OWNERSHIP.json","EXPORT_OWNERSHIP.json")]
    m=dict(schema="doastra.round2.portable.v1",status="ENVIRONMENT_INPUT_ONLY_NOT_TRAINING_DATA",
           lerobot_wheel=wheel.name,source_identity=codehash,assets=[
               dict(relative_path=rel,sha256=sha(p),size_bytes=p.stat().st_size) for p,rel in entries])
    m["contract_id"]=digest(m)
    target=BASE/"ready_to_upload"/("round2_environment_"+m["contract_id"][:16]+".tar")
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with tarfile.open(target,"x") as tf:
            for p,rel in entries:tf.add(p,arcname=rel,recursive=False)
            data=(json.dumps(m,indent=2)+"\n").encode()
            info=tarfile.TarInfo("manifest.json");info.size=len(data);tf.addfile(info,io.BytesIO(data))
    result=dict(status="PREPARED_NOT_CLOUD_INSTALLED",archive=target.name,sha256=sha(target),
                bytes=target.stat().st_size,lerobot_source_hash=codehash,python_sources=len(sources),
                original_environment_modified=False,contains_training_data=False,contains_weights=False)
    (BASE/"ENVIRONMENT_PAYLOAD.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    target.with_name(target.name+".sha256").write_text(result["sha256"]+"  "+target.name+"\n",encoding="utf8")
    notebook(result)
    print(json.dumps(result,indent=2))
    return result




def notebook(result):
    cells=[]
    def md(s):cells.append(dict(cell_type="markdown",metadata={},source=s.splitlines(keepends=True)))
    def code(s):cells.append(dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
    md("""# 第二轮 Colab：安装兼容环境（不训练）
依据实际预检：Linux x86_64、Python3.13、T4；自带Torch2.11/vision0.26不满足本项目LeRobot0.4.4依赖。
本Notebook把Torch2.10+CUDA12.8、vision0.25和本机实际LeRobot源码安装到独立venv。不会改系统Python或原Windows环境。
运行全部单元会下载依赖、必要时构建Linux wheels，并把完整hash锁和wheelhouse存到你授权的Drive；**不会读训练数据、加载策略权重、调用optimizer或进行仿真**。
第一次build可用CPU；用T4会在安装后顺便检查CUDA矩阵/卷积内核。环境通过仍不是训练恢复资格通过。
Google Drive需有足够空间保存wheelhouse；磁盘低于8GiB余量或单个准备步骤超时会停止并保留日志。网络构建一次最多1800秒、离线安装最多900秒，不自动反复重试。
""")
    code("""from pathlib import Path
import os,sys,subprocess,json
# 首次保持build；重连新VM后改restore并填写归档和SHA。
MODE = "build"  # build | restore
ATTEMPT = "env_attempt_01"  # 新尝试用新名称，避免覆盖
SAVED_ARCHIVE = ""         # restore时填写Drive中的完整环境.tar路径
SAVED_SHA256 = ""          # 对应COMMITTED.json中的sha256
LOCAL = Path("/content/doastra_round2")
LOCAL.mkdir(parents=True,exist_ok=True)
DRIVE = Path("/content/drive/MyDrive/doastra_round2/environment")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
""")
    md("## 1. 上传配套的环境源码包并校验\n文件只有约1.2MB，含实际LeRobot源码及原许可证；不含数据和模型权重。")
    helpers=(BASE/"portable_unit/manifest.py").read_text(encoding="utf8")
    code(helpers+"\nARCHIVE_NAME="+repr(result["archive"])+"\nEXPECTED_SHA256="+repr(result["sha256"])+"""
source=Path("/content")/ARCHIVE_NAME
if not source.is_file():
    from google.colab import files
    print("选择本机 ready_to_upload 目录中的：",ARCHIVE_NAME)
    files.upload()
PAYLOAD=LOCAL/("env_payload_"+EXPECTED_SHA256[:16])
if PAYLOAD.exists():
    verify(PAYLOAD)
else:
    stage(source,EXPECTED_SHA256,PAYLOAD,max_bytes=16*1024**2,max_members=500)
sys.path.insert(0,str(PAYLOAD))
print("环境源码输入校验通过。")
""")
    md("## 2. 挂载Drive\n产物写入MyDrive/doastra_round2/environment，新目录不覆盖已有结果。")
    code("""from google.colab import drive
drive.mount("/content/drive")
DRIVE.mkdir(parents=True,exist_ok=True)
if not ATTEMPT or "/" in ATTEMPT or chr(92) in ATTEMPT or ATTEMPT in {".",".."}:
    raise ValueError("请填写单一新目录名")
WORK=LOCAL/ATTEMPT
""")
    md("""## 3. 构建锁定环境，或从Drive恢复
build：下载一次完整Linux依赖，生成每个wheel的SHA256，保存到Drive，再以--no-index --require-hashes离线安装。
restore：使用之前FROZEN_ENVIRONMENT.json给出的归档路径/SHA，不重新解析依赖。
详细下载/编译输出保存在WORK/logs；失败时请下载日志和本Notebook，不能把失败安装当成环境通过。
""")
    code("""command=[sys.executable,"-B","-m","portable_unit.environment_setup","--payload",str(PAYLOAD),
         "--work",str(WORK),"--drive-output",str(DRIVE),"--mode",MODE]
if MODE=="restore":
    if not SAVED_ARCHIVE or not SAVED_SHA256:
        raise ValueError("restore需要明确归档与SHA256")
    command += ["--archive",SAVED_ARCHIVE,"--sha256",SAVED_SHA256]
env=dict(os.environ,PYTHONPATH=str(PAYLOAD),PYTHONDONTWRITEBYTECODE="1")
subprocess.run(command,cwd=PAYLOAD,env=env,check=True)
print((WORK/"ENVIRONMENT_RESULT.json").read_text())
if (WORK/"FROZEN_ENVIRONMENT.json").exists():
    print("后续恢复使用：",(WORK/"FROZEN_ENVIRONMENT.json").read_text())
""")
    md("## 4. 有GPU才运行真实CUDA内核检查\n只检查矩阵乘、卷积和ACT导入；0训练更新。不把torch.cuda.is_available一个布尔值当内核资格。")
    code("""try:
    probe=subprocess.run(["nvidia-smi"],capture_output=True,text=True,timeout=15)
    has_gpu=probe.returncode==0
except (FileNotFoundError,subprocess.TimeoutExpired):
    has_gpu=False
if has_gpu:
    command=[sys.executable,"-B","-m","portable_unit.environment_setup","--payload",str(PAYLOAD),
             "--work",str(WORK),"--drive-output",str(DRIVE),"--mode","gpu-smoke"]
    subprocess.run(command,cwd=PAYLOAD,env=env,check=True)
    print((WORK/"ENVIRONMENT_RESULT.json").read_text())
else:
    print("CPU环境准备完成；GPU内核检查NOT_RUN。用GPU新VM时从Drive restore后再验。")
""")
    md("## 5. 下载验收结果\n把environment_result.json交给实施AI，再冻结训练平台。无数据时不启动训练。")
    code("""from google.colab import files
files.download(str(WORK/"ENVIRONMENT_RESULT.json"))
""")
    md("""## 完成后释放运行时
确认Drive中已有完整环境归档及COMMITTED回执，再用菜单「运行时/代码执行程序 → 断开连接并删除运行时」释放VM。
单独关闭页面不保证停止消耗CU；只保存Notebook也不会保存venv。正式训练需合格数据、冻结预算和真实保存→新进程恢复资格。
官方：[Colab FAQ](https://research.google.com/colaboratory/faq.html) · [LeRobot0.4.4依赖](https://github.com/huggingface/lerobot/blob/v0.4.4/pyproject.toml) · [Torch CUDA12.8 wheels](https://download.pytorch.org/whl/cu128/torch/)
""")
    j=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name="Python 3",name="python3"),
           language_info=dict(name="python"),colab=dict(name="COLAB_ENV_SETUP.ipynb")),cells=cells)
    for p in (BASE/"COLAB_ENV_SETUP.ipynb",BASE/"ready_to_upload/COLAB_ENV_SETUP.ipynb"):
        p.write_text(json.dumps(j,ensure_ascii=False,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    main()


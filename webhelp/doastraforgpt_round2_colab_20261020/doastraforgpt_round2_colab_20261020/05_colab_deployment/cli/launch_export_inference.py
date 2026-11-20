from pathlib import Path
import os,subprocess,json
base=Path("/content/doastra_round2")
root=base/"b1_input_4c43f70967fbad01"
run=Path("/content/drive/MyDrive/doastra_round2/b1_training/b1_linux_base30_seed886101_20261020_v1")
if not (run/"TERMINAL.json").exists():raise RuntimeError("Training still unfinished; preserve live worker")
EXPORT_SOURCE = None  # Materialized by build_export_launcher.py before sending.
if not isinstance(EXPORT_SOURCE,str):raise ValueError("Missing exact local exporter source")
path=base/"export_inference_v2.py"
if path.exists():
    if path.read_text()!=EXPORT_SOURCE:raise ValueError("Prior exporter source differs")
else:path.write_text(EXPORT_SOURCE)
env=dict(os.environ,PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
result=subprocess.run([str(base/"env_attempt_01/venv/bin/python"),"-B",str(path)],cwd=root,env=env,capture_output=True,text=True,timeout=180)
print(result.stdout,flush=True)
print(result.stderr,flush=True)
result.check_returncode()

from pathlib import Path
import subprocess,os,json
base=Path('/content/doastra_round2')
root=base/'b1_input_4c43f70967fbad01'
env=dict(os.environ,PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
folder=base/'inference_exports/b1_linux_base30_seed886101_20261020_v1'
print('Prior export files:',[(p.name,p.stat().st_size) for p in folder.rglob('*') if p.is_file()] if folder.exists() else 'none')
code="from pathlib import Path; import json; from portable_unit.checkpoint_store import validate; import torch; r=Path('/content/drive/MyDrive/doastra_round2/b1_training/b1_linux_base30_seed886101_20261020_v1'); x=json.loads((r/'RESULT.json').read_text()); v,o=validate(x['checkpoint'],x['identity']); c=torch.load(o,map_location='cpu',weights_only=False); print('CAPSULE_OK',c['step']); from safetensors.torch import save_file; save_file({k:v.detach().cpu().contiguous().clone() for k,v in c['model'].items()},'/content/doastra_round2/inference_diagnostic.safetensors'); print('SAFETENSORS_OK')"
p=subprocess.run([str(base/'env_attempt_01/venv/bin/python'),'-B','-c',code],cwd=root,env=env,capture_output=True,text=True,timeout=60)
print(json.dumps(dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr),indent=2))

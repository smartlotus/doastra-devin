"""Read only this mainline's STATE through authenticated Jupyter file serving.

Fallback for local WSL DNS failures; no kernel commands or remote writes.
"""
from pathlib import Path
import json
from urllib.parse import quote
import requests

ROOT=Path(__file__).resolve().parents[2]
NAME='pusht-mainline-collect-cpu-20261020'
ENDPOINT='m-s-kkb-euw4b1-4dykhbnde8j9'
REMOTE='/content/drive/MyDrive/doastra_round2/mainline_pusht/cohort_a9136da136ec8dea/collection/STATE.json'
CONTRACT='a9136da136ec8dea2672a883b9018f76687210217d4296aca45c5e81e39530be'


def download_status(target):
    own=json.loads((ROOT/'.runtime/colab_cli_20261020/private/sessions.json').read_text(encoding='utf8'))[NAME]
    if own['endpoint']!=ENDPOINT:raise RuntimeError('Own mainline endpoint identity changed')
    url=own['url'].rstrip('/')+'/files/'+quote(REMOTE.strip('/'),safe='/')
    try:
        with requests.get(url,params={'authuser':'0','colab-runtime-proxy-token':own['token']},
                stream=True,timeout=(10,30),allow_redirects=False) as response:
            if response.status_code!=200:raise RuntimeError('Own status read returnedHTTP'+str(response.status_code))
            parts=[];size=0
            for piece in response.iter_content(65536):
                size+=len(piece)
                if size>2*1024**2:raise RuntimeError('Status exceeds2MiB read-only bound')
                parts.append(piece)
        data=b''.join(parts);status=json.loads(data)
    except requests.RequestException as exc:
        raise RuntimeError('Own read-only status transport failed: '+type(exc).__name__) from None
    if status.get('contract_id')!=CONTRACT:raise ValueError('Observed status belongs to a different contract')
    target=Path(target);temporary=target.with_name('.'+target.name+'.read.tmp')
    with temporary.open('wb') as f:f.write(data)
    temporary.replace(target)
    return status

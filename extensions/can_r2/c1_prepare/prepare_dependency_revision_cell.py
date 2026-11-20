"""Verify the known closed bootstrap failure before creating a sibling attempt."""
from pathlib import Path
import importlib.metadata
import json

base=Path('/content/doastra_can_c1_prepare_v1/bootstrap_revision')
failure=json.loads((base/'run/FINAL_RESULT.json').read_text())
if failure['status']!='C1_ENV_PREPARATION_FAILED_NO_AUTOMATIC_RETRY' or 'dependency_download exit1' not in failure['error']:
    raise RuntimeError('Not the known pre-download bootstrap failure')
dispatch=json.loads((base/'DISPATCH.json').read_text());p=Path('/proc/'+str(dispatch['pid'])+'/stat')
if p.exists():
    fields=p.read_text().rsplit(') ',1)[1].split()
    if int(fields[19])==dispatch['proc_start_ticks'] and fields[0]!='Z':raise RuntimeError('Original worker still live')
revision=base.parent/'dependency_revision';revision.mkdir()
print(json.dumps(dict(status='KNOWN_FAILURE_PRESERVED_SIBLING_REVISION_DIRECTORY_ONLY',base_pip_version=importlib.metadata.version('pip'),prior_elapsed_seconds=failure['elapsed_seconds'],native_calls=0)))

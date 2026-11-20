"""Minimal host-directory correction; preserves the published052 payload."""
from research.act_continuation_20261027.contact_deploy052 import build


def notebook(binding):
    result = build.notebook(binding)
    source = ''.join(result['cells'][0]['source'])
    old = "source=Path('/kaggle/temp/contact052_source');source.mkdir(exist_ok=False)"
    assert source.count(old) == 1
    source = source.replace(old, "source=Path('/kaggle/temp/contact052_source');source.mkdir(parents=True,exist_ok=False)")
    compile(source, 'contact055', 'exec')
    result['cells'][0]['source'] = source.splitlines(keepends=True)
    return result

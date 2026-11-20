"""Build a source/metadata-only packet with original relative paths and SHA list."""
import ast
import hashlib
import json
from pathlib import Path
import shutil


def build(source, target):
    source=Path(source).resolve(); target=Path(target).resolve()
    mapping=json.loads((source/'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json').read_bytes())
    pending=[Path('research/act_continuation_20261027/runtime024/worker.py')]
    files=set()
    while pending:
        relative=pending.pop()
        if relative in files: continue
        path=source/relative
        if not path.is_file(): continue
        files.add(relative)
        # Python executes every regular parent package, not only leaf modules.
        pending.extend(parent/'__init__.py' for parent in relative.parents if parent != Path('.'))
        for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
            names=[]
            if isinstance(node,ast.Import): names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.level:
                    base=list(relative.parent.parts)
                    base=base[:len(base)-node.level+1]
                    module='.'.join(base+([node.module] if node.module else []))
                else: module=node.module or ''
                names=[module]+[module+'.'+a.name for a in node.names]
            for name in names:
                mod=Path(*name.split('.'))
                # Follow every repository-local absolute import, including
                # non-research packages; third-party libraries stay external.
                if (source/mod.with_suffix('.py')).is_file() or (source/mod).is_dir():
                    pending.extend([mod.with_suffix('.py'),mod/'__init__.py'])
    files.update(Path(v['path']) for v in mapping['shared'].values())
    files.add(Path(mapping['training']['path']))
    for item in mapping['models'].values():
        files.update(Path(v['path']) for v in item['metadata'].values())
    files.update(map(Path,[
        'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json',
        'reports/project_status_20261028/act_resume_science019/PLAN.json',
        'research/pusht_formal_act_20261024/data_manifest.json',
        'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json']))
    target.mkdir(parents=True,exist_ok=False); rows=[]
    for relative in sorted(files):
        path=(source/relative).resolve();path.relative_to(source)
        if path.suffix not in ('.json','.py') or path.stat().st_size > 10*1024**2:
            raise ValueError('Source/metadata only')
        dst=target/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dst)
        rows.append(dict(path=relative.as_posix(),bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    (target/'PACKET.json').write_text(json.dumps(dict(files=rows,total_bytes=sum(r['bytes'] for r in rows),payload_bytes=0),indent=2))
    return rows

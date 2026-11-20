"""Finally diagnostics for a separately frozen ACT successor notebook; no launch API.

The execution prefix runs once. Reuse the existing bounded, redacting
reader; adapt only the recovery351 filesystem layout. No raw token/log text is
published and no result, STOP, provider receipt, or original file is changed.
"""
import argparse
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import uuid

from research.act_resume_20261027 import diagnostics
from research.act_resume_20261027.diagnostics import Reader, receipt, safe_path

READER_SHA = '645f42ba2313ad7248198198a02d4ce627fdd0b22db48e37935dbb872e918377'
CLOSED_NONCES = frozenset(('76871c72-ec37-410c-bed6-eac35ced4970',
    'd1667877-1a77-49f9-a115-5f9d7de36489', '8fe6c831-9894-4d6c-b433-5612b9515fe6',
    '6b57606d-446b-49e6-bd75-93fcd75a2d6c'))
CLOSED_REFS = frozenset('lotus30/' + name + '/version/1' for name in (
    'act-recovery351-native-20261027', 'act-recovery351-native2-20261027',
    'act-recovery351-native3-20261027', 'act-mainline-prospective004-native'))


def collect(home, output, execution):
    """Fixed file set, <=64 KiB/file and <=4 MiB read; sanitized evidence only."""
    import re
    home, output = Path(home).absolute(), Path(output).absolute()
    if output == home or output.is_relative_to(home) or not safe_path(output):
        raise ValueError('Separate nonlinked evidence output required')
    reader = Reader()
    rows = {}
    for name in ('RUNTIME.private.log', 'worker.private.log', 'setup.private.log',
                 'cold/RESTORE.log', 'cold/outer_stdout.log',
                 'cold/recovery351_terminal/CLOSEOUT.log',
                 'cold/recovery351_work/PROCESS.log'):
        meta, raw = reader.read(home / name, tail=True)
        if raw is not None:
            text = raw.decode('utf8', errors='replace')
            meta['exception_types'] = sorted({match.group(1) for match in re.finditer(
                r'(?m)^(?:[a-zA-Z_][a-zA-Z_0-9]*\.)*([a-zA-Z_][a-zA-Z_0-9]*):', text)
                if match.group(1) in diagnostic_errors})
            meta['observed_markers'] = [label for label in
                ('STOP', 'CHILD_FAILURE', 'DEADLINE', 'UNKNOWN_NO_REPLAY_NOT_PROVIDER_RELEASE')
                if label in text]
            # Fixed basenames/labels only; paths, exception messages and secrets stay private.
            frames = []
            for match in re.finditer(r'(?m)^  File "([^"\r\n]+)", line ([0-9]{1,7}),', text):
                frame = match.group(1).replace('\\', '/').rsplit('/', 1)[-1].split('::', 1)[0]
                if frame in ('cold_boot.py', 'setup.py', 'binding.py', 'relay.py', 'owned.py',
                             'runtime.py', 'supervisor.py', 'worker.py', 'provider_persistence.py'):
                    frames.append(dict(file=frame, line=int(match.group(2))))
            meta['traceback_frames'] = frames[-24:]
        rows[name] = meta
    for name in ('cold/RECOVERY351_SETUP.json', 'cold/LATE_BINDING.json',
                 'cold/RECOVERY351_SCOPE.json', 'cold/RECOVERY351_CONFIG.json',
                 'cold/recovery351_terminal/SUPERVISOR_TERMINAL.json',
                 'cold/recovery351_terminal/PROVIDER.json',
                 'cold/recovery351_terminal/LOCAL_ARCHIVE.json',
                 'cold/recovery351_terminal/VIEW_ERROR.json'):
        rows[name] = receipt(reader, home / name)
    result = dict(schema='act-recovery-evidence-successor001.v1', execution=execution,
        files=rows, bytes_sampled=diagnostic_total_cap - reader.remaining,
        limits=dict(per_file=diagnostic_file_cap, total=diagnostic_total_cap,
                    selected_files=len(rows)), provider_release_confirmed=False,
        scientific_counts='UNCHANGED_UNKNOWN_WITHOUT_ORIGINAL_ACCEPTANCE',
        automatic_replay=False, raw_text_exported=False)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'RECOVERY_EVIDENCE.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


diagnostic_file_cap = diagnostics.FILE_CAP
diagnostic_total_cap = diagnostics.TOTAL_CAP
diagnostic_errors = diagnostics.ERRORS


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def instrument(document, *, source_sha256, nonce, endpoint, task_id, home, output):
    """Compose before freeze. Fresh identity is necessary, never scientific admission."""
    uuid.UUID(nonce)
    if nonce in CLOSED_NONCES or endpoint in CLOSED_REFS or not task_id or task_id == 'ACT-RECOVERY351-20261027':
        raise ValueError('Closed assignment cannot be replayed; new task scope required')
    cells = [c for c in document['cells'] if c['cell_type'] == 'code']
    if len(cells) != 1:
        raise ValueError('Exactly one original code cell required')
    source = ''.join(cells[0]['source'])
    if digest(source.encode()) != source_sha256 or '_act_ev_' in source:
        raise ValueError('Original source differs or already instrumented')
    tree = ast.parse(source)
    assignments = [n for n in tree.body if isinstance(n, ast.Assign) and
        any(isinstance(t, ast.Name) and t.id == 'assignment' for t in n.targets)]
    if len(assignments) != 1:
        raise ValueError('One original literal assignment required')
    identity = ast.literal_eval(assignments[0].value)
    if (identity['notebook_uuid'], identity['endpoint'], identity['task_id']) != (nonce, endpoint, task_id):
        raise ValueError('Explicit successor identity differs from original cell')
    updates = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
        isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute) and
        isinstance(n.func.value.value, ast.Name) and n.func.value.value.id == 'os' and
        n.func.value.attr == 'environ' and n.func.attr == 'update']
    if len(updates) != 1:
        raise ValueError('One original environment binding required')
    paths = {k.arg: ast.literal_eval(k.value) for k in updates[0].keywords
             if k.arg in ('ACT_RECOVERY351_FRESH_HOME', 'ACT_RECOVERY351_OUTPUT')}
    if paths != dict(ACT_RECOVERY351_FRESH_HOME=home, ACT_RECOVERY351_OUTPUT=output):
        raise ValueError('Evidence paths differ from original runtime binding')
    if Path(output) == Path(home) or Path(output).is_relative_to(Path(home)):
        raise ValueError('Evidence must be outside original home')
    executed = source
    legacy_marker = '# Preserve the VM-side decision logs on every exit so a STOP is attributable.\n'
    legacy_replaced = legacy_marker in source
    if legacy_replaced:
        # Recognize the exact existing diagnostic suffix, not arbitrary code by marker.
        from research.act_continuation_20261027.recovery351.deployment003_launch import launch
        # The suffix has runtime home/output literals, so bind the exact expected block
        # through the current reviewed generator instead of substring-deleting its body.
        expected = launch._notebook(dict(packet={'sha256':'0'*64}, cold={'sha256':'1'*64},
            input_dataset='unused', grant_dataset='unused'), identity, nonce)
        expected_source = ''.join(expected['cells'][0]['source'])
        expected_suffix = expected_source.split(legacy_marker, 1)[1]
        compact = nonce.replace('-', '')
        expected_suffix = expected_suffix.replace(repr('/tmp/act_recovery351_' + compact), repr(home))
        expected_suffix = expected_suffix.replace(repr('/kaggle/working/act_recovery351_' + compact), repr(output))
        prefix, suffix = source.split(legacy_marker, 1)
        if suffix != expected_suffix:
            raise ValueError('Legacy diagnostic suffix differs; explicit new source required')
        executed = prefix + 'if code:\n    raise SystemExit(code)\n'
    reader = Path(diagnostics.__file__).read_bytes()
    if digest(reader) != READER_SHA:
        raise ValueError('Reviewed reader source differs')
    collector = inspect.getsource(collect)
    code = 'import hashlib as _act_ev_hashlib\n'
    code += '_act_ev_reader=' + repr(reader.decode()) + '\n'
    code += 'assert _act_ev_hashlib.sha256(_act_ev_reader.encode()).hexdigest()==' + repr(READER_SHA) + '\n'
    code += '_act_ev_ns={"__name__":"act_successor_evidence"}\n'
    code += 'exec(compile(_act_ev_reader,"bounded_diagnostics.py","exec"),_act_ev_ns)\n'
    code += '_act_ev_ns.update(diagnostic_file_cap=_act_ev_ns["FILE_CAP"], diagnostic_total_cap=_act_ev_ns["TOTAL_CAP"], diagnostic_errors=_act_ev_ns["ERRORS"])\n'
    code += 'exec(compile(' + repr(collector) + ',"recovery_evidence.py","exec"),_act_ev_ns)\n'
    code += '_act_ev_source=' + repr(executed) + '\n'
    code += 'assert _act_ev_hashlib.sha256(_act_ev_source.encode()).hexdigest()==' + repr(digest(executed.encode())) + '\n'
    code += '_act_ev_execution={"state":"RETURNED"}\n'
    code += 'try:\n    exec(compile(_act_ev_source,"original_act_cell.py","exec"),globals())\n'
    code += 'except BaseException as _act_ev_error:\n'
    code += '    _act_ev_execution={"state":"RAISED","error_type":type(_act_ev_error).__name__}\n'
    code += '    if isinstance(_act_ev_error,SystemExit) and type(_act_ev_error.code) is int:\n'
    code += '        _act_ev_execution["exit_code"]=_act_ev_error.code\n    raise\n'
    code += 'finally:\n    try:\n        _act_ev_ns["collect"](' + repr(home) + ',' + repr(output) + ',_act_ev_execution)\n'
    code += '    except Exception:\n        print("ACT_SUCCESSOR_EVIDENCE_EXPORT_FAILED")\n'
    compile(code, 'act_successor_composed', 'exec')
    result = copy.deepcopy(document)
    next(c for c in result['cells'] if c['cell_type'] == 'code').update(
        source=code.splitlines(keepends=True), outputs=[], execution_count=None)
    return result, dict(schema='act-successor-evidence-composition001.v1',
        original_cell_sha256=source_sha256, reader_sha256=READER_SHA,
        executed_cell_sha256=digest(executed.encode()), legacy_collector_replaced=legacy_replaced,
        collector_sha256=digest(collector.encode()), notebook_uuid=nonce,
        endpoint=endpoint, task_id=task_id, original_cell_executions=1,
        provider_calls=0, submitted=False, automatic_replay=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'output', 'source-sha256', 'nonce', 'endpoint', 'task-id', 'home', 'runtime-output'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    result, receipt_row = instrument(json.loads(Path(a.input).read_bytes()),
        source_sha256=a.source_sha256, nonce=a.nonce, endpoint=a.endpoint,
        task_id=a.task_id, home=a.home, output=a.runtime_output)
    with Path(a.output).open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(receipt_row))


if __name__ == '__main__':
    main()

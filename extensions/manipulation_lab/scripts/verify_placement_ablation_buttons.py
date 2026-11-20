"""Check the six buttons of one bounded diagnostic without launching anything, and bind their bytes."""
import argparse
import hashlib
import json
import subprocess

from manipulation_lab.storage import ROOT, write_json

STAGES = {
    'P03': ('ablation.ps1', 'reports/placement_ablation_preparation_20261010/BUTTONS.json',
            {'Preview_P03.bat': ('preview', False), 'Launch_P03.bat': ('launch', True), 'Pause_P03.bat': ('pause', True),
             'Resume_P03.bat': ('resume', True), 'Monitor_P03.bat': ('monitor', False), 'Status_P03.bat': ('status', False)}),
    'P04': ('provenance.ps1', 'reports/placement_provenance_preparation_20261010/BUTTONS.json',
            {'Preview_P04.bat': ('preview', False), 'Launch_P04.bat': ('launch', True), 'Pause_P04.bat': ('pause', True),
             'Resume_P04.bat': ('resume', True), 'Monitor_P04.bat': ('monitor', False), 'Status_P04.bat': ('status', False)}),
    'P2': ('residual.ps1', 'reports/placement_residual_preparation_20261011/BUTTONS.json',
           {'Preview_P2.bat': ('preview', False), 'Launch_P2.bat': ('launch', True), 'Pause_P2.bat': ('pause', True),
            'Resume_P2.bat': ('resume', True), 'Monitor_P2.bat': ('monitor', False), 'Status_P2.bat': ('status', False)})}
SCRIPTS = ('ablation.ps1', 'provenance.ps1', 'run.ps1')


def parse_errors(path):
    script = ('$t=$null;$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('
              "'%s',[ref]$t,[ref]$e)|Out-Null;$e|%%{ $_.Message };exit $e.Count" % str(path).replace("'", "''"))
    run = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script],
                         capture_output=True, text=True, timeout=60)
    return run.returncode, run.stdout.strip()


def main(stage):
    entry_script, output_path, expected = STAGES[stage]
    bound = ('scripts' + chr(92) + entry_script).encode()
    buttons = []
    for name, (action, needs_execute) in expected.items():
        raw = (ROOT / name).read_bytes()
        text = raw.decode('ascii')
        if b'\r\n' not in raw:
            raise ValueError(name + ' must use CRLF for cmd')
        if f'-Action {action}' not in text:
            raise ValueError(name + ' does not select its own action')
        if ('-Execute' in text) != needs_execute:
            raise ValueError(name + ' explicit-execute flag mismatch')
        if bound not in raw:
            raise ValueError(name + ' is not bound to the ' + stage + ' entry script')
        if 'pause' not in text.lower() or 'exit /b' not in text:
            raise ValueError(name + ' does not retain its result for the user')
        buttons.append({'file': 'extensions/manipulation_lab/' + name, 'action': action, 'explicit_execute': needs_execute,
                        'sha256': hashlib.sha256(raw).hexdigest(), 'keeps_exit_code': True})
    checked = []
    for script in SCRIPTS:
        code, message = parse_errors(ROOT / 'scripts' / script)
        if code != 0:
            raise ValueError(f'PowerShell parser rejected {script}: {message}')
        checked.append({'file': 'extensions/manipulation_lab/scripts/' + script, 'parser_exit_code': code})
    output = ROOT / output_path
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, {'status': 'PASS', 'stage': stage, 'buttons': buttons, 'powershell_parser': checked,
        'parser_errors': [], 'formal_launch_executed': False,
        'scope': 'Static/action/exit-code checks of the six ' + stage + ' entries plus PowerShell parse of the entry scripts; no worker started'},
        replace=True)
    print('PASS: ' + str(output) + ' ' + json.dumps({'stage': stage, 'buttons': len(buttons), 'scripts': len(checked)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', nargs='?', default='P03', choices=sorted(STAGES))
    main(parser.parse_args().stage)

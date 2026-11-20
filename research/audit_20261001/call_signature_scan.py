"""Scan driver-to-library calls for keyword names the callee does not accept.

Why this shape: the S3 admission bug was `pair_material_report(table, tau=..., **PAIR_FLOORS)` where
PAIR_FLOORS also carried a documentation key `source`.  It raised TypeError only once a pair table
existed, i.e. after GPU hours.  The same shape anywhere on tonight's unattended path fails at the
first real call, when nobody is present.

Method: parse each driver's AST, resolve every call target it can name (module attribute or imported
name), import the callee in the production interpreter, and compare the keyword arguments against
`inspect.signature`.  Calls whose target cannot be resolved statically are counted as skips rather
than guessed at, and a callee accepting **kwargs is not charged with unknown keywords.

It reports candidates for reading, not verdicts: a skip is not a pass.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


class Collector(ast.NodeVisitor):
    def __init__(self):
        self.imports = {}          # local alias -> dotted module path
        self.froms = {}            # local name -> module.dotted
        self.dict_keys = {}        # module-level dict name -> its constant keys
        self.calls = []

    def prime(self, tree):
        """Read module-level dict literals so a later `**SOME_FLOORS` is not opaque.

        The S3 defect spread a named constant dict, so resolving only inline literals would have
        missed the very incident this scan exists for.
        """
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Dict):
                keys = [key.value for key in statement.value.keys
                        if isinstance(key, ast.Constant) and isinstance(key.value, str)]
                for target in statement.targets:
                    if isinstance(target, ast.Name):
                        self.dict_keys[target.id] = keys

    def visit_Import(self, node):
        for alias in node.names:
            self.imports[(alias.asname or alias.name).split('.')[0]] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        module = node.module or ''
        for alias in node.names:
            self.froms[alias.asname or alias.name] = f'{module}.{alias.name}'
        self.generic_visit(node)

    def _dotted(self, node):
        if isinstance(node, ast.Name):
            return self.froms.get(node.id) or self.imports.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self._dotted(node.value)
            if base:
                return f'{base}.{node.attr}'
        return None

    def visit_Call(self, node):
        keywords = [keyword.arg for keyword in node.keywords if keyword.arg is not None]
        spread = any(keyword.arg is None for keyword in node.keywords)
        # `**FLOORS` is the shape that actually broke S3: the keys live in a dict literal elsewhere,
        # so a scan that only reads explicit keywords would be blind to the incident it was written
        # for.  A dict literal's constant keys are checked; a runtime-computed mapping stays a skip.
        spread_keys, spread_opaque = [], False
        for keyword in node.keywords:
            if keyword.arg is not None:
                continue
            if isinstance(keyword.value, ast.Dict):
                spread_keys += [key.value for key in keyword.value.keys
                                if isinstance(key, ast.Constant) and isinstance(key.value, str)]
                if any(not isinstance(key, ast.Constant) for key in keyword.value.keys):
                    spread_opaque = True
            elif isinstance(keyword.value, ast.Name) and keyword.value.id in self.dict_keys:
                spread_keys += self.dict_keys[keyword.value.id]
            else:
                spread_opaque = True
        self.calls.append({'dotted': self._dotted(node.func), 'line': node.lineno,
                           'keywords': keywords, 'spread': spread, 'spread_keys': spread_keys,
                           'spread_opaque': spread_opaque, 'positional': len(node.args)})
        self.generic_visit(node)


def resolve(dotted):
    parts = dotted.split('.')
    for index in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:index]))
        except Exception:                                     # noqa: BLE001
            continue
        for attribute in parts[index:]:
            obj = getattr(obj, attribute, None)
            if obj is None:
                return None
        if callable(obj):
            return obj
        return None
    return None


def check_file(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'), filename=str(path))
    collector = Collector()
    collector.prime(tree)
    collector.visit(tree)
    problems, skips, opaque = [], 0, 0
    for call in collector.calls:
        if not call['dotted']:
            continue
        target = resolve(call['dotted'])
        if target is None:
            skips += 1
            continue
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            skips += 1
            continue
        parameters = signature.parameters
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            continue
        accepted = {name for name, parameter in parameters.items()
                    if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)}
        candidates = list(call['keywords']) + list(call.get('spread_keys') or [])
        if call.get('spread_opaque'):
            # a mapping we cannot read statically: counted as a blind spot, never as a pass
            opaque += 1
        unknown = sorted(set(name for name in candidates if name not in accepted))
        if unknown:
            problems.append({'file': str(path), 'line': call['line'], 'callee': call['dotted'],
                             'unknown_keywords': unknown,
                             'from_dict_splat': bool(set(unknown) & set(call.get('spread_keys') or [])),
                             'accepted': sorted(accepted)})
    return {'calls': len(collector.calls), 'skipped_unresolved': skips,
            'opaque_spreads': opaque, 'problems': problems}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+')
    args = parser.parse_args(argv)
    totals = {'files': 0, 'calls': 0, 'skipped': 0, 'opaque': 0}
    problems = []
    for path in args.paths:
        result = check_file(path)
        totals['files'] += 1
        totals['calls'] += result['calls']
        totals['skipped'] += result['skipped_unresolved']
        totals['opaque'] += result['opaque_spreads']
        problems += result['problems']
    print(json.dumps({'files_checked': totals['files'], 'calls_examined': totals['calls'],
                      'targets_unresolved_skipped': totals['skipped'],
                      'opaque_dict_spreads': totals['opaque'],
                      'problems': len(problems), 'details': problems[:30]}, indent=2))
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())

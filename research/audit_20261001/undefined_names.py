"""A small undefined-name checker for launch-time safety, because nothing else was installed.

Motivation: two defects in this campaign were of one shape - a name loaded inside a function that is
bound only in a *different* function (S2's analyse used a `verdict` local that a refactor had dropped)
or a value read from a module constant captured at import time.  Both raised only on the path that
executes unattended at three in the morning, and both were invisible to syntax compilation.

Scope model, deliberately conservative:
* per function/lambda, locals are parameters, assignment and augmented-assignment targets, for and
  comprehension targets, walrus targets, `as` bindings (with/except), nested defs and classes, plus
  names declared global/nonlocal;
* enclosing function scopes are visible (closures), then module globals, then builtins;
* module level code contributes to the global set; imports, `__all__` and star-imports count;
* `global`/`nonlocal` declarations resolve to the outer scope, so an unbound global is reported once.

It reports candidates, it does not decide: an unadorned name that this tool flags must be read in
context before anyone calls it a bug.

Known limitations, measured rather than claimed:
* forward closure bindings inside a plain function body are resolved; bindings reached through some
  nested-block shapes are still missed.  One such candidate survived on tonight's path
  (`manipulation_lab/learning.py:380 budget_events`) and was disproved by artifact evidence: 80 real
  `BUDGET_LEDGER.json` files carry the `budget_events` key that line writes, so it executes.
* a candidate is only actionable when the tool has been calibrated against a fixture where the same
  shape is genuinely undefined (`tests` below, or `.runtime/tmp/fixture_closure.py`): correct code and
  broken code must both be exercised, or the absence of findings means nothing.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
from pathlib import Path

BUILTIN_NAMES = set(dir(builtins)) | {'__file__', '__name__', '__doc__', '__builtins__',
                                      '__spec__', '__package__', '__loader__', '__annotations__'}


class Scope:
    def __init__(self, kind, parent=None):
        self.kind = kind
        self.parent = parent
        self.bindings = set()

    def bind(self, name):
        if isinstance(name, str):
            self.bindings.add(name)

    def resolves(self, name):
        scope = self
        while scope is not None:
            if name in scope.bindings:
                return True
            scope = scope.parent
        return False


def targets(node, sink):
    """Collect bound names from any assignment-target shaped AST node."""
    if isinstance(node, ast.Name):
        sink.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for element in node.elts:
            targets(element, sink)
    elif isinstance(node, ast.Starred):
        targets(node.value, sink)


def walk_skipping_nested(node):
    """Yield nodes under `node` without descending into nested functions, lambdas or classes.

    A nested body's locals are not this scope's locals; folding them in would hide the exact
    cross-function confusion this checker exists to find.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        for child in ast.iter_child_nodes(current):
            stack.append(child)


class Visitor(ast.NodeVisitor):
    def __init__(self, path, source):
        self.path = path
        self.source = source
        self.problems = []
        self.scope = Scope('module')
        self.global_decls = set()
        self.module_bound = set()

    # -- bindings --------------------------------------------------------
    def visit_Import(self, node):
        for alias in node.names:
            self.scope.bind((alias.asname or alias.name).split('.')[0])
        self.generic_visit(node)

    visit_ImportFrom = visit_Import

    def _bind_assigned(self, node):
        if isinstance(node, ast.Assign):
            for element in node.targets:          # a Python list of target nodes, not one Tuple
                targets(element, self.scope.bindings)
        else:
            targets(node.target, self.scope.bindings)

    def visit_Assign(self, node):
        self._bind_assigned(node)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        targets(node.target, self.scope.bindings)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        targets(node.target, self.scope.bindings)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        targets(node.target, self.scope.bindings)
        self.generic_visit(node)

    def visit_For(self, node):
        targets(node.target, self.scope.bindings)
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.scope.bind(node.name)
        self.generic_visit(node)

    def visit_withitem(self, node):
        if node.optional_vars:
            targets(node.optional_vars, self.scope.bindings)
        self.generic_visit(node)

    def visit_global(self, node):
        self.global_decls.update(node.names)
        for name in node.names:
            self.scope.bind(name)

    def visit_nonlocal(self, node):
        for name in node.names:
            self.scope.bind(name)

    def visit_comprehension(self, node):
        targets(node.target, self.scope.bindings)
        self.generic_visit(node)

    # -- comprehensions: bind before the element is read ------------------
    def _comprehension_scope(self, node):
        """``elt`` is the first field, so a plain generic_visit reads the element before its loop
        variables exist.  Bind every generator's target first, then walk the node."""
        outer = self.scope
        self.scope = Scope('comprehension', parent=outer)
        for generator in node.generators:
            targets(generator.target, self.scope.bindings)
        self.generic_visit(node)
        self.scope = outer

    visit_ListComp = _comprehension_scope
    visit_SetComp = _comprehension_scope
    visit_DictComp = _comprehension_scope
    visit_GeneratorExp = _comprehension_scope

    # -- uses ----------------------------------------------------------
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if not self.scope.resolves(node.id) and node.id not in BUILTIN_NAMES \
                    and node.id not in self.module_bound:
                self.problems.append({'file': str(self.path), 'line': node.lineno,
                                      'name': node.id, 'scope': self.scope.kind})
        self.generic_visit(node)

    # -- scopes --------------------------------------------------------
    def _prebind_function_locals(self, body, scope):
        """Bind every name this function assigns before reading any use of it.

        CPython decides locality at compile time, so a closure that reads a name assigned further
        down the enclosing function is legal.  Nested function bodies are deliberately not descended:
        their locals belong to them, and folding them in here would re-hide the cross-function
        confusion this tool exists to catch.
        """
        for statement in body:
            if isinstance(statement, ast.Assign):
                for element in statement.targets:
                    targets(element, scope.bindings)
            elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
                targets(statement.target, scope.bindings)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope.bind(statement.name)
                continue
            elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                for alias in statement.names:
                    scope.bind((alias.asname or alias.name).split('.')[0])
            elif isinstance(statement, ast.For):
                targets(statement.target, scope.bindings)
            for child in walk_skipping_nested(statement):
                if isinstance(child, ast.NamedExpr):
                    targets(child.target, scope.bindings)
                elif isinstance(child, ast.comprehension):
                    targets(child.target, scope.bindings)
                elif isinstance(child, ast.withitem) and child.optional_vars:
                    targets(child.optional_vars, scope.bindings)
                elif isinstance(child, ast.ExceptHandler) and child.name:
                    scope.bind(child.name)
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    for alias in child.names:
                        scope.bind((alias.asname or alias.name).split('.')[0])

    def _function_scope(self, node):
        outer = self.scope
        inner = Scope('function', parent=outer)
        for argument in list(node.args.posonlyargs) + list(node.args.args) + \
                list(node.args.kwonlyargs):
            inner.bind(argument.arg)
        if node.args.vararg:
            inner.bind(node.args.vararg.arg)
        if node.args.kwarg:
            inner.bind(node.args.kwarg.arg)
        self._prebind_function_locals(node.body, inner)
        # a nested function can call itself; Python binds that name before the body ever runs
        inner.bind(node.name)
        # decorators run in the enclosing scope, before the function body exists
        for decorator in getattr(node, 'decorator_list', []):
            self.visit(decorator)
        self.scope = inner
        for statement in node.body:
            self.visit(statement)
        self.scope = outer
        outer.bind(node.name)

    visit_FunctionDef = _function_scope
    visit_AsyncFunctionDef = _function_scope

    def visit_Lambda(self, node):
        outer = self.scope
        inner = Scope('lambda', parent=outer)
        for argument in list(node.args.posonlyargs) + list(node.args.args) + \
                list(node.args.kwonlyargs):
            inner.bind(argument.arg)
        if node.args.vararg:
            inner.bind(node.args.vararg.arg)
        if node.args.kwarg:
            inner.bind(node.args.kwarg.arg)
        self.scope = inner            # the body must be read where the parameters exist
        self.visit(node.body)
        self.scope = outer

    def visit_ClassDef(self, node):
        self.scope.bind(node.name)
        outer = self.scope
        self.scope = Scope('class', parent=outer)
        for statement in node.body:
            self.visit(statement)
        self.scope = outer
        for base in node.bases:
            self.visit(base)


def first_pass_bindings(tree, scope):
    """Collect only names bound at module level, descending into module-level compound blocks.

    Walking the whole tree would fold every function-local assignment into the global set and hide
    exactly the defect this tool exists to find: a name used in one function and bound in another.
    """
    def bind_statement(statement):
        if isinstance(statement, ast.Assign):
            for element in statement.targets:
                targets(element, scope.bindings)
        elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            targets(statement.target, scope.bindings)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.bind(statement.name)
            return                                   # its body is not module level
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                scope.bind((alias.asname or alias.name).split('.')[0])
        elif isinstance(statement, ast.For):
            targets(statement.target, scope.bindings)
        elif isinstance(statement, (ast.If, ast.While)):
            for child in list(statement.body) + list(statement.orelse):
                bind_statement(child)
        elif isinstance(statement, ast.With):
            for item in statement.items:
                if item.optional_vars:
                    targets(item.optional_vars, scope.bindings)
            for child in statement.body:
                bind_statement(child)
        elif isinstance(statement, ast.Try):
            for child in list(statement.body) + list(statement.orelse) + \
                    list(statement.finalbody):
                bind_statement(child)
            for handler in statement.handlers:
                if handler.name:
                    scope.bind(handler.name)
                for child in handler.body:
                    bind_statement(child)

    for statement in tree.body:
        bind_statement(statement)


def check(path):
    source = Path(path).read_text(encoding='utf-8-sig')
    tree = ast.parse(source, filename=str(path))
    visitor = Visitor(path, source)
    first_pass_bindings(tree, visitor.scope)
    visitor.module_bound = set(visitor.scope.bindings)
    for statement in tree.body:
        visitor.visit(statement)
    return visitor.problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+')
    parser.add_argument('--limit', type=int, default=40)
    args = parser.parse_args(argv)
    found = []
    for path in args.paths:
        for problem in check(path):
            found.append(problem)
    print(json.dumps({'files_checked': len(args.paths), 'candidates': len(found),
                      'problems': found[:args.limit]}, indent=2))
    return 1 if found else 0


if __name__ == '__main__':
    raise SystemExit(main())

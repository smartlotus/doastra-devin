"""Resolve pinned input aliases within caller-bound immutable source mounts.

No provider discovery, environment mutation, staging, or scientific calls occur.
The caller must bind source refs and mount roots to its new frozen run. Identical
copies are transport aliases of one source, never independent evidence.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re


class ResolutionError(ValueError):
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


@dataclass(frozen=True)
class Resolution:
    manifest: Path
    evidence: dict


def _name(name):
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in '/\\:'):
        raise ValueError('Only simple colocated member names are allowed')
    return name


def _pin(pin):
    if (type(pin.get('bytes')) is not int or pin['bytes'] < 0
            or re.fullmatch(r'[0-9a-f]{64}', pin.get('sha256', '')) is None):
        raise ValueError('Exact byte count and SHA-256 pin required')


def _proof(path, root, pin):
    # Keep lexical aliases in evidence; never follow one outside the bound mount.
    if not path.resolve().is_relative_to(root):
        return dict(status='OUTSIDE_CONTEXT')
    if any(p.is_symlink() for p in (path, *path.parents) if p != root and p.is_relative_to(root)):
        return dict(status='SYMLINK_REJECTED')
    if not path.is_file():
        return dict(status='MISSING')
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while block := stream.read(1024**2):
            size += len(block)
            digest.update(block)
    actual = dict(bytes=size, sha256=digest.hexdigest())
    return dict(actual, status='MATCH' if all(actual[k] == pin[k] for k in actual) else 'PIN_MISMATCH')


def resolve_bundle(*, contexts, source_refs, manifest_name, manifest_pin, members,
                   preferred_ref=None, validate=None):
    """Return a complete pinned colocated bundle, retaining all candidate proofs.

    contexts maps exact versioned provider refs to explicit mounted directories;
    source_refs is the independently frozen allowed ref sequence, not inferred
    from a path or manifest. Optional validate(manifest_path) checks semantics
    and must raise ValueError on rejection. Every candidate is audited first.
    A preferred_ref is strict: failure there never falls back to another source.
    Without preference, complete byte-identical bundles use ref/path sort order.
    Missing or mismatched siblings cannot supply any member to another parent.
    """
    _name(manifest_name)
    _pin(manifest_pin)
    if not members or manifest_name in members:
        raise ValueError('A nonempty separate payload inventory is required')
    for name, pin in members.items():
        _name(name)
        _pin(pin)
    if (not source_refs or len(set(source_refs)) != len(source_refs)
            or set(contexts) != set(source_refs)
            or any(re.fullmatch(r'[^/]+/[^/]+/[1-9][0-9]*', ref) is None for ref in source_refs)
            or (preferred_ref is not None and preferred_ref not in source_refs)):
        raise ValueError('Exact frozen immutable source contexts required')
    evidence = dict(source_refs=sorted(source_refs), preferred_ref=preferred_ref,
                    manifest_pin=dict(manifest_pin), candidates=[], independent_sources=False)
    valid = []
    roots = []
    for ref in sorted(source_refs):
        lexical = Path(contexts[ref]).absolute()
        root = lexical.resolve()
        if (lexical.is_symlink() or not root.is_dir()
                or any(root.is_relative_to(other) or other.is_relative_to(root) for other in roots)):
            raise ValueError('Distinct existing non-symlink context roots required')
        roots.append(root)
        candidates = sorted(root.rglob(manifest_name), key=lambda p: p.as_posix())
        for path in candidates:
            row = dict(source_ref=ref, manifest=str(path), manifest_proof=_proof(path, root, manifest_pin), members={})
            evidence['candidates'].append(row)
            if row['manifest_proof']['status'] != 'MATCH':
                row['status'] = 'MANIFEST_REJECTED'
                continue
            for name in sorted(members):
                row['members'][name] = _proof(path.with_name(name), root, members[name])
            row['status'] = 'PAYLOAD_REJECTED'
            if any(proof['status'] != 'MATCH' for proof in row['members'].values()):
                continue
            if validate is not None:
                try:
                    validate(path)
                except ValueError as error:
                    row.update(status='SEMANTICS_REJECTED', error=str(error))
                    continue
            row['status'] = 'COMPLETE_PINNED_ALIAS'
            valid.append((ref, path))
    eligible = [(ref, path) for ref, path in valid if preferred_ref is None or ref == preferred_ref]
    if not eligible:
        raise ResolutionError('No complete pinned bundle in the required source context', evidence)
    ref, path = eligible[0]
    evidence.update(selected_source_ref=ref, selected_manifest=str(path), complete_aliases=len(valid))
    return Resolution(path, evidence)

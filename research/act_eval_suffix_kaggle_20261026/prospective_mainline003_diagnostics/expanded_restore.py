"""New restore revision: original installer AST with training transport replaced.

Does not edit or monkeypatch original modules. Supply returned callable through
the original bootstrap.prepare(..., restore_environment=callable) injection.
Root must bind this source and archive_provenance in the new runtime revision.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath

ORIGINAL_SHA = 'c4d48592a4ff9895b0d9fbbb9ea0c881c43ad178fed980ff55e1b9ed55d10137'
MANIFEST_SHA = '008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
ARCHIVE_SHA = '2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f'
ARCHIVE_BYTES = 4531578880


def sha(path, stop=lambda: None):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            stop()
            h.update(block)
    return h.hexdigest()


def verify_assets(mount, stop, expected_manifest=MANIFEST_SHA, expected_count=112):
    """Exact pinned manifest, complete member set, every full member hash."""
    # Same root canonicalization as the previously executed Kaggle environment verifier.
    mount = Path(mount).resolve(strict=True)
    if not mount.is_dir():
        raise ValueError('Real mounted training directory required')
    manifest = mount/'manifest.json'
    if manifest.is_symlink() or sha(manifest, stop) != expected_manifest:
        raise ValueError('Original training manifest differs')
    assets = json.loads(manifest.read_bytes())['assets']
    if len(assets) != expected_count:
        raise ValueError('Original asset count differs')
    names = set()
    for row in assets:
        stop()
        name = PurePosixPath(row['relative_path'])
        if name.is_absolute() or '..' in name.parts or '\\' in row['relative_path'] or name.as_posix() in names:
            raise ValueError('Invalid/duplicate training member')
        names.add(name.as_posix())
        path = mount.joinpath(*name.parts)
        relative_chain = [mount.joinpath(*name.parts[:i]) for i in range(1, len(name.parts)+1)]
        if any(p.is_symlink() for p in relative_chain):
            raise ValueError('Symlink training member rejected')
        path.resolve().relative_to(mount.resolve())
        if not path.is_file() or path.stat().st_size != row['size_bytes'] or sha(path, stop) != row['sha256']:
            raise ValueError('Original complete member bytes differ')
    # Original bundle has only manifest, lock and wheels. Do not let pip discover extra wheels.
    actual = set()
    for path in mount.rglob('*'):
        stop()
        if path.is_symlink():
            raise ValueError('Symlink input rejected')
        if path.is_file():
            actual.add(path.relative_to(mount).as_posix())
        if len(actual) > expected_count+1:
            raise ValueError('Unexpected training files')
    if actual != names | {'manifest.json'}:
        raise ValueError('Missing/extra training files')
    stop()
    return mount.resolve()


def transformed_restore(source):
    """Three explicit AST changes; all installer/native/exact-Python code retained."""
    if hashlib.sha256(source).hexdigest() != ORIGINAL_SHA:
        raise ValueError('Original restore source hash differs')
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'restore')
    fn = copy.deepcopy(fn)
    loops = [n for n in fn.body if isinstance(n, ast.For)
             and ast.unparse(n.iter) == "[('training', training_ref), ('native', native_ref)]"]
    if len(loops) != 1:
        raise ValueError('Original archive loop differs')
    loop = loops[0]
    # Keep the native loop body, including original get/full SHA/unpack, unchanged.
    loop.iter = ast.parse("[('native', native_ref)]", mode='eval').body
    index = fn.body.index(loop)
    fn.body.insert(index, ast.parse('_bind_training_mount(target, stop)').body[0])
    receipts = [n for n in fn.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'receipt' for t in n.targets)]
    if len(receipts) != 1 or not isinstance(receipts[0].value, ast.Call):
        raise ValueError('Original receipt differs')
    receipts[0].value.keywords.extend([
        ast.keyword(arg='training_transport_revision', value=ast.Constant('EXPANDED_FULL_MEMBER_SHA003')),
        ast.keyword(arg='training_archive_runtime_downloaded', value=ast.Constant(False)),
        ast.keyword(arg='training_archive_provenance', value=ast.Name(id='_archive_provenance', ctx=ast.Load())),
        ast.keyword(arg='training_manifest_sha256', value=ast.Constant(MANIFEST_SHA)),
        ast.keyword(arg='training_assets_verified', value=ast.Constant(112))])
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


def make_restore(mount, original_module, archive_provenance):
    if (archive_provenance.get('status') != 'LOCAL_ORIGINAL_TAR_FULL_SHA_VERIFIED'
            or archive_provenance.get('sha256') != ARCHIVE_SHA
            or archive_provenance.get('bytes') != ARCHIVE_BYTES
            or archive_provenance.get('manifest_sha256') != MANIFEST_SHA):
        raise ValueError('Original full archive provenance required')
    source = Path(original_module.__file__).read_bytes()
    tree = transformed_restore(source)
    def bind(target, stop):
        checked = verify_assets(mount, stop)
        # The original installer only reads its training directory. The mount is read-only.
        (target/'training').symlink_to(checked, target_is_directory=True)
    namespace = dict(vars(original_module))
    namespace.update(_bind_training_mount=bind,
                     _archive_provenance=copy.deepcopy(archive_provenance))
    exec(compile(tree, str(Path(__file__).resolve())+'::original_restore_revision003', 'exec'), namespace)
    return namespace['restore']

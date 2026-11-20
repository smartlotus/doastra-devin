"""New source-bound derivative of frozen A02 input staging;no policy imports."""
import hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath
from native_manifest_resolver import resolve_bundle,ResolutionError

CAP=128*1024**2
HEADS={"features.json"}|{name for seed in (6101,6102) for name in (f"head_{seed}.safetensors",f"head_config_{seed}.json",f"action_stats_{seed}.json")}

def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def exact_file(inputs,name,pin):
    matches=[p for p in Path(inputs).rglob(name) if p.is_file() and digest(p)==pin]
    if len(matches)!=1:raise ValueError('Expected one hash-bound '+name+'; found '+str(len(matches)))
    return matches[0]

def resolve_heads(spec,inputs,evidence):
    bound=spec['input_source_contexts']['heads'];ref=bound['ref'];owner,slug,version=ref.split('/')
    if bound['kind']!='dataset' or version!='1' or ref!='lotus30/doastra-ab-a-fte-heads-20261110-001/1':raise ValueError('Exact original heads dataset context required')
    inputs=Path(inputs).resolve()
    candidates=[inputs/'datasets'/owner/slug,inputs/slug]
    existing=[p for p in candidates if p.is_dir() and not p.is_symlink()]
    if len(existing)!=1:raise ValueError('One explicit dataset mount path required;actual candidates='+repr([str(p) for p in existing]))
    proof=dict(schema='ab-a-next-heads-mount-resolution-v1',frozen_source_ref=ref,provider_input_kind='dataset',
        mount_candidates=[str(p) for p in candidates],existing_mount=str(existing[0]),
        provider_version_binding='Exact dataset version in submitted immutable proposal;mount path itself carries no version',automatic_replay=False)
    try:
        resolved=resolve_bundle(contexts={ref:existing[0]},source_refs=[ref],manifest_name='AB_A_FTE_MANIFEST.json',
            manifest_pin=spec['heads_manifest'],members=spec['head_pins'],preferred_ref=ref)
        proof['resolution']=resolved.evidence
    except ResolutionError as error:
        proof['resolution']=error.evidence
        (Path(evidence)/'HEADS_SOURCE_RESOLUTION.json').write_text(json.dumps(proof,sort_keys=True,separators=(',',':'))+'\n')
        raise
    (Path(evidence)/'HEADS_SOURCE_RESOLUTION.json').write_text(json.dumps(proof,sort_keys=True,separators=(',',':'))+'\n')
    return resolved.manifest


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def check(path, pin):
    if path.stat().st_size != pin["bytes"] or digest(path) != pin["sha256"]:
        raise ValueError(f"Input byte identity differs: {path.name}")

def safe_name(name):
    value = PurePosixPath(name)
    if not name or value.is_absolute() or ".." in value.parts or "\\" in name:
        raise ValueError("Unsafe evidence or input member")
    return value

def stage_encoder(inputs, bound, processors):
    """Hash every archive member; materialize only the accepted encoder."""
    archive = exact_file(inputs, bound["name"], bound["sha256"])
    check(archive, bound)
    rows = bound["files"]
    expected = {row["name"]: row for row in rows}
    if len(rows) != 4 or len(expected) != 4 or "encoder.safetensors" not in expected:
        raise ValueError("Expected the accepted four-member FTE archive")
    with tarfile.open(archive, "r:gz") as stream:
        seen = set()
        for member in stream:
            safe_name(member.name)
            if (not member.isfile() or member.name in seen or member.name not in expected
                    or member.size != expected[member.name]["bytes"] or member.size > CAP):
                raise ValueError("FTE archive inventory differs")
            seen.add(member.name)
            hasher = hashlib.sha256()
            with stream.extractfile(member) as source:
                if member.name == "encoder.safetensors":
                    with (processors / member.name).open("xb") as target:
                        while block := source.read(1024**2):
                            hasher.update(block)
                            target.write(block)
                else:
                    while block := source.read(1024**2):
                        hasher.update(block)
            if hasher.hexdigest() != expected[member.name]["sha256"]:
                raise ValueError("FTE archive member hash differs")
        if seen != set(expected):
            raise ValueError("FTE archive has missing members")

def stage_inputs(spec, inputs, evidence, teacher_manifest):
    processors, heads = evidence / "inputs/processors", evidence / "inputs/heads"
    processors.mkdir(parents=True)
    heads.mkdir()
    teacher_rows = read(teacher_manifest)["files"]
    indexed = {row["path"]: row for row in teacher_rows}
    selected = {name: pin for name, pin in spec["processor_pins"].items() if name != "encoder.safetensors"}
    if len(indexed) != len(teacher_rows) or len(selected) != 5 or not selected.keys() <= indexed.keys():
        raise ValueError("Five frozen processor files are missing or ambiguous")
    for name, row in selected.items():
        if safe_name(name).name != name or row["bytes"] > 4 * 1024**2:
            raise ValueError("Unexpected processor member")
        if any(indexed[name][key] != row[key] for key in ("bytes", "sha256")):
            raise ValueError(f"Teacher manifest processor pin differs: {name}")
        source = teacher_manifest.with_name(name)
        check(source, row)
        shutil.copyfile(source, processors / name)
        check(processors / name, row)
    stage_encoder(inputs, spec["input_archive"], processors)
    check(processors / "encoder.safetensors", spec["processor_pins"]["encoder.safetensors"])
    manifest = resolve_heads(spec, inputs, evidence)
    check(manifest, spec["heads_manifest"])
    head_spec = read(manifest)
    if (set(head_spec["files"]) != HEADS or head_spec["files"] != spec["head_pins"]
            or head_spec["teacher"]["sha256"] != spec["runtime"]["teacher_sha256"]):
        raise ValueError("Head inventory or source teacher differs")
    for name, row in head_spec["files"].items():
        source = manifest.with_name(name)
        check(source, row)
        shutil.copyfile(source, heads / name)
        check(heads / name, row)
    shutil.copyfile(manifest, heads / manifest.name)
    check(heads / manifest.name, spec["heads_manifest"])
    return processors, heads

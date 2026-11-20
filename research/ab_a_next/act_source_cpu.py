"""Read the frozen ACT producer bytes in Kaggle without importing the producer."""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


NATIVE = 'research/act_time_20261021/formal_native.py'


def digest(body):
    return hashlib.sha256(body).hexdigest()


def reset_source(body, owner):
    source = body.decode('utf8')
    classes = [node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == owner]
    cls, = classes
    reset, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'reset']
    return ast.get_source_segment(source, reset)


def inspect_packet(packet, pins):
    expected = pins['packet']
    if packet.stat().st_size != expected['bytes']:
        raise ValueError('ACT source packet size differs')
    with packet.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
            raise ValueError('ACT source packet hash differs')
    with tarfile.open(packet, 'r:') as archive:
        members = {}
        for member in archive:
            path = PurePosixPath(member.name)
            if (not member.isfile() or path.is_absolute() or '..' in path.parts
                    or path.as_posix() != member.name or member.name in members):
                raise ValueError('Unexpected ACT source packet member')
            members[member.name] = member
            if len(members) > 20000:
                raise ValueError('ACT source packet member bound exceeded')

        selected = []

        def load(name, expected_sha=None, expected_bytes=None):
            member = members[name]
            if not 0 < member.size <= 256 * 1024:
                raise ValueError('ACT source witness exceeds bound')
            with archive.extractfile(member) as stream:
                body = stream.read()
            sha = digest(body)
            if (len(body) != member.size or (expected_sha and sha != expected_sha)
                    or (expected_bytes is not None and len(body) != expected_bytes)):
                raise ValueError('ACT source witness differs from pinned bytes')
            selected.append(dict(name=name, bytes=len(body), sha256=sha))
            return body

        config = json.loads(load('CONFIG.json'))
        manifest_pin = config['native_manifest']
        manifest = json.loads(load(manifest_pin['path'], manifest_pin['sha256'], manifest_pin['bytes']))
        directory = PurePosixPath(manifest_pin['path']).parent
        environment = load(str(directory / manifest['entry']), manifest['files'][manifest['entry']])
        scene = str(directory / manifest['scene'])
        load(scene, manifest['files'][manifest['scene']])
        native = load(NATIVE, config['source_sha256'][NATIVE])
        if manifest['mujoco_version'] != '3.3.7' or digest(environment) != pins['world_a_sha256']:
            raise ValueError('ACT WorldA runtime differs')
        wrapper_reset = reset_source(native, 'Native')
        world_reset = reset_source(environment, 'World')
        if ('self.world.reset(root,[.03,0.]' not in wrapper_reset
                or 'np.random.default_rng(seed)' not in world_reset):
            raise ValueError('ACT registered seed / target caller differs')
    return dict(status='ACT046_EXACT_RESET_SOURCE_VERIFIED', run_id=pins['run_id'], packet=expected,
                selected_members=selected, packet_members=len(members), wrapper_reset=wrapper_reset,
                world_reset=world_reset, mujoco_version=manifest['mujoco_version'],
                scene_sha256=manifest['files'][manifest['scene']], retained_ACT_family_count=48,
                unknown_units=pins['unknown_units'], physical_exclusion_catalog_updated=False,
                native_calls=0, model_loads=0, policy_queries=0, optimizer_updates=0, new_Y_labels=0,
                automatic_replay=False)

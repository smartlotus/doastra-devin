"""Reconstitute the exact input015 transport from retained frozen members."""
import json
import tarfile
import time

from common import BASE029, OUTPUTS, RECOVERY, lock, proof, put, read


def restore():
    readback = RECOVERY.parent / 'recovery015/formal_dispatch015/READBACK.json'
    accepted = read(readback)
    ref = 'lotus30/doastra-act-cli-formal-20261101-input015'
    assert accepted['ref'] == ref
    assert accepted['status'] == 'PRIVATE_VERSION1_INPUT_FULL_BYTES_READBACK_VERIFIED'
    base = RECOVERY.parent / 'formal_frontier002/prepared_formal015'
    root = (OUTPUTS / 'act015_transport').resolve()
    assert root.parent == OUTPUTS.resolve()
    root.mkdir(exist_ok=True)
    assert (base / 'flat_input').resolve() == root, 'Frozen fixture junction differs'
    expected = accepted['files']
    assert set(expected) == {'PACKET.json', 'ACT_FRONTIER_PACKET.tar.bin'}
    transport = BASE029 / 'input/TRANSPORT.json'
    manifest = read(transport)['base_manifest']
    assert manifest['packet'] == expected['ACT_FRONTIER_PACKET.tar.bin']
    with lock(root / '.input015_restoration.lock'):
        receipt = root / 'RESTORED_INPUT.json'
        if receipt.exists():
            assert read(receipt)['readback'] == proof(readback)
            assert all(proof(root / name) == value for name, value in expected.items())
            return
        frozen_members = (base / 'input').resolve()
        for name, value in manifest['files'].items():
            member = frozen_members / name
            assert member.resolve().is_relative_to(frozen_members)
            assert proof(member) == value, name
        staging = root / f'reconstruction_{time.time_ns()}'
        staging.mkdir()
        packet = staging / 'ACT_FRONTIER_PACKET.tar.bin'
        # Use the original build015 tar order and member metadata.
        with tarfile.open(packet, 'x') as archive:
            for name in sorted(manifest['files']):
                archive.add(frozen_members / name, arcname=name, recursive=False)
        with (staging / 'PACKET.json').open('x', encoding='utf8', newline='\r\n') as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write('\n')
        for name, value in expected.items():
            assert proof(staging / name) == value, f'Reconstructed input015 file differs: {name}'
            assert not (root / name).exists() or proof(root / name) == value, name
        for name in expected:
            if not (root / name).exists():
                (staging / name).rename(root / name)
        put(receipt, dict(status='IMMUTABLE_INPUT015_EXACT_BYTES_RECONSTITUTED', ref=ref + '/1',
                          readback=proof(readback), transport=proof(transport),
                          files=expected, provider_mutations=0, scientific_calls=0))


if __name__ == '__main__':
    restore()
    print('Input015 v1 exact file hashes verified', flush=True)

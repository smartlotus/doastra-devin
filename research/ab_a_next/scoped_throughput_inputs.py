"""Resolve the native manifest beside its byte-pinned dataset packet."""

from qualification_process import require, sha


def setup_with_packet_manifest(runtime, spec, scratch):
    """Use the packet's own manifest when a notebook mount contains a copy."""
    exact = runtime.exact_file

    def joined(root, name, digest):
        if name != 'NATIVE_MANIFEST.json':
            return exact(root, name, digest)
        pin = spec['native_packet']
        require(digest == pin['manifest_sha256'], 'Native packet manifest pin differs')
        packet = exact(root, 'NATIVE_PACKET.tar.bin', pin['sha256'])
        manifest = packet.with_name(name)
        require(manifest.is_file() and sha(manifest) == digest, 'Dataset packet manifest missing or changed')
        return manifest

    runtime.exact_file = joined
    try:
        return runtime.setup(spec, scratch)
    finally:
        runtime.exact_file = exact

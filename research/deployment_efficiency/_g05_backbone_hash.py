"""Read-only: hash the verified ResNet18 cache to pin it in a protocol."""
import hashlib
import pathlib

path = pathlib.Path(r'C:\Users\28389\Desktop\doastraforgpt\.runtime\cache\torch\hub'
                    r'\checkpoints\resnet18-f37072fd.pth')
digest = hashlib.sha256()
with open(path, 'rb') as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b''):
        digest.update(chunk)
print('path', path)
print('bytes', path.stat().st_size)
print('sha256', digest.hexdigest())

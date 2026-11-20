"""Child-only tiny HIP BF16 qualification. Never constructs a Pi0 model."""
import json
from pathlib import Path
import platform
import sys


def require_hip(system, hip, available, count):
    if system != 'Linux' or not hip or not available or count < 1:
        raise RuntimeError('Linux HIP GPU required; no CPU/CUDA fallback')


def main():
    if platform.system() != 'Linux':
        raise RuntimeError('Linux only; torch was not imported')
    import torch
    require_hip(platform.system(), torch.version.hip, torch.cuda.is_available(), torch.cuda.device_count())
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native BF16 not available')
    props = torch.cuda.get_device_properties(0)
    evidence = dict(kind='SMALL_TENSOR_NOT_PI0', torch=torch.__version__, hip=torch.version.hip,
        cuda_build=torch.version.cuda, devices=torch.cuda.device_count(), name=props.name,
        architecture=getattr(props, 'gcnArchName', None), properties=str(props),
        memory_bytes=props.total_memory)
    if not evidence['architecture']:
        raise RuntimeError('GPU gfx architecture unavailable')
    torch.manual_seed(7101)
    x = torch.randn((32, 32), device='cuda', dtype=torch.bfloat16, requires_grad=True)
    loss = (x @ x).float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss) or x.grad is None or not torch.isfinite(x.grad).all() or not torch.count_nonzero(x.grad):
        raise RuntimeError('Nonfinite or empty BF16 backward')
    payload = {'input': x.detach().cpu(), 'gradient': x.grad.cpu()}
    path = Path('small_tensor.pt')
    with path.open('xb') as f:
        torch.save(payload, f)
    restored = torch.load(path, map_location='cpu', weights_only=True)
    if any(not torch.equal(v, restored[k]) for k, v in payload.items()):
        raise RuntimeError('Save/reload mismatch')
    evidence.update(loss=loss.item(), bf16_backward=True, exact_cpu_reload=True,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(), pi0_calls=0)
    with Path('tensor_result.json').open('x') as f:
        json.dump(evidence, f, indent=2)
    print(json.dumps(evidence))


if __name__ == '__main__':
    main()

"""CUDA-only synthetic mathematical checks; no scientific training or rollout."""
import math
from pathlib import Path
from research.skill_recovery import common
from research.action_effect.model import require_gpu, assert_cuda
from . import model


def main():
    import torch
    run = common.ROOT / '.runtime/chunk_mixture_math_20261013'
    with common.worker_session(run, stage='chunk mixture mathematics', device='cuda'):
        gpu = require_gpu()
        torch.manual_seed(6101)
        net = model.build().to('cuda:0')
        x = torch.randn(8, 266, device='cuda:0')
        target = torch.randn(8, 6, 2, device='cuda:0')
        assert_cuda(net, x, target)
        parameters = net(x)
        value = model.loss(parameters, target)
        value.backward()
        assert torch.isfinite(value) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        logits = torch.tensor([[0., 0.]], device='cuda:0', dtype=torch.float64)
        means = torch.stack([torch.full((6, 2), -1., device='cuda:0', dtype=torch.float64),
                             torch.full((6, 2), 1., device='cuda:0', dtype=torch.float64)])[None]
        scales = torch.full_like(means, .1)
        p = logits, means, scales
        assert torch.equal(model.choose(p, 'mean'), torch.zeros_like(means[:, 0]))
        assert torch.equal(model.choose(p, 'component'), means[:, 0])
        # Each coordinate at a component center gives the same Gaussian peak;
        # mixture membership costs log(2) once per chunk, not once per lane.
        expected = math.log(.1 * math.sqrt(2 * math.pi)) + math.log(2) / 12
        assert abs(float(model.loss(p, means[:, 0])) - expected) < 1e-12
        logits2 = torch.tensor([[-1000., 1000.]], device='cuda:0', dtype=torch.float64)
        assert torch.equal(model.choose((logits2, means, scales), 'component'), means[:, 1])
        assert torch.isfinite(model.loss((logits2, means, scales), means[:, 0]))
        mixed = means[:, 0].clone(); mixed[:, 3:] = 1.
        assert model.loss(p, mixed) > model.loss(p, means[:, 0]) + 40
        try:
            model.choose(p, 'mode')
        except ValueError:
            pass
        else:
            raise AssertionError('misleading mode rule accepted')
        result = {'status': 'PASS', 'gpu': gpu, 'scientific_updates': 0, 'rollouts': 0,
                  'checks': ['finite CUDA forward/backward', 'analytic whole-chunk likelihood',
                             'first-component tie', 'mean versus component', 'extreme-logit stability',
                             'mixed-lane penalty', 'unknown selection rejected'],
                  'sources': {str(Path(__file__).relative_to(common.ROOT)): common.sha256_file(__file__),
                              str(Path(model.__file__).relative_to(common.ROOT)): common.sha256_file(model.__file__)},
                  'scope': 'synthetic mathematics only; no serving, training resume or scientific evidence'}
        common.write_json(common.ROOT / 'reports/chunk_mixture_20261013/MATH_CHECK.json', result)
        print(result)


if __name__ == '__main__':
    main()

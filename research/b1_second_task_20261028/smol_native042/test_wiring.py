"""SYNTHETIC interface tests. No native config/model/processor is instantiated."""
from types import SimpleNamespace as NS
import unittest
import torch
from research.b1_second_task_20261028.smol_native042.wiring import forward_task_loss


class SyntheticPolicy:
    """Deliberate test double, NEVER native qualification evidence."""
    def __init__(self, losses):
        self.config = NS(type='smolvla', chunk_size=16, n_action_steps=4, n_obs_steps=1,
                         max_state_dim=32, max_action_dim=32, adapt_to_pi_aloha=False,
                         use_delta_joint_actions_aloha=False,
                         input_features={'observation.state': NS(shape=(11,))},
                         output_features={'action': NS(shape=(4,))},
                         normalization_mapping=dict.fromkeys(('VISUAL','STATE','ACTION'), 'IDENTITY'))
        self.losses, self.calls = losses, []
        self.model = NS(forward=self.flow)

    def prepare_images(self, batch):
        self.calls.append('images'); return ['synthetic-image'], ['synthetic-mask']

    def prepare_state(self, batch):
        self.calls.append('state'); return torch.nn.functional.pad(batch['observation.state'], (0,21))

    def prepare_action(self, batch):
        self.calls.append('action'); return torch.nn.functional.pad(batch['action'], (0,28))

    def flow(self, images, masks, tokens, language_mask, state, action, noise, time):
        self.calls.append('model.forward')
        assert state.shape == (2,32) and action.shape == (2,16,32)
        assert tokens.shape == language_mask.shape == (2,3)
        assert noise is self.noise and time is self.time
        return self.losses


def fixture():
    errors = torch.arange(2*16*32, dtype=torch.float32).reshape(2,16,32).requires_grad_()
    policy = SyntheticPolicy(errors)
    policy.noise, policy.time = torch.zeros_like(errors), torch.tensor([.2,.7])
    pad = torch.ones(2,16,dtype=torch.bool); pad[0,:3] = False; pad[1,:5] = False
    batch = {'observation.state':torch.zeros(2,11), 'action':torch.zeros(2,16,4),
             'action_is_pad':pad, 'observation.language.tokens':torch.ones(2,3,dtype=torch.long),
             'observation.language.attention_mask':torch.ones(2,3,dtype=torch.bool)}
    return policy, batch, errors


class WiringTests(unittest.TestCase):
    def test_synthetic_call_route_and_valid_gradient(self):
        p,b,e=fixture()
        result=forward_task_loss(p,b,noise=p.noise,time=p.time)
        valid=(~b['action_is_pad'])[...,None].expand(2,16,4)
        wanted=torch.stack([e[i,:,:4][valid[i]].mean() for i in range(2)])
        self.assertTrue(torch.equal(result,wanted))
        result.mean().backward()
        expected=torch.zeros_like(e)
        expected[0,:,:4]=valid[0].float()/24
        expected[1,:,:4]=valid[1].float()/40
        self.assertTrue(torch.equal(e.grad,expected))
        self.assertEqual(p.calls,['images','state','action','model.forward'])

    def test_synthetic_reject_reduced_and_missing_masks(self):
        p,b,e=fixture(); p.losses=e.mean((1,2))
        with self.assertRaises(ValueError):forward_task_loss(p,b,noise=p.noise,time=p.time)
        del b['action_is_pad']
        with self.assertRaises(KeyError):forward_task_loss(p,b)

    def test_synthetic_reject_wrong_recipe_before_call(self):
        p,b,e=fixture(); p.config.adapt_to_pi_aloha=True
        with self.assertRaises(ValueError):forward_task_loss(p,b)
        self.assertEqual(p.calls,[])
        p.config.adapt_to_pi_aloha=False; p.config.normalization_mapping['ACTION']='MEAN_STD'
        with self.assertRaises(ValueError):forward_task_loss(p,b)
        self.assertEqual(p.calls,[])


if __name__ == '__main__':
    unittest.main(verbosity=2)

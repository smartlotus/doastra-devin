"""One rank4 weight increment at the original SpatialSoftmax projection."""
from copy import deepcopy
import math


def build(source_spatial,adapt,head_seed=6101):
    import torch
    from research import relative_geometry_20261017 as g
    class Increment(torch.nn.Module):
        def __init__(self,base):
            super().__init__();self.base=deepcopy(base).requires_grad_(False)
            if self.base.weight.shape!=(32,512,1,1) or self.base.bias.shape!=(32,):
                raise ValueError('Exact source projection required')
            self.A=torch.nn.Parameter(torch.empty(4,512),requires_grad=adapt)
            self.B=torch.nn.Parameter(torch.zeros(32,4),requires_grad=adapt)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(840101);torch.nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
        def weight(self):return self.base.weight+(self.B@self.A).reshape(32,512,1,1)
        def forward(self,x):
            return torch.nn.functional.conv2d(x,self.weight(),self.base.bias,
                self.base.stride,self.base.padding,self.base.dilation,self.base.groups)
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.spatial=deepcopy(source_spatial).cpu().float().requires_grad_(False)
            self.spatial.nets=Increment(self.spatial.nets)
            self.head=g.build('control',head_seed)
        def forward(self,maps,states):
            if maps.ndim!=5 or maps.shape[1:]!=(4,512,7,7) or states.shape!=(len(maps),2,5):
                raise ValueError('Original two-frame/four-image representation required')
            coordinates=self.spatial(maps.reshape(-1,512,7,7)).reshape(len(maps),4,32,2)
            return self.head(g.features(coordinates,states,'control'))
        def merged(self):
            spatial=deepcopy(source_spatial).to(self.spatial.nets.base.weight.device).float().eval()
            with torch.no_grad():
                spatial.nets.weight.copy_(self.spatial.nets.weight());spatial.nets.bias.copy_(self.spatial.nets.base.bias)
                spatial.pos_grid.copy_(self.spatial.pos_grid)
            return merged_policy(spatial,deepcopy(self.head))
    policy=Policy()
    expected=140428 if adapt else 138252
    if sum(p.numel() for p in policy.parameters() if p.requires_grad)!=expected:raise ValueError('Trainable parameter count differs')
    return policy


def merged_policy(spatial,head):
    import torch
    from research import relative_geometry_20261017 as g
    class Merged(torch.nn.Module):
        def __init__(self):super().__init__();self.spatial=spatial;self.head=head
        def forward(self,maps,states):
            coordinates=self.spatial(maps.reshape(-1,512,7,7)).reshape(len(maps),4,32,2)
            return self.head(g.features(coordinates,states,'control'))
    return Merged().eval()

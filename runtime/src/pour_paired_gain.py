"""Learn cup gain from simultaneous front and rear cup crops, with a frozen visual encoder."""
import torch
from torch import nn
from torch.nn import functional as F


def view_features(frozen, initial, current):
    a=initial.float().permute(0,3,1,2)/255.
    b=current.float().permute(0,3,1,2)/255.
    hidden=frozen.net[:-1](torch.cat((a,b-a),dim=1))
    def redness(rgb):
        return (rgb[:,0:1]-.5*(rgb[:,1:2]+rgb[:,2:3])).clamp(0,1)
    # Preserve where the visible red surface moves within the rim-normalized image.
    red=F.adaptive_avg_pool2d(redness(b)-redness(a),(4,4)).flatten(1)
    return torch.cat((hidden,red),dim=1)


class PairedGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(160,48),nn.LayerNorm(48),nn.SiLU(),
                               nn.Dropout(.10),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))

    def forward(self,a,b):
        return self.net(torch.cat((a,b),dim=1))

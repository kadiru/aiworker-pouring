"""Independent whole-bottle verification in a camera-calibrated RGB crop."""
import numpy as np
from PIL import Image
import torch
from torch import nn
from pour_guard_vision import bottle_base_from_neck, project


def canonical_bottle_crop(image, neck, cal, lip, radius):
    base = bottle_base_from_neck(neck, cal, lip)
    bottom = project(base,cal)
    right = np.asarray(cal["T"])[:3,0]
    width = 2*abs(project(base+right*radius,cal)[0]-bottom[0])
    height = bottom[1]-neck[1]
    if height<10 or width<5:
        return np.zeros((48,32,3),dtype=np.uint8)
    sx,sy=width/20,height/38
    shear=(bottom[0]-neck[0])/38
    transform=(sx,shear,neck[0]-16*sx-4*shear,0.,sy,neck[1]-4*sy)
    crop=Image.fromarray(image).transform((32,48),Image.Transform.AFFINE,transform,Image.Resampling.BILINEAR)
    return np.asarray(crop).copy()


class BottlePresence(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                               nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                               nn.Conv2d(24,24,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,3)),
                               nn.Flatten(),nn.Linear(24*12,1))

    def forward(self,images):
        return self.net(images.permute(0,3,1,2).float()/255.)[:,0]


_CACHE={}
@torch.inference_mode()
def supported(image,uv,saved,device):
    artifact=saved["whole_bottle_startup"]
    key=(artifact["identity"],str(device))
    if key not in _CACHE:
        model=BottlePresence().to(device).eval()
        model.load_state_dict(artifact["presence_weights"])
        _CACHE[key]=model
    crop=canonical_bottle_crop(image,uv,saved["calibration"],artifact["lip"],artifact["radius"])
    score=_CACHE[key](torch.as_tensor(crop,device=device)[None]).sigmoid()
    return float(score)>=artifact["presence_floor"]

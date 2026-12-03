"""Warm-start transport on all 30 CAD profiles before native demonstration fitting."""
import math
import numpy as np
import torch
from torch.nn import functional as F

from fit_curved_transport import DEST, TransportPolicy, examples, perturbed_states, read, sha, stack, write


def flow_angle(bottle, volume_ml):
    profile = np.asarray(bottle["profile"])
    z = np.linspace(profile[0,0],profile[-1,0],512)
    radius = np.interp(z,profile[:,0],profile[:,1])
    lo, hi = 0.,180.
    # For a tilted axisymmetric vessel the first quasi-static drop leaves
    # when the horizontal free surface intersects the lowest point of its lip.
    for _ in range(24):
        theta = (lo+hi)/2
        x = ((z[-1]-z)/math.tan(math.radians(theta))-radius[-1])/radius
        u = np.clip(x,-1.,1.)
        area = radius**2*(np.arcsin(u)+math.pi/2+u*np.sqrt(1-u*u))
        capacity = .5*np.sum((area[1:]+area[:-1])*np.diff(z))*1e6
        if capacity > volume_ml:
            lo = theta
        else:
            hi = theta
    return (lo+hi)/2


def main():
    torch.manual_seed(63207)
    rng=np.random.default_rng(63207)
    shapes=read(DEST/"catalog.json")["shapes"]
    names=[s["spec"]["bottle_shape"] for s in read(DEST/"placements.json") if s["split"]=="train"]
    assert len(names)==len(set(names))==30 and "hourglass" not in names
    train=[]; validation=[]; angles={}
    for name in names:
        item=shapes[name]
        bottle=dict(item["geometry"],grasp_height_m=item["grasp_mm"]/1000)
        angles[name]={}
        for ml in (45,65,80):
            onset=flow_angle(bottle,ml)
            angles[name][ml]=onset
            rates=dict(mm=2.6,deg=1.3,onset=onset)
            train.append(examples(bottle,perturbed_states(rng,192),rates))
            validation.append(examples(bottle,perturbed_states(rng,64),rates))
        assert angles[name][80]<angles[name][65]<angles[name][45]
    x,y,stage=stack(train); xv,yv,sv=stack(validation)
    model=TransportPolicy(True,x.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    for _ in range(25):
        for i in torch.randperm(len(x),device="cuda").split(192):
            pred,logits=model(x[i],stage[i])
            loss=F.mse_loss(pred,y[i])+.2*F.cross_entropy(logits,stage[i])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        pred,route=model.eval()(xv)
        mae=(pred-yv).abs().mean(0).cpu().tolist()
        accuracy=float((route.argmax(1)==sv).float().mean())
    path=DEST/"geometry-motion.pt"
    with path.open("xb") as f:
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},f)
    report=dict(scope="Quasi-static geometric warm-start, sampled control targets",
                device=torch.cuda.get_device_name(),shapes=len(names),initial_ml=[45,65,80],
                epochs=25,training_states=len(x),validation_states=len(xv),onsets_deg=angles,
                lateral_mae_mm=4*mae[0],angle_mae_deg=2*mae[1],routing_accuracy=accuracy,
                checkpoint_sha256=sha(path))
    write(DEST/"geometry-fit.json",report)
    print(f"Trained geometry warm-start on {len(names)} profiles and {len(x)} states",flush=True)


if __name__=="__main__":
    main()

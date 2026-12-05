"""Fit a supervised two-view head on separate native training/validation episodes."""
import copy
import sys
import numpy as np
import torch
from torch.nn import functional as F
from shape_dagger_study import STUDY,HOST,read,sha,write
from viewpair_study import DEST,WEIGHTS
sys.path[:0]=[str(STUDY/"viewpair-live-src"),"/workspace/pydeps51"]
import h5py
from pour_dagger_grasp import NeckMap,task_image,peak
from pour_guard_vision import plane_point
from pour_paired_gain import PairedGain,view_features
from pour_transport import GainModel,calibration,level_image
from summarize_dagger_study import run_receipt


def load_teacher(label,weights,landmark):
    record=run_receipt(label)
    folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json")]
    spec,=read(STUDY/(label+".json"))["cases"]
    actual=read(folder/"parameters.json")
    assert all(actual[k]==v for k,v in spec.items())
    assert read(folder/"metrics.json")["policy"]["teacher_fallback"]
    table=weights["dagger_grasp"]["table_z"]; cup=spec["declared_cup_geometry"]
    path=folder/"episode.hdf5"
    with h5py.File(path) as h:
        assert h.attrs["status"]=="complete"
        d=h["data/demo_0"];obs=d["obs"];t=d["time"][:]
        im=task_image(obs["task_image"][0])
        uv,_=peak(landmark(torch.as_tensor(im,device=next(landmark.parameters()).device)[None]))
        cal=calibration(obs["task_world_T_camera"][0],384,spec["task_camera_focal_m"],cup,table)
        xy=plane_point(uv[0].cpu().numpy(),table+cup["rim_z_m"],cal)[:2]
        a=[]
        for camera in ("cup_detail","opposite_detail"):
            assert max(abs(t-obs[camera+"_time"][:]))<.0001
            cal=calibration(obs[camera+"_world_T_camera"][0],spec["cup_detail_resolution"],spec["cup_detail_focal_m"],cup,table)
            crops=np.stack([level_image(v,xy,cal) for v in obs[camera+"_image"]])
            a.append(np.concatenate((crops[:1],crops)))
        ml=d["ground_truth/cup_ml"][:];y=np.r_[0.,ml[:-1]-ml[0]]
    return a,y,dict(label=label,source="teacher",sha256=sha(path),peak_ml=float(y.max()),states=len(y),receipt=record)


def features(x,enc):
    flat=[]
    for v in x:
        init=torch.from_numpy(v[0].copy()).cuda()[None]
        flat.append(torch.cat([view_features(enc,init.expand(len(z),-1,-1,-1),z.cuda()) for z in torch.from_numpy(v[1:]).split(64)]))
    return flat


def main():
    assert read(DEST/"comparison.json")["gate"]["helped"]
    torch.manual_seed(22817)
    parent=STUDY/"curves-v1/transport.pt";assert sha(parent)==WEIGHTS
    weights=torch.load(parent,map_location="cpu",weights_only=False)
    encoder=GainModel().cuda().eval();encoder.load_state_dict(weights["transport"]["level"])
    lm=NeckMap().cuda().eval();lm.load_state_dict(weights["transport"]["rim"])
    train=[];valid=[]; sources=[]
    with torch.no_grad():
        for label in ("viewpair-frozen-02","viewpair-frozen-06",*[f"viewpair-demo-{i}" for i in range(4)]):
            if label.startswith("viewpair-frozen"):
                with np.load(DEST/(label+"-crops.npz")) as z:
                    imgs=[z[k] for k in ("cup_detail","opposite_detail")];y=z["truth"]
                meta=dict(label=label,source="frozen actor",sha256=read(DEST/(label+"-score.json"))["recording_sha256"],peak_ml=float(y.max()),states=len(y))
            else:
                imgs,y,meta=load_teacher(label,weights,lm)
            isval=label in ("viewpair-demo-2","viewpair-demo-3")
            (valid if isval else train).append((*features(imgs,encoder),torch.as_tensor(y.copy(),device="cuda").float()))
            sources.append(dict(meta,split="validation" if isval else "train"))
    a,b,y=[torch.cat(v) for v in zip(*train)]
    bins=torch.bucketize(y,y.new_tensor([.025,1.,2.,3.5,6.,10.,20.]))
    sample=1/torch.bincount(bins,minlength=8).clamp_min(1)[bins].float()
    model=PairedGain().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
    best=None
    for epoch in range(80):
        model.train()
        for ids in torch.multinomial(sample,len(y),replacement=True).split(96):
            p=model(a[ids],b[ids]);v=y[ids]
            loss=F.smooth_l1_loss(p[:,0]*6,v.clamp(0,30))+.9*F.binary_cross_entropy_with_logits(p[:,1],(v>=2.5).float())
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        rows=[]
        model.eval()
        with torch.no_grad():
            for av,bv,yv in valid:
                p=model(av,bv);ev=p[:,0]*6
                wet=(yv>.003)&(yv<=8)
                call=(ev>=3.5)&(p[:,1].sigmoid()>=.65)
                rows.append(dict(wet_mae_ml=float((ev[wet]-yv[wet]).abs().mean()) if wet.any() else None,
                    early_fraction=float(call[yv<2].float().mean()),miss_fraction=float((~call[yv>=4]).float().mean()) if (yv>=4).any() else None))
        vals=[r["wet_mae_ml"] for r in rows if r["wet_mae_ml"] is not None]
        score=(np.mean(vals) if vals else 10.)+np.mean([5*r["early_fraction"]+2*(r["miss_fraction"] or 0.) for r in rows])
        if best is None or score<best:
            best=float(score);state=copy.deepcopy(model.state_dict());chosen=dict(epoch=epoch+1,episodes=rows)
    weights["transport"]["paired_level"]={k:v.cpu() for k,v in state.items()}
    out=DEST/"paired.pt"
    with out.open("xb") as f:torch.save(weights,f)
    write(DEST/"paired-fit.json",dict(sha256=sha(out),parent_sha256=WEIGHTS,epochs=80,
        input="frozen image embeddings and 4x4 spatial red-channel changes for both crops",
        train_states=len(y),validation_states=sum(len(v[2]) for v in valid),sources=sources,validation=chosen,device=torch.cuda.get_device_name()))
    print("Fitted two-view gain and confirmation",len(y),chosen,flush=True)


if __name__=="__main__":main()

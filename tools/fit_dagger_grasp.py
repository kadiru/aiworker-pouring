"""Aggregate teacher grasp corrections at recorded learner states and fit the vision servo."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"shape-flow-v1"
DEST=STUDY/"dagger-v1"
sys.path[:0]=[str(STUDY/"dagger-src"),"/workspace/pydeps51"]
import h5py
from pour_dagger_grasp import NeckMap,task_image,peak
from pour_shape_policy import MOUNT_INV

SEED=93167


def read(path):
    return json.loads(path.read_text())


def collect(folder,learner):
    spec=read(folder/"parameters.json")
    assert spec.get("bottle_shape","straight") in ("straight","round_shoulder")
    lip=spec["declared_bottle_geometry"]["lip_height_m"]
    grip=spec["declared_bottle_geometry"]["grasp_height_m"]
    with h5py.File(folder/"episode.hdf5","r") as file:
        d=file["data/demo_0"];obs=d["obs"]
        poses=d["ground_truth/bottle_pose"][:]
        ts=d["action_time"][:];times=d["next_time"][:]
        # Truth at next_time[i-1] belongs to obs[i].
        assert np.allclose(ts[1:],times[:-1],atol=1e-4)
        epoch=ts-ts[0]
        limit=14 if learner else 5.4
        frames=np.flatnonzero((epoch<limit)&(np.arange(len(ts))>0))[::(8 if learner else 4)]
        rows=[]
        for i in frames:
            xyz=poses[i-1,:3];x,y,z,w=poses[i-1,3:]
            up=np.array([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)])
            if up[2]<.995 or xyz[2]<1.035 or xyz[2]>1.101:continue
            transform=obs["task_world_T_camera"][i]
            wrist=obs["wrist_world_T_camera"][i]@MOUNT_INV
            tcp=wrist[:3,3]-.202*wrist[:3,2]
            correction=xyz+up*grip-tcp
            mouth=tcp+correction+up*(lip-grip)
            local=transform[:3,:3].T@(mouth-transform[:3,3])
            focal=384*spec["task_camera_focal_m"]/.020955
            uv=192+focal*local[:2]*[1,-1]/-local[2]
            if np.any(uv<6) or np.any(uv>377):continue
            rows.append((task_image(obs["task_image"][i]),uv.astype("f"),mouth.astype("f"),
                         tcp.astype("f"),correction.astype("f"),((lip-grip)*up).astype("f"),float(xyz[2]),i))
    if not rows:raise ValueError("No usable observations: "+str(folder))
    return rows,transform,focal


def build(paths,failures):
    rows=[];meta=[];weights=[]
    for folder in paths:
        learner=folder in failures
        batch,T,f=collect(folder,learner)
        spec=read(folder/"parameters.json")
        rows.extend(batch)
        weights.extend([3. if spec.get("bottle_shape")=="round_shoulder" else 1.]*len(batch))
        meta.append(dict(name=spec["name"],learner=learner,rows=len(batch),shape=spec.get("bottle_shape","straight")))
    images,uv,mouth,tcp,correction,offset,z,indices=map(np.stack,zip(*rows))
    tensors=[torch.as_tensor(arr,device="cuda") for arr in (images,uv,mouth,tcp,correction,offset)]
    return tensors,torch.tensor(weights,device="cuda"),meta,torch.tensor(T,dtype=torch.float32,device="cuda"),f


def metrics(net,data,T,f):
    x,uv,mouth,tcp,label,offset=data
    est=[];confidence=[]
    with torch.no_grad():
        for batch in x.split(32):
            pos,conf=peak(net(batch));est.append(pos);confidence.append(conf)
    est=torch.cat(est)
    predicted=correction_at(est,mouth[:,2],T,f,tcp,offset)
    err=(predicted-label).norm(dim=1)*1000
    return dict(rows=len(x),correction_median_mm=err.median().item(),correction_p90_mm=err.quantile(.9).item(),
                within_5mm=(err<5.).float().mean().item(),mean_confidence=torch.cat(confidence).mean().item())


def correction_at(uv,z,T,f,tcp,offset):
    u,v=(uv-192).unbind(1)
    ray=torch.stack((u/f,-v/f,-torch.ones_like(u)),1)@T[:3,:3].T
    world=T[:3,3]+ray*((z-T[2,3])/ray[:,2])[:,None]
    return world-offset-tcp


def main():
    torch.manual_seed(SEED);torch.set_num_threads(4)
    manifest=read(STUDY/"fit-v1/episodes.json")
    failures=[]
    for p in sorted(Path("/workspace/outputs/shape-flow-v1").glob("shape-pair-*/*/*/parameters.json")):
        spec=read(p)
        if spec.get("bottle_shape") in ("straight","round_shoulder"):
            assert not read(p.parent/"metrics.json")["grasp_verified"]
            failures.append(p.parent)
    assert len(failures)==16
    train=[Path(p) for p in manifest["train"]]+failures
    valid=[Path(p) for p in manifest["validation"]]
    data,weights,metadata,T,f=build(train,set(failures))
    val,_,validation,Tv,fv=build(valid,set())
    assert torch.allclose(T,Tv) and abs(f-fv)<1e-5
    x,uv,mouth,tcp,labels,offset=data
    grid=torch.arange(96,device="cuda")
    yy,xx=torch.meshgrid(grid,grid,indexing="ij")
    net=NeckMap().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    best=float("inf")
    for epoch in range(30):
        net.train()
        for ids in torch.multinomial(weights,len(x),replacement=True).split(24):
            shift=torch.randint(-4,5,(2,),device="cpu").tolist()
            img=torch.roll(x[ids],shift,dims=(1,2))
            translation=uv.new_tensor(shift[::-1])*2
            anchor=(uv[ids]+translation)/4.
            d2=(xx-anchor[:,0,None,None]).square()+(yy-anchor[:,1,None,None]).square()
            target=(-d2/(2*1.15**2)).flatten(1).softmax(1)
            logits=net(img)
            order=logits.masked_fill(d2>16,-torch.inf).flatten(1).softmax(1).reshape_as(logits)
            pos=torch.stack(((order*xx).sum((1,2)),(order*yy).sum((1,2))),1)*4-translation
            corrected=correction_at(pos,mouth[ids,2],T,f,tcp[ids],offset[ids])
            loss=-(target*logits.flatten(1).log_softmax(1)).sum(1).mean()+.1*F.smooth_l1_loss(corrected*1000,labels[ids]*1000)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        net.eval()
        stats=metrics(net,val,T,f)
        if stats["correction_p90_mm"]<best:
            best=stats["correction_p90_mm"]
            chosen=copy.deepcopy(net.state_dict());selected=dict(epoch=epoch+1,**stats)
        if epoch%5==4:print("epoch",epoch+1,stats,flush=True)
    net.load_state_dict(chosen)
    files={}
    for arch in ("flat","routed"):
        parent=STUDY/"fit-v1"/(arch+".pt")
        model=torch.load(parent,map_location="cpu",weights_only=False)
        model.update(dagger_grasp=dict(net={k:v.cpu() for k,v in chosen.items()},table_z=1.04),
            parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),model_version="shape_dagger_"+arch,
            inputs=model["inputs"]+", learned RGB grasp correction and observed lift gate")
        dest=DEST/(arch+".pt");torch.save(model,dest)
        files[arch]=hashlib.sha256(dest.read_bytes()).hexdigest()
    summary=dict(gpu=torch.cuda.get_device_name(),updates=30,seed=SEED,selection=selected,files=files,
        original_episodes=len(manifest["train"]),learner_episodes=len(failures),validation_episodes=len(valid),
        train_rows=len(x),learner_rows=sum(r["rows"] for r in metadata if r["learner"]),
        training=metadata,validation=validation,method="one DAgger aggregation of Cartesian grasp corrections on learner and demonstration states; frozen downstream heads")
    (DEST/"fit.json").write_text(json.dumps(summary,indent=2))
    print("selected",selected,flush=True)


if __name__=="__main__":main()

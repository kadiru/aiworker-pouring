"""Fit equally supervised monolithic and routed visuomotor policies on the RTX 4070."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"shape-flow-v1"
POLICY_SRC=STUDY/"student-src"
sys.path[:0]=[str(POLICY_SRC),"/workspace/pydeps51"]
import h5py
from pour_shape_policy import frame, Policy, VIEWS, STAGES, STOPS, LAG, stage_label

STRIDE=4
SEED=73157


def read(path):
    return json.loads(path.read_text())


def native(path):
    return Path("/workspace")/Path(path).relative_to("/home/kadir/aiworker-pouring-4070")


def select():
    grouped={}
    for rev in ("26","27b","28","29","30b","31c"):
        for row in read(ROOT/("wide-mixed-r"+rev)/"completion.json")["test_cases"]:
            path=native(row["path"])
            if row["within_particle_tolerance"] and (path/"episode.hdf5").is_file():
                spec=read(path/"parameters.json")
                key=tuple(np.round(spec["cup_world"][:2]+spec["source_xy"],5))
                grouped[key]=path
    rng=np.random.default_rng(SEED)
    paths=list(grouped.values())
    rng.shuffle(paths)
    valid=paths[:10]
    train=paths[10:74]
    assert len(train)>=24 and len(valid)==10
    for path in sorted((Path("/workspace/outputs/shape-flow-v1")).glob("*/*/*/metrics.json")):
        spec=read(path.parent/"parameters.json")
        if spec["study_split"]!="demo":continue
        m=read(path)
        final=m["bottle_result"]
        quantum=spec["spacing"]**3*1e6
        loss=round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/quantum)
        attained=(final["cup_fill_fraction"]>=.9 if m["expected_stop"]=="cup_near_full" else final["bottle_ml"]<=2*quantum)
        if (m["grasp_verified"] and m["policy"]["done"] and final["stop_reason"]==m["expected_stop"]
                and final["cup_ml"]>spec["cup_initial_ml"]+2 and attained and loss<=2):
            train.append(path.parent)
    return train,valid


def episode(path):
    spec=read(path/"parameters.json")
    decisions=read(path/"policy-decisions.json")
    samples=read(path/"samples.json")
    with h5py.File(path/"episode.hdf5","r") as file:
        d=file["data/demo_0"]
        assert file.attrs["status"]=="complete" and len(d["actions"])==len(decisions)==len(samples)
        t=d["action_time"][:]
        assert np.allclose(t,[x["t"] for x in decisions],atol=.0001)
        q=d["obs/joint_pos"][:]
        velocity=d["obs/joint_vel"][:]
        wrist=d["obs/wrist_world_T_camera"][:]
        task=d["obs/task_world_T_camera"][:]
        actions=d["actions"][:]
        indices=np.arange(0,len(t),STRIDE)
        images=[];features=[];labels=[]
        for i in indices:
            im,feat=frame({k:d["obs/"+k+"_image"][i] for k in VIEWS},wrist[i],task[i],spec["task_camera_focal_m"],
                spec["declared_bottle_geometry"],spec["declared_cup_geometry"],q[i],velocity[i],t[i]-t[0])
            images.append(im);features.append(feat)
            # Labels are physical measurements at or before the action timestamp.
            a,b=samples[max(0,i-1-LAG)],samples[max(0,i-1)]
            dt=max(.05,b["t"]-a["t"])
            labels.append([b["cup_fill_fraction"],np.clip((b["cup_fill_fraction"]-a["cup_fill_fraction"])/dt,-.3,.4)*5,
                np.clip((a["bottle_ml"]-b["bottle_ml"])/dt,0,40)/10])
        modes=np.array([stage_label(decisions[i]["mode"]) for i in indices])
        stops=np.array([STOPS.index(decisions[i]["stop_latched"] or "continue") for i in indices])
        return (np.stack(images),np.stack(features),actions[indices]-q[indices],modes,stops,np.float32(labels))


def cached_episode(path):
    cache=STUDY/"features-v1"
    cache.mkdir(exist_ok=True)
    signature=hashlib.sha256(Path(__file__).read_bytes()+(POLICY_SRC/"pour_shape_policy.py").read_bytes()).hexdigest()
    key=hashlib.sha256((str(path)+signature).encode()).hexdigest()
    target=cache/(key+".npz")
    if not target.exists():
        values=episode(path)
        partial=cache/(key+".partial.npz")
        np.savez_compressed(partial,*values)
        partial.replace(target)
        return values
    with np.load(target,allow_pickle=False) as f:return tuple(f[k] for k in f.files)


def dataset(paths):
    parts=[cached_episode(p) for p in paths]
    older=[];start=0
    for images,*_ in parts:
        older.extend(start+np.maximum(0,np.arange(len(images))-1))
        start+=len(images)
    return [torch.as_tensor(np.concatenate(a),device="cuda") for a in zip(*parts)]+[torch.tensor(older,device="cuda")]


def main():
    train,valid=select()
    if sys.argv[1:]==["--cache-only"]:
        for i,path in enumerate(train+valid):
            cached_episode(path)
            if i%10==0:print("cached episode",i+1,flush=True)
        return
    assert not sys.argv[1:] and torch.cuda.is_available()
    torch.set_num_threads(4)
    folder=STUDY/"fit-v1"
    folder.mkdir()
    manifest=dict(train=[str(x) for x in train],validation=[str(x) for x in valid])
    (folder/"episodes.json").write_text(json.dumps(manifest,indent=2))
    data=dataset(train);val=dataset(valid)
    mean=data[1].mean(0);std=data[1].std(0).clamp_min(.025)
    scale=data[2].std(0).clamp_min(.008)
    for d in (data,val):
        d[1]=((d[1]-mean)/std).clamp(-6,6)
        d[2]=d[2]/scale
    placement=read(STUDY/"placements.json")
    results={}
    for routed in (False,True):
        torch.manual_seed(SEED)
        model=Policy(len(mean),routed).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.001)
        best=float("inf"); step=0
        arch="routed" if routed else "flat"
        history=[]
        for epoch in range(45):
            model.train()
            for indices in torch.randperm(len(data[0]),device="cuda").split(96):
                x,f,y,stage,stop,mon,older=data
                out,gate,why,values=model(x[indices],x[older[indices]],f[indices],stage[indices] if routed else None)
                loss=F.smooth_l1_loss(out,y[indices])+ .35*F.cross_entropy(gate,stage[indices]) + .3*F.cross_entropy(why,stop[indices]) + .4*F.smooth_l1_loss(values,mon[indices])
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step();step+=1
            model.eval()
            with torch.no_grad():
                x,f,y,stage,stop,mon,older=val
                errs=[]
                for ids in torch.arange(len(x),device="cuda").split(96):
                    out,gate,why,values=model(x[ids],x[older[ids]],f[ids])
                    errs.append(torch.stack(((out-y[ids]).square().mean(1),
                        (gate.argmax(1)==stage[ids]).float(),(why.argmax(1)==stop[ids]).float(),
                        (values[:,0]-mon[ids,0]).abs(),((out-y[ids])*scale*180/np.pi).square().mean(1)),1))
                mse,mode_acc,stop_acc,herr,deg_mse=torch.cat(errs).mean(0).tolist()
            score=mse+.3*(1-mode_acc)+.3*(1-stop_acc)
            history.append(dict(epoch=epoch+1,score=score,action_rmse_deg=deg_mse**.5,mode_acc=mode_acc,stop_acc=stop_acc,height_mae=herr))
            if score<best:
                best=score
                results[arch]=dict(history[-1],parameters=sum(p.numel() for p in model.parameters()))
                torch.save(dict(routed=routed,model=model.state_dict(),mean=mean,std=std,action_scale=scale,step=step,
                    inputs="three RGB cameras, projected spout ROI, joints, camera transforms, elapsed time and vessel dimensions",
                    model_version="shape_task_bc_"+arch,size_curriculum_native_accepted=True,
                    study_cups=[x["declared_cup_geometry"] for x in placement["cases"]],
                    study_bottles=[x["declared_bottle_geometry"] for x in placement["cases"]]),folder/(arch+".pt"))
        print(arch,results[arch],flush=True)
    (folder/"results.json").write_text(json.dumps(dict(seed=SEED,training_episodes=len(train),validation_episodes=len(valid),
        round_training_episodes=sum("shape-flow-v1" in str(p) for p in train),training_rows=len(data[0]),validation_rows=len(val[0]),
        sampling_stride=STRIDE,epochs=45,gpu=torch.cuda.get_device_name(0),architectures=results),indent=2))


if __name__=="__main__":
    main()

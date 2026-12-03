"""Fit candidate grasp utility, image landmarks and two full-task imitation policies."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"shape-flow-v1"
DEST=STUDY/"widegrip-v1"
sys.path[:0]=[str(STUDY/"widegrip-eval-src"),"/workspace/pydeps51"]
import h5py
from pour_bottle_geometry import declared_geometry
from pour_dagger_grasp import NeckMap,task_image
from pour_guard_vision import project
from pour_shape_policy import Policy,stage_label,STOPS,VIEWS
from pour_transport import calibration
from pour_wide_grip import (HEIGHTS,IMAGE_LAG,ACTION_SCALE,GraspRanker,candidate_features,
                            landmarks,observation)

SEED=627141
STRIDE=IMAGE_LAG


def read(p):
    return json.loads(p.read_text())


def load_splits():
    old=read(STUDY/"fit-v1/episodes.json")
    train=list(map(Path,old["train"]))
    val=list(map(Path,old["validation"]))
    new=[]
    for i in range(8):
        p,=Path("/workspace/outputs/shape-flow-v1").glob(f"widegrip-demo-{i}/*/*/metrics.json")
        new.append(p.parent)
        (val if i in (4,7) else train).append(p.parent)
    for i in range(4):
        p,=Path("/workspace/outputs/shape-flow-v1").glob(f"widegrip-feedback-{i}/*/*/metrics.json")
        train.append(p.parent)
        new.append(p.parent)
    assert all(read(p/"parameters.json").get("bottle_shape")!="pear" for p in train+val)
    return train,val,new


def teacher_quality(folder):
    m=read(folder/"metrics.json")
    samples=read(folder/"samples.json")
    gain=samples[-1]["cup_ml"]-samples[0]["cup_ml"]
    loss=max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/m["spill"]["particle_quantum_ml"]
    verified=bool(m["grasp_verified"])
    final=samples[-1]
    quantum=m["spill"]["particle_quantum_ml"]
    goal=m["expected_stop"]
    reached=(final["cup_fill_fraction"]>=.90 if goal=="cup_near_full" else final["bottle_ml"]<=2*quantum)
    spec=read(folder/"parameters.json")
    offset=np.linalg.norm(np.array(final["bottle_pose_xyz"][:2])-spec["cup_world"][:2])
    placed=(.12<=offset<=.29 and abs(final["bottle_base_height_m"])<=.005 and abs(final["bottle_tilt_deg"])<8
            and max(abs(v) for v in final["joint_positions_deg"][7:])<10 and not final["both_fingers"])
    completed=(m["policy"]["done"] and m["bottle_result"]["stop_reason"]==goal and reached and placed)
    efficiency=max(0.,gain)/max(1e-6,max(0.,gain)+loss*quantum)
    contact=float(m["bilateral_fraction_during_pour"])
    utility=float(verified)*(.15+.20*contact+.65*float(gain>=2)*efficiency*(.40+.25*float(completed)+.35*float(loss<.5)))
    return {"grasp":verified,"gain_ml":gain,"spill_particles":round(loss),"completed_return_and_goal":bool(completed),
            "utility":utility}


def fit_grasp(train):
    x=[];clear=[];targets=[];weights=[]
    for row in read(DEST/"confirmed-screen.json")["rows"]:
        shape,h=row["shape"],row["height_scale"]
        if shape=="pear" or h==1.015:continue
        fixture=dict(bottle=True,robot=True,policy_evaluation=True,size_autonomy_prefill=True,
                     bottle_size_autonomy=True,bottle_shape=shape,bottle_height_scale=h)
        g=declared_geometry(fixture)
        i=int(np.abs(HEIGHTS-row["z_mm"]/1000).argmin())
        x.append(candidate_features(g)[i]);clear.append(row["clear"])
        targets.append(0.);weights.append(float(not row["clear"]))
    outcomes=[]
    for folder in train:
        s=read(folder/"parameters.json")
        g=s["declared_bottle_geometry"]
        z=s.get("teacher_grasp_height_m",g["grasp_height_m"])
        i=int(np.abs(HEIGHTS-z).argmin())
        u=teacher_quality(folder)
        x.append(candidate_features(g)[i]);clear.append(u["grasp"])
        targets.append(u["utility"]);weights.append(8. if "teacher_grasp_height_m" in s else .5)
        if "teacher_grasp_height_m" in s:outcomes.append(dict(name=s["name"],z_mm=round(z*1000),**u))
    features,y,z,weight=[torch.tensor(np.asarray(v),dtype=torch.float32,device="cuda") for v in (x,clear,targets,weights)]
    model=GraspRanker().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.002)
    for _ in range(400):
        values=model(features)
        loss=F.binary_cross_entropy_with_logits(values[:,0],y)+(F.binary_cross_entropy_with_logits(values[:,1],z,reduction="none")*weight).sum()/weight.sum()
        opt.zero_grad();loss.backward();opt.step()
    return model.eval(),outcomes


def fit_landmarks(train,parent):
    images=[];labels=[];wide=[]
    for folder in train:
        s=read(folder/"parameters.json")
        cup=s["declared_cup_geometry"];g=s["declared_bottle_geometry"]
        with h5py.File(folder/"episode.hdf5") as f:
            d=f["data/demo_0"];obs=d["obs"]
            poses=d["ground_truth/bottle_pose"][:]
            indices=range(1,min(len(poses),115),3 if s.get("wide_grasp_study") else 14)
            for i in indices:
                xyz=poses[i-1,:3]
                up=Rotation.from_quat(poses[i-1,3:]).as_matrix()[:,2]
                cal=calibration(obs["task_world_T_camera"][i],384,s["task_camera_focal_m"],cup,s["cup_world"][2])
                targets=np.array([project(xyz+up*g["lip_height_m"],cal),project(np.array(s["cup_world"])+[0,0,cup["rim_z_m"]],cal)])
                if (targets<5).any() or (targets>378).any():continue
                images.append(task_image(obs["task_image"][i]));labels.append(targets)
                wide.append(4 if s.get("wide_grasp_study") else 1)
    images=torch.as_tensor(np.stack(images),device="cuda")
    labels=torch.as_tensor(np.stack(labels),dtype=torch.float32,device="cuda")
    weights=torch.tensor(wide,dtype=torch.float32,device="cuda")
    coords=torch.arange(96,device="cuda")
    yy,xx=torch.meshgrid(coords,coords,indexing="ij")
    nets=[]
    for j,orig in enumerate((parent["dagger_grasp"]["net"],parent["transport"]["rim"])):
        net=NeckMap().cuda();net.load_state_dict(orig)
        opt=torch.optim.AdamW(net.parameters(),lr=.00035)
        for _ in range(10):
            for ids in torch.multinomial(weights,len(weights),replacement=True).split(24):
                dy,dx=torch.randint(-3,4,(2,)).tolist()
                uv=(labels[ids,j]+labels.new_tensor([2*dx,2*dy]))/4
                dist=(xx-uv[:,0,None,None])**2+(yy-uv[:,1,None,None])**2
                target=(-dist/(2*1.1**2)).flatten(1).softmax(1)
                logits=net(torch.roll(images[ids],(dy,dx),dims=(1,2)))
                loss=-(target*logits.flatten(1).log_softmax(1)).sum(1).mean()
                opt.zero_grad();loss.backward();opt.step()
        nets.append(net.eval())
    return nets,len(images)


@torch.no_grad()
def episode(folder,rank,neck,rim,table_z,planner):
    s=read(folder/"parameters.json");bottle=s["declared_bottle_geometry"];cup=s["declared_cup_geometry"]
    bottle=dict(bottle,grasp_height_m=rank.select(bottle))
    samples=read(folder/"samples.json");dec=read(folder/"policy-decisions.json")
    good=teacher_quality(folder)
    with h5py.File(folder/"episode.hdf5") as f:
        d=f["data/demo_0"];obs=d["obs"]
        assert f.attrs["status"]=="complete" and len(d["actions"])==len(dec)==len(samples)
        times=d["action_time"][:];q=obs["joint_pos"][:];v=obs["joint_vel"][:]
        wrist=obs["wrist_world_T_camera"][:];task=obs["task_world_T_camera"][:];actions=d["actions"][:]
        assert np.allclose(times[1:],d["next_time"][:-1],atol=.001)
        anchors=landmarks(obs["task_image"][0],task[0],s["task_camera_focal_m"],cup,bottle,table_z,neck,rim)
        images=[]; features=[]; targets=[]; stages=[]; reasons=[]; monitors=[]
        older=[]
        # Keep clean demonstration prefixes. A slipped grip or table spill can teach
        # the ranker about a bad choice, but its subsequent trajectory is a poor action label.
        end=len(times)
        misses=0
        if s.get("wide_grasp_study"):
            quantum=s["spacing"]**3*1e6
            for k,(state,action) in enumerate(zip(samples,dec)):
                pouring=action["mode"].startswith("Pour control")
                misses=misses+1 if pouring and state["grasp_verified"] and not state["both_fingers"] else 0
                if misses>=6 or state["ever_table_ml"]>2*quantum+1e-8:
                    end=k
                    break
        for i in range(0,end,STRIDE):
            mode=dec[i]["mode"]
            if mode=="Return planning failed":break
            stage=stage_label(mode)
            if not good["grasp"] or (good["gain_ml"]<2 and stage>=2):continue
            rgb,feat=observation({k:obs[k+"_image"][i] for k in VIEWS},wrist[i],task[i],s["task_camera_focal_m"],bottle,cup,
                                 q[i],v[i],times[i]-times[0],anchors)
            a,ra=planner.fk(q[i,:7]);b,rb=planner.fk(actions[i,:7])
            cmd=np.r_[b-a,Rotation.from_matrix(rb@ra.T).as_rotvec(),actions[i,7:].mean()]/ACTION_SCALE
            why=dec[i]["stop_latched"] or "continue"
            if why not in STOPS:break
            before,now=samples[max(0,i-5)],samples[max(0,i-1)]
            dt=max(.05,now["t"]-before["t"])
            images.append(rgb);features.append(feat);targets.append(cmd);stages.append(stage);reasons.append(STOPS.index(why))
            monitors.append([now["cup_fill_fraction"],np.clip((now["cup_fill_fraction"]-before["cup_fill_fraction"])/dt,-.3,.4)*5,
                             np.clip((before["bottle_ml"]-now["bottle_ml"])/dt,0,40)/10])
            older.append(max(0,len(images)-2))
    if not images:return None
    return tuple(np.stack(x) for x in (images,features,targets,stages,reasons,monitors,older))


def dataset(paths,rank,neck,rim,table_z,planner):
    parts=[];offset=0;weights=[];records=[]
    for p in paths:
        part=episode(p,rank,neck,rim,table_z,planner)
        n=0 if part is None else len(part[0])
        records.append(dict(name=p.name,rows=n))
        if not n:continue
        part=(*part[:-1],part[-1]+offset);offset+=n;parts.append(part)
        weights.extend([7. if "widegrip-" in p.name else 1.]*n)
    data=[torch.as_tensor(np.concatenate(values),device="cuda") for values in zip(*parts)]
    return data,torch.tensor(weights,device="cuda"),records


def main():
    from check_workspace_clearance import geometry
    _,planner,_=geometry()
    torch.set_num_threads(4);torch.manual_seed(SEED)
    train,val,_=load_splits()
    parent=torch.load(STUDY/"transport-v1/flat.pt",map_location="cpu",weights_only=False)
    rank,outcomes=fit_grasp(train)
    (neck,rim),n_landmarks=fit_landmarks(train,parent)
    table_z=parent["dagger_grasp"]["table_z"]
    data,weights,train_rows=dataset(train,rank,neck,rim,table_z,planner)
    valid,_,val_rows=dataset(val,rank,neck,rim,table_z,planner)
    mean=data[1].float().mean(0);std=data[1].float().std(0).clamp_min(.025)
    for d in (data,valid):
        d[1]=((d[1].float()-mean)/std).clamp(-6.,6.)
        d[2]=d[2].float();d[5]=d[5].float()
    fixtures=read(DEST/"fixtures.json")
    if (DEST/"additional-fixtures.json").is_file():
        fixtures+=read(DEST/"additional-fixtures.json")
    registered=[r["spec"] for r in fixtures]
    results={}
    for name,routed in (("unified",False),("chained",True)):
        torch.manual_seed(SEED)
        model=Policy(len(mean),routed,action_dim=7).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0013,weight_decay=.001)
        best=float("inf")
        for epoch in range(55):
            model.train()
            for idx in torch.multinomial(weights.float(),len(weights),replacement=True).split(128):
                x,feat,y,stage,why,mon,older=data
                numbers=feat[idx].clone();target=y[idx].clone()
                # Local perturbations supervise the corrective hand motion to the same demonstrated goal.
                shift=torch.randn((len(idx),3),device="cuda")*.002
                numbers[:,23:26]+=shift/std[23:26]
                numbers[:,-6:-3]-=10*shift/std[-6:-3];numbers[:,-3:]-=10*shift/std[-3:]
                target[:,:3]-=shift/float(ACTION_SCALE[0])
                out,gate,stop,est=model(x[idx],x[older[idx]],numbers,stage[idx] if routed else None)
                loss=F.smooth_l1_loss(out,target)+.35*F.cross_entropy(gate,stage[idx])+.3*F.cross_entropy(stop,why[idx])+.3*F.smooth_l1_loss(est,mon[idx])
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
            model.eval()
            with torch.no_grad():
                x,f,y,stage,why,mon,older=valid
                chunks=[]
                for idx in torch.arange(len(x),device="cuda").split(128):
                    out,gate,stop,est=model(x[idx],x[older[idx]],f[idx])
                    chunks.append(torch.stack(((out-y[idx]).abs().mean(1),(out[:,:3]-y[idx,:3]).norm(dim=1)*(1000*float(ACTION_SCALE[0])),
                                (gate.argmax(1)==stage[idx]).float(),(stop.argmax(1)==why[idx]).float()),1))
                err,mm,stage_acc,stop_acc=torch.cat(chunks).mean(0).tolist()
                score=err+.25*(2-stage_acc-stop_acc)
                if score<best:
                    best=score
                    results[name]=dict(epoch=epoch+1,validation_xyz_mae_norm_mm=mm,stage_accuracy=stage_acc,stop_accuracy=stop_acc,
                                       parameters=sum(p.numel() for p in model.parameters()))
                    saved=dict(model=model.state_dict(),routed=routed,mean=mean,std=std,rank=rank.state_dict(),
                        landmark_grasp=dict(net=neck.state_dict(),table_z=table_z),rim=rim.state_dict(),
                        study_cups=[s["declared_cup_geometry"] for s in registered],study_bottles=[s["declared_bottle_geometry"] for s in registered],
                        model_version="widegrip_v1_"+name,step=epoch+1,size_curriculum_native_accepted=True,
                        inputs="Three RGB views, detected initial mouth/rim, measured joints and cameras, vessel dimensions, calibrated table and elapsed time.")
                    torch.save(saved,DEST/(name+".pt"))
        results[name]["checkpoint_sha256"]=hashlib.sha256((DEST/(name+".pt")).read_bytes()).hexdigest()
        print(name,results[name],flush=True)
    report=dict(gpu=torch.cuda.get_device_name(0),seed=SEED,epochs=55,landmark_frames=n_landmarks,
                train=train_rows,validation=val_rows,training_states=len(data[0]),validation_states=len(valid[0]),
                rank_training_outcomes=outcomes,results=results)
    with (DEST/"fit.json").open("x") as f:json.dump(report,f,indent=2)


if __name__=="__main__":main()

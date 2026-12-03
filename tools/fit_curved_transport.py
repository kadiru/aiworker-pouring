"""Distill a profile-conditioned transport and tilt controller from 30 native wet trials."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from shape_dagger_study import STUDY, read, write, sha

DEST = STUDY/"curves-v1"
sys.path.insert(0,str(STUDY/"curves-student-src"))
from pour_transport import TransportPolicy, motion_features, profile_features

SEED = 633141


def episode(spec, folder, grasp_mm, receipt):
    rows = read(folder/"samples.json")
    assert sha(folder/"samples.json") == receipt["samples_sha256"]
    assert read(folder/"metrics.json")["policy"]["teacher_fallback"]
    bottle = dict(spec["declared_bottle_geometry"], grasp_height_m=grasp_mm/1000)
    cup = np.asarray(spec["cup_world"])[:2]
    positions = np.array([r["bottle_pose_xyz"] for r in rows])
    up = Rotation.from_quat([r["bottle_quat_xyzw"] for r in rows]).as_matrix()[:,:,2]
    mouth = positions + bottle["lip_height_m"]*up
    distance = np.linalg.norm(mouth[:,:2]-cup,axis=1)
    angle = np.array([abs(r["bottle_tilt_deg"]) for r in rows])
    gain = np.array([r["cup_ml"]-rows[0]["cup_ml"] for r in rows])
    held = np.array([r["grasp_verified"] and r["both_fingers"] and r["bottle_base_height_m"]>.020 for r in rows])
    states = np.column_stack((distance,angle,gain))[held]
    # Estimate sustainable rates only while both fingers remain on the moving bottle.
    contact = held[1:] & held[:-1]
    lateral = -np.diff(distance)[contact]*1000
    tilt = np.diff(angle)[contact]
    flow = np.flatnonzero((gain>.1)&held)
    return bottle,states,dict(lateral=lateral[(lateral>.3)&(lateral<5)].tolist(),
        tilt=tilt[(tilt>.15)&(tilt<2)].tolist(),onset=float(angle[flow[0]]) if len(flow) else None)


def examples(bottle, states, rates):
    d,a,g = states.T
    lip=bottle["lip_height_m"]
    radius=bottle["outer_body_diameter_m"]/2
    geom=profile_features(bottle)
    features=[motion_features(*row,lip,radius)+geom for row in states]
    # Correct the teacher's simultaneous transport and rotation: settle the
    # mouth over the rim before tilting. Slow down near measured flow onset.
    aligned=d<.006
    lateral=np.minimum(d*550,rates["mm"])
    slow=np.clip((a-rates["onset"]+22)/22,0,1)
    angular=rates["deg"]*(1-.60*slow)
    angular[(~aligned)|(g>=3.5)|(a>=155)]=0.
    commands=np.column_stack((lateral/4,angular/2))
    return np.asarray(features,dtype="f"),commands.astype("f"),aligned.astype("int64")


def perturbed_states(rng,n):
    distance=np.r_[rng.uniform(0,.010,n//2),rng.uniform(.010,.18,n-n//2)]
    tilt=rng.uniform(0,157,n)
    gain=np.where(tilt>75,rng.uniform(-.1,5.,n),0.)
    return np.column_stack((distance,tilt,gain))


def stack(parts):
    return [torch.as_tensor(np.concatenate(x), device="cuda") for x in zip(*parts)]


def main():
    rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    catalog=read(DEST/"catalog.json")
    placements=read(DEST/"placements.json")
    train=[r["spec"] for r in placements if r["split"]=="train"]
    receipts=read(DEST/"primary-outcomes.json")
    assert len(train)==len(receipts)==len({s["bottle_shape"] for s in train})==30
    assert all(s["bottle_shape"]!="hourglass" for s in train)
    supplemental=read(DEST/"repair-outcomes.json")
    extra={r["shape"]:r for r in supplemental}
    assert len(extra)==len(supplemental) and set(extra)<=set(s["bottle_shape"] for s in train)
    collected=[]
    for s,receipt in zip(train,receipts):
        name=s["bottle_shape"]
        assert receipt["shape"]==name and sha(STUDY/receipt["executed_manifest"])==receipt["manifest_sha256"]
        manifest_case,=read(STUDY/receipt["executed_manifest"])["cases"]
        assert all(manifest_case[k]==v for k,v in s.items())
        p,=Path("/workspace/outputs/shape-flow-v1").glob(s["name"]+"/*/*/metrics.json")
        actual=read(p.parent/"parameters.json")
        assert all(actual[k]==v for k,v in manifest_case.items())
        grasp_mm=catalog["shapes"][name]["grasp_mm"]
        bottle,states,rates=episode(s,p.parent,grasp_mm,receipt)
        if name in extra:
            r=extra[name]
            plan=STUDY/(r["receipt"]["label"]+".json")
            assert sha(plan)==r["manifest_sha256"] and not receipt["physical_lift"]
            spec,=read(plan)["cases"]
            assert spec["bottle_shape"]==name and spec["study_split"]=="demo"
            path,=p.parents[3].glob(spec["name"]+"/*/*/metrics.json")
            actual=read(path.parent/"parameters.json")
            assert all(actual[k]==v for k,v in spec.items())
            geometry,more,new_rates=episode(spec,path.parent,grasp_mm,r)
            assert geometry==bottle
            states=np.vstack((states,more))
            for key in ("lateral","tilt"):
                rates[key].extend(new_rates[key])
            if new_rates["onset"] is not None:
                rates["onset"]=new_rates["onset"]
        collected.append((bottle,states,rates))
    laterals=np.concatenate([r["lateral"] for _,_,r in collected])
    tilts=np.concatenate([r["tilt"] for _,_,r in collected])
    onsets=[r["onset"] for _,_,r in collected if r["onset"] is not None]
    parts=[]; validations=[]; sources=[]
    for spec,(bottle,measured,raw),receipt in zip(train,collected,receipts):
        rates=dict(mm=float(np.clip(np.quantile(raw["lateral"] or laterals,.80),1.6,3.2)),
                   deg=float(np.clip(np.quantile(raw["tilt"] or tilts,.75),.9,1.65)),
                   onset=float(np.clip(raw["onset"] if raw["onset"] is not None else
                                      (np.median(onsets) if onsets else 118.),70.,150.)))
        corrected=perturbed_states(rng,512)
        parts.append(examples(bottle,np.vstack((measured,corrected)),rates))
        validations.append(examples(bottle,perturbed_states(rng,160),rates))
        sources.append(dict(shape=spec["bottle_shape"],episode=spec["name"],held_states=len(measured),
                            primary_side_entry_m=receipt["side_entry_m"],
                            side_entry_episode=extra.get(spec["bottle_shape"],{}).get("receipt",{}).get("label"),
                            corrective_states=len(corrected),measured_onset_deg=raw["onset"],
                            expert_rates=rates,samples_sha256=receipt["samples_sha256"]))
    x,y,stages=stack(parts); xv,yv,sv=stack(validations)
    model=TransportPolicy(True,feature_count=x.shape[1]).cuda()
    warmstart=DEST/"geometry-motion.pt"
    assert sha(warmstart)==read(DEST/"geometry-fit.json")["checkpoint_sha256"]
    model.load_state_dict(torch.load(warmstart,map_location="cuda",weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    best=float("inf")
    for epoch in range(65):
        model.train()
        for ids in torch.randperm(len(x),device="cuda").split(192):
            pred,router=model(x[ids],stages[ids])
            loss=F.mse_loss(pred,y[ids])+.2*F.cross_entropy(router,stages[ids])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            pred,router=model(xv)
            mae=(pred-yv).abs().mean(0)
            accuracy=float((router.argmax(1)==sv).float().mean())
            criterion=float(mae.sum())+.1*(1-accuracy)
            if criterion<best:
                best=criterion
                selected=copy.deepcopy(model.state_dict())
                validation=dict(epoch=epoch+1,step_mae_mm=float(mae[0])*4,
                                tilt_mae_deg=float(mae[1])*2,routing_accuracy=accuracy)
    wide_path=STUDY/"widegrip-v1/chained.pt"
    assert sha(wide_path)==catalog["rank_sha256"]
    wide=torch.load(wide_path,map_location="cpu",weights_only=False)
    parent=STUDY/"transport-v1/routed.pt"
    saved=torch.load(parent,map_location="cpu",weights_only=False)
    saved["dagger_grasp"]=wide["landmark_grasp"]
    saved["transport"].update(motion=selected,rim=wide["rim"],frozen_grasp_rank=wide["rank"])
    saved.update(study_bottles=[v["geometry"] for v in catalog["shapes"].values()],
        study_cups=[row["spec"]["declared_cup_geometry"] for row in placements],
        model_version="curves_transport_v1",curve_side_entry=True,step=validation["epoch"],
        inputs="RGB landmarks and cup-gain images, joint positions, known bottle and cup profiles, own commands")
    path=DEST/"transport.pt"
    with path.open("xb") as f:torch.save(saved,f)
    write(DEST/"fit.json",dict(device=torch.cuda.get_device_name(),seed=SEED,epochs=65,
        warmstart_sha256=sha(warmstart), initial_episodes=len(train), side_entry_episodes=len(supplemental),
        shapes_with_held_training_states=sum(bool(s["held_states"]) for s in sources),
        total_states=len(x),measured_held_states=sum(s["held_states"] for s in sources),
        corrective_states=30*512,independent_corrective_validation_states=len(xv),validation=validation,
        frozen_grasp_checkpoint_sha256=sha(wide_path),parent_transport_sha256=sha(parent),
        checkpoint_sha256=sha(path),sources=sources))
    print("Fitted 30 bottle profiles",len(x),"states",validation,flush=True)


if __name__=="__main__":main()

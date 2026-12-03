"""Fit two post-lift action policies and their shared RGB observers on the assigned GPU."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "shape-flow-v1"
DEST = STUDY / "transport-v1"
sys.path[:0] = [str(STUDY/"transport-src"), "/workspace/pydeps51"]
import h5py
from pour_dagger_grasp import NeckMap, peak, task_image
from pour_guard_vision import project, plane_point
from pour_transport import calibration, level_image, GainModel, TransportPolicy, motion_features


def read(path):
    return json.loads(path.read_text())


def signature(block):
    h = hashlib.sha256()
    for k, v in sorted(block["net"].items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(block["table_z"]).encode())
    return h.hexdigest()


def select():
    manifest = read(STUDY/"fit-v1/episodes.json")
    previous = []
    for f in Path("/workspace/outputs/shape-flow-v1").glob("dagger-1-test-*/*/*/parameters.json"):
        if read(f)["bottle_shape"] != "bulb_flask":
            previous.append(f.parent)
    assert len(previous) == 16
    return [Path(v) for v in manifest["train"]], sorted(previous), [Path(v) for v in manifest["validation"]]


def collect(paths, failures, rng, jitter):
    images, labels, baseline, live, ml, states, speeds, sources = [], [], [], [], [], [], [], []
    for folder in paths:
        s = read(folder/"parameters.json")
        samples = read(folder/"samples.json")
        is_learner = folder in failures
        cup, bottle = s["declared_cup_geometry"], s["declared_bottle_geometry"]
        assert s.get("bottle_shape", "straight") != "bulb_flask"
        xyz = np.array(s["cup_world"])
        with h5py.File(folder/"episode.hdf5", "r") as file:
            d = file["data/demo_0"]
            obs = d["obs"]
            assert file.attrs["status"] == "complete" and len(d["actions"]) == len(samples)
            task_cal = calibration(obs["task_world_T_camera"][0],384,s["task_camera_focal_m"],cup,xyz[2])
            detail_cal = calibration(obs["cup_detail_world_T_camera"][0],s["cup_detail_resolution"],
                                     s["cup_detail_focal_m"],cup,xyz[2])
            rim = project(xyz+[0,0,cup["rim_z_m"]], task_cal)
            assert np.all(rim > 4) and np.all(rim < 380)
            for i in [0, 3, 9, 16, 28, 52, 72]:
                images.append(task_image(obs["task_image"][i]))
                labels.append(rim)
            # Align an observation at step i with the measured post-state at i-1.
            assert np.allclose(d["action_time"][1:],d["next_time"][:-1],atol=.0001)
            indices = np.arange(1,len(samples),9 if is_learner else 5)
            base_ml = samples[0]["cup_ml"]
            positive = 0
            for i in indices:
                row = samples[i-1]
                gain = row["cup_ml"] - base_ml
                if gain > 12 and positive > 6:
                    continue
                positive += gain > 12
                if is_learner and i > 380:
                    continue
                center = xyz[:2]+(rng.normal(0,.0015,2) if jitter else np.zeros(2))
                initial_crop = level_image(obs["cup_detail_image"][0],center,detail_cal)
                baseline.append(initial_crop)
                live.append(level_image(obs["cup_detail_image"][i],center,detail_cal))
                ml.append(np.clip(gain,0,12))
                if not row["grasp_verified"] or not row["both_fingers"]:
                    continue
                x,y,z,w = row["bottle_quat_xyzw"]
                up = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
                lip_world = np.array(row["bottle_pose_xyz"])+bottle["lip_height_m"]*up
                distance = np.linalg.norm(lip_world[:2]-(xyz[:2]+[0.,-.008]))
                angle = row["bottle_tilt_deg"]
                radius = bottle["outer_body_diameter_m"]/2
                states.append([distance,angle,gain,bottle["lip_height_m"],radius])
                if not is_learner and i<len(samples) and 65 < angle < 110 and gain < 5:
                    speed = samples[i]["bottle_tilt_deg"]-angle
                    if .1 < speed < 3:
                        speeds.append(speed)
        sources.append(dict(name=s["name"], learner=is_learner, shape=s.get("bottle_shape","straight")))
    def gpu(a):
        return torch.as_tensor(np.asarray(a),device="cuda")
    return dict(img=gpu(images),uv=gpu(np.float32(labels)),initial=gpu(baseline),current=gpu(live),
                gain=gpu(np.float32(ml)),states=np.array(states),speeds=speeds,sources=sources)


def fit_rim(train, val):
    model = NeckMap().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0015)
    yy,xx = torch.meshgrid(torch.arange(96,device="cuda"),torch.arange(96,device="cuda"),indexing="ij")
    best = float("inf")
    for epoch in range(50):
        for ids in torch.randperm(len(train["uv"]),device="cuda").split(24):
            shifts = torch.randint(-6,7,(2,)).tolist()
            x = torch.roll(train["img"][ids],shifts,dims=(1,2))
            xy = (train["uv"][ids]+train["uv"].new_tensor(shifts[::-1])*2)/4.
            dist = (xx-xy[:,0,None,None]).square()+(yy-xy[:,1,None,None]).square()
            target = (-dist/(2*1.05**2)).flatten(1).softmax(1)
            logits = model(x)
            loss = -(target*logits.flatten(1).log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            pred = torch.cat([peak(model(x))[0] for x in val["img"].split(32)])
            err = (pred-val["uv"]).norm(dim=1)
            q90 = float(err.quantile(.9))
            if q90 < best:
                best = q90
                chosen = copy.deepcopy(model.state_dict())
                stats = dict(epoch=epoch+1, median_px=float(err.median()), p90_px=q90,max_px=float(err.max()))
    return chosen,stats


def fit_level(tr, va):
    model = GainModel().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0014)
    gain = tr["gain"]
    bins = torch.bucketize(gain, gain.new_tensor([.05,1.,2.,3.5,6.,10.]))
    weights = 1/torch.bincount(bins,minlength=7).clamp_min(1)[bins].float()
    best = float("inf")
    for epoch in range(35):
        for ids in torch.multinomial(weights,len(gain),replacement=True).split(64):
            pred = model(tr["initial"][ids],tr["current"][ids])
            y = gain[ids]
            loss = F.smooth_l1_loss(pred[:,0]*6,y) + .7*F.binary_cross_entropy_with_logits(pred[:,1],(y>=2.5).float())
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            p=torch.cat([model(va["initial"][idx],va["current"][idx])
                         for idx in torch.arange(len(va["gain"]),device="cuda").split(64)])
            y=va["gain"];err=(p[:,0]*6-y).abs()
            called=(p[:,0]*6>=3.5)&(p[:,1].sigmoid()>=.65)
            false=float(called[y<2].float().mean())
            recall=float(called[y>=4].float().mean())
            score=float(err[y<=8].mean())+5*false+(1-recall)
            if score<best:
                best=score;chosen=copy.deepcopy(model.state_dict())
                stats=dict(epoch=epoch+1,low_gain_mae_ml=float(err[y<=8].mean()),
                           false_call_rate_below_2ml=false,recall_above_4ml=recall)
    return chosen,stats


def targets(rows, tilt_step):
    d,a,g,h,r = rows.T
    x = [motion_features(*row) for row in rows]
    # Corrective expert operates on each recorded state, including missed approaches.
    # Complete lateral alignment before advancing tilt, slowing near the first flow.
    lateral = np.minimum(3.,1000*d*.55)
    approach = d>.006
    angular = np.where(approach,0,np.where(a<65,1.65,tilt_step))
    angular[(a>133)|(g>3.5)] = 0.
    y = np.column_stack((lateral/4,angular/2))
    return (torch.tensor(x,dtype=torch.float32,device="cuda"),
            torch.tensor(y,dtype=torch.float32,device="cuda"),
            torch.tensor((~approach).astype(int),device="cuda"))


def main():
    torch.manual_seed(61357)
    rng=np.random.default_rng(61357)
    refs,failed,valid=select()
    assert set(valid).isdisjoint(refs+failed)
    tr=collect(refs+failed,set(failed),rng,True)
    va=collect(valid,set(),rng,False)
    rim,rstats=fit_rim(tr,va)
    level,lstats=fit_level(tr,va)
    rows=tr["states"]
    # Counterfactual rim-centered states cover errors around the transition that
    # the failed students rarely visited. Vessel dimensions come from training data.
    synthetic=rows[rng.integers(len(rows),size=len(rows))].copy()
    synthetic[:,0]=rng.uniform(0,.018,len(rows))
    synthetic[:,1]=rng.uniform(0,135,len(rows))
    synthetic[:,2]=rng.uniform(-.1,5,len(rows))
    tilt_step=float(np.clip(np.median(tr["speeds"]),.45,.9))
    train=targets(np.vstack((rows,synthetic)),tilt_step)
    test=targets(va["states"],tilt_step)
    results={}
    for arch in ("flat","routed"):
        routed=arch=="routed"
        torch.manual_seed(61357)
        model=TransportPolicy(routed).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        x,y,stage=train
        best=float("inf")
        for epoch in range(40):
            for idx in torch.randperm(len(x),device="cuda").split(128):
                p,router=model(x[idx],stage[idx] if routed else None)
                loss=F.mse_loss(p,y[idx])
                if routed:loss=loss+.2*F.cross_entropy(router,stage[idx])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():
                xv,yv,sv=test
                p,router=model(xv)
                err=(p-yv).abs().mean(0)
                value=float(err.sum())
                if value<best:
                    best=value; chosen=copy.deepcopy(model.state_dict())
                    mstats=dict(epoch=epoch+1,step_mae_mm=float(err[0])*4,tilt_mae_deg=float(err[1])*2,
                         routing_accuracy=float((router.argmax(1)==sv).float().mean()) if routed else None)
        source=STUDY/"dagger-v1"/(arch+".pt")
        saved=torch.load(source,map_location="cpu",weights_only=False)
        before=signature(saved["dagger_grasp"])
        saved["transport"]=dict(rim=rim,level=level,motion=chosen)
        saved["model_version"]="transport_v1_"+arch
        out=DEST/(arch+".pt")
        if out.exists(): raise FileExistsError(out)
        torch.save(saved,out)
        reloaded=torch.load(out,map_location="cpu",weights_only=False)
        assert signature(reloaded["dagger_grasp"])==before
        results[arch]=dict(**mstats,grasp_sha256=before,parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           checkpoint_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    report=dict(seed=61357,device=torch.cuda.get_device_name(),demonstrations=len(refs),previous_failed_trials=len(failed),
                validation_episodes=len(valid),rim_images=len(tr["uv"]),level_pairs=len(tr["gain"]),
                validation_rim_images=len(va["uv"]),validation_level_pairs=len(va["gain"]),
                measured_action_states=len(rows),counterfactual_action_states=len(synthetic),
                demonstration_tilt_step_deg=tilt_step,rim=rstats,level=lstats,architectures=results,
                training=tr["sources"],validation=va["sources"])
    with (DEST/"fit.json").open("x") as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("training","validation")}),flush=True)


if __name__=="__main__":
    main()


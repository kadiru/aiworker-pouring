"""Replay the frozen gain estimator on synchronized opposing views of the same pour."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from shape_dagger_study import HOST, STUDY, read, sha, write
from summarize_dagger_study import run_receipt
from viewpair_study import DEST, CASES, WEIGHTS

sys.path.insert(0, str(STUDY/"viewpair-src"))
sys.path.append("/workspace/pydeps51")
import h5py
from pour_transport import GainModel, calibration, level_image

CAMS = ("cup_detail","opposite_detail")


def first_index(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else None


def monitor(raw, prob, angle):
    smooth = np.empty(len(raw))
    state = 0.
    votes = 0
    stop = None
    for i, value in enumerate(raw):
        state = .7*state + .3*value
        smooth[i] = state
        votes = votes+1 if state >= 3.5 and prob[i] >= .65 and angle[i] >= 64. else 0
        if votes >= 4 and stop is None:
            stop = i
    return smooth, stop


def metrics(t, truth, smooth, stop):
    two = first_index(truth >= 2)
    detect = first_index(smooth >= 2)
    wet = first_index(truth > .003)
    eight = first_index(truth >= 8)
    early = slice(wet, eight+1 if eight is not None else None)
    def lag(i):
        return float(t[i]-t[two]) if i is not None and two is not None else None
    return dict(early_mae_ml=float(np.mean(abs(smooth[early]-truth[early]))) if wet is not None else None,
        active_mae_ml=float(np.mean(abs(smooth-truth))), early_frames=len(t[early]) if wet is not None else 0,
        detect_2ml_s=None if detect is None else float(t[detect]),detect_delay_s=lag(detect),
        brake_s=None if stop is None else float(t[stop]),brake_delay_s=lag(stop),
        gain_at_brake_ml=None if stop is None else float(truth[stop]),
        excess_at_brake_ml=None if stop is None else float(truth[stop]-2.),
        premature_brake=bool(stop is not None and truth[stop]<2.),
        missed_brake=bool(two is not None and stop is None))


def score(label):
    spec, = read(STUDY/(label+".json"))["cases"]
    folder, = [p.parent for p in (HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json")]
    actual = read(folder/"parameters.json")
    assert all(actual[k]==v for k,v in spec.items())
    m=read(folder/"metrics.json")
    assert m["policy"]["checkpoint_sha256"] == sha(Path(spec["shape_policy"])) == WEIGHTS
    assert not m["policy"]["teacher_fallback"] and not m["scene"]["bottle_kinematic"]
    decisions = read(folder/"policy-decisions.json")
    start = next((i for i,v in enumerate(decisions) if "rim_xy" in v),None)
    receipt=run_receipt(label)
    path=folder/"episode.hdf5"
    report=dict(label=label,shape=spec["bottle_shape"],seed=spec["seed"],receipt=receipt,
                manifest_sha256=sha(STUDY/(label+".json")),recording_sha256=sha(path),
                checkpoint_sha256=WEIGHTS,physical_lift=m["grasp_verified"])
    if start is None:
        return dict(report,eligible=False,reason="No visually confirmed lift")
    stop = next((i for i in range(start,len(decisions)) if decisions[i]["stop_latched"] is not None),len(decisions)-1)
    net=GainModel().eval()
    saved=torch.load(spec["shape_policy"],map_location="cpu",weights_only=False)
    net.load_state_dict(saved["transport"]["level"])
    xy=np.array(decisions[start]["rim_xy"])
    table=saved["dagger_grasp"]["table_z"]
    rows=decisions[start:stop+1]
    angle=np.array([v["tilt_deg"] for v in rows])
    raw={}; prob={}; images={}; details={}
    with h5py.File(path) as f:
        assert f.attrs["status"]=="complete"
        d=f["data/demo_0"]
        ts=d["time"][:]
        assert len(ts)==len(decisions) and np.max(np.abs(ts-np.array([v["t"] for v in decisions])))<.0001
        t=ts[start:stop+1]
        levels=d["ground_truth/cup_ml"][:]
        base=levels[0]
        assert abs(base-spec["cup_initial_ml"])<m["spill"]["particle_quantum_ml"]+.00001
        truth=levels[start-1:stop]-base
        poses=[]
        for cam in CAMS:
            check=np.abs(d["obs/"+cam+"_time"][:]-ts).max()
            assert check<.0001
            matrix=d["obs/"+cam+"_world_T_camera"][start]
            poses.append(matrix[:3,3])
            cal=calibration(matrix,spec["cup_detail_resolution"],spec["cup_detail_focal_m"],spec["declared_cup_geometry"],table)
            image=d["obs/"+cam+"_image"]
            initial=level_image(image[0],xy,cal)
            current=np.stack([level_image(image[i],xy,cal) for i in range(start,stop+1)])
            images[cam]=np.concatenate(([initial],current))
            with torch.inference_mode():
                initial_tensor=torch.from_numpy(initial.copy())[None]
                predictions=torch.cat([net(initial_tensor.expand(len(batch),-1,-1,-1),batch) for batch in torch.from_numpy(current).split(48)])
                raw[cam]=predictions[:,0].numpy()*6.
                prob[cam]=predictions[:,1].sigmoid().numpy()
            details[cam]=dict(max_time_skew_s=float(check),eye_m=matrix[:3,3].tolist())
        assert np.linalg.norm(poses[0]-poses[1])>.85 and abs(poses[0][2]-poses[1][2])<1e-6
        raw["fusion"]=(raw[CAMS[0]]+raw[CAMS[1]])/2
        prob["fusion"]=(prob[CAMS[0]]+prob[CAMS[1]])/2
        scores={}; smoothed={}
        for name in raw:
            signal,call=monitor(raw[name],prob[name],angle)
            scores[name]=metrics(t,truth,signal,call)
            smoothed[name]=signal
        replay_error=float(np.max(np.abs(smoothed[CAMS[0]]-[v["gain_ml"] for v in rows])))
        assert replay_error<.005, replay_error
        actual_brake=decisions[stop]["stop_latched"]
        if actual_brake=="visual_cup_gain":
            assert abs(scores[CAMS[0]]["brake_s"]-t[-1])<.001
        two=first_index(truth>=2)
        report.update(eligible=two is not None,first_2ml_s=None if two is None else float(t[two]),actual_brake_reason=actual_brake,
            last_scored_s=float(t[-1]),actual_brake_s=float(t[-1]) if actual_brake else None,
            actual_brake_delay_s=float(t[-1]-t[two]) if actual_brake and two is not None else None,
            actual_gain_at_brake_ml=float(truth[-1]) if actual_brake else None,final_gain_ml=float(levels[-1]-base),
            spill_ml=max(m["spill"]["ever_table_ml"],m["spill"]["final_outside_ml"]),
            primary_replay_max_difference_ml=replay_error,cameras=details,scores=scores)
        with (DEST/(label+"-crops.npz")).open("xb") as out:
            np.savez_compressed(out,time=t,truth=truth,angle=angle,**images,**{"gain_"+k:v for k,v in smoothed.items()})
    return report


def gate(reports):
    if not all(r["eligible"] for r in reports):
        return dict(helped=False,reason="No matched wet transfer on one or more layouts")
    candidates={}
    for name in ("cup_detail","opposite_detail","fusion"):
        rows=[r["scores"][name] for r in reports]
        # Right-censor an absent call at the actual end of frozen control; track misses separately.
        delay=[max(0.,(row["brake_s"] if row["brake_s"] is not None else r["last_scored_s"])-r["first_2ml_s"])
               for r,row in zip(reports,rows)]
        candidates[name]=dict(early_mae_ml=float(np.mean([r["early_mae_ml"] for r in rows])),
            premature=sum(r["premature_brake"] for r in rows),missed=sum(r["missed_brake"] for r in rows),
            mean_censored_brake_delay_s=float(np.mean(delay)))
    base=candidates["cup_detail"]
    passed=[]
    for n in ("opposite_detail","fusion"):
        v=candidates[n]
        if v["premature"] <= base["premature"] and (v["early_mae_ml"] < base["early_mae_ml"] or
              (v["missed"]<=base["missed"] and v["mean_censored_brake_delay_s"] < base["mean_censored_brake_delay_s"])):
            passed.append(n)
    return dict(helped=bool(passed),qualifying=passed,comparison=candidates)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("labels",nargs="*")
    args=p.parse_args()
    torch.set_num_threads(2)
    labels=args.labels or [f"viewpair-frozen-{i:02}" for i in CASES]
    for label in labels:
        target=DEST/(label+"-score.json")
        if not target.exists():write(target,score(label))
    reports=[read(DEST/(f"viewpair-frozen-{i:02}-score.json")) for i in CASES
             if (DEST/(f"viewpair-frozen-{i:02}-score.json")).exists()]
    if len(reports)==2:
        result=gate(reports)
        write(DEST/"comparison.json",dict(gate=result,trials=reports))
        print(json.dumps(result))

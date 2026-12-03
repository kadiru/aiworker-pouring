"""Seal matched layouts and score the first 2 mL using recorded physics only."""
import argparse
import json
import math
from pathlib import Path
import random
import subprocess
import sys

from shape_dagger_study import ROOT, HOST, STUDY, SANDBOX, read, sha, write
from summarize_dagger_study import run_receipt, transport_measurements


def inputs(revision):
    src = "transport-src" if revision == 1 else f"transport-src-v{revision}"
    return src, STUDY/"transport-v1"


def seal(revision):
    src, weights = inputs(revision)
    parent = read(STUDY/"dagger-1-test-0.json")
    files = {p:v for p,v in parent["files"].items() if "/dagger-src/" not in p and "/dagger-v1/" not in p}
    for p in (STUDY/src).glob("*.py"):
        files[str(SANDBOX/src/p.name)] = sha(p)
    for name in ("pour_dagger_grasp.py","pour_shape_policy.py"):
        assert sha(STUDY/src/name) == parent["files"][str(SANDBOX/"dagger-src"/name)]
    fit = read(weights/"fit.json")
    for arch in ("flat","routed"):
        checkpoint = weights/(arch+".pt")
        assert fit["architectures"][arch]["checkpoint_sha256"] == sha(checkpoint)
        files[str(SANDBOX/weights.name/checkpoint.name)] = sha(checkpoint)
    base = [c for c in read(STUDY/"placements.json")["cases"] if c["study_split"]=="test"]
    record = []
    rng = random.Random(740391+revision)
    for split, indices in (("dev",[4,3]),("test",range(12))):
        for i, index in enumerate(indices):
            spec = dict(base[index])
            spec["cup_world"] = [spec["cup_world"][0]+rng.uniform(-.012,.012),
                                 spec["cup_world"][1]+rng.uniform(-.010,.010),spec["cup_world"][2]]
            spec["source_xy"] = [v+rng.uniform(-.010,.010) for v in spec["source_xy"]]
            spec.update(study_split="transport_"+split,seed=740391+1000*revision+100*(split=="test")+i,
                        policy_family="shape_transport",grasp_deadline=8.2,max_seconds=29.,record_shape_wrench=False)
            label = f"transport-v{revision}-{split}-{i}"
            trip = []
            for arch in (("flat","routed") if i%2==0 else ("routed","flat")):
                trip.append(dict(spec,name=label+"-"+arch,shape_policy=str(SANDBOX/weights.name/(arch+".pt"))))
            path = STUDY/(label+".json")
            write(path,dict(run_authorized=True,files=files,cases=trip))
            record.append(dict(label=label,manifest_sha256=sha(path),order=[v["name"] for v in trip],
                cup_world=spec["cup_world"],source_xy=spec["source_xy"],seed=spec["seed"],
                shape=spec["bottle_shape"],swapped=spec["swapped"],source_ml=spec["initial_ml"],
                initial_cup_ml=spec["cup_initial_ml"]))
    write(weights/f"registration-{revision}.json",dict(files=files,placements=record,
          scoring="At least five consecutive above-rim 20 Hz samples before first positive gain, continued lip containment through 2 mL, at least 80% bilateral samples, at least 2 mL retained, independently verified grasp. Strict requires zero lost particles."))


def score(folder, spec, arch):
    samples = read(folder/"samples.json")
    decisions = read(folder/"policy-decisions.json")
    metrics = read(folder/"metrics.json")
    assert len(samples)==len(decisions) and not metrics["policy"]["teacher_fallback"]
    assert not metrics["scene"]["bottle_kinematic"] and not metrics["scene"]["bottle_attachment_joints"]
    quantum = metrics["spill"]["particle_quantum_ml"]
    baseline = samples[0]["cup_ml"]
    assert abs(baseline-spec["cup_initial_ml"]) <= quantum
    gains = [v["cup_ml"]-baseline for v in samples]
    cup = spec["cup_world"]
    rim = spec["declared_cup_geometry"]
    lip = spec["declared_bottle_geometry"]["lip_height_m"]
    inside = []
    for r in samples:
        x,y,z,w = r["bottle_quat_xyzw"]
        px,py,pz = r["bottle_pose_xyz"]
        dx=px+lip*2*(x*z+w*y)-cup[0]
        dy=py+lip*2*(y*z-w*x)-cup[1]
        high=pz+lip*(1-2*(x*x+y*y)) > cup[2]+rim["rim_z_m"]
        inside.append(high and math.hypot(dx,dy)<=rim["rim_radius_m"] and r["bottle_base_height_m"]>.025)
    first_drop = next((i for i,v in enumerate(gains) if v>=quantum/2),None)
    two = next((i for i,v in enumerate(gains) if v>=2),None)
    lift_time = next((r["t"] for r in decisions if r.get("visual_lift_confirmed")), None)
    aligned, contact = False, 0.
    if two is not None and first_drop is not None and first_drop>=5:
        interval = samples[first_drop-5:two+1]
        aligned = bool(interval[0]["grasp_verified"] and lift_time is not None
                       and lift_time <= interval[0]["t"] and all(inside[first_drop-5:two+1]))
        contact = sum(bool(r["both_fingers"]) for r in interval)/len(interval)
    spilled = round(max(metrics["spill"]["final_outside_ml"],metrics["spill"]["ever_table_ml"])/quantum)
    verified = metrics["grasp_verified"] and lift_time is not None
    qualified = bool(verified and aligned and contact>=.8 and gains[-1]>=2.)
    finish = decisions[-1].get("stop_latched")
    confirmed = next((i for i,v in enumerate(decisions) if v.get("stop_latched")=="visual_cup_gain"),None)
    truth_at_call = None if confirmed is None else gains[max(0,confirmed-1)]
    return dict(name=spec["name"],arch=arch,shape=spec["bottle_shape"],swapped=spec["swapped"],
        source_ml=spec["initial_ml"],physical_and_visual_grasp=verified,
        held_lip_over_rim=transport_measurements(samples,spec)["held_lip_over_rim"],
        continuous_rim=aligned,bilateral_fraction_to_2ml=contact,final_gain_ml=gains[-1],
        peak_gain_ml=max(gains),first_drop_s=None if first_drop is None else samples[first_drop]["t"],
        first_2ml_s=None if two is None else samples[two]["t"],visual_call_actual_gain_ml=truth_at_call,
        spill_particles=spilled,spill_ml=spilled*quantum,transport_success=qualified,
        accepted_with_two=qualified and spilled<=2,strict=qualified and spilled==0,
        termination=finish,finished=metrics["policy"]["done"],final_tilt_deg=samples[-1]["bottle_tilt_deg"],
        recording_sha256=sha(folder/"episode.hdf5"),checkpoint_sha256=metrics["policy"]["checkpoint_sha256"])


def run(split, revision):
    _, weights = inputs(revision)
    registration = read(weights/f"registration-{revision}.json")
    cases, receipts = [], []
    for pair in [r for r in registration["placements"] if f"-{split}-" in r["label"]]:
        label=pair["label"]
        path=STUDY/(label+".json")
        assert sha(path)==pair["manifest_sha256"]
        manifest=read(path)
        if not (ROOT/label/"completion.json").exists():
            subprocess.run([sys.executable,str(ROOT/"run_transport_4090.py"),"--gpu","4090",
                "--bottle-physics","--shape-batch",path.name,"--label",label,"--helper","shape_robot_batch.py",
                "--seconds","4400","--minimum-free-gib","4"],check=True)
        receipts.append(run_receipt(label))
        by_name={s["name"]:s for s in manifest["cases"]}
        folders={read(p)["name"]:p.parent for p in (HOST/"outputs"/"shape-flow-v1"/label).glob("*/*/parameters.json")}
        assert set(folders)==set(by_name)
        for name,spec in by_name.items():
            folder=folders[name]
            actual=read(folder/"parameters.json")
            assert all(actual[k]==v for k,v in spec.items()) and not (folder/"episode.partial.hdf5").exists()
            result=score(folder,spec,Path(spec["shape_policy"]).stem)
            assert result["checkpoint_sha256"]==manifest["files"][spec["shape_policy"]]
            cases.append(result)
        print(label,[(r["arch"],round(r["final_gain_ml"],2),r["spill_particles"],r["strict"]) for r in cases[-2:]],flush=True)
    counts={}
    for arch in ("flat","routed"):
        group=[r for r in cases if r["arch"]==arch]
        counts[arch]=dict(trials=len(group),grasps=sum(r["physical_and_visual_grasp"] for r in group),
            ever_over_rim=sum(r["held_lip_over_rim"] for r in group),reached_2ml=sum(r["first_2ml_s"] is not None for r in group),
            continuous_held_transfer=sum(r["transport_success"] for r in group),strict=sum(r["strict"] for r in group),
            accepted_with_two=sum(r["accepted_with_two"] for r in group),lost_particles=sum(r["spill_particles"] for r in group),
            visual_confirmations=sum(r["visual_call_actual_gain_ml"] is not None for r in group),
            supported_visual_confirmations=sum((r["visual_call_actual_gain_ml"] or 0)>=2 for r in group))
    write(weights/f"{split}-{revision}.json",dict(scope="Isaac Sim first 2 mL transport skill",counts=counts,cases=cases,receipts=receipts))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["seal","dev","test"])
    parser.add_argument("revision",type=int)
    args=parser.parse_args()
    if args.command=="seal":seal(args.revision)
    else:run(args.command,args.revision)


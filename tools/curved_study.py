"""Register 30 curved-bottle demonstrations and separate RGB transport tests."""
import argparse
import random
import subprocess
import sys
import time

from shape_dagger_study import HOST, ROOT, SANDBOX, STUDY, read, sha, write
from summarize_dagger_study import run_receipt
from transport_study import score

DEST = STUDY / "curves-v1"
SRC = STUDY / "curves-src"
TEST_NAMES = ["bottom_curve_02", "top_curve_04", "double_curve_06",
              "bottom_curve_09", "top_curve_07", "double_curve_03", "hourglass"]


def catalog():
    import torch
    sys.path.insert(0, str(SRC))
    from pour_bottle_geometry import CURVED_PROFILES, declared_geometry
    from pour_wide_grip import GraspRanker, HEIGHTS, candidate_features

    path = STUDY / "widegrip-v1/chained.pt"
    model = GraspRanker().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["rank"])
    rows = read(DEST / "screen.json")["rows"] + read(DEST / "hourglass-screen.json")["rows"]
    shapes = {}
    for name in [*CURVED_PROFILES, "hourglass"]:
        geometry = declared_geometry(dict(bottle=True, bottle_shape=name))
        clear = [r["z_mm"] for r in rows if r["shape"] == name and r["clear"]]
        assert clear
        with torch.no_grad():
            scores = model(torch.tensor(candidate_features(geometry))).sigmoid().prod(dim=1).tolist()
        ranked = sorted(zip(scores, HEIGHTS), reverse=True)
        proposed = round(1000 * model.select(geometry))
        selected = next(round(z*1000) for _,z in ranked if round(z*1000) in clear)
        shapes[name] = dict(geometry=geometry, clear_mm=clear, raw_proposal_mm=proposed,
                            grasp_mm=selected)
    write(DEST / "catalog.json", dict(rank_sha256=sha(path), shapes=shapes))


def preflight():
    sys.path.insert(0,str(SRC))
    from check_workspace_clearance import geometry
    from robot_pour import build_path
    from pour_bottle_geometry import declared_geometry
    stage,_,_=geometry()
    results=[]
    for entry in read(DEST/"placements.json"):
        s=entry["spec"]
        assert s["declared_bottle_geometry"]==declared_geometry(s),s["name"]
        if entry["split"]=="train":
            try:
                _,_,tilt=build_path(stage,s)
                results.append(dict(name=s["name"],reachable=True,tilt_waypoints=len(tilt)))
            except ValueError as error:
                results.append(dict(name=s["name"],reachable=False,error=str(error)))
    write(DEST/"approach-check.json",results)
    print("Teacher IK paths",sum(v["reachable"] for v in results),"/",len(results))


def register():
    shapes = read(DEST / "catalog.json")["shapes"]
    rng = random.Random(633140)
    rows = []
    for split,names in (("train", [n for n in shapes if n != "hourglass"]), ("test", TEST_NAMES)):
        for i,name in enumerate(names):
            swapped = bool(i%2)
            base = read(STUDY / f"widegrip-demo-{2 if swapped else 0}.json")["cases"][0]
            c = dict(base)
            label = f"curves-{split}-{i:02}"
            c.update(name=label, seed=633140+i+1000*(split=="test"), bottle_shape=name,
                     bottle_height_scale=1., bottle_diameter_scale=1.,
                     declared_bottle_geometry=shapes[name]["geometry"], initial_ml=(45.,65.,80.)[i%3],
                     cup_world=[.508+rng.uniform(-.012,.012), -.202+rng.uniform(-.010,.010),1.04],
                     source_xy=[(.122 if swapped else -.122)+rng.uniform(-.006,.006),rng.uniform(-.01,.01)],
                     swapped=swapped, max_seconds=16. if split=="train" else 29.,
                     state_only_teacher=split=="train", record_cameras=split=="test",
                     record_surface_diagnostics=False, record_particle_diagnostics=False,
                     grasp_deadline=8.2, study_split="demo" if split=="train" else "curves_test")
            if split=="train":
                c["teacher_grasp_height_m"]=shapes[name]["grasp_mm"]/1000
            else:
                c.pop("teacher_grasp_height_m")
                c.update(policy_family="curved_transport",shape_policy=str(SANDBOX/DEST.name/"transport.pt"))
            rows.append(dict(split=split, spec=c))
    assert len(set(r["spec"]["seed"] for r in rows))==37
    write(DEST/"placements.json", rows)


def seal(split):
    parent = read(STUDY / "widegrip-demo-0.json")
    files = {k:v for k,v in parent["files"].items() if "/widegrip-src/" not in k}
    runtime = SRC if split=="train" else STUDY/"curves-student-src"
    for p in runtime.glob("*.py"):
        files[str(SANDBOX/runtime.name/p.name)] = sha(p)
    if split=="test":
        files[str(SANDBOX/DEST.name/"transport.pt")]=sha(DEST/"transport.pt")
    for row in read(DEST/"placements.json"):
        if row["split"]==split:
            c=row["spec"]
            assert c["checkpoint"] in files
            write(STUDY/(c["name"]+".json"),dict(run_authorized=True, files=files, cases=[c]))


def run(split,start,stop):
    records=[]
    for i in range(start,stop):
        label=f"curves-{split}-{i:02}"
        plan=STUDY/(label+".json")
        expected,=read(plan)["cases"]
        if not (ROOT/label/"completion.json").exists():
            device = "GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4"
            while device in subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                                      "--format=csv,noheader"],text=True).splitlines():
                time.sleep(30)
            subprocess.run([sys.executable,str(ROOT/"run_curves_4090.py"),"--gpu","4090","--bottle-physics",
                "--shape-batch",plan.name,"--label",label,"--helper","shape_robot_batch.py","--seconds","2000",
                "--minimum-free-gib","4"],check=True)
        receipt=run_receipt(label)
        metric,=(HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json")
        folder=metric.parent
        spec=read(folder/"parameters.json")
        assert all(spec[k]==v for k,v in expected.items())
        m=read(metric)
        assert m["policy"]["teacher_fallback"]==(split!="test")
        assert not m["scene"]["bottle_kinematic"] and not m["scene"]["bottle_attachment_joints"]
        if split=="test":
            result=score(folder,spec,"chained")
            assert result["checkpoint_sha256"]==read(plan)["files"][spec["shape_policy"]]
        else:
            samples=read(folder/"samples.json")
            result=dict(shape=spec["bottle_shape"], physical_and_visual_grasp=None, physical_lift=m["grasp_verified"],
                        peak_gain_ml=max(s["cup_ml"] for s in samples)-samples[0]["cup_ml"],
                        spill_particles=round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/m["spill"]["particle_quantum_ml"]),
                        states=len(samples),samples_sha256=sha(folder/"samples.json"))
        records.append(dict(**result,receipt=receipt,manifest_sha256=sha(plan)))
        print(label,spec["bottle_shape"],"lift",m["grasp_verified"],"peak gain",round(result["peak_gain_ml"],2),"spill",result["spill_particles"],flush=True)
    if split in ("train","test") and start==0 and stop==(30 if split=="train" else len(TEST_NAMES)):
        write(DEST/(split+"-outcomes.json"),records)
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["catalog","register","preflight","seal","run"])
    parser.add_argument("split",nargs="?",choices=["train","test"])
    parser.add_argument("start",type=int,nargs="?",default=0)
    parser.add_argument("stop",type=int,nargs="?")
    args=parser.parse_args()
    if args.action=="catalog":catalog()
    elif args.action=="register":register()
    elif args.action=="preflight":preflight()
    elif args.action=="seal":seal(args.split)
    else:run(args.split,args.start,args.stop or (30 if args.split=="train" else len(TEST_NAMES)))

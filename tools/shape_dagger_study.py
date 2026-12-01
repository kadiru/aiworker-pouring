"""Seal, execute and score new paired layouts. The published development result gates evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
HOST=ROOT.parents[1]
STUDY=ROOT/"shape-flow-v1"
DEST=STUDY/"dagger-v1"
SANDBOX=Path("/workspace")/STUDY.relative_to(HOST)


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    with path.open("x") as f:json.dump(data,f,indent=2)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def seal(revision):
    cases=[s for s in read(STUDY/"placements.json")["cases"] if s["study_split"]=="test"]
    plan=read(STUDY/"evaluation-0.json")
    files={p:d for p,d in plan["files"].items() if "/student-src/" not in p and "/fit-v1/" not in p}
    for p in sorted((STUDY/"dagger-src").glob("*.py")):
        files[str(SANDBOX/"dagger-src"/p.name)]=sha(p)
    for arch in ("flat","routed"):
        checkpoint=DEST/(arch+".pt")
        files[str(SANDBOX/"dagger-v1"/checkpoint.name)]=sha(checkpoint)
    rng=random.Random(908133+revision)
    for split,items in (("dev",[cases[i] for i in (0,3,5,6,1,7)]),("test",cases)):
        for i,base in enumerate(items):
            spec=dict(base)
            spec["cup_world"]=[base["cup_world"][0]+rng.uniform(-.014,.014),base["cup_world"][1]+rng.uniform(-.012,.012),base["cup_world"][2]]
            spec["source_xy"]=[v+rng.uniform(-.012,.012) for v in base["source_xy"]]
            spec["seed"]=908133+500*revision+100*(split=="test")+i
            spec["study_split"]="grasp_development" if split=="dev" else "dagger_full_test"
            spec["grasp_deadline"]=8.2
            if split=="dev":spec["max_seconds"]=8.3
            pair=[]
            for arch in (("flat","routed") if i%2==0 else ("routed","flat")):
                pair.append(dict(spec,policy_family="shape_imitation",shape_policy=str(SANDBOX/"dagger-v1"/(arch+".pt")),
                    name=f"SA_A_dagger_{revision}_{split}_{i}_{arch}",record_shape_wrench=False))
            write(STUDY/f"dagger-{revision}-{split}-{i}.json",dict(run_authorized=True,cases=pair,files=files))


def run(split,revision):
    from score_shape_policies import score
    devfile=DEST/f"dev-{revision}.json"
    if split=="test":
        dev=read(devfile)
        if not dev["all_passed"] or len(dev["cases"])!=12:
            print("Full evaluation withheld by development gate.",flush=True)
            return
    results=[]
    for i in range(6 if split=="dev" else 12):
        label=f"dagger-{revision}-{split}-{i}"
        manifest=read(STUDY/(label+".json"))
        receipt=ROOT/label/"completion.json"
        if not receipt.exists():
            subprocess.run([sys.executable,str(ROOT/"run_dagger_4090.py"),"--gpu","4090","--bottle-physics",
                "--shape-batch",label+".json","--label",label,"--helper","shape_robot_batch.py",
                "--seconds","5000","--minimum-free-gib","1"],check=True)
        result=read(receipt)
        assert result["state"]["ExitCode"]==0 and result["stop_reason"] is None
        dirs=sorted(p.parent for p in (HOST/"outputs"/"shape-flow-v1"/label).glob("*/*/metrics.json"))
        assert len(dirs)==2
        for p in dirs:
            s=read(p/"parameters.json")
            expected=next(x for x in manifest["cases"] if x["name"]==s["name"])
            assert all(s[k]==v for k,v in expected.items()) and (p/"episode.hdf5").is_file()
            m=read(p/"metrics.json")
            d=read(p/"policy-decisions.json")
            lift=next((r["t"] for r in d if r.get("visual_lift_confirmed")),None)
            stop=next((r["t"] for r in d if r.get("stop_latched")),None)
            arch=Path(s["shape_policy"]).stem
            assert m["policy"]["checkpoint_sha256"]==manifest["files"][s["shape_policy"]]
            row=score(p) if split=="test" else {}
            row.update(name=s["name"],arch=arch,shape=s["bottle_shape"],swap=s["swapped"],
                physics_lift=m["grasp_verified"],visual_lift_s=lift,stop_time_s=stop,
                premature_stop=stop is not None and (lift is None or stop<=lift),last_stage=d[-1]["mode"],
                spill_particles=round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/m["spill"]["particle_quantum_ml"]),
                checkpoint_sha256=m["policy"]["checkpoint_sha256"],manifest_sha256=sha(STUDY/(label+".json")),
                recording_sha256=sha(p/"episode.hdf5"),finished_utc=result["state"]["FinishedAt"])
            results.append(row)
        print(label,[(r["arch"],r["physics_lift"],r["visual_lift_s"],r.get("accepted")) for r in results[-2:]],flush=True)
    passed=all(r["physics_lift"] and r["visual_lift_s"] is not None and not r["premature_stop"] for r in results)
    write(DEST/f"{split}-{revision}.json",dict(split=split,revision=revision,all_passed=passed if split=="dev" else all(r["accepted"] for r in results),cases=results))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("seal","dev","test"))
    parser.add_argument("revision",type=int)
    a=parser.parse_args()
    if a.action=="seal":seal(a.revision)
    else:run(a.action,a.revision)

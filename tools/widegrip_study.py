"""Register wide-base teacher collection and paired unseen-geometry trials on the 4090."""
import argparse
import random
import subprocess
import sys

from shape_dagger_study import ROOT, HOST, STUDY, SANDBOX, read, write, sha
from summarize_dagger_study import run_receipt

SRC = STUDY / "widegrip-src"
DEST = STUDY / "widegrip-v1"
sys.path.insert(0,str(SRC))
from pour_bottle_geometry import declared_geometry


def fixtures():
    old=[s for s in read(STUDY/"placements.json")["cases"] if s["study_split"]=="test"]
    # Only the decanter plus historical bottles supply training examples. Keep all pears unseen.
    demos=[("decanter",1.,100,False),("decanter",1.,112,False),
           ("decanter",.97,94,True),("decanter",1.035,106,True),
           ("decanter",.97,106,False),("decanter",1.035,112,False),
           ("decanter",1.,94,True),("decanter",1.,106,True)]
    tests=[(shape,h,None,swapped) for shape,h in (("straight",.925),("decanter",1.015),("pear",1.)) for swapped in (False,True)]
    rng=random.Random(627140)
    entries=[]
    for split,grid in (("demo",demos),("test",tests+tests)):
        for i,(shape,h,grip,swapped) in enumerate(grid):
            goal_swapped = not swapped if split=="test" and i>=len(tests) else swapped
            s=dict(old[int(goal_swapped)])
            s.update(bottle_shape=shape,bottle_height_scale=h,bottle_diameter_scale=1.,wide_grasp_study=True,
                     study_split=split if split=="demo" else "widegrip_test",policy_family="shape_demo" if grip else "shape_imitation",
                     seed=627140+i+100*(split=="test"),swapped=swapped,grasp_deadline=7.5,
                     record_sleep_diagnostics=False,record_shape_wrench=False,max_seconds=37.,expert_slow_rate_deg_s=14.)
            s["cup_world"]=[.512+rng.uniform(-.018,.018),-.202+rng.uniform(-.015,.015),1.04]
            s["source_xy"]=[(.127 if swapped else -.127)+rng.uniform(-.008,.008),rng.uniform(-.018,.018)]
            s["declared_bottle_geometry"]=declared_geometry(s)
            if grip is not None: s["teacher_grasp_height_m"]=grip/1000
            entries.append(dict(split=split,index=i,spec=s))
    return entries


def seal(split):
    source=read(STUDY/"transport-v1-test-0.json")
    files={k:v for k,v in source["files"].items() if "/transport-src/" not in k and "/transport-v1/" not in k}
    teacher=split in ("demo","feedback")
    runtime = SRC if split=="demo" else STUDY/("widegrip-feedback-src" if teacher else "widegrip-eval-src")
    for p in runtime.glob("*.py"):
        files[str(SANDBOX/runtime.name/p.name)]=sha(p)
    if not teacher:
        for name in ("chained","unified"):
            p=DEST/(name+".pt")
            files[str(SANDBOX/DEST.name/p.name)]=sha(p)
    rows = read(DEST/"fixtures.json")
    if split == "test" and (DEST/"additional-fixtures.json").is_file():
        rows += read(DEST/"additional-fixtures.json")
    if split=="feedback":
        demos=[r["spec"] for r in rows if r["split"]=="demo"]
        addition=[]
        for i,(index,grip) in enumerate(((0,.100),(2,.100),(5,.106),(6,.100))):
            s=dict(demos[index],teacher_grasp_height_m=grip,feedback_demonstration=True,max_seconds=44.,seed=628100+i)
            s["cup_world"]=[s["cup_world"][0]+.006,s["cup_world"][1]-.008,s["cup_world"][2]]
            s["source_xy"]=[s["source_xy"][0]+.005,s["source_xy"][1]-.004]
            addition.append(dict(split=split,index=i,spec=s))
        rows=addition
    if split=="pilot":
        s=dict(next(row["spec"] for row in rows if row["split"]=="demo"))
        s.pop("teacher_grasp_height_m")
        s.update(study_split="widegrip_pilot",seed=628001,cup_world=[.512,-.195,1.04],source_xy=[-.125,.008])
        rows=[dict(spec=s,index=0,split=split)]
    for row in rows:
        if row["split"]!=split:continue
        i=row["index"];s=row["spec"]
        label=f"widegrip-{split}-{i}"
        cases=[]
        if teacher:
            cases=[dict(s,name=label)]
        else:
            for arch in (("chained","unified") if i%2==0 else ("unified","chained")):
                cases.append(dict(s,name=label+"-"+arch,policy_family="widegrip_policy",shape_policy=str(SANDBOX/DEST.name/(arch+".pt"))))
        write(STUDY/(label+".json"),dict(run_authorized=True,files=files,cases=cases))


def seal_portable(start, stop):
    original = STUDY / "widegrip-eval-src"
    portable = STUDY / "widegrip-eval-portable-src"
    for i in range(start, stop):
        plan = read(STUDY / f"widegrip-test-{i}.json")
        files = {}
        for key, digest in plan["files"].items():
            prefix = str(SANDBOX / original.name) + "/"
            if key.startswith(prefix):
                name = key[len(prefix):]
                assert sha(original / name) == digest
                replacement = sha(portable / name)
                assert name == "pour_bottle_geometry.py" or replacement == digest
                files[str(SANDBOX / portable.name / name)] = replacement
            else:
                files[key] = digest
        write(STUDY / f"widegrip-portable-{i}.json", dict(plan, files=files))


def run(split,start,stop):
    for i in range(start,stop):
        label=f"widegrip-{split}-{i}"
        if not (ROOT/label/"completion.json").is_file():
            subprocess.run([sys.executable,str(ROOT/"run_widegrip_4090.py"),"--gpu","4090","--bottle-physics",
                "--shape-batch",label+".json","--label",label,"--helper","shape_robot_batch.py",
                "--seconds","3800","--minimum-free-gib","4"],check=True)
        run_receipt(label)
        expected=read(STUDY/(label+".json"))["cases"]
        folders=list((HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json"))
        assert len(folders)==len(expected), label
        for p in folders:
            s=read(p.parent/"parameters.json");m=read(p);r=read(p.parent/"samples.json")
            registered=next(x for x in expected if x["name"]==s["name"])
            assert all(s[k]==v for k,v in registered.items()) and (p.parent/"episode.hdf5").is_file()
            print(s["name"],"grasp",m["grasp_verified"],"cup gain",round(r[-1]["cup_ml"]-r[0]["cup_ml"],2),
                  "spill",round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/m["spill"]["particle_quantum_ml"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["register","seal","run"])
    parser.add_argument("split",choices=["demo","feedback","pilot","test","portable"])
    parser.add_argument("start",type=int,nargs="?",default=0)
    parser.add_argument("stop",type=int,nargs="?")
    args=parser.parse_args()
    if args.action=="register":write(DEST/"fixtures.json",fixtures())
    elif args.action=="seal" and args.split=="portable":seal_portable(args.start, args.stop or 12)
    elif args.action=="seal":seal(args.split)
    else:run(args.split,args.start,args.stop if args.stop is not None else (8 if args.split=="demo" else 12))

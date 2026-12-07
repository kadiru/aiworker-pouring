"""Run all three matched repairs before admitting four new autonomous layouts."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from shape_dagger_study import HOST, ROOT, SANDBOX, STUDY, read, sha, write
from summarize_dagger_study import run_receipt
from transport_study import score

FROZEN = "f26bb709ae82eb1b80cd931ec06ffe164835afe0b17352f516af919e8bb00dd9"
TARGETS = ("06-0", "02-1", "06-1")
FRESH = ("02-0", "06-1", "06-0", "02-1")


def prepare(revision, offset):
    src = f"outline-v{revision}-src"
    dest = STUDY/f"outline-v{revision}"
    dest.mkdir(exist_ok=True)
    assert sha(STUDY/"viewpair-v1/paired.pt")==FROZEN
    registration = []
    for split, cases in (("target", TARGETS), ("fresh", FRESH)):
        for index, parent in enumerate(cases):
            parent_label = f"outline-v5-fresh-{parent}" if revision>=6 else f"viewpair-fresh-{parent}"
            manifest = read(STUDY/(parent_label+".json"))
            case, = manifest["cases"]
            label = f"outline-v{revision}-{split}-{parent}"
            if revision>=6:
                spec = dict(case, name=label)
                repair = dict(case["outline_lift_transport"], verified_search=True)
                if case["bottle_shape"]=="hourglass":
                    repair["clear_return"]=True
                spec["outline_lift_transport"]=repair
            else:
                spec = dict(case,name=label,outline_lift_transport={"pour_offset_xy_m":list(offset)},
                            record_particle_diagnostics=True)
                if revision>=2:
                    spec["outline_lift_transport"]["flow_pacing"]=True
                if revision>=3:
                    if case["bottle_shape"]=="hourglass":
                        spec["outline_lift_transport"]["rim_clearance"]=True
                        if revision==4:
                            spec["outline_lift_transport"]["track_mouth"]=True
                        if revision>=5:
                            spec["outline_lift_transport"]["wrist_roll_deg"]=25.
                    else:
                        # Keep the prior spill-free Double 06 motion for this shape.
                        spec["outline_lift_transport"]["pour_offset_xy_m"]=[.003,-.005]
            if split=="fresh":
                if revision>=6:
                    spec["seed"]=826201+(revision-6)*4+index
                    dx,dy=((-.010,.007),(.008,.011),(-.008,-.006),(.012,-.008))[index]
                else:
                    spec["seed"]=825201+index
                    dx,dy=((.007,.009),(-.011,-.006),(.009,-.010),(-.008,.012))[index]
                spec["cup_world"]=[case["cup_world"][0]+dx,case["cup_world"][1]+dy,case["cup_world"][2]]
                spec["source_xy"]=[case["source_xy"][0]+dy,case["source_xy"][1]-dx]
            parent_src="outline-v5-src" if revision>=6 else "viewpair-live-src"
            files={k:v for k,v in manifest["files"].items() if f"/{parent_src}/" not in k}
            assert files[spec["shape_policy"]]==FROZEN
            files.update({str(SANDBOX/src/p.name):sha(p) for p in (STUDY/src).glob("*.py")})
            path=STUDY/(label+".json")
            contents=dict(run_authorized=True,files=files,cases=[spec])
            if path.exists():
                assert read(path)==contents
            else:
                write(path,contents)
            registration.append(dict(split=split,label=label,parent=parent_label if revision>=6 else parent,
                                     manifest_sha256=sha(path)))
    path=dest/"registration.json"
    if path.exists():
        assert read(path)==registration
    else:
        write(path,registration)
    return dest,registration


def run(item, attempt=None):
    name=item["label"]
    attempt=attempt or name
    manifest=STUDY/(name+".json")
    assert sha(manifest)==item["manifest_sha256"]
    if not (ROOT/attempt/"completion.json").exists():
        gpu="GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4"
        while gpu in subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines():
            time.sleep(20)
        guard = "outline_sealed_guard.py" if int(name.split("-")[1][1:])>=6 else "outline_guard.py"
        subprocess.run([sys.executable,str(ROOT/guard),"--gpu","4090","--label",attempt,
                        "--helper","shape_robot_batch.py","--bottle-physics","--shape-batch",manifest.name,
                        "--minimum-free-gib","4","--seconds","2200"],check=True)
    receipt=run_receipt(attempt)
    case,=read(manifest)["cases"]
    folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/attempt).glob("*/*/metrics.json")]
    spec=read(folder/"parameters.json")
    assert all(spec[k]==v for k,v in case.items())
    r=score(folder,case,"paired")
    assert r["checkpoint_sha256"]==FROZEN
    d=read(folder/"policy-decisions.json")
    m=read(folder/"metrics.json")
    r.update(seed=case["seed"],parent=item["parent"],manifest_sha256=sha(manifest),receipt=receipt,
             physical_lift=m["grasp_verified"],last_mode=d[-1]["mode"])
    r["pass"]=bool(r["accepted_with_two"] and r["finished"] and r["termination"]=="visual_cup_gain"
                   and r["visual_call_actual_gain_ml"]>=2.)
    print(name,r["pass"],r["final_gain_ml"],r["spill_particles"],r["termination"],flush=True)
    return r


def main():
    args=argparse.ArgumentParser()
    args.add_argument("revision",type=int)
    args.add_argument("--offset",nargs=2,type=float,default=[0.,-.011])
    a=args.parse_args()
    dest,items=prepare(a.revision,a.offset)
    for split in ("target","fresh"):
        rows=[run(i) for i in items if i["split"]==split]
        path=dest/(split+".json")
        if not path.exists():
            write(path,rows)
        else:
            assert read(path)==rows
        if split=="target" and not all(r["accepted_with_two"] for r in rows):
            return


if __name__=="__main__":main()

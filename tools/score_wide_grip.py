"""Audit matched wide-base tests using physical measurements withheld from both actors."""
import statistics

from score_shape_policies import score as full_score
from shape_dagger_study import ROOT, HOST, STUDY, SANDBOX, read, sha, write
from summarize_dagger_study import run_receipt

DEST=STUDY/"widegrip-v1"


def markers(rows, quantum):
    run=0
    stable=None
    first_two=None
    for i,s in enumerate(rows):
        held=s["both_fingers"] and s["bottle_base_height_m"]>.030 and abs(s["bottle_tilt_deg"])<15.
        run=run+1 if held else 0
        if run>=6 and stable is None:
            stable=i
        if first_two is None and s["cup_ml"]-rows[0]["cup_ml"]>=2.:
            first_two=i
    early_loss=None
    if first_two is not None:
        early_loss=round(max(max(s["ever_table_ml"],s["spilled_ml"]) for s in rows[:first_two+1])/quantum)
    return stable,first_two,early_loss


def grasp_height(row,hand):
    x,y,z,w=row["bottle_quat_xyzw"]
    up=(2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y))
    return 1000*sum(a*(b-c) for a,b,c in zip(up,hand,row["bottle_pose_xyz"]))


def audit():
    fit=read(DEST/"fit.json")
    tests=[];receipts=[];hashes=set()
    for i in range(12):
        label=f"widegrip-test-{i}"
        manifest=read(STUDY/(label+".json"))
        a,b=manifest["cases"]
        def fixture(s):return {k:v for k,v in s.items() if k not in ("name","shape_policy")}
        assert fixture(a)==fixture(b) and "teacher_grasp_height_m" not in a
        receipts.append(run_receipt(label))
        paths=list((HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json"))
        assert len(paths)==2
        for f in paths:
            p=f.parent
            spec=read(p/"parameters.json")
            expected=next(s for s in manifest["cases"] if s["name"]==spec["name"])
            assert all(spec[k]==v for k,v in expected.items())
            metric=read(f);r=full_score(p);d=read(p/"policy-decisions.json");rows=read(p/"samples.json")
            assert len(rows)==len(d) and not metric["policy"]["teacher_fallback"]
            arch=r["architecture"]
            assert fit["results"][arch]["checkpoint_sha256"]==r["checkpoint_sha256"]==manifest["files"][spec["shape_policy"]]
            stable,two,early_loss=markers(rows,metric["spill"]["particle_quantum_ml"])
            actual=None
            if stable is not None:
                heights=[grasp_height(rows[j-1],d[j]["hand_world_xyz"]) for j in range(max(1,stable-4),min(len(rows),stable+2))]
                actual=statistics.median(heights)
            digest=sha(p/"episode.hdf5")
            assert digest not in hashes and not (p/"episode.partial.hdf5").exists()
            hashes.add(digest)
            r.update(stable_lift=stable is not None,actual_stable_grasp_mm=actual,geometry_proposal_mm=1000*d[0]["selected_grasp_m"],
                     stable_lift_s=rows[stable]["t"] if stable is not None else None,
                     time_to_2ml_s=rows[two]["t"] if two is not None else None,
                     early_spill_particles=early_loss,spill_free_first_2ml=bool(stable is not None and two is not None and stable<two and early_loss==0),
                     recorded_sha256=digest,manifest_sha256=sha(STUDY/(label+".json")),pair=i,
                     execution_order=next(j for j,s in enumerate(manifest["cases"]) if s["name"]==spec["name"])+1,
                     termination=metric["gates"],physical_grasp_verified=metric["grasp_verified"])
            r["full_task_zero_spill"]=bool(r["strict"] and r["stable_lift"])
            tests.append(r)
    counts={}
    for arch in ("chained","unified"):
        group=[s for s in tests if s["architecture"]==arch]
        assert len(group)==12
        counts[arch]=dict(trials=12,stable=sum(r["stable_lift"] for r in group),
             first_2ml_zero_spill=sum(r["spill_free_first_2ml"] for r in group),
             full_task_zero_spill=sum(r["full_task_zero_spill"] for r in group),
             lost_particles=sum(r["lost_particles"] for r in group),
             by_shape={shape:{k:sum(r[k] for r in group if r["shape"]==shape) for k in
                       ("stable_lift","spill_free_first_2ml","full_task_zero_spill")} for shape in ("straight","decanter","pear")})
    report=dict(scope="Full Isaac Sim grasp/pour/stop/return. Stable lift requires six consecutive bilateral samples, base over 30 mm, tilt under 15 degrees.",
                fit_receipt=run_receipt("widegrip-fit-v1"),counts=counts,receipts=receipts,cases=tests)
    write(DEST/"comparison.json",report)
    print(counts)


if __name__=="__main__":audit()

"""Audit matched wide-base tests using physical measurements withheld from both actors."""
import argparse
import statistics

from score_shape_policies import score as full_score
from shape_dagger_study import ROOT, HOST, STUDY, SANDBOX, read, sha, write
from summarize_dagger_study import run_receipt, transport_measurements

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


def time_back_on_table(rows, stable, two):
    """First sustained upright rest after the stable lift and before delivery."""
    if stable is None:
        return None
    consecutive = 0
    for index in range(stable + 1, len(rows) if two is None else two):
        row = rows[index]
        resting = (not row["both_fingers"] and abs(row["bottle_base_height_m"]) <= .005
                   and abs(row["bottle_tilt_deg"]) < 12.)
        consecutive = consecutive + 1 if resting else 0
        if consecutive == 4:
            return rows[index - 3]["t"] - rows[stable]["t"]
    return None


def grasp_height(row,hand):
    x,y,z,w=row["bottle_quat_xyzw"]
    up=(2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y))
    return 1000*sum(a*(b-c) for a,b,c in zip(up,hand,row["bottle_pose_xyz"]))


def audit():
    fit=read(DEST/"fit.json")
    tests=[];receipts=[];hashes=set()
    for i in range(12):
        label=f"widegrip-test-{i}"
        original_manifest = read(STUDY / (label + ".json"))
        portable = f"widegrip-portable-{i}"
        if (STUDY / (portable + ".json")).exists():
            assert not list((HOST / "outputs/shape-flow-v1" / label).glob("*/*/metrics.json"))
            label = portable
        manifest=read(STUDY/(label+".json"))
        assert manifest["cases"] == original_manifest["cases"]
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
            r.update(transport_measurements(rows, spec))
            r["back_on_table_before_2ml_seconds_after_lift"] = time_back_on_table(rows, stable, two)
            r["net_cup_gain_ml"] = rows[-1]["cup_ml"] - rows[0]["cup_ml"]
            r["peak_net_cup_gain_ml"] = max(row["cup_ml"] for row in rows) - rows[0]["cup_ml"]
            r["full_task_zero_spill"]=bool(r["strict"] and r["stable_lift"])
            tests.append(r)
    counts={}
    for arch in ("chained","unified"):
        group=[s for s in tests if s["architecture"]==arch]
        assert len(group)==12
        counts[arch]=dict(trials=12,stable=sum(r["stable_lift"] for r in group),
             first_2ml_zero_spill=sum(r["spill_free_first_2ml"] for r in group),
             full_task_zero_spill=sum(r["full_task_zero_spill"] for r in group),
             held_lip_over_rim=sum(r["held_lip_over_rim"] for r in group),
             lost_particles=sum(r["lost_particles"] for r in group),
             by_shape={shape:{k:sum(r[k] for r in group if r["shape"]==shape) for k in
                       ("stable_lift","spill_free_first_2ml","full_task_zero_spill")} for shape in ("straight","decanter","pear")})
    report=dict(scope="Full Isaac Sim grasp/pour/stop/return. Stable lift requires six consecutive bilateral samples, base over 30 mm, tilt under 15 degrees.",
                fit_receipt=run_receipt("widegrip-fit-v1"),counts=counts,receipts=receipts,cases=tests)
    write(DEST/"comparison.json",report)
    print(counts)


def audit_teachers(split):
    rows=[]
    receipts=[]
    for i in range(8 if split=="demo" else 4):
        label=f"widegrip-{split}-{i}"
        receipts.append(run_receipt(label))
        f,=(HOST/"outputs/shape-flow-v1"/label).glob("*/*/metrics.json")
        folder=f.parent
        m=read(f);spec=read(folder/"parameters.json");samples=read(folder/"samples.json")
        target=read(STUDY/(label+".json"))["cases"][0]
        assert m["policy"]["teacher_fallback"] and all(spec[k]==v for k,v in target.items())
        assert not m["scene"]["bottle_kinematic"] and not m["scene"]["bottle_attachment_joints"]
        quantum=m["spill"]["particle_quantum_ml"]
        lift,two,early=markers(samples,quantum)
        last=samples[-1]
        row=dict(name=spec["name"],shape=spec["bottle_shape"],height_scale=spec["bottle_height_scale"],
                 commanded_grasp_mm=1000*spec["teacher_grasp_height_m"],start_ml=spec["initial_ml"],
                 goal=spec["expected_stop"],actual_reason=m["bottle_result"]["stop_reason"],
                 stable_lift=lift is not None,first_2ml_s=samples[two]["t"] if two is not None else None,
                 early_spill_particles=early,final_gain_ml=last["cup_ml"]-samples[0]["cup_ml"],
                 final_height_fraction=last["cup_fill_fraction"],final_bottle_ml=last["bottle_ml"],
                 final_tilt_deg=last["bottle_tilt_deg"],peak_tilt_deg=max(abs(s["bottle_tilt_deg"]) for s in samples),
                 bilateral_fraction_during_pour=m["bilateral_fraction_during_pour"],
                 lost_particles=round(max(m["spill"]["ever_table_ml"],m["spill"]["final_outside_ml"])/quantum),
                 controller_finished=m["policy"]["done"],recording_sha256=sha(folder/"episode.hdf5"),
                 manifest_sha256=sha(STUDY/(label+".json")))
        rows.append(row)
    write(DEST/(split+"-outcomes.json"),dict(scope="Privileged Isaac Sim teacher demonstrations",cases=rows,receipts=receipts))
    print(split,len(rows),"stable",sum(r["stable_lift"] for r in rows),"zero loss",sum(r["lost_particles"]==0 for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--teachers",choices=["demo","feedback"])
    split=parser.parse_args().teachers
    if split:audit_teachers(split)
    else:audit()

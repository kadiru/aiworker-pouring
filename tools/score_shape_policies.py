"""Score paired autonomous full-task starts from physical measurements and policy logs."""
import json
import math
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def score(folder):
    spec=read(folder/"parameters.json")
    m=read(folder/"metrics.json")
    rows=read(folder/"samples.json")
    d=read(folder/"policy-decisions.json")
    final=rows[-1]
    target=spec["expected_stop"]
    quantum=spec["spacing"]**3*1e6
    spill=round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/quantum)
    dx=final["bottle_pose_xyz"][0]-spec["cup_world"][0]
    dy=final["bottle_pose_xyz"][1]-spec["cup_world"][1]
    side_distance=math.hypot(dx,dy)
    stop=next((x for x in d if x["stop_latched"]),None)
    stop_row=min(rows,key=lambda x:abs(x["t"]-stop["t"])) if stop else None
    zero=next((x["t"] for x in rows if x["bottle_ml"]<quantum/2),None)
    emptied=bool(stop and stop_row["bottle_ml"]<=quantum*2 and final["bottle_ml"]<=quantum*2)
    delivered=final["cup_ml"]-spec["cup_initial_ml"]
    checks=dict(grasp=m["grasp_verified"],sustained=m["bilateral_fraction_during_pour"]>=.8,
        delivered=delivered>2,stop=bool(stop and stop["stop_latched"]==target),
        reached_goal=emptied if target=="bottle_empty" else final["cup_fill_fraction"]>=.90,
        headroom=max(x["cup_fill_fraction"] for x in rows)<.98,
        upright=abs(final["bottle_tilt_deg"])<8 and abs(final["bottle_base_height_m"])<=.005,
        side=.12<=side_distance<=.29,released=max(abs(x) for x in final["joint_positions_deg"][7:])<10 and not final["both_fingers"],
        finished=bool(m["policy"]["done"] and not m["policy"]["teacher_fallback"]))
    assert not m["scene"]["bottle_kinematic"] and m["scene"]["bottle_gravity_enabled"] and not m["scene"]["bottle_attachment_joints"]
    return dict(name=spec["name"],architecture=Path(spec["shape_policy"]).stem,shape=spec["bottle_shape"],swapped=spec["swapped"],
        expected_stop=target,actual_stop=stop["stop_latched"] if stop else None,checks=checks,
        physically_supported_stop=bool(stop_row and stop_row["grasp_verified"] and checks["stop"]
            and checks["delivered"] and checks["reached_goal"]),
        stop_before_verified_grasp=bool(stop_row and not stop_row["grasp_verified"]),
        failures=[k for k,v in checks.items() if not v],strict=all(checks.values()) and spill==0,
        accepted=all(checks.values()) and spill<=2,lost_particles=spill,delivered_ml=delivered,
        final_height_fraction=final["cup_fill_fraction"],final_source_ml=final["bottle_ml"],placement_distance_m=side_distance,
        stop_lag_after_first_empty_s=stop["t"]-zero if stop and zero is not None and target=="bottle_empty" else None,
        steps=len(rows),checkpoint_sha256=m["policy"]["checkpoint_sha256"],wall_seconds=m.get("wall_seconds"))


def main():
    host=Path(__file__).resolve().parent.parents[1]
    root=Path(__file__).resolve().parent/"shape-flow-v1"
    expected=[c for i in range(12) for c in read(root/f"evaluation-{i}.json")["cases"]]
    wanted={s["name"]:s for s in expected}
    found={}
    for p in (host/"outputs"/"shape-flow-v1").glob("*/*/*/metrics.json"):
        spec=read(p.parent/"parameters.json")
        if spec["name"] not in wanted:continue
        assert all(spec[k]==v for k,v in wanted[spec["name"]].items()) and spec["name"] not in found
        assert (p.parent/"episode.hdf5").is_file() and not (p.parent/"episode.partial.hdf5").exists()
        found[spec["name"]]=score(p.parent)
    assert set(found)==set(wanted),sorted(set(wanted)-set(found))
    summary={}
    for arch in ("flat","routed"):
        r=[v for v in found.values() if v["architecture"]==arch]
        summary[arch]=dict(attempts=len(r),verified_grasps=sum(x["checks"]["grasp"] for x in r),
            meaningful_transfers=sum(x["checks"]["delivered"] for x in r),matched_stop_reason=sum(x["checks"]["stop"] for x in r),
            physically_supported_stops=sum(x["physically_supported_stop"] for x in r),
            stops_before_verified_grasp=sum(x["stop_before_verified_grasp"] for x in r),
            strict=sum(x["strict"] for x in r),accepted=sum(x["accepted"] for x in r),
            spilled_particles=sum(x["lost_particles"] for x in r),failures=dict(Counter(k for x in r for k in x["failures"])))
    pairs=[(found[k[:-4]+"flat"],found[k[:-4]+"routed"]) for k in wanted if k.endswith("flat")]
    b=sum(r["accepted"] and not f["accepted"] for f,r in pairs)
    c=sum(f["accepted"] and not r["accepted"] for f,r in pairs)
    p=min(1.,2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))/2**(b+c))
    report=dict(scope="native Isaac Sim full grasp–pour–return starts; simulated BG2",results=summary,
        matched_layouts=len(pairs),routed_only=b,flat_only=c,accepted_rate_difference=(b-c)/len(pairs),
        exact_two_sided_mcnemar_p=p,cases=list(found.values()))
    with (root/"comparison.json").open("x") as f:json.dump(report,f,indent=2)


if __name__=="__main__":
    main()

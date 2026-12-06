"""Compare source identities, matched simulations and particle evidence after a repair."""
import argparse
from collections import Counter
import math
from pathlib import Path
import statistics

from shape_dagger_study import HOST,STUDY,read,sha,write
from outline_transfer_study import FROZEN


def detector_section(path):
    source=path.read_text()
    start=source.index("        original_gain_probability = prob")
    return source[start:source.index("        if self.braking:",start)]


def particle_trace(folder,spec):
    rows=read(folder/"samples.json")
    decisions=read(folder/"policy-decisions.json")
    brake=next((i for i,r in enumerate(decisions) if r.get("stop_latched")),None)
    two=next((i for i,r in enumerate(rows) if r["cup_ml"]-rows[0]["cup_ml"]>=2.),None)
    rim=spec["declared_cup_geometry"]["rim_z_m"]
    arrivals={}
    losses={}
    for row in rows:
        for p in row.get("diagnostic_outside_particles",[]):
            i=p["index"]
            x,y,z=p["xyz_cup_frame_m"]
            # RobotPour records diagnostics in its cup frame, rotated +90 deg about world z.
            if i not in arrivals and p["origin"]=="bottle" and rim-.005<z<rim+.008 and p["velocity_m_s"][2]<-.05:
                arrivals[i]=[-y*1000,x*1000]
            if z<.0035:
                losses[i]=p["origin"]
    outlines=[r["lift_outline"] for r in decisions if r.get("lift_outline")]
    at_brake = {} if brake is None else dict(
        estimated_gain_ml=decisions[brake]["gain_ml"],
        measured_gain_ml=rows[max(0,brake-1)]["cup_ml"]-rows[0]["cup_ml"],
        gain_probability=decisions[brake]["gain_probability"],
        tilt_deg=decisions[brake]["tilt_deg"])
    return dict(actual_brake_delay_s=None if two is None or brake is None else round(decisions[brake]["t"]-rows[two]["t"],3),
                at_brake=at_brake,
                final_base_distance_from_cup_mm=1000*math.dist(rows[-1]["bottle_pose_xyz"][:2],spec["cup_world"][:2]),
                table_spill_by_brake_ml=None if brake is None else rows[max(0,brake-1)]["ever_table_ml"],
                initial_outline=next((r["initial_outline"] for r in decisions if "initial_outline" in r),None),
                raised_and_stationary_scores_at_confirmation=outlines[-1] if outlines else None,
                sampled_landing_count=len(arrivals),sampled_entry_median_xy_mm=([statistics.median(c) for c in zip(*arrivals.values())] if arrivals else None),
                sampled_table_particle_origins=dict(Counter(losses.values())))


def main():
    args=argparse.ArgumentParser()
    args.add_argument("revision",type=int)
    a=args.parse_args()
    root=STUDY/f"outline-v{a.revision}"
    candidate=STUDY/(root.name+"-src")
    original=STUDY/"viewpair-live-src"
    assert sha(STUDY/"viewpair-v1/paired.pt")==FROZEN
    assert detector_section(candidate/"pour_transport.py")==detector_section(original/"pour_transport.py")
    assert sha(candidate/"pour_paired_gain.py")==sha(original/"pour_paired_gain.py")
    reports={}
    for split in ("target","fresh"):
        path=root/(split+".json")
        if not path.exists():continue
        rows=read(path)
        for r in rows:
            folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/r["name"]).glob("*/*/metrics.json")]
            r["diagnostics"]=particle_trace(folder,read(folder/"parameters.json"))
        reports[split]=rows
    if "fresh" in reports:assert all(r["accepted_with_two"] for r in reports["target"])
    report=dict(revision=a.revision,checkpoint_sha256=FROZEN,detector_source_verified=True,
                registration=read(root/"registration.json"),reports=reports)
    write(root/"audit.json",report)


if __name__=="__main__":main()

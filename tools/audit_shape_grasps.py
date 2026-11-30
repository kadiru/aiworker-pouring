"""Measure physical grasp alignment independently from the student policy."""
import json
from pathlib import Path
import numpy as np
from fit_shape_policies import select
from pour_shape_policy import MOUNT_INV
import h5py


def alignment(folder):
    spec=json.loads((folder/"parameters.json").read_text())
    samples=json.loads((folder/"samples.json").read_text())
    decisions=json.loads((folder/"policy-decisions.json").read_text())
    with h5py.File(folder/"episode.hdf5","r") as f:
        d=f["data/demo_0"]
        parent=d["next_obs/wrist_world_T_camera"][:]@MOUNT_INV
        tcp=parent[:,:3,3]-.202*parent[:,:3,2]
        pose=d["ground_truth/bottle_pose"][:]
        x,y,z,w=pose[:,3:].T
        bottle_up=np.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),1)
        grip=pose[:,:3]+spec["declared_bottle_geometry"]["grasp_height_m"]*bottle_up
        delta=tcp-grip
        commands=d["actions"][:]
        t=d["next_time"][:]
        verified=np.flatnonzero(d["ground_truth/grasp_verified"][:])
        prefix=np.arange(verified[0]+1 if len(verified) else len(t))
        crosses=prefix[np.mean(commands[prefix,7:],axis=1)>.35]
        first=int(crosses[0]) if len(crosses) else None
        min_index=int(prefix[np.linalg.norm(delta[prefix],axis=1).argmin()])
        stop=next((i for i,r in enumerate(decisions) if r.get("stop_latched")),None)
        return dict(name=spec["name"],arch=Path(spec["shape_policy"]).stem if spec.get("shape_policy") else "reference",
            ever_verified=bool(len(verified)),peak_source_lift_mm=1000*max(s["bottle_base_height_m"] for s in samples),
            minimum_grasp_center_distance_mm=float(np.linalg.norm(delta[min_index])*1000),
            first_closure_s=None if first is None else float(t[first]),
            first_closure_lateral_mm=None if first is None else float(np.linalg.norm(delta[first,:2])*1000),
            first_closure_vertical_mm=None if first is None else float(delta[first,2]*1000),
            any_bilateral_contact=any(s["both_fingers"] for s in samples),
            stop_before_verified=bool(stop is not None and (not len(verified) or stop<verified[0])))


def main():
    _,references=select()
    tests=sorted(p.parent for p in Path("/workspace/outputs/shape-flow-v1").glob("shape-pair-*/*/*/episode.hdf5"))
    rows=[alignment(p) for p in references+tests]
    summaries={}
    for arch in ("reference","flat","routed"):
        group=[r for r in rows if r["arch"]==arch]
        if group:
            closing=[r for r in group if r["first_closure_s"] is not None]
            summaries[arch]=dict(cases=len(group),commanded_closure=len(closing),ever_verified=sum(r["ever_verified"] for r in group),
                any_bilateral_contact=sum(r["any_bilateral_contact"] for r in group),stop_before_grasp=sum(r["stop_before_verified"] for r in group),
                median_minimum_grasp_center_mm=float(np.median([r["minimum_grasp_center_distance_mm"] for r in group])),
                median_first_closure_lateral_mm=float(np.median([r["first_closure_lateral_mm"] for r in closing])) if closing else None,
                median_first_closure_vertical_mm=float(np.median([r["first_closure_vertical_mm"] for r in closing])) if closing else None)
    print("GRASP_AUDIT "+json.dumps(dict(groups=summaries,cases=rows)))


if __name__=="__main__":main()

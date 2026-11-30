"""Measure passive wrist-sensor coverage and compare matched upright holds offline."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.append("/workspace/pydeps51")
import h5py


def main():
    study=Path(__file__).resolve().parent/"shape-flow-v1"
    records=[]
    pairs={}
    for path in sorted(Path("/workspace/outputs/shape-flow-v1").glob("shape-mentor-*/*/*/episode.hdf5")):
        spec=json.loads((path.parent/"parameters.json").read_text())
        samples=json.loads((path.parent/"samples.json").read_text())
        with h5py.File(path,"r") as f:
            d=f["data/demo_0"]
            w=d["next_obs/wrist_wrench"][:]
            q=d["next_obs/joint_pos"][:,:7]
            v=d["next_obs/joint_vel"][:,:7]
            available=np.isfinite(w).all(1)
            upright=np.array([r["grasp_verified"] and r["both_fingers"] and abs(r["bottle_tilt_deg"])<5.
                and abs(r["bottle_ml"]-spec["initial_ml"])<.1 and r["bottle_base_height_m"]>.03
                for r in samples])
            mask=available & upright & (abs(v).max(1)<.25)
            info=dict(case=spec["name"],initial_ml=spec["initial_ml"],swapped=spec["swapped"],
                total=len(w),finite=int(available.sum()),quiet_upright=int(mask.sum()),error=f.attrs.get("wrist_wrench_error",""))
            if mask.any():
                info["median_wrench"]=np.median(w[mask],axis=0).tolist()
                info["median_joint_rad"]=np.median(q[mask],axis=0).tolist()
                pairs[(spec["swapped"],spec["expected_stop"])]=info
            records.append(info)
    comparisons=[]
    for side in (False,True):
        a=pairs.get((side,"bottle_empty"));b=pairs.get((side,"cup_near_full"))
        if a and b:
            diff=np.array(b["median_wrench"])-a["median_wrench"]
            comparisons.append(dict(swapped=side,force_difference_norm_N=float(np.linalg.norm(diff[:3])),
                torque_difference_norm_Nm=float(np.linalg.norm(diff[3:])),gravity_difference_N=(b["initial_ml"]-a["initial_ml"])*.00981,
                max_pose_difference_rad=float(np.max(np.abs(np.array(b["median_joint_rad"])-a["median_joint_rad"])))))
    print("WRENCH_AUDIT "+json.dumps(dict(records=records,matched_holds=comparisons,
        used_for_control=False,calibrated_empty_tare=False,frame="right link 7 incoming joint, child joint frame",
        rationale="Comparisons have different initial liquid masses. Neither is a dry-bottle tare.")))


if __name__=="__main__":
    main()

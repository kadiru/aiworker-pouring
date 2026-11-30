"""Offline calibration of the held-mouth projection against measured bottle pose."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from fit_shape_policies import select, cached_episode, STUDY, STRIDE
from pour_shape_policy import MOUNT_INV
import h5py


def main():
    _,paths=select()
    distances=[];pixel_offsets=[];red=[];flow=[];visible=[]
    for p in paths:
        s=json.loads((p/"parameters.json").read_text())
        shape=s["declared_bottle_geometry"]
        with h5py.File(p/"episode.hdf5","r") as f:
            d=f["data/demo_0"]
            pose=d["ground_truth/bottle_pose"][:]
            x,y,z,w=pose[:,3:].T
            up=np.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)),axis=-1)
            actual=pose[:,:3]+shape["lip_height_m"]*up
            parent=d["next_obs/wrist_world_T_camera"][:]@MOUNT_INV
            predicted=parent[:,:3,3]-.202*parent[:,:3,2]+(shape["lip_height_m"]-shape["grasp_height_m"])*parent[:,:3,0]
            mask=(d["ground_truth/grasp_verified"][:]>0)&(np.abs(d["ground_truth/bottle_tilt_deg"][:])>30)
            indices=np.flatnonzero(mask)
            distances.extend(np.linalg.norm(predicted[indices]-actual[indices],axis=1)*1000)
            cam=d["next_obs/task_world_T_camera"][0]
            def pixels(a):
                local=(a-cam[:3,3])@cam[:3,:3]
                return 384*(.5+(s["task_camera_focal_m"]/.020955)*local[:,:2]*[1,-1]/-local[:,2:])
            pixel_offsets.extend(np.max(abs(pixels(predicted[indices])-pixels(actual[indices])),axis=1))
            _,numeric,_,_,_,monitor=cached_episode(p)
            for j,i in enumerate(range(0,len(mask),STRIDE)):
                if i>0 and mask[i-1]:
                    visible.append(numeric[j,29])
                    if numeric[j,29]:
                        red.append(numeric[j,30]);flow.append(monitor[j,2]>=.1)
    flow=np.asarray(flow);ranks=rankdata(red);n=flow.sum();m=len(flow)-n
    result=dict(validation_episodes=len(paths),tilted_verified_frames=len(distances),
        median_tip_position_error_mm=float(np.median(distances)),p95_tip_position_error_mm=float(np.percentile(distances,95)),
        median_projection_max_axis_error_px=float(np.median(pixel_offsets)),p95_projection_max_axis_error_px=float(np.percentile(pixel_offsets,95)),
        share_inside_crop_halfwidth=float(np.mean(np.asarray(pixel_offsets)<384*.032)),projection_visible_rate=float(np.mean(visible)),
        diagnostic_samples=len(red),source_outflow_positive=int(n),source_outflow_negative=int(m),
        raw_red_fraction_outflow_auc=float((ranks[flow].sum()-n*(n+1)/2)/(n*m)) if n and m else None,
        outflow_class_threshold_ml_s=1.,scope="straight-bottle validation recordings, confirmed physical grasps above 30 degrees, offline only")
    print("TIP_AUDIT "+json.dumps(result))


if __name__=="__main__":main()

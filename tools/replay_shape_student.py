"""Recompute live student decisions from the saved action-synchronous observations."""
import json
from collections import deque
from pathlib import Path
import numpy as np
import torch
from fit_shape_policies import STUDY
from pour_shape_policy import Policy,STAGES,VIEWS,LAG,frame
import h5py


def main():
    base=Path("/workspace/outputs/shape-flow-v1/shape-pair-0")
    reports={}
    for path in sorted(base.glob("*/*/episode.hdf5")):
        s=json.loads((path.parent/"parameters.json").read_text())
        saved=torch.load(s["shape_policy"],map_location="cpu",weights_only=False)
        net=Policy(len(saved["mean"]),saved["routed"]).eval()
        net.load_state_dict(saved["model"])
        decisions=json.loads((path.parent/"policy-decisions.json").read_text())
        errors=[];stage_matches=0
        with torch.inference_mode(),h5py.File(path,"r") as file:
            d=file["data/demo_0"];past=deque(maxlen=LAG+1);t=d["action_time"][:]
            for i,decision in enumerate(decisions):
                im,n=frame({k:d["obs/"+k+"_image"][i] for k in VIEWS},d["obs/wrist_world_T_camera"][i],
                    d["obs/task_world_T_camera"][i],s["task_camera_focal_m"],s["declared_bottle_geometry"],
                    s["declared_cup_geometry"],d["obs/joint_pos"][i],d["obs/joint_vel"][i],t[i]-t[0])
                past.append(im)
                f=((torch.tensor(n)-saved["mean"])/saved["std"]).clamp(-6,6)
                _,mode,_,m=net(torch.tensor(im)[None],torch.tensor(past[0])[None],f[None])
                stage_matches+=int(STAGES[mode.argmax().item()]==decision["mode"])
                errors.append(abs(m[0,0].item()-decision["cup_height_pred"]))
        reports[Path(s["shape_policy"]).stem]=dict(frames=len(decisions),mode_matches=stage_matches,max_height_difference=max(errors),median_height_difference=float(np.median(errors)),p95_height_difference=float(np.percentile(errors,95)))
    assert len(reports)==2
    print("STUDENT_REPLAY "+json.dumps(reports))


if __name__=="__main__":main()

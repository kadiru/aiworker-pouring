"""Extract synchronized cup-color features from the existing curved-bottle recordings."""
import h5py
import numpy as np

from pour_cup_gain_readout import color_features
from pour_transport import calibration, level_image
from shape_dagger_study import HOST, STUDY, read


def extract(folder, output):
    spec = read(folder/"parameters.json")
    decisions = read(folder/"policy-decisions.json")
    indices = [i for i,r in enumerate(decisions)
               if r.get("tilt_deg",0.) >= 120. and not r.get("stop_latched")]
    if not indices:
        return
    stop = indices[-1]+1
    if stop<len(decisions) and decisions[stop].get("stop_latched"):
        indices.append(stop)
    xy = decisions[indices[0]]["rim_xy"]
    with h5py.File(folder/"episode.hdf5") as h:
        demo=h["data/demo_0"]
        obs=demo["obs"]
        time=demo["time"][:]
        gain=demo["ground_truth/cup_ml"][:]
        gain=gain[np.maximum(np.array(indices)-1,0)]-gain[0]
        colors=[]
        for cam in ("cup_detail","opposite_detail"):
            assert np.max(abs(time-obs[cam+"_time"][:])) < .0001
            cal=calibration(obs[cam+"_world_T_camera"][0],spec["cup_detail_resolution"],
                            spec["cup_detail_focal_m"],spec["declared_cup_geometry"],spec["cup_world"][2])
            colors.append(np.stack([color_features(level_image(obs[cam+"_image"][i],xy,cal)) for i in indices]))
    d=[decisions[i] for i in indices]
    np.savez_compressed(output, colors=np.concatenate(colors,axis=1), truth=gain, t=[r["t"] for r in d],
                        gain=[r["gain_ml"] for r in d], prob=[r["gain_probability"] for r in d],
                        tilt=[r["tilt_deg"] for r in d])


if __name__=="__main__":
    for p in sorted((HOST/"outputs/shape-flow-v1").glob("outline-v*/*/*/metrics.json")):
        spec=read(p.parent/"parameters.json")
        if spec["bottle_shape"]!="hourglass":
            continue
        output=STUDY/"gain-replay-dec7"/(spec["name"]+".npz")
        if not output.exists():
            extract(p.parent,output)

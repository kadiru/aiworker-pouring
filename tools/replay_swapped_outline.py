"""Measure initial pose error and false lift votes on saved task-camera images."""
import json
from pathlib import Path

import h5py
import numpy as np

from pour_guard_vision import plane_point
from pour_outline_lift import edge_cost, lift_evidence, verified_pose
from shape_dagger_study import HOST, read


def replay(folder):
    spec = read(folder/"parameters.json")
    decisions = read(folder/"policy-decisions.json")
    samples = read(folder/"samples.json")
    profile = spec["declared_bottle_geometry"]["profile"]
    lip = profile[-1][0]
    table = spec["cup_world"][2]
    for index in range(3, len(decisions)):
        window = decisions[index-3:index+1]
        if any("neck_uv" not in row or row["peak_confidence"] < .50 for row in window):
            continue
        uv = np.asarray([r["neck_uv"] for r in window])
        if np.linalg.norm(uv-uv.mean(axis=0),axis=1).max() >= 2.:
            continue
        break
    else:
        return dict(name=spec["name"], proposal=False)
    with h5py.File(folder/"episode.hdf5") as h:
        obs = h["data/demo_0/obs"]
        cal = dict(K=h["calibration/task/intrinsics"][:], T=obs["task_world_T_camera"][index])
        guess = plane_point(np.median(uv, axis=0), table+lip, cal)-[0, 0, lip]
        cost = edge_cost(obs["task_image"][index])
        base, score = verified_pose(cost, cal, profile, guess)
        _, raised, stationary = lift_evidence(cost, cal, profile, base, np.array([0, 0, .041]))
    # Ground truth is used only after the RGB estimates have been computed.
    actual = np.array(samples[index]["bottle_pose_xyz"])
    return dict(name=spec["name"], frame=index, proposal=True, outline_score=score,
                accepted=score>=.70, neck_error_mm=float(1000*np.linalg.norm((guess-actual)[:2])),
                outline_error_mm=float(1000*np.linalg.norm((base-actual)[:2])),
                false_lift_vote=bool(raised>=.53 and raised-stationary>=.08),
                stationary_score=stationary, raised_score=raised)


if __name__=="__main__":
    roots = HOST/"outputs/shape-flow-v1"
    folders = [p.parent for pattern in ("outline-v5-fresh-*","viewpair-fresh-*","curves-test-*")
               for p in sorted(roots.glob(pattern+"/*/*/metrics.json"))]
    print(json.dumps([replay(p) for p in folders],indent=2))

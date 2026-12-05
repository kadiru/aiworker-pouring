"""Offline fixture localization and raised-versus-stationary RGB controls."""
from pathlib import Path

import h5py
import numpy as np

from shape_dagger_study import HOST, STUDY,read,write
from pour_guard_vision import plane_point
from pour_outline_lift import edge_cost, initial_pose, lift_evidence


def inspect(folder):
    spec=read(folder/"parameters.json")
    samples=read(folder/"samples.json")
    actions=read(folder/"policy-decisions.json")
    # The existing neck vote nominates the search region before any movement.
    close=next((i for i,row in enumerate(actions) if row["mode"]=="grasp_approach"),None)
    if close is None:
        return dict(name=spec["name"],localization_proposal=False)
    profile=spec["declared_bottle_geometry"]["profile"]
    lip=profile[-1][0]
    z=spec["cup_world"][2]  # known tabletop height in the runtime camera calibration
    uv=np.median([r["neck_uv"] for r in actions[close-3:close+1]],axis=0)
    with h5py.File(folder/"episode.hdf5") as h:
        data=h["data/demo_0"]
        cal=dict(K=h["calibration/task/intrinsics"][:],T=data["obs/task_world_T_camera"][0])
        guess=plane_point(uv,z+lip,cal)-[0.,0.,lip]
        def edges(i):
            return edge_cost(data["obs/task_image"][i])
        base,strength=initial_pose(edges(0),cal,profile,guess)
        actual=np.array(samples[0]["bottle_pose_xyz"])
        checks=[]
        indices={0,close}
        if not any(r["grasp_verified"] for r in samples):
            indices.add(len(samples)-1)
        for i in sorted(indices):
            if samples[i]["bottle_base_height_m"]>.025:continue
            _,raised,stationary=lift_evidence(edges(i),cal,profile,base,[0,0,.041])
            checks.append(dict(frame=i,raised=raised,stationary=stationary,
                               accepted=bool(strength>=.58 and raised>=.53 and raised-stationary>=.08)))
        return dict(name=spec["name"],localization_proposal=True,initial_score=strength,
                    neck_xy_error_mm=float(np.linalg.norm(guess[:2]-actual[:2])*1000),
                    outline_xy_error_mm=float(np.linalg.norm(base[:2]-actual[:2])*1000),
                    stationary_controls=checks)


if __name__=="__main__":
    roots=HOST/"outputs/shape-flow-v1"
    folders=sorted(p.parent for pattern in ("viewpair-fresh-*","curves-test-*")
                   for p in roots.glob(pattern+"/*/*/parameters.json"))
    results=[inspect(p) for p in folders]
    write(STUDY/"outline-v1/replay.json",results)
    print([(r["name"],round(r.get("outline_xy_error_mm",0),1),
            sum(c["accepted"] for c in r.get("stationary_controls",[]))) for r in results])

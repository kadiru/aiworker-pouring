"""Measure loaded wrist housing clearance from recorded joints and the actual collision USD."""
import argparse
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

from pour_geometry import TABLE_BOUNDS
from robot_pour import ArmPath, TCP
from shape_dagger_study import HOST, read


def wrist_geometry():
    stage=Usd.Stage.Open("/workspace/assets/FFW_BG2_without_mimic.usd")
    root="/Root/ffw_bg2_follower"
    def attr(prim,key):
        return prim.GetAttribute("physics:"+key).Get()
    joints=[stage.GetPrimAtPath(f"{root}/joints/arm_r_joint{i}") for i in range(1,8)]
    shoulder=attr(stage.GetPrimAtPath(root+"/joints/lift_joint"),"localPos0")
    arm=ArmPath([attr(j,"localPos0") for j in joints],[attr(j,"axis") for j in joints],
                [(attr(j,"lowerLimit"),attr(j,"upperLimit")) for j in joints],shoulder)
    link=stage.GetPrimAtPath(root+"/right_arm/arm_r_link7")
    cache=UsdGeom.XformCache()
    meshes=[]
    for p in Usd.PrimRange(link):
        if p.GetTypeName()=="Mesh" and "/collisions/" in str(p.GetPath()):
            m=np.asarray(cache.ComputeRelativeTransform(p,link)[0]).T
            xyz=np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
            meshes.append(xyz@m[:3,:3].T+m[:3,3]-TCP)
    return arm,np.concatenate(meshes)


def clearance(arm,mesh,q,table):
    tcp,rot=arm.fk(np.radians(q[:7]))
    world=mesh@rot.T+tcp
    xmin,xmax,ymin,ymax=TABLE_BOUNDS
    valid=(world[:,0]>=xmin)&(world[:,0]<=xmax)&(world[:,1]>=ymin)&(world[:,1]<=ymax)
    return float(1000*(world[valid,2].min()-table)) if valid.any() else None


def main():
    import json
    args=argparse.ArgumentParser()
    args.add_argument("labels",nargs="+")
    labels=args.parse_args().labels
    arm,mesh=wrist_geometry()
    results=[]
    for label in labels:
        folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/label).glob("*/*/parameters.json")]
        s=read(folder/"parameters.json"); rows=read(folder/"samples.json");dec=read(folder/"policy-decisions.json")
        high=[i for i,r in enumerate(dec) if r.get("tilt_deg",0)>=125 and not r.get("stop_latched")]
        gaps=[clearance(arm,mesh,rows[i]["joint_positions_deg"],s["cup_world"][2]) for i in high]
        gaps=[v for v in gaps if v is not None]
        results.append(dict(label=label,deep_tilt_frames=len(gaps),minimum_table_clearance_mm=min(gaps) if gaps else None,
                            frames_within_1mm=sum(v<=1. for v in gaps)))
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()

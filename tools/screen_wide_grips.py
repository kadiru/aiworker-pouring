"""Screen candidate heights with articulated finger meshes and a compound bottle hull."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "shape-flow-v1"
sys.path[:0] = [str(STUDY/"widegrip-src"), "/workspace/learning/A-finish-20261106-v1/staged", "/workspace"]
from preflight_finish_study import geometry, transforms, intersections
from wide_gripper_geometry import finger_meshes
from robot_pour import FINGERS, WRIST
from pour_bottle_geometry import WALL, SIDES, resized_profile
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import linprog


def hits(meshes, rings, poses):
    found = []
    for link, name, verts, equations in meshes:
        xyz, rot = poses[link]
        world = verts @ rot.T + xyz
        normals = equations[:,:3] @ rot.T
        bounds = -equations[:,3] + normals @ xyz
        for points, facets in rings:
            if np.any(np.minimum(world.max(0),points.max(0)) < np.maximum(world.min(0),points.min(0))):
                continue
            result = linprog([0.,0.,0.], A_ub=np.vstack((normals,facets[:,:3])),
                             b_ub=np.r_[bounds,-facets[:,3]], bounds=[(None,None)]*3,method="highs")
            if result.success:
                found.append(name)
                break
            if result.status != 2:
                from scale_bottle_sat import convex_overlap
                if convex_overlap(world,points)["intersect"]:
                    found.append(name)
                    break
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--hourglass", action="store_true", help="screen the nominal waist-grip fixture")
    parser.add_argument("--curriculum", action="store_true", help="screen the 30 curved profiles")
    args = parser.parse_args()
    stage, planner, arm = geometry()
    angles = list(range(0,46,5))
    fingers = {a:finger_meshes(stage,np.full(4,np.radians(a))) for a in angles}
    origin = np.array([.49,-.28,1.0402])
    rows = []
    shapes = (("straight",.925),("decanter",.97),("decanter",1.),
              ("decanter",1.035),("decanter",1.015),("pear",1.))
    if args.hourglass:
        shapes = (("hourglass", 1.),)
    if args.curriculum:
        from pour_bottle_geometry import CURVED_PROFILES
        shapes = [(name, 1.) for name in CURVED_PROFILES]
    for shape,hscale in shapes:
        profile=resized_profile(hscale,1.,shape)
        contour=[(0.,profile[0][1]),*profile]
        phi=np.arange(SIDES)*2*np.pi/SIDES
        sections=[np.column_stack(((r+WALL)*np.cos(phi),(r+WALL)*np.sin(phi),np.full(SIDES,z)))+origin for z,r in contour]
        rings=[]
        for lo,hi in zip(sections,sections[1:]):
            pts=np.vstack((lo,hi))
            rings.append((pts,ConvexHull(pts).equations))
        for mm in (48,78,88,94,100,106,112,118):
            q=np.radians(planner.solve_pose(origin+[0,0,mm/1000],WRIST))
            poses=transforms(planner,q)
            palm=hits(arm,rings,poses)
            open_hits=hits(fingers[0],rings,poses)
            bench=intersections(planner,arm+fingers[0],q)
            contact=None
            for a in angles[1:]:
                names=hits(fingers[a],rings,poses)
                if all(any(t in n for n in names) for t in FINGERS):
                    contact=a
                    break
            rows.append(dict(shape=shape,height_scale=hscale,z_mm=mm,palm=palm,open_fingers=open_hits,
                             table=bench,first_opposed_deg=contact,clear=not(palm or open_hits or bench) and contact is not None))
    out=STUDY/"widegrip-v1"/args.output
    assert out.parent == STUDY/"widegrip-v1" and out.suffix == ".json"
    with out.open("x") as f:
        json.dump(dict(rows=rows,scope="Upright, articulated USD finger hulls and piecewise outer bottle envelope. Closure sampled every five degrees."),f,indent=2)
    for row in rows:
        if row["clear"]:print(row["shape"],row["height_scale"],row["z_mm"],row["first_opposed_deg"])


if __name__=="__main__":main()

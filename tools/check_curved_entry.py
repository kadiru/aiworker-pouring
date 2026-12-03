"""Screen the complete open-hand training approaches against each curved bottle, cup and table."""
import json
import sys
from shape_dagger_study import STUDY, read

sys.path.insert(0, str(STUDY / "curves-repair-src"))
from robot_pour import build_path, FRAME
from pour_workspace_path import side_entry_distance
from pour_bottle_geometry import WALL, SIDES
from screen_wide_grips import geometry, transforms, intersections, hits, finger_meshes
import numpy as np
from scipy.spatial import ConvexHull


def hulls(profile, origin):
    phi = np.arange(SIDES)*2*np.pi/SIDES
    sections = [np.column_stack(((r+WALL)*np.cos(phi), (r+WALL)*np.sin(phi),
                                 np.full(SIDES,z)))+origin for z,r in [(0.,profile[0][1]), *profile]]
    result = []
    for lower, upper in zip(sections, sections[1:]):
        points = np.vstack((lower,upper))
        result.append((points,ConvexHull(points).equations))
    return result


def main():
    stage, _, arm = geometry()
    hand = arm + finger_meshes(stage, np.zeros(4))
    report = []
    placements=read(STUDY/"curves-v1/placements.json")
    alternate="--reference-layouts" in sys.argv[1:]
    references={r["spec"]["bottle_shape"].split("_")[0]:r["spec"] for r in placements
                if r["split"]=="train" and r["spec"]["bottle_shape"].endswith("_01")}
    for row in placements:
        if row["split"] != "train":
            continue
        spec = dict(row["spec"])
        bottle = spec["declared_bottle_geometry"]
        clearance = side_entry_distance(bottle,spec["teacher_grasp_height_m"])
        if alternate:
            reference=references[spec["bottle_shape"].split("_")[0]]
            for key in ("source_xy","cup_world","swapped"):
                spec[key]=reference[key]
        if not alternate and not clearance:
            continue
        spec["side_entry_m"] = clearance
        cup = np.asarray(spec["cup_world"])
        rings = hulls(bottle["profile"], cup+FRAME@[*spec["source_xy"], .0002])
        cup_hulls = hulls(spec["declared_cup_geometry"]["profile"], cup)
        record = dict(shape=spec["bottle_shape"], side_entry_m=clearance)
        if alternate:
            record.update({key:spec[key] for key in ("source_xy","cup_world","swapped")})
        try:
            path, _, _, planner = build_path(stage, spec, include_planner=True)
            collisions = {}
            for i, q in enumerate(np.radians(path)):
                poses = transforms(planner,q)
                for key, found in (("bottle",hits(hand,rings,poses)), ("cup",hits(hand,cup_hulls,poses)),
                                   ("table",intersections(planner,hand,q))):
                    if found and key not in collisions:
                        collisions[key] = [i,found]
            record.update(clear=not collisions, knots=len(path), collisions=collisions)
        except ValueError as error:
            record.update(clear=False,error=str(error))
        report.append(record)
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()

"""Freeze full-task teacher and paired student placements before model training."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "shape-flow-v1"
sys.path.insert(0, str(STUDY/"src"))
from pour_bottle_geometry import declared_geometry


def save(path, payload):
    with path.open("x") as dest:
        json.dump(payload, dest, indent=2)


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest() if sys.version_info >= (3,11) else hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original = json.loads((ROOT/"wide-mixed-r31c"/"plan.json").read_text())
    normal, swap = original["test"][:2]
    cases = []
    for split, shift in (("demo", -.007), ("test", .006)):
        shapes = ("round_shoulder",) if split == "demo" else ("straight","round_shoulder","bulb_flask")
        for shape in shapes:
            for mirrored, layout in enumerate((normal,swap)):
                for goal_index, goal in enumerate((normal,swap)):
                    spec = copy.deepcopy(goal)
                    for key in ("cup_world","source_xy","swapped","layout_label"):
                        spec[key] = copy.deepcopy(layout[key])
                    spec["cup_world"][0] += shift
                    spec["cup_world"][1] += (.002 if goal_index else -.002)
                    spec["source_xy"][0] += shift/3
                    spec["bottle_shape"] = shape
                    spec["declared_bottle_geometry"] = declared_geometry(spec)
                    spec["seed"] = 731000 + 101*(split=="test") + 5*mirrored + goal_index
                    spec["name"] = f"SA_A_shape_{split}_{shape}_{mirrored}_{goal_index}"
                    spec["study_split"] = split
                    spec["save_particle_trajectory"] = False
                    if shape != "straight":
                        path = STUDY/(shape+"-teacher.pt")
                        if not path.exists():
                            assert sha(Path(goal["checkpoint"])) == original["checkpoints"][goal["checkpoint"]]
                            model = torch.load(goal["checkpoint"],map_location="cpu",weights_only=False)
                            model["bottle_geometry"] = spec["declared_bottle_geometry"]
                            torch.save(model,path)
                        spec["checkpoint"] = str(path)
                    cases.append(spec)
    files = {str(p):sha(p) for p in (STUDY/"src").glob("*.py")}
    for spec in cases:
        for key in ("checkpoint","calibration_particle_seed"):
            path = Path(spec[key])
            files[str(path)] = sha(path)
    save(STUDY/"placements.json",dict(cases=cases,files=files))
    for i, spec in enumerate(x for x in cases if x["study_split"]=="demo"):
        save(STUDY/f"teacher-{i}.json",dict(run_authorized=True,cases=[spec],files=files))


if __name__ == "__main__":
    main()

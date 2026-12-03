"""Collect side-entry supervision after failed lifts on the training split."""
from curved_study import DEST, ROOT, SANDBOX, STUDY, read, run, sha, write


def failed(i):
    from shape_dagger_study import HOST
    name = f"curves-train-{i:02}"
    paths = list((HOST/"outputs/shape-flow-v1"/name).glob("*/*/metrics.json"))
    return len(paths) == 1 and not read(paths[0])["grasp_verified"]


def collect(pilot=False):
    checked = {r["shape"]: r for r in read(DEST/"side-entry-check.json") if r["clear"]}
    layouts = [r["spec"] for r in read(DEST/"placements.json") if r["split"] == "train"]
    records = []
    runtime = STUDY/"curves-repair-src"
    for i, original in enumerate(layouts):
        shape = original["bottle_shape"]
        if shape not in checked or not failed(i) or (pilot and i not in (1,2)):
            continue
        label = f"curves-repair-{i:02}"
        spec = dict(original, name=label, side_entry_m=checked[shape]["side_entry_m"],
                    reference_approach_extension_s=.95, seed=original["seed"]+2000)
        parent = read(STUDY/(original["name"]+".json"))
        files = {k:v for k,v in parent["files"].items() if "/curves-src/" not in k}
        files.update({str(SANDBOX/runtime.name/p.name):sha(p) for p in runtime.glob("*.py")})
        manifest = STUDY/(label+".json")
        sealed = dict(run_authorized=True, files=files, cases=[spec])
        if manifest.exists():
            assert read(manifest) == sealed
        else:
            write(manifest,sealed)
        result, = run("repair",i,i+1)
        records.append(result)
    if not pilot:
        write(DEST/"repair-outcomes.json",records)

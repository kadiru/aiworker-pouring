"""Collect side-entry supervision after failed lifts on the training split."""
import subprocess
from pathlib import Path
from curved_study import DEST, ROOT, HOST, SANDBOX, STUDY, read, run, sha, write


def side_manifest(original, filename, spec):
    runtime=STUDY/"curves-repair-src"
    parent=read(STUDY/(original["name"]+".json"))
    files={k:v for k,v in parent["files"].items() if "/curves-src/" not in k}
    files.update({str(SANDBOX/runtime.name/p.name):sha(p) for p in runtime.glob("*.py")})
    path=STUDY/filename
    manifest=dict(run_authorized=True,files=files,cases=[spec])
    if path.exists():
        assert read(path)==manifest
    else:
        write(path,manifest)
    return path


def direct_plan(label):
    """Use the side entry on remaining teaching runs after a native same-family lift."""
    plan=STUDY/(label+".json")
    spec,=read(plan)["cases"]
    i=int(label.split("-")[-1])
    family=spec["bottle_shape"].split("_")[0]
    pilot={"top":"curves-repair-01","double":"curves-repair-02"}.get(family)
    if i<6 or pilot is None:
        return plan
    files=list((HOST/"outputs/shape-flow-v1"/pilot).glob("*/*/metrics.json"))
    if not files or not read(files[0])["grasp_verified"]:
        return plan
    checked={r["shape"]:r for r in read(DEST/"side-entry-check.json") if r["clear"]}
    if spec["bottle_shape"] not in checked:
        return plan
    revised=dict(spec,side_entry_m=checked[spec["bottle_shape"]]["side_entry_m"],
                 reference_approach_extension_s=.95)
    return side_manifest(spec,f"curves-direct-{i:02}.json",revised)


def primary_receipts():
    """Resolve the immutable container's executed manifest for every native episode."""
    receipts=read(DEST/"train-outcomes.json")
    for r in receipts:
        receipt=r["receipt"]
        name=receipt["label"]
        inspected=subprocess.check_output(["docker","inspect","-f",
            "{{range .Config.Env}}{{println .}}{{end}}",receipt["container"]],text=True)
        path,=[Path(v.split("=",1)[1]).name for v in inspected.splitlines()
               if v.startswith("AIWORKER_AUTONOMY_BATCH=")]
        assert r["manifest_sha256"]==sha(STUDY/(name+".json"))
        actual,=read(STUDY/path)["cases"]
        original,=read(STUDY/(name+".json"))["cases"]
        assert all(actual[k]==v for k,v in original.items()) and actual["name"]==name
        r.update(parent_manifest_sha256=r["manifest_sha256"],executed_manifest=path,
                 manifest_sha256=sha(STUDY/path),side_entry_m=actual.get("side_entry_m",0.))
    return receipts


def failed(i):
    name = f"curves-train-{i:02}"
    paths = list((HOST/"outputs/shape-flow-v1"/name).glob("*/*/metrics.json"))
    return len(paths) == 1 and not read(paths[0])["grasp_verified"]


def collect(pilot=False):
    checked = {r["shape"]: r for r in read(DEST/"side-entry-check.json") if r["clear"]}
    layouts = [r["spec"] for r in read(DEST/"placements.json") if r["split"] == "train"]
    records = []
    primary=[] if pilot else primary_receipts()
    alternates={} if pilot else {r["shape"]:r for r in read(DEST/"reference-layout-check.json") if r["clear"]}
    for i, original in enumerate(layouts):
        shape = original["bottle_shape"]
        if not failed(i) or (pilot and i not in (1,2)):
            continue
        alternative = bool(primary and primary[i]["side_entry_m"]) or shape not in checked
        path = (alternates if alternative else checked).get(shape)
        if path is None:
            continue
        label = f"curves-repair-{i:02}"
        spec = dict(original, name=label, side_entry_m=path["side_entry_m"],
                    reference_approach_extension_s=.95, seed=original["seed"]+2000)
        if alternative:
            for key in ("source_xy","cup_world","swapped"):
                spec[key]=path[key]
        side_manifest(original,label+".json",spec)
        result, = run("repair",i,i+1)
        records.append(result)
    if not pilot:
        if not (DEST/"primary-outcomes.json").exists():
            write(DEST/"primary-outcomes.json",primary)
        write(DEST/"repair-outcomes.json",records)

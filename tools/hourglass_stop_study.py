"""Gate fresh hourglass layouts on two matched, visual, low-spill stops."""
import argparse
import subprocess
import time
from pathlib import Path

from audit_outline_transfer import particle_trace
from outline_transfer_study import FROZEN, run
from shape_dagger_study import HOST, ROOT, SANDBOX, STUDY, read, sha, write

TARGET = (("underestimate","target-06-1"),("late-flow","fresh-06-1"))
FRESH = (("swapped-a","target-06-1",.010,-.008),("swapped-b","fresh-06-1",-.008,.012),
         ("normal","fresh-06-0",.011,.006),("swapped-c","fresh-06-1",-.013,-.008))


def seal(path, value):
    if path.exists():
        assert read(path)==value, str(path)
    else:
        write(path,value)


def prepare(revision):
    root=STUDY/f"outline-v{revision}"
    src=STUDY/(root.name+"-src")
    root.mkdir(exist_ok=True)
    fit=STUDY/"gain-replay-dec7/fit.json"
    assert sha(STUDY/"viewpair-v1/paired.pt")==FROZEN
    registered=[]
    for split, entries in (("target",TARGET),("fresh",FRESH)):
        for i,(name,suffix,*shift) in enumerate(entries):
            parent="outline-v7-"+suffix
            previous=read(STUDY/(parent+".json"))
            base,=previous["cases"]
            label=f"{root.name}-{split}-{name}"
            repair=dict(base["outline_lift_transport"],cup_color_weights=read(fit)["weights"])
            case=dict(base,name=label,outline_lift_transport=repair)
            if shift:
                dx,dy=shift
                case["seed"]=827801+10*(revision-8)+i
                case["cup_world"]=[base["cup_world"][0]+dx,base["cup_world"][1]+dy,base["cup_world"][2]]
                case["source_xy"]=[base["source_xy"][0]+dy,base["source_xy"][1]-dx]
            files={k:v for k,v in previous["files"].items() if "/outline-v7-src/" not in k}
            assert files[case["shape_policy"]]==FROZEN
            files.update({str(SANDBOX/src.name/p.name):sha(p) for p in src.glob("*.py")})
            path=STUDY/(label+".json")
            seal(path,dict(run_authorized=True,files=files,cases=[case]))
            registered.append(dict(split=split,label=label,parent=parent,manifest_sha256=sha(path),
                                   seed=case["seed"],cup_world=case["cup_world"],source_xy=case["source_xy"]))
    seal(root/"registration.json",registered)
    return root,registered


def humanoid_batch_active():
    # The supervisor stays alive between its children's GPU allocations.
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args=path.read_bytes().split(b"\0")
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
        if (args and b"humanoid-sitting/" in args[0]
                and any(v.endswith(b"study.py") for v in args)
                and set(args).intersection((b"run",b"train",b"evaluate"))):
            return True
    return False


def guarded_run(item):
    label=item["label"]
    attempt=label
    interrupted=[]
    while True:
        receipt=ROOT/attempt/"completion.json"
        if not receipt.exists():
            while humanoid_batch_active():
                time.sleep(15)
        try:
            if not receipt.exists() or read(receipt)["stop_reason"] is None:
                row=run(item,attempt)
                row["interrupted_attempts"]=interrupted
                return row
        except subprocess.CalledProcessError:
            if not receipt.exists():
                raise
        if read(receipt)["stop_reason"]!="foreign_4090_job":
            raise RuntimeError(f"Check the launcher receipt for {attempt}")
        interrupted.append(attempt)
        attempt=f"{label}-retry-{len(interrupted)}"


def verify(root):
    report=read(root/"audit.json")
    groups=report["reports"]
    assert len(groups["target"])==len(TARGET)
    assert ("fresh" in groups)==all(r["pass"] for r in groups["target"])
    if "fresh" in groups:
        assert len(groups["fresh"])==len(FRESH)
    for rows in groups.values():
        for row in rows:
            assert row["manifest_sha256"]==sha(STUDY/(row["name"]+".json"))
            out=HOST/"outputs/shape-flow-v1"/row["receipt"]["label"]
            p,=[f.parent for f in out.glob("*/*/metrics.json")]
            assert sha(p/"episode.hdf5")==row["recording_sha256"]
            samples=read(p/"samples.json")
            decisions=read(p/"policy-decisions.json")
            assert len(samples)==len(decisions)
            rise=lambda s:s["cup_ml"]-samples[0]["cup_ml"]
            row["first_gain_over_005_ml_s"]=next((s["t"] for s in samples if rise(s)>.05),None)
            brake=next((r for r in decisions if r.get("stop_latched")),None)
            if brake is not None:
                row["diagnostics"]["at_brake"].update(
                    color_gain_ml=brake.get("color_gain_ml"),paired_gain_ml=brake.get("paired_gain_ml"),
                    trial_time_s=brake["t"])
    seal(root/"verified.json",report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("revision",type=int)
    parser.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    root,items=prepare(a.revision)
    if a.verify:
        verify(root)
        return
    reports={}
    for split in ("target","fresh"):
        rows=[]
        for item in items:
            if item["split"]!=split:
                continue
            row=guarded_run(item)
            folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/row["receipt"]["label"]).glob("*/*/metrics.json")]
            row["diagnostics"]=particle_trace(folder,read(folder/"parameters.json"))
            rows.append(row)
        reports[split]=rows
        seal(root/(split+".json"),rows)
        if split=="target" and not all(r["pass"] for r in rows):
            break
    seal(root/"audit.json",dict(revision=a.revision,checkpoint_sha256=FROZEN,
         color_fit_sha256=sha(STUDY/"gain-replay-dec7/fit.json"),registration=items,reports=reports))


if __name__=="__main__":
    main()

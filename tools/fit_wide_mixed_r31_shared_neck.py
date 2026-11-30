"""Test a shared bottle-neck proposal on an entire excluded batch of positions."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT/"wide-mixed-r30b"
STUDY = ROOT/"wide-mixed-r31"
sys.path.insert(0,str(STUDY/"src"))
from pour_guard_vision import locate_initial_source, make_bank, bottle_base_from_neck
from pour_size_autonomy import sha
from pour_wide_motion import MAX_TAIL_DROP_M
from fit_wide_mixed_r21 import fit_proposal
from fit_wide_mixed_r19 import neck_rows, replay
from fit_wide_mixed_r7 import shifted, erased
from fit_wide_mixed_r6 import folder,h5py,read,save
from extract_r19_neck import write_startup


def key(row):
    return row["name"].split("_test_")[1]


def main():
    assert torch.cuda.device_count()==1 and "4070" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    plan=read(PARENT/"plan.json")
    specs={key(r):r for r in plan["test"]}
    training=[]
    for row in neck_rows(ROOT/"wide-mixed-r30"):
        if any(rev in row["name"] for rev in ("_r28_test_","_r29_test_")):
            training.append(dict(row,frames=row["frames"][:16]))
    assert len(training)==60
    # Select initialization from a training revision. No test-revision weights or images enter the fit.
    proposal,fit=fit_proposal("12_normal",training,parent=ROOT/"wide-mixed-r29",
                              revisions=("r28","r29"),seed=2611296200,training_trials=60)
    held=read(PARENT/"completion.json")["test_cases"]
    assert len(held)==30 and not {r["recording_sha256"] for r in held}&{r["recording_sha256"] for r in training}
    banks={}
    for size in {tuple(r["bottle_size"]) for r in held}:
        relevant=[r for r in training if (specs[key(r)]["bottle_height_scale"],specs[key(r)]["bottle_diameter_scale"])==size]
        assert len(relevant)>=8
        frames=[r["frames"][0] for r in relevant]
        banks[size]=make_bank(frames,[r["uv"] for r in relevant],"source",aggregation="max",
                              gradient_clip=.04,source_mask_box=(10,7,38,39))
    artifact=STUDY/"shared-neck.pt"
    assert not artifact.exists()
    torch.save(dict(proposal=proposal,banks=banks),artifact)
    archive=STUDY/"inputs"/"neck-startup.h5"
    with h5py.File(archive,"x") as h:
        for case in held:
            path=folder(case)/"episode.hdf5"
            assert sha(path)==case["recording_sha256"]
            write_startup(h,path,case)
    results=[]
    for row in neck_rows(STUDY):
        spec=specs[key(row)]
        parent=torch.load(spec["checkpoint"],map_location="cpu",weights_only=False)
        primary=parent.get("source_heatmap")
        assert primary
        size=(spec["bottle_height_scale"],spec["bottle_diameter_scale"])
        state=dict(parent,source_heatmap_shared=dict(primary,proposal=proposal,refinement=banks[size]))
        variants=[("native",0,0),("shift_a",3,-4),("shift_b",-4,3),("erased",0,0)]
        outcomes=[]
        for kind,dx,dy in variants:
            frames=row["frames"]
            if dx or dy:
                frames=[shifted(f,dx,dy) for f in frames]
            elif kind=="erased":
                frames=[erased(f,row["uv"],i%2) for i,f in enumerate(frames)]
            uv,method,n=replay(frames,state)
            error=None
            if uv is not None:
                measured=bottle_base_from_neck(uv,row["cal"],row["lip"])
                expected=bottle_base_from_neck(row["uv"]+[dx,dy],row["cal"],row["lip"])
                error=float(1000*np.linalg.norm(measured[:2]-expected[:2]))
            passed=uv is None if kind=="erased" else error is not None and error<=2.5
            outcomes.append(dict(kind=kind,method=method,error_mm=error,frames=n,passed=passed))
        results.append(dict(name=row["name"],recording_sha256=row["recording_sha256"],views=outcomes))
        print(key(row),[(v["kind"],v["error_mm"]) for v in outcomes if not v["passed"]],flush=True)
    good=lambda v:v["passed"]
    passed=all(good(v) for r in results for v in r["views"])
    save(STUDY/"shared-replay.json",dict(passed=passed,fit=fit,
         training_recordings={r["name"]:r["recording_sha256"] for r in training},
         held_out_study=PARENT.name,parent_completion_sha256=sha(PARENT/"completion.json"),
         checkpoint_sha256=sha(artifact),max_error_mm=2.5,results=results))
    assert passed, "No live pours until all held-out and absent-bottle views pass."


if __name__=="__main__":
    main()

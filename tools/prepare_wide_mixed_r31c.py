"""Refit pair 12's proposal across the startup interval without changing acceptance thresholds."""
from pathlib import Path
import hashlib
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
PARENT=ROOT/"wide-mixed-r31b"
STUDY=ROOT/"wide-mixed-r31c"
sys.path.insert(0,str(STUDY/"src"))
from pour_guard_vision import project,bottle_base_from_neck
from pour_size_autonomy import sha
from pour_cup_locator import CupLocator
from fit_wide_mixed_r7 import dataset,train_epoch,shifted,erased
from fit_wide_mixed_r19 import replay
from fit_wide_mixed_r6 import decode,folder,h5py,read,save
from prepare_wide_mixed_r17 import identical


def startup(case):
    path=folder(case); spec=read(path/"parameters.json")
    recording=path/"episode.hdf5"
    assert sha(recording)==case["recording_sha256"]
    base=np.array(spec["cup_world"])+[-spec["source_xy"][1],spec["source_xy"][0],0.]
    lip=spec["declared_bottle_geometry"]["lip_height_m"]
    with h5py.File(recording) as f:
        obs=f["data/demo_0/obs"]
        cal=dict(K=f["calibration/task/intrinsics"][:],T=obs["task_world_T_camera"][0],table_z=base[2])
        uv=project(base+[0,0,lip],cal)
        frames=[decode(obs["task_image"][i],spec["image_encoding"]).copy() for i in range(41)]
    return dict(name=case["name"],uv=uv,frames=frames,cal=cal,lip=lip,validate=False,sha256=case["recording_sha256"])


def validate(row,state):
    results=[]
    for kind,dx,dy in (("native",0,0),("shift_a",3,-4),("shift_b",-4,3),("erased",0,0)):
        frames=row["frames"]
        if kind=="erased":
            frames=[erased(f,row["uv"],i%2) for i,f in enumerate(frames)]
        elif dx or dy:
            frames=[shifted(f,dx,dy) for f in frames]
        point,method,count=replay(frames,state)
        error=None
        if point is not None:
            actual=bottle_base_from_neck(point,row["cal"],row["lip"])[:2]
            truth=bottle_base_from_neck(row["uv"]+[dx,dy],row["cal"],row["lip"])[:2]
            error=float(1000*np.linalg.norm(actual-truth))
        passed=point is None if kind=="erased" else error is not None and error<=2.5
        results.append(dict(kind=kind,method=method,frames=count,error_mm=error,passed=passed))
    return dict(name=row["name"],recording_sha256=row["sha256"],views=results)


def main():
    assert torch.cuda.device_count()==1 and "4070" in torch.cuda.get_device_name()
    seed=26112982; torch.manual_seed(seed);torch.set_num_threads(2);rng=np.random.default_rng(seed)
    plan=read(PARENT/"plan.json");dev=read(PARENT/"development-results.json")
    assert dev["plan_sha256"]==sha(PARENT/"plan.json") and dev["completed"]==6 and dev["tolerance_passes"]==5
    fail,=[r for r in dev["cases"] if not r["within_particle_tolerance"]]
    assert fail["name"].endswith("12_normal") and fail["stop_reason"]=="localization_unconfirmed"
    assert all(r["measured_loss_particles"]==0 for r in dev["cases"]) and not list(PARENT.glob("test-*-results.json"))
    assert all(sha(p)==h for p,h in plan["checkpoints"].items())
    path=next(r["checkpoint"] for r in plan["development"] if r["name"]==fail["name"])
    keys={r["name"].split("_test_")[1] for r in plan["test"] if r["checkpoint"]==path}
    before=torch.load(path,weights_only=False,map_location="cpu")
    train=[]; checks=[]
    for revision in ("26","27b","28","29","30b"):
        rows=read(ROOT/("wide-mixed-r"+revision)/"completion.json")["test_cases"]
        for case in rows:
            if revision in ("28","29","30b") and case["bottle_size"]==fail["bottle_size"]:
                train.append(startup(case))
            if case["name"].split("_test_")[1] in keys:
                checks.append((case,"held_out_revision" if revision in ("26","27b") else "fit_revision"))
    checks.extend((r,"targeted_development") for r in dev["cases"] if r["name"].split("_development_")[1] in keys)
    images,uv,present=dataset(train)
    model=CupLocator().cuda()
    model.load_state_dict(before["whole_bottle_startup"]["proposal"]["state"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001)
    yy,xx=torch.meshgrid(torch.arange(96,device="cuda"),torch.arange(96,device="cuda"),indexing="ij")
    for _ in range(36):
        train_epoch(model,opt,images,uv,present,rng,xx,yy)
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    identity=hashlib.sha256(b"".join(v.numpy().tobytes() for v in weights.values())).hexdigest()
    proposal=dict(kind="cup_heatmap",identity=identity,state=weights)
    state=dict(before,whole_bottle_startup=dict(before["whole_bottle_startup"],proposal=proposal))
    results=[dict(validate(startup(case),state),split=split) for case,split in checks]
    passed=all(v["passed"] for r in results for v in r["views"])
    print("proposal replay failures",[(r["name"],v["kind"],v["error_mm"]) for r in results for v in r["views"] if not v["passed"]],flush=True)
    fit=STUDY/"proposal-replay.json"
    save(fit,dict(passed=passed,epochs=36,seed=seed,training={r["name"]:r["sha256"] for r in train},
                  positive_images=int(present.sum()),training_images=len(images),results=results,identity=identity))
    assert passed
    dest=STUDY/Path(path).name;assert not dest.exists()
    torch.save(state,dest);actual=torch.load(dest,map_location="cpu",weights_only=False)
    assert identical(actual,state)
    actual["whole_bottle_startup"]["proposal"]=before["whole_bottle_startup"]["proposal"]
    assert identical(actual,before)
    sources={p.name:sha(p) for p in (STUDY/"src").glob("*.py")}
    assert sources==read(PARENT/"geometry.json")["sources"]
    previous=plan["checkpoints"].pop(path);plan["checkpoints"][str(dest)]=sha(dest)
    frozen=STUDY/"frozen-controller.json"
    save(frozen,dict(passed=True,parent_checkpoint_sha256=previous,candidate_sha256=sha(dest),
         unique_changed_field="whole_bottle_startup.proposal",runtime_sources=sources,parent_plan_sha256=dev["plan_sha256"]))
    for part,start in (("development",2611298100),("test",2611298200)):
        for i,s in enumerate(plan[part]):
            s.update(name=s["name"].replace("_r31b_","_r31c_"),seed=start+i)
            if s["checkpoint"]==path:s["checkpoint"]=str(dest)
    plan["test_shards"]=[[n.replace("_r31b_","_r31c_") for n in group] for group in plan["test_shards"]]
    plan["development_empty_lag_cases"]=[n.replace("_r31b_","_r31c_") for n in plan["development_empty_lag_cases"]]
    plan["controller_scope"]="Full-startup pair 12 neck proposal. Frozen whole-bottle verification and pouring controller."
    for p in (PARENT/"plan.json",PARENT/"development-results.json",PARENT/"position-selection.json",fit,frozen):
        plan["prerequisite_reports"][str(p)]=sha(p)
    for n in ("calibration.json","empty-replay.json","position-selection.json"):
        shutil.copy2(PARENT/n,STUDY/n)
    save(STUDY/"plan.json",plan)


if __name__=="__main__":
    main()

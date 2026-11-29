"""Seal six localization repairs and test on the same displacement distribution as r29."""
from copy import deepcopy
import shutil
import torch

from prepare_wide_mixed_r29 import screen_positions
from preflight_sized_autonomy import collision_meshes,scan
from fit_wide_mixed_r30_bottles import BOTTLES,CUP,PARENT,ROOT,STUDY,read,save,sha
from prepare_wide_mixed_r28 import freeze_detectors
from prepare_wide_mixed_r8 import suffix


def main():
    torch.set_num_threads(1)
    targets=(*BOTTLES,CUP)
    anchor=ROOT/"wide-mixed-r28"
    plan=read(PARENT/"plan.json")
    prev=read(PARENT/"completion.json")
    assert prev["plan_sha256"]==sha(PARENT/"plan.json")
    def accepted(row):
        return row["measured_loss_particles"]<=2 and set(row["failure_reasons"])<={"measured_spill"}
    missed=[r for r in prev["test_cases"] if not accepted(r)]
    assert {suffix(r) for r in missed}==set(targets) and all(r["stop_reason"]=="localization_unconfirmed" for r in missed)
    neck,cup=(read(STUDY/n) for n in ("neck-replay.json","cup-startup-replay.json"))
    assert set(neck["cases"])==set(BOTTLES) and neck["passed"] and cup["passed"]
    assert neck["parent_plan_sha256"]==cup["parent_plan_sha256"]==prev["plan_sha256"]
    sources={p.name:sha(p) for p in sorted((STUDY/"src").glob("*.py"))}
    assert sources==read(PARENT/"geometry.json")["sources"]
    parents={suffix(s):s for s in plan["test"]}
    assert plan["checkpoints"]==read(anchor/"plan.json")["checkpoints"]
    replacements,changes=freeze_detectors(plan,parents,neck,cup,BOTTLES,CUP,STUDY)
    frozen=STUDY/"frozen-controller.json"
    save(frozen,dict(passed=True,changed=changes,runtime_sources=sources,unchanged_checkpoints=len(plan["checkpoints"])-len(changes),
                     parent_plan_sha256=prev["plan_sha256"],baseline_at_two_particles=sum(accepted(r) for r in prev["test_cases"])))
    development=[]
    for i,key in enumerate(targets):
        spec=deepcopy(parents[key])
        spec.update(name="SA_A_wide_mixed_r30_development_"+key,seed=2611294010+i,
                    study_split="development",checkpoint=replacements[spec["checkpoint"]])
        development.append(spec)
    # Anchor the fresh draws to r28, just as r29 did. Avoid a random walk away from the original task.
    plan["test"]=read(anchor/"plan.json")["test"]
    for s in plan["test"]:
        s["checkpoint"]=replacements.get(s["checkpoint"],s["checkpoint"])
    selected,geometry,draws,screen=screen_positions(plan,sources,261129300,2611294200,"_r30_",2,prev["plan_sha256"])
    geometry_dev=[]
    stage,opened,closed=collision_meshes()
    for s in development:
        ckpt=torch.load(s["checkpoint"],map_location="cpu",weights_only=False)
        geometry_dev.append(scan(stage,s,ckpt,opened,closed))
    assert all(c["passed"] for c in geometry_dev)
    plan.pop("development_evidence_study")
    plan.update(development=development,test=selected,test_shards=[[s["name"] for s in selected[i:i+2]] for i in range(0,30,2)],
                provisional_particle_limit=2,development_requires_strict_zero=False,
                controller_scope="Five bottle startup models and the pair 07 cup heatmap. Frozen motion and stop logic. Up to two measured particles allowed.")
    for path in (PARENT/"plan.json",PARENT/"completion.json",anchor/"plan.json",frozen,draws,screen,
                 STUDY/"neck-replay.json",STUDY/"cup-startup-replay.json",STUDY/"cup-calibration.json"):
        plan["prerequisite_reports"][str(path)]=sha(path)
    for name in ("calibration.json","empty-replay.json"):
        shutil.copy2(PARENT/name,STUDY/name)
    save(STUDY/"plan.json",plan)
    save(STUDY/"geometry.json",dict(passed=True,plan_sha256=sha(STUDY/"plan.json"),sources=sources,
                                    cases=geometry_dev+geometry,scope="Six original failures and thirty new collision-screened placements."))


if __name__=="__main__":
    main()

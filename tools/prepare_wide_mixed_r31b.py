"""Seal shared whole-bottle verification, six failed starts, and independent position draws."""
from copy import deepcopy
from pathlib import Path
import shutil
import torch
from prepare_wide_mixed_r29 import screen_positions
from preflight_sized_autonomy import STUDY, collision_meshes,scan,sha
from prepare_wide_mixed_r17 import identical
from fit_wide_mixed_r6 import read,save

ROOT=STUDY.parent
PARENT=ROOT/"wide-mixed-r30b"


def main():
    assert STUDY.name=="wide-mixed-r31b" and not list(STUDY.glob("*-batch.json"))
    torch.set_num_threads(1)
    report=read(STUDY/"body-replay.json")
    previous=read(PARENT/"completion.json")
    assert report["passed"] and len(report["results"])==60 and all(v["passed"] for r in report["results"] for v in r["views"])
    assert report["artifact_sha256"]==sha(STUDY/"body.pt") and report["shared_artifact_sha256"]==sha(ROOT/"wide-mixed-r31"/"shared-neck.pt")
    plan=read(PARENT/"plan.json")
    assert previous["plan_sha256"]==sha(PARENT/"plan.json") and previous["allowed_loss_particles"]==2
    assert all(sha(p)==h for p,h in plan["checkpoints"].items())
    failed=[r for r in previous["test_cases"] if not r["within_particle_tolerance"]]
    key=lambda r:r["name"].split("_test_")[1]
    assert {key(r) for r in failed}=={"00_swap","04_swap","07_normal","12_normal","12_swap","14_normal"}
    assert all(r["stop_reason"]=="localization_unconfirmed" and r["measured_loss_particles"]==0 for r in failed)
    body=torch.load(STUDY/"body.pt",weights_only=False,map_location="cpu")
    shared=torch.load(ROOT/"wide-mixed-r31"/"shared-neck.pt",weights_only=False,map_location="cpu")
    specs={key(r):r for r in plan["test"]}
    checkpoints={};proofs={}
    for spec in plan["test"]:
        path=spec["checkpoint"];size=(spec["bottle_height_scale"],spec["bottle_diameter_scale"])
        geom=spec["declared_bottle_geometry"]; dest=STUDY/Path(path).name
        artifact=dict(body,proposal=shared["proposal"],refinement=shared["banks"][size],
                      lip=geom["lip_height_m"],radius=geom["outer_body_diameter_m"]/2)
        if path in proofs:
            assert proofs[path]["size"]==list(size)
            continue
        before=torch.load(path,map_location="cpu",weights_only=False)
        assert "whole_bottle_startup" not in before and not dest.exists()
        torch.save(dict(before,whole_bottle_startup=artifact),dest)
        actual=torch.load(dest,map_location="cpu",weights_only=False)
        assert identical(actual.pop("whole_bottle_startup"),artifact) and identical(actual,before)
        checkpoints[str(dest)]=sha(dest)
        proofs[path]=dict(dest=str(dest),size=list(size),parent=sha(path),candidate=checkpoints[str(dest)])
    sources={p.name:sha(p) for p in (STUDY/"src").glob("*.py")}
    parent_sources=read(PARENT/"geometry.json")["sources"]
    assert set(sources)-set(parent_sources)=={"pour_bottle_presence.py"}
    assert {k for k in parent_sources if sources.get(k)!=parent_sources[k]}=={"pour_guard_vision.py"}
    frozen=STUDY/"frozen-controller.json"
    save(frozen,dict(passed=True,checkpoints=proofs,unique_changed_field="whole_bottle_startup",
         runtime_sources=sources,parent_plan_sha256=previous["plan_sha256"]))
    development=[]
    for i,row in enumerate(failed):
        spec=deepcopy(specs[key(row)])
        spec.update(name="SA_A_wide_mixed_r31b_development_"+key(row),study_split="development",
                    seed=2611297010+i,checkpoint=proofs[spec["checkpoint"]]["dest"])
        development.append(spec)
    anchor=ROOT/"wide-mixed-r28"
    plan["test"]=read(anchor/"plan.json")["test"]
    for s in plan["test"]:
        s["checkpoint"]=proofs[specs[key(s)]["checkpoint"]]["dest"]
    plan["checkpoints"]=checkpoints
    selected,geometry,draws,screen=screen_positions(plan,sources,261129770,2611297200,"_r31b_",2,previous["plan_sha256"])
    stage,opened,closed=collision_meshes()
    targeted=[scan(stage,s,torch.load(s["checkpoint"],map_location="cpu",weights_only=False),opened,closed) for s in development]
    assert all(r["passed"] for r in targeted)
    plan.update(development=development,test=selected,test_shards=[[s["name"] for s in selected[i:i+2]] for i in range(0,30,2)],
                development_empty_lag_cases=[s["name"] for s in development if s["expected_stop"]=="bottle_empty"],
                controller_scope="Shared whole-bottle verification at startup. Frozen cup perception, grasp, motion and stop logic.")
    for p in (PARENT/"plan.json",PARENT/"completion.json",anchor/"plan.json",frozen,draws,screen,STUDY/"body-replay.json"):
        plan["prerequisite_reports"][str(p)]=sha(p)
    for f in ("calibration.json","empty-replay.json"):
        shutil.copy2(PARENT/f,STUDY/f)
    save(STUDY/"plan.json",plan)
    save(STUDY/"geometry.json",dict(passed=True,plan_sha256=sha(STUDY/"plan.json"),sources=sources,cases=targeted+geometry))


if __name__=="__main__":
    main()

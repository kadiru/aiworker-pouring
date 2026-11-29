"""Seal a fresh, position-only replication of the frozen r28 pouring controller."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from preflight_sized_autonomy import STUDY, collision_meshes, scan, sha
from prepare_wide_mixed_r10 import shift

PARENT = STUDY.parent/"wide-mixed-r28"
LAYOUT_SEED = 261128299
EPISODE_SEED = 2611289900


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    with path.open("x") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")


def screen_positions(plan,sources,layout_seed,episode_seed,name_prefix,particle_limit,parent_digest):
    rng=np.random.default_rng(layout_seed)
    # Independent, radially uniform draws in the table plane. Each matched pair
    # exchanges offsets when bottle and cup exchange sides.
    angles=rng.uniform(-np.pi,np.pi,(15,20,2))
    radii=rng.uniform(.010,.025,angles.shape)
    draws=np.stack((np.cos(angles),np.sin(angles)),axis=-1)*radii[...,None]
    preregister=STUDY/"position-draws.json"
    save(preregister,dict(layout_seed=layout_seed,episode_seed=episode_seed,offsets_m=draws.tolist(),
         rule="First draw where both orientations pass the existing geometry screen",
         allowed_particles=particle_limit,parent_plan_sha256=parent_digest,checkpoints=plan["checkpoints"]))
    stage,opened,closed=collision_meshes()
    selected,checks,log=[],[],[]
    for i,alternatives in enumerate(draws):
        group=[s for s in plan["test"] if s["pair_index"]==i]
        assert [s["swapped"] for s in group]==[False,True]
        states=[torch.load(s["checkpoint"],map_location="cpu",weights_only=False) for s in group]
        for j,offsets in enumerate(alternatives,1):
            pair=deepcopy(group)
            for h,spec in enumerate(pair):
                shift(spec,*(offsets[::-1] if spec["swapped"] else offsets))
                spec.update(name=spec["name"].replace("_r28_",name_prefix),seed=episode_seed+2*i+h)
                assert {k for k in spec if spec[k]!=group[h][k]}=={"cup_world","source_xy","name","seed"}
            verified=[]
            for spec,model in zip(pair,states):
                try:
                    row=scan(stage,spec,model,opened,closed)
                except ValueError as exc:
                    row=dict(name=spec["name"],passed=False,failures=[str(exc)])
                verified.append(row)
            log.append(dict(pair=i,draw=j,offsets_m=offsets.tolist(),cases=verified))
            with (STUDY/"screen-progress.jsonl").open("a") as out:
                out.write(json.dumps(dict(pair=i,draw=j,passed=all(c["passed"] for c in verified)))+"\n")
            if all(c["passed"] for c in verified):
                checks.extend(verified)
                selected.extend(pair)
                break
        else:
            save(STUDY/"incomplete-screen.json",log)
            raise RuntimeError(f"No mutually feasible draw for pair {i}")
    assert len(selected)==len({s["seed"] for s in selected})==30
    assert all(c["passed"] for c in checks)
    screen=STUDY/"position-selection.json"
    save(screen,dict(passed=True,attempts=log,draws_sha256=sha(preregister),runtime_sources=sources))
    return selected,checks,preregister,screen


def main():
    assert STUDY.name=="wide-mixed-r29" and not list(STUDY.glob("*-batch.json"))
    torch.set_num_threads(1)
    plan = read(PARENT/"plan.json")
    original = read(PARENT/"completion.json")
    assert sha(PARENT/"plan.json")==original["plan_sha256"] and original["development"]["strict_passes"]==4
    assert all(sha(p)==h for p,h in plan["checkpoints"].items())
    sources = {p.name:sha(p) for p in sorted((STUDY/"src").glob("*.py"))}
    assert sources==read(PARENT/"geometry.json")["sources"]
    selected,checks,preregister,screen = screen_positions(plan,sources,LAYOUT_SEED,EPISODE_SEED,"_r29_",1,original["plan_sha256"])
    plan.update(test=selected,test_shards=[[s["name"] for s in selected[i:i+2]] for i in range(0,30,2)],
                provisional_particle_limit=1,development_evidence_study=PARENT.name,
                controller_scope="Position-only replication of r28. Frozen runtime, checkpoints and stops. One lost particle allowed per otherwise successful trial.")
    for path in (PARENT/"plan.json", PARENT/"completion.json", PARENT/"development-results.json",
                 PARENT/"geometry.json",preregister,screen):
        plan["prerequisite_reports"][str(path)]=sha(path)
    for filename in ("calibration.json","empty-replay.json"):
        shutil.copy2(PARENT/filename,STUDY/filename)
    frozen=STUDY/"plan.json"
    save(frozen,plan)
    save(STUDY/"geometry.json",dict(passed=True,plan_sha256=sha(frozen),cases=checks,sources=sources,
         scope="Collision screening of 30 fresh placements. Development evidence comes from the frozen r28 controller."))
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    main()

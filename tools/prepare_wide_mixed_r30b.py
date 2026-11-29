"""Fit and validate pair 07's color height using independent archived simulation episodes."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "wide-mixed-r30"
STUDY = ROOT / "wide-mixed-r30b"
sys.path.insert(0, str(STUDY / "src"))
from pour_size_autonomy import settled_rgb_weight, sha, validate_rgb_calibration
from prepare_wide_mixed_r17 import identical
from fit_wide_mixed_r6 import folder, read, save

TRAIN = ("20", "22", "24", "28", "30")
VALID = ("11", "12", "21", "23", "26", "27b")
KNOTS = (.51, .555, .57, .635)


def observations(revision, side):
    study = ROOT / ("wide-mixed-r" + revision)
    development = revision == "30"
    report = read(study / ("development-results.json" if development else "completion.json"))
    case, = [r for r in report["cases" if development else "test_cases"]
             if r["name"].endswith("07_" + side)]
    path = folder(case)
    decisions = read(path / "policy-decisions.json")
    samples = read(path / "samples.json")
    end = next(i for i, d in enumerate(decisions) if d["stop_latched"])
    assert decisions[end]["stop_latched"] == ("bottle_empty" if side == "normal" else "cup_near_full")
    times = np.array([s["t"] for s in samples])
    frames = []
    for d in decisions[end-5:end+1]:
        view = d["sized_cup_perception"]
        assert view["valid"]
        rgb, color = (view["filtered"][k] for k in ("rgb", "color"))
        original = view.get("guard_filtered", view["filtered"])["color"]
        i = int(abs(times-d["t"]).argmin())
        assert abs(times[i]-d["t"]) < .051
        frames.append([rgb, color, original, samples[i]["cup_fill_fraction"]])
    return dict(name=case["name"], side=side, split="train" if revision in TRAIN and side=="normal" else "validation",
                frames=frames, decisions_sha256=sha(path/"policy-decisions.json"), samples_sha256=sha(path/"samples.json"),
                recording_sha256=case["recording_sha256"])


def fit(config):
    rows = [observations(rev, "normal") for rev in TRAIN+VALID]
    rows.extend(observations(rev, "swap") for rev in ("11","12","20","21","22","23","24","26","28","29"))
    frames = [frame for r in rows if r["split"]=="train" for frame in r["frames"]]
    _,color,raw,truth = torch.tensor(frames, dtype=torch.float64, device="cuda").T
    weights = color.new_tensor([settled_rgb_weight(v,KNOTS) for v in raw.tolist()])
    grid = torch.arange(36, device=color.device, dtype=color.dtype)[:,None] / 1000
    bias = float(grid[(color+grid*weights-truth).abs().mean(1).argmin(),0])
    residual = dict(knots=list(KNOTS), bias=bias, geometry=config["rgb_height_calibration"]["draining"]["geometry"])
    validate_rgb_calibration(residual,residual["geometry"])
    checks=[]
    for row in rows:
        rgb,color,raw,truth = np.array(row["frames"]).T
        delta = bias*np.array([settled_rgb_weight(v,KNOTS) for v in raw])
        final = color+delta
        mae = [float(abs(x-truth).mean()) for x in (color,final)]
        gap = [float(abs(x[-1]-rgb[-1])) for x in (color,final)]
        if row["side"]=="normal":
            passed = mae[1]<mae[0] and gap[1]<config["agreement_limit"] and abs(final[-1]-truth[-1])<.035
        else:
            passed = np.array_equal(color,final)
        row.update(color_mae=mae, stop_disagreement=gap, passed=bool(passed))
        checks.append(bool(passed))
    report = dict(passed=all(checks), method="Bounded supervised L1 grid fit on six consecutive pre-stop frames per episode",
                  draining_color_residual=residual, agreement_limit=config["agreement_limit"], rows=rows)
    save(STUDY/"color-fit.json",report)
    print("color calibration",bias,"failed",[r["name"] for r in rows if not r["passed"]],flush=True)
    assert report["passed"]
    return residual


def main():
    assert torch.cuda.device_count()==1 and "4070" in torch.cuda.get_device_name()
    plan = read(PARENT/"plan.json")
    dev = read(PARENT/"development-results.json")
    assert dev["plan_sha256"]==sha(PARENT/"plan.json") and len(dev["cases"])==6 and dev["tolerance_passes"]==5
    failed, = [r for r in dev["cases"] if not r["within_particle_tolerance"]]
    assert failed["name"].endswith("07_normal") and failed["failure_reasons"]==["sized_perception_stop_unconfirmed"]
    assert all(r["measured_loss_particles"]==0 for r in dev["cases"]) and not list(PARENT.glob("test-*-results.json"))
    assert all(sha(p)==h for p,h in plan["checkpoints"].items())
    path = next(r["checkpoint"] for r in plan["development"] if r["name"]==failed["name"])
    before = torch.load(path,weights_only=False,map_location="cpu")
    cfg = before["sized_cup_perception"]
    assert "draining_color_residual" not in cfg
    residual = fit(cfg)
    dest = STUDY/Path(path).name
    assert not dest.exists()
    torch.save(dict(before,sized_cup_perception=dict(cfg,draining_color_residual=residual)),dest)
    actual=torch.load(dest,weights_only=False,map_location="cpu")
    assert actual["sized_cup_perception"].pop("draining_color_residual")==residual and identical(actual,before)
    sources={p.name:sha(p) for p in (STUDY/"src").glob("*.py")}
    previous=read(PARENT/"geometry.json")["sources"]
    assert previous.keys()==sources.keys() and {k for k in sources if sources[k]!=previous[k]}=={"pour_size_autonomy.py"}
    original=plan["checkpoints"].pop(path)
    plan["checkpoints"][str(dest)]=sha(dest)
    save(STUDY/"frozen-controller.json",dict(passed=True,parent_sha256=original,candidate_sha256=sha(dest),
         unchanged_checkpoints=len(plan["checkpoints"])-1,unique_changed_field="sized_cup_perception.draining_color_residual",
         runtime_sources=sources,parent_plan_sha256=dev["plan_sha256"]))
    for part,seed in (("development",2611295010),("test",2611295200)):
        for i,spec in enumerate(plan[part]):
            spec.update(name=spec["name"].replace("_r30_","_r30b_"),seed=seed+i)
            if spec["checkpoint"]==path:
                spec["checkpoint"]=str(dest)
    plan["test_shards"]=[[n.replace("_r30_","_r30b_") for n in group] for group in plan["test_shards"]]
    plan["development_empty_lag_cases"]=[n.replace("_r30_","_r30b_") for n in plan["development_empty_lag_cases"]]
    assert not plan.get("development_evidence_study") and plan["provisional_particle_limit"]==2
    assert set(plan["checkpoints"])=={s["checkpoint"] for s in plan["test"]}
    plan["controller_scope"]="Revision 30 startup fixes plus pair 07 mid-fill color calibration during draining."
    for report in (PARENT/"plan.json",PARENT/"development-results.json",PARENT/"position-selection.json",
                   STUDY/"color-fit.json",STUDY/"frozen-controller.json"):
        plan["prerequisite_reports"][str(report)]=sha(report)
    for filename in ("calibration.json","empty-replay.json","position-selection.json"):
        shutil.copy2(PARENT/filename,STUDY/filename)
    save(STUDY/"plan.json",plan)


if __name__=="__main__":
    main()

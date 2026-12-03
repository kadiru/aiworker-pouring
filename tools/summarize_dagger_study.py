"""Audit held lifts, stop timing and paired full-task outcomes from completed native runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "shape-flow-v1"
OUTPUT = ROOT.parents[1] / "outputs" / "shape-flow-v1"


def read(path):
    return json.loads(path.read_text())


def run_receipt(label):
    raw = read(ROOT / label / "completion.json")
    assert raw["stop_reason"] is None and raw["state"]["ExitCode"] == 0 and not raw["state"]["OOMKilled"]
    devices = raw["limits"]["DeviceRequests"][0]["DeviceIDs"]
    assert devices == ["GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4"]
    return dict(label=label, container=raw["container"], finished_utc=raw["state"]["FinishedAt"],
                gpu=devices[0], network=raw["limits"]["NetworkMode"], elapsed_wall_s=raw["elapsed"])


def stop_measurements(samples, first_stop, quantum):
    row = None if first_stop is None else min(samples, key=lambda item: abs(item["t"] - first_stop))
    limit_window = []
    residual_at_limit = None
    for sample in samples:
        if abs(sample["bottle_tilt_deg"]) < 163 or sample["bottle_ml"] <= 2 * quantum:
            limit_window.clear()
            continue
        limit_window.append(sample)
        while len(limit_window) > 1 and limit_window[1]["t"] <= sample["t"] - 1:
            limit_window.pop(0)
        if sample["t"] - limit_window[0]["t"] >= .99:
            volume = [item["bottle_ml"] for item in limit_window]
            if max(volume) - min(volume) <= 2 * quantum:
                residual_at_limit = sample["bottle_ml"]
    return dict(stop_source_ml=None if row is None else row["bottle_ml"],
                stop_cup_height=None if row is None else row["cup_fill_fraction"],
                stop_cup_gain_ml=None if row is None else row["cup_ml"] - samples[0]["cup_ml"],
                max_tilt_deg=max(abs(item["bottle_tilt_deg"]) for item in samples),
                retained_ml_during_stable_tilt_limit=residual_at_limit)


def transport_measurements(samples, spec):
    """Offline geometry of the held bottle relative to the receiving rim."""
    lip = spec["declared_bottle_geometry"]["lip_height_m"]
    cup = spec["cup_world"]
    rim = spec["declared_cup_geometry"]
    best_offset = None
    peak_tilt = None
    over_rim = False
    for row in samples:
        if not (row["grasp_verified"] and row["both_fingers"] and row["bottle_base_height_m"] > .025):
            continue
        x, y, z, w = row["bottle_quat_xyzw"]
        px, py, pz = row["bottle_pose_xyz"]
        tilt = abs(row["bottle_tilt_deg"])
        peak_tilt = tilt if peak_tilt is None else max(peak_tilt, tilt)
        if pz + lip * (1 - 2 * (x*x + y*y)) <= cup[2] + rim["rim_z_m"]:
            continue
        dx = px + lip * 2 * (x*z + w*y) - cup[0]
        dy = py + lip * 2 * (y*z - w*x) - cup[1]
        lateral = math.hypot(dx, dy)
        best_offset = lateral if best_offset is None else min(best_offset, lateral)
        over_rim |= lateral <= rim["rim_radius_m"]
    return dict(held_lip_over_rim=over_rim, best_held_lip_offset_m=best_offset,
                peak_tilt_with_bilateral_lift_deg=peak_tilt)


def main(revision):
    destination = STUDY / "dagger-v1"
    development = read(destination / f"dev-{revision}.json")
    splits = [("dev", development, 6)]
    if development["all_passed"]:
        splits.append(("test", read(destination / f"test-{revision}.json"), 12))
    else:
        assert not any(OUTPUT.glob(f"dagger-{revision}-test-*"))
    rows, receipts = [], []
    for split, report, count in splits:
        for i in range(count):
            label = f"dagger-{revision}-{split}-{i}"
            receipts.append(run_receipt(label))
            manifest = STUDY / (label + ".json")
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            cases = {case["name"] for case in read(manifest)["cases"]}
            pair = [r for r in report["cases"] if r["name"] in cases]
            assert {r["name"] for r in pair} == cases and len(pair) == 2
            assert {r["arch"] for r in pair} == {"flat", "routed"}
            folders = {read(p)["name"]: p.parent for p in (OUTPUT / label).glob("*/*/parameters.json")}
            assert set(folders) == cases
            for r in pair:
                assert r["manifest_sha256"] == digest
                folder = folders[r["name"]]
                samples = read(folder / "samples.json")
                metrics = read(folder / "metrics.json")
                first_physical = next((item["t"] for item in samples if item["grasp_verified"]), None)
                first_stop = r["stop_time_s"]
                quantum = metrics["spill"]["particle_quantum_ml"]
                rows.append(dict(split=split, layout=i, policy=r["arch"], shape=r["shape"],
                    swapped=r["swap"], physical_lift_s=first_physical, visual_lift_s=r["visual_lift_s"],
                    stage=r["last_stage"], peak_lift_mm=1000*max(item["bottle_base_height_m"] for item in samples),
                    bilateral_contact=any(item["both_fingers"] for item in samples),
                    premature_stop=r["premature_stop"], spill_particles=r["spill_particles"],
                    accepted=r.get("accepted"), strict=r.get("strict"), delivered_ml=r.get("delivered_ml"),
                    failures=r.get("failures"), **stop_measurements(samples, first_stop, quantum),
                    **transport_measurements(samples, read(folder / "parameters.json"))))
    summaries = {}
    for split, _, _ in splits:
        for arch in ("flat", "routed"):
            group = [r for r in rows if r["split"] == split and r["policy"] == arch]
            counts = dict(starts=len(group), physical_lifts=sum(r["physical_lift_s"] is not None for r in group),
                confirmed_lifts=sum(r["visual_lift_s"] is not None and r["physical_lift_s"] is not None for r in group),
                premature_stops=sum(r["premature_stop"] for r in group),
                lost_particles=sum(r["spill_particles"] for r in group))
            if split == "test":
                counts.update(transfers=sum(r["delivered_ml"] > 2 for r in group),
                    held_lip_over_rim=sum(r["held_lip_over_rim"] for r in group),
                    accepted=sum(r["accepted"] for r in group), strict=sum(r["strict"] for r in group))
            summaries[f"{split}_{arch}"] = counts
    paired = None
    if development["all_passed"]:
        outcomes = {(r["layout"], r["policy"]): r["accepted"] for r in rows if r["split"] == "test"}
        routed_only = sum(outcomes[i,"routed"] and not outcomes[i,"flat"] for i in range(12))
        flat_only = sum(outcomes[i,"flat"] and not outcomes[i,"routed"] for i in range(12))
        n = routed_only + flat_only
        p = min(1., 2 * sum(math.comb(n,k) for k in range(min(routed_only,flat_only)+1)) / 2**n)
        paired = dict(layouts=12, routed_only=routed_only, flat_only=flat_only, exact_mcnemar_p=p)
    result = dict(scope="Isaac Sim only", revision=revision, full_evaluation_ran=development["all_passed"],
                  counts=summaries, paired=paired, receipts=receipts, trials=rows)
    path = destination / f"audit-{revision}.json"
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", type=int)
    main(parser.parse_args().revision)

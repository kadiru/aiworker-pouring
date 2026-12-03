"""Compare each live visual stop or timeout to the synchronized physics measurement."""
import argparse
from pathlib import Path

from shape_dagger_study import HOST, STUDY, read, write
from summarize_dagger_study import run_receipt


def inspect(folder):
    samples = read(folder / "samples.json")
    decisions = read(folder / "policy-decisions.json")
    spec = read(folder / "parameters.json")
    assert len(samples) == len(decisions)
    first = samples[0]["cup_ml"]
    active = [(i, d) for i, d in enumerate(decisions) if "gain_probability" in d]
    brake = next(((i, d) for i, d in active if d.get("stop_latched")), None)
    arrival = next((s for s in samples if s["cup_ml"] - first >= 2), None)
    # ever_table_ml records first contact with the table, even if a particle later moves.
    first_table = next((s for s in samples if s["ever_table_ml"] > 0), None)
    tilts = [abs(d["tilt_deg"]) for _, d in active if d.get("stop_latched") is None]
    result = dict(
        name=spec["name"],
        peak_prebrake_tilt_deg=max(tilts, default=None),
        final_bottle_ml=samples[-1]["bottle_ml"],
        first_2ml_s=arrival["t"] if arrival else None,
        first_table_spill_s=first_table["t"] if first_table else None,
        stop=None,
    )
    if brake:
        i, decision = brake
        assert i > 0 and abs(decision["t"] - samples[i - 1]["t"]) < .002
        result["stop"] = dict(
            reason=decision["stop_latched"],
            time_s=decision["t"],
            seconds_after_2ml=decision["t"] - arrival["t"] if arrival else None,
            measured_gain_ml=samples[i - 1]["cup_ml"] - first,
            estimated_gain_ml=decision["gain_ml"],
            gain_probability=decision["gain_probability"],
        )
    return result


def audit(revision):
    weights = STUDY / "transport-v1"
    report = read(weights / f"test-{revision}.json")
    output = []
    for receipt in report["receipts"]:
        directory = HOST / "outputs" / "shape-flow-v1" / receipt["label"]
        for metrics in sorted(directory.glob("*/*/metrics.json")):
            output.append(inspect(metrics.parent))
    observed = {row["name"]: row for row in output}
    assert len(observed) == len(output) == len(report["cases"])
    for trial in report["cases"]:
        row = observed[trial["name"]]
        assert row["first_2ml_s"] == trial["first_2ml_s"]
        if trial["visual_call_actual_gain_ml"] is not None:
            assert row["stop"]["measured_gain_ml"] == trial["visual_call_actual_gain_ml"]
    write(weights / f"brake-audit-{revision}.json", dict(
        scope="Isaac Sim fresh paired tests. Cup gain is net of trial-start inventory.",
        fit_receipt=run_receipt("transport-fit-v1"),
        cases=output,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", type=int)
    audit(parser.parse_args().revision)

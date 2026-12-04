"""Audit the first 2 mL separately from losses after that milestone."""
import json
from collections import Counter

from curved_study import DEST, HOST, STUDY, read, sha


def audit():
    fit=read(DEST/"fit.json")
    trials=read(DEST/"test-outcomes.json")
    assert len(trials)==len({r["name"] for r in trials})==7
    rows=[]
    for result in trials:
        name=result["name"]
        spec,=read(STUDY/(name+".json"))["cases"]
        folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/name).glob("*/*/metrics.json")]
        metrics=read(folder/"metrics.json")
        samples=read(folder/"samples.json")
        decisions=read(folder/"policy-decisions.json")
        assert not metrics["policy"]["teacher_fallback"]
        assert sha(folder/"episode.hdf5")==result["recording_sha256"]
        assert result["checkpoint_sha256"]==fit["checkpoint_sha256"]
        assert len(samples)==len(decisions)
        quantum=metrics["spill"]["particle_quantum_ml"]
        initial=samples[0]["cup_ml"]
        two=next((i for i,s in enumerate(samples) if s["cup_ml"]-initial>=2.), None)
        loss=[round(max(s["ever_table_ml"],s["spilled_ml"])/quantum) for s in samples]
        clean_prefix=two is not None and max(loss[:two+1])==0
        first_loss=next((s["t"] for s,n in zip(samples,loss) if n),None)
        valid_delivery=(result["continuous_rim"] and result["bilateral_fraction_to_2ml"]>=.8
                        and result["physical_and_visual_grasp"])
        if valid_delivery and clean_prefix:
            stage="spill-free held transfer through first 2 mL"
        elif two is not None:
            stage="received 2 mL without meeting the clean held-transfer criterion"
        elif result["physical_and_visual_grasp"]:
            stage="confirmed lift without 2 mL"
        elif metrics["grasp_verified"]:
            stage="physical lift without visual confirmation"
        else:
            stage="no verified physical lift"
        rows.append(dict(name=name,shape=spec["bottle_shape"],shape_held_out=spec["bottle_shape"]=="hourglass",
            seed=spec["seed"],physical_lift=metrics["grasp_verified"],physical_and_visual_lift=result["physical_and_visual_grasp"],
            stage=stage,mode_counts=dict(Counter(d["mode"] for d in decisions)),first_2ml_s=result["first_2ml_s"],
            spilled_particles_through_2ml=None if two is None else max(loss[:two+1]),
            first_spill_s=first_loss,peak_gain_ml=result["peak_gain_ml"],final_gain_ml=result["final_gain_ml"],
            total_spill_particles=result["spill_particles"],total_spill_ml=result["spill_ml"],
            visual_stop_actual_gain_ml=result["visual_call_actual_gain_ml"],termination=result["termination"],
            qualified_delivery=result["transport_success"],clean_held_first_2ml=bool(valid_delivery and clean_prefix),
            strict_complete=result["strict"],accepted_with_two=result["accepted_with_two"]))
    return dict(checkpoint_sha256=fit["checkpoint_sha256"],trials=rows,
                elapsed_evaluation_hours=sum(r["receipt"]["elapsed_wall_s"] for r in trials)/3600)


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))

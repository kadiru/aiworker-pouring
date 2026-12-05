"""Score the four pre-registered new layouts without excluding grasp failures."""
from pathlib import Path
import sys

import numpy as np
from shape_dagger_study import HOST,STUDY,read,sha,write
from summarize_dagger_study import run_receipt
from transport_study import score
from viewpair_study import DEST
from score_viewpair import first_index,metrics
import h5py


def main():
    trained=read(DEST/"paired-fit.json")
    original=read(DEST/"registration.json")
    training_hashes={s["sha256"] for s in trained["sources"]}
    rows=[]
    for registered in original["fresh"]:
        name=registered["name"]
        plan=STUDY/(name+".json")
        spec,=read(plan)["cases"]
        assert all(spec[k]==v for k,v in registered.items() if k!="shape_policy")
        folder,=[p.parent for p in (HOST/"outputs/shape-flow-v1"/name).glob("*/*/metrics.json")]
        actual=read(folder/"parameters.json");assert all(actual[k]==v for k,v in spec.items())
        r=score(folder,spec,"paired")
        assert r["recording_sha256"] not in training_hashes and r["checkpoint_sha256"]==trained["sha256"]
        decisions=read(folder/"policy-decisions.json")
        m=read(folder/"metrics.json")
        r.update(receipt=run_receipt(name),seed=spec["seed"],manifest_sha256=sha(plan),
                 physical_lift=m["grasp_verified"],last_mode=decisions[-1]["mode"])
        with h5py.File(folder/"episode.hdf5") as h:
            d=h["data/demo_0"]; t=d["time"][:]
            assert len(t)==len(decisions)
            for camera in ("cup_detail","opposite_detail"):
                assert max(abs(t-d["obs/"+camera+"_time"][:]))<.0001
            start=next((i for i,v in enumerate(decisions) if "rim_xy" in v),None)
            if start is not None:
                stop=next((i for i in range(start,len(t)) if decisions[i].get("stop_latched") is not None),len(t)-1)
                last=decisions[stop]["stop_latched"]; active=decisions[start:stop+1]; times=t[start:stop+1]
                g=d["ground_truth/cup_ml"][:]; truth=g[start-1:stop]-g[0]
                pair=np.array([v["gain_ml"] for v in active]); front=np.array([v["motion_gain_ml"] for v in active])
                call=(len(pair)-1 if last=="visual_cup_gain" else None)
                r["gain_metrics"]=metrics(times,truth,pair,call)
                original_votes=0
                original_call=None
                for j,v in enumerate(active):
                    ok=front[j]>=3.5 and v["motion_gain_probability"]>=.65 and v["tilt_deg"]>=64.
                    original_votes=original_votes+1 if ok else 0
                    if original_votes>=4:
                        original_call=j
                        break
                r["original_on_same_frames"]=metrics(times,truth,front,original_call)
                two=first_index(truth>=2)
                r["actual_brake_delay_s"]=float(times[-1]-times[two]) if two is not None and last else None
                if last:
                    samples=read(folder/"samples.json")
                    r["table_spill_ml_by_brake"]=samples[stop-1]["ever_table_ml"]
        rows.append(r)
    assert len({r["recording_sha256"] for r in rows})==len(original["fresh"])
    write(DEST/"fresh-results.json",dict(checkpoint_sha256=trained["sha256"],cases=rows,
        physical_lifts=sum(bool(r["physical_lift"]) for r in rows),
        confirmed_lifts=sum(bool(r["physical_and_visual_grasp"]) for r in rows),
        receiving_2ml=sum(r["first_2ml_s"] is not None for r in rows),
        strict=sum(bool(r["strict"]) for r in rows),accepted_with_two=sum(bool(r["accepted_with_two"]) for r in rows)))


if __name__=="__main__":main()

"""Capture immutable run receipts and liquid inventories for full-task study controls."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def main():
    base=Path(__file__).resolve().parent
    host=base.parents[1]
    study=base/"shape-flow-v1"
    output=host/"outputs"/"shape-flow-v1"
    receipts=[];controls=[]
    series=(("shape-task-demo","teacher",4),("shape-mentor","mentor",4),
        ("shape-pair","evaluation",12),("shape-control","feasibility",2))
    for label,kind,n in series:
        for index in range(n):
            log=read(base/f"{label}-{index}"/"completion.json")
            assert log["state"]["ExitCode"]==0 and not log["stop_reason"] and not log["state"]["OOMKilled"]
            batch=study/f"{kind}-{index}.json"
            expected=read(batch)["cases"]
            folders=[f.parent for f in (output/f"{label}-{index}").glob("*/*/metrics.json")]
            assert {read(f/"parameters.json")["name"] for f in folders}=={s["name"] for s in expected}
            item=dict(batch=f"{label}-{index}",batch_sha256=digest(batch),container=log["container"],
                started_utc=log["started_utc"],finished_utc=log["state"]["FinishedAt"],
                elapsed_wall_s=log["elapsed"],visible_gpu=log["limits"]["DeviceRequests"][0]["DeviceIDs"],
                network=log["limits"]["NetworkMode"],recordings={})
            for f in folders:
                s=read(f/"parameters.json");m=read(f/"metrics.json");r=m["bottle_result"]
                item["recordings"][s["name"]]=digest(f/"episode.hdf5")
                if kind=="evaluation":continue
                d=read(f/"policy-decisions.json");rows=read(f/"samples.json")
                stop=next((x for x in d if x.get("stop_latched")),None)
                stoprow=min(rows,key=lambda x:abs(x["t"]-stop["t"])) if stop else None
                controls.append(dict(name=s["name"],kind=kind,shape=s["bottle_shape"],expected=s["expected_stop"],
                    grasp_verified=m["grasp_verified"],stop=r["stop_reason"],done=m["policy"]["done"],
                    final_height=r["cup_fill_fraction"],final_source_ml=r["bottle_ml"],
                    stop_source_ml=stoprow["bottle_ml"] if stoprow else None,trigger=(d[-1].get("trigger")),
                    delivered_ml=r["cup_ml"]-s["cup_initial_ml"],maximum_abs_tilt_deg=max(abs(x["bottle_tilt_deg"]) for x in rows),
                    sustained_grip_fraction=m["bilateral_fraction_during_pour"],
                    peak_height=max(x["cup_fill_fraction"] for x in rows),gates=m["gates"],terminal_mode=d[-1]["mode"],
                    lost_particles=round(max(m["spill"]["final_outside_ml"],m["spill"]["ever_table_ml"])/m["spill"]["particle_quantum_ml"])))
            receipts.append(item)
    with (study/"receipts.json").open("x") as f:
        json.dump(dict(runs=receipts,controls=controls),f,indent=2)


if __name__=="__main__":main()

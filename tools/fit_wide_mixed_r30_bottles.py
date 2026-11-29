"""Pool same-size bottle appearances across placements, then verify each affected detector."""
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT/"wide-mixed-r29"
STUDY = ROOT/"wide-mixed-r30"
sys.path.insert(0,str(STUDY/"src"))
from pour_guard_vision import locate_initial_source
from pour_size_autonomy import sha
from pour_wide_motion import MAX_TAIL_DROP_M
from fit_wide_mixed_r21 import fit_proposal
from fit_wide_mixed_r20 import fit_neck
from fit_wide_mixed_r19 import neck_rows
from fit_wide_mixed_r14_stream import sample
from fit_wide_mixed_r6 import folder,h5py,read,save
from extract_r19_neck import write_startup

BOTTLES=("04_swap","10_normal","11_normal","12_normal","14_normal")
CUP="07_normal"
HISTORY=(11,12,20,21,22,23,24,25,26,"27b",28,29)


def main():
    assert torch.cuda.device_count()==1 and "4070" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    plan=read(PARENT/"plan.json")
    specs={s["name"].split("_test_")[1]:s for s in plan["test"]}
    active={specs[key]["checkpoint"] for key in BOTTLES}
    archive=STUDY/"inputs"/"neck-startup.h5"
    if not archive.exists():
        partial=archive.with_suffix(".partial.h5")
        with h5py.File(partial,"x") as h:
            for rev in HISTORY:
                for key,spec in specs.items():
                    if rev not in (28,29) and spec["checkpoint"] not in active:
                        continue
                    r=sample(f"wide-mixed-r{rev}",key)
                    path=folder(r)/"episode.hdf5"
                    assert sha(path)==r["recording_sha256"]
                    write_startup(h,path,r)
        partial.rename(archive)
    cases={}
    for key in BOTTLES:
        geometry=specs[key]["declared_bottle_geometry"]
        checkpoint=specs[key]["checkpoint"]
        fitting=[]
        validation=[]
        for row in neck_rows(STUDY):
            revision,k=row["name"].split("_r")[-1].split("_test_")
            if specs[k]["checkpoint"]==checkpoint:
                validation.append(row)
            if revision in ("28","29") and specs[k]["declared_bottle_geometry"]==geometry:
                fitting.append(row)
        assert len(fitting)==2*sum(s["declared_bottle_geometry"]==geometry for s in specs.values())
        assert len(validation)==len(HISTORY)*sum(s["checkpoint"]==checkpoint for s in specs.values())
        proposal,training=fit_proposal(key,fitting,parent=PARENT,revisions=("r28","r29"),
             seed=26112930+int(key[:2]),training_trials=len(fitting))
        proof=fit_neck(key,validation,PARENT,STUDY,("r28","r29"),proposal,update_primary=True,
                       template_keys=(key[:2]+"_normal",key[:2]+"_swap"))
        cases[key]=dict(proof,training=training)
        save(STUDY/("replay-"+key+".json"),cases[key])
    passed=all(c["passed"] for c in cases.values())
    save(STUDY/"neck-replay.json",dict(passed=passed,cases=cases,archive_sha256=sha(archive),
                                       parent_plan_sha256=sha(PARENT/"plan.json")))
    assert passed


if __name__=="__main__":
    main()

"""Prepare the conditional dual-view training and fresh autonomous evaluation."""
import argparse

from shape_dagger_study import STUDY,SANDBOX,read,write,sha
from viewpair_study import DEST,WEIGHTS

def manifest(label,spec,base,old_src,new_src):
    m=read(STUDY/(base+".json"))
    files={k:v for k,v in m["files"].items() if ("/"+old_src+"/") not in k}
    for p in (STUDY/new_src).glob("*.py"):
        files[str(SANDBOX/new_src/p.name)]=sha(p)
    if spec.get("shape_policy"):
        files[spec["shape_policy"]]=sha(DEST/"paired.pt")
    write(STUDY/(label+".json"),dict(run_authorized=True,files=files,cases=[spec]))

def demonstrations():
    catalog=read(STUDY/"curves-v1/catalog.json")["shapes"]
    for i,(original,shape) in enumerate(((17,"double_curve_06"),(8,"hourglass"),
                                         (8,"double_curve_06"),(17,"hourglass"))):
        parent=f"curves-direct-{original:02}"
        case,=read(STUDY/(parent+".json"))["cases"]
        label=f"viewpair-demo-{i}"
        geometry=catalog[shape]["geometry"]
        waist=catalog[shape]["grasp_mm"]/1000
        clearance=max(r for z,r in geometry["profile"] if z>waist)+.046
        case.update(name=label,bottle_shape=shape,declared_bottle_geometry=geometry,
                    teacher_grasp_height_m=waist,side_entry_m=clearance,seed=821771+i,
                    state_only_teacher=False,record_cameras=True,record_opposite_detail=True)
        manifest(label,case,parent,"curves-repair-src","viewpair-teach-src")

def fresh():
    fit=read(DEST/"paired-fit.json")
    assert sha(DEST/"paired.pt")==fit["sha256"] and fit["parent_sha256"]==WEIGHTS
    for spec in read(DEST/"registration.json")["fresh"]:
        parent="viewpair-frozen-"+spec["name"].split("-")[2]
        spec=dict(spec,use_paired_gain=True,shape_policy=str(SANDBOX/"viewpair-v1/paired.pt"))
        manifest(spec["name"],spec,parent,"viewpair-src","viewpair-live-src")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("demonstrations","fresh"))
    args=parser.parse_args()
    assert read(DEST/"comparison.json")["gate"]["helped"]
    if args.action=="fresh":fresh()
    else:demonstrations()

"""Seal native demonstration or counterbalanced paired evaluation shards on Ubuntu."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=("mentor","evaluation","feasibility"))
    kind=parser.parse_args().kind
    root=Path(__file__).resolve().parent
    host=root.parents[1]
    study=root/"shape-flow-v1"
    sandbox=Path("/workspace")/study.relative_to(host)
    placements=json.loads((study/"placements.json").read_text())
    files={k:v for k,v in placements["files"].items() if not k.startswith(str(sandbox/"src")+"/")}
    runtime="student-src" if kind=="evaluation" else "src"
    if kind=="feasibility":runtime="feasibility-src"
    for source in (study/runtime).glob("*.py"):
        files[str(sandbox/runtime/source.name)]=hashlib.sha256(source.read_bytes()).hexdigest()
    shards=[]
    if kind=="mentor":
        for i,d in enumerate(s for s in placements["cases"] if s["study_split"]=="demo"):
            shards.append([dict(d,policy_family="shape_demo",name=d["name"]+"_mentor",record_shape_wrench=True)])
    elif kind=="feasibility":
        for d in placements["cases"]:
            if d["study_split"]=="test" and d["bottle_shape"]=="bulb_flask" and not d["swapped"]:
                shards.append([dict(d,study_split="mechanical_control",policy_family="shape_feasibility",
                    record_shape_wrench=True,name=d["name"].replace("_test_","_control_"))])
        assert len(shards)==2
    else:
        for arch in ("flat","routed"):
            path=study/"fit-v1"/(arch+".pt")
            files[str(sandbox/"fit-v1"/path.name)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for i,d in enumerate(s for s in placements["cases"] if s["study_split"]=="test"):
            pair=[]
            for arch in (("flat","routed") if i%2==0 else ("routed","flat")):
                pair.append(dict(d,policy_family="shape_imitation",shape_policy=str(sandbox/"fit-v1"/(arch+".pt")),
                                name=d["name"]+"_"+arch,record_shape_wrench=True))
            shards.append(pair)
    for i,cases in enumerate(shards):
        with (study/f"{kind}-{i}.json").open("x") as f:
            json.dump(dict(run_authorized=True,cases=cases,files=files),f,indent=2)


if __name__=="__main__":
    main()

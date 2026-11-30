"""Fit whole-bottle presence on r28/r29 and gate development and held-out starts."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"wide-mixed-r31b"
PARENT=ROOT/"wide-mixed-r30b"
sys.path.insert(0,str(STUDY/"src"))
from pour_bottle_presence import BottlePresence, canonical_bottle_crop
from pour_guard_vision import bottle_base_from_neck
from pour_size_autonomy import sha
from fit_wide_mixed_r31_shared_neck import key, shifted, erased, neck_rows, replay, folder, h5py, read, save, write_startup


def fit(model,specs):
    rng=np.random.default_rng(26112971)
    inputs=[]; labels=[]; sources={}
    for row in neck_rows(ROOT/"wide-mixed-r30"):
        if not any(r in row["name"] for r in ("_r28_test_","_r29_test_")):
            continue
        sources[row["name"]]=row["recording_sha256"]
        spec=specs[key(row)]
        radius=spec["declared_bottle_geometry"]["outer_body_diameter_m"]/2
        uv=row["uv"]
        def add(image,xy,label):
            inputs.append(canonical_bottle_crop(image,xy,row["cal"],row["lip"],radius))
            labels.append(label)
        for i in (0,3,6,9,12,15):
            frame=row["frames"][i]
            missing=erased(frame,uv,i%2)
            for _ in range(4):
                jitter=rng.uniform(-3,3,2)
                add(frame,uv+jitter,1)
                add(missing,uv+jitter,0)
            for _ in range(8):
                # Include cup rims, robot links and backgrounds in hard negatives.
                xy=rng.uniform((38,70),(340,255))
                if np.linalg.norm(xy-uv)>36:
                    add(frame,xy,0)
            for sign in (-1,1):
                add(frame,uv+[sign*rng.uniform(35,70),rng.uniform(-12,12)],0)
    assert len(sources)==60
    x=torch.as_tensor(np.stack(inputs),device="cuda")
    y=torch.tensor(labels,dtype=torch.float32,device="cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    for _ in range(28):
        for idx in torch.randperm(len(x),device="cuda").split(96):
            v=x[idx].float()
            v=(v*torch.empty((len(v),1,1,1),device=v.device).uniform_(.8,1.2)+
               torch.empty((len(v),1,1,1),device=v.device).uniform_(-9,9)).clamp(0,255)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(v),y[idx])
            opt.zero_grad();loss.backward();opt.step()
    weights={k:v.detach().cpu() for k,v in model.state_dict().items()}
    identity=hashlib.sha256(b"".join(v.numpy().tobytes() for v in weights.values())).hexdigest()
    return dict(presence_weights=weights,identity=identity,presence_floor=.95,proposal_floor=.075,
                refinement_floor=.28,max_refine_px=6.),dict(episodes=sources,epochs=28,
                images=len(x),positives=int(y.sum()),seed=26112971,learning_rate=.001)


def evaluate(rows,specs,shared,body,split):
    outcomes=[]
    for row in rows:
        spec=specs[key(row)]
        parent=torch.load(spec["checkpoint"],weights_only=False,map_location="cpu")
        size=(spec["bottle_height_scale"],spec["bottle_diameter_scale"])
        geom=spec["declared_bottle_geometry"]
        state=dict(parent,whole_bottle_startup=dict(body,proposal=shared["proposal"],refinement=shared["banks"][size],
                   lip=geom["lip_height_m"],radius=geom["outer_body_diameter_m"]/2))
        views=[]
        for kind,dx,dy in (("native",0,0),("translated_a",3,-4),("translated_b",-4,3),("erased",0,0)):
            frames=row["frames"]
            if dx or dy:
                frames=[shifted(im,dx,dy) for im in frames]
            if kind=="erased":
                frames=[erased(im,row["uv"],i%2) for i,im in enumerate(frames)]
            point,method,count=replay(frames,state)
            error=None
            if point is not None:
                xy=bottle_base_from_neck(point,row["cal"],row["lip"])[:2]
                truth=bottle_base_from_neck(row["uv"]+[dx,dy],row["cal"],row["lip"])[:2]
                error=float(1000*np.linalg.norm(xy-truth))
            passed=point is None if kind=="erased" else error is not None and error<=2.5
            views.append(dict(kind=kind,method=method,frames=count,error_mm=error,passed=passed))
        print(split,key(row),[(v["kind"],v["error_mm"]) for v in views if not v["passed"]],flush=True)
        outcomes.append(dict(name=row["name"],recording_sha256=row["recording_sha256"],split=split,views=views))
    return outcomes


def main():
    assert torch.cuda.device_count()==1 and "4070" in torch.cuda.get_device_name()
    torch.set_num_threads(2);torch.manual_seed(26112971)
    specs={key(r):r for r in read(PARENT/"plan.json")["test"]}
    shared_path=ROOT/"wide-mixed-r31"/"shared-neck.pt"
    shared=torch.load(shared_path,weights_only=False,map_location="cpu")
    body,training=fit(BottlePresence().cuda(),specs)
    artifact=STUDY/"body.pt"; assert not artifact.exists()
    torch.save(body,artifact)
    holdout=ROOT/"wide-mixed-r27b"
    archive=STUDY/"inputs"/"neck-startup.h5"
    with h5py.File(archive,"x") as h:
        for case in read(holdout/"completion.json")["test_cases"]:
            path=folder(case)/"episode.hdf5"
            assert sha(path)==case["recording_sha256"]
            write_startup(h,path,case)
    results=evaluate(neck_rows(ROOT/"wide-mixed-r31"),specs,shared,body,"development")
    results+=evaluate(neck_rows(STUDY),specs,shared,body,"external_replay")
    assert len(results)==60 and not {r["recording_sha256"] for r in results}&set(training["episodes"].values())
    passed=all(v["passed"] for r in results for v in r["views"])
    save(STUDY/"body-replay.json",dict(passed=passed,training=training,artifact_sha256=sha(artifact),
         shared_artifact_sha256=sha(shared_path),max_error_mm=2.5,results=results))
    assert passed


if __name__=="__main__":
    main()

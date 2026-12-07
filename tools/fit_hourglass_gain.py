"""Fit one camera-only ridge readout and evaluate on disjoint recorded episodes."""
import numpy as np

from shape_dagger_study import STUDY, sha, write

TRAIN = ("v1-target-06-0","v1-target-06-1","v2-target-06-0","v2-target-06-1",
         "v3-target-06-0","v5-target-06-0","v5-target-06-1")
VALID = ("v3-target-06-1","v4-target-06-0","v5-fresh-06-0")
REPLAY = ("v7-target-06-1","v7-fresh-06-1","v7-target-06-0","v7-fresh-06-0")


def fit(episodes):
    xs,ys,weights=[],[],[]
    for a in episodes:
        xs.append(a["colors"]-a["colors"][0])
        y=a["truth"]
        bins=np.digitize(y,[.1,1,2,3.5,5])
        weight=1./np.bincount(bins)[bins]
        weights.append(weight/weight.sum())
        ys.append(y)
    x,y,w=map(np.concatenate,(xs,ys,weights))
    return np.linalg.solve(x.T@(w[:,None]*x)+1e-4*np.eye(x.shape[1]),x.T@(w*y))


def check(a, coefficients):
    truth=a["truth"]
    wet=truth>.1
    smooth=0.
    color=[]
    for v in (a["colors"]-a["colors"][0])@coefficients:
        smooth=.7*smooth+.3*v
        color.append(smooth)
    color=np.asarray(color)
    votes=0
    calls=[]
    for idx,positive in enumerate((np.maximum(a["gain"],color)>=3.5)&(a["prob"]>=.65)):
        votes=votes+1 if positive else 0
        if votes==4:
            calls.append(float(truth[idx]))
    return dict(frames=len(truth), first_drop_s=next((float(t) for t,y in zip(a["t"],truth) if y>.05),None),
                final_measured_ml=float(truth[-1]),final_paired_ml=float(a["gain"][-1]),
                final_color_ml=float(color[-1]),wet_color_mae_ml=float(abs(color[wet]-truth[wet]).mean()),
                wet_paired_mae_ml=float(abs(a["gain"][wet]-truth[wet]).mean()),
                dry_color_max_ml=float(color[truth<.05].max()),call_truth_ml=calls)


if __name__=="__main__":
    directory=STUDY/"gain-replay-dec7"
    episodes={}
    sums={}
    for name in (*TRAIN,*VALID,*REPLAY):
        path=directory/("outline-"+name+".npz")
        with np.load(path) as data:
            episodes[name]=dict(data)
        sums[name]=sha(path)
    b=fit([episodes[n] for n in TRAIN])
    checks={n:check(a,b) for n,a in episodes.items()}
    assert all(checks[n]["wet_color_mae_ml"]<1. for n in VALID)
    assert all(y>=2. for c in checks.values() for y in c["call_truth_ml"])
    write(directory/"fit.json",dict(weights=b.tolist(),train=TRAIN,validation=VALID,
          diagnostic_replay=REPLAY,checks=checks,feature_sha256=sums,regularization=.0001))

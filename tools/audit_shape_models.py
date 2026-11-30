"""Evaluate frozen students on entire held-out teacher histories, offline."""
import json
import numpy as np
import torch
from scipy.stats import rankdata
from fit_shape_policies import STUDY, cached_episode, select, STRIDE
from pour_shape_policy import Policy


def main():
    torch.set_num_threads(1)
    _,paths=select()
    report={}
    for arch in ("flat","routed"):
        saved=torch.load(STUDY/"fit-v1"/(arch+".pt"),map_location="cpu",weights_only=False)
        net=Policy(len(saved["mean"]),saved["routed"]).eval()
        net.load_state_dict(saved["model"])
        pour_heights=[];true_flow=[];scores=[];stop_trials=[]
        with torch.inference_mode():
            for p in paths:
                x,f,y,mode,stop,mon=[torch.as_tensor(x) for x in cached_episode(p)]
                f=((f-saved["mean"])/saved["std"]).clamp(-6,6)
                beliefs=[];outflows=[];heights=[]
                for ids in torch.arange(len(x)).split(64):
                    _,_,why,values=net(x[ids],x[(ids-1).clamp(min=0)],f[ids])
                    beliefs.extend(why.argmax(1).tolist())
                    outflows.extend(values[:,2].tolist())
                    heights.extend(values[:,0].tolist())
                pouring=mode.numpy()==2
                pour_heights.extend(abs(np.asarray(heights)[pouring]-mon.numpy()[pouring,0]))
                true_flow.extend(mon.numpy()[pouring,2]>=.1)
                scores.extend(np.asarray(outflows)[pouring])
                labels=stop.numpy()
                actual=int(np.flatnonzero(labels)[0]);predicted=None
                for i in range(2,len(beliefs)):
                    if beliefs[i]>0 and beliefs[i-2:i+1]==[beliefs[i]]*3:
                        predicted=i;break
                stop_trials.append(dict(expected=int(labels[actual]),first_three_sample_decision=None if predicted is None else beliefs[predicted],
                    lag_seconds=None if predicted is None else (predicted-actual)*STRIDE*.05))
        labels=np.asarray(true_flow);ranks=rankdata(scores);n=int(labels.sum());m=len(labels)-n
        report[arch]=dict(validation_episodes=len(paths),pour_frames=len(labels),cup_height_mae_during_pour=float(np.mean(pour_heights)),
            outflow_auc_during_pour=float((ranks[labels].sum()-n*(n+1)/2)/(n*m)),
            first_stop_reason_correct=sum(s["expected"]==s["first_three_sample_decision"] for s in stop_trials),stop_trials=stop_trials)
    print("MODEL_AUDIT "+json.dumps(report))


if __name__=="__main__":main()

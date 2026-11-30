"""Plot the six measured native drainage trajectories from the shape bench."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("report",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run=json.loads(args.report.read_text())
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.55),sharey=True,layout="constrained")
    labels={"straight":("Straight","#266e83"),"round_shoulder":("Round shoulder","#d58437"),"bulb_flask":("Bulb flask","#98445f")}
    for case in run["results"]:
        ml=round(case["initial_particles"]*run["particle_ml"])
        ax=axes[int(ml>30)]
        label,color=labels[case["shape"]]
        angles=[h["angle_deg"] for h in case["holds"]]
        volumes=[h["bottle_particles"]*run["particle_ml"] for h in case["holds"]]
        ax.plot(angles,volumes,"o-",label=label,color=color,lw=2,ms=4)
        ax.set_title(f"{ml} mL starting fill",loc="left",fontweight="bold",fontsize=11)
        ax.set_xlabel("Tilt from upright (degrees)")
        ax.set_xticks([0,45,90,130,175])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Liquid in bottle (mL)")
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("Shoulder shape changes how far the bottle must tip",fontsize=15)
    fig.savefig(args.output,dpi=150)


if __name__=="__main__": main()

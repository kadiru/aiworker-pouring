"""Run the curved-bottle study with measured training-only approach corrections."""
import os
import subprocess
from pathlib import Path
import sys

from curved_study import DEST


def main():
    args = sys.argv[1:]
    helper = args[args.index("--helper")+1]
    label = args[args.index("--label")+1]
    guard = Path(__file__).with_name("curves_gpu_guard.py")
    if (label in ("curves-train-06","curves-fit")) and not (DEST/"geometry-fit.json").exists():
        subprocess.run([sys.executable,str(guard),"--gpu","4090","--helper","pretrain_curved_motion.py",
                        "--label","curves-geometry-fit","--seconds","600","--minimum-free-gib","4"],check=True)
    from curved_recovery import collect, direct_plan
    if label == "curves-train-06" and (DEST/"side-entry-check.json").exists():
        collect(pilot=True)
    if helper == "fit_curved_transport.py" and not (DEST/"repair-outcomes.json").exists():
        collect()
    if label.startswith("curves-train-"):
        args[args.index("--shape-batch")+1]=direct_plan(label).name
    os.execv(sys.executable,[sys.executable,str(guard),*args])


if __name__ == "__main__":
    main()

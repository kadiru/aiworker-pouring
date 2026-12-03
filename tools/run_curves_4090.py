"""Run the curved-bottle study with measured training-only approach corrections."""
import os
from pathlib import Path
import sys

from curved_study import DEST


def main():
    args = sys.argv[1:]
    helper = args[args.index("--helper")+1]
    label = args[args.index("--label")+1]
    from curved_recovery import collect
    if label == "curves-train-06" and (DEST/"side-entry-check.json").exists():
        collect(pilot=True)
    if helper == "fit_curved_transport.py" and not (DEST/"repair-outcomes.json").exists():
        collect()
    guard = Path(__file__).with_name("curves_gpu_guard.py")
    os.execv(sys.executable,[sys.executable,str(guard),*args])


if __name__ == "__main__":
    main()

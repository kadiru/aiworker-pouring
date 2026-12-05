"""Use the project GPU guard for four training recordings, fitting and four new tests."""
import subprocess
import sys
import time

from shape_dagger_study import ROOT,read
from summarize_dagger_study import run_receipt
from viewpair_study import DEST
from viewpair_followup import demonstrations,fresh


def launch(label, physics):
    guard=ROOT/"viewpair_guard.py"
    if (ROOT/label/"completion.json").exists():
        run_receipt(label)
        return
    gpu="GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4"
    while gpu in subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines():
        time.sleep(20)
    args=[sys.executable,str(guard),"--gpu","4090","--label",label,"--minimum-free-gib","4"]
    if physics:
        args+=["--helper","shape_robot_batch.py","--bottle-physics","--seconds","2200","--shape-batch",label+".json"]
    else:
        args+=["--helper","fit_viewpair.py","--seconds","1500"]
    subprocess.run(args,check=True)
    run_receipt(label)


def main():
    from shape_dagger_study import STUDY
    assert read(DEST/"comparison.json")["gate"]["helped"]
    if not (STUDY/"viewpair-demo-0.json").exists():
        demonstrations()
    for i in range(4):
        launch(f"viewpair-demo-{i}",True)
    launch("viewpair-fit",False)
    layouts=read(DEST/"registration.json")["fresh"]
    if not (STUDY/(layouts[0]["name"]+".json")).exists():
        fresh()
    for s in layouts:
        launch(s["name"],True)


if __name__=="__main__":main()

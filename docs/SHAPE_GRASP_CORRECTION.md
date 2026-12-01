# Learning the bottle grasp from missed approaches

**Task.** A simulated AIWorker BG2 must grasp, pour into a cup, stop near full or empty, and return the bottle to the table. The two original imitation policies failed to grasp on all 24 autonomous starts. This experiment changes their shared approach and lift and preserves the original flat and routed networks after lift. [Original paired comparison](SHAPE_POLICY_COMPARISON.md)

**Training.** One round of DAgger adds teacher corrections to 560 observations from 16 failed straight and round-shouldered bottle approaches. With 67 original demonstrations the fit uses 2,094 observations. For supervision, the simulator supplies the bottle grasp center relative to the observed gripper. A convolutional network predicts the bottle mouth from RGB. A calibrated camera ray and the declared bottle dimensions convert that estimate into a Cartesian correction. Training combines a spatial cross-entropy loss with a Huber loss on the correction in millimeters. The live controller uses RGB, measured joints, fixed camera calibration, bottle geometry and inverse kinematics. [Fit and episode counts](../evidence/bottle-size-A/shape-dagger-fit.json)

**Held-out check.** Across 232 observations from ten separate straight-bottle demonstrations, median horizontal correction error was 2.34 mm, 90th percentile 7.63 mm and 73.7% were within 5 mm. The offline check uses the recorded lip height to intersect the camera ray. The live approach uses the calibrated table and upright bottle height. Bulb-flask demonstrations and previous bulb-flask failures were excluded from the grasp fit.

**Trial design.** Each controller gets the same six fresh development layouts. Passing a layout requires both a native bilateral grasp and an independently detected lift. The latter requires gripper obstruction, at least 35 mm of gripper rise and five consecutive camera confirmations that the neck moved with it. The pour and stop heads first take control after this confirmation. Passing every development start admits twelve fresh paired full-task layouts across straight, round-shouldered and held-out bulb bottles. Both controllers encounter each layout, with controller order alternating. The full-task score requires transfer, sustained grip, correct stop, sufficiently full cup or depleted bottle, headroom, upright side placement, release and at most two lost particles. A flask retaining liquid at its tilt limit fails the empty-source check. [Placements, asset hashes and GPU receipt](../evidence/bottle-size-A/shape-dagger-registration.json)

## Reproduction

Start from the earlier shape study on the Ubuntu computer. It provides the robot assets, native recordings, `shape-flow-v1/placements.json`, frozen `student-src` and `fit-v1` checkpoints. From `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, create a separate copy of `student-src` named `dagger-src` inside `shape-flow-v1`. Overlay `runtime/src/{pour_dagger_grasp,pour_shape_policy,run_fountain}.py` there. Copy the repository's `tools/{fit_dagger_grasp,shape_dagger_study,score_shape_policies,shape_robot_batch}.py` and `runtime/gpu_priority_guard.py` to the study directory. Install the repository's isolated launcher there as `run_dagger_4090.py`. Use a fresh destination for a new fit. Sealed manifests use exclusive creation.

```sh
mkdir -p shape-flow-v1/dagger-v1
python3 run_dagger_4090.py --gpu 4090 --helper fit_dagger_grasp.py --label dagger-fit-a --seconds 7200 --minimum-free-gib 1
python3 shape_dagger_study.py seal 1
python3 shape_dagger_study.py dev 1
python3 shape_dagger_study.py test 1
```

The launcher exposes one GPU, checks for competing compute processes and records completion and storage receipts. Each camera recording stays in the project's training partition. The 25.15 s fit duration measures elapsed container time.

The 8 TB Ubuntu drive contains the archived November 7 and November 9 evaluations under `/media/kadir/backup/AIWorker-archive/2026-11-21`. A byte-level SHA-256 check of each external archive and its SSD duplicate matched the original manifest. The two old paths now resolve to the external files while the drive is mounted. This released 16.20 GiB and left 22.53 GiB free for native HDF5 capture during the full-task comparison. [Storage receipt](../evidence/bottle-size-A/shape-dagger-storage.json)

# Learning the bottle grasp from missed approaches

**Task.** A simulated AIWorker BG2 must grasp, pour into a cup, stop near full or empty, and return the bottle to the table. The two original imitation policies failed to grasp on all 24 autonomous starts. This experiment changes their shared approach and lift and preserves the original flat and routed networks after lift. [Original paired comparison](SHAPE_POLICY_COMPARISON.md)

**Training.** One round of DAgger adds teacher corrections to 560 observations from 16 failed straight and round-shouldered bottle approaches. With 67 original demonstrations the fit uses 2,094 observations. For supervision, the simulator supplies the bottle grasp center relative to the observed gripper. A convolutional network predicts the bottle mouth from RGB. A calibrated camera ray and the declared bottle dimensions convert that estimate into a Cartesian correction. Training combines a spatial cross-entropy loss with a Huber loss on the correction in millimeters. The live controller uses RGB, measured joints, fixed camera calibration, bottle geometry and inverse kinematics. [Fit and episode counts](../evidence/bottle-size-A/shape-dagger-fit.json)

**Held-out check.** Across 232 observations from ten separate straight-bottle demonstrations, median horizontal correction error was 2.34 mm, 90th percentile 7.63 mm and 73.7% were within 5 mm. The offline check uses the recorded lip height to intersect the camera ray. The live approach uses the calibrated table and upright bottle height. Bulb-flask demonstrations and previous bulb-flask failures were excluded from the grasp fit.

**Trial design.** Each controller gets the same six fresh development layouts. Passing a layout requires both a native bilateral grasp and an independently detected lift. The latter requires gripper obstruction, at least 35 mm of gripper rise and five consecutive camera confirmations that the neck moved with it. The pour and stop heads first take control after this confirmation. Passing every development start admits twelve fresh paired full-task layouts across straight, round-shouldered and held-out bulb bottles. Both controllers encounter each layout, with controller order alternating. The full-task score requires transfer, sustained grip, correct stop, sufficiently full cup or depleted bottle, headroom, upright side placement, release and at most two lost particles. A flask retaining liquid at its tilt limit fails the empty-source check. [Placements, asset hashes and GPU receipt](../evidence/bottle-size-A/shape-dagger-registration.json)

## Full-task results

Both controllers finished all twelve matched Isaac Sim starts. Each lifted the bottle in 12/12, including all four held-out bulb-flask layouts. Neither completed a grasp–pour–return task. Cup inventory never rose above its starting value in any recorded sample. [Per-trial scores and HDF5 hashes](../evidence/bottle-size-A/shape-dagger-full-tests.json)

| Full-task measurement | Flat controller | Routed controller |
|---|---:|---:|
| Verified lift | 12/12 | 12/12 |
| Held bottle mouth above and inside the cup rim | 0/12 | 1/12 |
| More than 2 mL delivered | 0/12 | 0/12 |
| Physically supported stop | 0/12 | 0/12 |
| Zero particles lost | 1/12 | 6/12 |
| Total particles lost across the twelve starts | 74,152 | 32,530 |
| Successful grasp, pour, stop and return | 0/12 | 0/12 |

Across twelve starts per controller, the median closest horizontal distance from the held mouth to the cup center was 102.8 mm for flat and 99.8 mm for routed. On the routed controller's swapped near-full bulb-flask trial, it signaled empty at 4.35 s with 80.0 mL still in the flask. Its mouth crossed the rim much later, from 25.755 to 26.005 s across six 20 Hz observations. Tilt reached 50.5° during that crossing and the cup gained 0 mL. All 24 stop signals followed confirmed lift. [Transport and stop audit](../evidence/bottle-size-A/shape-dagger-audit.json)

The four straight-bottle pairs ran on November 30. The four round-shouldered and four bulb-flask pairs ran on December 2 after Ubuntu loaded NVIDIA driver 580.196.11. Each pair used the same driver and layout for both controllers. All 152 registered source, asset and checkpoint hashes matched before resuming. All 24 HDF5 files matched the final scoring hashes, including the eight verified before the reboot. The full evaluation took 5.50 elapsed container hours on the 4090, including 3.64 hours for the resumed portion. The paired full-task score was tied in every layout.

The next training target is transport after lift. Preserve the grasp correction and collect teacher actions from the students' post-lift states to bring the held lip over the rim and keep it there through the onset of flow. Measure time over the opening and the first 2 mL of cup gain before evaluating stop timing again.

## Reproduction

Start from the earlier shape study on the Ubuntu computer. It provides the robot assets, native recordings, `shape-flow-v1/placements.json`, frozen `student-src` and `fit-v1` checkpoints. From `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, create a separate copy of `student-src` named `dagger-src` inside `shape-flow-v1`. Overlay `runtime/src/{pour_dagger_grasp,pour_shape_policy,run_fountain}.py` there. Copy the repository's `tools/{fit_dagger_grasp,shape_dagger_study,summarize_dagger_study,score_shape_policies,shape_robot_batch}.py` and `runtime/gpu_priority_guard.py` to the study directory. Install the repository's isolated launcher there as `run_dagger_4090.py`. Use a fresh destination for a new fit. Sealed manifests use exclusive creation.

```sh
mkdir -p shape-flow-v1/dagger-v1
python3 run_dagger_4090.py --gpu 4090 --helper fit_dagger_grasp.py --label dagger-fit-a --seconds 7200 --minimum-free-gib 1
python3 shape_dagger_study.py seal 1
python3 shape_dagger_study.py dev 1
python3 shape_dagger_study.py test 1
python3 summarize_dagger_study.py 1
```

The launcher exposes one GPU, checks for competing compute processes and records completion and storage receipts. Each camera recording stays in the project's training partition. The 25.15 s fit duration measures elapsed container time.

The 8 TB Ubuntu drive contains the archived November 7 and November 9 evaluations under `/media/kadir/backup/AIWorker-archive/2026-11-21`. A byte-level SHA-256 check of each external archive and its SSD duplicate matched the original manifest. The two old paths now resolve to the external files while the drive is mounted. This released 16.20 GiB and left 22.53 GiB free for native HDF5 capture during the full-task comparison. [Storage receipt](../evidence/bottle-size-A/shape-dagger-storage.json)

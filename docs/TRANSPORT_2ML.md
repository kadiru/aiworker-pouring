# Holding the bottle mouth over the cup

The simulated BG2 starts each trial with a free bottle on the table. Its task is to grasp it, bring its mouth over the cup, deliver at least 2 mL and brake the tilt. The [previous paired evaluation](SHAPE_GRASP_CORRECTION.md) verified all 24 lifts and measured zero cup gain. This study isolates transport and the onset of flow.

## What learns

Both controllers inherit the previous grasp network, grasp servo and lift confirmation. The actor calls the parent grasp path until confirmation. The parent and child grasp tensors and table calibration have the same SHA-256 signature. During training the simulator supplies supervised cup centers, cup inventories and bottle poses. During execution the new skill receives the task and cup-detail camera images, measured joints, camera calibration and declared vessel dimensions.

A shared heatmap network locates the rim in the initial task image. The camera ray intersects the known rim-height plane. A second network estimates cup gain from paired pre-lift and current cup-detail crops. After lift, each controller learns lateral step length and tilt increment in the cup frame. The flat controller uses one action head. The routed controller chooses between two experts. A common inverse-kinematics servo directs each step toward a point 8 mm upstream of the estimated cup center, holds the gripper closed and advances tilt only while the estimated lip is within 7 mm of that target. Four consecutive visual gain confirmations command braking. An independent timeout also brakes.

The 4090 fit used 67 demonstrations and 16 prior post-grasp failures, all with straight or round-shouldered bottles. Corrective imitation learning used 3,494 measured states and 3,494 counterfactual states sampled near alignment. The teacher specified bounded cup-directed steps and aligned tilt increments. The two policies used the same labels. The observers used 581 task-camera images and 4,830 paired level crops. Ten separate straight-bottle demonstration episodes supplied validation. Median rim error was 0.81 native task-camera pixels. For measured gains up to 8 mL, the gain model's mean absolute error was 0.13 mL. The bulb flask stayed out of the fit. [Fit evidence](../evidence/bottle-size-A/transport-fit-v1.json)

## Scoring

The twelve test placements cross three shapes, normal and swapped object orders, and two starting liquid inventories. Each controller receives each placement with the same initial state and seed. Order alternates by pair. Development placements are scored separately.

For a physical transfer, the mouth must be above and inside the opening on five 20 Hz observations before the first measured arrival and remain there through a 2 mL net gain. Both fingers must contact the bottle in at least 80% of that interval. The lift must be confirmed and the cup must retain at least 2 mL at trial end. The strict score additionally requires zero lost particles through braking and settling. Counts of physically supported visual calls use the measured cup gain at the action timestamp. [Registered positions and hashes](../evidence/bottle-size-A/transport-registration-v1.json)

## Reproduction

Use the existing Ubuntu shape-study installation and native HDF5 recordings. From `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, copy `shape-flow-v1/dagger-src` to a new `shape-flow-v1/transport-src` directory and overlay `runtime/src/{pour_transport,pour_size_autonomy,run_fountain}.py`. Copy `tools/{fit_transport,transport_study}.py` to the study directory and install the tracked isolated launcher there as `run_transport_4090.py`. The existing host helpers `shape_dagger_study.py`, `summarize_dagger_study.py`, `shape_robot_batch.py` and `gpu_priority_guard.py` are required. Use fresh output directories for reproduction.

```sh
mkdir shape-flow-v1/transport-v1
python3 run_transport_4090.py --gpu 4090 --label transport-fit-v1 --helper fit_transport.py --seconds 7200 --minimum-free-gib 5
python3 transport_study.py seal 1
python3 transport_study.py dev 1
python3 transport_study.py test 1
```


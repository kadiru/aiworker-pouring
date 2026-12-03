# Choosing a grasp for a wide-base bottle

The simulated AIWorker must pick up a free bottle, keep its mouth over the cup as liquid begins to arrive, stop at near-full or empty, and place the bottle upright to one side. The new decanter has a 148 mm maximum outer diameter and the pear bottle measures 154 mm. Both have a 141 mm nominal height and an 18 mm inner mouth. The straight bottle is the control.

## Paired autonomous results

All 24 fresh starts ran in Isaac Sim on the RTX 4090, with four matched layouts per geometry. The learned grip selector used each bottle's declared profile. Both controllers received its proposal. Chained executed it with a vision-guided grasp skill. Unified controlled the hand directly from the first frame.

![Native camera views and measured grip heights for the straight control, wide decanter and held-out pear](figures/wide-base-grips.webp)

| Measured outcome | Chained | Unified |
|---|---:|---:|
| Stable lift | 12/12 | 0/12 |
| Held bottle mouth over cup opening | 0/12 | 0/12 |
| First 2 mL delivered spill-free | 0/12 | 0/12 |
| Complete zero-spill pour and side return | 0/12 | 0/12 |
| Lost particles across all starts | 113 | 0 |

Chained lifted 4/4 straight bottles at a median measured height of 48.0 mm, 4/4 wide decanters at 97.6 mm, and 4/4 held-out pears at 106.1 mm. In every chained trial the bottle returned upright to the table without bilateral support before any transfer, a median 0.88 s after stable lift. Net cup gain peaked at 0 mL in all 24 trials. Two chained straight-control starts lost 57 and 56 particles. Unified issued a stop before a verified grasp on eight starts. The full-task score was also 0/12 each under the two-particle allowance.

The fit took 3 min 40 s. The twelve paired evaluation jobs totaled 2 h 6 min of elapsed machine time, excluding pilot, preflight, and queue time. The audit verified 24 distinct closed HDF5 files, matched fixtures and the two frozen checkpoints. [Per-trial measurements, recording hashes and GPU receipts](../evidence/bottle-size-A/widegrip-paired-results.json)

**Next experiment.** Freeze the successful chained grasp. Collect corrections at the moment control switches to transport. Keep the fingers closed while translating the held mouth to the rim, and score sustained lift and the first 2 mL before attempting a full pour. For unified training, add corrective demonstrations from its own missed approaches. Keep the pear family held out for a new evaluation.

## Geometry and data

The initial candidate bodies still fit the open simulated hand at the previous 48 mm grasp height. We enlarged the base and checked the articulated collision meshes of the FFW-BG2 against the bottle a section at a time. In the revised nominal decanter and pear the open fingers and palm intersect at 48 mm. Five candidate heights from 94 through 118 mm clear the open hand and give opposed fingertip contact during sampled closure. [Mesh screen](../evidence/bottle-size-A/widegrip-mesh.json). This is one upright geometric screen. The subsequent wet tests measure stability during lift and tilt.

Eight privileged decanter trials vary grip height (94, 100, 106 or 112 mm), height scale (0.97, 1 or 1.035), source inventory and placement. Trials 4 and 7 are reserved for validation. In the initial trials, spill and grip slip varied with hand height. Four additional training trials use a teacher that observes the actual mouth displacement, corrects its alignment above the cup and reduces tilt as liquid arrives. All correction trials use training-family geometries. Each learner also receives the same 67 earlier demonstrations, with ten additional historical episodes reserved for validation. Physics labels are available during fitting and scoring. The live students receive camera images, joint measurements, camera calibration, vessel dimensions and elapsed time.

## Controllers

A shared learned observer localizes the mouth and rim in the initial RGB image. A learned grasp ranking scores candidate contact heights using the bottle's declared cross-section, geometric contact checks and outcomes of training demonstrations. Both architectures receive the resulting height as a feature. The hand-to-mouth offset used for vision features changes with the proposed grasp.

The **chained controller** executes an explicit reach–close–lift skill at the proposed height. It checks the lift using finger obstruction and motion of the mouth in RGB. A learned router then chooses a Cartesian action head for the current pouring or return stage. The **unified controller** executes one learned Cartesian action head from the first frame through return. It can use the grasp proposal but chooses its own hand trajectory and closure. The two controllers share the action representation, inverse kinematics, input views, geometric information, training episodes and auxiliary losses. An explicit grasp servo and routing both differ between the two configurations.

The grasp ranking uses measured lift, transfer, spill, and whether the intended goal and side return completed. Both policies use behavior cloning. Targets are the Cartesian position and orientation of the demonstrated motor setpoint relative to the measured hand, plus finger closure, at each 20 Hz control step. Computing the target from the commanded joints retains the drive offset needed to hold a heavy bottle against gravity. The auxiliary objectives supervise phase, stop reason, cup height and flow. Small position perturbations during fitting teach local corrections. Only verified teacher grasp trajectories supply action targets. For new trajectories, action supervision ends before a table spill exceeding two particles or a sustained loss of fingertip contact during pouring. Grasp-outcome supervision includes the entire failed attempt. The curriculum excludes all pear episodes and the test decanter height from fitting.

## Demonstrations and fit

In the eight initial upper-neck demonstrations, the robot lifted 8/8 decanters and delivered 2.88–25.11 mL. Three reached the first 2 mL before any spill. All eight lost particles by the end. In the four feedback demonstrations, all four bottles lifted and all four delivered 0 mL. Their post-lift actions were excluded from imitation training. [Initial demonstrations](../evidence/bottle-size-A/widegrip-teacher.json) · [Feedback demonstrations](../evidence/bottle-size-A/widegrip-feedback.json)

Each controller trained for 55 epochs on the RTX 4090, using 15,777 sampled states from 77 episodes, with 2,387 states from 12 separate validation episodes. The landmark detectors used 983 labeled images. On validation demonstrations, mean Cartesian position-command error was 1.20 mm for chained and 1.31 mm for unified. The paired live evaluation measures how these errors accumulate when each controller acts on its own observations. [Fit and split record](../evidence/bottle-size-A/widegrip-fit.json)

## Evaluation

Twelve new paired fixtures cross three geometries (straight control, unseen decanter size, entirely withheld pear), two table orders and two stop goals. Each controller starts from the same placement, fill and seed in each pair. Execution order alternates. The additional decanter pilot uses a training geometry and a different placement. [Registered fixtures](../evidence/bottle-size-A/widegrip-registration.json)

- **Stable lift** requires six consecutive 20 Hz measurements with both fingertips in contact, the bottle base raised over 30 mm and tilt below 15 degrees.
- **First 2 mL spill-free** requires a stable lift before 2 mL net arrives and no measured spill up to that time. Later losses count against full-task success.
- **Complete zero-spill pour** requires stable lift, sustained contact, delivery, the intended stop and physical fill or depletion criterion, cup headroom, upright side placement, release, policy completion and zero particles lost. The original inclusive two-particle metric is also preserved in each trial record.

### Development and first four pairs

On the separate decanter pilot, both controllers proposed an upper grip at 94 mm. Chained lifted at 97 mm and then opened the fingers, losing support before transport. Unified missed its grasp. Neither delivered liquid. On the first four registered matched starts, chained lifted 4/4 and unified lifted 0/4. Chained's measured hand heights were 48.0 mm on both straight controls and 97.6 mm on both decanter starts. Neither controller reached the first 2 mL. [Pilot](../evidence/bottle-size-A/widegrip-pilot.json) · [Four paired starts](../evidence/bottle-size-A/widegrip-first-four.json)

The first pear launch stopped before either policy observed a frame. Ubuntu and Isaac Sim agreed on the profile, dimensions and inertia. They differed by one binary64 step on the derived mass and shell volume. For pairs 4–11 the validator accepts the registered value only when the two scalar values are adjacent representable floats. The input profiles, fixtures, policy code and checkpoint hashes remain identical. All 24 registered cases passed the geometry check in the native runtime. The original launch log, eight completed recordings and both sets of hashed manifests are retained. [Preflight measurements and manifest hashes](../evidence/bottle-size-A/widegrip-first-four.json)

## Reproduction

Use the existing Ubuntu study installation in `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`. The original shape checkpoints, native HDF5 recordings, camera calibration, simulated robot USD, Isaac Sim 5.1 image and CUDA device are required. Copy the prior transport runtime to fresh `shape-flow-v1/widegrip-src` and `widegrip-eval-src` directories, also create `widegrip-feedback-src` for the corrected teacher, overlay the corresponding runtime files, and stage the training, scoring and fixture tools in the study directory. The isolated launcher is installed there as `run_widegrip_4090.py`. Generated manifests hash the complete source snapshot and assets. Preserve the original camera and particle resolution. Use new output directories for reproduction.

```sh
python3 run_widegrip_4090.py --gpu 4090 --helper screen_wide_grips.py --label widegrip-mesh-v2 --seconds 900 --minimum-free-gib 4 -- confirmed-screen.json
python3 widegrip_study.py register demo
python3 widegrip_study.py seal demo
python3 widegrip_study.py run demo 0 8
python3 widegrip_study.py seal feedback
python3 widegrip_study.py run feedback 0 4
python3 run_widegrip_4090.py --gpu 4090 --helper fit_wide_grip.py --label widegrip-fit-v1 --seconds 4000 --minimum-free-gib 4
python3 widegrip_study.py seal pilot
python3 widegrip_study.py run pilot 0 1
python3 widegrip_study.py seal test
python3 widegrip_study.py run test 0 12
python3 score_wide_grip.py
```

For the archived December 3 run, pairs 0–3 use the original validator. To resume it after applying the portability fix, copy the original evaluation source to `shape-flow-v1/widegrip-eval-portable-src`, replace only `pour_bottle_geometry.py`, then run the following once with the original manifests still present.

```sh
python3 widegrip_study.py seal portable 4 12
python3 widegrip_study.py run portable 4 12
python3 score_wide_grip.py
```

# Training transport on 30 curved bottles

The task starts with the bottle on the table. AIWorker must lift it, bring its mouth inside the cup rim and keep it there through at least 2 mL of transfer. This experiment ends with braking the tilt and bringing the bottle upright. Filling the cup to its final target and placing the bottle back on the table are later stages.

![Thirty CAD profiles with selected grasp heights](figures/curved-bottles.webp)

Ten dimension sets vary the waist, lobe diameters, peak heights and bottle height. Each set produces three rotationally symmetric bottles with a curved lower body, a curved upper body, or both. The 30 designs span 152–170 mm in height. All have an 18 mm inner opening and 2.4 mm walls. The original nominal hourglass is a separate, 31st shape.

## Inputs and training

- **Geometry and grasp.** The existing grasp selector receives the known CAD profile. The upright mesh check tests eight heights per bottle against the simulated FFW-BG2’s palm, fingers and table. Every first-choice grasp passed. The selector chose 78 mm on all bottom- and double-curved bottles and 48 mm on all top-curved bottles. The grasp weights stay frozen. [Profile and grasp catalog](../evidence/bottle-size-A/curves-catalog.json)
- **Demonstrations.** The privileged teacher gets fixture positions, joints, contacts and particle inventories. Each of the 30 training shapes has its own native Isaac Sim trial. Training runs retain 20 Hz state and event records. The autonomous evaluation records three camera views and uses RGB landmarks, joint measurements and the declared vessel profile.
- **Geometric warm-start.** For each of the 30 profiles and three liquid inventories (45, 65 and 80 mL), integrate the vessel cross-section below the mouth to estimate the tilt at first outflow under a horizontal free surface. Supervised pretraining uses these estimates to slow the tilt near onset. Native contact and measured flow then refine the same weights. The calculation excludes slosh, surface tension and dynamic slip.
- **Policy.** A two-head network learns lateral travel and tilt increments by supervised learning. Training uses contact-supported states from demonstrations plus 512 sampled corrective states per profile. Labels reflect measured motion rates and flow onset where available. They teach alignment before tilt and slower motion near flow onset. The gripper remains commanded closed during transport. The arm position target advances under load to compensate for wrist sag. An existing visual gain estimator initiates upright braking.
- **Evaluation.** Before fitting, register six fresh placements on training shapes (two per family) and one placement of the original hourglass. The hourglass contributes no training rows. Score stable grasp, arrival over the rim, initial delivery and spills from simulator measurements withheld from the actor. The strict metric requires a visually and physically confirmed grasp, five consecutive 20 Hz samples above the opening before first gain, containment through the first 2 mL, at least 80% bilateral contact in that window, at least 2 mL retained and zero spill over the trial. The physical samples and camera decisions support separate diagnoses of missed grasps, missed transfer and premature visual stops.

## Measured training coverage

The RTX 4090 ran 30 primary teacher episodes and five corrective episodes in Isaac Sim. Every shape contributed a measured lift, at least 2 mL peak cup gain, and contact-supported training states. Source fill on the primary layouts was 45 mL for the bottom-curved bottles, 65 mL for the top-curved bottles and 80 mL for the double-curved bottles. Differences between these rows reflect both shape and fill. [Primary episodes](../evidence/bottle-size-A/curves-teachers.json) · [Corrective episodes](../evidence/bottle-size-A/curves-corrections.json)

| Bottle family | Teacher episodes | Shapes lifted with ≥2 mL gain | Shapes with a spill-free transfer | Held states |
|---|---:|---:|---:|---:|
| Bottom-curved | 10 | 10/10 | 0/10 | 2,554 |
| Top-curved | 13 | 10/10 | 10/10 | 2,503 |
| Double-curved | 12 | 10/10 | 0/10 | 2,500 |

Geometric pretraining ran 25 epochs on 17,280 examples. Fine-tuning ran 65 epochs on 7,557 measured held states and 15,360 sampled corrections. On 4,800 separate sampled corrections, the selected epoch 63 had 0.024 mm lateral-step error and 0.025° tilt-step error (mean absolute errors). Collecting the 35 demonstrations took 2.13 elapsed machine hours. The two isolated fitting jobs took 10.6 and 21.0 seconds, including startup. The fine-tuned checkpoint is `shape-flow-v1/curves-v1/transport.pt` on Ubuntu, SHA-256 `726c35f278d65337c80de5f4b60d06fac55450ff27f944f9121f43f6ec7c8305`. [Pretraining](../evidence/bottle-size-A/curves-geometry-fit.json) · [Fine-tuning](../evidence/bottle-size-A/curves-fit.json)

## Autonomous results in Isaac Sim

The frozen controller ran seven fresh starts on the 4090 in 25.2 elapsed machine minutes. Six used separate placements on training shapes, two per family. The seventh used the original hourglass, whose profile contributed no training states. Five physical lifts occurred, three received visual confirmation and two retained at least 2 mL. Neither transfer finished within the two-particle spill allowance. The five trials without delivery had zero spill. [Scored trials](../evidence/bottle-size-A/curves-tests.json) · [First-drop and stop audit](../evidence/bottle-size-A/curves-autonomy-audit.json)

| Bottle | Net cup gain | Total spill | What happened |
|---|---:|---:|---|
| Bottom 02 | 0 mL | 0 | Lifted, camera verification timed out |
| Top 04 | 0 mL | 0 | Timed out approaching the bottle |
| Double 06 | 26.82 mL | 32.41 mL | Held the mouth over the rim, first 2 mL landed spill-free at 11.455 s. First spill at 12.105 s. Braked on timeout |
| Bottom 09 | 0 mL | 0 | Confirmed lift, reached over the rim and timed out tilting without transfer |
| Top 07 | 0 mL | 0 | Timed out locating the bottle |
| Double 03 | 0 mL | 0 | Lifted, camera verification timed out |
| Held-out hourglass | 17.51 mL | 0.75 mL | Both fingers held through the first 2 mL, with 21 particles already lost. Visual braking triggered at 16.84 mL gain. Total loss was 129 particles |

![Task camera view of Double 06 over the cup at the first 2 mL](figures/double-06-first-transfer.webp)

The task camera recorded Double 06 at the first 2 mL. The learned transport maintained bilateral contact and mouth alignment through this point. The visual stop never confirmed liquid gain on this trial. The next experiments should collect labeled RGB views of curved shoulders during grasp and tilt, then train and evaluate the lift verifier and early liquid-gain signal on fresh layouts.

### What the cameras saw during transfer

These are the first policy observations after simulated cup gain crossed 6 mL in each autonomous trial that transferred liquid. All three RGB timestamps agree within 0.1 ms of the observation time. The fixed task and cup-detail cameras share a viewpoint. On both pours the bottle overlaps the cup rim in the detail crop used to estimate gain. The wrist camera shows part of the stream from another angle. The gain estimator compares the current 48 × 48 cup-detail crop to the pre-lift crop.

| Bottle | Trial and observation index (zero-based) | Cup gain | Smoothed visual estimate |
|---|---|---:|---:|
| [Double-curved 06](figures/double-06-pour-views.webp) | `curves-test-02`, 237 | 6.28 mL | 1.71 mL |
| [Held-out hourglass](figures/hourglass-pour-views.webp) | `curves-test-06`, 273 | 6.26 mL | 1.93 mL |

The camera frames come from `data/demo_0/obs` in each trial's `episode.hdf5`. The cup gain comes from the preceding transition's `ground_truth/cup_ml` relative to initial inventory. The estimate comes from the aligned entry in `policy-decisions.json`. Reconstruct the two inputs using `pour_transport.level_image`, the logged rim position, the camera calibration and the checkpoint's table height. This comparison shows partial occlusion and underestimation in the same frames. Measuring the effect of occlusion would require a matched unobstructed view.

## Approaching a waist below a wide shoulder

In the first demonstrations on a top-curved bottle and a double-curved bottle, vertical descent displaced the bottle by approximately 37 mm and 31 mm. Both stayed on the table despite contact with both fingers. With a side entry, the open hand descends beside the shoulder and then slides horizontally into the waist. On all 20 training placements with an upper lobe, 59 sampled arm poses cleared the upright bottle, cup and table. Both corrected training trials lifted. The top-curved teacher trial reached 36.79 mL peak cup gain with zero particles spilled. The double-curved trial reached 22.93 mL with 23 particles spilled. For the remaining training placements in a family, the driver adopts side entry after that family's pilot verifies a lift. The registered poses, seeds, fills and autonomous layouts stay fixed. The collector records the executed manifest hash from the native container and keeps the original registration. [Full-hand path checks](../evidence/bottle-size-A/curves-side-entry.json)

## Reproduction

The native study root is `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`. Use the existing Isaac Sim 5.1 image, FFW-BG2 USD, native asset and calibration manifests, previous routed transport checkpoint, and frozen wide-grip chained checkpoint. Stage the training and student snapshots as `shape-flow-v1/curves-src` and `shape-flow-v1/curves-student-src`. Use a new output directory for a new experiment. Each native manifest hashes its source files and dependencies.

```sh
# In the CPU USD environment, with the curriculum geometry on its import path:
python screen_wide_grips.py screen.json --curriculum
# Place the result and the nominal hourglass-screen.json in shape-flow-v1/curves-v1.
python3 run_curves_4090.py --gpu 4090 --helper curved_study.py --label curves-catalog --seconds 300 --minimum-free-gib 4 -- catalog
python3 curved_study.py register
# In the CPU USD environment:
python curved_study.py preflight
# Stage the new planner in curves-repair-src and curves-student-src.
# Run check_curved_entry.py in the CPU USD environment and save its JSON
# output as shape-flow-v1/curves-v1/side-entry-check.json. Repeat with
# --reference-layouts to create reference-layout-check.json for recovery.
python3 curved_study.py seal train
python3 curved_study.py run train 0 30
python3 run_curves_4090.py --gpu 4090 --helper fit_curved_transport.py --label curves-fit --seconds 2400 --minimum-free-gib 4
python3 curved_study.py seal test
python3 curved_study.py run test 0 7
python3 audit_curved_trials.py
```

Stage `tools/run_isolated_perception_job.py` as `curves_gpu_guard.py` alongside `tools/run_curves_4090.py` and `tools/curved_recovery.py`. Before fitting, the driver collects a side-entry demonstration for each failed training lift with a clear checked path. If a side entry also fails, one training retry uses a successful same-family teacher placement. All 30 shapes passed the open-hand path screen on those reference placements. [Training retry placements](../evidence/bottle-size-A/curves-reference-layouts.json)

The launcher pins the RTX 4090 and yields to foreign compute. The initial setup of the second demonstration rejected an inherited template height scale before any control action. The registered shapes use their nominal dimensions. The corrected preflight verified the geometry for all 37 starts.

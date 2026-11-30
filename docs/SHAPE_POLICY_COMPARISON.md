# Full-task shape transfer in Isaac Sim

Each trial starts with a loose bottle and a partly filled cup on the table. A stationary FFW-BG2 must approach, grasp, lift, pour, stop, bring the bottle upright while withdrawing, place it to one side, release and retreat. The field of view and start pose are shared across architectures. The bench and robot serve different experiments.

## Drainage fixture

Three bottles share the 48 mm grip height and 18 mm inner mouth diameter. The straight, round-shouldered and bulb profiles have progressively steeper internal shoulders. Each starts with 28 or 60 mL. A kinematic fixture rotates about the mouth at 20°/s, then holds each sampled tilt for two seconds. The liquid consists of native PhysX PBD particles with 1.8 mm spacing. A wide receiver catches the stream. The six rows in the linked evidence are six physical simulation trajectories, with repeated measurements along each trajectory. [Fixture results](../evidence/bottle-size-A/shape-flow-native-sweep.json)

## Controller comparison

The flat student has one joint-action decoder. The routed student has seven smaller decoders and a supervised stage classifier that selects the active decoder. Both receive identical stage labels at training time. Both students start at the same home position, output eleven joint targets at 20 Hz and use identical limits. Every action during evaluation comes from the student. There is no programmed grasp trajectory or scripted return in either student.

The observation comprises the task, cup-detail and wrist RGB frames, a crop below the estimated lip, measured joint positions and velocities, the wrist-camera transform, elapsed time and declared vessel geometry. The mouth projection assumes the bottle is in the gripper. Occlusion or a missed grasp can invalidate it. The temporal image difference spans 0.20 seconds. Both students learn auxiliary estimates of cup surface height, cup rise rate and source outflow. Source outflow supervision comes from differences in bottle inventory. It measures liquid leaving the bottle, which can miss the cup. The wrist wrench is recorded separately where available. Historical training recordings do not include this sensor.

The objective combines Huber loss for joint-target offsets, cross-entropy for stage and stop reason, and Huber loss for the three liquid estimates. Both students use the same demonstrations, validation split, optimizer, update budget and checkpoint selection score. Relative head widths approximately match parameter counts. Stage labels select the training expert. Its predicted stage selects the expert at runtime. Simulation poses, contacts, inventories, outcomes, initial volumes and designated stop reasons are withheld from both students during execution.

## Training evidence

Both 4070 fits used 67 complete training episodes and 11,445 synchronized observations sampled every fourth step. Ten separate straight-bottle episodes supplied 1,683 validation observations. The new robot demonstrations contributed three round-shouldered successes. A fourth demonstration lost 21 particles and was excluded. The old visual controller separately failed localization in four round-shouldered training layouts. [Dataset and checksums](../evidence/bottle-size-A/shape-task-data.json) · [Frozen weights and fit](../evidence/bottle-size-A/shape-task-fit.json)

On 1,064 validation observations during pouring, the flat and routed policies each had about 5.4 percentage points of mean absolute height error. Their estimated source outflow achieved an AUC of 0.986 for distinguishing rates above the 1 mL/s threshold. Both chose the correct first stop reason on 10 of 10 held-out teacher trajectories. These are measurements along recorded teacher actions. [Offline monitor validation](../evidence/bottle-size-A/shape-task-observation-validation.json)

Against the measured bottle geometry in 4,375 tilted, verified-grasp validation frames, the projected mouth had median 3D error 1.76 mm and 95th-percentile error 9.01 mm. In the task camera the 95th-percentile error along the worst image axis was 5.86 pixels. Raw red-pixel coverage below the projected lip had AUC 0.782 against the same flow threshold. The two new upright wrist comparisons each showed about 0.018 N of measured force difference for a nominal additional 0.510 N of liquid weight. The trials used slightly different poses and had no dry tare. The students omit the wrench. [Camera check](../evidence/bottle-size-A/shape-task-tip-validation.json) · [Wrist measurements](../evidence/bottle-size-A/shape-task-wrench-validation.json)

## Paired evaluation

Four placements cross normal/swapped object order with a near-full/empty goal. Both students receive identical initial conditions for each placement across all three shapes, giving twelve pairs and 24 autonomous starts. The order of controllers alternates by pair. The bulb shape appears in the mechanical calibration and the declared geometry registry. It has no supervised robot demonstration. The fixed task and cup-detail cameras remain in both arms of the experiment to isolate controller architecture.

The primary endpoint requires a verified lift; bilateral grip for at least 80% of tilted samples; more than 2 mL delivered; the correct stop reason; a final height of at least 90% for a full stop, or no more than two source particles at the empty stop and finish; peak height below 98%; upright set-down within 5 mm of the table; placement 12–29 cm from the cup; open fingers and completed motion. Accepted trials may lose up to two particles. Strict trials lose zero. Report all starts and paired discordances. A no-grasp trial that spills nothing fails.

## Autonomous results

Both students completed 0/12 full tasks. Each commanded closure in all 12 starts and failed to make bilateral finger contact in all 12. Each issued a stop before a verified grasp on every start. The median closest distance from the gripper center to the bottle grasp center was 116 mm for the flat policy and 122 mm for the routed policy. Ten successful teacher validation episodes reached a median closest distance of 0.18 mm. These distances are independent offline measurements. [Grasp audit](../evidence/bottle-size-A/shape-task-grasp-alignment.json)

The flat student knocked the normally placed bulb bottle off the worktop in one near-full trial. Its entire 80.0 mL ended outside the vessels, the cup inventory stayed at 23.68 mL, and the rigid bottle fell below the modeled worktop. The routed student had zero measured loss and zero meaningful transfers across 12 attempts. Accepted-rate difference was zero percentage points on the paired layouts. Neither student reached the phase where a comparison of autonomous liquid control would be informative. [Paired outcomes](../evidence/bottle-size-A/shape-task-comparison.json)

The next full-task experiment should make the observed bottle-to-gripper displacement an explicit servo target, collect corrective actions along learner rollouts (DAgger), and gate pouring and empty/full stops on visually confirmed lift and finger obstruction. Keep the successful hybrid and these frozen student checkpoints as comparison points.

## Bulb-flask mechanical controls

After the student weights were frozen and all 24 autonomous starts finished, a privileged simulation teacher ran the two normal-layout bulb-flask goals. It used the known placement, measured grasp contacts and native liquid inventories. Neither control entered the training or validation data.

| Goal | Verified grip | Delivered | Final state | Spill |
|---|---|---:|---|---:|
| Near-full cup | Yes | 22.91 mL | 93.74% of rim height, completed side placement and release | 0 particles |
| Empty 28 mL flask | Yes | 25.96 mL | 2.04 mL remained at 164.98° after a 4 s hold at the commanded 165° limit; completed return | 0 particles |

The first control demonstrates feasibility for the held-out bottle. The empty-source goal remains unachieved with this bounded motion. A controller needs a distinct angle-limited outcome when flow ceases while liquid remains. [Native receipts and control measurements](../evidence/bottle-size-A/shape-task-native-receipts.json)

## Reproduction

Use the original 4070 Isaac Sim installation, robot USD, frozen perception/cup seed assets and private HDF5 recordings on Ubuntu. The release bundles use the layout in `tools/run_isolated_perception_job.py`. For evaluation, copy the complete study runtime to `shape-flow-v1/student-src` and overlay the current student module there before caching or fitting. The native baseline runtime is the archived `wide-mixed-r31c/src` snapshot with the tracked shape-study modules overlaid. Source and checkpoint digests are in each sealed native batch. The commands below run from the existing Ubuntu study directory during fresh study preparation.

```sh
python3 run_shape_flow_4070.py --bottle-physics --helper shape_flow_bench.py --label shape-flow-sweep2 --minimum-free-gib 1
python3 run_shape_flow_4070.py --helper prepare_shape_task.py --label shape-task-prep1 --minimum-free-gib 1
python3 seal_shape_batches.py mentor
# For I = 0..3 use mentor-I.json with --bottle-physics --shape-batch, --helper shape_robot_batch.py.
python3 run_shape_flow_4070.py --helper fit_shape_policies.py --label shape-fit-v1 --seconds 7200 --minimum-free-gib 1
python3 seal_shape_batches.py evaluation
# For I = 0..11 run the paired evaluation-I.json manifests using the same isolated batch helper.
python3 score_shape_policies.py
# Copy the student snapshot to feasibility-src and overlay the mechanical-control runtime.
python3 seal_shape_batches.py feasibility
# Run feasibility-0.json and feasibility-1.json separately under the isolated 4070 launcher.
python3 summarize_shape_evidence.py
```

The host launcher locks the project’s 4070 job slot, verifies the storage mount and monitors the assigned GPU. The native test containers have one visible GPU and no network. CPU image preparation can run separately under an idle I/O class with no visible GPU. Large model weights and recordings stay on Ubuntu.

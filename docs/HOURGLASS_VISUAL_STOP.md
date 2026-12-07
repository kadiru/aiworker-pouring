# Visual stopping on the swapped hourglass

This Isaac Sim benchmark measures the first 2 mL delivered with a held bottle and continuous mouth alignment. A passing trial requires a visual stop after at least 2 mL, at most two lost particles, and completion of the return to upright. Timed stops and premature visual stops both fail.

## Why the two placements timed out

Both previous swaps reached the 17-second post-lift deadline. On the first, the two-camera model read 2.64 mL when the cup had gained 4.76 mL. On the second, the cup had gained just 2.75 mL by the deadline. Measured cup gain first exceeded 0.05 mL at 17.80 and 18.90 seconds of trial time, respectively, with the first 2 mL measured at 19.70 and 20.70 seconds. The deadline fell at 21.00 seconds of trial time. Before the stream appeared, the model already read about 1–1.5 mL, enough to engage the flow regulator and slow down the wrist. [Original runs](../evidence/bottle-size-A/outline-transfer-v7.json)

## Sensing and motion

A ridge regression estimates cup gain from color changes in both 48 px camera crops. The first frame at 120° of tilt establishes a reference for the bottle already in the camera view. Each frame provides 24 red-channel contrasts per view. The regression was fit on 970 observations from seven earlier hourglass episodes and checked on 526 observations from three separate episodes. Some earlier episodes repeated placements. The four revision 7 recordings were reserved for diagnostic replay. The runtime receives RGB, calibration and joint feedback. Particle counts supply the offline labels and trial scores.

On the three validation episodes, mean absolute error during transfer was 0.22, 0.59 and 0.40 mL. On the two timeout replays, the errors fell from 0.91 to 0.47 mL and from 0.73 to 0.20 mL. The new endpoint estimates were 3.90 and 2.00 mL. Replaying the original motion still produced two timeouts because the first trace lacked four consecutive confident votes and the second lacked sufficient fill.

For live pours the controller uses the larger of the optical and paired estimates, retaining the original paired classifier for confidence. The brake still requires four consecutive frames at 3.5 mL or more and confidence of at least 0.65. When optical gain is below 0.75 mL and paired confidence below 0.05, the wrist can advance up to 0.18° per 50 ms observation during deep tilt. The 17-second deadline, physical liquid, RGB networks, grasp and upright-return path stay fixed.

## Two matched 4090 pours

| Original failure | Previous → new time to 2 mL | Color / original network / measured gain at brake | Final cup gain | Particles lost |
|---|---:|---:|---:|---:|
| Fill underestimated | 19.705 → 16.505 s | 4.16 / 2.80 / 5.18 mL | 5.38 mL | 1 |
| Late flow | 20.705 → 17.155 s | 4.05 / 3.45 / 5.35 mL | 5.63 mL | 0 |

The two visual stops occurred 1.05 and 1.10 seconds after 2 mL landed. Both bottles returned upright and the unchanged visual classifier supplied the required confidence. The first startup yielded to a humanoid GPU allocation before any pour. The original seed and placement were retried after its supervisor exited. The guard monitored each isolated 4090 job and kept the 4070 available for other work.

## Four fresh placements

| Isaac Sim placement | Final cup gain | Particles lost | Visual stop delay after 2 mL |
|---|---:|---:|---:|
| Swapped A | 4.82 mL | 1 | 1.10 s |
| Swapped B | 7.02 mL | 2 | 1.35 s |
| Normal control | 3.94 mL | 1 | 1.05 s |
| Swapped C | 5.35 mL | 0 | 1.05 s |

All four fresh pours and both matched pours passed, including the upright return. Two of the six were completely spill-free. The six scored Isaac Sim jobs used 38.9 minutes of elapsed simulator time on the 4090. The compact readout was fit separately on CPU. The benchmark covers the first measured transfer through the upright brake in simulation. Near-full stopping, set-down and hardware performance require separate trials. [Positions, seeds, six verified recording hashes, simulated outcomes and device receipts](../evidence/bottle-size-A/hourglass-stop-v8.json)

## Reproduction

Use the Ubuntu study directory `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`. Clone its sealed `shape-flow-v1/outline-v7-src` to `shape-flow-v1/outline-v8-src`, overlay `runtime/src/pour_transport.py` and `runtime/src/pour_cup_gain_readout.py`, and create an empty `shape-flow-v1/gain-replay-dec7`. Use the existing camera checkpoint `shape-flow-v1/viewpair-v1/paired.pt` and `outline_sealed_guard.py`. The replay uses Isaac Python with HDF5, the two synchronized cup-detail recordings and the calibrated camera intrinsics and extrinsics. The host runs the fit and evaluation. Install the repository's study, audit, and fit scripts together so the imported runner supports per-attempt GPU receipts.

```sh
# Inside the CPU-only Isaac container with the sealed runtime on PYTHONPATH
python replay_hourglass_gain.py
# On Ubuntu with the study helper modules on PYTHONPATH
OPENBLAS_NUM_THREADS=1 python3 fit_hourglass_gain.py
python3 hourglass_stop_study.py 8
python3 hourglass_stop_study.py 8 --verify
```

The case manifests seal positions, seeds, model weights and source hashes before the first launch. The four reserved cases include three swapped bottle/cup placements and one normal-layout control. The visual stop, held transfer and spill checks on both matched cases gate all four. [Readout weights, episode splits and recorded-frame results](../evidence/bottle-size-A/hourglass-color-fit.json)

For storage, 103 closed AIWorker recordings totaling 2.39 GB were copied to the external disk, SHA-256 verified and linked from their original locations. The host manifest is `/media/kadir/backup/AIWorker-archive/2026-12-07/manifest.jsonl`.

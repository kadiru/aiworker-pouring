# Does the bottle hide the cup during a pour?

On December 4 (Pacific), AIWorker repeated two autonomous Isaac Sim pours on the RTX 4090. Each retained its original seed, fixtures, camera settings, grasp, motion, stop logic and checkpoint (`726c35f278d6…`). The added observer faced the cup from the opposite azimuth at the same height, elevation, distance, focal length and resolution. Only the original camera drove the frozen controller. [Registered layouts and checkpoint](../evidence/bottle-size-A/opposing-view-registration.json)

![Double-curved 06, simultaneous original and opposite views](figures/viewpair-double-06.webp)

![Hourglass, simultaneous original and opposite views](figures/viewpair-hourglass.webp)

The stills show the first policy observation after cup gain exceeded 6 mL. The 440 px windows are cut from the two 1024 px recordings around the same estimated rim. Each caption gives the corresponding smoothed model estimate. The model uses a separate 48 × 48 rim-normalized crop from each camera and its own matching pre-lift reference.

## Matched comparison

| Bottle | View | Early gain MAE | Delay detecting 2 mL | Visual brake delay | Actual cup gain at that signal |
|---|---|---:|---:|---:|---:|
| Double 06 | Original | 2.24 mL | 0.55 s | Missed | — |
| Double 06 | Opposite | 3.09 mL | 0.65 s | 0.95 s | 13.79 mL |
| Hourglass | Original | 2.01 mL | 0.65 s | 1.75 s | 13.71 mL |
| Hourglass | Opposite | 2.59 mL | 1.00 s | 1.70 s | 13.54 mL |

For both views, the original gain network and its temporal filtering were replayed from the same lift through the actual brake command. Gain means additional liquid since episode start. Early error covers the first recorded gain through the first observation at or above 8 mL (23 and 38 frames respectively). Delay is measured from the simulator's first 2 mL cup gain. A visual brake requires four consecutive 20 Hz observations with smoothed gain ≥3.5 mL, positive-class probability ≥0.65 and tilt ≥64°. Scoring compares camera time to observation time within 0.1 ms and uses the preceding transition's measured inventory. The original replay reproduced logged estimates within 0.005 mL. [Per-trial measurements and GPU receipts](../evidence/bottle-size-A/opposing-view-comparison.json)

On Double 06 the live controller timed out 9.60 seconds after 2 mL landed, with 25.77 mL already in the cup. The opposite-view call is a *shadow* signal calculated from that same trajectory. The simulated pour finished with 26.37 mL gain and 32.30 mL spilled. On the hourglass the actual visual brake fired after 1.75 seconds, with 14.91 mL final gain and 0.87 mL spilled. Both images of each bottle show the rim more clearly from the opposite side. The original estimator had lower early volume error in both trials. Equal averaging of the two outputs still missed Double 06's visual brake.

## Two-view training

The opposite view recovered a missed brake without any premature signal on the two matched trials. That satisfied the registered condition for retraining. Four additional teacher pours recorded both bottles at two starting cup inventories, with the same two camera optics. Training used the two frozen trials and two teacher episodes (1,194 paired observations). The remaining two complete teacher episodes (638 observations) were used for model selection. All four fresh autonomous layouts were reserved before the frozen reruns.

Only the gain and confirmation head was trained. Its inputs are frozen visual features and changes in red intensity over a 4 × 4 grid in each normalized cup crop, relative to the pre-lift view. Supervised targets are simulator-measured cup gain and gain ≥2.5 mL. An 80-epoch AdamW fit selected epoch 77, with early wet-frame errors of 0.19 and 0.60 mL on the two model-selection clips. These are unsmoothed regression errors. The native checkpoint comparison found that the new head added 9,050 parameters and preserved every parent tensor and field. The original gain estimate still feeds the motion policy. Only the brake sees the learned two-view output, using the same voting rule as before. [Fit and recording provenance](../evidence/bottle-size-A/opposing-view-fit.json)

## Four fresh autonomous layouts

The new detector ran live in four reserved Isaac Sim trials on December 4–5 (Pacific). Each start used a new seed and placement. The goal was to keep the held bottle mouth over the opening until 2 mL arrived and then brake. The four evaluations took 13 minutes 26 seconds of elapsed machine time.

| Bottle and layout | Early fill error, original → two views | Live brake delay after 2 mL | Final cup gain | Spilled | Outcome |
|---|---:|---:|---:|---:|---|
| Double 06, normal | 2.21 → 0.82 mL | 0.50 s | 9.55 mL | 1 particle (0.006 mL) | Passed the two-particle rule |
| Double 06, swapped | — | — | 0 mL | 0 | Lifted, awaiting visual grasp confirmation at timeout |
| Hourglass, normal | 1.66 → 0.65 mL | 0.75 s | 7.89 mL | 91 particles (0.531 mL) | Held through transfer, exceeded spill limit |
| Hourglass, swapped | — | — | 0 mL | 0 | Lifted, awaiting visual grasp confirmation at timeout |

Both normal placements held the mouth over the rim with both fingers in contact through the first 2 mL. At the brake command the measured gains were 6.59 and 6.10 mL. Liquid continued to land as the bottle turned upright. On these same frames the original signal had yet to meet its four-vote brake threshold. Both error estimates use the interval from first liquid to the earlier of 8 mL or the actual brake. A later original-only stop on these fresh placements was unobserved. [All four recordings, hashes and scores](../evidence/bottle-size-A/opposing-view-fresh.json)

Overall, 2/4 starts transferred liquid, 1/4 passed the inclusive two-particle limit and 0/4 transferred with zero spill. The two normal pours are in `media/opposing-cup-views-fresh.mp4`. The opposite camera was fixed in the scene for this study. A robot-mounted viewpoint still needs evaluation.

![Double-curved 06 in the fresh normal placement](figures/viewpair-fresh-double-normal.webp)

![Hourglass in the fresh normal placement](figures/viewpair-fresh-hourglass-normal.webp)

Next, replay the two swapped lift verifications and measure the hourglass stream's landing position during the initial tilt. By the brake command, the hourglass had already lost 0.420 mL (72 particles) to the table.

## Reproduction

Use the native Ubuntu study `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, its Isaac Sim 5.1 image and FFW-BG2 assets. Copy the registered `curves-student-src` snapshot to `shape-flow-v1/viewpair-src` and apply the opposite-camera addition to its `pour_recording.py`. Snapshot creation verifies that all other runtime dependency hashes match the two original manifests. The camera eye is [0.14, 0.10, 1.35] m, aimed at [0.495, −0.225, 1.060] m. Both cameras use 30 mm focal length. In a new experiment directory:

```sh
python3 viewpair_study.py
for i in 02 06; do
  python3 viewpair_guard.py --gpu 4090 --helper shape_robot_batch.py --bottle-physics \
    --shape-batch viewpair-frozen-$i.json --label viewpair-frozen-$i \
    --seconds 2200 --minimum-free-gib 4
done
# In the matching Isaac Python environment, with stored outputs mounted:
python score_viewpair.py
```

`viewpair_guard.py` is the study copy of `tools/run_isolated_perception_job.py`. It pins one RTX 4090, serializes work and stops its own child if foreign GPU compute appears. Render the two camera windows with `python render_viewpair.py viewpair-frozen-02` or `viewpair-frozen-06` and encode its JPEG stream at 10 fps. The combined frozen movie is `media/opposing-cup-views.mp4`. The individual exports are `media/viewpair-double-06.mp4` and `media/viewpair-hourglass.mp4`.

For the conditional follow-up, the native teacher sources are in `shape-flow-v1/viewpair-teach-src` (the existing `curves-repair-src` teacher plus the opposite-view recorder). The live sources in `shape-flow-v1/viewpair-live-src` add `pour_paired_gain.py` and the updated `pour_transport.py` and `pour_recording.py` to the frozen source. The manifests pin those files and each episode records the checkpoint digest. On the registered host, from the native study directory:

```sh
python3 run_viewpair_followup.py
# In the Isaac Python environment with the same source and output mounts:
python audit_viewpair_fresh.py
python render_viewpair.py viewpair-fresh-02-0 | ffmpeg -framerate 10 -f image2pipe \
  -vcodec mjpeg -i - -c:v libx264 -pix_fmt yuv420p double-normal.mp4
```

The guarded runner reuses completed receipts and fits only after the registered camera check passes. The audit includes every reserved start, compares both signals only through the live brake and verifies that the test recording hashes are separate from the training and model-selection recordings.

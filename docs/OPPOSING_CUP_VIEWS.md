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

On Double 06 the live controller timed out 9.60 seconds after 2 mL landed, with 25.77 mL already in the cup. The opposite-view call is a *shadow* signal calculated from that same trajectory. The physical replay finished with 26.37 mL gain and 32.30 mL spilled. On the hourglass the actual visual brake fired after 1.75 seconds, with 14.91 mL final gain and 0.87 mL spilled. Both images of each bottle show the rim more clearly from the opposite side. The original estimator had lower early volume error in both trials. Equal averaging of the two outputs still missed Double 06's visual brake.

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

`viewpair_guard.py` is the study copy of `tools/run_isolated_perception_job.py`. It pins one RTX 4090, serializes work and stops its own child if foreign GPU compute appears. Render the two camera windows with `python render_viewpair.py viewpair-frozen-02` or `viewpair-frozen-06` and encode its JPEG stream at 10 fps. The full local movies are `media/viewpair-double-06.mp4` and `media/viewpair-hourglass.mp4`.

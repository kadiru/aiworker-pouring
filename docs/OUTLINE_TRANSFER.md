# Swapped lifts and initial stream placement

The three targeted Isaac Sim starts are the two swapped lifts and the normal hourglass spill from the [opposing-camera study](OPPOSING_CUP_VIEWS.md). The complete two-view checkpoint is frozen at `f26bb709ae82eb1b80cd931ec06ffe164835afe0b17352f516af919e8bb00dd9`. Its temporal filter, four-vote rule and brake command are identical to the parent.

## Recorded-image checks

| Swapped start | Original horizontal bottle error | Outline fit error |
|---|---:|---:|
| Double-curved 06 | 44.0 mm | 3.0 mm |
| Hourglass | 25.5 mm | 0.9 mm |

The neck model proposes a search region. The new observer projects the upright CAD rings and side contours into task-camera RGB. Before grasp, it fits the bottle base on the work surface. After closing, it compares the image fit for a lifted bottle with the fit for one still on the table. Five consecutive confirmations still require a raised hand and obstructed finger joints. This observer uses camera calibration, the declared bottle profile and joint positions. Simulator object poses are available only for scoring.

Replay included eleven previous episodes. Nine had accepted initial outline fits. One historical proposal was too far off to fit confidently and another never produced a neck proposal. The lifted hypothesis passed on zero of 21 stationary control frames. [Replay measurements](../evidence/bottle-size-A/outline-lift-replay.json)

During the original normal hourglass pour, the mouth was about 10 mm off-center as flow began. The repaired motion reduces mouth height as the bottle tilts and shifts its aim against the outgoing stream. Particle positions are logged separately for diagnosing spill.

## Three matched pours with outline lift verification

All three original layouts lifted, held the mouth over the rim, transferred at least 2 mL and braked on visual confirmation. Revision 1 retained 7.44 mL with 10 particles lost on the normal hourglass, 15.76 mL with four lost on swapped Double 06, and 9.90 mL with 11 lost on the swapped hourglass. Zero of three met the two-particle limit. No fresh placements ran on this revision. [Per-trial evidence](../evidence/bottle-size-A/outline-transfer-v1.json)

The normal hourglass lost two particles by the brake command and eight afterwards. All four Double 06 losses occurred about three seconds after the brake as the wrist approached upright. Revision 2 uses the rate of change in observed cup gain to slow or reverse the tilt increment once liquid is landing. The final part of the rotation back to upright eases out to reduce sloshing. The checkpoint, gain filter, vote thresholds and brake trigger are identical.

Revision 2 passed swapped Double 06 with 8.77 mL received and zero lost. The normal and swapped hourglass retained 4.28 and 6.16 mL and lost 13 and five particles. The sampled stream medians passed within 2.2 mm of cup center on both hourglass starts. On the normal start, several source droplets still crossed more than 30 mm downstream of center, beyond the 21.6 mm rim radius. [Revision 2 measurements](../evidence/bottle-size-A/outline-transfer-v2.json)

Revision 3 preserves the Double 06 motion. For the hourglass it calculates clearance from the tilted shell above the actual cup opening and the rest of the shell above the table. This permits a shorter drop into the cup while allowing room for the curved shoulder outside the rim.

Revision 3 lost four particles on the normal hourglass, one on swapped Double 06 and 16 on the swapped hourglass. Joint-angle replay against the USD collision meshes put the wrist housing within 1 mm of the table in all 129 and 159 pre-brake deep-tilt frames on the two hourglass starts. Revision 4 added bounded downward tracking compensation. Its normal hourglass lost nine particles, and the wrist remained within 1 mm of the table in 130/138 deep-tilt frames. The other revision 4 trials were canceled when this constraint was identified. [Revision 3 recordings](../evidence/bottle-size-A/outline-transfer-v3.json) · [Revision 4 diagnostic trial](../evidence/bottle-size-A/outline-transfer-v4-partial.json)

Revision 5 rotates the hand 25° about the bottle's own axis during deep tilt. The mouth keeps the same intended direction while the wrist housing swings clear. IK reached all 61 tested tilt poses per hourglass layout in the kinematic screen, with at least 14.2 mm of deep-tilt mesh clearance. The previous downward compensation is disabled for this motion.

In the targeted live runs, minimum deep-tilt wrist clearance rose to 19.4 mm on the normal hourglass and 18.9 mm on the swapped hourglass. All three physically lifted, visually confirmed, held through the first 2 mL and lost at most two particles. Normal hourglass retained 3.71 mL and lost one particle. Swapped Double 06 retained 9.23 mL and lost one. Swapped hourglass retained 2.65 mL with zero loss and reached 2 mL shortly before the 17-second post-lift timeout. Its gain estimate at timeout was 2.65 mL against a 3.5 mL visual-brake threshold. The first two earned visual-stop credit. The four registered fresh placements were admitted on the requested spill criterion with the same revision 5 checkpoint and runtime. [Three targeted pours and receipts](../evidence/bottle-size-A/outline-transfer-v5-target.json)

## Four fresh autonomous layouts

The three qualifying targeted transfers opened four reserved Isaac Sim starts on December 5. Each used a new seed and a new bottle and cup placement. The two-view stop detector and the revision 5 controller stayed frozen through evaluation. [Target and fresh trial records](../evidence/bottle-size-A/outline-transfer-v5.json)

| Fresh bottle and layout | Cup gain | Particles lost | Outcome |
|---|---:|---:|---|
| Double-curved 06, normal | 6.13 mL | 0 | Visual stop 1.45 s after 2 mL |
| Double-curved 06, swapped | 0 mL | 0 | Weak outline fit and no verified physical lift |
| Hourglass, normal | 3.24 mL | 7 | Visual stop after 0.60 s. One particle had reached the table by braking |
| Hourglass, swapped | 0 mL | 0 | Neck confidence peaked at 0.632, below the 0.65 proposal threshold |

Two of four starts transferred at least 2 mL and stopped visually. One of four passed the two-particle limit. The two starts that never poured count as failures. The next development checks are bottle localization on both swapped placements and the six later losses on the normal hourglass.

The final controller runs from the sealed `outline-v5-src` snapshot. The native command was `python3 outline_transfer_study.py 5 --offset .004 -.010`. All 17 simulation receipts across the development and evaluation runs report clean exits on the guarded RTX 4090. To make recording space, 60 closed AIWorker files totaling 4.68 GB were copied to the external backup disk and hash-verified before replacing the original host paths with links. The manifest is at `/media/kadir/backup/AIWorker-archive/2026-12-05/manifest.jsonl`. Containers replaying those older files need that archive mounted read-only at the same path.

## Native replay and evaluation

In the registered Ubuntu study `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, copy the immutable `shape-flow-v1/viewpair-live-src` runtime to `shape-flow-v1/outline-v1-src`. Overlay the repository versions of `pour_dagger_grasp.py`, `pour_transport.py` and `pour_outline_lift.py`. Copy the bounded launcher `tools/run_isolated_perception_job.py` as `outline_guard.py` and the outline study and audit scripts into the native study directory. The first command below requires the Isaac Python environment with the study, runtime, recordings and HDF5 dependencies on its path.

```sh
python replay_outline_transfer.py
python3 outline_transfer_study.py 1
python3 audit_outline_transfer.py 1
```

The runner seals three matched starts and four unseen placements before evaluating. Each targeted pour must transfer at least 2 mL while held and lose no more than two particles to admit the four fresh starts. The separate full success score also requires a visual stop after 2 mL and completion of the upright brake. A timeout receives no visual-stop credit. The held transfer includes continuous mouth alignment and at least 80% bilateral contact through the measured transfer.

## December 6 follow-up on the three failed placements

The swapped Double 06 neck proposal was about 140 mm from the bottle in the original recording. The previous outline search extended only 55 mm per axis. On the swapped hourglass, all 161 neck-confidence readings were below 0.65, so the controller never attempted an outline fit. The repair accepts four stable neck observations at confidence 0.50 as a search proposal. It first tries the local fit, then searches up to 150 mm per axis if necessary. A silhouette score of at least 0.70 is required to approach the bottle. Lift confirmation still requires finger obstruction and five consecutive visual votes.

At the first eligible decision frame, the repaired fit missed swapped Double 06 by 5.4 mm and the swapped hourglass by 1.1 mm. Across 15 archived starts, 14 produced an accepted fit and none of those 14 stationary frames produced a false lift vote. [Recorded-frame replay](../evidence/bottle-size-A/swapped-outline-replay.json)

On the previous normal hourglass run, one bottle-origin particle hit the table before braking. The remaining six appeared outside the bottle about 3.45 seconds after braking, when the wrist had returned to about 16° from upright. Bottle inventory fell by 0.070 mL in one observation. The revised return slows rotation below 90°, withdraws toward the observed pickup location by up to 85 mm, and adds up to 12 mm of vertical clearance. The checkpoint, camera inputs, gain filter, voting rule, timeout and liquid physics are frozen.

| Matched 4090 Isaac Sim placement | Previous cup gain / particles lost | Repaired cup gain / particles lost | Brake |
|---|---:|---:|---|
| Double-curved 06, swapped | 0 mL / 0, missed lift | 9.56 mL / 0 | Visual |
| Hourglass, swapped | 0 mL / 0, missed localization | 5.19 mL / 0 | Timeout |
| Hourglass, normal | 3.24 mL / 7 | 2.98 mL / 0 | Visual |

All three completed the upright brake. On the normal hourglass the bottle base ended 83.7 mm from cup center, compared with 6.0 mm previously. On the swapped hourglass the stop model estimated 2.64 mL at timeout, against 4.76 mL measured and a 3.5 mL visual threshold. The run qualified for the transfer-and-spill gate.

The original revision 6 launch exited before the first movement because the native script directory shadowed the sealed outline module. It produced no scored trial. Revision 7 runs the simulator entry point directly inside the sealed directory. The four fresh placements and seeds were registered before the first scored launch. Three full-length original placements must pass on that same runtime before the runner admits the four fresh ones.

To reproduce in the native Ubuntu study, copy `shape-flow-v1/outline-v5-src` to a new `shape-flow-v1/outline-v7-src` and overlay the three runtime files named above. Copy `tools/run_isolated_perception_job.py` to `outline_sealed_guard.py`. The replay script runs in the CPU Isaac Python environment with the sealed runtime first on its module path. The following commands use the Ubuntu host Python and study working directory.

```sh
python3 outline_transfer_study.py 7
python3 audit_outline_transfer.py 7
```

### Four fresh placements on December 6

| Fresh 4090 Isaac Sim placement | Cup gain | Particles lost | Brake and delay after 2 mL |
|---|---:|---:|---|
| Double-curved 06, normal | 5.09 mL | 0 | Visual, 1.25 s |
| Double-curved 06, swapped | 8.15 mL | 0 | Visual, 2.20 s |
| Hourglass, normal | 3.31 mL | 0 | Visual, 0.60 s |
| Hourglass, swapped | 3.14 mL | 0 | Timeout, 0.30 s |

All four fresh starts physically lifted, visually confirmed the lift, maintained alignment through 2 mL, retained at least 2 mL and returned upright with zero particle loss. Three stopped on the visual signal. At timeout on the fresh swapped hourglass, measured gain was 2.75 mL and the detector estimated 2.05 mL. On the matched swapped hourglass, measured gain had already exceeded the visual threshold before timeout. These two cases warrant separate checks of time available for flow and visual underestimation. The benchmark ends after braking upright and measures the first transfer. Filling to near-full and setting the bottle down require separate evaluation. [Sealed manifests, seven recordings' checksums, metrics and GPU receipts](../evidence/bottle-size-A/outline-transfer-v7.json)

The seven evaluations used 45.6 minutes of elapsed simulator-job time, summed from the receipts. No training ran. Each job used only the RTX 4090, with a four-CPU quota, a 16 GiB memory limit and the foreign-job guard active. To make recording space, 153 closed AIWorker recordings totaling 2.84 GB were copied to the external disk, verified individually by SHA-256 and linked at their original host paths. The archive manifest is `/media/kadir/backup/AIWorker-archive/2026-12-06/manifest.jsonl`.

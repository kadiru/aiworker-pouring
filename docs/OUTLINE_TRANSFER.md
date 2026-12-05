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

## Native replay and evaluation

In the registered Ubuntu study `/home/kadir/aiworker-pouring-4070/learning/A-scale-dynamic-20261109-v1`, copy the immutable `shape-flow-v1/viewpair-live-src` runtime to `shape-flow-v1/outline-v1-src`. Overlay the repository versions of `pour_dagger_grasp.py`, `pour_transport.py` and `pour_outline_lift.py`. Copy the bounded launcher `tools/run_isolated_perception_job.py` as `outline_guard.py` and the outline study and audit scripts into the native study directory. The first command below requires the Isaac Python environment with the study, runtime, recordings and HDF5 dependencies on its path.

```sh
python replay_outline_transfer.py
python3 outline_transfer_study.py 1
python3 audit_outline_transfer.py 1
```

The runner seals three matched starts and four unseen placements before evaluating. Each targeted pour must transfer at least 2 mL while held and lose no more than two particles to admit the four fresh starts. The separate full success score also requires a visual stop after 2 mL and completion of the upright brake. A timeout receives no visual-stop credit. The held transfer includes continuous mouth alignment and at least 80% bilateral contact through the measured transfer.

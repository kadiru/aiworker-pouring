"""Independent particle scoring for the first two milliliters."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from transport_study import score


class TransportScoreTests(unittest.TestCase):
    def grade(self, *, off_rim=None, loss=0, end_gain=2., lift_time=0.):
        spec = dict(name="synthetic", cup_world=[0.,0.,1.], cup_initial_ml=8.,
                    declared_cup_geometry=dict(rim_z_m=.035,rim_radius_m=.020),
                    declared_bottle_geometry=dict(lip_height_m=.12),bottle_shape="straight",
                    swapped=False,initial_ml=28.)
        rows = []
        actions = []
        for i, gain in enumerate([0.]*6+[.01,1.,2.,end_gain]):
            rows.append(dict(t=.05*(i+1),cup_ml=8.+gain,grasp_verified=True,both_fingers=True,
                    bottle_tilt_deg=30.,bottle_base_height_m=.05,bottle_quat_xyzw=[0,0,0,1],
                    bottle_pose_xyz=[.025 if i==off_rim else 0.,0.,1.05]))
            actions.append(dict(t=.05*i, visual_lift_confirmed=.05*i>=lift_time,
                                stop_latched="visual_cup_gain" if i>=9 else None))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, data in [("samples",rows),("policy-decisions",actions),("metrics",dict(
                policy=dict(done=True,teacher_fallback=False,checkpoint_sha256="synthetic"),
                scene=dict(bottle_kinematic=False,bottle_attachment_joints=[]),grasp_verified=True,
                spill=dict(particle_quantum_ml=.01,ever_table_ml=.01*loss,final_outside_ml=0.)))]:
                (folder/(name+".json")).write_text(json.dumps(data))
            (folder/"episode.hdf5").write_bytes(b"synthetic")
            return score(folder,spec,"flat")

    def test_two_ml_and_supported_call(self):
        row=self.grade()
        self.assertTrue(row["strict"])
        self.assertEqual(row["visual_call_actual_gain_ml"],2.)

    def test_single_off_rim_sample_or_late_lift_breaks_held_transfer(self):
        self.assertFalse(self.grade(off_rim=7)["transport_success"])
        self.assertFalse(self.grade(lift_time=.35)["transport_success"])

    def test_end_inventory_and_table_contact_count(self):
        self.assertFalse(self.grade(end_gain=1.)["transport_success"])
        row=self.grade(loss=2)
        self.assertFalse(row["strict"])
        self.assertTrue(row["accepted_with_two"])
        self.assertFalse(self.grade(loss=3)["accepted_with_two"])


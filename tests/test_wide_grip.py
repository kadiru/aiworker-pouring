"""Physical lift continuity, spill timing and projected grip-height regressions."""
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT/"runtime/src")]
from score_wide_grip import markers, grasp_height, time_back_on_table
from pour_bottle_geometry import declared_geometry


class WideGripTests(unittest.TestCase):
    def test_contact_must_be_consecutive(self):
        sample=dict(both_fingers=True,bottle_base_height_m=.040,bottle_tilt_deg=0.,
                    cup_ml=8.,ever_table_ml=0.,spilled_ml=0.)
        rows=[dict(sample) for _ in range(10)]
        rows[3]["both_fingers"]=False
        rows[8]["cup_ml"]=10.
        rows[9]["ever_table_ml"]=.006
        self.assertEqual(markers(rows,.006),(9,8,0))
        rows[7]["spilled_ml"]=.006
        self.assertEqual(markers(rows,.006),(9,8,1))

    def test_back_on_table_requires_four_resting_samples_before_delivery(self):
        rows = [dict(t=i*.05, both_fingers=False, bottle_base_height_m=0., bottle_tilt_deg=0.)
                for i in range(10)]
        rows[3]["both_fingers"] = True
        self.assertIsNone(time_back_on_table(rows, 0, 7))
        self.assertAlmostEqual(time_back_on_table(rows, 0, None), .20)
        self.assertIsNone(time_back_on_table(rows, None, None))

    def test_height_is_measured_in_the_bottle_frame(self):
        root=.5**.5
        row=dict(bottle_pose_xyz=[1.,2.,3.],bottle_quat_xyzw=[0.,root,0.,root])
        self.assertAlmostEqual(grasp_height(row,[1.1,2.,3.]),100.)

    def test_sealed_mass_allows_only_an_adjacent_float(self):
        from math import inf, nextafter
        fixture = dict(bottle=True, bottle_shape="pear")
        geometry = declared_geometry(fixture)
        adjacent = nextafter(geometry["mass_kg"], inf)
        for expected, accepted in ((adjacent, True), (nextafter(adjacent, inf), False)):
            saved = dict(geometry, mass_kg=expected)
            actual = declared_geometry(dict(fixture, declared_bottle_geometry=saved))
            self.assertEqual(actual == saved, accepted)
        changed = dict(geometry, lip_height_m=nextafter(geometry["lip_height_m"], inf))
        self.assertNotEqual(declared_geometry(dict(fixture, declared_bottle_geometry=changed)), changed)

    def test_curved_curriculum_has_thirty_distinct_open_bottles(self):
        from pour_bottle_geometry import CURVED_PROFILES, CURVED_SIZES, WALL
        self.assertEqual(len(set(CURVED_PROFILES.values())), 30)
        for index, (grip, lower, upper, *_) in enumerate(CURVED_SIZES, 1):
            for family in ("bottom", "top", "double"):
                profile = CURVED_PROFILES[f"{family}_curve_{index:02d}"]
                self.assertTrue(all(z2 > z1 for (z1,_), (z2,_) in zip(profile, profile[1:])))
                widths = [2000*(r+WALL) for _,r in profile]
                self.assertAlmostEqual(widths[5], grip)
                self.assertAlmostEqual(max(widths[:5]), grip if family=="top" else lower)
                self.assertAlmostEqual(max(widths[7:-2]), grip if family=="bottom" else upper)
                self.assertEqual(profile[-1][1], .009)

    def test_new_profiles_keep_the_opening_and_declared_diameters(self):
        for name,outer in (("decanter",.148),("pear",.154)):
            g=declared_geometry(dict(bottle_shape=name,bottle=True))
            self.assertAlmostEqual(g["lip_height_m"],.141)
            self.assertAlmostEqual(g["outer_body_diameter_m"],outer)
            self.assertAlmostEqual(g["profile"][-1][1],.009)
            self.assertGreater(g["mass_kg"],0.)

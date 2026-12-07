"""Cup-relative, post-lift skills. The inherited grasp path runs without modification."""
import io
import math
from collections import deque

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from pour_dagger_grasp import NeckMap, peak, task_image
from pour_guard_vision import cup_crop, plane_point
from pour_shape_policy import LiveActor


def calibration(matrix, pixels, focal, cup, table_z):
    f = pixels * focal / .020955
    return dict(K=[[f, 0, pixels/2], [0, f, pixels/2], [0, 0, 1]],
                T=matrix, cup_geometry=cup, table_z=table_z)


def level_image(encoded, center, cal):
    with Image.open(io.BytesIO(encoded.tobytes())) as frame:
        region = cup_crop(np.asarray(frame), center, cal)
    return np.asarray(Image.fromarray(region).resize((48, 48), Image.Resampling.BILINEAR))


class GainModel(nn.Module):
    """Estimate cup inventory gain using the current and pre-lift detail crops."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 16, 5, 2, 2), nn.SiLU(), nn.Conv2d(16, 24, 3, 2, 1),
            nn.GroupNorm(4, 24), nn.SiLU(), nn.Conv2d(24, 32, 3, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32*6*6, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, initial, current):
        a = initial.float().permute(0, 3, 1, 2)/255.
        b = current.float().permute(0, 3, 1, 2)/255.
        return self.net(torch.cat((a, b-a), dim=1))


class TransportPolicy(nn.Module):
    """Learn lateral step length and tilt increment in the observed cup frame."""
    def __init__(self, routed, feature_count=5):
        super().__init__()
        self.routed = routed
        self.encoder = nn.Sequential(nn.Linear(feature_count, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.router = nn.Linear(32, 2)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(32, 24 if routed else 48),
            nn.SiLU(), nn.Linear(24 if routed else 48, 2)) for _ in range(2 if routed else 1))

    def forward(self, x, stage=None):
        z = self.encoder(x)
        route = self.router(z)
        if self.routed:
            index = route.argmax(1) if stage is None else stage
            heads = torch.stack([head(z) for head in self.heads], 1)
            return heads[torch.arange(len(x), device=x.device), index].sigmoid(), route
        return self.heads[0](z).sigmoid(), route


def motion_features(distance, tilt, gain, lip, radius):
    return [min(distance/.04, 5.), np.clip(tilt/120., 0., 1.5),
            np.clip(gain/6., 0., 2.), lip/.125, radius/.025]


def profile_features(bottle):
    """Dimensionless cross sections and load geometry, available from the declared asset."""
    from pour_bottle_geometry import WALL
    profile = np.asarray(bottle["profile"])
    lip = bottle["lip_height_m"]
    radii = np.interp(np.array([.18, .40, .60, .80, .88])*lip, profile[:,0], profile[:,1])
    return [*((radii+WALL)/.070), bottle["mass_kg"]/.45, bottle["grasp_height_m"]/lip]


def bottle_shell_at_lip(profile):
    from pour_bottle_geometry import WALL
    rings = np.asarray(profile)
    z = np.unique(np.r_[rings[:,0],np.linspace(rings[0,0],rings[-1,0],64)])
    radius = np.interp(z,*rings.T)[:,None]+WALL
    az = np.linspace(0,2*np.pi,72,endpoint=False)
    return radius*np.cos(az),radius*np.sin(az),z[:,None]-rings[-1,0]


def receiving_clearance(shell, angle, aim, cup):
    """Minimum lip height above the rim for the shell over the cup and table."""
    x,y,z = shell
    sin,cos = math.sin(angle),math.cos(angle)
    world_y = y*cos+z*sin
    world_z = z*cos-y*sin
    over_cup = np.hypot(x+aim[0],world_y+aim[1])<=cup["rim_radius_m"]+.006
    rim_drop = -world_z[over_cup].min() if over_cup.any() else 0.
    table_drop = -world_z.min()-cup["rim_z_m"]
    return max(.009,rim_drop+.008,table_drop+.006)


class TransportActor(LiveActor):
    def __init__(self, path, cup, bottle):
        super().__init__(path, cup, bottle)
        fitted = self.saved["transport"]
        self.rim = NeckMap().cuda().eval()
        self.rim.load_state_dict(fitted["rim"])
        self.level = GainModel().cuda().eval()
        self.level.load_state_dict(fitted["level"])
        self.paired_level = None
        if "paired_level" in fitted:
            from pour_paired_gain import PairedGain
            self.paired_level = PairedGain().cuda().eval()
            self.paired_level.load_state_dict(fitted["paired_level"])
        self.paired_gain = 0.
        self.curved = "frozen_grasp_rank" in fitted
        self.shape_inputs = []
        if self.curved:
            from pour_wide_grip import GraspRanker
            rank = GraspRanker().cuda().eval()
            rank.load_state_dict(fitted["frozen_grasp_rank"])
            height = rank.select(bottle)
            self.bottle = dict(bottle, grasp_height_m=height)
            self.grasp_servo.grasp_height = height
            if self.saved.get("curve_side_entry"):
                from pour_workspace_path import side_entry_distance
                self.grasp_servo.side_entry_m = side_entry_distance(bottle, height)
            self.shape_inputs = profile_features(self.bottle)
            self.commanded_lip = None
        self.motion = TransportPolicy(self.saved["routed"], 5+len(self.shape_inputs)).cuda().eval()
        self.motion.load_state_dict(fitted["motion"])
        self.first = None
        self.center = None
        self.phase_angle = 0.
        self.votes = 0
        self.braking = self.finished = False
        self.brake_reason = None
        self.upright_since = None
        self.elapsed_tilt = 0.
        self.smoothed_gain = 0.
        self.recent_gain = deque(maxlen=9)

    def locate_cup(self, obs, robot):
        table = self.grasp_servo.table_z
        uv, confidence = peak(self.rim(torch.as_tensor(task_image(self.first["task_encoded"]),
                                                       device="cuda")[None]))
        task_cal = calibration(self.first["task_world_T_camera"], 384,
                               robot.spec["task_camera_focal_m"], self.cup, table)
        self.rim_confidence = float(confidence[0])
        self.center = plane_point(uv[0].cpu().numpy(), table+self.cup["rim_z_m"], task_cal)[:2]
        self.detail_cal = calibration(obs["cup_detail_world_T_camera"], robot.spec["cup_detail_resolution"],
                                      robot.spec["cup_detail_focal_m"], self.cup, table)
        initial = level_image(self.first["cup_detail_encoded"], self.center, self.detail_cal)
        self.initial_level = torch.as_tensor(initial.copy(), device="cuda")[None]
        if self.paired_level is not None:
            self.opposite_cal = calibration(obs["opposite_detail_world_T_camera"], robot.spec["cup_detail_resolution"],
                                            robot.spec["cup_detail_focal_m"], self.cup, table)
            rear = level_image(self.first["opposite_detail_encoded"], self.center, self.opposite_cal)
            self.initial_opposite = torch.as_tensor(rear.copy(), device="cuda")[None]
        self.target_xy = self.center.copy() if self.curved else self.center + [0., -.008]
        self.first = None

    @torch.inference_mode()
    def act(self, observation, robot, t):
        if self.start is None:
            self.first = {k: observation[k].copy() for k in
                          ("task_encoded", "task_world_T_camera", "cup_detail_encoded")}
            if self.paired_level is not None:
                self.first["opposite_detail_encoded"] = observation["opposite_detail_encoded"].copy()
        if not self.grasp_servo.confirmed:
            return super().act(observation, robot, t)
        if self.center is None:
            self.locate_cup(observation, robot)
            self.lift_time = t
        from robot_pour import WRIST
        q = observation["joint_pos"][:7]
        tcp, orientation = self.fk.fk(q)
        arm = q.copy()
        up = orientation[:, 0]
        offset = self.bottle["lip_height_m"] - self.bottle["grasp_height_m"]
        lip = tcp + offset*up
        tilt = math.degrees(math.atan2(up[1], up[2]))
        target_xy = self.target_xy
        repair = robot.spec.get("outline_lift_transport")
        if repair:
            # Retreat against the outgoing stream as the bottle tilts.
            bias = np.clip((tilt-55.)/55.,0.,1.)
            target_xy = self.target_xy + np.asarray(repair["pour_offset_xy_m"])*bias
        retreat = 0.
        if self.braking and repair and repair.get("clear_return"):
            # Once the mouth points above horizontal, withdraw toward the
            # observed pickup area so the broad base clears the receiving cup.
            fraction = np.clip((87.-tilt)/55., 0., 1.)
            retreat = fraction*fraction*(3.-2.*fraction)
            toward_source = self.grasp_servo.base[:2]-self.center
            target_xy = target_xy + retreat*toward_source*min(1., .085/max(np.linalg.norm(toward_source), 1e-8))
        delta = target_xy - lip[:2]
        distance = float(np.linalg.norm(delta))
        current = level_image(observation["cup_detail_encoded"], self.center, self.detail_cal)
        levels = self.level(self.initial_level, torch.as_tensor(current.copy(), device="cuda")[None])[0]
        gain, prob = float(levels[0])*6., float(levels[1].sigmoid())
        self.smoothed_gain = .7*self.smoothed_gain + .3*gain
        features = motion_features(distance, tilt, self.smoothed_gain, self.bottle["lip_height_m"],
                                   self.bottle["outer_body_diameter_m"]/2)
        rates, gate = self.motion(torch.tensor([features+self.shape_inputs], dtype=torch.float32, device="cuda"))
        lateral_mm, angle_step = (rates[0].cpu().numpy()*[4., 2.]).tolist()
        learned_step = angle_step
        flow = None
        original_gain_probability = prob
        stop_gain = self.smoothed_gain
        if self.paired_level is not None:
            from pour_paired_gain import view_features
            rear = level_image(observation["opposite_detail_encoded"], self.center, self.opposite_cal)
            front_features = view_features(self.level, self.initial_level, torch.as_tensor(current.copy(), device="cuda")[None])
            rear_features = view_features(self.level, self.initial_opposite, torch.as_tensor(rear.copy(), device="cuda")[None])
            paired = self.paired_level(front_features,rear_features)[0]
            self.paired_gain = .7*self.paired_gain + .3*float(paired[0])*6.
            stop_gain, prob = self.paired_gain, float(paired[1].sigmoid())
        color_gain = None
        if repair and "cup_color_weights" in repair:
            from pour_cup_gain_readout import CupGainReadout
            if not hasattr(self, "cup_color"):
                self.cup_color = CupGainReadout(repair["cup_color_weights"])
            color_gain = self.cup_color.observe(current, rear, tilt)
            stop_gain = max(stop_gain, color_gain)
        self.votes = self.votes+1 if stop_gain >= 3.5 and prob >= .65 and tilt >= 64. else 0
        if self.votes >= 4 and not self.braking:
            self.braking = True
            self.brake_reason = "visual_cup_gain"
            robot.stop_time, robot.reason = t, self.brake_reason
        if t-self.lift_time >= 17. and not self.braking:
            self.braking = True
            self.brake_reason = "skill_timeout"
        if self.braking:
            return_step = 2.4
            if repair and repair.get("flow_pacing"):
                # Ease the final rotation to avoid sloshing liquid out near upright.
                return_step = float(np.clip(.034*self.phase_angle+.15,.28,2.4))
                if repair.get("clear_return"):
                    return_step = min(return_step, .95 + 1.45*np.clip((self.phase_angle-50.)/40.,0.,1.))
            self.phase_angle = max(0., self.phase_angle-return_step)
        elif distance < .007 and self.rim_confidence >= .45:
            limit, lead = (155., 7.) if self.curved else (134., 4.)
            if repair and repair.get("flow_pacing"):
                self.recent_gain.append((t,stop_gain))
                if tilt >= 124.:
                    angle_step = min(angle_step,.28)
                    past,gain_then = self.recent_gain[0]
                    if stop_gain >= .8 and t-past >= .3:
                        # Modulate flow while the independent four-vote brake observes the cup.
                        flow = (stop_gain-gain_then)/(t-past)
                        angle_step = float(np.clip(.10*(1.6-flow),-.32,.12))
                    if color_gain is not None and color_gain < .75 and prob < .05:
                        # An occluded cup can look partly filled before any liquid
                        # arrives. Keep searching for flow until the cup changes.
                        angle_step = min(learned_step, .18)
            self.phase_angle = min(limit, max(0., tilt)+lead, self.phase_angle+angle_step)
        # Keep the dynamic bottle bottom above the rim throughout the rotation.
        rot = Rotation.from_euler("x", -self.phase_angle, degrees=True).as_matrix()
        target_up = rot[:, 2]
        rad = math.radians(self.phase_angle)
        radius = self.bottle["outer_body_diameter_m"]/2
        rim_height = self.cup["rim_z_m"]
        height = rim_height + max(.020, .012 + self.bottle["lip_height_m"]*math.cos(rad)
                                  + radius*math.sin(rad))
        xy = lip[:2] + delta*min(1., lateral_mm*.001/max(distance, 1e-8))
        z = lip[2]+np.clip(self.grasp_servo.table_z+height-lip[2], -.003, .003)
        if self.curved:
            # Advance a persistent setpoint under load. Recentring each step on
            # the sagging wrist can leave the bottle stalled at table height.
            if self.commanded_lip is None:
                self.commanded_lip = lip.copy()
            profile = np.asarray(self.bottle["profile"])
            drop = max((self.bottle["lip_height_m"]-profile[:,0])*math.cos(rad)
                       + (profile[:,1]+.0024)*abs(math.sin(rad)))
            desired_z = self.grasp_servo.table_z + rim_height + max(.022, drop+.016)
            if repair:
                desired_z -= bias*min(.012,max(0.,desired_z-self.grasp_servo.table_z-rim_height-.010))
                if repair.get("rim_clearance"):
                    if not hasattr(self,"bottle_shell"):
                        self.bottle_shell = bottle_shell_at_lip(profile)
                    close = receiving_clearance(self.bottle_shell,rad,target_xy-self.center,self.cup)
                    blend = np.clip((self.phase_angle-105.)/20.,0.,1.)
                    desired_z += blend*(self.grasp_servo.table_z+rim_height+close-desired_z)
                desired_z += .012*retreat
            previous = np.clip(self.commanded_lip, lip-.012, lip+.012)
            direction = target_xy-previous[:2]
            step = min(1., lateral_mm*.001/max(np.linalg.norm(direction), 1e-8))
            xy = previous[:2]+step*direction
            z = previous[2]+np.clip(desired_z-previous[2], -.003, .003)
            self.commanded_lip = np.r_[xy,z]
            if repair and repair.get("track_mouth") and self.phase_angle>110.:
                # Joint feedback shows the loaded hand tracks high at deep tilt.
                # Bound compensation below the shell clearance allowance.
                xy = xy+np.clip(.75*(xy-lip[:2]),-.004,.004)
                z += np.clip(.85*(z-lip[2]),-.006,.006)
        target_tcp = np.r_[xy, z]-offset*target_up
        wrist = rot@WRIST
        if repair and repair.get("wrist_roll_deg"):
            fraction = np.clip((self.phase_angle-80.)/40.,0.,1.)
            roll = repair["wrist_roll_deg"]*fraction*fraction*(3.-2.*fraction)
            wrist = rot@Rotation.from_euler("z",roll,degrees=True).as_matrix()@WRIST
        try:
            if self.rim_confidence < .45:
                raise ValueError("cup not localized")
            self.fk.q = np.clip(q, self.arm_limits[0]+1e-6, self.arm_limits[1]-1e-6)
            arm = np.radians(self.fk.solve_pose(target_tcp, wrist))
        except ValueError as error:
            self.brake_reason = "unreachable_or_unlocalized"
            self.finished = True
            self.failure = str(error)
        if self.braking and self.phase_angle <= .1 and abs(tilt) < 4.:
            if self.upright_since is None:
                self.upright_since = t
            self.finished |= t-self.upright_since >= .7
        command = np.clip(arm, q-.10, q+.10)
        mode = "brake" if self.braking else ("transport" if self.phase_angle < .1 else "tilt")
        robot.phase = mode
        self.steps += 1
        self.diagnostics.append(dict(t=t, mode=mode, stop_latched=self.brake_reason,
            rim_xy=self.center.tolist(), rim_confidence=self.rim_confidence, observed_lip_xyz=lip.tolist(),
            requested_lip_xyz=[float(xy[0]),float(xy[1]),float(z)],
            distance_m=distance, tilt_deg=tilt, commanded_tilt_deg=self.phase_angle,
            learned_lateral_mm=lateral_mm, learned_tilt_increment_deg=learned_step,
            paced_tilt_increment_deg=angle_step, estimated_flow_ml_s=flow,
            route=int(gate.argmax(1)) if self.saved["routed"] else None,
            gain_ml=stop_gain, paired_gain_ml=self.paired_gain, color_gain_ml=color_gain,
            motion_gain_ml=self.smoothed_gain, gain_probability=prob,
            motion_gain_probability=original_gain_probability, error=getattr(self,"failure",None)))
        return np.degrees(np.r_[command, np.full(4, np.pi/4)])

    def complete(self):
        return self.finished


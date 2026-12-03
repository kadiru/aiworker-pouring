"""Privileged feedback for additional decanter demonstrations only."""
import math
import numpy as np
from scipy.spatial.transform import Rotation


class FlowTeacher:
    def __init__(self,spec):
        if (spec["policy_family"],spec["study_split"])!=("shape_demo","demo"):
            raise ValueError("Feedback teacher requires a demonstration")
        self.angle=0.
        self.braking=False
        self.settled_since=None
        self.had_flow=False
        self.cut_level=.865

    def action(self,obs,robot,r,t):
        from robot_pour import WRIST
        q=obs["joint_pos"][:7];planner=robot.path_planner
        tcp,rot=planner.fk(q)
        bottle_rot=Rotation.from_quat(r["bottle_quat_xyzw"]).as_matrix()
        up=bottle_rot[:,2];actual=math.degrees(math.atan2(up[1],up[2]))
        height=robot.bottle_profile[-1][0]
        lip=np.array(r["bottle_pose_xyz"])+height*up
        offset=rot.T@(lip-tcp)
        cup=np.asarray(robot.cup_world)
        xy=cup[:2]+[0.,-.004]
        dist=np.linalg.norm(xy-lip[:2])
        liquid=r["bottle_ml"];level=r["cup_fill_fraction"];flow=r["source_outflow_ml_s"]
        self.had_flow |= liquid<robot.spec["initial_ml"]-.2
        if self.had_flow and (liquid<=.012 or (actual>98. and (level>=self.cut_level or (level>=self.cut_level-.03 and r["airborne_ml"]>.30)))):
            self.braking=True
        reason=None
        if self.braking:
            self.angle=max(65.,self.angle-2.6)
            if actual<80. and r["airborne_ml"]<.06:
                if self.settled_since is None:self.settled_since=t
                if t-self.settled_since>=.4:
                    if level>=.90:reason="cup_near_full"
                    elif liquid<=robot.spec["spacing"]**3*2e6:reason="bottle_empty"
                    else:
                        self.braking=False
                        self.settled_since=None
                        self.cut_level=.905
                        self.had_flow=False
            else:self.settled_since=None
        elif dist<.006:
            speed=23. if actual<100 else (7. if flow<1.0 else 1.0)
            if level>.78:speed=min(speed,4.)
            self.angle=min(173.,actual+2.5,self.angle+.05*speed)
        angle=math.radians(self.angle)
        desired=Rotation.from_euler("x",-self.angle,degrees=True).as_matrix()@WRIST
        drop=max((height-z)*math.cos(angle)+(rad+.0024)*abs(math.sin(angle)) for z,rad in robot.bottle_profile)
        z=cup[2]+robot.cup_profile[-1][0]+.010+max(.009,drop)
        shift=np.r_[xy-lip[:2],z-lip[2]]
        shift*=min(1.,.0026/max(1e-9,np.linalg.norm(shift)))
        target=lip+shift-desired@offset
        planner.q=np.clip(q,planner.limits[0]+1e-6,planner.limits[1]-1e-6)
        arm=np.radians(planner.solve_pose(target,desired))
        robot.command_angle=self.angle
        return np.degrees(np.r_[np.clip(arm,q-.09,q+.09),np.full(4,np.pi/4)]),reason

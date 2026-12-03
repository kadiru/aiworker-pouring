"""Privileged Isaac Sim demonstration generator. Only legal in the demo split."""
import hashlib
from pathlib import Path
import numpy as np
import torch

from pour_side_return import SideTerminal


class Mentor:
    def __init__(self,spec):
        declared=(spec.get("study_split"),spec.get("policy_family"))
        if declared not in (("demo","shape_demo"),("mechanical_control","shape_feasibility")):
            raise ValueError("The privileged mentor requires a demonstration or mechanical control")
        self.feasibility=declared[0]=="mechanical_control"
        self.feedback=None
        if spec.get("feedback_demonstration"):
            from pour_grip_teacher import FlowTeacher
            self.feedback=FlowTeacher(spec)
        self.cap_start=None
        self.return_error=None
        self.trigger=None
        path=Path(spec["checkpoint"])
        self.saved=torch.load(path,map_location="cpu",weights_only=False)
        self.checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        if spec.get('wide_grasp_study'):
            self.saved['bottle_geometry'] = spec['declared_bottle_geometry']
        self.steps=self.clamps=self.done_votes=0
        self.diagnostics=[];self.history=[];self.terminal=None
        self.saved["inputs"]="training-only known placements, physics contact, source and cup inventories"

    def act(self,obs,robot,t):
        q=obs["joint_pos"]
        self.history.append((t,q[:7].copy()))
        reading=robot.last_observation
        reason=None
        feedback_action=None
        if self.feedback and reading and robot.verified and t>=3.3 and self.terminal is None and not self.return_error:
            try:
                feedback_action,reason=self.feedback.action(obs,robot,reading,t)
            except ValueError as error:
                self.return_error=str(error)
        elif self.feedback is None and reading and robot.verified and robot.command_angle>60 and self.terminal is None:
            if reading["cup_fill_fraction"]>=.9:
                reason="cup_near_full"
            elif reading["bottle_ml"]<=robot.spec["spacing"]**3*1e6:
                reason="bottle_empty"
            elif self.feasibility and robot.command_angle>=164.99:
                if self.cap_start is None:self.cap_start=t
                if t-self.cap_start>=4. and reading["source_outflow_ml_s"]<.1:
                    reason="liquid_remains_at_tilt_limit"
        if reason is not None and self.trigger is None:
            self.trigger=dict(reason=reason,t=t,source_ml=reading["bottle_ml"],actual_tilt_deg=reading["bottle_tilt_deg"])
            robot.reason=reason;robot.stop_time=t
            try:
                self.terminal=SideTerminal(self.history,t,self.saved["primitive"],robot.path_planner,
                    robot.cup_world[:2],robot.cup_world[2],dict(self.saved["side_return"],wide_base_clearance=bool(robot.spec.get("wide_grasp_study"))),bottle_profile=robot.bottle_profile,grasp_height=robot.path_planner.grasp_height)
            except ValueError as error:
                if not self.feasibility and not robot.spec.get('wide_grasp_study'):raise
                self.return_error=str(error)
                robot.reason="return_unreachable"
        if self.return_error:
            target=robot.command;mode="Return planning failed"
        elif self.terminal is None and feedback_action is not None:
            target=feedback_action;mode="Pour control: feedback"
        elif self.terminal is None:
            robot.drive(t)
            target=robot.command
            mode={"Approaching bottle":"Visual grasp: approach","Closing fingers":"Visual grasp: close",
                  "Lifting and checking grip":"Visual grasp: lift","Grasp check failed":"Visual grasp: verify",
                  "Pouring from gripper":"Pour control: coarse"}[robot.phase]
        else:
            radians,mode=self.terminal.act(t)
            target=np.degrees(radians)
        self.steps+=1
        self.done_votes=self.done_votes+1 if mode=="Holding completed pose" or self.return_error else 0
        robot.phase=mode
        self.diagnostics.append(dict(t=t,mode=mode,stop_latched=robot.reason if robot.stop_time is not None else None,
                                     trigger=self.trigger,return_planning_error=self.return_error))
        return target

    def complete(self):
        return self.done_votes>=10

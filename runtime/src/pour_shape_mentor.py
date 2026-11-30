"""Privileged Isaac Sim demonstration generator. Only legal in the demo split."""
import hashlib
from pathlib import Path
import numpy as np
import torch

from pour_side_return import SideTerminal


class Mentor:
    def __init__(self,spec):
        if spec.get("study_split")!="demo" or spec.get("policy_family")!="shape_demo":
            raise ValueError("The privileged mentor is restricted to training demonstrations")
        path=Path(spec["checkpoint"])
        self.saved=torch.load(path,map_location="cpu",weights_only=False)
        self.checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        self.steps=self.clamps=self.done_votes=0
        self.diagnostics=[];self.history=[];self.terminal=None
        self.saved["inputs"]="training-only known placements, physics contact, source and cup inventories"

    def act(self,obs,robot,t):
        q=obs["joint_pos"]
        self.history.append((t,q[:7].copy()))
        reading=robot.last_observation
        reason=None
        if reading and robot.verified and robot.command_angle>60 and self.terminal is None:
            if reading["cup_fill_fraction"]>=.9:
                reason="cup_near_full"
            elif reading["bottle_ml"]<=robot.spec["spacing"]**3*1e6:
                reason="bottle_empty"
        if reason is not None:
            robot.reason=reason;robot.stop_time=t
            self.terminal=SideTerminal(self.history,t,self.saved["primitive"],robot.path_planner,
                robot.cup_world[:2],robot.cup_world[2],self.saved["side_return"],bottle_profile=robot.bottle_profile)
        if self.terminal is None:
            robot.drive(t)
            target=robot.command
            mode={"Approaching bottle":"Visual grasp: approach","Closing fingers":"Visual grasp: close",
                  "Lifting and checking grip":"Visual grasp: lift","Grasp check failed":"Visual grasp: verify",
                  "Pouring from gripper":"Pour control: coarse"}[robot.phase]
        else:
            radians,mode=self.terminal.act(t)
            target=np.degrees(radians)
        self.steps+=1
        self.done_votes=self.done_votes+1 if mode=="Holding completed pose" else 0
        robot.phase=mode
        self.diagnostics.append(dict(t=t,mode=mode,stop_latched=robot.reason if robot.stop_time is not None else None))
        return target

    def complete(self):
        return self.done_votes>=10

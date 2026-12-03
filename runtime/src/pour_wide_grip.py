"""Learn task-space actions for wide-base bottles from RGB, joints and vessel dimensions."""
from collections import deque
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from pour_bottle_geometry import WALL
from pour_dagger_grasp import GraspServo, NeckMap, peak, task_image
from pour_guard_vision import plane_point
from pour_shape_policy import frame, MOUNT_INV, Policy, STAGES, STOPS, VIEWS
from pour_transport import calibration

HEIGHTS = np.array([48,78,88,94,100,106,112,118]) / 1000.
IMAGE_LAG = 3
HORIZON = 6
ACTION_SCALE = np.array([.035,.035,.035,.20,.20,.20,1.],dtype=np.float32)


def candidate_features(bottle):
    ring=np.array(bottle["profile"])
    lip=bottle["lip_height_m"]
    diameters=2*(WALL+np.interp(HEIGHTS[:,None]+np.array([-.020,-.010,0.,.010,.020]),
                                 ring[:,0],ring[:,1]))
    return np.asarray(np.column_stack((HEIGHTS/lip,(lip-HEIGHTS)*10,diameters*10)),dtype=np.float32)


class GraspRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))

    def forward(self,x):
        return self.net(x)

    def select(self,bottle):
        x=torch.as_tensor(candidate_features(bottle),device=next(self.parameters()).device)
        scores=self(x).sigmoid()
        combined=(scores[:,0]*scores[:,1]).detach().cpu().numpy()
        combined[HEIGHTS>bottle["lip_height_m"]-.017]=-1.
        return float(HEIGHTS[combined.argmax()])


def wrist_pose(wrist):
    parent=np.asarray(wrist) @ MOUNT_INV
    return parent[:3,3]-.202*parent[:3,2],parent[:3,:3]


def landmarks(encoded,task_matrix,focal,cup,bottle,table_z,neck,rim):
    x=torch.as_tensor(task_image(encoded),device="cuda")[None]
    cal=calibration(task_matrix,384,focal,cup,table_z)
    points=[]
    for network,height in ((neck,bottle["lip_height_m"]),(rim,cup["rim_z_m"])):
        uv,_=peak(network(x))
        points.append(plane_point(uv[0].detach().cpu().numpy(),table_z+height,cal))
    return points


def observation(images,wrist,matrix,focal,bottle,cup,q,vel,age,anchors):
    rgb,values=frame(images,wrist,matrix,focal,bottle,cup,q,vel,age)
    tcp,rot=wrist_pose(wrist)
    hand_to_lip=bottle["lip_height_m"]-bottle["grasp_height_m"]
    grasp=anchors[0]-[0.,0.,hand_to_lip]
    lip=tcp+rot[:,0]*hand_to_lip
    rings=np.asarray(bottle["profile"])
    diameter=2*(WALL+np.interp(np.linspace(.10,.90,5)*bottle["lip_height_m"],rings[:,0],rings[:,1]))
    return rgb,np.r_[values,10*diameter,bottle["grasp_height_m"]*10,
                     (grasp-tcp)*10,(anchors[1]-lip)*10].astype("f")


class WideGripActor:
    def __init__(self,path,cup,bottle):
        s=torch.load(path,map_location="cuda",weights_only=False)
        self.saved=s
        self.checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if cup not in s["study_cups"] or bottle not in s["study_bottles"]:
            raise ValueError("Unregistered bottle or cup")
        s.update(calibration={"cup_geometry":cup},bottle_geometry=bottle)
        rank=GraspRanker().cuda().eval()
        rank.load_state_dict(s["rank"])
        self.height=rank.select(bottle)
        self.bottle=dict(bottle,grasp_height_m=self.height)
        self.cup=cup
        self.grasper=GraspServo(s["landmark_grasp"],self.bottle)
        self.rim=NeckMap().cuda().eval()
        self.rim.load_state_dict(s["rim"])
        self.net=Policy(len(s["mean"]),s["routed"],action_dim=7).cuda().eval()
        self.net.load_state_dict(s["model"])
        self.start=None
        self.past=deque(maxlen=IMAGE_LAG+1)
        self.steps=self.clamps=self.stop_votes=self.done_votes=0
        self.done=False
        self.grasp_aborted=False
        self.reason=self.latched=None
        self.diagnostics=[]

    @torch.inference_mode()
    def act(self,obs,robot,t):
        from pour_stop_actor import Actor as Hardware
        if self.start is None:
            self.start=t
            Hardware.hardware(self,robot)
            self.focal=robot.spec["task_camera_focal_m"]
            self.anchors=landmarks(obs["task_encoded"],obs["task_world_T_camera"],self.focal,self.cup,self.bottle,
                                   self.grasper.table_z,self.grasper.net,self.rim)
        self.steps+=1
        q=obs["joint_pos"]
        rgb,x=observation({k:obs[k+"_encoded"] for k in VIEWS},obs["wrist_world_T_camera"],
                          obs["task_world_T_camera"],self.focal,self.bottle,self.cup,q,obs["joint_vel"],t-self.start,self.anchors)
        self.past.append(rgb)
        if self.saved["routed"] and not self.grasper.confirmed:
            try:
                action,diag=self.grasper.step(obs,robot,t,self)
            except ValueError as error:
                self.grasp_aborted=True
                action=np.degrees(q)
                diag=dict(t=t,mode="grasp_unreachable",stop_latched=None,visual_lift_confirmed=False,error=str(error))
            self.grasp_aborted |= t-self.start>=8. and not self.grasper.confirmed
            tcp,_=self.fk.fk(q[:7])
            robot.phase=diag["mode"]
            self.diagnostics.append(dict(diag,selected_grasp_m=self.height,hand_world_xyz=tcp.tolist()))
            return action
        one=lambda z:torch.as_tensor(z,device="cuda")[None]
        x=((one(x)-self.saved["mean"])/self.saved["std"]).clamp(-6.,6.)
        prediction,router,stop,_=self.net(one(rgb),one(self.past[0]),x)
        delta=prediction[0].cpu().numpy()*ACTION_SCALE
        tcp,rot=self.fk.fk(q[:7])
        xyz=tcp+np.clip(delta[:3]/HORIZON,-.006,.006)
        orientation=Rotation.from_rotvec(np.clip(delta[3:6]/HORIZON,-.045,.045)).as_matrix()@rot
        try:
            self.fk.q=np.clip(q[:7],self.arm_limits[0]+1e-6,self.arm_limits[1]-1e-6)
            arm=np.radians(self.fk.solve_pose(xyz,orientation))
        except ValueError:
            self.clamps+=1
            arm=q[:7].copy()
        grip=np.clip(delta[6],0.,np.pi/4)
        cmd=np.r_[np.clip(arm,q[:7]-.10,q[:7]+.10),np.full(4,grip)]
        mode=STAGES[router.argmax().item()]
        why=STOPS[stop.argmax().item()]
        self.stop_votes=self.stop_votes+1 if why==self.reason and why!="continue" else int(why!="continue")
        self.reason=why
        if self.latched is None and self.stop_votes>=3:
            self.latched=why
            robot.reason=why
            robot.stop_time=t
        self.done_votes=self.done_votes+1 if mode=="done" and self.latched else 0
        self.done=self.done_votes>=8
        robot.phase=mode
        self.diagnostics.append(dict(t=t,mode=mode,stop_latched=self.latched,selected_grasp_m=self.height,
                                     action_horizon_steps=HORIZON,hand_world_xyz=tcp.tolist(),visual_lift_confirmed=self.grasper.confirmed))
        return np.degrees(cmd)

    def complete(self):
        return self.done

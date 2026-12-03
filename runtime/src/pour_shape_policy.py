"""Full-task behavior cloning with either one action decoder or a learned router."""
from collections import deque
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

VIEWS = ("task","wrist","cup_detail")
STAGES = ("approach","grip_lift","pour","withdraw","place","release_retreat","done")
STOPS = ("continue","cup_near_full","bottle_empty")
SIZE = 40
LAG = 4


def stage_label(mode):
    if mode.startswith("Waiting") or mode.endswith("approach"):
        return 0
    if mode.startswith("Visual grasp"):
        return 1
    if mode.startswith("Pour control"):
        return 2
    return {"Returning upright":3,"Setting bottle down":4,"Releasing bottle":5,
            "Retreating":5,"Holding completed pose":6}[mode]


def unit(x):
    return x / np.linalg.norm(x)


def mount():
    eye = np.array([.16,-.07,-.025])
    z = unit(eye-[0.,.04,-.22])
    x = unit(np.cross([1.,0.,0.],z))
    mat = np.eye(4)
    mat[:3,:3] = np.stack((x,np.cross(z,x),z),axis=1)
    mat[:3,3] = eye
    return mat


MOUNT_INV = np.linalg.inv(mount())


def frame(images, wrist_matrix, task_matrix, focal, bottle, cup, q, velocity, age):
    """Measurements use the measured camera mount to project the assumed held lip."""
    parent = np.asarray(wrist_matrix) @ MOUNT_INV
    up = parent[:3,0]
    tcp = parent[:3,3] - .202*parent[:3,2]
    lip = tcp + (bottle["lip_height_m"]-bottle["grasp_height_m"])*up
    viewed = np.asarray(task_matrix)
    under_lip = lip-[0.,0.,.012]
    cam = viewed[:3,:3].T @ (under_lip-viewed[:3,3])
    uv = np.array([.5,.5]) + (focal/.020955)*cam[:2]*[1.,-1.]/max(.001,-cam[2])
    good = bool(cam[2]<0 and (.03<uv).all() and (uv<.97).all())
    panels = []
    for name in VIEWS:
        with Image.open(io.BytesIO(np.asarray(images[name],dtype=np.uint8).tobytes())) as im:
            # Decode at reduced JPEG resolution; full-resolution sources are archived.
            im.draft("RGB",(160,160))
            panels.append(np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BILINEAR)))
            if name=="task":
                u,v = uv*im.size
                r = max(3,round(im.width*.032))
                crop = im.crop((round(u)-r,round(v)-r,round(u)+r,round(v)+r)) if good else Image.new("RGB",(r*2,r*2))
                tip = np.asarray(crop.resize((SIZE,SIZE),Image.Resampling.BILINEAR))
    panels.append(tip)
    red = tip.astype(np.int16)
    red_frac = np.mean((red[:,:,0]-red[:,:,1]>20)&(red[:,:,0]-red[:,:,2]>15))
    contour=np.array(bottle["profile"])
    features=np.r_[q,np.clip(velocity,-5,5),np.clip(age/40,0,2),tcp,up,good,red_frac,
        bottle["lip_height_m"]*10,bottle["outer_body_diameter_m"]*10,
        np.max(-np.diff(contour[:,1])/np.diff(contour[:,0])),cup["rim_z_m"]*10,cup["rim_radius_m"]*10]
    return np.concatenate(panels,axis=2),features.astype("float32")


class Policy(nn.Module):
    def __init__(self, dim, routed, action_dim=11):
        super().__init__()
        self.routed = routed
        self.vision = nn.Sequential(nn.Conv2d(24,24,5,2,2),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,48,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(48*5*5,96),nn.SiLU())
        self.encode = nn.Sequential(nn.Linear(96+dim,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.monitors = nn.Linear(96,3)
        self.router = nn.Linear(99,len(STAGES))
        self.stop = nn.Linear(99,len(STOPS))
        # Approximately equal action-head budgets for the single and routed decoders.
        width = 16 if routed else 112
        self.decoders = nn.ModuleList(nn.Sequential(nn.Linear(99,width),nn.SiLU(),nn.Linear(width,action_dim))
            for _ in range(len(STAGES) if routed else 1))

    def forward(self, x, previous, features, stage=None):
        x=x.permute(0,3,1,2).float()/255.
        older=previous.permute(0,3,1,2).float()/255.
        visual=self.vision(torch.cat((x,x-older),dim=1))
        z=self.encode(torch.cat((visual,features),dim=1))
        monitors=self.monitors(z)
        context=torch.cat((z,monitors),dim=1)
        router=self.router(context)
        actions=torch.stack([decoder(context) for decoder in self.decoders],dim=1)
        if self.routed:
            index = router.argmax(1) if stage is None else stage
            action = actions[torch.arange(len(x), device=x.device),index]
        else:
            action=actions[:,0]
        return action,router,self.stop(context),monitors


class LiveActor:
    def __init__(self,path,cup,bottle):
        self.saved = torch.load(path,map_location="cuda",weights_only=False)
        self.checkpoint_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.net = Policy(len(self.saved["mean"]),self.saved["routed"]).cuda().eval()
        self.net.load_state_dict(self.saved["model"])
        if cup not in self.saved["study_cups"] or bottle not in self.saved["study_bottles"]:
            raise ValueError("Vessel calibration outside the registered evaluation")
        self.cup,self.bottle=cup,bottle
        self.saved.update(calibration={"cup_geometry":cup},bottle_geometry=bottle)
        self.start=None
        self.past=deque(maxlen=LAG+1)
        self.steps=self.clamps=self.done_votes=self.stop_votes=0
        self.last_reason=self.latched=None
        self.diagnostics=[]
        self.grasp_servo=None
        self.grasp_aborted=False
        self.development_grasp_done=False
        if "dagger_grasp" in self.saved:
            from pour_dagger_grasp import GraspServo
            self.grasp_servo=GraspServo(self.saved["dagger_grasp"],bottle)

    @torch.inference_mode()
    def act(self,observation,robot,t):
        from pour_stop_actor import Actor as Hardware
        if self.start is None:
            self.start=t
            Hardware.hardware(self,robot)
        q=observation["joint_pos"]
        image,numbers=frame({k:observation[k+"_encoded"] for k in VIEWS},observation["wrist_world_T_camera"],
            observation["task_world_T_camera"],robot.spec["task_camera_focal_m"],self.bottle,self.cup,
            q,observation["joint_vel"],t-self.start)
        self.past.append(image)
        if self.grasp_servo is not None and not self.grasp_servo.confirmed:
            command,diag=self.grasp_servo.step(observation,robot,t,self)
            self.steps+=1
            robot.phase=diag["mode"]
            self.diagnostics.append(diag)
            self.development_grasp_done=self.grasp_servo.confirmed and robot.spec["study_split"]=="grasp_development"
            self.grasp_aborted=not self.grasp_servo.confirmed and t-self.start>=8.
            return command
        tensor=lambda x:torch.as_tensor(x,device="cuda")[None]
        features=((tensor(numbers)-self.saved["mean"])/self.saved["std"]).clamp(-6,6)
        delta,mode,reason,est=self.net(tensor(image),tensor(self.past[0]),features)
        stage=STAGES[mode.argmax().item()]
        reason=STOPS[reason.argmax().item()]
        self.stop_votes=self.stop_votes+1 if reason==self.last_reason and reason!="continue" else int(reason!="continue")
        self.last_reason=reason
        if self.latched is None and self.stop_votes>=3:
            self.latched=reason
            robot.stop_time=t
            robot.reason=reason
        self.done_votes=self.done_votes+1 if stage=="done" and self.latched else 0
        delta=(delta[0]*self.saved["action_scale"]).cpu().numpy()
        cap=np.r_[[.12]*7,[.85]*4]
        target=np.clip(q+np.clip(delta,-cap,cap),np.r_[self.arm_limits[0],[0.]*4],np.r_[self.arm_limits[1],[np.pi/4]*4])
        self.clamps+=int(not np.allclose(q+delta,target))
        self.steps+=1
        robot.phase=stage
        self.diagnostics.append(dict(t=t,mode=stage,stop_latched=self.latched,
            cup_height_pred=float(est[0,0]),cup_rise_fraction_s=float(est[0,1])/5,
            source_outflow_pred_ml_s=float(est[0,2])*10,tip_red_fraction=float(numbers[30]),
            tip_projection_valid=bool(numbers[29])))
        return np.degrees(target)

    def complete(self):
        return self.done_votes>=8 or self.development_grasp_done

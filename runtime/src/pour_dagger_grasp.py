"""Vision-guided grasp prefix for the shape students. Runtime reads RGB and joints."""
import io
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 192
PIXEL_SCALE = 384 / SIZE


def task_image(encoded):
    with Image.open(io.BytesIO(encoded.tobytes())) as im:
        if im.size != (384,384):
            raise ValueError("Uncalibrated task camera resolution")
        return np.asarray(im.resize((SIZE,SIZE), Image.Resampling.BILINEAR)).copy()


class NeckMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,16,5,2,2),nn.GroupNorm(4,16),nn.SiLU())
        self.local=nn.Sequential(nn.Conv2d(16,24,3,2,1),nn.GroupNorm(4,24),nn.SiLU())
        self.context=nn.Sequential(nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU())
        self.output=nn.Sequential(nn.Conv2d(72,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,1,1))

    def forward(self,images):
        x=self.stem(images.float().permute(0,3,1,2)/255.)
        y=self.local(x);z=self.context(y)
        return self.output(torch.cat([x,F.interpolate(y,size=x.shape[-2:],mode="bilinear",align_corners=False),
            F.interpolate(z,size=x.shape[-2:],mode="bilinear",align_corners=False)],1))[:,0]


def peak(logits):
    h,w=logits.shape[-2:]
    i=logits.flatten(1).argmax(1)
    x=torch.arange(w,device=logits.device);y=torch.arange(h,device=logits.device)
    window=((x[None,:]-i[:,None]%w).abs()[:,None,:]<=3)&((y[None,:]-i[:,None]//w).abs()[:,:,None]<=3)
    p=logits.masked_fill(~window,-torch.inf).flatten(1).softmax(1).reshape(-1,h,w)
    # The heatmap training convention is a 4-native-pixel lattice.
    uv=torch.stack(((p*x).sum((1,2)),(p*y[:,None]).sum((1,2))),1)*4.
    confidence=(logits.flatten(1).softmax(1).reshape_as(logits)*window).sum((1,2))
    return uv,confidence


class GraspServo:
    def __init__(self,adapter,bottle):
        self.net=NeckMap().cuda().eval()
        self.net.load_state_dict(adapter["net"])
        self.lip=bottle["lip_height_m"]
        self.grasp_height=bottle["grasp_height_m"]
        self.table_z=adapter["table_z"]
        self.side_entry_m=0.
        self.stage="locate"
        self.initial=[]
        self.votes=0
        self.confirmed=False
        self.ended=False

    def step(self,obs,robot,t,actor):
        from pour_guard_vision import project,plane_point
        from pour_guard_actor import ease,held_gripper
        from pour_workspace_path import clearance_approach
        from pour_stop_sequence import path_at
        from robot_pour import WRIST
        q=obs["joint_pos"]
        if not hasattr(self,"home"):
            self.home=q[:7].copy()
            f=384*robot.spec["task_camera_focal_m"]/.020955
            self.cal={"K":[[f,0,192],[0,f,192],[0,0,1]],"T":obs["task_world_T_camera"]}
        uv,conf=peak(self.net(torch.as_tensor(task_image(obs["task_encoded"]),device="cuda")[None]))
        uv=uv[0].cpu().numpy();confidence=float(conf[0])
        arm=q[:7].copy();grip=0.
        if self.stage=="locate":
            verified_search = robot.spec.get("outline_lift_transport", {}).get("verified_search", False)
            if confidence >= (.50 if verified_search else .65):self.initial.append(uv)
            else:self.initial.clear()
            if len(self.initial)>=4:
                initial=np.array(self.initial[-4:])
                ready = np.max(np.linalg.norm(initial-initial.mean(0),axis=1))<2.
                if ready:
                    self.uv=np.median(initial,axis=0)
                    self.base=plane_point(self.uv,self.table_z+self.lip,self.cal)-[0.,0.,self.lip]
                    if robot.spec.get("outline_lift_transport"):
                        from pour_outline_lift import edge_cost, initial_pose, verified_pose
                        self.profile=actor.bottle["profile"]
                        locate = verified_pose if verified_search else initial_pose
                        base,self.initial_outline=locate(edge_cost(obs["task_encoded"]),
                                                        self.cal,self.profile,self.base)
                        if self.initial_outline>=.58:
                            self.base=base
                    if verified_search and self.initial_outline < .70:
                        self.initial.clear()
                        ready = False
                if ready:
                    current=actor.fk.fk(q[:7])[0]
                    self.correction=self.base+[0.,0.,self.grasp_height]-current
                    actor.fk.q=np.array([-.25,-.45,-.15,-1.4,0.,.25,0.])
                    self.grasp=np.radians(actor.fk.solve_pose(current+self.correction,WRIST))
                    self.lift=np.array([np.radians(actor.fk.solve_pose(self.base+[0,0,self.grasp_height+z],WRIST)) for z in np.linspace(0,.044,9)])
                    self.approach=clearance_approach(actor.fk,self.home,self.grasp,clearance_m=.07,level_transit=True,
                                                     side_entry_m=self.side_entry_m)
                    self.stage="approach";self.mark=t
        elif self.stage=="approach":
            arm=path_at(self.approach,ease((t-self.mark)/1.65))
            if t-self.mark>=1.65 and abs(q[:7]-self.grasp).max()<.045:
                self.stage="close";self.mark=t
        elif self.stage=="close":
            arm=self.grasp;grip=np.pi/4*ease((t-self.mark)/.45)
            if t-self.mark>=.7:
                if robot.spec.get("outline_lift_transport"):
                    self.closed_tcp=actor.fk.fk(q[:7])[0]
                self.stage="lift";self.mark=t
        elif self.stage in ("lift","verify"):
            lift_fraction=ease((t-self.mark)/1.1)
            arm=path_at(self.lift,lift_fraction);grip=np.pi/4
            if lift_fraction>=1.:
                self.stage="verify"
                tcp=actor.fk.fk(q[:7])[0]
                expected=project(tcp+[0.,0.,self.lip-self.grasp_height],self.cal)
                displacement=expected-self.uv
                follows=np.linalg.norm(uv-expected)<=9. and np.dot(uv-self.uv,displacement)>.65*np.dot(displacement,displacement)
                observed=np.linalg.norm(displacement)>8 and confidence>=.55 and follows
                if robot.spec.get("outline_lift_transport") and self.initial_outline>=.58:
                    from pour_outline_lift import edge_cost, lift_evidence
                    travel=tcp-self.closed_tcp
                    _,raised,stationary=lift_evidence(edge_cost(obs["task_encoded"]), self.cal,
                                                      self.profile,self.base,travel)
                    self.outline_scores=[raised,stationary]
                    observed |= travel[2]>.035 and raised>=.53 and raised-stationary>=.08
                valid=observed and held_gripper(q,.025) and tcp[2]-self.base[2]-self.grasp_height>.035
                self.votes=self.votes+1 if valid else 0
                if self.votes>=5:self.confirmed=True
        target=np.r_[arm,np.full(4,grip)]
        cap=np.r_[[.12]*7,[.85]*4]
        target=q+np.clip(target-q,-cap,cap)
        target[:7]=np.clip(target[:7],*actor.arm_limits)
        diag=dict(t=t,mode="grasp_"+self.stage,stop_latched=None,visual_lift_confirmed=self.confirmed,
            neck_uv=uv.tolist(),peak_confidence=confidence,lift_votes=self.votes,
            initial_correction_m=getattr(self,"correction",np.empty(0)).tolist())
        if hasattr(self,"initial_outline"):
            diag.update(initial_outline=self.initial_outline,lift_outline=getattr(self,"outline_scores",None))
        return np.degrees(target),diag

"""Optional read-only instrumentation for the native right wrist, in link coordinates."""
import numpy as np


class WristWrench:
    def __init__(self,stage):
        self.error=None
        try:
            import omni.physics.tensors as tensors
            from pxr import UsdPhysics
            roots=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
            self.sim=tensors.create_simulation_view("torch")
            self.art=None
            for path in roots:
                candidate=self.sim.create_articulation_view(path)
                if candidate and candidate.count==1 and "arm_r_link7" in candidate.shared_metatype.link_names:
                    self.art=candidate
                    self.index=candidate.shared_metatype.link_names.index("arm_r_link7")
                    break
            if self.art is None:
                raise ValueError("right wrist link not found")
        except Exception as e:
            self.error=str(e)

    def read(self):
        if self.error is None:
            try:
                values=self.art.get_link_incoming_joint_force()[0,self.index].detach().cpu().numpy()
                if values.shape!=(6,) or not np.isfinite(values).all():
                    raise ValueError("unusable wrist wrench sample")
                return values.astype("float32")
            except Exception as e:
                self.error=str(e)
        return np.full(6,np.nan,dtype="float32")

"""Headless Isaac Sim tilt bench for shaped bottles. Log independent liquid inventories."""
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/"shape-flow-v1"
sys.path.insert(0,str(STUDY/"src"))
os.environ["OMNICLIENT_HUB_MODE"]="disabled"
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,limit_cpu_threads=4,width=320,height=200,
                       extra_args=["--/renderer/multiGpu/enabled=false","--/plugins/carb.tasking.plugin/threadCount=4"]))
import carb
import numpy as np
import omni.usd
from pxr import Gf,Sdf,UsdGeom,UsdPhysics,UsdShade,PhysxSchema,Vt
from omni.physx.scripts import particleUtils,physicsUtils
from isaacsim.core.api import SimulationContext
from isaacsim.core.utils.stage import create_new_stage
from bottle_pour import START_X,_vessel,initial_points,vessel_mask
from pour_bottle_geometry import BOTTLE_PROFILES,declared_geometry,profile_for,SIDES

DT=.0025
CONTROL=.05
SPACING=.0018
ML=SPACING**3*1e6
TARGETS=(0.,80.,100.,115.,130.,145.,155.,165.,175.)


def setup(cases):
    for k,v in (("updateToUsd",True),("updateParticlesToUsd",True),("suppressReadback",False)):
        carb.settings.get_settings().set("/physics/"+k,v)
    create_new_stage()
    stage=omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage,"/World")
    sim=SimulationContext(physics_dt=DT,rendering_dt=CONTROL,stage_units_in_meters=1.,
                          physics_prim_path="/World/Physics",backend="numpy",device="cpu")
    scene=UsdPhysics.Scene.Get(stage,"/World/Physics")
    cfg=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    cfg.CreateEnableGPUDynamicsAttr(True);cfg.CreateBroadphaseTypeAttr("GPU")
    cfg.CreateEnableCCDAttr(True);cfg.CreateTimeStepsPerSecondAttr(round(1/DT))
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    wet=UsdShade.Material.Define(stage,"/World/WetContact");physics=UsdPhysics.MaterialAPI.Apply(wet.GetPrim())
    physics.CreateStaticFrictionAttr(.25);physics.CreateDynamicFrictionAttr(.25);physics.CreateRestitutionAttr(0.)
    glass=UsdShade.Material.Define(stage,"/World/Glass")
    floor=UsdGeom.Cube.Define(stage,"/World/Table");floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.,len(cases)*.5-.5,-.02))
    floor.AddScaleOp().Set(Gf.Vec3d(1.6,len(cases)+.4,.04))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    rigs=[];seeds=[]
    for i,(shape,bottle_ml,cup_ml) in enumerate(cases):
        folder=f"/World/Rig{i}";UsdGeom.Xform.Define(stage,folder)
        spec=dict(bottle=True,bottle_shape=shape,spacing=SPACING,initial_ml=bottle_ml)
        profile=profile_for(spec);geom=declared_geometry(spec)
        move,turn=_vessel(stage,folder+"/Bottle",profile,glass,True,bottle_geometry=geom)
        # Wide catch cup for the first material-characterization sweep.
        cup=((.004,.056),(.100,.058))
        loc,_=_vessel(stage,folder+"/Cup",cup,glass,False);loc.Set(Gf.Vec3d(0.,float(i),0.))
        mouth=np.array([0.,float(i),.32]);base=mouth-[0.,0.,profile[-1][0]]
        move.Set(Gf.Vec3d(*base))
        seed=initial_points(spec);seed[:,0]-=START_X;seed+=base
        assert not cup_ml
        start=sum(len(x) for x in seeds);seeds.append(seed)
        rigs.append(dict(shape=shape,profile=profile,cup=cup,move=move,turn=turn,mouth=mouth,
                         count=len(seed),start=start,rows=[]))
    points=np.vstack(seeds);contact=SPACING/(2*.99*.6)
    system=Sdf.Path("/World/Fluid")
    particleUtils.add_physx_particle_system(stage,system,contact_offset=contact,rest_offset=.99*contact,
        particle_contact_offset=contact,solid_rest_offset=contact*.99,fluid_rest_offset=SPACING/2,
        solver_position_iterations=32,simulation_owner="/World/Physics",max_neighborhood=96,
        enable_ccd=True,max_depenetration_velocity=1.,max_velocity=6.,
        global_self_collision_enabled=True,non_particle_collision_enabled=True)
    fluid=Sdf.Path("/World/FluidMaterial")
    particleUtils.add_pbd_particle_material(stage,fluid,viscosity=0.,cohesion=.01,surface_tension=0.,
        friction=0.,adhesion=0.,damping=0.,vorticity_confinement=0.)
    physicsUtils.add_physics_material_to_prim(stage,stage.GetPrimAtPath(system),fluid)
    prim=particleUtils.add_physx_particleset_pointinstancer(stage,Sdf.Path("/World/Particles"),
        Vt.Vec3fArray.FromNumpy(points),Vt.Vec3fArray.FromNumpy(np.zeros_like(points)),system,
        self_collision=True,fluid=True,particle_group=1,particle_mass=1000*SPACING**3,density=0.,num_prototypes=1)
    UsdGeom.Sphere.Get(stage,"/World/Particles/particlePrototype0").CreateRadiusAttr(SPACING/2)
    sim.reset()
    return sim,rigs,UsdGeom.PointInstancer(prim)


def orientation(rig,angle):
    rad=math.radians(angle);c,s=math.cos(rad),math.sin(rad)
    rotation=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    base=rig["mouth"]-rotation@[0.,0.,rig["profile"][-1][0]]
    rig["move"].Set(Gf.Vec3d(*base))
    rig["turn"].Set(Gf.Quatf(math.cos(rad/2),Gf.Vec3f(0.,math.sin(rad/2),0.)))
    return rotation,base


def main():
    cases=[(name,ml,0) for name in BOTTLE_PROFILES for ml in (28.,60.)]
    sim,rigs,inst=setup(cases)
    t=0.;old=0.
    for angle in TARGETS:
        ramp=math.ceil(abs(angle-old)/(20*DT))
        dwell=round(2./DT)
        for step in range(ramp+dwell):
            current=old+(angle-old)*min(1.,(step+1)/max(1,ramp))
            transforms=[orientation(rig,current) for rig in rigs]
            sim.step(render=False);t+=DT
        points=np.asarray(inst.GetPositionsAttr().Get());assert np.isfinite(points).all()
        for i,(rig,(R,base)) in enumerate(zip(rigs,transforms)):
            start=rig["start"];p=points[start:start+rig["count"]]
            in_bottle=vessel_mask((p-base)@R,rig["profile"])
            in_cup=vessel_mask(p-[0.,i,0.],rig["cup"])
            rig["rows"].append(dict(angle_deg=angle,time_s=round(t,3),bottle_particles=int(in_bottle.sum()),
                                   cup_particles=int(in_cup.sum()),other_particles=int((~(in_bottle|in_cup)).sum())))
            assert not (in_bottle & in_cup).any()
        print("held angle",angle,[r["rows"][-1]["bottle_particles"] for r in rigs],flush=True)
        old=angle
    results=[dict(shape=r["shape"],initial_particles=r["count"],holds=r["rows"]) for r in rigs]
    assert all(r["holds"][0]["bottle_particles"]==r["initial_particles"] for r in results)
    assert all(r["holds"][-1]["cup_particles"]>0 for r in results)
    print("SWEEP_RESULT "+json.dumps(dict(kind="Isaac Sim kinematic gravity-pour bench",particle_ml=ML,
          angle_convention="0 upright, 180 inverted",tilt_rate_deg_s=20.,
          hold_s=2.,mouth_world_height_m=.32,results=results)),flush=True)
    sim.stop()


if __name__=="__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush();sys.stderr.flush()
        os._exit(1)
    app.close()

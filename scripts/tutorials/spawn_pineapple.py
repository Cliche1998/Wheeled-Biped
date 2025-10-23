import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Spawn Pineapple")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sensors import ContactSensorCfg

PINEAPPLE_USD = "/home/bhaswanth_a/Wheeled-Biped/wb_rl/assets/pineapple0916/urdf/pineapple0916/pineapple0916.usd"
print("Nucleus asset root:", ISAAC_NUCLEUS_DIR)

PINEAPPLE_CONFIG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PINEAPPLE_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.25, 0.25, 0.2),
        joint_pos={
            "L_hip_joint":   0.0,   # hips about x
            "R_hip_joint":   0.0,
            "L_thigh_joint": 0.17,  # ~10°
            "R_thigh_joint": 0.17,
            "L_calf_joint": -0.17,  # ~-10°
            "R_calf_joint": -0.17,
            "L_wheel_joint": 0.0,
            "R_wheel_joint": 0.0,
        },
    ),
    actuators={
        "wheel_drives": ImplicitActuatorCfg(
            joint_names_expr=["L_wheel_joint", "R_wheel_joint"],
            effort_limit_sim=100.0, # was 3.69
            velocity_limit_sim=60.0,
            stiffness=40.0,
            damping=10.0 # 25.0
        ),
        "hip_drives": ImplicitActuatorCfg(
            joint_names_expr=["(L|R)_hip_joint"],
            effort_limit_sim=23.7,
            velocity_limit_sim=30.0,
            stiffness=40.0,
            damping=10.0
        ),
        "thigh_drives": ImplicitActuatorCfg(
            joint_names_expr=["(L|R)_thigh_joint"],
            effort_limit_sim=23.7,
            velocity_limit_sim=30.0,
            stiffness=40.0,
            damping=10.0
        ),
        "calf_drives": ImplicitActuatorCfg(
            joint_names_expr=["(L|R)_calf_joint"],
            effort_limit_sim=33.5,
            velocity_limit_sim=21.0,
            stiffness=40.0,
            damping=10.0
        ),
    }
)

class NewRobotsSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane", 
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.0,
                dynamic_friction=1.0,
                restitution=0.0
            )
        )
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    
    Pineapple = PINEAPPLE_CONFIG.replace(prim_path="{ENV_REGEX_NS}/Pineapple")
    # contact_forces = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Pineapple", history_length=1, track_air_time=True
    # )

    
def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0
        
    joint_names = list(scene["Pineapple"].data.joint_names)
    jidx = {name: i for i, name in enumerate(joint_names)}
    
    wheel_indices = [jidx["L_wheel_joint"], jidx["R_wheel_joint"]]
    leg_indices = [
        jidx["L_hip_joint"], jidx["L_thigh_joint"], jidx["L_calf_joint"],
        jidx["R_hip_joint"], jidx["R_thigh_joint"], jidx["R_calf_joint"],
    ]
    
    print("JOINTS: ", list(scene["Pineapple"].data.joint_names))
    print("wheel_indices: ", wheel_indices)
    
    print("wheel names:", [joint_names[i] for i in wheel_indices])
    print("vel limits:", scene["Pineapple"].data.joint_vel_limits[:, wheel_indices].detach().cpu().numpy())
    print("effort limits:", scene["Pineapple"].data.joint_effort_limits[:, wheel_indices].detach().cpu().numpy())
        
    while simulation_app.is_running():
        
        if count % 500 == 0:
            count = 0
            
            root_pineapple_state = scene["Pineapple"].data.default_root_state.clone()
            root_pineapple_state[:, :3] += scene.env_origins
            scene["Pineapple"].write_root_pose_to_sim(root_pineapple_state[:, :7])
            scene["Pineapple"].write_root_velocity_to_sim(root_pineapple_state[:, 7:])
            
            joint_pos, joint_vel = (
                scene["Pineapple"].data.default_joint_pos.clone(),
                scene["Pineapple"].data.default_joint_vel.clone()
            )
            scene["Pineapple"].write_joint_state_to_sim(joint_pos, joint_vel)
            
            scene.reset()
            print("[INFO]: Reset Pineapple")
            
        # Wheel velocity command
        if count % 100 < 75:
            vL, vR = 50.0, 50.0
        # else:
        #     vL, vR = 20.0, -20.0
            
        wheel_cmd = torch.zeros((scene.num_envs, len(wheel_indices)), device=scene.device, dtype=scene["Pineapple"].data.default_joint_pos.dtype)
        wheel_cmd[:, 0] = vL
        wheel_cmd[:, 1] = vR
        scene["Pineapple"].set_joint_velocity_target(wheel_cmd, joint_ids=wheel_indices)
        
        measured_vel = scene["Pineapple"].data.joint_vel[:, wheel_indices]
        target_vel = wheel_cmd
        # print("wheel target:", target_vel.detach().cpu().numpy(), "measured:", measured_vel.detach().cpu().numpy())
        
        if count % 20 == 0:
            art = scene["Pineapple"]; data = art.data
            names = list(data.body_names)
            
            print("[DEBUG] All body names:", names)
            
            try:
                left_wheel_idx = names.index("L_wheel")
                right_wheel_idx = names.index("R_wheel")

                all_contact_forces = data.net_contact_forces

                left_cf = torch.norm(all_contact_forces[:, left_wheel_idx, :], dim=-1).item()
                right_cf = torch.norm(all_contact_forces[:, right_wheel_idx, :], dim=-1).item()

                print(f"[DBG] Contact Force (N) --> Left: {left_cf:<8.4f} | Right: {right_cf:<8.4f}")

            except (ValueError, AttributeError):
                print("[DBG] Could not retrieve individual wheel contact forces.")
        
        # Leg position
        # q_target = scene["Pineapple"].data.default_joint_pos.clone()
        # amp, freq = 0.25, 0.5
        # offset = 0.0
        # q_wave = offset + amp * np.sin(2 * np.pi * freq * sim_time)
        
        # q_target[:, leg_indices] = q_wave
        # scene["Pineapple"].set_joint_position_target(q_target)
        
        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)
        
def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([3.5, 0.0, 3.2], [0.0, 0.0, 0.5])
    
    scene_cfg = NewRobotsSceneCfg(args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    
    sim.reset()
    print("[INFO]: Setup complete...")
    
    run_simulator(sim, scene)

if __name__ == "__main__":
    main()
    simulation_app.close()
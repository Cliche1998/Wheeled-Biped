import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Pineapple with Camera")
parser.add_argument("--num_envs", type=int, default=1, help="Number of robots to spawn")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import matplotlib.pyplot as plt
import numpy as np
import os
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sensors import ContactSensorCfg, CameraCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainImporterCfg

from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

PINEAPPLE_USD = "/home/bhaswanth_a/Wheeled-Biped/wb_rl/assets/pineapple0916/urdf/pineapple0916/pineapple_v3.usd"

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
        pos=(0.25, 0.25, 0.3),
        joint_pos={
            "L_hip_joint":   0.0,
            "R_hip_joint":   0.0,
            "L_thigh_joint": 0.17,
            "R_thigh_joint": 0.17,
            "L_calf_joint": -0.17,
            "R_calf_joint": -0.17,
            "L_wheel_joint": 0.0,
            "R_wheel_joint": 0.0,
        },
    ),
    actuators={
        "wheel_drives": ImplicitActuatorCfg(
            joint_names_expr=["L_wheel_joint", "R_wheel_joint"],
            effort_limit_sim=100.0,
            velocity_limit_sim=60.0,
            stiffness=0.0,
            damping=0.0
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

class SensorsSceneCfg(InteractiveSceneCfg):
    # ground = TerrainImporterCfg(
    #     prim_path="/World/ground",
    #     max_init_terrain_level=None,
    #     terrain_type="generator",
    #     terrain_generator=ROUGH_TERRAINS_CFG.replace(color_scheme="random"),
    #     visual_material=None,
    #     debug_vis=False,
    # )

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
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75)
        )
    )
    
    Pineapple = PINEAPPLE_CONFIG.replace(prim_path="{ENV_REGEX_NS}/Pineapple")
    
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Pineapple/pineapple0916/base_link/cam/camera_sensor",
        update_period=0.1,
        height=480,
        width=640,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.015), 
            rot=(0.5, -0.5, 0.5, -0.5), 
            convention="ros"
        )
    )
    
    # height_scanner = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Pineapple/pineapple0916/base_link/height_scanner_sensor",
    #     update_period=0.02,
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    #     ray_alignment="yaw",
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
    #     debug_vis=True,
    #     mesh_prim_paths=["/World/defaultGroundPlane"],
    # )
    
def save_images_grid(
    images: list[torch.Tensor],
    cmap: str | None = None,
    nrow: int = 1,
    subtitles: list[str] | None = None,
    title: str | None = None,
    filename: str | None = None
):
    """Save images in a grid with optional subtitles and title.

    Args:
        images: A list of images to be plotted. Shape of each image should be (H, W, C).
        cmap: Colormap to be used for plotting. Defaults to None, in which case the default colormap is used.
        nrows: Number of rows in the grid. Defaults to 1.
        subtitles: A list of subtitles for each image. Defaults to None, in which case no subtitles are shown.
        title: Title of the grid. Defaults to None, in which case no title is shown.
        filename: Path to save the figure. Defaults to None, in which case the figure is not saved.
    """
    # show images in a grid
    n_images = len(images)
    ncol = int(np.ceil(n_images / nrow))

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2, nrow * 2))
    axes = axes.flatten()

    # plot images
    for idx, (img, ax) in enumerate(zip(images, axes)):
        img = img.detach().cpu().numpy()
        ax.imshow(img, cmap=cmap)
        ax.axis("off")
        if subtitles:
            ax.set_title(subtitles[idx])
    # remove extra axes if any
    for ax in axes[n_images:]:
        fig.delaxes(ax)
    # set title
    if title:
        plt.suptitle(title)

    # adjust layout to fit the title
    plt.tight_layout()
    # save the figure
    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename)
    # close the figure
    plt.close() 

    
def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    count = 0
    
    joint_names = list(scene["Pineapple"].data.joint_names)
    jidx = {name: i for i, name in enumerate(joint_names)}
    
    wheel_indices = [jidx["L_wheel_joint"], jidx["R_wheel_joint"]]
    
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
            joint_pos += torch.rand_like(joint_pos) * 0.1
            scene["Pineapple"].write_joint_state_to_sim(joint_pos, joint_vel)
            
            scene.reset()
            print(("[INFO]: Resetting Pineapple ..."))
            
        if count % 100 < 50:
            torque_L, torque_R = 5.0, 5.0
        else:
            torque_L, torque_R = -5.0, -5.0
        
        torque_cmd = torch.zeros((scene.num_envs, len(wheel_indices)), device=scene.device)
        torque_cmd[:, 0] = torque_L
        torque_cmd[:, 1] = torque_R
        
        scene["Pineapple"].set_joint_effort_target(torque_cmd, joint_ids=wheel_indices)
        
        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        count += 1
        scene.update(sim_dt)
        
        print("-------------------------------")
        print(scene["camera"])
        print("Received shape of rgb   image: ", scene["camera"].data.output["rgb"].shape)
        print("Received shape of depth image: ", scene["camera"].data.output["distance_to_image_plane"].shape)
        print("-------------------------------")
        
def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.5])
    
    scene_cfg = SensorsSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
        
    sim.reset()
    print("[INFO]: Setup complete ...")

    run_simulator(sim, scene)
    
if __name__ == "__main__":
    main()
    simulation_app.close()
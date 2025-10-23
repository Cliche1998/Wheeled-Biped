from __future__ import annotations

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg
import isaaclab.sim as sim_utils
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from pineapple_isaaclab.assets.robots.pineapple import (
    PINEAPPLE_CFG,
    PINEAPPLE_CAMERA_CFG,
    PINEAPPLE_IMU_CFG
)
from pineapple_isaaclab.sensors.contact_sensor import ContactSensorCfg


class PineappleSceneCfg(InteractiveSceneCfg):
    """Scene configuration for Pineapple (terrain, light, robot, camera)."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.0, dynamic_friction=1.0, restitution=0.0
            )
        ),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    Pineapple = PINEAPPLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Pineapple")
    # Camera as separate scene-level asset (ensure prim_path matches USD prim)
    camera = PINEAPPLE_CAMERA_CFG
    imu = PINEAPPLE_IMU_CFG


def make_scene(sim, num_envs: int = 1, env_spacing: float = 2.0) -> InteractiveScene:
    scene_cfg = PineappleSceneCfg(num_envs=num_envs, env_spacing=env_spacing)
    scene = InteractiveScene(scene_cfg)
    scene.init(sim)
    return scene



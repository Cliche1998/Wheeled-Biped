"""
Configuration for the Pineapple robot.

Exports:
  - PINEAPPLE_USD: path to the pineapple USD (string)
  - PINEAPPLE_ACTUATOR_CFG: actuator configuration (ImplicitActuatorCfg)
  - PINEAPPLE_CFG: ArticulationCfg for Pineapple (ready to be inserted into scene classes)

Notes:
  - Adjust PINEAPPLE_USD to point to your repository asset or nucleus copy.
"""

from __future__ import annotations
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.sensors import ImuCfg
# ---------------------------
# USD path resolution
# ---------------------------
_REPO_ROOT = Path(__file__).resolve().parents[4]
_repo_usd = (
    _REPO_ROOT
    / "wb_rl"
    / "assets"
    / "pineapple0916"
    / "urdf"
    / "pineapple0916"
    / "pineapple_v3.usd"
)
if _repo_usd.exists():
    PINEAPPLE_USD = str(_repo_usd)
else:
    PINEAPPLE_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/Custom/Pineapple/pineapple_v3.usd"

# ---------------------------
# Actuator configuration
# ---------------------------
PINEAPPLE_WHEEL_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=["L_wheel_joint", "R_wheel_joint"],
    effort_limit_sim=100.0,
    velocity_limit_sim=60.0,
    stiffness=0.0,
    damping=0.0,
)
"""Wheel drive actuator config (implicit torque control)"""

PINEAPPLE_LEG_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=["(L|R)_(hip|thigh|calf)_joint", "(L|R)_(hip|thigh|calf)joint"],
    effort_limit_sim=35.0,
    velocity_limit_sim=30.0,
    stiffness=40.0,
    damping=10.0,
)
"""Generic leg actuators (hip / thigh / calf)"""

PINEAPPLE_ACTUATOR_CFG = {
    "wheel_drives": PINEAPPLE_WHEEL_ACTUATOR,
    "hip_drives": ImplicitActuatorCfg(
        joint_names_expr=["(L|R)_hip_joint"],
        effort_limit_sim=23.7,
        velocity_limit_sim=30.0,
        stiffness=40.0,
        damping=10.0,
    ),
    "thigh_drives": ImplicitActuatorCfg(
        joint_names_expr=["(L|R)_thigh_joint"],
        effort_limit_sim=23.7,
        velocity_limit_sim=30.0,
        stiffness=40.0,
        damping=10.0,
    ),
    "calf_drives": ImplicitActuatorCfg(
        joint_names_expr=["(L|R)_calf_joint"],
        effort_limit_sim=33.5,
        velocity_limit_sim=21.0,
        stiffness=40.0,
        damping=10.0,
    ),
}

# ---------------------------
# Articulation configuration
# ---------------------------
PINEAPPLE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PINEAPPLE_USD,
        # If you want contact sensors activated by default:
        # activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
        # collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.02, rest_offset=0.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.25, 0.25, 2.0),
        joint_pos={
            "L_hip_joint": 0.0,
            "R_hip_joint": 0.0,
            "L_thigh_joint": 0.17,
            "R_thigh_joint": 0.17,
            "L_calf_joint": -0.17,
            "R_calf_joint": -0.17,
            "L_wheel_joint": 0.0,
            "R_wheel_joint": 0.0,
        },
    ),
    actuators=PINEAPPLE_ACTUATOR_CFG,
    soft_joint_pos_limit_factor=0.95,
)
"""ArticulationCfg for the Pineapple robot."""


# ---------------------------
# Camera configuration
# ---------------------------
# NOTE:
# - The prim_path should match the camera prim inside your USD. If the USD has a
#   different naming/location for the camera, update prim_path accordingly.
# - We use {ENV_REGEX_NS} so that the camera is created under each environment
#   instance (matching how ArticulationCfg uses the environment regex).
PINEAPPLE_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Pineapple/pineapple0916/base_link/cam/camera_sensor",
    update_period=0.1,  # seconds between camera updates
    height=480,
    width=640,
    data_types=["rgb", "distance_to_image_plane"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 1.0e5),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.015),  # small offset from prim; adjust to match USD mount
        rot=(0.5, -0.5, 0.5, -0.5),  # quaternion; adjust as needed
        convention="ros",
    ),
)


PINEAPPLE_IMU_CFG = ImuCfg(
    prim_path="{ENV_REGEX_NS}/Pineapple/pineapple0916/base_link", # using base_link directly until imu is defined as its own link
    update_period=0.01,
    offset=ImuCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        convention="ros",
        data_types=["lin_acc", "ang_vel", "orient"],
        debug_vis=False
    ),
)
"""CameraCfg for a Pineapple-mounted camera. Update prim_path/offset to match your USD."""

# ---------------------------
# Exports
# ---------------------------
__all__ = [
    "PINEAPPLE_USD",
    "PINEAPPLE_WHEEL_ACTUATOR",
    "PINEAPPLE_LEG_ACTUATOR",
    "PINEAPPLE_ACTUATOR_CFG",
    "PINEAPPLE_CFG",
    "PINEAPPLE_CAMERA_CFG",
    "PINEAPPLE_IMU_CFG",
]

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils.math import (
    wrap_to_pi,
    euler_xyz_from_quat,
    yaw_quat,
    quat_rotate,
)
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster, CameraCfg, ContactSensor
from isaaclab.sensors.camera.utils import get_point_cloud_from_depth

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# -----------------------------------------------------------------------------
# Module: observations.py
# Consolidated vision, proprioceptive, contact, command, synthetic, and privileged
# observations used by policies and teachers.
# -----------------------------------------------------------------------------

##
# --------------------
# A. Exteroceptive ("Vision") Observations (camera and raycaster)
# --------------------
##


def feet_height_scan(
    env: "ManagerBasedEnv",
    sensor_cfg: SceneEntityCfg,
    offset: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Ray-caster based terrain height profile relative to average foot height.

    Returns: [num_envs, num_rays] — positive means ground is below feet (after offset).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_z = torch.mean(asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2], dim=1)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    return foot_z.unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset


def height_scan_from_depth(
    env: "ManagerBasedEnv",
    camera_cfg: SceneEntityCfg,
    offset: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_rows: list[int] = [-8, -4, 0, 4, 8],
) -> torch.Tensor:
    """Creates a synthetic 'height scan' from an RGB-D camera.

    - Converts depth image → world point cloud → samples horizontal rows.
    - Makes values relative to average foot z (subtracts foot_z and offset).
    """
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]

    depth_image = camera.data.distance_to_image_plane
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=depth_image, frame="world"
    )
    height_image_w = point_cloud_w[..., 2]

    image_center_h = height_image_w.shape[1] // 2
    sampled_rows = [image_center_h + i for i in scan_rows]
    height_scan = height_image_w[:, sampled_rows, :]  # [N, rows, W]
    height_scan = height_scan.reshape(env.num_envs, -1)

    foot_z = torch.mean(asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2], dim=1)
    return foot_z.unsqueeze(1) - height_scan - offset


def height_scan_raw_from_depth(
    env: "ManagerBasedEnv",
    camera_cfg: SceneEntityCfg,
    scan_rows: list[int] = [-10, -5, 0, 5, 10],
) -> torch.Tensor:
    """Raw absolute ground heights (Z in world frame) sampled from depth camera rows.

    Returns: [num_envs, num_scan_rows * width]
    """
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=camera.data.distance_to_image_plane, frame="world"
    )
    height_image_w = point_cloud_w[..., 2]
    image_center_h = height_image_w.shape[1] // 2
    sampled_rows_indices = [image_center_h + i for i in scan_rows]
    height_scan = height_image_w[:, sampled_rows_indices, :]
    return height_scan.reshape(env.num_envs, -1)


def height_scan_raw(
    env: "ManagerBasedEnv",
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """RayCaster-style raw height scan (returns world Z of ray hits)."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    return sensor.data.ray_hits_w[..., 2]


def lift_mask_by_height_scan(
    env: "ManagerBasedRLEnv",
    sensor_cfg_left: SceneEntityCfg,
    sensor_cfg_right: SceneEntityCfg,
) -> torch.Tensor:
    """Use raycast sensor masks to create left/right lift suggestions.

    Returns: [num_envs, 2] where each entry is 0/1 indicating presence of obstacle.
    """
    left_sensor = env.scene.sensors[sensor_cfg_left.name]
    right_sensor = env.scene.sensors[sensor_cfg_right.name]

    left_mask = left_sensor.data.mask
    right_mask = right_sensor.data.mask

    lift_mask = torch.stack([left_mask, right_mask], dim=1)
    return lift_mask


def lift_mask_from_depth(
    env: "ManagerBasedRLEnv",
    camera_cfg: SceneEntityCfg,
    gradient_threshold: float = 0.05,
) -> torch.Tensor:
    """Virtual tripwire: detect steep vertical gradients on left/right halves of depth.

    Returns: [num_envs, 2] floats (0.0 or 1.0).
    """
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=camera.data.distance_to_image_plane, frame="world"
    )
    height_image_w = point_cloud_w[..., 2]

    center_w = height_image_w.shape[2] // 2
    left_heights, right_heights = (
        height_image_w[..., :center_w],
        height_image_w[..., center_w:],
    )

    left_gradients = torch.diff(left_heights, dim=1).abs()
    right_gradients = torch.diff(right_heights, dim=1).abs()

    left_mask = (
        torch.max(left_gradients.view(env.num_envs, -1), dim=1)[0] > gradient_threshold
    )
    right_mask = (
        torch.max(right_gradients.view(env.num_envs, -1), dim=1)[0] > gradient_threshold
    )

    return torch.stack([left_mask, right_mask], dim=1).float()


def ground_height_from_depth(
    env: "ManagerBasedEnv", camera_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Estimate ground height directly under the robot using the center pixel of the depth camera.

    Returns: [num_envs, 1]
    """
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=camera.data.distance_to_image_plane, frame="world"
    )
    center_h = point_cloud_w.shape[1] // 2
    center_w = point_cloud_w.shape[2] // 2
    ground_height = point_cloud_w[:, center_h, center_w, 2]  # [num_envs]
    return ground_height.unsqueeze(-1)


##
# --------------------
# B. Proprioceptive (Internal State) Observations
# --------------------
##


# -- Body State --


def base_lin_vel_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Base linear velocity in the asset's root (body) frame: [vx, vy, vz]."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b


def base_lin_vel_x_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 0].unsqueeze(-1)


def base_lin_vel_y_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 1].unsqueeze(-1)


def base_lin_vel_z_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 2].unsqueeze(-1)


def base_ang_vel_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Angular velocity in base/body frame: [wx, wy, wz]."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_ang_vel_b


def base_pos_z_rel_link(
    env: "ManagerBasedEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    camera_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Height of base link relative to ground under robot (uses camera if provided)."""
    asset: Articulation = env.scene[asset_cfg.name]
    base_height = asset.data.root_link_pos_w[:, 2].unsqueeze(-1)
    if camera_cfg is not None:
        ground_height = ground_height_from_depth(env, camera_cfg)
        return base_height - ground_height
    return base_height


def base_euler_angle_link(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Root orientation as roll, pitch, yaw (mapped to [-pi, pi])."""
    asset = env.scene[asset_cfg.name]
    roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
    roll = (roll + math.pi) % (2 * math.pi) - math.pi
    pitch = (pitch + math.pi) % (2 * math.pi) - math.pi
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
    return torch.stack((roll, pitch, yaw), dim=-1)


# -- Joint State --


def joint_pos_rel_sin(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Sine of joint displacement from default positions for selected joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    current_value = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.sin(current_value)


def joint_pos_rel_cos(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    current_value = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.cos(current_value)


def joint_vel_rel(
    env: "ManagerBasedEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Joint velocities for specified joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def joint_acc(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Joint accelerations (L2 penalty use)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_acc[:, asset_cfg.joint_ids]


def joint_torques(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Torques applied by actuators at selected joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.applied_torque[:, asset_cfg.joint_ids]


# -- Action & Command History --


def last_action(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Last action commanded to the asset by the policy (proxy for target history)."""
    return env.action_manager.get_action(asset_cfg.name)


##
# --------------------
# C. Contact and Force Observations
# --------------------
##


def is_contact(
    env: "ManagerBasedRLEnv", threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Returns 1.0 if any specified body experienced a peak force > threshold over history.

    Shape: [num_envs, 1]
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    peak_force = torch.max(torch.norm(forces, dim=-1).view(env.num_envs, -1), dim=1)[0]
    return (peak_force > threshold).float().unsqueeze(-1)


def measure_contact_forces(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return flattened 3D contact force vectors for specified bodies.

    Flattened shape: [num_envs, 3 * num_bodies]
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    return contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids].flatten(1)


def measure_contact_forces_lr_concat(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Legacy: keep the older left/right concatenation version if code relies on it.

    Returns: torch.concat([left_contact_forces, right_contact_forces], dim=1)
    where each is [num_envs, 3] so result is [num_envs, 6].
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    left_contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids[0]]
    right_contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids[1]]
    return torch.concat([left_contact_forces, right_contact_forces], dim=1)


def measure_feet_air_time(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return air time for each specified foot (seconds)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    return air_time


##
# --------------------
# D. Command and Task-Related Observations
# --------------------
##


def generated_world_frame_pose_commands(
    env: "ManagerBasedRLEnv",
    command_name: str = "pose_command",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Convert a 2D body-frame pose command into a world-frame 3D pose (z = 0)."""
    asset: Articulation = env.scene[asset_cfg.name]

    root_pos = asset.data.root_pos_w  # (N, 3)
    root_quat = asset.data.root_quat_w  # (N, 4) (w, x, y, z)
    pos_command_b2 = env.command_manager.get_command(command_name)  # (N, 2)

    zeros_z = torch.zeros(pos_command_b2.shape[0], 1, device=pos_command_b2.device)
    pos_command_b = torch.cat((pos_command_b2, zeros_z), dim=1)  # (N, 3)
    yaw_q = yaw_quat(root_quat)  # (N, 4)
    world_offset = quat_rotate(yaw_q, pos_command_b)  # (N, 3)

    pos_command_w = root_pos + world_offset  # (N, 3)
    return pos_command_w


def current_reward(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Return the total reward from the previous timestep as an observation.

    Useful for recurrent policies to correlate actions with reward outcomes.
    """
    if not hasattr(env, "reward_manager") or env.reward_manager is None:
        return torch.zeros((env.num_envs, 1), device=getattr(env, "device", "cpu"))

    try:
        return env.reward_buf.unsqueeze(-1)
    except AttributeError:
        return torch.zeros((env.num_envs, 1), device=getattr(env, "device", "cpu"))


##
# --------------------
# E. Synthetic Control Signals / CPG
# --------------------
##


def cpg_phase_info(
    env: "ManagerBasedRLEnv",
    command_name: str,
    frequency: float = 1.0,
    phase_offset: float = 0.0,
) -> torch.Tensor:
    """Produce a small CPG-like feature vector: [sin, cos, vx, vy].

    - time is read from env.scene.time
    - command influences the returned vector via lin vel command appended
    """
    lin_vel_cmd = env.command_manager.get_command(command_name)[:, :2]
    time = env.scene.time
    cpg_sin = torch.sin(2 * math.pi * frequency * time + phase_offset)
    cpg_cos = torch.cos(2 * math.pi * frequency * time + phase_offset)
    return torch.cat(
        [cpg_sin.unsqueeze(-1), cpg_cos.unsqueeze(-1), lin_vel_cmd], dim=-1
    )


##
# --------------------
# F. Privileged (Teacher-only) Observations
# --------------------
##


def contact_normals(
    env: "ManagerBasedRLEnv", sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Approximate contact normals by normalizing net contact force vectors.

    Returns flattened normals for the specified bodies: [num_envs, 3 * num_bodies]
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    normals = net_forces / (torch.norm(net_forces, dim=-1).unsqueeze(-1) + 1e-6)
    return normals.flatten(1)


def friction_coefficients(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Attempt to read per-body friction coefficients from the asset.

    Note: this depends on Isaac Lab exposing material properties in `asset.data`.
    If not available, this function may need to be implemented differently.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # Placeholder: many Isaac Lab setups randomize friction at init. This assumes a per-body field.
    friction_coeffs = getattr(asset.data, "physics_material_static_friction", None)
    if friction_coeffs is None:
        # fall back to zeros to avoid exceptions
        return torch.zeros(
            env.num_envs, len(asset_cfg.body_ids), device=getattr(env, "device", "cpu")
        )
    return friction_coeffs[:, asset_cfg.body_ids]


def external_forces_and_torques(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Placeholder for externally-applied 6D wrench on robot base (privileged).

    If you have an event manager that logs applied pushes, replace this placeholder
    with that storage access. For now, returns zeros [num_envs, 6].
    """
    return torch.zeros(env.num_envs, 6, device=getattr(env, "device", "cpu"))


from __future__ import annotations

import torch
import math
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.utils.math import wrap_to_pi
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster, CameraCfg
from isaaclab.utils.math import euler_xyz_from_quat, yaw_quat, quat_rotate, yaw_quat
from isaaclab.sensors import ContactSensor
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors.camera.utils import get_point_cloud_from_depth

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


##
# --------------------
# Camera-Based "Vision" Observations
# --------------------
##


def feet_height_scan(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    offset: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Calculates the terrain height profile relative to the robot's average foot height.

    This observation provides a robot-centric view of the upcoming terrain. Instead of
    absolute world coordinates, it tells the policy "the ground 0.5m in front is 0.1m higher
    than where you are currently standing." This frame-invariant information is much easier for
    a policy to learn from and generalizes better across different locations in the world.

    The ideal offset is the expected height of the average foot's Center of Mass (COM) above the
    ground when the robot is standing in a neutral pose on a flat surface.

    Args:
        env: The simulation environment.
        sensor_cfg: Configuration for the height scan (ray-caster) sensor.
        offset: A value to subtract from the final heights for normalization.
        asset_cfg: Configuration for the robot asset, used to specify which bodies are feet.
                   The `body_names` in this config will be converted to `body_ids` automatically.
    """
    # Get the robot asset from the scene
    asset: RigidObject = env.scene[asset_cfg.name]
    # Calculate the average world Z-position (height) of all specified feet links.
    # This provides a stable reference height, even when some feet are in the air.
    foot_z = torch.mean(
        asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2], dim=1
    )  # [num_envs,]

    # Get the ray-caster sensor from the scene
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]

    # The core calculation:
    # `sensor.data.ray_hits_w[..., 2]`: Gets the world Z-positions of all ray hits, shape [num_envs, num_rays].
    # The subtraction broadcasts the average foot height across all ray hits, resulting in a
    # height profile relative to the feet. Shape: [num_envs, num_rays].
    return foot_z.unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset


def height_scan_from_depth(
    env: ManagerBasedEnv,
    camera_cfg: SceneEntityCfg,
    offset: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scan_rows: list[int] = [
        -8,
        -4,
        0,
        4,
        8,
    ],  # Sample 5 horizontal lines from the image
) -> torch.Tensor:
    """Creates a synthetic 'height scan' by processing a depth camera image.

    This function replicates the behavior of a Raycaster-based height scan using depth data.
    It converts the 2D depth image into a 3D point cloud in the world frame, then samples
    several horizontal rows of points to create a sparse scan that is easier for the policy
    to process than a full point cloud.

    Args:
        env: The simulation environment.
        camera_cfg: Configuration for the RGB-D camera sensor.
        offset: The expected height of the foot's COM from the ground, used for normalization.
        asset_cfg: Configuration for the robot asset, used to specify which bodies are feet.
        scan_rows: A list of row indices to sample from the center of the depth image.
    """
    # Get the camera sensor and robot asset
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]

    # Get the depth data from the camera
    depth_image = camera.data.distance_to_image_plane

    # Convert the 2D depth image into a 3D point cloud in the world frame.
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=depth_image, frame="world"
    )  # Shape: [num_envs, H, W, 3]

    height_image_w = point_cloud_w[..., 2]  # Shape: [num_envs, H, W]

    # Sample a few horizontal rows from the middle of the height image to create a sparse "scan".
    image_center_h = height_image_w.shape[1] // 2
    sampled_rows = [image_center_h + i for i in scan_rows]
    height_scan = height_image_w[
        :, sampled_rows, :
    ]  # Shape: [num_envs, num_scan_rows, W]

    height_scan = height_scan.reshape(env.num_envs, -1)

    # Make the height scan relative to the robot's feet.
    foot_z = torch.mean(asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2], dim=1)
    return foot_z.unsqueeze(1) - height_scan - offset


def height_scan_raw(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height scan from the given sensor w.r.t. the sensor's frame.

    The provided offset (Defaults to 0.5) is subtracted from the returned values.
    """
    # extract the used quantities (to enable type-hinting)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    # height scan: height = sensor_height - hit_point_z - offset
    return sensor.data.ray_hits_w[..., 2]


def height_scan_raw_from_depth(
    env: ManagerBasedEnv,
    camera_cfg: SceneEntityCfg,
    scan_rows: list[int] = [-10, -5, 0, 5, 10],
) -> torch.Tensor:
    """Creates a raw world-height scan by processing a depth camera image.

    This function is the camera-based equivalent of a Raycaster's `ray_hits_w` output.
    It provides a sparse scan of the absolute ground heights (Z-coordinate in the world frame)
    without making them relative to the robot.

    Args:
        env: The simulation environment.
        camera_cfg: Configuration for the RGB-D camera sensor.
        scan_rows: A list of row indices to sample from the depth image.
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


def lift_mask_by_height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg_left: SceneEntityCfg,
    sensor_cfg_right: SceneEntityCfg,
) -> torch.Tensor:
    """
    Generate a lift mask for the robot's legs based on row-wise height scan gradients from separate left and right sensors.

    Args:
        env (ManagerBasedRLEnv): Simulation environment.
        sensor_cfg_left (SceneEntityCfg): Configuration for the left raycast sensor.
        sensor_cfg_right (SceneEntityCfg): Configuration for the right raycast sensor.
        command_name (str): Command name to check movement intention.
        gradient_threshold (float): Threshold for row-wise height gradient to detect steps.

    Returns:
        torch.Tensor: Lift mask for left and right legs. Shape: [num_envs, 2].
    """
    # * Step 1: Extract ray hit positions (Z coordinates) from left and right sensors
    left_lift_mask_sensor = env.scene.sensors[sensor_cfg_left.name]
    right_lift_mask_sensor = env.scene.sensors[sensor_cfg_right.name]

    left_mask = left_lift_mask_sensor.data.mask
    right_mask = right_lift_mask_sensor.data.mask

    lift_mask = torch.stack([left_mask, right_mask], dim=1)

    # command_norm = torch.norm(env.command_manager.get_command(command_name)[:, :3], dim=1)  # Shape: [num_envs]
    # lift_mask *= (command_norm > 0.1).unsqueeze(-1).float()  # Apply movement condition

    return lift_mask


def lift_mask_from_depth(
    env: ManagerBasedRLEnv, camera_cfg: SceneEntityCfg, gradient_threshold: float = 0.05
) -> torch.Tensor:
    """Creates a "virtual tripwire" to suggest when a leg should be lifted.

    This function processes the depth image to provide a high-level hint to the policy.
    It analyzes the steepness of the terrain in the left and right halves of the camera's
    view. If it detects a sharp change in height (like a curb or step), it returns `1.0`
    for that side, suggesting that a high step is needed.

    Args:
        env: The simulation environment.
        camera_cfg: Configuration for the RGB-D camera sensor.
        gradient_threshold: The change in height between vertical pixels that triggers the mask.

    Returns:
        A tensor of shape [num_envs, 2] indicating if an obstacle is on the left/right.
    """
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=camera.data.distance_to_image_plane, frame="world"
    )
    height_image_w = point_cloud_w[..., 2]

    # Split the height map into left and right halves.
    center_w = height_image_w.shape[2] // 2
    left_heights, right_heights = (
        height_image_w[..., :center_w],
        height_image_w[..., center_w:],
    )

    # Calculate the vertical gradient for each half to find steep changes.
    left_gradients, right_gradients = (
        torch.diff(left_heights, dim=1).abs(),
        torch.diff(right_heights, dim=1).abs(),
    )

    # Check if the maximum gradient in each half exceeds the obstacle threshold.
    left_mask = (
        torch.max(left_gradients.view(env.num_envs, -1), dim=1)[0] > gradient_threshold
    )
    right_mask = (
        torch.max(right_gradients.view(env.num_envs, -1), dim=1)[0] > gradient_threshold
    )

    return torch.stack([left_mask, right_mask], dim=1).float()


##
# --------------------
# Proprioceptive (Internal State) Observations
# --------------------
##


def base_lin_vel_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """The robot base's linear velocity expressed in its own body frame.

    Returns a 3D vector [vx, vy, vz] where 'vx' is forward velocity, 'vy' is sideways
    (lateral) velocity, and 'vz' is vertical velocity, all from the robot's perspective.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b


def base_lin_vel_x_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Root linear velocity in the asset's root frame."""

    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 0].unsqueeze(-1)


def base_lin_vel_y_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Root linear velocity in the asset's root frame."""

    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 1].unsqueeze(-1)


def base_lin_vel_z_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Root linear velocity in the asset's root frame."""

    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_lin_vel_b[:, 2].unsqueeze(-1)


def base_ang_vel_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """The robot base's angular velocity expressed in its own body frame.

    Returns a 3D vector [wx, wy, wz] representing roll rate, pitch rate, and yaw rate.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.root_link_ang_vel_b


def ground_height_from_depth(
    env: ManagerBasedEnv, camera_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Estimates the ground height directly under the robot using the camera's depth data."""
    camera: CameraCfg = env.scene.sensors[camera_cfg.name]

    # Convert depth to a world-frame point cloud.
    point_cloud_w = get_point_cloud_from_depth(
        camera=camera, depth_image=camera.data.distance_to_image_plane, frame="world"
    )

    # A simple approximation for ground height is the point at the center of the camera's view.
    center_h = point_cloud_w.shape[1] // 2
    center_w = point_cloud_w.shape[2] // 2
    ground_height = point_cloud_w[:, center_h, center_w, 2]  # Shape: [num_envs]

    return ground_height.unsqueeze(-1)  # Shape: [num_envs, 1]


def base_pos_z_rel_link(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    camera_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """The height of the robot's base link relative to the ground directly beneath it."""
    asset: Articulation = env.scene[asset_cfg.name]
    base_height = asset.data.root_link_pos_w[:, 2].unsqueeze(-1)
    if camera_cfg is not None:
        ground_height = ground_height_from_depth(env, camera_cfg)
        return base_height - ground_height
    else:
        # If no sensor is provided, return the absolute world height
        return base_height


def joint_torques(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Returns the torque applied by the actuator at each specified joint."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.applied_torque[:, asset_cfg.joint_ids]


def joint_acc(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joint accelerations on the articulation using L2 squared kernel.

    NOTE: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their joint accelerations contribute to the term.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_acc[:, asset_cfg.joint_ids]


def base_euler_angle_link(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Asset root orientation in the environment frame as Euler angles (roll, pitch, yaw)."""

    asset = env.scene[asset_cfg.name]
    roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)

    # Map angles from [0, 2*pi] to [-pi, pi]
    roll = (roll + math.pi) % (2 * math.pi) - math.pi
    pitch = (pitch + math.pi) % (2 * math.pi) - math.pi
    yaw = (yaw + math.pi) % (2 * math.pi) - math.pi

    rpy = torch.stack((roll, pitch, yaw), dim=-1)
    return rpy


def joint_pos_rel_sin(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions as sine values.

    NOTE: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their positions returned.
    """

    asset: Articulation = env.scene[asset_cfg.name]
    current_value = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    current_value_sin = torch.sin(current_value)
    return current_value_sin


def joint_pos_rel_cos(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """The joint positions of the asset w.r.t. the default joint positions as cosine values.

    NOTE: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their positions returned.
    """

    asset: Articulation = env.scene[asset_cfg.name]
    current_value = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    current_value_cos = torch.cos(current_value)
    return current_value_cos


##
# --------------------
# Contact and Force Observations
# --------------------
##


def is_contact(
    env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Checks if specified bodies experienced an impact force above a threshold.

    It checks a short history of contact forces and finds the single highest force
    magnitude to see if it exceeds a threshold.

    Args:
        env: The simulation environment.
        threshold: The force magnitude (in Newtons) to consider as a significant contact.
        sensor_cfg: Configuration for the contact sensor and target bodies.

    Returns:
        A tensor of shape (num_envs, 1) with 1.0 for contact, 0.0 otherwise.
    """
    # Get the sensor and its force history data for the specified bodies.
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history[
        :, :, sensor_cfg.body_ids
    ]

    # Find the single peak force magnitude that occurred across the history and bodies.
    # The steps are:
    #   1. `torch.norm`: Get scalar force magnitude from 3D force vectors.
    #   2. `torch.max(dim=1)`: Find the peak force over the history window for each body.
    #   3. `torch.max(dim=1)`: Find the single highest force among all specified bodies.
    peak_force = torch.max(
        torch.max(torch.norm(net_contact_forces, dim=-1), dim=1)[0], dim=1
    )[0]

    # Compare the peak force to the threshold to get a boolean result.
    is_contact_bool = peak_force > threshold

    # Convert boolean to float (1.0/0.0) and reshape for concatenation with other observations.
    return is_contact_bool.float().unsqueeze(-1)


def measure_contact_forces(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    left_contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids[0]]
    right_contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids[1]]

    return torch.concat([left_contact_forces, right_contact_forces], dim=1)


def measure_feet_air_time(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    # contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    return air_time


##
# --------------------
# Command and Task-Related Observations
# --------------------
##


def generated_world_frame_pose_commands(
    env: ManagerBasedRLEnv,
    command_name: str = "pose_command",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """The generated command from command term in the command manager with the given name."""
    asset: Articulation = env.scene[asset_cfg.name]

    root_pos = asset.data.root_pos_w  # (N, 3)
    root_quat = asset.data.root_quat_w  # (N, 4) in (w, x, y, z)

    pos_command_b2 = env.command_manager.get_command(command_name)  # (N, 2)

    zeros_z = torch.zeros(pos_command_b2.shape[0], 1, device=pos_command_b2.device)
    pos_command_b = torch.cat((pos_command_b2, zeros_z), dim=1)  # (N, 3)

    yaw_q = yaw_quat(root_quat)  # (N, 4)
    world_offset = quat_rotate(yaw_q, pos_command_b)  # (N, 3)

    pos_command_w = root_pos + world_offset  # (N, 3)

    return pos_command_w  # [:,:2]


def current_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Provides the total reward from the previous timestep as an observation.

    This can be useful for recurrent policies (like LSTMs) to help them form a credit
    assignment link between their past actions and the resulting rewards.
    """
    if not hasattr(env, "reward_manager") or env.reward_manager is None:
        return torch.zeros((env.num_envs, 1), device=env.device)

    try:
        # `reward_buf` holds the total reward from the last `env.step()` call
        return env.reward_buf.unsqueeze(-1)
    except AttributeError:
        return torch.zeros((env.num_envs, 1), device=env.device)

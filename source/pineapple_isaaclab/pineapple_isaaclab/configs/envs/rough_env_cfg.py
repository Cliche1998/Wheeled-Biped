from isaaclab.utils import configclass

# Import the base locomotion environment template from Isaac Lab
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

# Import your custom robot and camera configurations
from pineapple_isaaclab.assets.robots.pineapple.pineapple_cfg import PINEAPPLE_CFG, PINEAPPLE_CAMERA_CFG


@configclass
class PineappleLocomotionRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """
    Configuration for training the Pineapple robot to walk on rough terrain.
    This class assembles the robot asset with the locomotion task logic.
    """

    def __post_init__(self):
        """Post-initialization checks and modifications."""
        # Call the parent class's post_init
        super().__post_init__()

        self.scene.robot = PINEAPPLE_CFG

        # Add the camera to the scene configuration
        self.scene.camera = PINEAPPLE_CAMERA_CFG
        self.scene.camera.prim_path = "{ENV_REGEX_NS}/Robot/pineapple0916/base_link/cam/camera_sensor"

        #-- Action Modifications

        # The parent class assumes all joints are position-controlled.
        # This is a good starting point for your wheeled-legged robot.
        # We ensure the action config targets all leg and wheel joints.
        self.actions.joint_pos.joint_names = [".*"]

        #-- Reward Modifications

        # We can fine-tune reward weights based on the robot's specific dynamics.
        # Let's slightly increase the penalty for high torques, as the actuators are strong.
        self.rewards.dof_torques_l2.weight = -3.5e-5
        # Encourage a more dynamic gait by rewarding feet air time
        self.rewards.feet_air_time.weight = 0.25
        # Ensure the contact sensor for feet air time targets the correct bodies
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_calf_link"
        
        #-- Termination Modifications

        # Ensure the illegal contact sensor targets the correct bodies to detect falls.
        # We consider a fall to be when any part of the thigh or the base makes contact.
        self.terminations.base_contact.params["sensor_cfg"].body_names = [".*thigh_link", "base_link"]


@configclass
class PineappleLocomotionRoughEnvCfg_PLAY(PineappleLocomotionRoughEnvCfg):
    """
    Configuration for visualizing a trained policy with the Pineapple robot.
    This class inherits from the training config and disables randomizations.
    """
    def __post_init__(self):
        """Post-initialization checks and modifications for play mode."""
        super().__post_init__()

        # Set the scene to be smaller for easier visualization
        self.scene.num_envs = 64
        self.scene.env_spacing = 3.0
        # Reduce terrain complexity for play mode
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # Disable all randomizations and corruptions for deterministic evaluation
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.physics_material.params["static_friction_range"] = (1.0, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (1.0, 1.0)
        self.events.add_base_mass = None
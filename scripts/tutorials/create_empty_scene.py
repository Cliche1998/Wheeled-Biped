import argparse

from isaaclab.app import AppLauncher

# Create argparser
parser = argparse.ArgumentParser(description="Tutorial on creating an empty stage")
# append Applauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim import SimulationCfg, SimulationContext


def main():

    # Initialize simulation context
    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view(
        [2.5, 2.5, 2.5], [0.0, 0.0, 0.0]
    )  # First argument is the camera world coordinates. Second argument is the camera target / look-at point

    # Play the simulator
    sim.reset()

    print("[INFO]: Setup complete ...")

    # Simulate physics
    while simulation_app.is_running():
        # perform step
        sim.step()


if __name__ == "__main__":
    main()
    # close sim app
    simulation_app.close()

# Save this as import_robot.py
import argparse
import os

from omni.isaac.kit import SimulationApp

# Configuration for the simulation app
CONFIG = {"headless": True}
simulation_app = SimulationApp(CONFIG)

import omni.kit.commands
from pxr import Sdf
from omni.isaac.core.utils.nucleus import get_assets_root_path
from omni.importer.urdf import _urdf

def get_urdf_importer_config():
    """Gets the default URDF importer configuration."""
    urdf_importer = _urdf.acquire_urdf_importer_interface()
    config = urdf_importer.get_urdf_import_config()
    return config

def main():
    """Main function to import the robot."""
    
    # --- THIS IS THE IMPORTANT PART ---
    # Get the default import config
    import_config = get_urdf_importer_config()
    # Set fix_base to False to ensure a floating base
    import_config.fix_base = False
    import_config.make_default_prim = True
    import_config.convex_decomp = False
    # ----------------------------------

    # Define the file paths
    # IMPORTANT: Make sure this path is correct for your setup
    asset_root = "/home/bhaswanth_a/Wheeled-Biped/wb_rl/assets"
    urdf_path = os.path.join(asset_root, "pineapple0916/urdf/pineapple0916.urdf")
    dest_path = os.path.join(asset_root, "pineapple0916/urdf/pineapple0916/pineapple0916.usd")

    print(f"Importing URDF from: {urdf_path}")
    print(f"Saving USD to: {dest_path}")

    # Execute the import command
    result, prim_path = omni.kit.commands.execute(
        "URDFImport",
        urdf_path=urdf_path,
        dest_path=dest_path,
        import_config=import_config,
    )

    if result:
        print(f"Success! Robot imported to: {prim_path}")
    else:
        print("Error: URDF import failed.")

    simulation_app.close()

if __name__ == "__main__":
    main()
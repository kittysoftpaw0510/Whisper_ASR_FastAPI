import os
from pathlib import Path

import yaml


def load_config():
    # Get the directory where config.py is located
    current_dir = Path(__file__).parent
    # Go up two levels to reach project root (from app/utils to project root)
    project_root = current_dir.parent.parent
    config_path = project_root / "config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at {config_path}")

    with open(config_path, "r") as config_file:
        try:
            return yaml.safe_load(config_file)
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing config.yaml: {e}")


config = load_config()

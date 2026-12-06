import sys
from pathlib import Path


def ensure_scripts_path() -> None:
    scripts_directory = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_directory not in sys.path:
        sys.path.insert(0, scripts_directory)

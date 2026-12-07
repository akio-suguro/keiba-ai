import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AppModelImportTests(unittest.TestCase):
    def test_calibration_classes_load_without_scripts_on_initial_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact_path = Path(temporary_directory) / "models.joblib"
            create_artifact = """
import joblib
import sys
from pathlib import Path
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(sys.argv[1]) / "scripts"))
from model_calibration import (
    PopularityMarketProbabilityModel,
    SigmoidCalibratedModel,
    OddsMarketProbabilityModel,
    IsotonicProbabilityCalibrator,
    TemperatureScalingCalibrator,
)

joblib.dump(
    {
        "top3": SigmoidCalibratedModel(
            LogisticRegression(),
            LogisticRegression(),
        ),
        "market": PopularityMarketProbabilityModel(LogisticRegression()),
        "odds": OddsMarketProbabilityModel(),
        "isotonic": IsotonicProbabilityCalibrator(),
        "temperature": TemperatureScalingCalibrator(),
    },
    sys.argv[2],
)
"""
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    create_artifact,
                    str(PROJECT_ROOT),
                    str(artifact_path),
                ],
                cwd=temporary_directory,
                check=True,
                capture_output=True,
                text=True,
            )

            load_artifact = """
import joblib
import sys
from pathlib import Path

project_root = Path(sys.argv[1])
scripts_directory = (project_root / "scripts").resolve()
sys.path[:] = [
    entry for entry in sys.path
    if Path(entry or ".").resolve() != scripts_directory
]
assert all(
    Path(entry or ".").resolve() != scripts_directory
    for entry in sys.path
)

from app.model_import_path import ensure_scripts_path
ensure_scripts_path()
models = joblib.load(sys.argv[2])
assert type(models["top3"]).__module__ == "model_calibration"
assert type(models["market"]).__module__ == "model_calibration"
assert type(models["odds"]).__module__ == "model_calibration"
assert type(models["isotonic"]).__module__ == "model_calibration"
assert type(models["temperature"]).__module__ == "model_calibration"
"""
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    load_artifact,
                    str(PROJECT_ROOT),
                    str(artifact_path),
                ],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )


if __name__ == "__main__":
    unittest.main()

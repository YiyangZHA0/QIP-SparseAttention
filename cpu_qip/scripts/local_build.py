"""Keep native extensions inside this module's own Python virtual environment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
BUILD = VENV / "qip_build"


def check_venv():
    if (sys.prefix == sys.base_prefix or VENV.is_symlink()
            or Path(sys.prefix).resolve() != VENV or BUILD.is_symlink()):
        raise SystemExit("Run this script with cpu_qip/.venv/bin/python in a local virtual environment.")

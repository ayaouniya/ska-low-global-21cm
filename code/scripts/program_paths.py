"""Default paths used by the command-line programs."""

from __future__ import annotations

import os
from pathlib import Path


PROGRAM_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROGRAM_ROOT / "data"
WORK_ROOT = Path(
    os.environ.get("SKA21_WORK_ROOT", str(PROGRAM_ROOT / "work"))
).expanduser()
SUPPORT_DIR = PROGRAM_ROOT / "code" / "support"

COMPONENTS_NPZ = DATA_ROOT / "reduced" / "reduced_components_rho1p00.npz"
TEMPLATE_DIR = DATA_ROOT / "eor_templates"
GLOBALEMU_POPULATION = (
    DATA_ROOT / "globalemu_population" / "globalemu_population.npz"
)
THERMAL_MODEL = DATA_ROOT / "thermal_model" / "thermal_model_Trx040K.npz"
TELESCOPE_DIR = DATA_ROOT / "telescope"


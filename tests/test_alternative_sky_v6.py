from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from run_alternative_sky_mismatch_v6 import parse_alpha


def test_parse_alpha_adds_endpoints_and_sorts() -> None:
    values = parse_alpha("0.1,1e-3,0.1")
    np.testing.assert_allclose(values, [0.0, 1e-3, 0.1, 1.0])


from __future__ import annotations

import importlib
import sys
from pathlib import Path


PROGRAM_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROGRAM_ROOT / "code" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))


def test_physical_beam_programs_import() -> None:
    for module_name in (
        "run_physical_beam_mismatch_truth_v5",
        "finalize_physical_beam_truth_v5",
        "analyse_physical_beam_mismatch_v5",
        "validate_beam_nside_convergence_v5",
    ):
        importlib.import_module(module_name)


def test_legacy_project_root_is_absent() -> None:
    source_files = tuple((PROGRAM_ROOT / "code").rglob("*.py"))
    source_files += tuple((PROGRAM_ROOT / "tests").rglob("*.py"))
    offenders = [
        str(path.relative_to(PROGRAM_ROOT))
        for path in source_files
        if "PROJECT" + "_ROOT" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []

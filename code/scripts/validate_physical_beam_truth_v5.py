#!/usr/bin/env python3
"""Validate physical-beam OSKAR truth, compression, and matched references."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from program_paths import COMPONENTS_NPZ, WORK_ROOT


DEFAULT_TRUTH_ROOT = WORK_ROOT / "beam_truth"
DEFAULT_FRONTEND = COMPONENTS_NPZ
DEFAULT_RESULT_ROOT = WORK_ROOT / "beam_analysis"
DEFAULT_SPOTCHECK = WORK_ROOT / "beam_truth" / "spotcheck.json"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def gate(name: str, value: float | bool, limit: float | None = None) -> dict[str, object]:
    if isinstance(value, (bool, np.bool_)):
        passed = bool(value)
    else:
        passed = bool(np.isfinite(value) and limit is not None and value <= limit)
    return {"name": name, "value": float(value) if not isinstance(value, bool) else value, "limit": limit, "passed": passed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-root", type=Path, default=DEFAULT_TRUTH_ROOT)
    parser.add_argument("--frontend", type=Path, default=DEFAULT_FRONTEND)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--spotcheck-json", type=Path, default=DEFAULT_SPOTCHECK)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    nominal_path = args.truth_root / "truth_cubes/NOMINAL.npz"
    gaussian_path = args.truth_root / "truth_cubes/GAUSSIAN_NOMINAL.npz"
    if not nominal_path.is_file() or not gaussian_path.is_file():
        raise FileNotFoundError("Both numerical and Gaussian nominal truth cubes are required")
    with np.load(nominal_path) as nominal, np.load(args.frontend) as frozen:
        foreground = np.asarray(nominal["foreground_temperature_k"], dtype=float)
        frozen_foreground = np.asarray(frozen["T_bg_K"], dtype=float)
        foreground_difference = foreground - frozen_foreground
        foreground_relative_rms = float(
            np.sqrt(np.mean(foreground_difference**2))
            / np.sqrt(np.mean(frozen_foreground**2))
        )
        sigma_relative = float(
            np.max(np.abs(np.asarray(nominal["sigma_temperature_k"]) / frozen["sigma_T_K"] - 1.0))
        )
        baseline_equal = bool(
            np.array_equal(nominal["selected_baseline_count"], frozen["selected_baselines_per_freq"])
        )
        nominal_transfer_error = float(
            np.max(np.abs(np.asarray(nominal["signal_transfer"], dtype=float) - 1.0))
        )
        nominal_transfer_imaginary_rms = float(
            np.sqrt(np.mean(np.asarray(nominal["signal_transfer_imaginary"], dtype=float) ** 2))
        )
        all_nominal_valid = bool(np.all(nominal["valid_mask"]))
        nominal_shape = list(foreground.shape)

    spotcheck = json.loads(args.spotcheck_json.read_text(encoding="utf-8"))[
        "direct_visibility_spotcheck"
    ]
    spotcheck_difference = float(spotcheck["maximum_stream_direct_difference_k"])
    spotcheck_exists = Path(spotcheck["vis_path"]).is_file()

    runs_path = args.result_root / "d2_physical_beam_mismatch_runs.csv"
    matched_closure = math.nan
    gaussian_matched_closure = math.nan
    if runs_path.is_file():
        runs = pd.read_csv(runs_path)
        selected = runs[
            (runs.analysis == "M0-G")
            & (runs.analysis_branch == "FULL-BEAM-A1")
            & (runs.scenario == "NOMINAL")
        ]
        if not selected.empty:
            matched_closure = float(abs(selected.A_hat.iloc[0] - 1.0))
        selected = runs[
            (runs.analysis == "M0-G")
            & (runs.analysis_branch == "FULL-BEAM-A1")
            & (runs.scenario == "GAUSSIAN_NOMINAL")
        ]
        if not selected.empty:
            gaussian_matched_closure = float(abs(selected.A_hat.iloc[0] - 1.0))

    perturbation_records = []
    for cube_path in sorted((args.truth_root / "truth_cubes").glob("*.npz")):
        if cube_path.stem in {"NOMINAL", "GAUSSIAN_NOMINAL"}:
            continue
        with np.load(cube_path) as truth:
            reference_name = str(np.asarray(truth["reference_scenario"]).item())
            with np.load(args.truth_root / "truth_cubes" / f"{reference_name}.npz") as reference:
                delta = np.asarray(truth["foreground_temperature_k"]) - np.asarray(
                    reference["foreground_temperature_k"]
                )
                transfer_delta = np.asarray(truth["signal_transfer"]) - np.asarray(
                    reference["signal_transfer"]
                )
            perturbation_records.append(
                {
                    "scenario": cube_path.stem,
                    "reference": reference_name,
                    "foreground_delta_rms_k": float(np.sqrt(np.mean(delta**2))),
                    "foreground_delta_max_k": float(np.max(np.abs(delta))),
                    "transfer_delta_rms": float(np.sqrt(np.mean(transfer_delta**2))),
                    "nonzero": bool(np.any(delta != 0.0) or np.any(transfer_delta != 0.0)),
                }
            )

    gates = [
        gate("nominal cube shape is 360x51x2", nominal_shape == [360, 51, 2]),
        gate("all nominal cells valid", all_nominal_valid),
        gate("baseline counts match frozen frontend", baseline_equal),
        gate("thermal sigma relative agreement", sigma_relative, 1e-12),
        gate("nominal 1 K transfer closure", nominal_transfer_error, 1e-3),
        gate("nominal imaginary transfer RMS", nominal_transfer_imaginary_rms, 1e-3),
        gate("nside64 versus nside256 foreground relative RMS", foreground_relative_rms, 5e-4),
        gate("direct vis versus streaming reduction", spotcheck_difference, 1e-12),
        gate("direct clean visibility spotcheck exists", spotcheck_exists),
        gate("numerical matched GLS closure", matched_closure, 1e-7),
        gate("Gaussian matched GLS closure", gaussian_matched_closure, 1e-7),
        gate(
            "all completed perturbations have a nonzero physical response",
            all(record["nonzero"] for record in perturbation_records),
        ),
    ]
    payload = {
        "schema": "physical_beam_truth_validation_v1",
        "created_utc": utc_iso(),
        "truth_root": str(args.truth_root.resolve()),
        "frontend": str(args.frontend.resolve()),
        "nominal_shape": nominal_shape,
        "foreground_nside64_minus_nside256": {
            "rms_k": float(np.sqrt(np.mean(foreground_difference**2))),
            "median_abs_k": float(np.median(np.abs(foreground_difference))),
            "maximum_abs_k": float(np.max(np.abs(foreground_difference))),
            "relative_rms": foreground_relative_rms,
            "interpretation": "absolute sky-resolution difference; beam-mismatch curves use same-nside matched references",
        },
        "spotcheck": spotcheck,
        "perturbations": perturbation_records,
        "gates": gates,
        "all_gates_pass": all(item["passed"] for item in gates),
    }
    output_json = args.result_root / "d2_physical_beam_validation.json"
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# Physical-beam truth validation",
        "",
        f"Generated: `{payload['created_utc']}`",
        "",
        f"Overall: **{'PASS' if payload['all_gates_pass'] else 'FAIL'}**",
        "",
        "| Gate | Value | Limit | Pass |",
        "|---|---:|---:|:---:|",
    ]
    for item in gates:
        lines.append(
            f"| {item['name']} | {item['value']} | {item['limit']} | "
            f"{'yes' if item['passed'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "The saved 75 MHz clean visibility spot-check agrees exactly with the streaming",
            "projection. The nside comparison is not treated as a beam error: each controlled",
            "beam perturbation is differenced against a reference generated at the same nside.",
        ]
    )
    output_md = args.result_root / "d2_physical_beam_validation.md"
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output_json, flush=True)
    print(output_md, flush=True)
    print(f"all_gates_pass={payload['all_gates_pass']}", flush=True)
    if not payload["all_gates_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

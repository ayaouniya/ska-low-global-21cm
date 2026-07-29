#!/usr/bin/env python3
"""Compare physical-beam mismatch responses at two HEALPix resolutions."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from program_paths import PROGRAM_ROOT, TEMPLATE_DIR, WORK_ROOT


if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from robustness_gls_v4 import GroupedForegroundGLS  # noqa: E402
from run_physical_beam_mismatch_truth_v5 import (  # noqa: E402
    reference_scenario_label,
    scenario_catalogue,
)


DEFAULT_ROOT_64 = WORK_ROOT / "beam_convergence_nside64"
DEFAULT_ROOT_128 = WORK_ROOT / "beam_convergence_nside128"
DEFAULT_TEMPLATE = TEMPLATE_DIR / "globalemu_standard.npz"
DEFAULT_OUT_ROOT = WORK_ROOT / "beam_analysis"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_cube(root: Path, label: str) -> dict[str, np.ndarray]:
    path = root / "truth_cubes" / f"{label}.npz"
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return {key: np.asarray(data[key]).copy() for key in data.files}


def load_signal(path: Path, frequency_mhz: np.ndarray) -> np.ndarray:
    with np.load(path) as data:
        source_frequency = np.asarray(data["freq_mhz"], dtype=float)
        source_signal = np.asarray(data["signal_K"], dtype=float)
    return np.interp(frequency_mhz, source_frequency, source_signal)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def relative_rms_difference(low: np.ndarray, high: np.ndarray) -> float:
    denominator = rms(high)
    if denominator == 0.0:
        return 0.0 if np.array_equal(low, high) else math.inf
    return rms(low - high) / denominator


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_flat = np.ravel(left)
    right_flat = np.ravel(right)
    if np.std(left_flat) == 0.0 or np.std(right_flat) == 0.0:
        return math.nan
    return float(np.corrcoef(left_flat, right_flat)[0, 1])


def fit_bias(
    truth: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    signal_1d: np.ndarray,
) -> tuple[float, float]:
    foreground_reference = np.asarray(reference["foreground_temperature_k"], dtype=float)
    transfer_reference = np.asarray(reference["signal_transfer"], dtype=float)
    signal_reference = transfer_reference * signal_1d[None, :, None]
    signal_truth = np.asarray(truth["signal_transfer"], dtype=float) * signal_1d[None, :, None]
    valid = np.asarray(reference["valid_mask"], dtype=bool) & np.asarray(
        truth["valid_mask"], dtype=bool
    )
    projector = GroupedForegroundGLS(
        foreground_reference,
        signal_reference,
        np.asarray(reference["sigma_temperature_k"], dtype=float),
        valid,
        np.asarray(reference["frequencies_mhz"], dtype=float),
        model_order="M0",
        coefficient_granularity="G",
    )
    result = projector.fit(
        np.asarray(truth["foreground_temperature_k"], dtype=float) + signal_truth
    )
    return float(result.amplitude - 1.0), float(result.sigma_amplitude)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-64", type=Path, default=DEFAULT_ROOT_64)
    parser.add_argument("--root-128", type=Path, default=DEFAULT_ROOT_128)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--scenarios",
        default="TAPER_STATIC_Q1eM06,GAUSS_WIDTH_STATIC_M1eM06",
    )
    parser.add_argument("--foreground-relative-limit", type=float, default=0.05)
    parser.add_argument("--transfer-relative-limit", type=float, default=0.05)
    parser.add_argument("--transfer-absolute-limit", type=float, default=1e-7)
    parser.add_argument("--bias-difference-sigma-limit", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    catalogue = scenario_catalogue()
    labels = [value.strip() for value in args.scenarios.split(",") if value.strip()]
    rows: list[dict[str, object]] = []
    for label in labels:
        scenario = catalogue[label]
        reference_label = reference_scenario_label(scenario)
        low_truth = load_cube(args.root_64, label)
        low_reference = load_cube(args.root_64, reference_label)
        high_truth = load_cube(args.root_128, label)
        high_reference = load_cube(args.root_128, reference_label)
        low_frequency = np.asarray(low_truth["frequencies_mhz"], dtype=float)
        high_frequency = np.asarray(high_truth["frequencies_mhz"], dtype=float)
        if not np.array_equal(low_frequency, high_frequency):
            raise RuntimeError(f"Frequency grids differ for {label}")
        if np.asarray(low_truth["foreground_temperature_k"]).shape != np.asarray(
            high_truth["foreground_temperature_k"]
        ).shape:
            raise RuntimeError(f"Cube shapes differ for {label}")
        signal_1d = load_signal(args.template, low_frequency)
        foreground_delta_low = np.asarray(
            low_truth["foreground_temperature_k"], dtype=float
        ) - np.asarray(low_reference["foreground_temperature_k"], dtype=float)
        foreground_delta_high = np.asarray(
            high_truth["foreground_temperature_k"], dtype=float
        ) - np.asarray(high_reference["foreground_temperature_k"], dtype=float)
        transfer_delta_low = np.asarray(low_truth["signal_transfer"], dtype=float) - np.asarray(
            low_reference["signal_transfer"], dtype=float
        )
        transfer_delta_high = np.asarray(
            high_truth["signal_transfer"], dtype=float
        ) - np.asarray(high_reference["signal_transfer"], dtype=float)
        bias_low, sigma_low = fit_bias(low_truth, low_reference, signal_1d)
        bias_high, sigma_high = fit_bias(high_truth, high_reference, signal_1d)
        foreground_relative = relative_rms_difference(
            foreground_delta_low, foreground_delta_high
        )
        transfer_relative = relative_rms_difference(transfer_delta_low, transfer_delta_high)
        transfer_difference_rms = rms(transfer_delta_low - transfer_delta_high)
        transfer_allowed_rms = max(
            args.transfer_relative_limit * rms(transfer_delta_high),
            args.transfer_absolute_limit,
        )
        bias_difference_sigma = abs(bias_low - bias_high) / sigma_high
        rows.append(
            {
                "scenario": label,
                "scenario_family": scenario.family,
                "scenario_amplitude": scenario.amplitude,
                "scenario_amplitude_unit": scenario.amplitude_unit,
                "reference_scenario": reference_label,
                "nside_low": int(np.asarray(low_truth["nside"]).item()),
                "nside_high": int(np.asarray(high_truth["nside"]).item()),
                "num_times": int(np.asarray(low_truth["foreground_temperature_k"]).shape[0]),
                "foreground_delta_rms_low_k": rms(foreground_delta_low),
                "foreground_delta_rms_high_k": rms(foreground_delta_high),
                "foreground_delta_relative_rms_difference": foreground_relative,
                "foreground_delta_correlation": correlation(
                    foreground_delta_low, foreground_delta_high
                ),
                "transfer_delta_rms_low": rms(transfer_delta_low),
                "transfer_delta_rms_high": rms(transfer_delta_high),
                "transfer_delta_relative_rms_difference": transfer_relative,
                "transfer_delta_difference_rms": transfer_difference_rms,
                "transfer_delta_allowed_rms": transfer_allowed_rms,
                "transfer_delta_correlation": correlation(
                    transfer_delta_low, transfer_delta_high
                ),
                "M0G_bias_low": bias_low,
                "M0G_bias_high": bias_high,
                "M0G_sigma_A_low": sigma_low,
                "M0G_sigma_A_high": sigma_high,
                "M0G_bias_difference_over_sigma_high": bias_difference_sigma,
                "foreground_gate_pass": foreground_relative
                <= args.foreground_relative_limit,
                "transfer_gate_pass": transfer_difference_rms <= transfer_allowed_rms,
                "bias_gate_pass": bias_difference_sigma
                <= args.bias_difference_sigma_limit,
            }
        )
    frame = pd.DataFrame(rows)
    frame["all_gates_pass"] = frame[
        ["foreground_gate_pass", "transfer_gate_pass", "bias_gate_pass"]
    ].all(axis=1)
    csv_path = args.out_root / "d2_physical_beam_nside_convergence.csv"
    frame.to_csv(csv_path, index=False)
    payload = {
        "schema": "physical_beam_nside_convergence_v1",
        "created_utc": utc_iso(),
        "root_64": str(args.root_64.resolve()),
        "root_128": str(args.root_128.resolve()),
        "template": str(args.template.resolve()),
        "limits": {
            "foreground_delta_relative_rms_difference": args.foreground_relative_limit,
            "transfer_delta_relative_rms_difference": args.transfer_relative_limit,
            "transfer_delta_absolute_rms_floor": args.transfer_absolute_limit,
            "M0G_bias_difference_over_sigma_high": args.bias_difference_sigma_limit,
        },
        "all_gates_pass": bool(frame.all_gates_pass.all()),
        "csv": str(csv_path.resolve()),
    }
    json_path = args.out_root / "d2_physical_beam_nside_convergence.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# Physical-beam HEALPix convergence",
        "",
        f"Overall: **{'PASS' if payload['all_gates_pass'] else 'FAIL'}**",
        "",
        "The comparison uses same-resolution matched references, so it tests the",
        "beam-perturbation response rather than the absolute GSM pixelisation error.",
        "",
        "| Scenario | FG response rel. RMS | Transfer rel. RMS | GLS bias difference / sigma | Pass |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.scenario} | {row.foreground_delta_relative_rms_difference:.4g} | "
            f"{row.transfer_delta_relative_rms_difference:.4g} | "
            f"{row.M0G_bias_difference_over_sigma_high:.4g} | "
            f"{'yes' if row.all_gates_pass else 'no'} |"
        )
    md_path = args.out_root / "d2_physical_beam_nside_convergence.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path, flush=True)
    print(json_path, flush=True)
    print(md_path, flush=True)
    print(f"all_gates_pass={payload['all_gates_pass']}", flush=True)
    if not payload["all_gates_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

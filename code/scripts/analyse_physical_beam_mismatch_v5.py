#!/usr/bin/env python3
"""Analyse OSKAR physical-beam truth cubes with matched-reference GLS models."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from program_paths import PROGRAM_ROOT, TEMPLATE_DIR, WORK_ROOT

if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from robustness_gls_v4 import GroupedForegroundGLS  # noqa: E402
from run_physical_beam_mismatch_truth_v5 import (  # noqa: E402
    Scenario,
    reference_scenario_label,
    scenario_catalogue,
)


DEFAULT_TRUTH_ROOT = WORK_ROOT / "beam_truth"
DEFAULT_RESULT_ROOT = WORK_ROOT / "beam_analysis"
DEFAULT_TEMPLATE = TEMPLATE_DIR / "globalemu_standard.npz"
ANALYSES = (
    ("M0", "G"),
    ("M1", "G"),
    ("M0", "P"),
    ("M0", "L8-P"),
    ("M0", "T-P"),
)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_signal(path: Path, frequencies_mhz: np.ndarray) -> tuple[np.ndarray, str]:
    with np.load(path) as data:
        source_frequency = np.asarray(data["freq_mhz"], dtype=float)
        source_signal = np.asarray(data["signal_K"], dtype=float)
        name = str(np.asarray(data["template_name"]).item())
    if frequencies_mhz.min() < source_frequency.min() or frequencies_mhz.max() > source_frequency.max():
        raise RuntimeError("Signal template does not span the physical-beam frequency grid")
    return np.interp(frequencies_mhz, source_frequency, source_signal), name


def load_cube(path: Path) -> dict[str, np.ndarray | str | float]:
    with np.load(path) as data:
        return {key: np.asarray(data[key]).copy() for key in data.files}


def expected_coverage(bias_over_sigma: float, half_width_sigma: float) -> float:
    z = float(bias_over_sigma)
    k = float(half_width_sigma)
    return float(norm.cdf(k - z) - norm.cdf(-k - z))


def fit_row(
    projector: GroupedForegroundGLS,
    data_k: np.ndarray,
    scenario: Scenario,
    reference_label: str,
    branch: str,
    injected_amplitude: float,
    model_order: str,
    granularity: str,
    nside: int,
) -> dict[str, object]:
    result = projector.fit(data_k)
    bias = result.amplitude - injected_amplitude
    z = bias / result.sigma_amplitude
    return {
        "scenario": scenario.label,
        "scenario_family": scenario.family,
        "scenario_amplitude": scenario.amplitude,
        "scenario_amplitude_abs": abs(scenario.amplitude),
        "scenario_amplitude_unit": scenario.amplitude_unit,
        "reference_scenario": reference_label,
        "analysis_branch": branch,
        "model_order": model_order,
        "coefficient_granularity": granularity,
        "analysis": f"{model_order}-{granularity}",
        "A_inj": injected_amplitude,
        "A_hat": result.amplitude,
        "sigma_A": result.sigma_amplitude,
        "bias": bias,
        "bias_over_sigma": z,
        "abs_bias_over_sigma": abs(z),
        "chi2_deterministic": result.chi2,
        "chi2_red_deterministic": result.chi2_reduced,
        "chi2_red_expected_with_noise": 1.0 + result.chi2 / result.ndof,
        "residual_rms_K": result.residual_rms_k,
        "expected_coverage_68": expected_coverage(z, 1.0),
        "expected_coverage_95": expected_coverage(z, 1.959963984540054),
        "foreground_false_positive_sigma": abs(result.amplitude) / result.sigma_amplitude
        if injected_amplitude == 0
        else math.nan,
        "n_rows": projector.n_rows,
        "ndof": projector.ndof,
        "rank": projector.rank,
        "condition_number": projector.condition_number_proxy,
        "signal_foreground_correlation": projector.multiple_correlation,
        "nside": nside,
    }


def interpolate_threshold(values: pd.DataFrame, target: float) -> tuple[float, str]:
    grouped = (
        values.groupby("scenario_amplitude_abs", as_index=False)
        .abs_bias_over_sigma.max()
        .sort_values("scenario_amplitude_abs")
    )
    x = grouped.scenario_amplitude_abs.to_numpy(float)
    z = grouped.abs_bias_over_sigma.to_numpy(float)
    positive = x > 0
    x = x[positive]
    z = z[positive]
    if x.size == 0 or np.all(z <= 0):
        return math.nan, "unavailable"
    crossing = np.flatnonzero(z >= target)
    if crossing.size == 0:
        return float(target * x[-1] / z[-1]), "linear_extrapolation_above_grid"
    index = int(crossing[0])
    if index == 0:
        return float(target * x[0] / z[0]), "linear_extrapolation_below_grid"
    x0, x1 = x[index - 1], x[index]
    z0, z1 = z[index - 1], z[index]
    if x0 > 0 and z0 > 0 and z1 > z0:
        fraction = (math.log(target) - math.log(z0)) / (math.log(z1) - math.log(z0))
        return float(math.exp(math.log(x0) + fraction * (math.log(x1) - math.log(x0)))), "log_interpolation"
    return float(x1), "first_crossing"


def tolerance_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    non_reference = runs[~runs.scenario_family.isin(["NOMINAL", "GAUSSIAN_NOMINAL"])]
    for keys, values in non_reference.groupby(
        [
            "scenario_family",
            "scenario_amplitude_unit",
            "reference_scenario",
            "analysis_branch",
            "analysis",
        ]
    ):
        half, half_method = interpolate_threshold(values, 0.5)
        one, one_method = interpolate_threshold(values, 1.0)
        family, unit, reference, branch, analysis = keys
        if family in {"TAPER_STATIC", "TAPER_CHROMATIC"}:
            half_equivalent = 1e6 * (1.0 - math.exp(-half * (math.pi / 2.0) ** 2))
            one_equivalent = 1e6 * (1.0 - math.exp(-one * (math.pi / 2.0) ** 2))
            equivalent_description = "ppm voltage loss at the horizon"
        elif family in {"POINTING_STATIC", "POINTING_CHROMATIC", "XY_ORIENTATION"}:
            half_equivalent = half * 3600.0
            one_equivalent = one * 3600.0
            equivalent_description = "arcsec"
        elif family in {
            "GAUSSIAN_WIDTH_STATIC",
            "GAUSSIAN_WIDTH_CHROMATIC",
            "GAUSSIAN_XY_WIDTH",
        }:
            half_equivalent = half * 90.0 * 3600.0
            one_equivalent = one * 90.0 * 3600.0
            equivalent_description = "arcsec change of the 90 deg FWHM"
        else:
            half_equivalent = math.nan
            one_equivalent = math.nan
            equivalent_description = "not applicable"
        rows.append(
            {
                "scenario_family": family,
                "parameter_unit": unit,
                "reference_scenario": reference,
                "analysis_branch": branch,
                "analysis": analysis,
                "threshold_0p5sigma": half,
                "threshold_1sigma": one,
                "method_0p5sigma": half_method,
                "method_1sigma": one_method,
                "threshold_0p5sigma_equivalent": half_equivalent,
                "threshold_1sigma_equivalent": one_equivalent,
                "equivalent_description": equivalent_description,
                "scope": "direct OSKAR full-sky physical beam perturbation at nside64",
            }
        )
    return pd.DataFrame(rows)


def make_figure(runs: pd.DataFrame, path: Path) -> None:
    exact = runs[
        (runs.analysis_branch == "FULL-BEAM-A1")
        & (runs.analysis.isin(["M0-G", "M0-P", "M0-L8-P"]))
        & (~runs.scenario_family.isin(["NOMINAL", "GAUSSIAN_NOMINAL"]))
    ]
    panels = (
        (
            "Numerical-beam taper",
            ["TAPER_STATIC", "TAPER_CHROMATIC"],
            r"Voltage-taper coefficient $q$ (rad$^{-2}$)",
        ),
        (
            "Auxiliary Gaussian pointing",
            ["POINTING_STATIC", "POINTING_CHROMATIC"],
            "Pointing-offset amplitude (deg)",
        ),
        (
            "Auxiliary Gaussian common width",
            ["GAUSSIAN_WIDTH_STATIC", "GAUSSIAN_WIDTH_CHROMATIC"],
            "Fractional FWHM error",
        ),
        (
            "Auxiliary Gaussian X/Y width",
            ["GAUSSIAN_XY_WIDTH"],
            "Opposite fractional X/Y FWHM error",
        ),
        (
            "Numerical-beam X/Y orientation",
            ["XY_ORIENTATION"],
            "Configured orientation RMS (deg)",
        ),
    )
    colors = {"M0-G": "#2878b5", "M0-P": "#c23b22", "M0-L8-P": "#3b8c6e"}
    markers = {
        "TAPER_STATIC": "o",
        "TAPER_CHROMATIC": "s",
        "POINTING_STATIC": "o",
        "POINTING_CHROMATIC": "s",
        "GAUSSIAN_WIDTH_STATIC": "o",
        "GAUSSIAN_WIDTH_CHROMATIC": "s",
        "GAUSSIAN_XY_WIDTH": "o",
        "XY_ORIENTATION": "s",
    }
    fig = plt.figure(figsize=(11.5, 11.5), dpi=180)
    grid = fig.add_gridspec(3, 2)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[2, :]),
    ]
    for axis, (title, families, xlabel) in zip(axes, panels):
        values = exact[exact.scenario_family.isin(families)]
        for (family, analysis), subset in values.groupby(["scenario_family", "analysis"]):
            subset = subset.sort_values("scenario_amplitude_abs")
            axis.plot(
                subset.scenario_amplitude_abs,
                subset.abs_bias_over_sigma,
                color=colors[analysis],
                marker=markers[family],
                linestyle="-" if family.endswith("STATIC") or family == "GAUSSIAN_XY_WIDTH" else "--",
                label=f"{family} {analysis}",
            )
        axis.axhline(0.5, color="#777777", linestyle=":", linewidth=1.0)
        axis.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
        if np.all(values.scenario_amplitude_abs.to_numpy(float) > 0):
            axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(r"$|\Delta A|/\sigma_A$")
        axis.grid(alpha=0.2, which="both")
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_report(runs: pd.DataFrame, tolerances: pd.DataFrame, path: Path) -> None:
    selected_tolerances = tolerances[
        (tolerances.analysis_branch == "FULL-BEAM-A1")
        & (
            (tolerances.analysis == "M0-G")
            | (
                tolerances.scenario_family.isin(
                    ["GAUSSIAN_WIDTH_STATIC", "GAUSSIAN_WIDTH_CHROMATIC"]
                )
                & (tolerances.analysis == "M1-G")
            )
            | (
                (tolerances.scenario_family == "GAUSSIAN_XY_WIDTH")
                & (tolerances.analysis == "M0-T-P")
            )
        )
    ]
    closures = runs[
        (runs.analysis == "M0-G")
        & (runs.analysis_branch == "FULL-BEAM-A1")
        & (runs.scenario.isin(["NOMINAL", "GAUSSIAN_NOMINAL"]))
    ]
    maximum_transfer_bias = float(
        runs[
            (runs.analysis == "M0-G")
            & (runs.analysis_branch == "SIGNAL-TRANSFER-ONLY-A1")
        ].abs_bias_over_sigma.max()
    )
    lines = [
        "# Direct OSKAR physical-beam mismatch experiment",
        "",
        f"Generated: `{utc_iso()}`",
        "",
        "## Scope",
        "",
        "Each foreground truth cube is generated by a direct OSKAR full-sky integral of",
        "the per-frequency GSM2016 maps. Clean visibility blocks are projected immediately",
        "onto the frozen numerical 1 K kernel for rho_max=1; no noisy visibility files are",
        "created. A separate uniform 1 K run measures the monopole transfer for every beam.",
        "The fits use 360 times, 50--100 MHz, XX/YY, and the frozen thermal covariance.",
        "",
        "The numerical-pattern family applies static/chromatic voltage tapers and frozen X/Y",
        "orientation draws to the available SKA numerical element pattern. Pointing and beam",
        "width tests use a separately matched 90-degree auxiliary Gaussian OSKAR station beam.",
        "Those Gaussian results are sensitivity diagnostics, not SKA embedded-element hardware",
        "specifications. Mutual coupling is not included.",
        "",
        "## Matched-reference closure",
        "",
        "| Reference | A_hat | sigma_A | bias/sigma |",
        "|---|---:|---:|---:|",
    ]
    for row in closures.itertuples():
        lines.append(
            f"| {row.scenario} | {row.A_hat:.9g} | {row.sigma_A:.6g} | "
            f"{row.bias_over_sigma:.3g} |"
        )
    lines.extend(
        [
            "",
            "## Controlled deterministic-bias thresholds",
            "",
            "Thresholds use the worst absolute bias among equal-amplitude signed scenarios.",
            "An extrapolated threshold is retained in the machine-readable table but should not",
            "be interpreted as a measured crossing.",
            "",
            "| Family | Analysis | 0.5 sigma | 1 sigma | Unit | Equivalent 0.5 / 1 sigma | Method |",
            "|---|---|---:|---:|---|---|---|",
        ]
    )
    for row in selected_tolerances.itertuples():
        lines.append(
            f"| {row.scenario_family} | {row.analysis} | {row.threshold_0p5sigma:.6g} | "
            f"{row.threshold_1sigma:.6g} | {row.parameter_unit} | "
            f"{row.threshold_0p5sigma_equivalent:.6g} / "
            f"{row.threshold_1sigma_equivalent:.6g} {row.equivalent_description} | "
            f"{row.method_0p5sigma}; {row.method_1sigma} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The `FG-MISMATCH-ONLY-A1` and `SIGNAL-TRANSFER-ONLY-A1` branches isolate the two",
            "ways a beam error affects recovery. Their comparison determines whether a bias is",
            "caused mainly by the beam-weighted foreground or by monopole transfer. Expected",
            "thermal-noise coverage is computed analytically from the deterministic bias, so the",
            "experiment does not require or save noisy `.vis` realisations.",
            "",
            f"Across the completed M0-G grid, the largest signal-transfer-only bias is "
            f"{maximum_transfer_bias:.4g} sigma. The much larger full-beam biases are therefore "
            "foreground-template mismatch, not a hidden Kelvin/Jy or monopole-normalisation error.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-root", type=Path, default=DEFAULT_TRUTH_ROOT)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--scenarios", default="ALL")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.result_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.result_root / "d2_physical_beam_mismatch_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    catalogue = scenario_catalogue()
    if args.scenarios.upper() == "ALL":
        scenarios = [scenario for scenario in catalogue.values() if (args.truth_root / "truth_cubes" / f"{scenario.label}.npz").is_file()]
    else:
        labels = [value.strip() for value in args.scenarios.split(",") if value.strip()]
        scenarios = [catalogue[label] for label in labels]
    if not scenarios:
        raise RuntimeError("No completed physical-beam truth cubes were found")
    references = sorted({reference_scenario_label(scenario) for scenario in scenarios})
    for reference in references:
        if reference not in {scenario.label for scenario in scenarios}:
            scenarios.insert(0, catalogue[reference])

    cubes = {
        scenario.label: load_cube(args.truth_root / "truth_cubes" / f"{scenario.label}.npz")
        for scenario in scenarios
    }
    first = cubes[scenarios[0].label]
    frequencies = np.asarray(first["frequencies_mhz"], dtype=float)
    signal_1d, template_name = load_signal(args.template, frequencies)
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        truth = cubes[scenario.label]
        reference_label = reference_scenario_label(scenario)
        reference = cubes[reference_label]
        foreground_truth = np.asarray(truth["foreground_temperature_k"], dtype=float)
        foreground_reference = np.asarray(reference["foreground_temperature_k"], dtype=float)
        transfer_truth = np.asarray(truth["signal_transfer"], dtype=float)
        transfer_reference = np.asarray(reference["signal_transfer"], dtype=float)
        sigma = np.asarray(reference["sigma_temperature_k"], dtype=float)
        valid = np.asarray(reference["valid_mask"], dtype=bool) & np.asarray(truth["valid_mask"], dtype=bool)
        signal_truth = transfer_truth * signal_1d[None, :, None]
        signal_reference = transfer_reference * signal_1d[None, :, None]
        branches = (
            ("FG-ONLY-A0", foreground_truth, 0.0),
            ("FULL-BEAM-A1", foreground_truth + signal_truth, 1.0),
            ("FG-MISMATCH-ONLY-A1", foreground_truth + signal_reference, 1.0),
            ("SIGNAL-TRANSFER-ONLY-A1", foreground_reference + signal_truth, 1.0),
        )
        for model_order, granularity in ANALYSES:
            projector = GroupedForegroundGLS(
                foreground_reference,
                signal_reference,
                sigma,
                valid,
                frequencies,
                model_order=model_order,
                coefficient_granularity=granularity,
            )
            for branch, data, injected in branches:
                rows.append(
                    fit_row(
                        projector,
                        data,
                        scenario,
                        reference_label,
                        branch,
                        injected,
                        model_order,
                        granularity,
                        int(np.asarray(truth["nside"]).item()),
                    )
                )
    runs = pd.DataFrame(rows)
    runs.to_csv(runs_path, index=False)
    tolerances = tolerance_table(runs)
    tolerance_path = args.result_root / "d2_physical_beam_tolerances.csv"
    tolerances.to_csv(tolerance_path, index=False)
    figure_path = args.result_root / "d2_physical_beam_mismatch.png"
    make_figure(runs, figure_path)
    report_path = args.result_root / "d2_physical_beam_method_and_results.md"
    make_report(runs, tolerances, report_path)
    manifest = {
        "schema": "physical_beam_mismatch_analysis_v1",
        "created_utc": utc_iso(),
        "truth_root": str(args.truth_root.resolve()),
        "result_root": str(args.result_root.resolve()),
        "template": str(args.template.resolve()),
        "template_name": template_name,
        "scenarios": [scenario.label for scenario in scenarios],
        "analyses": [f"{order}-{granularity}" for order, granularity in ANALYSES],
        "branches": [
            "FG-ONLY-A0",
            "FULL-BEAM-A1",
            "FG-MISMATCH-ONLY-A1",
            "SIGNAL-TRANSFER-ONLY-A1",
        ],
        "interpretation": {
            "NOMINAL_reference": "frozen numerical SKA element pattern",
            "GAUSSIAN_NOMINAL_reference": "auxiliary 90 deg Gaussian at 75 MHz",
            "compression": "all truth visibilities projected with the frozen numerical nominal kernel",
            "noise": "deterministic bias plus exact Gaussian expected coverage; no noisy visibilities saved",
        },
        "outputs": {
            "runs": str(runs_path.resolve()),
            "tolerances": str(tolerance_path.resolve()),
            "figure": str(figure_path.resolve()),
            "report": str(report_path.resolve()),
        },
    }
    manifest_path = args.result_root / "d2_physical_beam_mismatch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(runs_path, flush=True)
    print(tolerance_path, flush=True)
    print(figure_path, flush=True)
    print(report_path, flush=True)
    print(manifest_path, flush=True)


if __name__ == "__main__":
    main()

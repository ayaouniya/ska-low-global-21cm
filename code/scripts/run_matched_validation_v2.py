#!/usr/bin/env python3
"""Run exact and thermal-noise matched extraction for the formal v2 baseline."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matched_gls_v2 import MODEL_ORDERS, FitResult, MatchedGLSProjector, load_components
from monopole_temperature_v2 import weighted_frequency_mean
from reduce_monopole_temperature_v2 import DEFAULT_OUT_ROOT


SUMMARY_COLUMNS = [
    "run_type",
    "seed",
    "A_inj",
    "A_hat",
    "sigma_A",
    "bias",
    "bias_over_sigma",
    "chi2",
    "chi2_red",
    "residual_rms_K",
    "rho_max",
    "fg_model",
    "template_name",
    "rank",
    "ndof",
    "condition_number_scaled",
    "condition_number_raw",
]


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def result_row(
    result: FitResult,
    run_type: str,
    seed: int,
    injected_amplitude: float,
    rho_max: float,
    fg_model: str,
    template_name: str,
) -> dict[str, object]:
    bias = result.amplitude - injected_amplitude
    sigma_a = result.sigma_amplitude
    return {
        "run_type": run_type,
        "seed": int(seed),
        "A_inj": float(injected_amplitude),
        "A_hat": result.amplitude,
        "sigma_A": sigma_a,
        "bias": float(bias),
        "bias_over_sigma": float(bias / sigma_a),
        "chi2": result.chi2,
        "chi2_red": result.chi2_reduced,
        "residual_rms_K": result.residual_rms_k,
        "rho_max": rho_max,
        "fg_model": fg_model,
        "template_name": template_name,
        "rank": result.rank,
        "ndof": result.ndof,
        "condition_number_scaled": result.condition_number_scaled,
        "condition_number_raw": result.condition_number_raw,
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    run_types = sorted({str(row["run_type"]) for row in rows})
    for run_type in run_types:
        selected = [row for row in rows if row["run_type"] == run_type]
        amplitudes = np.asarray([row["A_hat"] for row in selected], dtype=float)
        sigmas = np.asarray([row["sigma_A"] for row in selected], dtype=float)
        pulls = np.asarray([row["bias_over_sigma"] for row in selected], dtype=float)
        chi2_red = np.asarray([row["chi2_red"] for row in selected], dtype=float)
        summaries.append(
            {
                "run_type": run_type,
                "n": int(len(selected)),
                "A_inj": float(selected[0]["A_inj"]),
                "mean_A_hat": float(np.mean(amplitudes)),
                "std_A_hat": float(np.std(amplitudes, ddof=1)) if amplitudes.size > 1 else 0.0,
                "mean_sigma_A": float(np.mean(sigmas)),
                "mean_bias": float(np.mean(amplitudes - float(selected[0]["A_inj"]))),
                "mean_pull": float(np.mean(pulls)),
                "std_pull": float(np.std(pulls, ddof=1)) if pulls.size > 1 else 0.0,
                "coverage_68": float(np.mean(np.abs(pulls) <= 1.0)),
                "coverage_95": float(np.mean(np.abs(pulls) <= 1.959963984540054)),
                "mean_chi2_red": float(np.mean(chi2_red)),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row[column] for column in columns} for row in rows)


def plot_amplitude_histogram(
    path: Path,
    amplitudes: np.ndarray,
    injected: float,
    sigma_a: float,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.6), dpi=170)
    bins = min(35, max(10, int(np.sqrt(amplitudes.size))))
    ax.hist(amplitudes, bins=bins, color="#2878b5", edgecolor="white", alpha=0.85)
    ax.axvline(injected, color="#c23b22", linewidth=1.8, label=f"Injected A={injected:g}")
    mean = float(np.mean(amplitudes))
    std = float(np.std(amplitudes, ddof=1)) if amplitudes.size > 1 else 0.0
    ax.axvline(mean, color="#222222", linestyle="--", linewidth=1.4, label=f"Mean={mean:.5f}")
    ax.text(
        0.98,
        0.96,
        f"N={amplitudes.size}\nmean={mean:.6f}\nstd={std:.6f}\nformal sigma={sigma_a:.6f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )
    ax.set_xlabel(r"Recovered $A_{21}$")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_correlation(path: Path, result: FitResult) -> None:
    fig, ax = plt.subplots(figsize=(5.3, 4.6), dpi=170)
    image = ax.imshow(result.correlation, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    labels = list(result.parameter_names)
    ax.set_xticks(np.arange(len(labels)), labels=labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(
                column,
                row,
                f"{result.correlation[row, column]:.3f}",
                ha="center",
                va="center",
                color="white" if abs(result.correlation[row, column]) > 0.55 else "black",
            )
    fig.colorbar(image, ax=ax, label="Correlation")
    ax.set_title("Matched GLS parameter correlation")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_recovery(
    path: Path,
    freqs: np.ndarray,
    signal: np.ndarray,
    data: np.ndarray,
    result: FitResult,
    sigma: np.ndarray,
    valid: np.ndarray,
) -> None:
    signal_cube = np.broadcast_to(signal[None, :, None], data.shape)
    fitted_foreground = result.model_k - result.amplitude * signal_cube
    cleaned = data - fitted_foreground
    cleaned_mean, cleaned_error = weighted_frequency_mean(cleaned, sigma, valid)
    residual_mean, residual_error = weighted_frequency_mean(result.residual_k, sigma, valid)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.5), dpi=170, sharex=True)
    axes[0].errorbar(
        freqs,
        1e3 * cleaned_mean,
        yerr=1e3 * cleaned_error,
        fmt="o",
        markersize=3.2,
        linewidth=0.8,
        color="#2878b5",
        label="Foreground-subtracted data",
    )
    axes[0].plot(freqs, 1e3 * signal, color="#c23b22", linewidth=1.6, label="Injected")
    axes[0].plot(
        freqs,
        1e3 * result.amplitude * signal,
        color="#222222",
        linestyle="--",
        linewidth=1.4,
        label=f"Recovered A={result.amplitude:.4f}",
    )
    axes[0].set_ylabel("Global signal (mK)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)
    axes[1].errorbar(
        freqs,
        1e3 * residual_mean,
        yerr=1e3 * residual_error,
        fmt="o",
        markersize=3.2,
        linewidth=0.8,
        color="#2878b5",
    )
    axes[1].axhline(0.0, color="#222222", linewidth=1.0)
    axes[1].set_xlabel("Frequency (MHz)")
    axes[1].set_ylabel("Mean residual (mK)")
    axes[1].grid(alpha=0.2)
    fig.suptitle("Matched GSM2016 + Globalemu recovery")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--components-npz",
        default=str(DEFAULT_OUT_ROOT / "01_frontend" / "reduced_components_rho1p00.npz"),
    )
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--model-order", choices=sorted(MODEL_ORDERS), default="M0")
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--template-name", default="globalemu_default_T_release_F50to100_1MHz")
    parser.add_argument("--rcond", type=float, default=1e-12)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    result_dir = out_root / "05_exact_tests"
    figure_dir = out_root / "09_figures"
    manifest_dir = out_root / "00_manifests"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = result_dir / "matched_validation_summary.csv"
    aggregate_csv = result_dir / "matched_validation_aggregate.csv"
    mc_npz = result_dir / "matched_mc_results.npz"
    fiducial_npz = result_dir / "fiducial_matched_fit.npz"
    fiducial_json = result_dir / "fiducial_matched_fit.json"
    representative_npz = result_dir / "representative_noisy_fit.npz"
    metadata_json = manifest_dir / "matched_validation.json"
    report_md = result_dir / "MATCHED_VALIDATION_REPORT.md"
    if summary_csv.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {summary_csv}; pass --overwrite")

    components = load_components(args.components_npz)
    freqs = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    signal = np.asarray(components["T21_template_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    rho_max = float(np.asarray(components["rho_max"]).reshape(-1)[0])
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)

    projector = MatchedGLSProjector(
        foreground,
        signal,
        sigma,
        valid,
        freqs,
        model_order=args.model_order,
        rcond=args.rcond,
    )

    rows: list[dict[str, object]] = []
    exact_specs = [
        ("eor_only", signal_cube, 1.0),
        ("bg_only", foreground, 0.0),
        ("bg_eor", foreground + signal_cube, 1.0),
    ]
    exact_results: dict[str, FitResult] = {}
    for run_type, data, injected in exact_specs:
        result = projector.fit(data)
        exact_results[run_type] = result
        rows.append(
            result_row(
                result,
                run_type,
                0,
                injected,
                rho_max,
                args.model_order,
                args.template_name,
            )
        )

    seeds = np.arange(args.seed_start, args.seed_start + args.n_seeds, dtype=int)
    run_types = ("noise_only", "bg_noise", "bg_eor_noise")
    amplitude_arrays = {run_type: np.empty(args.n_seeds, dtype=float) for run_type in run_types}
    chi2_arrays = {run_type: np.empty(args.n_seeds, dtype=float) for run_type in run_types}
    representative_data = None
    representative_result = None
    for index, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        noise = rng.standard_normal(sigma.shape) * sigma
        data_specs = [
            ("noise_only", noise, 0.0),
            ("bg_noise", foreground + noise, 0.0),
            ("bg_eor_noise", foreground + signal_cube + noise, 1.0),
        ]
        for run_type, data, injected in data_specs:
            result = projector.fit(data)
            rows.append(
                result_row(
                    result,
                    run_type,
                    int(seed),
                    injected,
                    rho_max,
                    args.model_order,
                    args.template_name,
                )
            )
            amplitude_arrays[run_type][index] = result.amplitude
            chi2_arrays[run_type][index] = result.chi2_reduced
            if index == 0 and run_type == "bg_eor_noise":
                representative_data = data.copy()
                representative_result = result

    write_csv(summary_csv, rows, SUMMARY_COLUMNS)
    aggregate = aggregate_rows(rows)
    aggregate_columns = list(aggregate[0].keys())
    write_csv(aggregate_csv, aggregate, aggregate_columns)

    fiducial = exact_results["bg_eor"]
    np.savez_compressed(
        fiducial_npz,
        theta=fiducial.theta,
        covariance=fiducial.covariance,
        correlation=fiducial.correlation,
        parameter_names=np.asarray(fiducial.parameter_names),
        model_K=fiducial.model_k,
        residual_K=fiducial.residual_k,
        A_hat=np.asarray([fiducial.amplitude]),
        sigma_A=np.asarray([fiducial.sigma_amplitude]),
        chi2=np.asarray([fiducial.chi2]),
        chi2_red=np.asarray([fiducial.chi2_reduced]),
        selected_freqs_mhz=freqs,
    )
    fiducial_json.write_text(
        json.dumps(
            {
                "run_type": "bg_eor",
                "A_inj": 1.0,
                "A_hat": fiducial.amplitude,
                "sigma_A": fiducial.sigma_amplitude,
                "parameter_names": list(fiducial.parameter_names),
                "theta": fiducial.theta.tolist(),
                "covariance": fiducial.covariance.tolist(),
                "correlation": fiducial.correlation.tolist(),
                "chi2": fiducial.chi2,
                "chi2_red": fiducial.chi2_reduced,
                "residual_rms_K": fiducial.residual_rms_k,
                "rank": fiducial.rank,
                "ndof": fiducial.ndof,
                "condition_number_scaled": fiducial.condition_number_scaled,
                "condition_number_raw": fiducial.condition_number_raw,
                "components_npz": str(Path(args.components_npz).resolve()),
                "model_order": args.model_order,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert representative_data is not None and representative_result is not None
    np.savez_compressed(
        representative_npz,
        seed=np.asarray([int(seeds[0])]),
        data_K=representative_data,
        theta=representative_result.theta,
        covariance=representative_result.covariance,
        correlation=representative_result.correlation,
        parameter_names=np.asarray(representative_result.parameter_names),
        model_K=representative_result.model_k,
        residual_K=representative_result.residual_k,
        A_hat=np.asarray([representative_result.amplitude]),
        sigma_A=np.asarray([representative_result.sigma_amplitude]),
        chi2=np.asarray([representative_result.chi2]),
        chi2_red=np.asarray([representative_result.chi2_reduced]),
        selected_freqs_mhz=freqs,
    )
    np.savez_compressed(
        mc_npz,
        seeds=seeds,
        A_hat_noise_only=amplitude_arrays["noise_only"],
        A_hat_bg_noise=amplitude_arrays["bg_noise"],
        A_hat_bg_eor_noise=amplitude_arrays["bg_eor_noise"],
        chi2_red_noise_only=chi2_arrays["noise_only"],
        chi2_red_bg_noise=chi2_arrays["bg_noise"],
        chi2_red_bg_eor_noise=chi2_arrays["bg_eor_noise"],
        sigma_A=np.asarray([fiducial.sigma_amplitude]),
    )

    plot_amplitude_histogram(
        figure_dir / "A_hat_hist_bg_eor_noise.png",
        amplitude_arrays["bg_eor_noise"],
        1.0,
        fiducial.sigma_amplitude,
        "Matched BG + EoR + thermal noise",
    )
    plot_amplitude_histogram(
        figure_dir / "A_hat_hist_bg_noise_null.png",
        amplitude_arrays["bg_noise"],
        0.0,
        fiducial.sigma_amplitude,
        "Matched BG + thermal noise null test",
    )
    plot_correlation(figure_dir / "parameter_correlation_matrix.png", fiducial)
    plot_recovery(
        figure_dir / "matched_recovery_spectrum.png",
        freqs,
        signal,
        representative_data,
        representative_result,
        sigma,
        valid,
    )

    aggregate_map = {entry["run_type"]: entry for entry in aggregate}
    exact_max_bias = max(
        abs(float(entry["bias"])) for entry in rows if int(entry["seed"]) == 0
    )
    noisy = aggregate_map["bg_eor_noise"]
    null = aggregate_map["bg_noise"]
    n = int(args.n_seeds)
    mean_tolerance = 3.0 / math.sqrt(n)
    checks = {
        "exact_A_max_abs_bias_below_1e-8": bool(exact_max_bias < 1e-8),
        "bg_eor_noise_mean_pull_within_3SE": bool(abs(float(noisy["mean_pull"])) < mean_tolerance),
        "bg_noise_mean_pull_within_3SE": bool(abs(float(null["mean_pull"])) < mean_tolerance),
        "bg_eor_noise_chi2_red_near_one": bool(abs(float(noisy["mean_chi2_red"]) - 1.0) < 0.05),
        "bg_noise_chi2_red_near_one": bool(abs(float(null["mean_chi2_red"]) - 1.0) < 0.05),
    }
    if n >= 200:
        pull_std_tolerance = 3.0 / math.sqrt(2.0 * (n - 1))
        coverage_68_tolerance = 3.0 * math.sqrt(0.682689492 * (1.0 - 0.682689492) / n)
        coverage_95_tolerance = 3.0 * math.sqrt(0.95 * 0.05 / n)
        for label, aggregate_entry in (("bg_eor_noise", noisy), ("bg_noise", null)):
            checks[f"{label}_pull_std_consistent"] = bool(
                abs(float(aggregate_entry["std_pull"]) - 1.0) < pull_std_tolerance
            )
            checks[f"{label}_coverage_68_consistent"] = bool(
                abs(float(aggregate_entry["coverage_68"]) - 0.682689492) < coverage_68_tolerance
            )
            checks[f"{label}_coverage_95_consistent"] = bool(
                abs(float(aggregate_entry["coverage_95"]) - 0.95) < coverage_95_tolerance
            )
    metadata = {
        "created_utc": utc_iso(),
        "script": str(Path(__file__).resolve()),
        "components_npz": str(Path(args.components_npz).resolve()),
        "model": {
            "equation": "y = A21 * s_globalemu + sum_k a_k * F_GSM * log(nu/nu_pivot)^k + n",
            "foreground_order": args.model_order,
            "foreground_coefficient_scope": "global across all times, frequencies, and selected polarisations",
            "signal_coefficient_scope": "one global amplitude",
            "pivot_mhz": projector.pivot_mhz,
            "covariance": "diagonal reduced-temperature thermal covariance",
            "solver": "column-scaled whitened SVD",
        },
        "dimensions": {
            "data_shape": list(foreground.shape),
            "n_rows": int(projector.design.shape[0]),
            "n_parameters": int(projector.design.shape[1]),
            "rank": int(projector.rank),
            "ndof": int(projector.ndof),
        },
        "condition_number_scaled": projector.condition_number_scaled,
        "condition_number_raw": projector.condition_number_raw,
        "n_noise_seeds": n,
        "seed_start": int(args.seed_start),
        "paired_noise_across_run_types": True,
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "aggregate": aggregate_map,
        "outputs": {
            "summary_csv": str(summary_csv),
            "aggregate_csv": str(aggregate_csv),
            "mc_npz": str(mc_npz),
            "fiducial_fit_npz": str(fiducial_npz),
            "fiducial_fit_json": str(fiducial_json),
            "representative_fit_npz": str(representative_npz),
            "report_md": str(report_md),
            "figure_dir": str(figure_dir),
        },
    }
    metadata_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    report = f"""# Formal matched extraction v2

## Configuration

- Components: `{Path(args.components_npz).resolve()}`
- Frequency band: {freqs.min():g}--{freqs.max():g} MHz ({freqs.size} channels)
- Data shape: {foreground.shape} = time x frequency x polarisation
- Baseline cut: rho_max = {rho_max:g}
- Foreground model: {args.model_order}, one global GSM2016 amplitude
- Signal model: fixed Globalemu template, one global amplitude
- Thermal-noise realizations: {n}, seeds {seeds[0]}--{seeds[-1]}
- Solver: column-scaled, noise-whitened SVD

## Exact matched tests

| Run | A_inj | A_hat | sigma_A | chi2_red |
|---|---:|---:|---:|---:|
"""
    for run_type in ("eor_only", "bg_only", "bg_eor"):
        row = next(item for item in rows if item["run_type"] == run_type and item["seed"] == 0)
        report += (
            f"| {run_type} | {float(row['A_inj']):.1f} | {float(row['A_hat']):.10f} | "
            f"{float(row['sigma_A']):.6g} | {float(row['chi2_red']):.6g} |\n"
        )
    report += f"""

## Thermal Monte Carlo

| Run | N | mean(A_hat) | std(A_hat) | mean(sigma_A) | mean pull | std pull | coverage 68% | coverage 95% | mean chi2_red |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for run_type in ("noise_only", "bg_noise", "bg_eor_noise"):
        item = aggregate_map[run_type]
        report += (
            f"| {run_type} | {int(item['n'])} | {float(item['mean_A_hat']):.7f} | "
            f"{float(item['std_A_hat']):.7f} | {float(item['mean_sigma_A']):.7f} | "
            f"{float(item['mean_pull']):.4f} | {float(item['std_pull']):.4f} | "
            f"{float(item['coverage_68']):.3f} | {float(item['coverage_95']):.3f} | "
            f"{float(item['mean_chi2_red']):.5f} |\n"
        )
    report += f"""

## Numerical diagnostics

- Formal sigma_A: {fiducial.sigma_amplitude:.8g}
- Scaled design condition number: {projector.condition_number_scaled:.8g}
- Raw design condition number: {projector.condition_number_raw:.8g}
- Rank: {projector.rank}/{projector.design.shape[1]}
- Automated checks passed: {metadata['all_checks_passed']}

This is an exact-model transfer-function baseline. It does not establish robustness to foreground, signal, response, or noise-model mismatch.
"""
    report_md.write_text(report, encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    if not metadata["all_checks_passed"]:
        raise SystemExit("Matched validation did not pass all automated checks")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run a flattened-Gaussian template bank and exact null trials calibration."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_matched_validation_v3 import DEFAULT_COMPONENTS, load_npz, validate_components
from run_signal_mismatch_sweep_v4 import flattened_gaussian_unit
from program_paths import WORK_ROOT


DEFAULT_OUT_ROOT = WORK_ROOT / "template_bank"
BANK_CENTERS_MHZ = np.arange(65.0, 91.0, 1.0)
BANK_WIDTHS_MHZ = np.arange(10.0, 31.0, 2.0)
BANK_TAUS = np.asarray((2.0, 4.0, 7.0, 10.0, 20.0))


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def bank_arrays(frequencies_mhz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    parameters = []
    templates = []
    for center in BANK_CENTERS_MHZ:
        for width in BANK_WIDTHS_MHZ:
            for tau in BANK_TAUS:
                parameters.append((center, width, tau))
                templates.append(flattened_gaussian_unit(frequencies_mhz, center, width, tau))
    return np.asarray(parameters, dtype=float), np.asarray(templates, dtype=float)


def holdout_configs() -> list[dict[str, float | str]]:
    configs: list[dict[str, float | str]] = []
    for center in (67.5, 72.5, 78.5, 84.5, 89.5):
        for width in (11.0, 17.0, 23.0):
            for tau in (3.0, 7.0, 15.0):
                configs.append(
                    {
                        "name": f"offgrid_c{center:g}_w{width:g}_t{tau:g}_d150",
                        "center_mhz": center,
                        "width_mhz": width,
                        "tau": tau,
                        "depth_mk": 150.0,
                    }
                )
    for center in (72.5, 78.5, 84.5):
        for depth in (50.0, 300.0):
            configs.append(
                {
                    "name": f"depth_c{center:g}_w17_t7_d{depth:g}",
                    "center_mhz": center,
                    "width_mhz": 17.0,
                    "tau": 7.0,
                    "depth_mk": depth,
                }
            )
    return configs


def sufficient_statistics(components: dict[str, np.ndarray]) -> dict[str, np.ndarray | float]:
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    if not np.all(valid):
        raise RuntimeError("The template-bank sufficient-statistic implementation requires a common full mask")
    inverse_variance = 1.0 / np.square(sigma)
    b_norm = np.sum(inverse_variance, axis=(0, 2))
    b_foreground = np.sum(foreground * inverse_variance, axis=(0, 2))
    foreground_norm = float(np.sum(np.square(foreground) * inverse_variance))
    covariance = np.zeros((b_norm.size + 1, b_norm.size + 1), dtype=float)
    covariance[:-1, :-1] = np.diag(b_norm)
    covariance[:-1, -1] = b_foreground
    covariance[-1, :-1] = b_foreground
    covariance[-1, -1] = foreground_norm
    return {
        "b_norm": b_norm,
        "b_foreground": b_foreground,
        "foreground_norm": foreground_norm,
        "noise_sufficient_covariance": covariance,
    }


def independent_standard_normals(dimension: int, seeds: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.random.default_rng(int(seed)).standard_normal(dimension) for seed in seeds]
    )


def null_scores(
    templates: np.ndarray,
    ef: np.ndarray,
    foreground_norm: float,
    sqrt_denominator: np.ndarray,
    covariance_cholesky: np.ndarray,
    seeds: np.ndarray,
) -> np.ndarray:
    sufficient_noise = covariance_cholesky @ independent_standard_normals(
        covariance_cholesky.shape[0], seeds
    )
    numerator = (
        templates @ sufficient_noise[:-1]
        - (ef / foreground_norm)[:, None] * sufficient_noise[-1][None, :]
    )
    return numerator / sqrt_denominator[:, None]


def profile_one_signal(
    truth_signal_k: np.ndarray,
    templates: np.ndarray,
    parameters: np.ndarray,
    b_norm: np.ndarray,
    b_foreground: np.ndarray,
    foreground_norm: float,
    ef: np.ndarray,
    denominator: np.ndarray,
    sigma_depth_k: np.ndarray,
) -> dict[str, np.ndarray | float | int]:
    by = b_norm * truth_signal_k
    fy = float(b_foreground @ truth_signal_k)
    numerator = templates @ by - ef / foreground_norm * fy
    score = numerator / np.sqrt(denominator)
    amplitude_k = numerator / denominator
    one_sided_score = np.maximum(score, 0.0)
    best = int(np.argmax(one_sided_score))
    truth_norm = float(np.sum(b_norm * np.square(truth_signal_k)) - fy * fy / foreground_norm)
    chi2 = truth_norm - np.square(one_sided_score)
    delta_profile = chi2 - np.min(chi2)
    return {
        "numerator": numerator,
        "score": score,
        "amplitude_k": amplitude_k,
        "best_index": best,
        "chi2": chi2,
        "delta_profile": delta_profile,
        "sigma_depth_k": sigma_depth_k,
        "parameters": parameters,
    }


def interval_from_profile(parameters: np.ndarray, delta: np.ndarray, threshold: float) -> dict[str, float | int]:
    selected = delta <= threshold
    if not np.any(selected):
        return {"n_templates": 0}
    return {
        "n_templates": int(np.count_nonzero(selected)),
        "center_min_mhz": float(np.min(parameters[selected, 0])),
        "center_max_mhz": float(np.max(parameters[selected, 0])),
        "width_min_mhz": float(np.min(parameters[selected, 1])),
        "width_max_mhz": float(np.max(parameters[selected, 1])),
        "tau_min": float(np.min(parameters[selected, 2])),
        "tau_max": float(np.max(parameters[selected, 2])),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_null(path: Path, maximum_snr: np.ndarray, thresholds: dict[str, float]) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=180)
    ax.hist(maximum_snr, bins=70, density=True, color="#2878b5", alpha=0.82)
    for label, value in thresholds.items():
        ax.axvline(value, linestyle="--", linewidth=1.3, label=label)
    ax.set_xlabel("Maximum one-sided local SNR over template bank")
    ax.set_ylabel("Probability density")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_holdouts(path: Path, deterministic_rows: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=180)
    centers_true = np.asarray([float(row["center_true_mhz"]) for row in deterministic_rows])
    centers_fit = np.asarray([float(row["center_hat_mhz"]) for row in deterministic_rows])
    depths_true = np.asarray([float(row["depth_true_mk"]) for row in deterministic_rows])
    depths_fit = np.asarray([float(row["depth_hat_mk"]) for row in deterministic_rows])
    axes[0].scatter(centers_true, centers_fit, c=depths_true, cmap="viridis", s=24)
    axes[0].plot([65, 91], [65, 91], color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("True trough centre (MHz)")
    axes[0].set_ylabel("Recovered bank centre (MHz)")
    axes[1].scatter(depths_true, depths_fit, c=centers_true, cmap="plasma", s=24)
    axes[1].plot([0, 320], [0, 320], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("True depth (mK)")
    axes[1].set_ylabel("Recovered depth (mK)")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--holdout-noise-seeds", type=int, default=20)
    parser.add_argument("--holdout-seed-start", type=int, default=1001)
    parser.add_argument("--null-realisations", type=int, default=10000)
    parser.add_argument("--null-seed-start", type=int, default=50001)
    parser.add_argument("--null-batch-size", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "b2_holdout_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    parameters, templates = bank_arrays(frequencies)
    stats = sufficient_statistics(components)
    b_norm = np.asarray(stats["b_norm"], dtype=float)
    b_foreground = np.asarray(stats["b_foreground"], dtype=float)
    foreground_norm = float(stats["foreground_norm"])
    covariance = np.asarray(stats["noise_sufficient_covariance"], dtype=float)
    covariance_cholesky = np.linalg.cholesky(covariance)
    ef = templates @ b_foreground
    e_norm = np.sum(np.square(templates) * b_norm[None, :], axis=1)
    denominator = e_norm - np.square(ef) / foreground_norm
    if np.any(denominator <= 0):
        raise RuntimeError("At least one bank template is degenerate with the foreground")
    sqrt_denominator = np.sqrt(denominator)
    sigma_depth_k = 1.0 / sqrt_denominator
    np.savez_compressed(
        args.out_root / "flattened_gaussian_template_bank.npz",
        frequencies_mhz=frequencies,
        parameters_center_width_tau=parameters,
        templates_unit_depth=templates,
        sigma_depth_k=sigma_depth_k,
        denominator=denominator,
        b_norm=b_norm,
        b_foreground=b_foreground,
        foreground_norm=np.asarray(foreground_norm),
        noise_sufficient_covariance=covariance,
    )

    null_seeds = np.arange(args.null_seed_start, args.null_seed_start + args.null_realisations, dtype=int)
    null_maximum_snr = np.empty(args.null_realisations, dtype=float)
    null_best_index = np.empty(args.null_realisations, dtype=np.int32)
    for start in range(0, args.null_realisations, args.null_batch_size):
        stop = min(args.null_realisations, start + args.null_batch_size)
        scores = null_scores(
            templates,
            ef,
            foreground_norm,
            sqrt_denominator,
            covariance_cholesky,
            null_seeds[start:stop],
        )
        one_sided = np.maximum(scores, 0.0)
        null_best_index[start:stop] = np.argmax(one_sided, axis=0)
        null_maximum_snr[start:stop] = np.max(one_sided, axis=0)
        print(f"[B4] null {stop}/{args.null_realisations}", flush=True)
    null_maximum_delta_chi2 = np.square(null_maximum_snr)
    quantile_levels = (0.95, 0.99, 0.999)
    snr_thresholds = {
        f"global_{100 * level:g}pct": float(np.quantile(null_maximum_snr, level))
        for level in quantile_levels
    }
    delta_thresholds = {
        f"global_{100 * level:g}pct": float(np.quantile(null_maximum_delta_chi2, level))
        for level in quantile_levels
    }
    np.savez_compressed(
        args.out_root / "b4_null_look_elsewhere.npz",
        seeds=null_seeds,
        maximum_one_sided_snr=null_maximum_snr,
        maximum_delta_chi2=null_maximum_delta_chi2,
        best_template_index=null_best_index,
        best_template_parameters=parameters[null_best_index],
    )

    holdout_seeds = np.arange(
        args.holdout_seed_start, args.holdout_seed_start + args.holdout_noise_seeds, dtype=int
    )
    holdout_noise_scores = null_scores(
        templates,
        ef,
        foreground_norm,
        sqrt_denominator,
        covariance_cholesky,
        holdout_seeds,
    )
    rows: list[dict[str, object]] = []
    interval_records = []
    for config in holdout_configs():
        truth_signal = (
            float(config["depth_mk"])
            / 1000.0
            * flattened_gaussian_unit(
                frequencies,
                float(config["center_mhz"]),
                float(config["width_mhz"]),
                float(config["tau"]),
            )
        )
        profile = profile_one_signal(
            truth_signal,
            templates,
            parameters,
            b_norm,
            b_foreground,
            foreground_norm,
            ef,
            denominator,
            sigma_depth_k,
        )
        deterministic_score = np.asarray(profile["score"])
        deterministic_numerator = np.asarray(profile["numerator"])
        best = int(profile["best_index"])
        interval_records.append(
            {
                "name": config["name"],
                "profile_68": interval_from_profile(parameters, np.asarray(profile["delta_profile"]), 3.53),
                "profile_95": interval_from_profile(parameters, np.asarray(profile["delta_profile"]), 7.81),
            }
        )

        def add_row(seed: int, score_vector: np.ndarray, numerator_vector: np.ndarray) -> None:
            one_sided = np.maximum(score_vector, 0.0)
            best_index = int(np.argmax(one_sided))
            amplitude_k = float(numerator_vector[best_index] / denominator[best_index])
            model_signal = amplitude_k * templates[best_index]
            maximum_snr = float(one_sided[best_index])
            rows.append(
                {
                    "holdout_name": config["name"],
                    "seed": seed,
                    "center_true_mhz": config["center_mhz"],
                    "width_true_mhz": config["width_mhz"],
                    "tau_true": config["tau"],
                    "depth_true_mk": config["depth_mk"],
                    "best_template_index": best_index,
                    "center_hat_mhz": parameters[best_index, 0],
                    "width_hat_mhz": parameters[best_index, 1],
                    "tau_hat": parameters[best_index, 2],
                    "depth_hat_mk": 1000.0 * amplitude_k,
                    "sigma_depth_hat_mk": 1000.0 * sigma_depth_k[best_index],
                    "maximum_local_snr": maximum_snr,
                    "maximum_delta_chi2": maximum_snr**2,
                    "empirical_global_p": float(
                        (1 + np.count_nonzero(null_maximum_snr >= maximum_snr))
                        / (args.null_realisations + 1)
                    ),
                    "center_error_mhz": parameters[best_index, 0] - float(config["center_mhz"]),
                    "width_error_mhz": parameters[best_index, 1] - float(config["width_mhz"]),
                    "depth_error_mk": 1000.0 * amplitude_k - float(config["depth_mk"]),
                    "waveform_rmse_mk": float(
                        1000.0 * np.sqrt(np.mean(np.square(model_signal - truth_signal)))
                    ),
                }
            )

        add_row(0, deterministic_score, deterministic_numerator)
        for column, seed in enumerate(holdout_seeds):
            score = deterministic_score + holdout_noise_scores[:, column]
            numerator = deterministic_numerator + holdout_noise_scores[:, column] * sqrt_denominator
            add_row(int(seed), score, numerator)
        print(f"[B2] {config['name']}", flush=True)

    write_csv(runs_path, rows)
    deterministic_rows = [row for row in rows if int(row["seed"]) == 0]
    plot_null(args.out_root / "b4_null_maximum_snr.png", null_maximum_snr, snr_thresholds)
    plot_holdouts(args.out_root / "b2_holdout_recovery.png", deterministic_rows)
    calibration = {
        "n_realisations": args.null_realisations,
        "seed_start": args.null_seed_start,
        "one_sided_amplitude_constraint": True,
        "maximum_snr_thresholds": snr_thresholds,
        "maximum_delta_chi2_thresholds": delta_thresholds,
        "mean_maximum_snr": float(np.mean(null_maximum_snr)),
        "std_maximum_snr": float(np.std(null_maximum_snr, ddof=1)),
    }
    (args.out_root / "b4_null_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    manifest = {
        "schema": "formal_template_bank_and_null_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "foreground_model": "M0-G",
        "template_bank": {
            "centers_mhz": BANK_CENTERS_MHZ.tolist(),
            "widths_mhz": BANK_WIDTHS_MHZ.tolist(),
            "taus": BANK_TAUS.tolist(),
            "n_templates": int(parameters.shape[0]),
            "template_depth_normalisation": "unit 1 K absorption; fitted amplitude is depth in K",
        },
        "holdout": {
            "n_configurations": len(holdout_configs()),
            "off_grid": True,
            "n_noise_seeds": args.holdout_noise_seeds,
            "runs_csv": str(runs_path.resolve()),
            "profile_intervals": interval_records,
        },
        "null_calibration": calibration,
        "method": (
            "Exact 52-dimensional Gaussian sufficient statistics for 51 frequency-monopole "
            "basis vectors plus one global foreground template; preserves template correlations."
        ),
        "look_elsewhere_warning": "Local template SNR is not reported as global significance without this empirical calibration.",
    }
    manifest_path = args.out_root / "b2_b4_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

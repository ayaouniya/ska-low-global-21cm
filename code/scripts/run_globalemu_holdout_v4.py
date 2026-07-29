#!/usr/bin/env python3
"""Nearest-template profile recovery for an independent Globalemu holdout set."""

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
from run_template_bank_and_null_v4 import null_scores, sufficient_statistics
from program_paths import GLOBALEMU_POPULATION, WORK_ROOT


DEFAULT_POPULATION = GLOBALEMU_POPULATION
DEFAULT_OUT_ROOT = WORK_ROOT / "globalemu_holdout"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def interpolate_spectra(
    source_frequency: np.ndarray,
    spectra: np.ndarray,
    target_frequency: np.ndarray,
) -> np.ndarray:
    return np.asarray([np.interp(target_frequency, source_frequency, spectrum) for spectrum in spectra])


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_recovery(path: Path, deterministic: list[dict[str, object]]) -> None:
    true_frequency = np.asarray([float(row["trough_frequency_true_mhz"]) for row in deterministic])
    fitted_frequency = np.asarray([float(row["trough_frequency_hat_mhz"]) for row in deterministic])
    true_depth = np.asarray([float(row["trough_depth_true_mk"]) for row in deterministic])
    fitted_depth = np.asarray([float(row["trough_depth_hat_mk"]) for row in deterministic])
    rmse = np.asarray([float(row["waveform_rmse_mk"]) for row in deterministic])
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), dpi=180)
    scatter = axes[0].scatter(true_frequency, fitted_frequency, c=rmse, cmap="viridis", s=22)
    axes[0].plot([54, 91], [54, 91], color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("True trough frequency (MHz)")
    axes[0].set_ylabel("Recovered bank trough frequency (MHz)")
    fig.colorbar(scatter, ax=axes[0], label="Waveform RMSE (mK)")
    axes[1].scatter(true_depth, fitted_depth, c=true_frequency, cmap="plasma", s=22)
    axes[1].plot([20, 310], [20, 310], color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("True trough depth (mK)")
    axes[1].set_ylabel("Recovered trough depth (mK)")
    axes[2].scatter(true_depth, rmse, c=true_frequency, cmap="plasma", s=22)
    axes[2].set_xlabel("True trough depth (mK)")
    axes[2].set_ylabel("Waveform RMSE (mK)")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-npz", type=Path, default=DEFAULT_POPULATION)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--holdout-noise-seeds", type=int, default=20)
    parser.add_argument("--holdout-seed-start", type=int, default=1001)
    parser.add_argument("--null-realisations", type=int, default=10000)
    parser.add_argument("--null-seed-start", type=int, default=70001)
    parser.add_argument("--null-batch-size", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "b3_globalemu_holdout_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    population = load_npz(args.population_npz)
    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    roles = np.asarray(population["role"]).astype(str)
    bank_indices = np.flatnonzero(roles == "bank")
    holdout_indices = np.flatnonzero(roles == "holdout")
    source_frequency = np.asarray(population["frequencies_mhz"], dtype=float)
    all_spectra_k = interpolate_spectra(
        source_frequency, np.asarray(population["signal_K"], dtype=float), frequencies
    )
    parameters = np.asarray(population["parameters"], dtype=float)
    parameter_order = np.asarray(population["parameter_order"]).astype(str)
    bank_spectra = all_spectra_k[bank_indices]
    bank_depth_k = np.asarray(population["trough_depth_mK"], dtype=float)[bank_indices] / 1000.0
    templates = bank_spectra / bank_depth_k[:, None]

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
        raise RuntimeError("A Globalemu bank template is degenerate with the foreground")
    sqrt_denominator = np.sqrt(denominator)
    sigma_depth_k = 1.0 / sqrt_denominator

    null_seeds = np.arange(args.null_seed_start, args.null_seed_start + args.null_realisations, dtype=int)
    null_maximum_snr = np.empty(args.null_realisations, dtype=float)
    for start in range(0, args.null_realisations, args.null_batch_size):
        stop = min(args.null_realisations, start + args.null_batch_size)
        score = null_scores(
            templates,
            ef,
            foreground_norm,
            sqrt_denominator,
            covariance_cholesky,
            null_seeds[start:stop],
        )
        null_maximum_snr[start:stop] = np.max(np.maximum(score, 0.0), axis=0)
    global_thresholds = {
        "p05": float(np.quantile(null_maximum_snr, 0.95)),
        "p01": float(np.quantile(null_maximum_snr, 0.99)),
        "p001": float(np.quantile(null_maximum_snr, 0.999)),
    }
    np.savez_compressed(
        args.out_root / "b3_globalemu_bank_and_null.npz",
        frequencies_mhz=frequencies,
        bank_population_indices=bank_indices,
        bank_templates_unit_depth=templates,
        bank_parameters=parameters[bank_indices],
        bank_depth_k=bank_depth_k,
        sigma_depth_k=sigma_depth_k,
        denominator=denominator,
        null_seeds=null_seeds,
        null_maximum_snr=null_maximum_snr,
    )

    holdout_seeds = np.arange(
        args.holdout_seed_start, args.holdout_seed_start + args.holdout_noise_seeds, dtype=int
    )
    noise_scores = null_scores(
        templates,
        ef,
        foreground_norm,
        sqrt_denominator,
        covariance_cholesky,
        holdout_seeds,
    )
    rows: list[dict[str, object]] = []
    convergence_rows: list[dict[str, object]] = []
    for sequence, population_index in enumerate(holdout_indices):
        truth = all_spectra_k[population_index]
        by = b_norm * truth
        fy = float(b_foreground @ truth)
        numerator = templates @ by - ef / foreground_norm * fy
        score = numerator / sqrt_denominator
        truth_norm = float(np.sum(b_norm * np.square(truth)) - fy * fy / foreground_norm)
        true_frequency = float(population["trough_frequency_mhz"][population_index])
        true_depth = float(population["trough_depth_mK"][population_index])
        oracle_sigma_depth_k = (true_depth / 1000.0) / np.sqrt(truth_norm)

        def make_row(seed: int, score_vector: np.ndarray, numerator_vector: np.ndarray) -> dict[str, object]:
            best = int(np.argmax(np.maximum(score_vector, 0.0)))
            amplitude_k = float(numerator_vector[best] / denominator[best])
            model = amplitude_k * templates[best]
            minimum = int(np.argmin(model))
            maximum_snr = float(max(score_vector[best], 0.0))
            row = {
                "holdout_population_index": int(population_index),
                "holdout_sequence": sequence,
                "seed": seed,
                "best_bank_index": best,
                "best_bank_population_index": int(bank_indices[best]),
                "trough_frequency_true_mhz": true_frequency,
                "trough_frequency_hat_mhz": float(frequencies[minimum]),
                "trough_depth_true_mk": true_depth,
                "trough_depth_hat_mk": float(-1000.0 * model[minimum]),
                "depth_scale_hat_mk": 1000.0 * amplitude_k,
                "sigma_depth_scale_mk": 1000.0 * sigma_depth_k[best],
                "oracle_sigma_depth_mk": 1000.0 * oracle_sigma_depth_k,
                "maximum_local_snr": maximum_snr,
                "empirical_global_p": float(
                    (1 + np.count_nonzero(null_maximum_snr >= maximum_snr))
                    / (args.null_realisations + 1)
                ),
                "trough_frequency_error_mhz": float(frequencies[minimum] - true_frequency),
                "trough_depth_error_mk": float(-1000.0 * model[minimum] - true_depth),
                "waveform_rmse_mk": float(1000.0 * np.sqrt(np.mean(np.square(model - truth)))),
            }
            for parameter_index, name in enumerate(parameter_order):
                row[f"true_{name}"] = parameters[population_index, parameter_index]
                row[f"bank_{name}"] = parameters[bank_indices[best], parameter_index]
            return row

        rows.append(make_row(0, score, numerator))
        for column, seed in enumerate(holdout_seeds):
            noisy_score = score + noise_scores[:, column]
            noisy_numerator = numerator + noise_scores[:, column] * sqrt_denominator
            rows.append(make_row(int(seed), noisy_score, noisy_numerator))

        for bank_size in (25, 50, 100):
            best = int(np.argmax(np.maximum(score[:bank_size], 0.0)))
            amplitude_k = float(numerator[best] / denominator[best])
            model = amplitude_k * templates[best]
            convergence_rows.append(
                {
                    "holdout_population_index": int(population_index),
                    "bank_size": bank_size,
                    "best_bank_index": best,
                    "waveform_rmse_mk": float(1000.0 * np.sqrt(np.mean(np.square(model - truth)))),
                    "trough_frequency_error_mhz": float(frequencies[int(np.argmin(model))] - true_frequency),
                    "trough_depth_error_mk": float(-1000.0 * np.min(model) - true_depth),
                }
            )
        if (sequence + 1) % 25 == 0:
            print(f"[B3] holdout {sequence + 1}/{holdout_indices.size}", flush=True)

    write_csv(runs_path, rows)
    convergence_path = args.out_root / "b3_bank_density_convergence.csv"
    write_csv(convergence_path, convergence_rows)
    deterministic = [row for row in rows if int(row["seed"]) == 0]
    plot_recovery(args.out_root / "b3_globalemu_holdout_recovery.png", deterministic)
    manifest = {
        "schema": "formal_globalemu_holdout_v4",
        "created_utc": utc_iso(),
        "population_npz": str(args.population_npz.resolve()),
        "components_npz": str(args.components_npz.resolve()),
        "foreground_model": "M0-G",
        "bank_size": int(bank_indices.size),
        "holdout_size": int(holdout_indices.size),
        "holdout_noise_seeds": args.holdout_noise_seeds,
        "null_realisations": args.null_realisations,
        "global_maximum_snr_thresholds": global_thresholds,
        "template_normalisation": "each bank spectrum divided by its positive trough depth in K",
        "selection_rule": "maximum one-sided profiled amplitude SNR",
        "unit_contract": "population signal_K and reduced data in K; reported trough metrics in mK",
        "runs_csv": str(runs_path.resolve()),
        "bank_density_convergence_csv": str(convergence_path.resolve()),
    }
    manifest_path = args.out_root / "b3_globalemu_holdout_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

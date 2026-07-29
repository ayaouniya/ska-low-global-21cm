#!/usr/bin/env python3
"""Run formal foreground-parameterisation and fitting-band sweeps."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robustness_gls_v4 import GroupedForegroundGLS
from run_matched_validation_v3 import (
    DEFAULT_COMPONENTS,
    DEFAULT_TEMPLATE_DIR,
    load_npz,
    load_template_suite,
    validate_components,
)
from program_paths import WORK_ROOT


DEFAULT_OUT_ROOT = WORK_ROOT / "analysis_choices"
MODEL_ORDERS = ("M0", "M1", "M2", "M3")
GRANULARITIES = ("G", "P", "L4", "L8", "T", "L8-P")
FIT_BANDS = (
    (50, 85),
    (50, 90),
    (50, 95),
    (50, 100),
    (55, 100),
    (60, 100),
    (55, 95),
    (55, 90),
)
KEY_CONFIGURATIONS = {("M0", "G"), ("M1", "G"), ("M0", "P"), ("M0", "L8"), ("M0", "T")}


RUN_COLUMNS = [
    "sweep",
    "template_name",
    "model_order",
    "coefficient_granularity",
    "band_min_mhz",
    "band_max_mhz",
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
    "rank",
    "ndof",
    "n_groups",
    "information_fraction",
    "signal_fg_multiple_correlation",
    "signal_nuisance_correlation_max_abs",
    "condition_number_proxy",
]


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def row_from_fit(
    projector: GroupedForegroundGLS,
    fit,
    sweep: str,
    template_name: str,
    band: tuple[float, float],
    run_type: str,
    injected: float,
) -> dict[str, object]:
    bias = fit.amplitude - injected
    return {
        "sweep": sweep,
        "template_name": template_name,
        "model_order": projector.model_order,
        "coefficient_granularity": projector.coefficient_granularity,
        "band_min_mhz": band[0],
        "band_max_mhz": band[1],
        "run_type": run_type,
        "seed": 0,
        "A_inj": injected,
        "A_hat": fit.amplitude,
        "sigma_A": fit.sigma_amplitude,
        "bias": bias,
        "bias_over_sigma": bias / fit.sigma_amplitude,
        "chi2": fit.chi2,
        "chi2_red": fit.chi2_reduced,
        "residual_rms_K": fit.residual_rms_k,
        "rank": fit.rank,
        "ndof": fit.ndof,
        "n_groups": projector.n_groups,
        "information_fraction": projector.information_fraction,
        "signal_fg_multiple_correlation": projector.multiple_correlation,
        "signal_nuisance_correlation_max_abs": projector.signal_nuisance_correlation_max_abs,
        "condition_number_proxy": projector.condition_number_proxy,
    }


def rows_from_mc(
    projector: GroupedForegroundGLS,
    simulation: dict[str, np.ndarray],
    deterministic_amplitude: float,
    deterministic_chi2: float,
    seeds: np.ndarray,
    sweep: str,
    template_name: str,
    band: tuple[float, float],
    run_type: str,
    injected: float,
) -> list[dict[str, object]]:
    amplitudes = np.asarray(simulation["amplitude"], dtype=float) - float(simulation["deterministic_amplitude"]) + deterministic_amplitude
    chi2 = np.asarray(simulation["chi2"], dtype=float) - float(simulation.get("deterministic_chi2", 0.0)) + deterministic_chi2
    sigma_a = projector.sigma_amplitude
    return [
        {
            "sweep": sweep,
            "template_name": template_name,
            "model_order": projector.model_order,
            "coefficient_granularity": projector.coefficient_granularity,
            "band_min_mhz": band[0],
            "band_max_mhz": band[1],
            "run_type": run_type,
            "seed": int(seed),
            "A_inj": injected,
            "A_hat": float(amplitude),
            "sigma_A": sigma_a,
            "bias": float(amplitude - injected),
            "bias_over_sigma": float((amplitude - injected) / sigma_a),
            "chi2": float(value_chi2),
            "chi2_red": float(value_chi2 / projector.ndof),
            "residual_rms_K": float("nan"),
            "rank": projector.rank,
            "ndof": projector.ndof,
            "n_groups": projector.n_groups,
            "information_fraction": projector.information_fraction,
            "signal_fg_multiple_correlation": projector.multiple_correlation,
            "signal_nuisance_correlation_max_abs": projector.signal_nuisance_correlation_max_abs,
            "condition_number_proxy": projector.condition_number_proxy,
        }
        for seed, amplitude, value_chi2 in zip(seeds, amplitudes, chi2)
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS)
        writer.writeheader()
        writer.writerows({column: row[column] for column in RUN_COLUMNS} for row in rows)


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    keys = (
        "sweep",
        "template_name",
        "model_order",
        "coefficient_granularity",
        "band_min_mhz",
        "band_max_mhz",
        "run_type",
    )
    for row in rows:
        if int(row["seed"]) == 0:
            continue
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for group_key, values in groups.items():
        amplitudes = np.asarray([float(value["A_hat"]) for value in values])
        injected = float(values[0]["A_inj"])
        sigma_a = float(values[0]["sigma_A"])
        pulls = (amplitudes - injected) / sigma_a
        entry = {key: value for key, value in zip(keys, group_key)}
        entry.update(
            {
                "n": len(values),
                "A_inj": injected,
                "mean_A_hat": float(np.mean(amplitudes)),
                "std_A_hat": float(np.std(amplitudes, ddof=1)),
                "sigma_A": sigma_a,
                "mean_bias": float(np.mean(amplitudes - injected)),
                "mean_pull": float(np.mean(pulls)),
                "std_pull": float(np.std(pulls, ddof=1)),
                "coverage_68": float(np.mean(np.abs(pulls) <= 1.0)),
                "coverage_95": float(np.mean(np.abs(pulls) <= 1.959963984540054)),
                "mean_chi2_red": float(np.mean([float(value["chi2_red"]) for value in values])),
                "information_fraction": float(values[0]["information_fraction"]),
                "signal_fg_multiple_correlation": float(values[0]["signal_fg_multiple_correlation"]),
                "condition_number_proxy": float(values[0]["condition_number_proxy"]),
            }
        )
        output.append(entry)
    return output


def write_aggregate_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def subset_components(
    components: dict[str, np.ndarray],
    template_signal: np.ndarray,
    band: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    selected = (frequencies >= band[0]) & (frequencies <= band[1])
    if np.count_nonzero(selected) < 8:
        raise RuntimeError(f"Band {band} contains too few channels")
    return (
        frequencies[selected],
        np.asarray(components["T_bg_K"][:, selected, :], dtype=float),
        np.asarray(components["sigma_T_K"][:, selected, :], dtype=float),
        np.asarray(components["valid_mask"][:, selected, :], dtype=bool),
        np.asarray(template_signal[selected], dtype=float),
    )


def run_projector_cases(
    projector: GroupedForegroundGLS,
    foreground: np.ndarray,
    signal: np.ndarray,
    seeds: np.ndarray,
    sweep: str,
    template_name: str,
    band: tuple[float, float],
) -> list[dict[str, object]]:
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)
    fit_bg = projector.fit(foreground)
    fit_injected = projector.fit(foreground + signal_cube)
    rows = [
        row_from_fit(projector, fit_bg, sweep, template_name, band, "bg_only", 0.0),
        row_from_fit(projector, fit_injected, sweep, template_name, band, "bg_eor", 1.0),
    ]
    simulation = projector.simulate_noise(foreground + signal_cube, seeds)
    simulation["deterministic_chi2"] = np.asarray(fit_injected.chi2)
    rows.extend(
        rows_from_mc(
            projector,
            simulation,
            fit_injected.amplitude,
            fit_injected.chi2,
            seeds,
            sweep,
            template_name,
            band,
            "bg_eor_noise",
            1.0,
        )
    )
    rows.extend(
        rows_from_mc(
            projector,
            simulation,
            fit_bg.amplitude,
            fit_bg.chi2,
            seeds,
            sweep,
            template_name,
            band,
            "bg_noise",
            0.0,
        )
    )
    return rows


def plot_a1(path: Path, aggregates: list[dict[str, object]]) -> None:
    selected = [
        row
        for row in aggregates
        if row["template_name"] == "globalemu_standard" and row["run_type"] == "bg_eor_noise"
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)
    x = np.arange(len(MODEL_ORDERS))
    for granularity in GRANULARITIES:
        values = [next(row for row in selected if row["model_order"] == order and row["coefficient_granularity"] == granularity) for order in MODEL_ORDERS]
        axes[0].plot(x, [float(row["sigma_A"]) for row in values], marker="o", label=granularity)
        axes[1].plot(x, [float(row["signal_fg_multiple_correlation"]) for row in values], marker="o", label=granularity)
    axes[0].set_ylabel(r"$\sigma_A$")
    axes[1].set_ylabel("Signal–foreground multiple correlation")
    for axis in axes:
        axis.set_xticks(x, MODEL_ORDERS)
        axis.set_xlabel("Foreground model order")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_a3(path: Path, aggregates: list[dict[str, object]]) -> None:
    selected = [row for row in aggregates if row["run_type"] == "bg_eor_noise"]
    labels = [f"{low:g}–{high:g}" for low, high in FIT_BANDS]
    x = np.arange(len(FIT_BANDS))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=180)
    for order in MODEL_ORDERS:
        values = [
            next(
                row
                for row in selected
                if row["model_order"] == order
                and float(row["band_min_mhz"]) == band[0]
                and float(row["band_max_mhz"]) == band[1]
            )
            for band in FIT_BANDS
        ]
        axes[0].plot(x, [float(row["sigma_A"]) for row in values], marker="o", label=order)
        axes[1].plot(x, [float(row["information_fraction"]) for row in values], marker="o", label=order)
    axes[0].set_ylabel(r"$\sigma_A$")
    axes[1].set_ylabel("Signal information retained after foreground fit")
    for axis in axes:
        axis.set_xticks(x, labels, rotation=25)
        axis.set_xlabel("Fitting band (MHz)")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--template-dir", type=Path, default=DEFAULT_TEMPLATE_DIR)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--screen-seeds", type=int, default=20)
    parser.add_argument("--key-seeds", type=int, default=500)
    parser.add_argument("--band-seeds", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    figures_dir = args.out_root / "09_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    a1_runs_path = args.out_root / "a1_foreground_model_runs.csv"
    if a1_runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {a1_runs_path}; pass --overwrite")

    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies_full = np.asarray(components["selected_freqs_mhz"], dtype=float)
    _, templates = load_template_suite(args.template_dir, frequencies_full)
    screen_seeds = np.arange(args.seed_start, args.seed_start + args.screen_seeds, dtype=int)
    key_seeds = np.arange(args.seed_start, args.seed_start + args.key_seeds, dtype=int)
    band_seeds = np.arange(args.seed_start, args.seed_start + args.band_seeds, dtype=int)

    a1_rows: list[dict[str, object]] = []
    for template in templates:
        frequencies, foreground, sigma, valid, signal = subset_components(
            components, template["signal_K"], (50, 100)
        )
        for model_order in MODEL_ORDERS:
            for granularity in GRANULARITIES:
                seeds = key_seeds if (model_order, granularity) in KEY_CONFIGURATIONS else screen_seeds
                projector = GroupedForegroundGLS(
                    foreground,
                    signal,
                    sigma,
                    valid,
                    frequencies,
                    model_order=model_order,
                    coefficient_granularity=granularity,
                )
                a1_rows.extend(
                    run_projector_cases(
                        projector,
                        foreground,
                        signal,
                        seeds,
                        "A1_foreground_model",
                        template["name"],
                        (50, 100),
                    )
                )
                print(f"[A1] {template['name']} {model_order}-{granularity} N={seeds.size}", flush=True)
    a1_aggregates = aggregate_rows(a1_rows)
    write_csv(a1_runs_path, a1_rows)
    write_aggregate_csv(args.out_root / "a1_foreground_model_aggregate.csv", a1_aggregates)
    plot_a1(figures_dir / "a1_foreground_model_choices.png", a1_aggregates)

    standard = next(template for template in templates if template["name"] == "globalemu_standard")
    a3_rows: list[dict[str, object]] = []
    for band in FIT_BANDS:
        frequencies, foreground, sigma, valid, signal = subset_components(
            components, standard["signal_K"], band
        )
        for model_order in MODEL_ORDERS:
            projector = GroupedForegroundGLS(
                foreground,
                signal,
                sigma,
                valid,
                frequencies,
                model_order=model_order,
                coefficient_granularity="G",
            )
            a3_rows.extend(
                run_projector_cases(
                    projector,
                    foreground,
                    signal,
                    band_seeds,
                    "A3_fit_band",
                    standard["name"],
                    band,
                )
            )
            print(f"[A3] band={band} {model_order}-G N={band_seeds.size}", flush=True)
    a3_aggregates = aggregate_rows(a3_rows)
    write_csv(args.out_root / "a3_fit_band_runs.csv", a3_rows)
    write_aggregate_csv(args.out_root / "a3_fit_band_aggregate.csv", a3_aggregates)
    plot_a3(figures_dir / "a3_fit_band_choices.png", a3_aggregates)

    manifest: dict[str, Any] = {
        "schema": "formal_analysis_choice_sweeps_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "template_dir": str(args.template_dir.resolve()),
        "foreground_definition": "F0 * log(nu/nu_pivot)^m for m=0..model_order",
        "coefficient_granularities": {
            "G": "one coefficient per mode across all time and polarisation cells",
            "P": "one coefficient per mode and polarisation",
            "L4": "one coefficient per mode in each of four LST bins, shared by polarisation",
            "L8": "one coefficient per mode in each of eight LST bins, shared by polarisation",
            "T": "one coefficient per mode and time sample, shared by polarisation",
            "L8-P": "one coefficient per mode, eight LST bins, and polarisation",
        },
        "a1": {
            "model_orders": list(MODEL_ORDERS),
            "granularities": list(GRANULARITIES),
            "screen_seeds": args.screen_seeds,
            "key_seeds": args.key_seeds,
            "key_configurations": sorted([list(value) for value in KEY_CONFIGURATIONS]),
            "templates": [template["name"] for template in templates],
            "runs_csv": str(a1_runs_path.resolve()),
        },
        "a3": {
            "bands_mhz": [list(band) for band in FIT_BANDS],
            "model_orders": list(MODEL_ORDERS),
            "granularity": "G",
            "template": standard["name"],
            "n_seeds": args.band_seeds,
            "runs_csv": str((args.out_root / "a3_fit_band_runs.csv").resolve()),
        },
        "solver": "grouped noise-whitened SVD plus exact Schur projection of one global signal amplitude",
        "noise": "independent Gaussian reduced-temperature noise; no noisy visibility files written",
        "condition_number_proxy_definition": "max(local scaled foreground-block condition, inverse sqrt retained signal-information fraction)",
    }
    manifest_path = args.out_root / "analysis_choice_sweeps_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

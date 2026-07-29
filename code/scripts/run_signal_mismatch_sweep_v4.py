#!/usr/bin/env python3
"""Run fixed flattened-Gaussian signal-shape mismatch experiments."""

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

from robustness_gls_v4 import GroupedForegroundGLS
from run_matched_validation_v3 import DEFAULT_COMPONENTS, load_npz, validate_components
from program_paths import WORK_ROOT


DEFAULT_OUT_ROOT = WORK_ROOT / "signal_mismatch"
FIDUCIAL_CENTER_MHZ = 78.3
FIDUCIAL_WIDTH_MHZ = 20.7
FIDUCIAL_TAU = 7.0
FIDUCIAL_DEPTH_MK = 150.0
CENTER_SHIFTS_MHZ = (-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0)
WIDTH_FACTORS = (0.6, 0.8, 1.0, 1.2, 1.5)
TAU_VALUES = (2.0, 4.0, 7.0, 10.0, 20.0)
DEPTHS_MK = (50.0, 100.0, 150.0, 300.0, 520.0)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def flattened_gaussian_unit(
    frequencies_mhz: np.ndarray,
    center_mhz: float,
    width_mhz: float,
    tau: float,
) -> np.ndarray:
    frequencies = np.asarray(frequencies_mhz, dtype=float)
    if width_mhz <= 0 or tau <= 0:
        raise ValueError("Flattened-Gaussian width and tau must be positive")
    log_term = np.log(-np.log((1.0 + np.exp(-tau)) / 2.0) / tau)
    exponent = 4.0 * np.square((frequencies - center_mhz) / width_mhz) * log_term
    return -(1.0 - np.exp(-tau * np.exp(exponent))) / (1.0 - np.exp(-tau))


def truth_configurations() -> list[dict[str, float | str]]:
    configs: list[dict[str, float | str]] = []
    for depth in DEPTHS_MK:
        for shift in CENTER_SHIFTS_MHZ:
            for width_factor in WIDTH_FACTORS:
                configs.append(
                    {
                        "family": "center_width_grid",
                        "center_shift_mhz": shift,
                        "center_mhz": FIDUCIAL_CENTER_MHZ + shift,
                        "width_factor": width_factor,
                        "width_mhz": FIDUCIAL_WIDTH_MHZ * width_factor,
                        "tau": FIDUCIAL_TAU,
                        "depth_mk": depth,
                    }
                )
    for tau in TAU_VALUES:
        configs.append(
            {
                "family": "tau_sweep",
                "center_shift_mhz": 0.0,
                "center_mhz": FIDUCIAL_CENTER_MHZ,
                "width_factor": 1.0,
                "width_mhz": FIDUCIAL_WIDTH_MHZ,
                "tau": tau,
                "depth_mk": FIDUCIAL_DEPTH_MK,
            }
        )
    configs.append(
        {
            "family": "null",
            "center_shift_mhz": 0.0,
            "center_mhz": FIDUCIAL_CENTER_MHZ,
            "width_factor": 1.0,
            "width_mhz": FIDUCIAL_WIDTH_MHZ,
            "tau": FIDUCIAL_TAU,
            "depth_mk": 0.0,
        }
    )
    unique = []
    seen = set()
    for config in configs:
        key = tuple(config.values())
        if key not in seen:
            unique.append(config)
            seen.add(key)
    return unique


def noise_seed_count(config: dict[str, float | str], screen: int, boundary: int) -> int:
    if config["family"] == "null":
        return boundary
    if config["family"] == "tau_sweep":
        return screen
    shift = float(config["center_shift_mhz"])
    width = float(config["width_factor"])
    depth = float(config["depth_mk"])
    if depth == FIDUCIAL_DEPTH_MK and shift in {-5.0, 0.0, 5.0} and width in {0.8, 1.0, 1.2}:
        return boundary
    if shift == 0.0 and width == 1.0:
        return boundary
    return screen


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = (
        "truth_family",
        "model_order",
        "center_shift_mhz",
        "center_true_mhz",
        "width_factor",
        "width_true_mhz",
        "tau_true",
        "depth_true_mk",
    )
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        if int(row["seed"]) > 0:
            groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for key, values in groups.items():
        amplitudes = np.asarray([float(value["A_projection_hat"]) for value in values])
        depth_hat = np.asarray([float(value["projected_depth_hat_mk"]) for value in values])
        delta_chi2 = np.asarray([float(value["delta_chi2_vs_true_template"]) for value in values])
        entry = {name: value for name, value in zip(keys, key)}
        entry.update(
            {
                "n": len(values),
                "sigma_A_projection": float(values[0]["sigma_A_projection"]),
                "mean_A_projection_hat": float(np.mean(amplitudes)),
                "std_A_projection_hat": float(np.std(amplitudes, ddof=1)),
                "mean_projected_depth_hat_mk": float(np.mean(depth_hat)),
                "std_projected_depth_hat_mk": float(np.std(depth_hat, ddof=1)),
                "mean_delta_chi2_vs_true_template": float(np.mean(delta_chi2)),
                "median_delta_chi2_vs_true_template": float(np.median(delta_chi2)),
                "mean_waveform_rmse_mk": float(
                    np.mean([float(value["waveform_rmse_mk"]) for value in values])
                ),
                "mean_projection_offset_over_sigma": float(
                    np.mean([float(value["projection_offset_over_sigma"]) for value in values])
                ),
                "mean_detection_snr": float(
                    np.mean([float(value["detection_snr"]) for value in values])
                ),
            }
        )
        output.append(entry)
    return output


def make_heatmaps(path: Path, deterministic_rows: list[dict[str, object]]) -> None:
    rows = [
        row
        for row in deterministic_rows
        if row["truth_family"] == "center_width_grid"
        and row["model_order"] == "M0"
        and float(row["depth_true_mk"]) == FIDUCIAL_DEPTH_MK
    ]
    amplitude = np.empty((len(WIDTH_FACTORS), len(CENTER_SHIFTS_MHZ)))
    delta_chi2 = np.empty_like(amplitude)
    waveform = np.empty_like(amplitude)
    for iw, width in enumerate(WIDTH_FACTORS):
        for ic, shift in enumerate(CENTER_SHIFTS_MHZ):
            row = next(
                value
                for value in rows
                if float(value["width_factor"]) == width
                and float(value["center_shift_mhz"]) == shift
            )
            amplitude[iw, ic] = float(row["A_projection_hat"])
            delta_chi2[iw, ic] = float(row["delta_chi2_vs_true_template"])
            waveform[iw, ic] = float(row["waveform_rmse_mk"])
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=180)
    arrays = (amplitude, delta_chi2, waveform)
    labels = (r"Projected $\widehat A$", r"$\Delta\chi^2$ vs true template", "Waveform RMSE (mK)")
    cmaps = ("coolwarm", "magma", "viridis")
    for axis, values, label, cmap in zip(axes, arrays, labels, cmaps):
        image = axis.imshow(
            values,
            origin="lower",
            aspect="auto",
            extent=(min(CENTER_SHIFTS_MHZ), max(CENTER_SHIFTS_MHZ), min(WIDTH_FACTORS), max(WIDTH_FACTORS)),
            cmap=cmap,
        )
        fig.colorbar(image, ax=axis, pad=0.02, label=label)
        axis.set_xlabel(r"True centre shift $\Delta\nu_0$ (MHz)")
        axis.set_ylabel(r"True width ratio $w_{\rm true}/w_{\rm fid}$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--screen-seeds", type=int, default=20)
    parser.add_argument("--boundary-seeds", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "b1_signal_mismatch_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    analysis_template = (
        FIDUCIAL_DEPTH_MK
        / 1000.0
        * flattened_gaussian_unit(
            frequencies, FIDUCIAL_CENTER_MHZ, FIDUCIAL_WIDTH_MHZ, FIDUCIAL_TAU
        )
    )
    configs = truth_configurations()
    all_rows: list[dict[str, object]] = []
    for model_order in ("M0", "M1"):
        analysis_projector = GroupedForegroundGLS(
            foreground,
            analysis_template,
            sigma,
            valid,
            frequencies,
            model_order=model_order,
            coefficient_granularity="G",
        )
        for index, config in enumerate(configs):
            truth_unit = flattened_gaussian_unit(
                frequencies,
                float(config["center_mhz"]),
                float(config["width_mhz"]),
                float(config["tau"]),
            )
            truth_signal = float(config["depth_mk"]) / 1000.0 * truth_unit
            truth_cube = np.broadcast_to(truth_signal[None, :, None], foreground.shape)
            data = foreground + truth_cube
            fixed_fit = analysis_projector.fit(data)
            if float(config["depth_mk"]) > 0:
                true_projector = GroupedForegroundGLS(
                    foreground,
                    truth_signal,
                    sigma,
                    valid,
                    frequencies,
                    model_order=model_order,
                    coefficient_granularity="G",
                )
            else:
                true_projector = analysis_projector
            true_fit = true_projector.fit(data)
            depth_ratio = float(config["depth_mk"]) / FIDUCIAL_DEPTH_MK
            waveform_rmse = float(
                1000.0 * np.sqrt(np.mean(np.square(fixed_fit.amplitude * analysis_template - truth_signal)))
            )
            common = {
                "truth_family": config["family"],
                "model_order": model_order,
                "coefficient_granularity": "G",
                "center_shift_mhz": config["center_shift_mhz"],
                "center_true_mhz": config["center_mhz"],
                "width_factor": config["width_factor"],
                "width_true_mhz": config["width_mhz"],
                "tau_true": config["tau"],
                "depth_true_mk": config["depth_mk"],
                "depth_ratio_to_analysis_template": depth_ratio,
                "sigma_A_projection": analysis_projector.sigma_amplitude,
                "sigma_A_true_template": true_projector.sigma_amplitude,
            }

            def make_row(
                seed: int,
                amplitude: float,
                chi2_fixed: float,
                chi2_true: float,
            ) -> dict[str, object]:
                projected_depth = FIDUCIAL_DEPTH_MK * amplitude
                return {
                    **common,
                    "seed": seed,
                    "A_projection_hat": amplitude,
                    "projected_depth_hat_mk": projected_depth,
                    "projection_offset_from_depth_ratio": amplitude - depth_ratio,
                    "projection_offset_over_sigma": (
                        amplitude - depth_ratio
                    )
                    / analysis_projector.sigma_amplitude,
                    "detection_snr": amplitude / analysis_projector.sigma_amplitude,
                    "chi2_fixed_template": chi2_fixed,
                    "chi2_true_template": chi2_true,
                    "delta_chi2_vs_true_template": chi2_fixed - chi2_true,
                    "waveform_rmse_mk": float(
                        1000.0
                        * np.sqrt(
                            np.mean(np.square(amplitude * analysis_template - truth_signal))
                        )
                    ),
                }

            all_rows.append(make_row(0, fixed_fit.amplitude, fixed_fit.chi2, true_fit.chi2))
            n_noise = noise_seed_count(config, args.screen_seeds, args.boundary_seeds)
            seeds = np.arange(args.seed_start, args.seed_start + n_noise, dtype=int)
            fixed_mc = analysis_projector.simulate_noise(data, seeds)
            true_mc = true_projector.simulate_noise(data, seeds)
            for seed, amplitude, chi2_fixed, chi2_true in zip(
                seeds,
                fixed_mc["amplitude"],
                fixed_mc["chi2"],
                true_mc["chi2"],
            ):
                all_rows.append(
                    make_row(int(seed), float(amplitude), float(chi2_fixed), float(chi2_true))
                )
            if (index + 1) % 25 == 0 or index + 1 == len(configs):
                print(f"[B1] {model_order} {index + 1}/{len(configs)} truth configurations", flush=True)

    write_csv(runs_path, all_rows)
    aggregate_rows = aggregate(all_rows)
    write_csv(args.out_root / "b1_signal_mismatch_aggregate.csv", aggregate_rows)
    deterministic = [row for row in all_rows if int(row["seed"]) == 0]
    make_heatmaps(args.out_root / "b1_center_width_heatmaps.png", deterministic)
    manifest = {
        "schema": "formal_signal_mismatch_sweep_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "analysis_template": {
            "family": "flattened_gaussian",
            "center_mhz": FIDUCIAL_CENTER_MHZ,
            "width_mhz": FIDUCIAL_WIDTH_MHZ,
            "tau": FIDUCIAL_TAU,
            "depth_mk": FIDUCIAL_DEPTH_MK,
            "amplitude_interpretation": "dimensionless projection onto this fixed 150 mK template",
        },
        "truth_grid": {
            "center_shifts_mhz": list(CENTER_SHIFTS_MHZ),
            "width_factors": list(WIDTH_FACTORS),
            "tau_values": list(TAU_VALUES),
            "depths_mk": list(DEPTHS_MK),
        },
        "model_orders": ["M0", "M1"],
        "coefficient_granularity": "G",
        "screen_seeds": args.screen_seeds,
        "boundary_seeds": args.boundary_seeds,
        "interpretation_warning": (
            "Under shape mismatch A_projection_hat is a weighted projection onto the fixed "
            "analysis template and is not the true physical absorption amplitude."
        ),
        "runs_csv": str(runs_path.resolve()),
        "aggregate_csv": str((args.out_root / "b1_signal_mismatch_aggregate.csv").resolve()),
        "figure": str((args.out_root / "b1_center_width_heatmaps.png").resolve()),
    }
    manifest_path = args.out_root / "b1_signal_mismatch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

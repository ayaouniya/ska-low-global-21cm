#!/usr/bin/env python3
"""Controlled foreground mismatch sweeps based on the single GSM2016 truth cube."""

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
from run_matched_validation_v3 import DEFAULT_COMPONENTS, DEFAULT_TEMPLATE_DIR, load_npz, validate_components
from program_paths import WORK_ROOT


DEFAULT_OUT_ROOT = WORK_ROOT / "foreground_mismatch"
MISMATCH_AMPLITUDES = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_standard_template(frequencies_mhz: np.ndarray) -> np.ndarray:
    data = load_npz(DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz")
    return np.interp(frequencies_mhz, data["freq_mhz"], data["signal_K"])


def mismatch_multiplier(
    shape: tuple[int, int, int],
    frequencies_mhz: np.ndarray,
    family: str,
    amplitude: float,
) -> np.ndarray:
    nt, _, npol = shape
    x = np.log(frequencies_mhz / 75.0)[None, :, None]
    if family == "UNIFORM-TILT":
        exponent = amplitude * x
    elif family == "UNIFORM-CURVATURE":
        exponent = amplitude * x**2
    elif family == "TIME-TILT":
        hours = np.arange(nt)[:, None, None] * 240.0 / 3600.0
        exponent = amplitude * np.cos(2.0 * np.pi * hours / 24.0) * x
    elif family == "POL-TILT":
        if npol != 2:
            raise ValueError("POL-TILT expects the XX/YY two-polarisation reduction")
        signs = np.asarray([-1.0, 1.0])[None, None, :]
        exponent = amplitude * signs * x
    else:
        raise ValueError(f"Unknown foreground mismatch family {family}")
    return np.exp(np.broadcast_to(exponent, shape))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path: Path, rows: list[dict[str, object]]) -> None:
    families = ("UNIFORM-TILT", "UNIFORM-CURVATURE", "TIME-TILT", "POL-TILT")
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), dpi=180)
    for axis, family in zip(axes.ravel(), families):
        exact = [
            row for row in rows
            if row["mismatch_family"] == family and row["run_type"] == "foreground_signal"
        ]
        configurations = sorted({(row["model_order"], row["coefficient_granularity"]) for row in exact})
        for order, granularity in configurations:
            values = sorted(
                [row for row in exact if row["model_order"] == order and row["coefficient_granularity"] == granularity],
                key=lambda row: float(row["mismatch_amplitude"]),
            )
            axis.plot(
                [float(row["mismatch_amplitude"]) for row in values],
                [abs(float(row["bias_over_sigma"])) for row in values],
                marker="o",
                label=f"{order}-{granularity}",
            )
        axis.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
        axis.set_xscale("symlog", linthresh=1e-4)
        axis.set_yscale("log")
        axis.set_title(family)
        axis.set_xlabel("Controlled exponent amplitude")
        axis.set_ylabel(r"$|\Delta A|/\sigma_A$")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--screen-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "controlled_foreground_mismatch_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")

    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground_model = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    signal = load_standard_template(frequencies)
    signal_cube = np.broadcast_to(signal[None, :, None], foreground_model.shape)
    configurations = {
        "UNIFORM-TILT": (("M0", "G"), ("M1", "G"), ("M2", "G"), ("M3", "G")),
        "UNIFORM-CURVATURE": (("M0", "G"), ("M1", "G"), ("M2", "G"), ("M3", "G")),
        "TIME-TILT": (("M1", "G"), ("M1", "L4"), ("M1", "L8"), ("M1", "T")),
        "POL-TILT": (("M1", "G"), ("M1", "P")),
    }
    projectors = {
        config: GroupedForegroundGLS(
            foreground_model, signal, sigma, valid, frequencies, config[0], config[1]
        )
        for values in configurations.values() for config in values
    }
    seeds = np.arange(args.seed_start, args.seed_start + args.screen_seeds, dtype=int)

    rows: list[dict[str, object]] = []
    for family, family_configurations in configurations.items():
        for amplitude in MISMATCH_AMPLITUDES:
            multiplier = mismatch_multiplier(foreground_model.shape, frequencies, family, amplitude)
            foreground_truth = foreground_model * multiplier
            for order, granularity in family_configurations:
                projector = projectors[(order, granularity)]
                metadata = {
                    "mismatch_family": family,
                    "mismatch_amplitude": amplitude,
                    "model_order": order,
                    "coefficient_granularity": granularity,
                }
                for run_type, injected, data in (
                    ("foreground_only", 0.0, foreground_truth),
                    ("foreground_signal", 1.0, foreground_truth + signal_cube),
                ):
                    fit = projector.fit(data)
                    rows.append(
                        {
                            **metadata,
                            "run_type": run_type,
                            "seed": 0,
                            "A_inj": injected,
                            "A_hat": fit.amplitude,
                            "sigma_A": fit.sigma_amplitude,
                            "bias": fit.amplitude - injected,
                            "bias_over_sigma": (fit.amplitude - injected) / fit.sigma_amplitude,
                            "chi2_red": fit.chi2_reduced,
                            "residual_rms_K": fit.residual_rms_k,
                            "condition_number": projector.condition_number_proxy,
                        }
                    )
                simulation = projector.simulate_noise(foreground_truth + signal_cube, seeds)
                for seed, a_hat, chi2_red in zip(seeds, simulation["amplitude"], simulation["chi2_reduced"]):
                    rows.append(
                        {
                            **metadata,
                            "run_type": "foreground_signal_noise",
                            "seed": int(seed),
                            "A_inj": 1.0,
                            "A_hat": float(a_hat),
                            "sigma_A": projector.sigma_amplitude,
                            "bias": float(a_hat - 1.0),
                            "bias_over_sigma": float((a_hat - 1.0) / projector.sigma_amplitude),
                            "chi2_red": float(chi2_red),
                            "residual_rms_K": float("nan"),
                            "condition_number": projector.condition_number_proxy,
                        }
                    )
        print(f"[C] mismatch family={family}", flush=True)

    write_csv(runs_path, rows)
    figure_path = args.out_root / "controlled_foreground_mismatch_tolerance.png"
    plot_results(figure_path, rows)
    manifest = {
        "schema": "formal_controlled_foreground_mismatch_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "foreground_truth_source": "the single formal GSM2016 reduced foreground cube",
        "families": {
            "UNIFORM-TILT": "F_truth=F_GSM exp[delta_beta ln(nu/75 MHz)]",
            "UNIFORM-CURVATURE": "F_truth=F_GSM exp[c ln(nu/75 MHz)^2]",
            "TIME-TILT": "F_truth=F_GSM exp[delta_beta cos(2 pi t/24h) ln(nu/75 MHz)]",
            "POL-TILT": "F_truth=F_GSM exp[+/- delta_beta ln(nu/75 MHz)] for XX/YY",
        },
        "mismatch_amplitudes": list(MISMATCH_AMPLITUDES),
        "configurations": {key: [list(value) for value in values] for key, values in configurations.items()},
        "screen_noise_seeds": args.screen_seeds,
        "scope_warning": (
            "This is a controlled spectral-morphology mismatch test using one GSM2016 sky, "
            "not a training-set or independent-sky validation."
        ),
        "runs_csv": str(runs_path.resolve()),
        "figure": str(figure_path.resolve()),
    }
    manifest_path = args.out_root / "controlled_foreground_mismatch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run common bandpass-ripple and temporal gain-drift tolerance sweeps."""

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


DEFAULT_OUT_ROOT = WORK_ROOT / "gain_systematics"
RIPPLE_AMPLITUDES = (
    1e-8,
    3e-8,
    1e-7,
    3e-7,
    1e-6,
    3e-6,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
)
RIPPLE_PERIODS_MHZ = (2.0, 5.0, 10.0, 20.0, 40.0)
RIPPLE_PHASES = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
LINEAR_DRIFTS = (
    1e-8,
    3e-8,
    1e-7,
    3e-7,
    1e-6,
    3e-6,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
)
RANDOM_WALK_RMS = (1e-4, 1e-3, 1e-2)
CORRELATION_HOURS = (0.5, 2.0, 6.0, 24.0)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_standard_template(frequencies_mhz: np.ndarray) -> np.ndarray:
    data = load_npz(DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz")
    return np.interp(frequencies_mhz, data["freq_mhz"], data["signal_K"])


def pivot_normalised_ripple(
    frequencies_mhz: np.ndarray,
    period_mhz: float,
    phase: float,
    pivot_mhz: float = 75.0,
) -> np.ndarray:
    raw = np.cos(2.0 * np.pi * (frequencies_mhz - pivot_mhz) / period_mhz + phase) - np.cos(phase)
    maximum = float(np.max(np.abs(raw)))
    return raw / maximum if maximum > 0 else raw


def ar1_drift(nt: int, dt_hours: float, correlation_hours: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    phi = float(np.exp(-dt_hours / correlation_hours))
    innovation_scale = np.sqrt(1.0 - phi**2)
    values = np.empty(nt, dtype=float)
    values[0] = rng.standard_normal()
    for index in range(1, nt):
        values[index] = phi * values[index - 1] + innovation_scale * rng.standard_normal()
    values -= np.mean(values)
    rms = float(np.sqrt(np.mean(np.square(values))))
    return values / rms


def deterministic_rows(
    projector: GroupedForegroundGLS,
    foreground: np.ndarray,
    signal_cube: np.ndarray,
    visibility_multiplier: np.ndarray,
    metadata: dict[str, object],
) -> list[dict[str, object]]:
    rows = []
    for run_type, injected, sky in (
        ("foreground_only", 0.0, foreground),
        ("foreground_signal", 1.0, foreground + signal_cube),
    ):
        data = visibility_multiplier * sky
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
            }
        )
    return rows


def add_noise_rows(
    projector: GroupedForegroundGLS,
    deterministic_data: np.ndarray,
    injected: float,
    seeds: np.ndarray,
    metadata: dict[str, object],
) -> list[dict[str, object]]:
    simulation = projector.simulate_noise(deterministic_data, seeds)
    return [
        {
            **metadata,
            "run_type": "foreground_signal_noise",
            "seed": int(seed),
            "A_inj": injected,
            "A_hat": float(amplitude),
            "sigma_A": projector.sigma_amplitude,
            "bias": float(amplitude - injected),
            "bias_over_sigma": float((amplitude - injected) / projector.sigma_amplitude),
            "chi2_red": float(chi2_red),
            "residual_rms_K": float("nan"),
        }
        for seed, amplitude, chi2_red in zip(
            seeds, simulation["amplitude"], simulation["chi2_reduced"]
        )
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_ripple(path: Path, rows: list[dict[str, object]]) -> None:
    deterministic = [
        row
        for row in rows
        if int(row["seed"]) == 0 and row["run_type"] == "foreground_signal"
    ]
    values = np.empty((len(RIPPLE_AMPLITUDES), len(RIPPLE_PERIODS_MHZ)))
    for ia, amplitude in enumerate(RIPPLE_AMPLITUDES):
        for ip, period in enumerate(RIPPLE_PERIODS_MHZ):
            subset = [
                abs(float(row["bias_over_sigma"]))
                for row in deterministic
                if float(row["voltage_gain_amplitude"]) == amplitude
                and float(row["period_mhz"]) == period
            ]
            values[ia, ip] = max(subset)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=180)
    image = ax.imshow(values, origin="lower", aspect="auto", cmap="magma")
    ax.set_xticks(np.arange(len(RIPPLE_PERIODS_MHZ)), [f"{value:g}" for value in RIPPLE_PERIODS_MHZ])
    ax.set_yticks(np.arange(len(RIPPLE_AMPLITUDES)), [f"{value:g}" for value in RIPPLE_AMPLITUDES])
    ax.set_xlabel("Ripple period (MHz)")
    ax.set_ylabel("Peak residual voltage-gain amplitude")
    fig.colorbar(image, ax=ax, label=r"Worst phase $|\Delta A|/\sigma_A$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_drift(path: Path, rows: list[dict[str, object]]) -> None:
    deterministic = [
        row
        for row in rows
        if int(row["seed"]) == 0
        and row["run_type"] == "foreground_signal"
        and row["drift_family"] == "linear"
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
    for granularity in ("G", "L4", "L8", "T"):
        values = sorted(
            [row for row in deterministic if row["coefficient_granularity"] == granularity],
            key=lambda row: float(row["total_voltage_change"]),
        )
        ax.plot(
            [float(row["total_voltage_change"]) for row in values],
            [abs(float(row["bias_over_sigma"])) for row in values],
            marker="o",
            label=granularity,
        )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("24 h total voltage-gain change")
    ax.set_ylabel(r"$|\Delta A|/\sigma_A$")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--screen-seeds", type=int, default=20)
    parser.add_argument("--boundary-seeds", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    ripple_path = args.out_root / "e1_common_gain_ripple_runs.csv"
    if ripple_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {ripple_path}; pass --overwrite")
    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    signal = load_standard_template(frequencies)
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)
    projector = GroupedForegroundGLS(foreground, signal, sigma, valid, frequencies, "M0", "G")
    screen_seeds = np.arange(args.seed_start, args.seed_start + args.screen_seeds, dtype=int)
    boundary_seeds = np.arange(args.seed_start, args.seed_start + args.boundary_seeds, dtype=int)

    ripple_rows: list[dict[str, object]] = []
    boundary_candidates = []
    for amplitude in RIPPLE_AMPLITUDES:
        for period in RIPPLE_PERIODS_MHZ:
            for phase_index, phase in enumerate(RIPPLE_PHASES):
                shape = pivot_normalised_ripple(frequencies, period, float(phase))
                voltage_gain = 1.0 + amplitude * shape
                multiplier = np.square(voltage_gain)[None, :, None]
                metadata = {
                    "systematic": "common_voltage_gain_ripple",
                    "voltage_gain_amplitude": amplitude,
                    "period_mhz": period,
                    "phase_index": phase_index,
                    "phase_rad": float(phase),
                    "pivot_mhz": 75.0,
                    "model_order": "M0",
                    "coefficient_granularity": "G",
                }
                exact = deterministic_rows(projector, foreground, signal_cube, multiplier, metadata)
                ripple_rows.extend(exact)
                injected_row = next(row for row in exact if row["run_type"] == "foreground_signal")
                boundary_candidates.append((abs(float(injected_row["bias_over_sigma"])), multiplier, metadata))
                ripple_rows.extend(
                    add_noise_rows(
                        projector,
                        multiplier * (foreground + signal_cube),
                        1.0,
                        screen_seeds,
                        metadata,
                    )
                )
        print(f"[E1] voltage amplitude={amplitude:g}", flush=True)

    selected_boundary_keys = set()
    for period in RIPPLE_PERIODS_MHZ:
        subset = [value for value in boundary_candidates if float(value[2]["period_mhz"]) == period]
        for target in (0.5, 1.0):
            _, multiplier, metadata = min(subset, key=lambda value: abs(value[0] - target))
            key = (metadata["voltage_gain_amplitude"], metadata["period_mhz"], metadata["phase_index"])
            if key in selected_boundary_keys:
                continue
            selected_boundary_keys.add(key)
            boundary_metadata = {**metadata, "systematic": "common_voltage_gain_ripple_boundary"}
            ripple_rows.extend(
                add_noise_rows(
                    projector,
                    multiplier * (foreground + signal_cube),
                    1.0,
                    boundary_seeds,
                    boundary_metadata,
                )
            )
    write_csv(ripple_path, ripple_rows)
    plot_ripple(args.out_root / "e1_common_gain_ripple_tolerance.png", ripple_rows)

    drift_rows: list[dict[str, object]] = []
    nt = foreground.shape[0]
    time_coordinate = np.linspace(-0.5, 0.5, nt)
    projectors = {
        granularity: GroupedForegroundGLS(
            foreground, signal, sigma, valid, frequencies, "M0", granularity
        )
        for granularity in ("G", "L4", "L8", "T")
    }
    for total_change in LINEAR_DRIFTS:
        voltage_gain = 1.0 + total_change * time_coordinate
        multiplier = np.square(voltage_gain)[:, None, None]
        for granularity, drift_projector in projectors.items():
            metadata = {
                "systematic": "common_temporal_gain_drift",
                "drift_family": "linear",
                "total_voltage_change": total_change,
                "voltage_gain_rms": float(np.std(voltage_gain - 1.0)),
                "correlation_hours": float("nan"),
                "drift_seed": 0,
                "model_order": "M0",
                "coefficient_granularity": granularity,
            }
            drift_rows.extend(
                deterministic_rows(drift_projector, foreground, signal_cube, multiplier, metadata)
            )
    for rms in RANDOM_WALK_RMS:
        for correlation_hours in CORRELATION_HOURS:
            for drift_seed in range(5):
                shape = ar1_drift(nt, 240.0 / 3600.0, correlation_hours, 7000 + drift_seed)
                voltage_gain = 1.0 + rms * shape
                multiplier = np.square(voltage_gain)[:, None, None]
                for granularity, drift_projector in projectors.items():
                    metadata = {
                        "systematic": "common_temporal_gain_drift",
                        "drift_family": "correlated_AR1",
                        "total_voltage_change": float("nan"),
                        "voltage_gain_rms": rms,
                        "correlation_hours": correlation_hours,
                        "drift_seed": drift_seed,
                        "model_order": "M0",
                        "coefficient_granularity": granularity,
                    }
                    drift_rows.extend(
                        deterministic_rows(
                            drift_projector, foreground, signal_cube, multiplier, metadata
                        )
                    )
        print(f"[E4] correlated drift RMS={rms:g}", flush=True)
    write_csv(args.out_root / "e4_temporal_gain_drift_runs.csv", drift_rows)
    plot_drift(args.out_root / "e4_temporal_gain_drift_tolerance.png", drift_rows)

    manifest = {
        "schema": "formal_gain_systematics_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "measurement_model": "V_obs=|1+delta_a(t,nu)|^2 V_true for a station-common real voltage gain",
        "ripple": {
            "amplitudes": list(RIPPLE_AMPLITUDES),
            "periods_mhz": list(RIPPLE_PERIODS_MHZ),
            "phases_rad": RIPPLE_PHASES.tolist(),
            "pivot_normalisation_mhz": 75.0,
            "screen_noise_seeds": args.screen_seeds,
            "boundary_noise_seeds": args.boundary_seeds,
        },
        "temporal_drift": {
            "linear_total_changes": list(LINEAR_DRIFTS),
            "random_walk_rms": list(RANDOM_WALK_RMS),
            "correlation_hours": list(CORRELATION_HOURS),
            "realisations_per_setting": 5,
            "coefficient_granularities": ["G", "L4", "L8", "T"],
        },
        "scope_warning": "This script treats station-common gain residuals; antenna-dependent gain errors require a separate visibility-level experiment.",
        "outputs": {
            "ripple_runs": str(ripple_path.resolve()),
            "drift_runs": str((args.out_root / "e4_temporal_gain_drift_runs.csv").resolve()),
        },
    }
    manifest_path = args.out_root / "gain_systematics_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

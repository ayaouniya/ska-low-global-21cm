#!/usr/bin/env python3
"""Run controlled additive visibility-crosstalk proxy sweeps.

This is a response-aware tolerance experiment, not an electromagnetic mutual-
coupling calculation.  Crosstalk is constructed on the actual OSKAR baseline
ordering and propagated through the same monopole estimator used for science.
"""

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

from reduce_with_eor_thermal_noise import DEFAULT_BEAM_VIS, DEFAULT_DAY_DIR
from robustness_gls_v4 import GroupedForegroundGLS
from run_correlated_noise_sweep_v4 import POL_INDICES, selected_kernel
from run_matched_validation_v3 import DEFAULT_COMPONENTS, DEFAULT_TEMPLATE_DIR, load_npz, validate_components
from program_paths import WORK_ROOT


DEFAULT_OUT_ROOT = WORK_ROOT / "crosstalk"
BASELINE_PATTERNS = ("UNIFORM", "SHORT-2M", "K-ALIGNED")
SPECTRAL_FAMILIES = ("CONST", "RIPPLE-5", "RIPPLE-10", "RIPPLE-20", "DELAY-10NS", "DELAY-50NS", "DELAY-100NS")
TIME_FAMILIES = ("STABLE", "DRIFT-6H")
TARGET_RMS_MK = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_standard_template(frequencies_mhz: np.ndarray) -> np.ndarray:
    data = load_npz(DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz")
    return np.interp(frequencies_mhz, data["freq_mhz"], data["signal_K"])


def spectral_factor(frequencies_mhz: np.ndarray, family: str) -> np.ndarray:
    if family == "CONST":
        return np.ones(frequencies_mhz.size, dtype=np.complex128)
    if family.startswith("RIPPLE-"):
        period_mhz = float(family.split("-")[1])
        return np.cos(2.0 * np.pi * (frequencies_mhz - 75.0) / period_mhz).astype(np.complex128)
    if family.startswith("DELAY-"):
        delay_ns = float(family.split("-")[1].removesuffix("NS"))
        return np.exp(2j * np.pi * frequencies_mhz * 1e6 * delay_ns * 1e-9)
    raise ValueError(f"Unknown spectral family {family}")


def time_factor(ntime: int, family: str, cadence_seconds: float = 240.0) -> np.ndarray:
    if family == "STABLE":
        return np.ones(ntime, dtype=float)
    if family == "DRIFT-6H":
        hours = np.arange(ntime) * cadence_seconds / 3600.0
        return 1.0 + 0.5 * np.cos(2.0 * np.pi * hours / 6.0)
    raise ValueError(f"Unknown time family {family}")


def compressed_crosstalk_shape(
    kernel: np.ndarray,
    masks: np.ndarray,
    baseline_length_m: np.ndarray,
    frequencies_mhz: np.ndarray,
    ntime: int,
    baseline_pattern: str,
    spectral_family: str,
    time_family: str,
) -> tuple[np.ndarray, float]:
    """Return compressed K/Jy shape and RMS baseline amplitude for unit scale."""

    spectrum = spectral_factor(frequencies_mhz, spectral_family)
    time_shape = time_factor(ntime, time_family)
    response = np.full((frequencies_mhz.size, len(POL_INDICES)), np.nan, dtype=float)
    selected_power = 0.0
    selected_count = 0
    for jf in range(frequencies_mhz.size):
        selected = masks[jf]
        if baseline_pattern == "UNIFORM":
            envelope = np.ones(np.count_nonzero(selected), dtype=float)
        elif baseline_pattern == "SHORT-2M":
            selected_length = baseline_length_m[selected]
            envelope = np.exp(-(selected_length - np.min(selected_length)) / 2.0)
        elif baseline_pattern == "K-ALIGNED":
            envelope = np.ones(np.count_nonzero(selected), dtype=float)
        else:
            raise ValueError(f"Unknown baseline pattern {baseline_pattern}")

        for jp, pol in enumerate(POL_INDICES):
            k = kernel[jf, selected, pol]
            if baseline_pattern == "K-ALIGNED":
                phase = np.divide(k, np.abs(k), out=np.zeros_like(k), where=np.abs(k) > 0)
                crosstalk = envelope * phase * spectrum[jf]
            else:
                crosstalk = envelope * spectrum[jf]
            denominator = float(np.sum(np.square(np.abs(k))))
            response[jf, jp] = float(np.real(np.sum(np.conjugate(k) * crosstalk)) / denominator)
            selected_power += float(np.sum(np.square(np.abs(crosstalk))))
            selected_count += int(crosstalk.size)

    cube = time_shape[:, None, None] * response[None, :, :]
    unit_visibility_rms_jy = float(np.sqrt(selected_power / selected_count) * np.sqrt(np.mean(time_shape**2)))
    return cube, unit_visibility_rms_jy


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_tolerance(path: Path, rows: list[dict[str, object]]) -> None:
    exact = [
        row for row in rows
        if row["run_type"] == "foreground_signal" and row["coefficient_granularity"] == "G"
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=180, sharey=True)
    colours = {"STABLE": "#2878b5", "DRIFT-6H": "#c23b22"}
    for axis, pattern in zip(axes, BASELINE_PATTERNS):
        for time_family in TIME_FAMILIES:
            values = []
            for target in TARGET_RMS_MK:
                subset = [
                    abs(float(row["bias_over_sigma"]))
                    for row in exact
                    if row["baseline_pattern"] == pattern
                    and row["time_family"] == time_family
                    and float(row["target_temperature_rms_mK"]) == target
                ]
                values.append(max(subset))
            axis.plot(TARGET_RMS_MK, values, marker="o", color=colours[time_family], label=time_family)
        axis.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(pattern)
        axis.set_xlabel("Compressed crosstalk RMS (mK)")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel(r"Worst spectral family $|\Delta A|/\sigma_A$")
    axes[-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--beam-vis", type=Path, default=Path(DEFAULT_BEAM_VIS))
    parser.add_argument("--day-dir", type=Path, default=Path(DEFAULT_DAY_DIR))
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--screen-seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "f2_crosstalk_proxy_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")

    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    signal = load_standard_template(frequencies)
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)
    kernel, masks, u_m, v_m = selected_kernel(args.beam_vis, args.day_dir, frequencies, args.rho_max)
    baseline_length_m = np.hypot(u_m, v_m)
    projectors = {
        granularity: GroupedForegroundGLS(foreground, signal, sigma, valid, frequencies, "M0", granularity)
        for granularity in ("G", "L8")
    }
    seeds = np.arange(args.seed_start, args.seed_start + args.screen_seeds, dtype=int)

    rows: list[dict[str, object]] = []
    for baseline_pattern in BASELINE_PATTERNS:
        for spectral_family in SPECTRAL_FAMILIES:
            for temporal_family in TIME_FAMILIES:
                raw_shape, unit_visibility_rms = compressed_crosstalk_shape(
                    kernel,
                    masks,
                    baseline_length_m,
                    frequencies,
                    foreground.shape[0],
                    baseline_pattern,
                    spectral_family,
                    temporal_family,
                )
                finite = valid & np.isfinite(raw_shape)
                raw_rms_k_per_jy = float(np.sqrt(np.mean(np.square(raw_shape[finite]))))
                if raw_rms_k_per_jy <= 1e-15:
                    raise RuntimeError(
                        f"Degenerate crosstalk response: {baseline_pattern}/{spectral_family}/{temporal_family}"
                    )
                for target_mk in TARGET_RMS_MK:
                    visibility_scale_jy = target_mk * 1e-3 / raw_rms_k_per_jy
                    crosstalk = visibility_scale_jy * raw_shape
                    metadata = {
                        "systematic": "controlled_additive_visibility_crosstalk_proxy",
                        "baseline_pattern": baseline_pattern,
                        "spectral_family": spectral_family,
                        "time_family": temporal_family,
                        "target_temperature_rms_mK": target_mk,
                        "realised_temperature_rms_mK": float(
                            1e3 * np.sqrt(np.mean(np.square(crosstalk[finite])))
                        ),
                        "visibility_scale_Jy": visibility_scale_jy,
                        "selected_visibility_rms_Jy": abs(visibility_scale_jy) * unit_visibility_rms,
                    }
                    for granularity, projector in projectors.items():
                        base_metadata = {**metadata, "model_order": "M0", "coefficient_granularity": granularity}
                        for run_type, injected, data in (
                            ("crosstalk_only", 0.0, crosstalk),
                            ("foreground_only", 0.0, foreground + crosstalk),
                            ("foreground_signal", 1.0, foreground + signal_cube + crosstalk),
                        ):
                            fit = projector.fit(data)
                            rows.append(
                                {
                                    **base_metadata,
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
                        simulation = projector.simulate_noise(foreground + signal_cube + crosstalk, seeds)
                        for seed, amplitude, chi2_red in zip(
                            seeds, simulation["amplitude"], simulation["chi2_reduced"]
                        ):
                            rows.append(
                                {
                                    **base_metadata,
                                    "run_type": "foreground_signal_noise",
                                    "seed": int(seed),
                                    "A_inj": 1.0,
                                    "A_hat": float(amplitude),
                                    "sigma_A": projector.sigma_amplitude,
                                    "bias": float(amplitude - 1.0),
                                    "bias_over_sigma": float((amplitude - 1.0) / projector.sigma_amplitude),
                                    "chi2_red": float(chi2_red),
                                    "residual_rms_K": float("nan"),
                                }
                            )
        print(f"[F2] baseline pattern={baseline_pattern}", flush=True)

    write_csv(runs_path, rows)
    plot_tolerance(args.out_root / "f2_crosstalk_proxy_tolerance.png", rows)
    manifest = {
        "schema": "formal_crosstalk_proxy_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "beam_vis": str(args.beam_vis.resolve()),
        "rho_max": args.rho_max,
        "baseline_patterns": list(BASELINE_PATTERNS),
        "spectral_families": list(SPECTRAL_FAMILIES),
        "time_families": list(TIME_FAMILIES),
        "target_compressed_temperature_rms_mK": list(TARGET_RMS_MK),
        "screen_noise_seeds": args.screen_seeds,
        "normalisation": (
            "Each baseline/spectral/time pattern is propagated through Re[K^H C]/(K^H K), "
            "then scaled to the requested RMS over fitted time-frequency-polarisation cells."
        ),
        "scope_warning": (
            "These are controlled additive crosstalk morphologies on the actual visibility geometry. "
            "They do not constitute an electromagnetic mutual-coupling simulation."
        ),
        "runs_csv": str(runs_path.resolve()),
        "figure": str((args.out_root / "f2_crosstalk_proxy_tolerance.png").resolve()),
    }
    manifest_path = args.out_root / "f2_crosstalk_proxy_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

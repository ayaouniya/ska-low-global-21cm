#!/usr/bin/env python3
"""Propagate common and shared-antenna visibility noise into the formal fit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reduce_with_eor_thermal_noise import DEFAULT_BEAM_VIS, DEFAULT_DAY_DIR
from robustness_gls_v4 import GroupedForegroundGLS
from run_matched_validation_v3 import DEFAULT_COMPONENTS, DEFAULT_TEMPLATE_DIR, load_npz, validate_components
from program_paths import SUPPORT_DIR, WORK_ROOT


OLD_PROCESS_DIR = SUPPORT_DIR
if str(OLD_PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_PROCESS_DIR))
import vis_reduction as vr  # noqa: E402


DEFAULT_OUT_ROOT = WORK_ROOT / "correlated_noise"
ETA_VALUES = (0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1)
POL_INDICES = (0, 3)
POL_LABELS = ("XX", "YY")


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_standard_template(frequencies_mhz: np.ndarray) -> np.ndarray:
    data = load_npz(DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz")
    return np.interp(frequencies_mhz, data["freq_mhz"], data["signal_K"])


def locate_first_bg_vis(day_dir: Path) -> Path:
    for name in ("F050_N1", "F50_N1"):
        files = sorted((day_dir / name).glob("*.vis"))
        if files:
            return files[-1]
    raise FileNotFoundError(f"Could not locate the 50 MHz BG visibility under {day_dir}")


def selected_kernel(
    beam_vis: Path,
    day_dir: Path,
    frequencies_mhz: np.ndarray,
    rho_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bg_reader = vr.OskarVisReader(str(locate_first_bg_vis(day_dir)))
    uv_ref = bg_reader.uv_first_block()
    beam_reader = vr.OskarVisReader(str(beam_vis))
    values, report = beam_reader.read_time_slice(0, reorder_to=uv_ref)
    if not report["ok"]:
        raise RuntimeError("Could not read all monopole-kernel channels")
    source_frequency = beam_reader.freqs_hz() / 1e6
    indices = []
    for frequency in frequencies_mhz:
        matches = np.flatnonzero(np.isclose(source_frequency, frequency, rtol=0.0, atol=1e-6))
        if matches.size != 1:
            raise RuntimeError(f"Frequency {frequency:g} MHz not found uniquely in kernel")
        indices.append(int(matches[0]))
    kernel = np.asarray(values[np.asarray(indices)], dtype=np.complex128)
    masks = vr.short_baseline_masks(frequencies_mhz * 1e6, *uv_ref, rho_max=rho_max)
    return kernel, masks, uv_ref[0], uv_ref[1]


def visibility_correlation_variance_factors(
    kernel: np.ndarray,
    masks: np.ndarray,
    num_antennas: int,
    u_m: np.ndarray | None = None,
    v_m: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    nbl = num_antennas * (num_antennas - 1) // 2
    if kernel.shape[1] != nbl:
        raise RuntimeError(f"Kernel has {kernel.shape[1]} baselines, expected {nbl}")
    antenna_a, antenna_b = np.triu_indices(num_antennas, k=1)
    factors = {
        "COMMON": np.full((kernel.shape[0], len(POL_INDICES)), np.nan),
        "SHARED-ANT": np.full((kernel.shape[0], len(POL_INDICES)), np.nan),
    }
    local_group_ids = None
    if u_m is not None and v_m is not None:
        baseline_length = np.hypot(u_m, v_m)
        orientation = np.mod(np.arctan2(v_m, u_m), np.pi)
        length_bin = np.floor(baseline_length / 2.0).astype(int)
        orientation_bin = np.floor(orientation / (np.pi / 6.0)).astype(int)
        local_group_ids = length_bin * 6 + orientation_bin
        factors["BASELINE-LOCAL"] = np.full((kernel.shape[0], len(POL_INDICES)), np.nan)
    for jf in range(kernel.shape[0]):
        selected = masks[jf]
        a = antenna_a[selected]
        b = antenna_b[selected]
        for jp, pol in enumerate(POL_INDICES):
            coefficient = np.conjugate(kernel[jf, selected, pol])
            independent_variance = float(np.sum(np.square(np.abs(coefficient))))
            factors["COMMON"][jf, jp] = float(
                np.square(np.abs(np.sum(coefficient))) / independent_variance
            )
            x_coefficient = np.zeros(num_antennas, dtype=float)
            y_coefficient = np.zeros(num_antennas, dtype=float)
            np.add.at(x_coefficient, a, coefficient.real)
            np.add.at(x_coefficient, b, coefficient.real)
            np.add.at(y_coefficient, a, -coefficient.imag)
            np.add.at(y_coefficient, b, coefficient.imag)
            shared_variance = 0.5 * (
                np.sum(np.square(x_coefficient)) + np.sum(np.square(y_coefficient))
            )
            factors["SHARED-ANT"][jf, jp] = float(shared_variance / independent_variance)
            if local_group_ids is not None:
                groups = local_group_ids[selected]
                real_sum = np.bincount(groups, weights=coefficient.real)
                imaginary_sum = np.bincount(groups, weights=coefficient.imag)
                local_variance = np.sum(np.square(real_sum) + np.square(imaginary_sum))
                factors["BASELINE-LOCAL"][jf, jp] = float(
                    local_variance / independent_variance
                )
    return factors


def simulate_misspecified_noise(
    projector: GroupedForegroundGLS,
    deterministic_data_k: np.ndarray,
    true_over_analysis_sigma: np.ndarray,
    seeds: np.ndarray,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    deterministic = projector.fit(deterministic_data_k)
    scale = np.asarray(true_over_analysis_sigma, dtype=float).ravel()[projector.flat_indices]
    amplitudes = np.empty(seeds.size, dtype=float)
    chi2 = np.empty(seeds.size, dtype=float)
    for start in range(0, seeds.size, batch_size):
        stop = min(seeds.size, start + batch_size)
        noise = np.column_stack(
            [np.random.default_rng(int(seed)).standard_normal(projector.n_rows) for seed in seeds[start:stop]]
        )
        noise *= scale[:, None]
        nuisance_residual = noise.copy()
        for group in projector.groups:
            rows = np.asarray(group["rows"], dtype=int)
            u = np.asarray(group["u"], dtype=float)
            nuisance_residual[rows] -= u @ (u.T @ nuisance_residual[rows])
        amplitude_noise = projector.signal_residual_white @ nuisance_residual / projector.denominator
        final_residual = nuisance_residual - projector.signal_residual_white[:, None] * amplitude_noise
        total_residual = deterministic.residual_white[:, None] + final_residual
        amplitudes[start:stop] = deterministic.amplitude + amplitude_noise
        chi2[start:stop] = np.einsum("ij,ij->j", total_residual, total_residual)
    return {"amplitude": amplitudes, "chi2": chi2, "chi2_reduced": chi2 / projector.ndof}


def direct_cell_variance_check(
    coefficient: np.ndarray,
    antenna_a: np.ndarray,
    antenna_b: np.ndarray,
    structure: str,
    eta: float,
    predicted_factor: float,
    n_draws: int,
    seed: int,
    local_group_ids: np.ndarray | None = None,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    independent_variance = float(np.sum(np.square(np.abs(coefficient))))
    values = np.empty(n_draws, dtype=float)
    for index in range(n_draws):
        baseline_noise = rng.standard_normal(coefficient.size) + 1j * rng.standard_normal(coefficient.size)
        if structure == "COMMON":
            latent = rng.standard_normal() + 1j * rng.standard_normal()
            correlated = np.full(coefficient.size, latent, dtype=np.complex128)
        elif structure == "SHARED-ANT":
            latent = rng.standard_normal(256) + 1j * rng.standard_normal(256)
            correlated = (latent[antenna_a] + np.conjugate(latent[antenna_b])) / np.sqrt(2.0)
        elif structure == "BASELINE-LOCAL":
            if local_group_ids is None:
                raise ValueError("BASELINE-LOCAL requires group IDs")
            latent = (
                rng.standard_normal(int(np.max(local_group_ids)) + 1)
                + 1j * rng.standard_normal(int(np.max(local_group_ids)) + 1)
            )
            correlated = latent[local_group_ids]
        else:  # pragma: no cover
            raise AssertionError(structure)
        noise = np.sqrt(1.0 - eta) * baseline_noise + np.sqrt(eta) * correlated
        values[index] = float(np.real(np.sum(coefficient * noise)) / np.sqrt(independent_variance))
    empirical = float(np.var(values, ddof=1))
    return {
        "predicted_variance_factor": predicted_factor,
        "empirical_variance_factor": empirical,
        "empirical_over_predicted": empirical / predicted_factor,
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, float, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(
            (str(row["correlation_structure"]), float(row["eta"]), str(row["analysis_covariance"])),
            [],
        ).append(row)
    output = []
    for (structure, eta, covariance), values in groups.items():
        amplitudes = np.asarray([float(value["A_hat"]) for value in values])
        sigma_a = float(values[0]["sigma_A_reported"])
        pulls = (amplitudes - 1.0) / sigma_a
        output.append(
            {
                "correlation_structure": structure,
                "eta": eta,
                "analysis_covariance": covariance,
                "n": len(values),
                "mean_A_hat": float(np.mean(amplitudes)),
                "std_A_hat": float(np.std(amplitudes, ddof=1)),
                "sigma_A_reported": sigma_a,
                "empirical_over_reported_sigma": float(np.std(amplitudes, ddof=1) / sigma_a),
                "mean_pull": float(np.mean(pulls)),
                "std_pull": float(np.std(pulls, ddof=1)),
                "coverage_68": float(np.mean(np.abs(pulls) <= 1.0)),
                "coverage_95": float(np.mean(np.abs(pulls) <= 1.959963984540054)),
                "mean_chi2_red": float(np.mean([float(value["chi2_red"]) for value in values])),
                "variance_factor_min": float(values[0]["variance_factor_min"]),
                "variance_factor_median": float(values[0]["variance_factor_median"]),
                "variance_factor_max": float(values[0]["variance_factor_max"]),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path: Path, aggregates: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=180)
    styles = {"C-DIAG": "--", "C-TRUE": "-"}
    colours = {"COMMON": "#c23b22", "SHARED-ANT": "#2878b5", "BASELINE-LOCAL": "#3b8c6e"}
    for structure in ("COMMON", "SHARED-ANT", "BASELINE-LOCAL"):
        for covariance in ("C-DIAG", "C-TRUE"):
            values = sorted(
                [
                    row
                    for row in aggregates
                    if row["correlation_structure"] == structure
                    and row["analysis_covariance"] == covariance
                ],
                key=lambda row: float(row["eta"]),
            )
            label = f"{structure}, {covariance}"
            axes[0].plot(
                [float(row["eta"]) for row in values],
                [float(row["std_pull"]) for row in values],
                linestyle=styles[covariance],
                marker="o",
                color=colours[structure],
                label=label,
            )
            axes[1].plot(
                [float(row["eta"]) for row in values],
                [float(row["coverage_68"]) for row in values],
                linestyle=styles[covariance],
                marker="o",
                color=colours[structure],
                label=label,
            )
    axes[0].axhline(1.0, color="black", linewidth=1.0)
    axes[1].axhline(0.682689492, color="black", linewidth=1.0)
    axes[0].set_ylabel("Pull standard deviation")
    axes[1].set_ylabel("68% interval coverage")
    for axis in axes:
        axis.set_xscale("symlog", linthresh=1e-4)
        axis.set_xlabel(r"Visibility correlation fraction $\eta$")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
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
    parser.add_argument("--boundary-seeds", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--cell-check-draws", type=int, default=5000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "f1_correlated_noise_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    components = load_npz(args.components_npz)
    validate_components(components)
    frequencies = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma_independent = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    signal = load_standard_template(frequencies)
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)
    deterministic = foreground + signal_cube
    kernel, masks, u_m, v_m = selected_kernel(args.beam_vis, args.day_dir, frequencies, args.rho_max)
    structure_factors = visibility_correlation_variance_factors(kernel, masks, 256, u_m, v_m)
    np.savez_compressed(
        args.out_root / "visibility_correlation_variance_factors.npz",
        frequencies_mhz=frequencies,
        pol_indices=np.asarray(POL_INDICES),
        pol_labels=np.asarray(POL_LABELS),
        common_factor=structure_factors["COMMON"],
        shared_antenna_factor=structure_factors["SHARED-ANT"],
        baseline_local_factor=structure_factors["BASELINE-LOCAL"],
        selected_baselines=np.count_nonzero(masks, axis=1),
    )

    antenna_a, antenna_b = np.triu_indices(256, k=1)
    jf_check = int(np.argmin(np.abs(frequencies - 75.0)))
    selected = masks[jf_check]
    coefficient = np.conjugate(kernel[jf_check, selected, POL_INDICES[0]])
    length_bin = np.floor(np.hypot(u_m, v_m) / 2.0).astype(int)
    orientation_bin = np.floor(
        np.mod(np.arctan2(v_m, u_m), np.pi) / (np.pi / 6.0)
    ).astype(int)
    local_group_ids = (length_bin * 6 + orientation_bin)[selected]
    cell_checks = {}
    for structure in ("COMMON", "SHARED-ANT", "BASELINE-LOCAL"):
        eta = 0.01
        predicted = float(1.0 - eta + eta * structure_factors[structure][jf_check, 0])
        cell_checks[structure] = direct_cell_variance_check(
            coefficient,
            antenna_a[selected],
            antenna_b[selected],
            structure,
            eta,
            predicted,
            args.cell_check_draws,
            seed=20260717 + (0 if structure == "COMMON" else 1),
            local_group_ids=local_group_ids if structure == "BASELINE-LOCAL" else None,
        )

    diagonal_projector = GroupedForegroundGLS(
        foreground,
        signal,
        sigma_independent,
        valid,
        frequencies,
        model_order="M0",
        coefficient_granularity="G",
    )
    rows: list[dict[str, object]] = []
    for structure in ("COMMON", "SHARED-ANT", "BASELINE-LOCAL"):
        factor_base = structure_factors[structure]
        for eta in ETA_VALUES:
            factor = 1.0 - eta + eta * factor_base
            scale = np.sqrt(factor)[None, :, :]
            scale_cube = np.broadcast_to(scale, foreground.shape)
            sigma_true = sigma_independent * scale_cube
            n_seeds = args.boundary_seeds if eta in {0.0, 0.01, 0.1} else args.screen_seeds
            seeds = np.arange(args.seed_start, args.seed_start + n_seeds, dtype=int)
            diagonal_mc = simulate_misspecified_noise(
                diagonal_projector, deterministic, scale_cube, seeds
            )
            true_projector = GroupedForegroundGLS(
                foreground,
                signal,
                sigma_true,
                valid,
                frequencies,
                model_order="M0",
                coefficient_granularity="G",
            )
            true_mc = true_projector.simulate_noise(deterministic, seeds)
            for covariance_name, projector, simulation in (
                ("C-DIAG", diagonal_projector, diagonal_mc),
                ("C-TRUE", true_projector, true_mc),
            ):
                for seed, amplitude, chi2_red in zip(
                    seeds, simulation["amplitude"], simulation["chi2_reduced"]
                ):
                    rows.append(
                        {
                            "correlation_structure": structure,
                            "eta": eta,
                            "analysis_covariance": covariance_name,
                            "seed": int(seed),
                            "A_hat": float(amplitude),
                            "sigma_A_reported": projector.sigma_amplitude,
                            "bias": float(amplitude - 1.0),
                            "bias_over_sigma": float(
                                (amplitude - 1.0) / projector.sigma_amplitude
                            ),
                            "chi2_red": float(chi2_red),
                            "variance_factor_min": float(np.min(factor)),
                            "variance_factor_median": float(np.median(factor)),
                            "variance_factor_max": float(np.max(factor)),
                        }
                    )
            print(f"[F1] {structure} eta={eta:g} N={n_seeds}", flush=True)

    write_csv(runs_path, rows)
    aggregates = aggregate_rows(rows)
    write_csv(args.out_root / "f1_correlated_noise_aggregate.csv", aggregates)
    plot_results(args.out_root / "f1_correlated_noise_coverage.png", aggregates)
    manifest = {
        "schema": "formal_correlated_visibility_noise_v4",
        "created_utc": utc_iso(),
        "components_npz": str(args.components_npz.resolve()),
        "beam_vis": str(args.beam_vis.resolve()),
        "rho_max": args.rho_max,
        "structures": {
            "COMMON": "n_ab=sqrt(1-eta)e_ab+sqrt(eta)u_common",
            "SHARED-ANT": (
                "n_ab=sqrt(1-eta)e_ab+sqrt(eta/2)(u_a+u_b*) with OSKAR "
                "cross-baseline ordering validated against station layout and u,v"
            ),
            "BASELINE-LOCAL": (
                "n_ab=sqrt(1-eta)e_ab+sqrt(eta)u_group with 2 m baseline-length "
                "bins and 30 degree orientation bins"
            ),
        },
        "latent_independence": "correlated visibility latent variables are redrawn independently for each time-frequency-polarisation cell",
        "eta_values": list(ETA_VALUES),
        "analysis_covariances": ["C-DIAG", "C-TRUE"],
        "cell_level_direct_mc_checks": cell_checks,
        "screen_seeds": args.screen_seeds,
        "boundary_seeds": args.boundary_seeds,
        "runs_csv": str(runs_path.resolve()),
        "aggregate_csv": str((args.out_root / "f1_correlated_noise_aggregate.csv").resolve()),
        "interpretation": (
            "This is a controlled visibility-level low-rank receiver-noise model, not a full "
            "electromagnetic mutual-coupling noise calculation."
        ),
    }
    manifest_path = args.out_root / "f1_correlated_noise_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

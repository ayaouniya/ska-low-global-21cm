#!/usr/bin/env python3
"""Validate v2 temperature compression with transfer and visibility-noise tests."""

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

from monopole_temperature_v2 import add_uniform_signal, reduce_visibility_slice
from reduce_with_eor_thermal_noise import (
    DEFAULT_BEAM_VIS,
    DEFAULT_DAY_DIR,
    DEFAULT_THERMAL_NPZ,
    FlexibleSegmentedDayReader,
    load_thermal_sigma_jy,
    parse_blocks,
    select_kernel_channels,
    vr,
)
from reduce_monopole_temperature_v2 import DEFAULT_BLOCKS, DEFAULT_OUT_ROOT


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def nearest_indices(values: np.ndarray, targets: list[float]) -> list[int]:
    return [int(np.argmin(np.abs(values - target))) for target in targets]


def noise_pulls_for_cell(
    kernel: np.ndarray,
    sigma_jy: float,
    predicted_sigma_k: float,
    n_draws: int,
    chunk_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(kernel, dtype=np.complex128)
    denominator = float(np.sum(np.square(np.abs(k))) / (sigma_jy * sigma_jy))
    sigma_direct = math.sqrt(1.0 / denominator)
    if not np.isclose(sigma_direct, predicted_sigma_k, rtol=2e-12, atol=0.0):
        raise RuntimeError(
            f"Stored sigma_T={predicted_sigma_k} K disagrees with direct value {sigma_direct} K"
        )
    real_pulls = np.empty(n_draws, dtype=float)
    imag_pulls = np.empty(n_draws, dtype=float)
    offset = 0
    while offset < n_draws:
        count = min(chunk_size, n_draws - offset)
        real_noise = rng.standard_normal((count, k.size))
        imag_noise = rng.standard_normal((count, k.size))
        noise = sigma_jy * (real_noise + 1j * imag_noise)
        numerator = (noise @ np.conjugate(k)) / (sigma_jy * sigma_jy)
        real_pulls[offset : offset + count] = (numerator.real / denominator) / predicted_sigma_k
        imag_pulls[offset : offset + count] = (numerator.imag / denominator) / predicted_sigma_k
        offset += count
    return real_pulls, imag_pulls


def plot_transfer(
    path: Path,
    freqs: np.ndarray,
    template: np.ndarray,
    recovered_1k: np.ndarray,
    recovered_eor: np.ndarray,
    pol_labels: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=170)
    for jp, label in enumerate(pol_labels):
        axes[0].plot(freqs, recovered_1k[:, jp], label=str(label), linewidth=1.4)
        axes[1].plot(freqs, 1e3 * recovered_eor[:, jp], label=str(label), linewidth=1.4)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Injected")
    axes[1].plot(freqs, 1e3 * template, color="black", linestyle="--", linewidth=1.0, label="Injected")
    axes[0].set_ylabel("Recovered temperature (K)")
    axes[1].set_ylabel("Recovered signal (mK)")
    for axis in axes:
        axis.set_xlabel("Frequency (MHz)")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    axes[0].set_title("1 K transfer")
    axes[1].set_title("Global-signal transfer")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pulls(path: Path, pulls: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=170)
    bins = np.linspace(-5, 5, 71)
    ax.hist(pulls, bins=bins, density=True, color="#2878b5", alpha=0.8, label="Visibility MC")
    grid = np.linspace(-5, 5, 501)
    gaussian = np.exp(-0.5 * grid * grid) / np.sqrt(2.0 * np.pi)
    ax.plot(grid, gaussian, color="#c23b22", linewidth=1.8, label="N(0,1)")
    ax.set_xlabel(r"$(\widehat{T}-T_{\rm true})/\sigma_T$")
    ax.set_ylabel("Probability density")
    ax.set_title(f"Visibility-level thermal-noise validation (N={pulls.size:,})")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_kernel_diagnostics(path: Path, components: dict[str, np.ndarray]) -> None:
    freqs = np.asarray(components["selected_freqs_mhz"], dtype=float)
    labels = np.asarray(components["pol_labels"])
    nbl = np.asarray(components["selected_baselines_per_freq"], dtype=float)
    n_eff = np.asarray(components["n_effective"], dtype=float)
    sigma_t = np.asarray(components["sigma_T_K"], dtype=float)
    denominator = np.asarray(components["denominator"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=170, sharex=True)
    axes[0, 0].plot(freqs, nbl, color="#222222")
    axes[0, 0].set_ylabel("Selected baselines")
    for jp, label in enumerate(labels):
        axes[0, 1].plot(freqs, np.median(n_eff[:, :, jp], axis=0), label=str(label))
        axes[1, 0].plot(freqs, np.median(sigma_t[:, :, jp], axis=0), label=str(label))
        axes[1, 1].plot(freqs, np.median(denominator[:, :, jp], axis=0), label=str(label))
    axes[0, 1].set_ylabel(r"Effective response count $N_{\rm eff}$")
    axes[1, 0].set_ylabel(r"Median $\sigma_T$ (K)")
    axes[1, 1].set_ylabel(r"Median $\sum |K|^2/\sigma^2$ (K$^{-2}$)")
    axes[1, 0].set_yscale("log")
    axes[1, 1].set_yscale("log")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    axes[0, 1].legend(frameon=False)
    axes[1, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False)
    axes[1, 0].set_xlabel("Frequency (MHz)")
    axes[1, 1].set_xlabel("Frequency (MHz)")
    fig.suptitle("Short-baseline monopole-response diagnostics", y=0.995)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--components-npz",
        default=str(DEFAULT_OUT_ROOT / "01_frontend" / "reduced_components_rho1p00.npz"),
    )
    parser.add_argument("--day-dir", default=DEFAULT_DAY_DIR)
    parser.add_argument("--beam-vis", default=DEFAULT_BEAM_VIS)
    parser.add_argument("--thermal-npz", default=DEFAULT_THERMAL_NPZ)
    parser.add_argument("--blocks", default=DEFAULT_BLOCKS)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--n-draws", type=int, default=10000)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_root = Path(args.out_root)
    frontend_dir = out_root / "01_frontend"
    plot_dir = out_root / "09_figures"
    manifest_dir = out_root / "00_manifests"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = frontend_dir / "frontend_validation.csv"
    npz_path = frontend_dir / "visibility_noise_mc.npz"
    json_path = manifest_dir / "frontend_validation.json"
    if csv_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {csv_path}; pass --overwrite")

    with np.load(args.components_npz) as data:
        components = {key: np.asarray(data[key]) for key in data.files}
    freqs = np.asarray(components["selected_freqs_mhz"], dtype=float)
    template = np.asarray(components["T21_template_K"], dtype=float)
    pol_indices = tuple(int(value) for value in np.asarray(components["pol_indices"]))
    pol_labels = np.asarray(components["pol_labels"])
    sigma_t_stored = np.asarray(components["sigma_T_K"], dtype=float)

    reader = FlexibleSegmentedDayReader(Path(args.day_dir), parse_blocks(args.blocks))
    freqs_hz_all = reader.freqs_hz()
    freqs_mhz_all = freqs_hz_all / 1e6
    frequency_indices = []
    for freq in freqs:
        matches = np.flatnonzero(np.isclose(freqs_mhz_all, freq, rtol=0.0, atol=1e-6))
        if matches.size != 1:
            raise RuntimeError(f"Frequency {freq} MHz not found uniquely in visibility segments")
        frequency_indices.append(int(matches[0]))
    frequency_indices_array = np.asarray(frequency_indices)
    u_ref, v_ref = reader.uv_first_block()
    beam_reader = vr.OskarVisReader(str(args.beam_vis))
    kernel_all = select_kernel_channels(beam_reader, freqs_hz_all, reorder_to=(u_ref, v_ref))
    kernel = np.asarray(kernel_all[frequency_indices_array], dtype=np.complex128)
    rho_max = float(np.asarray(components["rho_max"]).reshape(-1)[0])
    masks_all = vr.short_baseline_masks(freqs_hz_all, u_ref, v_ref, rho_max=rho_max)
    masks = np.asarray(masks_all[frequency_indices_array], dtype=bool)
    ntime = int(sigma_t_stored.shape[0])
    sigma_all, _ = load_thermal_sigma_jy(args.thermal_npz, freqs_mhz_all, nt_read=ntime)
    sigma_pol = np.asarray(sigma_all[:, frequency_indices_array, :], dtype=float)

    transfer_time = ntime // 2
    one_k_vis = np.zeros_like(kernel)
    one_k_vis = add_uniform_signal(one_k_vis, kernel, np.ones(freqs.size), pol_indices)
    one_k_result = reduce_visibility_slice(
        one_k_vis, kernel, masks, sigma_pol[transfer_time], pol_indices
    )
    eor_vis = np.zeros_like(kernel)
    eor_vis = add_uniform_signal(eor_vis, kernel, template, pol_indices)
    eor_result = reduce_visibility_slice(eor_vis, kernel, masks, sigma_pol[transfer_time], pol_indices)

    rng = np.random.default_rng(args.seed)
    test_freq_indices = nearest_indices(freqs, [55.0, 75.0, 100.0])
    test_time_indices = sorted({0, ntime // 2, ntime - 1})
    all_real_pulls: list[np.ndarray] = []
    all_imag_pulls: list[np.ndarray] = []
    rows: list[dict[str, object]] = []

    rows.append(
        {
            "test": "transfer_1K",
            "time_index": transfer_time,
            "freq_mhz": "all",
            "pol": "all",
            "n": int(one_k_result.temperature_k.size),
            "mean": float(np.mean(one_k_result.temperature_k)),
            "std": float(np.std(one_k_result.temperature_k)),
            "max_abs_error": float(np.max(np.abs(one_k_result.temperature_k - 1.0))),
            "sigma_ratio": float("nan"),
            "passed": bool(np.max(np.abs(one_k_result.temperature_k - 1.0)) < 1e-10),
        }
    )
    rows.append(
        {
            "test": "transfer_EoR",
            "time_index": transfer_time,
            "freq_mhz": "all",
            "pol": "all",
            "n": int(eor_result.temperature_k.size),
            "mean": float(np.mean(eor_result.temperature_k - template[:, None])),
            "std": float(np.std(eor_result.temperature_k - template[:, None])),
            "max_abs_error": float(np.max(np.abs(eor_result.temperature_k - template[:, None]))),
            "sigma_ratio": float("nan"),
            "passed": bool(np.max(np.abs(eor_result.temperature_k - template[:, None])) < 1e-10),
        }
    )

    linear_freq_indices = np.asarray(test_freq_indices)
    base = rng.normal(size=(linear_freq_indices.size, reader.nbl, reader.npol)) + 1j * rng.normal(
        size=(linear_freq_indices.size, reader.nbl, reader.npol)
    )
    scale = np.median(np.abs(kernel[linear_freq_indices]), axis=1, keepdims=True)
    base *= np.where(scale > 0, scale, 1.0)
    linear_signal = template[linear_freq_indices]
    base_result = reduce_visibility_slice(
        base,
        kernel[linear_freq_indices],
        masks[linear_freq_indices],
        sigma_pol[transfer_time, linear_freq_indices],
        pol_indices,
    )
    summed_result = reduce_visibility_slice(
        add_uniform_signal(base, kernel[linear_freq_indices], linear_signal, pol_indices),
        kernel[linear_freq_indices],
        masks[linear_freq_indices],
        sigma_pol[transfer_time, linear_freq_indices],
        pol_indices,
    )
    linear_error = summed_result.temperature_k - base_result.temperature_k - linear_signal[:, None]
    rows.append(
        {
            "test": "linearity",
            "time_index": transfer_time,
            "freq_mhz": "55,75,100",
            "pol": "all",
            "n": int(linear_error.size),
            "mean": float(np.mean(linear_error)),
            "std": float(np.std(linear_error)),
            "max_abs_error": float(np.max(np.abs(linear_error))),
            "sigma_ratio": float("nan"),
            "passed": bool(np.max(np.abs(linear_error)) < 1e-10),
        }
    )

    for time_index in test_time_indices:
        for freq_index in test_freq_indices:
            for output_pol_index, input_pol_index in enumerate(pol_indices):
                valid = masks[freq_index] & np.isfinite(kernel[freq_index, :, input_pol_index])
                real_pulls, imag_pulls = noise_pulls_for_cell(
                    kernel[freq_index, valid, input_pol_index],
                    float(sigma_pol[time_index, freq_index, input_pol_index]),
                    float(sigma_t_stored[time_index, freq_index, output_pol_index]),
                    args.n_draws,
                    args.chunk_size,
                    rng,
                )
                all_real_pulls.append(real_pulls)
                all_imag_pulls.append(imag_pulls)
                pull_mean = float(np.mean(real_pulls))
                pull_std = float(np.std(real_pulls, ddof=1))
                rows.append(
                    {
                        "test": "visibility_noise_pull",
                        "time_index": int(time_index),
                        "freq_mhz": float(freqs[freq_index]),
                        "pol": str(pol_labels[output_pol_index]),
                        "n": int(args.n_draws),
                        "mean": pull_mean,
                        "std": pull_std,
                        "max_abs_error": float("nan"),
                        "sigma_ratio": pull_std,
                        "passed": bool(abs(pull_mean) < 0.04 and abs(pull_std - 1.0) < 0.03),
                    }
                )

    real_pull_array = np.concatenate(all_real_pulls)
    imag_pull_array = np.concatenate(all_imag_pulls)
    np.savez_compressed(
        npz_path,
        real_pulls=real_pull_array,
        imaginary_pulls=imag_pull_array,
        test_freqs_mhz=freqs[np.asarray(test_freq_indices)],
        test_time_indices=np.asarray(test_time_indices, dtype=int),
        pol_labels=pol_labels,
        n_draws_per_cell=np.asarray([args.n_draws], dtype=int),
        seed=np.asarray([args.seed], dtype=int),
    )

    fieldnames = [
        "test",
        "time_index",
        "freq_mhz",
        "pol",
        "n",
        "mean",
        "std",
        "max_abs_error",
        "sigma_ratio",
        "passed",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    plot_transfer(
        plot_dir / "temperature_transfer_validation.png",
        freqs,
        template,
        one_k_result.temperature_k,
        eor_result.temperature_k,
        pol_labels,
    )
    plot_pulls(plot_dir / "visibility_noise_pull_validation.png", real_pull_array)
    plot_kernel_diagnostics(plot_dir / "kernel_and_weights_vs_frequency.png", components)

    summary = {
        "created_utc": utc_iso(),
        "script": str(Path(__file__).resolve()),
        "components_npz": str(Path(args.components_npz).resolve()),
        "n_visibility_draws_per_cell": int(args.n_draws),
        "n_test_cells": int(len(all_real_pulls)),
        "real_pull_mean": float(np.mean(real_pull_array)),
        "real_pull_std": float(np.std(real_pull_array, ddof=1)),
        "imaginary_pull_mean": float(np.mean(imag_pull_array)),
        "imaginary_pull_std": float(np.std(imag_pull_array, ddof=1)),
        "one_k_max_abs_error_K": float(np.max(np.abs(one_k_result.temperature_k - 1.0))),
        "eor_max_abs_error_K": float(
            np.max(np.abs(eor_result.temperature_k - template[:, None]))
        ),
        "linearity_max_abs_error_K": float(np.max(np.abs(linear_error))),
        "all_checks_passed": bool(all(bool(row["passed"]) for row in rows)),
        "outputs": {
            "csv": str(csv_path),
            "noise_mc_npz": str(npz_path),
            "transfer_figure": str(plot_dir / "temperature_transfer_validation.png"),
            "noise_pull_figure": str(plot_dir / "visibility_noise_pull_validation.png"),
            "kernel_figure": str(plot_dir / "kernel_and_weights_vs_frequency.png"),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not summary["all_checks_passed"]:
        raise SystemExit("At least one frontend validation check failed")


if __name__ == "__main__":
    main()

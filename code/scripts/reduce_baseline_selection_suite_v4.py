#!/usr/bin/env python3
"""Reduce the BG visibility cube for formal baseline-selection comparisons."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from reduce_monopole_temperature_v2 import DEFAULT_BLOCKS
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
from run_matched_validation_v3 import DEFAULT_TEMPLATE_DIR, load_npz
from program_paths import COMPONENTS_NPZ, WORK_ROOT


C_LIGHT = 2.99792458e8
DEFAULT_OUT_ROOT = WORK_ROOT / "baseline_components"
RHO_VALUES = (0.5, 0.6, 0.7, 0.8, 1.0, 1.2)
POL_INDICES = (0, 3)
POL_LABELS = ("XX", "YY")


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def config_tag(variant: str, rho: float, reference_frequency_mhz: float | None) -> str:
    tag = f"{variant.lower()}_rho{rho:.2f}".replace(".", "p")
    if reference_frequency_mhz is not None:
        tag += f"_fref{reference_frequency_mhz:g}"
    return tag


def build_configurations() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for rho in RHO_VALUES:
        configs.append(
            {
                "variant": "RHO-HARD",
                "rho": rho,
                "reference_frequency_mhz": None,
                "tag": config_tag("rho_hard", rho, None),
            }
        )
        for reference_frequency in (85.0, 95.0, 100.0):
            configs.append(
                {
                    "variant": "PHYS-FIXED",
                    "rho": rho,
                    "reference_frequency_mhz": reference_frequency,
                    "tag": config_tag("phys_fixed", rho, reference_frequency),
                }
            )
        configs.append(
            {
                "variant": "RHO-TAPER",
                "rho": rho,
                "reference_frequency_mhz": None,
                "tag": config_tag("rho_taper", rho, None),
            }
        )
    return configs


def baseline_weights(
    frequencies_hz: np.ndarray,
    baseline_length_m: np.ndarray,
    configs: list[dict[str, Any]],
    taper_cutoff: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    all_weights: list[np.ndarray] = []
    nonzero_counts = np.zeros((len(configs), frequencies_hz.size), dtype=np.int32)
    for jf, frequency_hz in enumerate(frequencies_hz):
        rho_baseline = baseline_length_m * frequency_hz / C_LIGHT
        weights = np.empty((len(configs), baseline_length_m.size), dtype=np.float64)
        for index, config in enumerate(configs):
            rho = float(config["rho"])
            if config["variant"] == "RHO-HARD":
                value = (rho_baseline < rho).astype(float)
            elif config["variant"] == "PHYS-FIXED":
                reference_hz = float(config["reference_frequency_mhz"]) * 1e6
                maximum_length = rho * C_LIGHT / reference_hz
                value = (baseline_length_m < maximum_length).astype(float)
            elif config["variant"] == "RHO-TAPER":
                value = np.exp(-np.power(rho_baseline / rho, 4))
                value[value < taper_cutoff] = 0.0
            else:  # pragma: no cover
                raise AssertionError(config["variant"])
            weights[index] = value
            nonzero_counts[index, jf] = int(np.count_nonzero(value))
        union = np.any(weights > 0, axis=0)
        all_weights.append(weights[:, union])
        configs_for_frequency = np.flatnonzero(union)
        # Store the union indices alongside the matrix without an object array.
        all_weights[-1] = (configs_for_frequency, all_weights[-1])  # type: ignore[assignment]
    return all_weights, nonzero_counts


def load_standard_template(target_frequency_mhz: np.ndarray) -> np.ndarray:
    path = DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz"
    data = load_npz(path)
    return np.interp(target_frequency_mhz, data["freq_mhz"], data["signal_K"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day-dir", type=Path, default=Path(DEFAULT_DAY_DIR))
    parser.add_argument("--beam-vis", type=Path, default=Path(DEFAULT_BEAM_VIS))
    parser.add_argument("--thermal-npz", type=Path, default=Path(DEFAULT_THERMAL_NPZ))
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--blocks", default=DEFAULT_BLOCKS)
    parser.add_argument("--fmin-mhz", type=float, default=50.0)
    parser.add_argument("--fmax-mhz", type=float, default=100.0)
    parser.add_argument("--taper-cutoff", type=float, default=1e-8)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--max-times", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_root / "baseline_selection_reduction_manifest.json"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {manifest_path}; pass --overwrite")

    configs = build_configurations()
    reader = FlexibleSegmentedDayReader(args.day_dir, parse_blocks(args.blocks))
    frequencies_hz_all = reader.freqs_hz()
    selected = (frequencies_hz_all / 1e6 >= args.fmin_mhz) & (frequencies_hz_all / 1e6 <= args.fmax_mhz)
    selected_indices = np.flatnonzero(selected)
    frequencies_hz = frequencies_hz_all[selected_indices]
    frequencies_mhz = frequencies_hz / 1e6
    nt = reader.nt if args.max_times <= 0 else min(reader.nt, args.max_times)
    uv_ref = reader.uv_first_block()
    baseline_length = np.sqrt(uv_ref[0] ** 2 + uv_ref[1] ** 2)
    beam_reader = vr.OskarVisReader(str(args.beam_vis))
    kernel_all = select_kernel_channels(beam_reader, frequencies_hz_all, reorder_to=uv_ref)
    kernel = np.asarray(kernel_all[selected_indices], dtype=np.complex128)
    thermal_all, thermal_info = load_thermal_sigma_jy(
        str(args.thermal_npz), frequencies_mhz, nt_read=nt
    )
    sigma_component = np.asarray(thermal_all, dtype=float)
    template_k = load_standard_template(frequencies_mhz)

    weights_by_frequency, nonzero_counts = baseline_weights(
        frequencies_hz,
        baseline_length,
        configs,
        args.taper_cutoff,
    )
    nconfig = len(configs)
    shape = (nconfig, nt, frequencies_mhz.size, len(POL_INDICES))
    temperature = np.full(shape, np.nan, dtype=np.float64)
    sigma_temperature = np.full(shape, np.nan, dtype=np.float64)
    imaginary_temperature = np.full(shape, np.nan, dtype=np.float64)
    denominator = np.zeros(shape, dtype=np.float64)
    effective_response_count = np.zeros((nconfig, frequencies_mhz.size, len(POL_INDICES)), dtype=np.float64)
    valid = np.zeros(shape, dtype=bool)

    denominator_no_noise = np.zeros((nconfig, frequencies_mhz.size, len(POL_INDICES)), dtype=float)
    noise_numerator_factor = np.zeros_like(denominator_no_noise)
    for jf, entry in enumerate(weights_by_frequency):
        union_indices, weights = entry  # type: ignore[misc]
        for jp, pol in enumerate(POL_INDICES):
            response = np.square(np.abs(kernel[jf, union_indices, pol]))
            denominator_no_noise[:, jf, jp] = weights @ response
            noise_numerator_factor[:, jf, jp] = np.square(weights) @ response
            effective_response_count[:, jf, jp] = np.divide(
                np.square(denominator_no_noise[:, jf, jp]),
                noise_numerator_factor[:, jf, jp],
                out=np.zeros(nconfig),
                where=noise_numerator_factor[:, jf, jp] > 0,
            )

    iterator = reader.iter_time_slices(reorder_to=uv_ref, max_times=args.max_times)
    for it, (_, visibility_all) in enumerate(iterator):
        visibility = np.asarray(visibility_all[selected_indices], dtype=np.complex128)
        for jf, entry in enumerate(weights_by_frequency):
            union_indices, weights = entry  # type: ignore[misc]
            for jp, pol in enumerate(POL_INDICES):
                cross = np.conjugate(kernel[jf, union_indices, pol]) * visibility[jf, union_indices, pol]
                den = denominator_no_noise[:, jf, jp]
                numerator_real = weights @ cross.real
                numerator_imaginary = weights @ cross.imag
                good = den > 0
                temperature[good, it, jf, jp] = numerator_real[good] / den[good]
                imaginary_temperature[good, it, jf, jp] = numerator_imaginary[good] / den[good]
                sigma_temperature[good, it, jf, jp] = (
                    sigma_component[it, jf, pol]
                    * np.sqrt(noise_numerator_factor[good, jf, jp])
                    / den[good]
                )
                denominator[good, it, jf, jp] = np.square(
                    1.0 / sigma_temperature[good, it, jf, jp]
                )
                valid[good, it, jf, jp] = np.isfinite(temperature[good, it, jf, jp])
        if (it + 1) % args.progress_every == 0 or it + 1 == nt:
            print(f"[REDUCE] {it + 1}/{nt} time samples", flush=True)

    output_records = []
    for index, config in enumerate(configs):
        output_path = args.out_root / config["tag"] / "reduced_components.npz"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            selected_freqs_mhz=frequencies_mhz,
            time_index=np.arange(nt, dtype=np.int64),
            pol_indices=np.asarray(POL_INDICES, dtype=np.int64),
            pol_labels=np.asarray(POL_LABELS),
            T_bg_K=temperature[index],
            T21_template_K=template_k,
            sigma_T_K=sigma_temperature[index],
            valid_mask=valid[index],
            I_diag_K=imaginary_temperature[index],
            denominator=denominator[index],
            selected_baselines_per_freq=nonzero_counts[index],
            n_effective_response=effective_response_count[index],
            rho_max=np.asarray([config["rho"]], dtype=float),
            selection_variant=np.asarray(config["variant"]),
            reference_frequency_mhz=np.asarray(
                [np.nan if config["reference_frequency_mhz"] is None else config["reference_frequency_mhz"]]
            ),
            taper_cutoff=np.asarray([args.taper_cutoff]),
            visibility_unit=np.asarray("Jy"),
            kernel_unit=np.asarray("Jy/K"),
            temperature_unit=np.asarray("K"),
        )
        output_records.append(
            {
                **config,
                "output_npz": str(output_path.resolve()),
                "size_bytes": output_path.stat().st_size,
                "valid_cells": int(np.count_nonzero(valid[index])),
                "total_cells": int(valid[index].size),
                "nonzero_baseline_min": int(np.min(nonzero_counts[index])),
                "nonzero_baseline_max": int(np.max(nonzero_counts[index])),
                "effective_response_count_min": float(np.min(effective_response_count[index])),
                "effective_response_count_max": float(np.max(effective_response_count[index])),
            }
        )

    # The hard rho=1 product should reproduce the formal v2 reduction.
    comparison: dict[str, Any] = {"performed": False}
    reference_path = COMPONENTS_NPZ
    hard_index = next(
        index
        for index, config in enumerate(configs)
        if config["variant"] == "RHO-HARD" and abs(config["rho"] - 1.0) < 1e-12
    )
    if nt == 360 and reference_path.is_file():
        with np.load(reference_path) as reference:
            reference_t = np.asarray(reference["T_bg_K"], dtype=float)
            reference_sigma = np.asarray(reference["sigma_T_K"], dtype=float)
        comparison = {
            "performed": True,
            "reference_path": str(reference_path),
            "max_abs_temperature_difference_k": float(
                np.max(np.abs(temperature[hard_index] - reference_t))
            ),
            "max_abs_sigma_difference_k": float(
                np.max(np.abs(sigma_temperature[hard_index] - reference_sigma))
            ),
        }

    manifest = {
        "schema": "formal_baseline_selection_reduction_v4",
        "created_utc": utc_iso(),
        "day_dir": str(args.day_dir.resolve()),
        "beam_vis": str(args.beam_vis.resolve()),
        "thermal_npz": str(args.thermal_npz.resolve()),
        "thermal_info": thermal_info,
        "frequency_mhz": [float(frequencies_mhz.min()), float(frequencies_mhz.max())],
        "num_frequencies": int(frequencies_mhz.size),
        "num_times": nt,
        "polarisations": list(POL_LABELS),
        "rho_values": list(RHO_VALUES),
        "taper_definition": "exp[-(rho/rho0)^4] with small numerical weights truncated",
        "taper_cutoff": args.taper_cutoff,
        "taper_variance_propagation": "sigma^2 sum(w^2 |K|^2) / [sum(w |K|^2)]^2",
        "configurations": output_records,
        "rho1_regression": comparison,
        "wall_seconds": time.time() - started,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "rho1_regression": comparison}, indent=2), flush=True)


if __name__ == "__main__":
    main()

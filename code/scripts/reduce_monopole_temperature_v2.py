#!/usr/bin/env python3
"""Create the formal v2 monopole-equivalent-temperature component product.

The foreground visibility cube is read once. Cross-correlations selected by
``rho_max`` are projected onto the 1 K uniform-sky response independently for
XX and YY. No noisy visibility files are generated.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from monopole_temperature_v2 import reduce_visibility_slice
from program_paths import WORK_ROOT
from reduce_with_eor_thermal_noise import (
    DEFAULT_BEAM_VIS,
    DEFAULT_DAY_DIR,
    DEFAULT_TEMPLATE_NPZ,
    DEFAULT_THERMAL_NPZ,
    FlexibleSegmentedDayReader,
    load_eor_template_k,
    load_thermal_sigma_jy,
    parse_blocks,
    parse_int_list,
    select_kernel_channels,
    vr,
)


DEFAULT_OUT_ROOT = WORK_ROOT / "monopole_temperature"
DEFAULT_BLOCKS = ",".join(f"{freq}:1" for freq in range(50, 101))
POL_LABELS = {0: "XX", 1: "XY", 2: "YX", 3: "YY"}


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(stat.st_size),
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).replace(microsecond=0).isoformat(),
    }


def day_inventory(day_dir: Path, blocks: list[tuple[int, int]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for freq, nchan in blocks:
        candidates = [day_dir / f"F{freq:03d}_N{nchan}", day_dir / f"F{freq}_N{nchan}"]
        vis_files = []
        for candidate in candidates:
            vis_files.extend(sorted(candidate.glob("*.vis")))
        if not vis_files:
            raise FileNotFoundError(f"No visibility file found for {freq} MHz under {day_dir}")
        records.append({"frequency_mhz": int(freq), **file_record(vis_files[-1])})
    return records


def write_frequency_diagnostics(
    path: Path,
    freqs_mhz: np.ndarray,
    pol_labels: np.ndarray,
    selected_baselines: np.ndarray,
    sigma_temperature: np.ndarray,
    n_effective: np.ndarray,
    denominator: np.ndarray,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "freq_mhz",
                "pol",
                "n_baselines",
                "median_n_effective",
                "median_sigma_T_K",
                "median_denominator_K^-2",
            ]
        )
        for jf, freq in enumerate(freqs_mhz):
            for jp, pol in enumerate(pol_labels):
                writer.writerow(
                    [
                        float(freq),
                        str(pol),
                        int(selected_baselines[jf]),
                        float(np.nanmedian(n_effective[:, jf, jp])),
                        float(np.nanmedian(sigma_temperature[:, jf, jp])),
                        float(np.nanmedian(denominator[:, jf, jp])),
                    ]
                )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day-dir", default=DEFAULT_DAY_DIR)
    parser.add_argument("--beam-vis", default=DEFAULT_BEAM_VIS)
    parser.add_argument("--template-npz", default=DEFAULT_TEMPLATE_NPZ)
    parser.add_argument("--thermal-npz", default=DEFAULT_THERMAL_NPZ)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--blocks", default=DEFAULT_BLOCKS)
    parser.add_argument("--vis-glob", default="*.vis")
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--fmin-mhz", type=float, default=50.0)
    parser.add_argument("--fmax-mhz", type=float, default=100.0)
    parser.add_argument("--pol-indices", default="0,3")
    parser.add_argument("--max-times", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    start = time.time()
    out_root = Path(args.out_root)
    frontend_dir = out_root / "01_frontend"
    manifest_dir = out_root / "00_manifests"
    frontend_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    out_npz = frontend_dir / "reduced_components_rho1p00.npz"
    out_json = manifest_dir / "reduced_components_rho1p00.json"
    out_csv = frontend_dir / "frequency_diagnostics_rho1p00.csv"
    if out_npz.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_npz}; pass --overwrite to replace it")

    blocks = parse_blocks(args.blocks)
    pol_indices = parse_int_list(args.pol_indices)
    pol_labels = np.asarray([POL_LABELS.get(p, f"P{p}") for p in pol_indices])
    reader = FlexibleSegmentedDayReader(Path(args.day_dir), blocks=blocks, vis_glob=args.vis_glob)
    freqs_hz_all = reader.freqs_hz()
    freqs_mhz_all = freqs_hz_all / 1e6
    selected = (freqs_mhz_all >= args.fmin_mhz) & (freqs_mhz_all <= args.fmax_mhz)
    selected_indices = np.flatnonzero(selected)
    if selected_indices.size == 0:
        raise RuntimeError("Frequency selection is empty")
    freqs_hz = freqs_hz_all[selected_indices]
    freqs_mhz = freqs_mhz_all[selected_indices]
    nt = reader.nt if args.max_times <= 0 else min(reader.nt, args.max_times)

    u_ref, v_ref = reader.uv_first_block()
    beam_reader = vr.OskarVisReader(str(args.beam_vis))
    kernel_all = select_kernel_channels(beam_reader, freqs_hz_all, reorder_to=(u_ref, v_ref))
    kernel = np.asarray(kernel_all[selected_indices], dtype=np.complex128)
    template_all, template_info = load_eor_template_k(freqs_mhz_all, args.template_npz)
    template_k = np.asarray(template_all[selected_indices], dtype=float)
    sigma_all, thermal_info = load_thermal_sigma_jy(args.thermal_npz, freqs_mhz_all, nt_read=nt)
    sigma_pol_jy = np.asarray(sigma_all[:, selected_indices, :], dtype=float)
    masks_all = vr.short_baseline_masks(freqs_hz_all, u_ref, v_ref, rho_max=float(args.rho_max))
    masks = np.asarray(masks_all[selected_indices], dtype=bool)
    selected_baselines = np.count_nonzero(masks, axis=1).astype(np.int32)
    if np.any(selected_baselines <= 0):
        bad = freqs_mhz[selected_baselines <= 0]
        raise RuntimeError(f"No selected baselines at frequencies {bad.tolist()}")

    shape = (nt, freqs_mhz.size, len(pol_indices))
    t_bg = np.full(shape, np.nan, dtype=float)
    sigma_t = np.full(shape, np.nan, dtype=float)
    numerator_real = np.full(shape, np.nan, dtype=float)
    numerator_imag = np.full(shape, np.nan, dtype=float)
    imaginary_temperature = np.full(shape, np.nan, dtype=float)
    denominator = np.zeros(shape, dtype=float)
    valid_mask = np.zeros(shape, dtype=bool)
    n_terms = np.zeros(shape, dtype=np.int32)
    n_effective = np.zeros(shape, dtype=float)
    time_index = np.arange(nt, dtype=np.int64)

    log(
        f"Reading BG once: nt={nt}, nf={freqs_mhz.size}, nbl={reader.nbl}, "
        f"pol={pol_labels.tolist()}, rho_max={args.rho_max:g}"
    )
    iterator = reader.iter_time_slices(reorder_to=(u_ref, v_ref), max_times=args.max_times)
    for row, (time_id, bg_all) in enumerate(iterator):
        bg = np.asarray(bg_all[selected_indices], dtype=np.complex128)
        reduced = reduce_visibility_slice(bg, kernel, masks, sigma_pol_jy[row], pol_indices)
        t_bg[row] = reduced.temperature_k
        sigma_t[row] = reduced.sigma_temperature_k
        numerator_real[row] = reduced.numerator_real_per_k
        numerator_imag[row] = reduced.numerator_imag_per_k
        imaginary_temperature[row] = reduced.imaginary_temperature_k
        denominator[row] = reduced.denominator_per_k2
        valid_mask[row] = reduced.valid_mask
        n_terms[row] = reduced.n_terms
        n_effective[row] = reduced.n_effective
        time_index[row] = int(time_id)
        if (row + 1) % max(1, args.progress_every) == 0:
            log(f"Processed {row + 1}/{nt} time samples")

    if not np.all(valid_mask):
        raise RuntimeError(f"Only {np.count_nonzero(valid_mask)}/{valid_mask.size} reduced cells are valid")

    np.savez_compressed(
        out_npz,
        selected_freqs_mhz=freqs_mhz.astype(np.float64),
        time_index=time_index,
        pol_indices=np.asarray(pol_indices, dtype=np.int64),
        pol_labels=pol_labels,
        T_bg_K=t_bg,
        T21_template_K=template_k,
        sigma_T_K=sigma_t,
        valid_mask=valid_mask,
        I_diag=numerator_imag,
        I_diag_K=imaginary_temperature,
        numerator_real=numerator_real,
        denominator=denominator,
        n_terms=n_terms,
        n_effective=n_effective,
        selected_baselines_per_freq=selected_baselines,
        sigma_pol_jy=sigma_pol_jy[:, :, np.asarray(pol_indices)],
        rho_max=np.asarray([float(args.rho_max)], dtype=float),
        visibility_unit=np.asarray("Jy"),
        kernel_unit=np.asarray("Jy/K"),
        temperature_unit=np.asarray("K"),
        temperature_definition=np.asarray("monopole-equivalent temperature"),
    )
    write_frequency_diagnostics(
        out_csv,
        freqs_mhz,
        pol_labels,
        selected_baselines,
        sigma_t,
        n_effective,
        denominator,
    )

    inventory = day_inventory(Path(args.day_dir), blocks)
    metadata = {
        "created_utc": utc_iso(),
        "script": str(Path(__file__).resolve()),
        "pipeline_version": "formal_matched_extraction_f50to100_v7",
        "command_args": vars(args),
        "outputs": {"components_npz": str(out_npz), "frequency_diagnostics_csv": str(out_csv)},
        "inputs": {
            "day_dir": str(Path(args.day_dir).resolve()),
            "day_visibility_files": inventory,
            "beam_vis": file_record(Path(args.beam_vis)),
            "template_npz": file_record(Path(args.template_npz)),
            "thermal_npz": file_record(Path(args.thermal_npz)),
        },
        "conventions": {
            "science_baselines": "cross-correlations only",
            "visibility_unit": "Jy",
            "kernel_unit": "Jy/K for a 1 K uniform sky",
            "sigma_pol_jy": "RMS of each real or imaginary visibility component",
            "output_temperature_unit": "K",
            "output_temperature_definition": "monopole-equivalent temperature",
            "small_kernel_threshold": None,
            "polarisations_reduced_separately": True,
            "single_epoch_kernel_reused_over_time": True,
        },
        "dimensions": {
            "ntime": int(nt),
            "nfreq": int(freqs_mhz.size),
            "npol_selected": int(len(pol_indices)),
            "nbl_total": int(reader.nbl),
        },
        "selected_baselines_min": int(selected_baselines.min()),
        "selected_baselines_max": int(selected_baselines.max()),
        "sigma_T_min_K": float(np.min(sigma_t)),
        "sigma_T_max_K": float(np.max(sigma_t)),
        "T_bg_min_K": float(np.min(t_bg)),
        "T_bg_max_K": float(np.max(t_bg)),
        "template": template_info,
        "thermal_model": thermal_info,
        "wall_seconds": float(time.time() - start),
        "python_version": sys.version,
        "numpy_version": np.__version__,
    }
    out_json.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Wrote {out_npz}")
    log(f"Wall time: {metadata['wall_seconds']:.1f} s")


if __name__ == "__main__":
    main()

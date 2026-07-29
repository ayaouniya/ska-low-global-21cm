#!/usr/bin/env python3
"""Build the four-template EoR suite used by matched validation v3."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from globalemu.eval import evaluate
from program_paths import DATA_ROOT, WORK_ROOT


DEFAULT_BASE_DIR = WORK_ROOT / "globalemu" / "T_release"
DEFAULT_OUT_DIR = DATA_ROOT / "eor_templates"
NU21_MHZ = 1420.40575177
PARAMETER_ORDER = ["fstar", "Vc_km_s", "fX", "tau_CMB", "alpha", "nu_min_keV", "R_mfp_Mpc"]

GLOBAL_EMU_MODELS = [
    {
        "name": "globalemu_standard",
        "label": "Globalemu standard-inspired",
        "params": [0.05, 16.5, 1.0, 0.066, 1.5, 1.0, 50.0],
        "role": "fiducial",
        "provenance": (
            "Cohen et al. (2017) standard-inspired atomic-cooling realization; "
            "the seven-parameter power-law SED is not an exact reproduction of the historical hard SED."
        ),
    },
    {
        "name": "globalemu_moderate",
        "label": "Globalemu moderate",
        "params": [0.01, 10.0, 5.0, 0.055, 1.5, 1.0, 30.0],
        "role": "moderate_absorption",
        "provenance": "Interior Globalemu parameter-space benchmark selected for an approximately 100 mK in-band trough.",
    },
    {
        "name": "globalemu_shallow",
        "label": "Globalemu shallow",
        "params": [0.10, 50.0, 10.0, 0.055, 1.5, 0.2, 30.0],
        "role": "shallow_absorption",
        "provenance": "Interior Globalemu parameter-space benchmark selected for an approximately 50 mK in-band trough.",
    },
]

EDGES_MODEL = {
    "name": "edges_lowband",
    "label": "EDGES Low-Band",
    "role": "phenomenological_reference",
    "amplitude_mK": -520.0,
    "centre_mhz": 78.3,
    "fwhm_mhz": 20.7,
    "tau_flat": 7.0,
    "provenance": "Bowman et al. (2018) flattened-Gaussian best-fit profile; not a Globalemu model.",
}


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def flattened_gaussian_mk(freq_mhz: np.ndarray) -> np.ndarray:
    amplitude = float(EDGES_MODEL["amplitude_mK"])
    centre = float(EDGES_MODEL["centre_mhz"])
    width = float(EDGES_MODEL["fwhm_mhz"])
    tau = float(EDGES_MODEL["tau_flat"])
    log_term = np.log(-np.log((1.0 + np.exp(-tau)) / 2.0) / tau)
    exponent = 4.0 * np.square(freq_mhz - centre) * log_term / (width * width)
    return amplitude * (1.0 - np.exp(-tau * np.exp(exponent))) / (1.0 - np.exp(-tau))


def interpolate_globalemu(
    predictor: evaluate,
    params: np.ndarray,
    freq_mhz: np.ndarray,
) -> np.ndarray:
    signal_mk, redshift = predictor(params)
    signal_mk = np.asarray(signal_mk, dtype=float)
    redshift = np.asarray(redshift, dtype=float)
    target_redshift = NU21_MHZ / freq_mhz - 1.0
    if target_redshift.min() < redshift.min() or target_redshift.max() > redshift.max():
        raise ValueError(
            f"Requested z={target_redshift.min():.3f}--{target_redshift.max():.3f} "
            f"outside Globalemu z={redshift.min():.3f}--{redshift.max():.3f}"
        )
    order = np.argsort(redshift)
    return np.interp(target_redshift, redshift[order], signal_mk[order])


def feature_summary(freq_mhz: np.ndarray, signal_mk: np.ndarray) -> dict[str, float]:
    analysis = (freq_mhz >= 50.0) & (freq_mhz <= 100.0)
    if not np.any(analysis):
        raise ValueError("Template grid does not cover 50--100 MHz")
    indices = np.flatnonzero(analysis)
    minimum_index = indices[int(np.argmin(signal_mk[analysis]))]
    depth = float(signal_mk[minimum_index])
    return {
        "trough_frequency_mhz": float(freq_mhz[minimum_index]),
        "trough_depth_mK": depth,
        "T21_50_mK": float(np.interp(50.0, freq_mhz, signal_mk)),
        "T21_100_mK": float(np.interp(100.0, freq_mhz, signal_mk)),
        "recovery_from_trough_at_50_mK": float(np.interp(50.0, freq_mhz, signal_mk) - depth),
        "recovery_from_trough_at_100_mK": float(np.interp(100.0, freq_mhz, signal_mk) - depth),
    }


def write_template(
    out_dir: Path,
    metadata: dict[str, object],
    freq_mhz: np.ndarray,
    signal_mk: np.ndarray,
) -> dict[str, object]:
    name = str(metadata["name"])
    npz_path = out_dir / f"{name}.npz"
    csv_path = out_dir / f"{name}.csv"
    json_path = out_dir / f"{name}.json"
    features = feature_summary(freq_mhz, signal_mk)
    record = {
        **metadata,
        **features,
        "frequency_min_mhz": float(freq_mhz.min()),
        "frequency_max_mhz": float(freq_mhz.max()),
        "frequency_step_mhz": float(np.median(np.diff(freq_mhz))),
        "temperature_source_unit": "mK",
        "temperature_injection_unit": "K",
        "npz": str(npz_path.resolve()),
        "csv": str(csv_path.resolve()),
        "json": str(json_path.resolve()),
    }
    arrays: dict[str, np.ndarray] = {
        "freq_mhz": freq_mhz.astype(np.float64),
        "signal_mK": signal_mk.astype(np.float64),
        "signal_K": (signal_mk / 1000.0).astype(np.float64),
        "template_name": np.asarray(name),
        "model_family": np.asarray(str(metadata["model_family"])),
    }
    if "params" in metadata:
        arrays["params"] = np.asarray(metadata["params"], dtype=np.float64)
        arrays["parameter_order"] = np.asarray(PARAMETER_ORDER)
    np.savez_compressed(npz_path, **arrays)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["freq_mhz", "signal_mK", "signal_K"])
        writer.writerows(zip(freq_mhz, signal_mk, signal_mk / 1000.0))
    json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fmin-mhz", type=float, default=50.0)
    parser.add_argument("--fmax-mhz", type=float, default=100.0)
    parser.add_argument("--step-mhz", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "template_suite_manifest.json"
    summary_path = args.out_dir / "template_suite_summary.csv"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {manifest_path}; pass --overwrite")
    count = int(round((args.fmax_mhz - args.fmin_mhz) / args.step_mhz))
    freq_mhz = args.fmin_mhz + args.step_mhz * np.arange(count + 1, dtype=float)
    if not np.isclose(freq_mhz[-1], args.fmax_mhz):
        raise ValueError("Frequency range is not divisible by step")

    predictor = evaluate(base_dir=f"{args.base_dir.resolve()}/", logs=[0, 1, 2])
    records: list[dict[str, object]] = []
    edges_metadata = {
        **EDGES_MODEL,
        "model_family": "flattened_gaussian",
        "parameters": {
            "amplitude_mK": EDGES_MODEL["amplitude_mK"],
            "centre_mhz": EDGES_MODEL["centre_mhz"],
            "fwhm_mhz": EDGES_MODEL["fwhm_mhz"],
            "tau_flat": EDGES_MODEL["tau_flat"],
        },
    }
    records.append(write_template(args.out_dir, edges_metadata, freq_mhz, flattened_gaussian_mk(freq_mhz)))
    for model in GLOBAL_EMU_MODELS:
        params = np.asarray(model["params"], dtype=float)
        signal_mk = interpolate_globalemu(predictor, params, freq_mhz)
        metadata = {
            **model,
            "model_family": "globalemu_T_release",
            "parameter_order": PARAMETER_ORDER,
            "globalemu_logs": [0, 1, 2],
            "globalemu_base_dir": str(args.base_dir.resolve()),
        }
        records.append(write_template(args.out_dir, metadata, freq_mhz, signal_mk))

    columns = [
        "name",
        "label",
        "model_family",
        "role",
        "trough_frequency_mhz",
        "trough_depth_mK",
        "T21_50_mK",
        "T21_100_mK",
        "recovery_from_trough_at_50_mK",
        "recovery_from_trough_at_100_mK",
        "npz",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: record[column] for column in columns} for record in records)

    manifest = {
        "created_utc": utc_iso(),
        "suite_version": "matched_validation_v3",
        "script": str(Path(__file__).resolve()),
        "frequency_grid_mhz": {
            "min": float(freq_mhz.min()),
            "max": float(freq_mhz.max()),
            "step": float(args.step_mhz),
            "n": int(freq_mhz.size),
        },
        "analysis_band_mhz": [50.0, 100.0],
        "unit_contract": "Globalemu mK -> divide by 1000 -> injected K",
        "template_order": [record["name"] for record in records],
        "templates": records,
        "summary_csv": str(summary_path.resolve()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a reproducible Globalemu template-bank/development/holdout population."""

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
DEFAULT_OUT_DIR = DATA_ROOT / "globalemu_population"
NU21_MHZ = 1420.40575177
PARAMETER_ORDER = ("fstar", "Vc_km_s", "fX", "tau_CMB", "alpha", "nu_min_keV", "R_mfp_Mpc")
TRANSFORMED_MIN = np.asarray((-4.0, 0.6232492904, -6.0, 0.040019973, 1.0, 0.1, 10.0))
TRANSFORMED_MAX = np.asarray((-0.3010299957, 1.9998442688, 3.0, 0.17377611, 1.5, 3.0, 50.0))


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def physical_parameters(transformed: np.ndarray) -> np.ndarray:
    output = np.asarray(transformed, dtype=float).copy()
    output[:3] = np.power(10.0, output[:3])
    return output


def interpolate_prediction(
    predictor: evaluate,
    params: np.ndarray,
    frequencies_mhz: np.ndarray,
) -> np.ndarray:
    signal_mk, redshift = predictor(params)
    signal_mk = np.asarray(signal_mk, dtype=float)
    redshift = np.asarray(redshift, dtype=float)
    target_redshift = NU21_MHZ / frequencies_mhz - 1.0
    order = np.argsort(redshift)
    return np.interp(target_redshift, redshift[order], signal_mk[order])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-bank", type=int, default=100)
    parser.add_argument("--n-development", type=int, default=100)
    parser.add_argument("--n-holdout", type=int, default=200)
    parser.add_argument("--n-spare", type=int, default=100)
    parser.add_argument("--candidate-limit", type=int, default=12000)
    parser.add_argument("--sampling-seed", type=int, default=20260717)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / "globalemu_population.npz"
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {output_path}; pass --overwrite")
    required = args.n_bank + args.n_development + args.n_holdout + args.n_spare
    rng = np.random.default_rng(args.sampling_seed)
    transformed_candidates = rng.uniform(
        TRANSFORMED_MIN, TRANSFORMED_MAX, size=(args.candidate_limit, len(PARAMETER_ORDER))
    )
    frequencies_mhz = np.arange(50.0, 100.0001, 0.25)
    predictor = evaluate(base_dir=f"{args.base_dir.resolve()}/", logs=[0, 1, 2])

    parameters = []
    transformed_values = []
    spectra_mk = []
    trough_frequency = []
    trough_depth = []
    source_candidate_index = []
    for index, transformed in enumerate(transformed_candidates):
        physical = physical_parameters(transformed)
        spectrum = interpolate_prediction(predictor, physical, frequencies_mhz)
        analysis = (frequencies_mhz >= 50.0) & (frequencies_mhz <= 100.0)
        local = np.flatnonzero(analysis)
        minimum = local[int(np.argmin(spectrum[analysis]))]
        frequency = float(frequencies_mhz[minimum])
        depth = float(-spectrum[minimum])
        if 55.0 <= frequency <= 90.0 and 30.0 <= depth <= 300.0:
            parameters.append(physical)
            transformed_values.append(transformed)
            spectra_mk.append(spectrum)
            trough_frequency.append(frequency)
            trough_depth.append(depth)
            source_candidate_index.append(index)
            if len(parameters) >= required:
                break
        if (index + 1) % 500 == 0:
            print(f"[GLOBALEMU] candidates={index + 1} accepted={len(parameters)}/{required}", flush=True)
    if len(parameters) < required:
        raise RuntimeError(
            f"Only {len(parameters)} valid Globalemu spectra found from {args.candidate_limit} candidates"
        )

    roles = np.empty(required, dtype="U16")
    start = 0
    for role, count in (
        ("bank", args.n_bank),
        ("development", args.n_development),
        ("holdout", args.n_holdout),
        ("spare", args.n_spare),
    ):
        roles[start : start + count] = role
        start += count
    parameters_array = np.asarray(parameters)
    spectra_array = np.asarray(spectra_mk)
    np.savez_compressed(
        output_path,
        frequencies_mhz=frequencies_mhz,
        signal_mK=spectra_array,
        signal_K=spectra_array / 1000.0,
        parameters=parameters_array,
        transformed_parameters=np.asarray(transformed_values),
        parameter_order=np.asarray(PARAMETER_ORDER),
        role=roles,
        trough_frequency_mhz=np.asarray(trough_frequency),
        trough_depth_mK=np.asarray(trough_depth),
        source_candidate_index=np.asarray(source_candidate_index, dtype=int),
    )

    summary_path = args.out_dir / "globalemu_population_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "population_index", "role", "source_candidate_index", *PARAMETER_ORDER,
            "trough_frequency_mhz", "trough_depth_mK",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for index in range(required):
            writer.writerow(
                {
                    "population_index": index,
                    "role": roles[index],
                    "source_candidate_index": source_candidate_index[index],
                    **{name: parameters_array[index, j] for j, name in enumerate(PARAMETER_ORDER)},
                    "trough_frequency_mhz": trough_frequency[index],
                    "trough_depth_mK": trough_depth[index],
                }
            )
    manifest = {
        "schema": "globalemu_population_v4",
        "created_utc": utc_iso(),
        "globalemu_base_dir": str(args.base_dir.resolve()),
        "globalemu_logs": [0, 1, 2],
        "sampling": "uniform in the released model's transformed input bounds; first three parameters log10",
        "sampling_seed": args.sampling_seed,
        "transformed_min": TRANSFORMED_MIN.tolist(),
        "transformed_max": TRANSFORMED_MAX.tolist(),
        "selection": {
            "trough_frequency_mhz": [55.0, 90.0],
            "trough_depth_mK": [30.0, 300.0],
            "analysis_band_mhz": [50.0, 100.0],
        },
        "counts": {
            "bank": args.n_bank,
            "development": args.n_development,
            "holdout": args.n_holdout,
            "spare": args.n_spare,
            "candidates_examined": int(source_candidate_index[-1]) + 1,
        },
        "unit_contract": "Globalemu output mK; signal_K stores explicit division by 1000",
        "population_npz": str(output_path.resolve()),
        "summary_csv": str(summary_path.resolve()),
    }
    manifest_path = args.out_dir / "globalemu_population_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()

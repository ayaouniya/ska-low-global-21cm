#!/usr/bin/env python3
"""Prepare lower-resolution copies of the frozen GSM2016 maps for beam tests."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import healpy as hp
import numpy as np
from astropy.io import fits
from program_paths import WORK_ROOT


DEFAULT_INPUT = WORK_ROOT / "sky" / "gsm2016_equatorial_nside256"
DEFAULT_DATA_ROOT = WORK_ROOT / "sky"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--nsides", default="64,128")
    parser.add_argument("--fmin-mhz", type=int, default=50)
    parser.add_argument("--fmax-mhz", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nsides = tuple(int(value) for value in args.nsides.split(",") if value.strip())
    if not nsides or any(value <= 0 or value & (value - 1) for value in nsides):
        raise SystemExit("--nsides must contain positive powers of two")
    records: list[dict[str, object]] = []
    for nside in nsides:
        output_dir = args.data_root / f"gsm2016_equatorial_nside{nside}"
        output_dir.mkdir(parents=True, exist_ok=True)
        uniform_path = output_dir / f"uniform_1K_equatorial_nside{nside}.fits"
        if args.overwrite or not uniform_path.exists():
            hp.write_map(
                uniform_path,
                np.ones(hp.nside2npix(nside), dtype=np.float64),
                dtype=np.float64,
                nest=False,
                coord="C",
                overwrite=True,
            )
            with fits.open(uniform_path, mode="update") as hdul:
                hdul[0].header["BUNIT"] = "K"
                hdul.flush()
        for frequency_mhz in range(args.fmin_mhz, args.fmax_mhz + 1):
            source = args.input_dir / (
                f"gsm2016_TRJ_{frequency_mhz:03d}MHz_equatorial_nside256.fits"
            )
            destination = output_dir / (
                f"gsm2016_TRJ_{frequency_mhz:03d}MHz_equatorial_nside{nside}.fits"
            )
            if not source.is_file():
                raise FileNotFoundError(source)
            if destination.exists() and not args.overwrite:
                sky = np.asarray(hp.read_map(destination, dtype=np.float64), dtype=float)
            else:
                source_sky = np.asarray(hp.read_map(source, dtype=np.float64), dtype=float)
                sky = np.asarray(
                    hp.ud_grade(source_sky, nside_out=nside, order_in="RING", order_out="RING"),
                    dtype=np.float64,
                )
                sky = np.clip(sky, 0.0, None)
                hp.write_map(
                    destination,
                    sky,
                    dtype=np.float64,
                    nest=False,
                    coord="C",
                    overwrite=True,
                )
                with fits.open(destination, mode="update") as hdul:
                    hdul[0].header["BUNIT"] = "K"
                    hdul.flush()
            records.append(
                {
                    "frequency_mhz": frequency_mhz,
                    "nside": nside,
                    "source": str(source.resolve()),
                    "output": str(destination.resolve()),
                    "npix": int(sky.size),
                    "minimum_k": float(np.min(sky)),
                    "maximum_k": float(np.max(sky)),
                    "mean_k": float(np.mean(sky)),
                }
            )
        manifest = {
            "schema": "gsm2016_beam_mismatch_sky_v1",
            "created_utc": utc_iso(),
            "input_nside": 256,
            "output_nside": nside,
            "unit": "Rayleigh-Jeans K",
            "coordinate_system": "Equatorial",
            "ud_grade_power": 0,
            "negative_pixel_policy": "clip to zero after ud_grade",
            "uniform_1k_map": str(uniform_path.resolve()),
            "frequency_range_mhz": [args.fmin_mhz, args.fmax_mhz],
            "records": [row for row in records if row["nside"] == nside],
        }
        manifest_path = output_dir / "beam_mismatch_sky_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(manifest_path, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate per-frequency GSM2016 HEALPix FITS maps for OSKAR.

The output maps are Rayleigh-Jeans brightness-temperature maps in K, rotated
from Galactic to celestial/equatorial coordinates. They are intended to be
read by OSKAR with frequency_hz set to the same frequency and spectral_index=0.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np


def load_env(path: Path) -> Dict[str, str]:
    vals: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        vals[key.strip()] = val.strip()
    return vals


def env_bool(value: str, default: bool = False) -> bool:
    if value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def safe_percentile(x: np.ndarray, q: float) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.nanpercentile(x, q))


def main() -> None:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "paths.env"
    ap = argparse.ArgumentParser(description="Generate per-frequency GSM2016 FITS maps.")
    ap.add_argument("--config", type=Path, default=default_config)
    ap.add_argument("--freq-start", type=int, default=None)
    ap.add_argument("--freq-stop", type=int, default=None)
    ap.add_argument("--freq-step", type=int, default=None)
    ap.add_argument("--nside", type=int, default=None)
    ap.add_argument("--sky-dir", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_env(args.config)
    freq_start = int(args.freq_start if args.freq_start is not None else cfg["FREQ_MHZ_START"])
    freq_stop = int(args.freq_stop if args.freq_stop is not None else cfg["FREQ_MHZ_STOP"])
    freq_step = int(args.freq_step if args.freq_step is not None else cfg["FREQ_MHZ_STEP"])
    nside_out = int(args.nside if args.nside is not None else cfg.get("SKY_NSIDE", "256"))
    sky_dir = args.sky_dir or Path(cfg["SKY_DIR"])
    data_unit = cfg.get("SKY_DATA_UNIT", "TRJ")
    resolution = cfg.get("SKY_MODEL_RESOLUTION", "hi")
    interpolation = cfg.get("SKY_INTERPOLATION", "pchip")
    include_cmb = env_bool(cfg.get("SKY_INCLUDE_CMB", "0"))
    neg_policy = cfg.get("SKY_NEGATIVE_PIXEL_POLICY", "clip_to_zero").strip().lower()

    if data_unit != "TRJ":
        raise SystemExit(f"Expected SKY_DATA_UNIT=TRJ for OSKAR K maps, got {data_unit!r}")
    if neg_policy not in {"clip_to_zero", "keep"}:
        raise SystemExit(f"Unsupported SKY_NEGATIVE_PIXEL_POLICY={neg_policy!r}")

    sky_dir.mkdir(parents=True, exist_ok=True)

    import healpy as hp
    import pygdsm
    from pygdsm import GlobalSkyModel16

    gsm = GlobalSkyModel16(
        freq_unit="MHz",
        data_unit=data_unit,
        resolution=resolution,
        interpolation=interpolation,
        include_cmb=include_cmb,
    )
    rot = hp.Rotator(coord=["G", "C"])

    manifest = {
        "created_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "pygdsm_version": getattr(pygdsm, "__version__", None),
        "model": "gsm2016",
        "freq_unit": "MHz",
        "data_unit": data_unit,
        "resolution": resolution,
        "interpolation": interpolation,
        "include_cmb": include_cmb,
        "nside_out": nside_out,
        "coord": "C",
        "negative_pixel_policy": neg_policy,
        "maps": [],
    }

    freqs = list(range(freq_start, freq_stop + 1, freq_step))
    t_all = time.time()
    for freq_mhz in freqs:
        out = sky_dir / f"gsm2016_TRJ_{freq_mhz:03d}MHz_equatorial_nside{nside_out}.fits"
        if out.exists() and not args.overwrite:
            m_existing = hp.read_map(out, dtype=np.float64, verbose=False)
            manifest["maps"].append(
                {
                    "freq_mhz": freq_mhz,
                    "path": str(out),
                    "status": "existing",
                    "nside": int(hp.npix2nside(m_existing.size)),
                    "min_k": float(np.nanmin(m_existing)),
                    "median_k": float(np.nanmedian(m_existing)),
                    "mean_k": float(np.nanmean(m_existing)),
                    "max_k": float(np.nanmax(m_existing)),
                }
            )
            print(f"[SKIP] {out}")
            continue

        t0 = time.time()
        m_gal = np.asarray(gsm.generate(float(freq_mhz)), dtype=np.float64)
        nside_native = int(hp.npix2nside(m_gal.size))
        if nside_native != nside_out:
            m_gal = hp.ud_grade(m_gal, nside_out=nside_out, order_in="RING", order_out="RING", power=0)
        m_eq = np.asarray(rot.rotate_map_pixel(m_gal), dtype=np.float64)

        nonfinite_count = int(np.count_nonzero(~np.isfinite(m_eq)))
        m_eq[~np.isfinite(m_eq)] = 0.0
        neg = m_eq < 0.0
        neg_count = int(np.count_nonzero(neg))
        neg_sum_k = float(m_eq[neg].sum()) if neg_count else 0.0
        if neg_policy == "clip_to_zero" and neg_count:
            m_eq[neg] = 0.0

        extra_header = [
            ("SKYMOD", "GSM2016", "Sky model"),
            ("BUNIT", "K", "Rayleigh-Jeans brightness temperature"),
            ("FREQMHZ", float(freq_mhz), "Map frequency in MHz"),
            ("DATUNIT", data_unit, "pygdsm data_unit"),
            ("INTERP", interpolation, "pygdsm interpolation"),
            ("INCLCMB", int(include_cmb), "CMB included flag"),
            ("NEGCLIP", int(neg_policy == "clip_to_zero"), "Negative pixels clipped"),
            ("NEGCOUNT", int(neg_count), "Negative pixels before clipping"),
        ]
        hp.write_map(
            out,
            m_eq.astype(np.float32),
            coord="C",
            column_units="K",
            extra_header=extra_header,
            overwrite=True,
            dtype=np.float32,
        )
        rec = {
            "freq_mhz": freq_mhz,
            "path": str(out),
            "status": "written",
            "nside_native": nside_native,
            "nside": nside_out,
            "npix": int(m_eq.size),
            "nonfinite_count": nonfinite_count,
            "negative_count_before_clip": neg_count,
            "negative_sum_k_before_clip": neg_sum_k,
            "min_k": float(np.nanmin(m_eq)),
            "p001_k": safe_percentile(m_eq, 0.01),
            "p01_k": safe_percentile(m_eq, 0.1),
            "median_k": float(np.nanmedian(m_eq)),
            "mean_k": float(np.nanmean(m_eq)),
            "max_k": float(np.nanmax(m_eq)),
            "wall_s": time.time() - t0,
        }
        manifest["maps"].append(rec)
        print(
            f"[OK] {freq_mhz:03d} MHz nside={nside_out} neg={neg_count} "
            f"median={rec['median_k']:.3f} K wall={rec['wall_s']:.2f}s -> {out}"
        )

    manifest["total_wall_s"] = time.time() - t_all
    manifest_path = sky_dir / "manifest_gsm2016_maps.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] {len(freqs)} frequencies, manifest={manifest_path}")


if __name__ == "__main__":
    main()


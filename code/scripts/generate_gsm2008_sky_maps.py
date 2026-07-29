#!/usr/bin/env python3
"""Generate per-frequency GSM2008 HEALPix FITS maps for OSKAR.

The maps follow the formal GSM2016 preprocessing: brightness temperature in K,
Galactic-to-celestial rotation, a requested output NSIDE, and an explicit
negative-pixel policy. Each output map is intended for a single-channel OSKAR
run with spectral_index=0.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from generate_gsm2016_sky_maps import env_bool, load_env, safe_percentile


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def main() -> None:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "paths.env"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--freq-start", type=int, default=None)
    parser.add_argument("--freq-stop", type=int, default=None)
    parser.add_argument("--freq-step", type=int, default=None)
    parser.add_argument("--nside", type=int, default=None)
    parser.add_argument("--sky-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_env(args.config)
    freq_start = int(args.freq_start if args.freq_start is not None else cfg["FREQ_MHZ_START"])
    freq_stop = int(args.freq_stop if args.freq_stop is not None else cfg["FREQ_MHZ_STOP"])
    freq_step = int(args.freq_step if args.freq_step is not None else cfg["FREQ_MHZ_STEP"])
    nside_out = int(args.nside if args.nside is not None else cfg.get("SKY_NSIDE", "256"))
    interpolation = cfg.get("SKY_INTERPOLATION", "pchip")
    include_cmb = env_bool(cfg.get("SKY_INCLUDE_CMB", "0"))
    neg_policy = cfg.get("SKY_NEGATIVE_PIXEL_POLICY", "clip_to_zero").strip().lower()
    if neg_policy not in {"clip_to_zero", "keep"}:
        raise SystemExit(f"Unsupported SKY_NEGATIVE_PIXEL_POLICY={neg_policy!r}")

    import healpy as hp
    import pygdsm
    from pygdsm import GlobalSkyModel08

    args.sky_dir.mkdir(parents=True, exist_ok=True)
    gsm = GlobalSkyModel08(
        freq_unit="MHz",
        interpolation=interpolation,
        include_cmb=include_cmb,
    )
    rot = hp.Rotator(coord=["G", "C"])
    manifest = {
        "created_utc": utc_iso(),
        "pygdsm_distribution_version": version("pygdsm"),
        "pygdsm_module_version": getattr(pygdsm, "__version__", None),
        "model": "gsm2008",
        "freq_unit": "MHz",
        "output_unit": "K brightness temperature",
        "interpolation": interpolation,
        "include_cmb": include_cmb,
        "nside_out": nside_out,
        "coord": "C",
        "negative_pixel_policy": neg_policy,
        "maps": [],
    }

    start_all = time.time()
    for freq_mhz in range(freq_start, freq_stop + 1, freq_step):
        out = args.sky_dir / f"gsm2008_TRJ_{freq_mhz:03d}MHz_equatorial_nside{nside_out}.fits"
        if out.exists() and not args.overwrite:
            sky = hp.read_map(out, dtype=np.float64)
            manifest["maps"].append(
                {
                    "freq_mhz": freq_mhz,
                    "path": str(out.resolve()),
                    "status": "existing",
                    "nside": int(hp.npix2nside(sky.size)),
                    "mean_k": float(np.mean(sky)),
                    "min_k": float(np.min(sky)),
                    "max_k": float(np.max(sky)),
                }
            )
            print(f"[SKIP] {out}", flush=True)
            continue

        start = time.time()
        sky_gal = np.asarray(gsm.generate(float(freq_mhz)), dtype=np.float64)
        nside_native = int(hp.npix2nside(sky_gal.size))
        if nside_native != nside_out:
            sky_gal = hp.ud_grade(
                sky_gal,
                nside_out=nside_out,
                order_in="RING",
                order_out="RING",
                power=0,
            )
        sky_eq = np.asarray(rot.rotate_map_pixel(sky_gal), dtype=np.float64)
        nonfinite_count = int(np.count_nonzero(~np.isfinite(sky_eq)))
        sky_eq[~np.isfinite(sky_eq)] = 0.0
        negative = sky_eq < 0.0
        negative_count = int(np.count_nonzero(negative))
        negative_sum_k = float(np.sum(sky_eq[negative])) if negative_count else 0.0
        if neg_policy == "clip_to_zero" and negative_count:
            sky_eq[negative] = 0.0

        hp.write_map(
            out,
            sky_eq.astype(np.float32),
            coord="C",
            column_units="K",
            extra_header=[
                ("SKYMOD", "GSM2008", "Sky model"),
                ("BUNIT", "K", "Brightness temperature"),
                ("FREQMHZ", float(freq_mhz), "Map frequency in MHz"),
                ("INTERP", interpolation, "pygdsm interpolation"),
                ("INCLCMB", int(include_cmb), "CMB included flag"),
                ("NEGCLIP", int(neg_policy == "clip_to_zero"), "Negative pixels clipped"),
                ("NEGCOUNT", negative_count, "Negative pixels before clipping"),
            ],
            overwrite=True,
            dtype=np.float32,
        )
        record = {
            "freq_mhz": freq_mhz,
            "path": str(out.resolve()),
            "status": "written",
            "nside_native": nside_native,
            "nside": nside_out,
            "npix": int(sky_eq.size),
            "nonfinite_count": nonfinite_count,
            "negative_count_before_clip": negative_count,
            "negative_sum_k_before_clip": negative_sum_k,
            "min_k": float(np.min(sky_eq)),
            "p001_k": safe_percentile(sky_eq, 0.01),
            "p01_k": safe_percentile(sky_eq, 0.1),
            "median_k": float(np.median(sky_eq)),
            "mean_k": float(np.mean(sky_eq)),
            "max_k": float(np.max(sky_eq)),
            "wall_s": float(time.time() - start),
        }
        manifest["maps"].append(record)
        print(
            f"[OK] {freq_mhz:03d} MHz nside={nside_out} neg={negative_count} "
            f"mean={record['mean_k']:.3f} K wall={record['wall_s']:.2f}s -> {out}",
            flush=True,
        )

    manifest["total_wall_s"] = float(time.time() - start_all)
    manifest_path = args.sky_dir / "manifest_gsm2008_maps.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()

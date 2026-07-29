#!/usr/bin/env python3
"""Generate thermal-noise model products from OSKAR auto-correlations.

This script does not create BG+EoR+noise visibilities. It generates auto-only
BG and 1 K visibility products, computes T_ant via Auto_BG / Auto_1K, and saves
T_sys, SEFD and per-visibility thermal RMS arrays for later on-the-fly noise
injection during reduction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_DYNAMIC", "false")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


C_LIGHT = 2.99792458e8
K_B = 1.380649e-23
DEFAULT_AEFF_ANT_M2 = 419000.0 / 131072.0


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Logger:
    def __init__(self, path: Path, also_stdout: bool = True):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.also_stdout = also_stdout
        self._fh = path.open("a", buffering=1, encoding="utf-8")

    def write(self, msg: str) -> None:
        line = f"[{ts()}] {msg}\n"
        self._fh.write(line)
        if self.also_stdout:
            print(line, end="", flush=True)

    def close(self) -> None:
        self._fh.close()


def load_env(path: Path) -> Dict[str, str]:
    vals: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        vals[key.strip()] = val.strip()
    return vals


def safe_attr(obj, name: str):
    value = getattr(obj, name)
    return value() if callable(value) else value


def vis_header_ok(vis_path: Path, expect_nch: int, expect_nt: int, expect_freq_hz: Optional[float] = None) -> bool:
    if not vis_path.is_file():
        return False
    try:
        import oskar

        result = oskar.VisHeader.read(str(vis_path))
        hdr = result[0] if isinstance(result, tuple) else result
        nch = int(safe_attr(hdr, "num_channels_total"))
        nt = int(safe_attr(hdr, "num_times_total"))
        f0 = float(safe_attr(hdr, "freq_start_hz"))
        if nch != int(expect_nch) or nt != int(expect_nt):
            return False
        if expect_freq_hz is not None and abs(f0 - float(expect_freq_hz)) > 0.5:
            return False
        return True
    except Exception:
        return False


@dataclass
class Job:
    kind: str
    tag: str
    freq_mhz: int
    out_dir: str
    vis_path: str
    sky_fits: str
    start_utc: str
    steps: int
    time_avg_sec: int
    retries: int = 0


def sky_fits_for_freq(sky_dir: Path, freq_mhz: int) -> Path:
    suffix = Path(sky_dir).name.split("nside")[-1]
    return sky_dir / f"gsm2016_TRJ_{freq_mhz:03d}MHz_equatorial_nside{suffix}.fits"


def make_vis_name(kind: str, day_tag: str, freq_mhz: int, steps: int, time_avg_sec: int) -> str:
    return f"auto_{kind}_{day_tag}_F{freq_mhz:03d}_{steps}steps_{time_avg_sec}s.vis"


def build_unit_sky(oskar, freq_hz: float, nside: int, tb_k: float):
    import healpy as hp

    npix = hp.nside2npix(int(nside))
    theta, phi = hp.pix2ang(int(nside), np.arange(npix), nest=False)
    ra_deg = np.degrees(phi)
    dec_deg = 90.0 - np.degrees(theta)
    omega_pix = 4.0 * math.pi / float(npix)
    lam = C_LIGHT / float(freq_hz)
    i_jy_sr = (2.0 * K_B * float(tb_k) / (lam * lam)) / 1e-26
    flux_jy = np.full(npix, i_jy_sr * omega_pix, dtype=np.float64)
    zeros = np.zeros_like(flux_jy)
    ref_freq = np.full_like(flux_jy, float(freq_hz))
    alpha = np.zeros_like(flux_jy)
    sky = oskar.Sky(precision="double")
    sky.append_sources(ra_deg, dec_deg, flux_jy, zeros, zeros, zeros, ref_freq_hz=ref_freq, spectral_index=alpha)
    return sky, {"nside": int(nside), "npix": int(npix), "tb_k": float(tb_k), "i_jy_sr": float(i_jy_sr)}


def build_settings(oskar, args: argparse.Namespace, out_vis: Path, freq_hz: float, ra_deg: float, dec_deg: float):
    s = oskar.SettingsTree("oskar_sim_interferometer")
    s["simulator/use_gpus"] = True
    s["simulator/double_precision"] = True
    s["simulator/num_devices"] = 1
    s["simulator/cuda_device_ids"] = "0"
    s["simulator/max_sources_per_chunk"] = int(args.max_sources_per_chunk)
    s["simulator/keep_log_file"] = False
    s["simulator/write_status_to_log_file"] = False

    s["observation/mode"] = "Drift scan"
    s["observation/start_frequency_hz"] = float(freq_hz)
    s["observation/num_channels"] = 1
    s["observation/frequency_inc_hz"] = 1e6
    s["observation/phase_centre_ra_deg"] = float(ra_deg)
    s["observation/phase_centre_dec_deg"] = float(dec_deg)
    s["observation/start_time_utc"] = args.start_utc
    s["observation/num_time_steps"] = int(args.steps)
    s["observation/length"] = str(int(args.steps * args.time_avg_sec))

    s["telescope/input_directory"] = str(args.telescope_dir)
    s["telescope/allow_station_beam_duplication"] = True
    s["telescope/pol_mode"] = "Full"
    s["telescope/aperture_array/element_pattern/enable_numerical"] = True
    s["telescope/normalise_beams_at_phase_centre"] = True

    s["interferometer/correlation_type"] = "Auto-correlations"
    s["interferometer/time_average_sec"] = float(args.time_avg_sec)
    s["interferometer/channel_bandwidth_hz"] = 1e6
    s["interferometer/oskar_vis_filename"] = str(out_vis)
    s["interferometer/ms_filename"] = ""
    s["interferometer/max_time_samples_per_block"] = int(args.max_time_samples_per_block)
    s["interferometer/max_channels_per_block"] = 1
    return s


def worker(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    try:
        import oskar
        from astropy.coordinates import EarthLocation
        from astropy.time import Time
        import astropy.units as u

        out_vis = Path(args.vis_path)
        freq_hz = float(args.freq_mhz) * 1e6
        log = Logger(Path(args.out_dir) / "run.log")
        if vis_header_ok(out_vis, 1, int(args.steps), freq_hz):
            log.write(f"[SKIP] existing auto vis: {out_vis}")
            return 0

        telescope_dir = Path(args.telescope_dir)
        lon_deg, lat_deg = map(float, (telescope_dir / "position.txt").read_text(encoding="utf-8").split()[:2])
        loc = EarthLocation(lon=lon_deg * u.deg, lat=lat_deg * u.deg)
        ra_deg = Time(args.start_utc, scale="utc").sidereal_time("mean", longitude=loc.lon).deg
        dec_deg = lat_deg

        if args.kind == "bg":
            sky_fits = Path(args.sky_fits)
            if not sky_fits.is_file():
                raise FileNotFoundError(f"Missing sky FITS: {sky_fits}")
            sky = oskar.Sky.from_fits_file(str(sky_fits), frequency_hz=freq_hz, spectral_index=0.0, precision="double")
            sky_meta = {"sky_fits": str(sky_fits), "num_sources": int(sky.num_sources)}
        elif args.kind == "1k":
            sky, sky_meta = build_unit_sky(oskar, freq_hz=freq_hz, nside=int(args.unit_nside), tb_k=1.0)
        else:
            raise ValueError(f"Unknown kind={args.kind!r}")

        out_vis.parent.mkdir(parents=True, exist_ok=True)
        settings = build_settings(oskar, args, out_vis, freq_hz=freq_hz, ra_deg=float(ra_deg), dec_deg=float(dec_deg))
        tel = oskar.Telescope(settings=settings)
        sim = oskar.Interferometer(settings=settings)
        sim.set_telescope_model(tel)
        sim.set_sky_model(sky)
        log.write(
            f"[RUN] kind={args.kind} GPU{args.gpu} freq={args.freq_mhz}MHz "
            f"steps={args.steps} time_avg={args.time_avg_sec}s sky={sky_meta}"
        )
        t0 = time.time()
        sim.run()
        wall = time.time() - t0
        ok = vis_header_ok(out_vis, 1, int(args.steps), freq_hz)
        log.write(f"[OK] wall={wall:.2f}s header_ok={ok} -> {out_vis}")
        (Path(args.out_dir) / "worker_meta.json").write_text(
            json.dumps({"kind": args.kind, "freq_mhz": args.freq_mhz, "wall_s": wall, "sky": sky_meta}, indent=2),
            encoding="utf-8",
        )
        return 0 if ok else 2
    except Exception as exc:
        try:
            Logger(Path(args.out_dir) / "run.log").write(f"[FAIL] {type(exc).__name__}: {exc}")
        except Exception:
            pass
        print(f"[FAIL] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        try:
            log.close()
        except Exception:
            pass


def launch_worker(job: Job, gpu: int, args: argparse.Namespace):
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--kind",
        job.kind,
        "--gpu",
        str(gpu),
        "--freq-mhz",
        str(job.freq_mhz),
        "--sky-fits",
        job.sky_fits,
        "--out-dir",
        job.out_dir,
        "--vis-path",
        job.vis_path,
        "--start-utc",
        job.start_utc,
        "--steps",
        str(job.steps),
        "--time-avg-sec",
        str(job.time_avg_sec),
        "--telescope-dir",
        args.telescope_dir,
        "--unit-nside",
        str(args.unit_nside),
        "--max-sources-per-chunk",
        str(args.max_sources_per_chunk),
        "--max-time-samples-per-block",
        str(args.max_time_samples_per_block),
    ]
    Path(job.out_dir).mkdir(parents=True, exist_ok=True)
    fh = (Path(job.out_dir) / "worker.out").open("a", encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=job.out_dir, env=env)
    return proc, fh


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def run_queue(jobs: List[Job], gpu_ids: List[int], args: argparse.Namespace, log: Logger, manifest: dict, manifest_path: Path) -> None:
    pending = list(jobs)
    running: Dict[int, dict] = {}
    free_gpus = list(gpu_ids)
    while pending or running:
        while pending and free_gpus:
            job = pending.pop(0)
            freq_hz = job.freq_mhz * 1e6
            if vis_header_ok(Path(job.vis_path), 1, job.steps, freq_hz):
                manifest["jobs"][job.tag] = {"status": "done", "vis": job.vis_path, "retries": job.retries}
                save_json(manifest_path, manifest)
                log.write(f"[SKIP] {job.tag}")
                continue
            gpu = free_gpus.pop(0)
            proc, fh = launch_worker(job, gpu, args)
            running[proc.pid] = {"proc": proc, "fh": fh, "gpu": gpu, "job": job, "t0": time.time()}
            manifest["jobs"][job.tag] = {"status": "running", "pid": proc.pid, "gpu": gpu, "vis": job.vis_path}
            save_json(manifest_path, manifest)
            log.write(f"[LAUNCH] pid={proc.pid} GPU{gpu} {job.tag}")
            time.sleep(float(args.launch_delay_sec))

        done = []
        for pid, info in running.items():
            ret = info["proc"].poll()
            if ret is not None:
                done.append((pid, ret))

        for pid, ret in done:
            info = running.pop(pid)
            info["fh"].close()
            gpu = int(info["gpu"])
            free_gpus.append(gpu)
            job: Job = info["job"]
            wall = time.time() - float(info["t0"])
            if ret == 0 and vis_header_ok(Path(job.vis_path), 1, job.steps, job.freq_mhz * 1e6):
                manifest["jobs"][job.tag] = {
                    "status": "done",
                    "pid": pid,
                    "gpu": gpu,
                    "wall_s": wall,
                    "vis": job.vis_path,
                    "retries": job.retries,
                }
                log.write(f"[DONE] pid={pid} GPU{gpu} {job.tag} wall={wall:.1f}s")
            elif job.retries < int(args.max_retries):
                job.retries += 1
                pending.insert(0, job)
                manifest["jobs"][job.tag] = {
                    "status": "retrying",
                    "pid": pid,
                    "gpu": gpu,
                    "ret": ret,
                    "retries": job.retries,
                    "vis": job.vis_path,
                }
                log.write(f"[RETRY] pid={pid} ret={ret} {job.tag} retry={job.retries}")
            else:
                manifest["jobs"][job.tag] = {
                    "status": "failed",
                    "pid": pid,
                    "gpu": gpu,
                    "ret": ret,
                    "retries": job.retries,
                    "vis": job.vis_path,
                }
                log.write(f"[FAIL] pid={pid} ret={ret} {job.tag}")
            save_json(manifest_path, manifest)
        time.sleep(3.0)


def build_jobs(run_root: Path, sky_dir: Path, freqs: List[int], steps: int, time_avg_sec: int, start_utc: str) -> List[Job]:
    jobs: List[Job] = []
    day_tag = "day00"
    for kind in ("bg", "1k"):
        for freq_mhz in freqs:
            sub = run_root / f"auto_{kind}" / day_tag / f"F{freq_mhz:03d}_N1"
            vis_path = sub / make_vis_name(kind, day_tag, freq_mhz, steps, time_avg_sec)
            jobs.append(
                Job(
                    kind=kind,
                    tag=f"auto_{kind}/{day_tag}/F{freq_mhz:03d}_N1",
                    freq_mhz=freq_mhz,
                    out_dir=str(sub),
                    vis_path=str(vis_path),
                    sky_fits=str(sky_fits_for_freq(sky_dir, freq_mhz)) if kind == "bg" else "",
                    start_utc=start_utc,
                    steps=steps,
                    time_avg_sec=time_avg_sec,
                )
            )
    return jobs


def _hdr_and_handle(vis_path: Path):
    import oskar

    result = oskar.VisHeader.read(str(vis_path))
    if isinstance(result, tuple) and len(result) == 2:
        return result[0], result[1]
    return result, None


def _read_block(block, hdr, handle, idx: int, vis_path: Path):
    try:
        block.read(hdr, handle, idx)
    except TypeError:
        block.read(hdr, str(vis_path), idx)


def read_auto_station_mean(vis_path: Path) -> np.ndarray:
    import oskar

    hdr, handle = _hdr_and_handle(vis_path)
    nt = int(safe_attr(hdr, "num_times_total"))
    nc = int(safe_attr(hdr, "num_channels_total"))
    if nc != 1:
        raise RuntimeError(f"Expected one channel in {vis_path}, got {nc}")
    block = oskar.VisBlock.create_from_header(hdr)
    _read_block(block, hdr, handle, 0, vis_path)
    arr0 = np.asarray(block.auto_correlations())
    nt_blk = int(arr0.shape[0])
    npol = int(arr0.shape[-1])
    out = np.full((nt, npol), np.nan + 1j * np.nan, dtype=np.complex128)
    n_tb = int(math.ceil(nt / float(nt_blk)))
    for itb in range(n_tb):
        _read_block(block, hdr, handle, itb, vis_path)
        arr = np.array(block.auto_correlations(), copy=True)
        n_local = min(arr.shape[0], nt - itb * nt_blk)
        if n_local <= 0:
            continue
        out[itb * nt_blk : itb * nt_blk + n_local, :] = arr[:n_local, 0, :, :].mean(axis=1)
    if handle is not None:
        del handle
    del block
    if not np.all(np.isfinite(out)):
        raise RuntimeError(f"Non-finite or incomplete auto data in {vis_path}")
    return out


def compute_thermal_products(run_root: Path, freqs: List[int], steps: int, time_avg_sec: int, t_rx_k: float, aeff_m2: float) -> dict:
    nt = int(steps)
    nf = len(freqs)
    t_ant = np.full((nt, nf, 2), np.nan, dtype=np.float64)
    auto_bg_mean = np.full((nt, nf, 2), np.nan, dtype=np.float64)
    auto_1k_mean = np.full((nt, nf, 2), np.nan, dtype=np.float64)
    for jf, freq_mhz in enumerate(freqs):
        bg_vis = run_root / "auto_bg" / "day00" / f"F{freq_mhz:03d}_N1" / make_vis_name("bg", "day00", freq_mhz, steps, time_avg_sec)
        one_vis = run_root / "auto_1k" / "day00" / f"F{freq_mhz:03d}_N1" / make_vis_name("1k", "day00", freq_mhz, steps, time_avg_sec)
        bg = read_auto_station_mean(bg_vis)
        one = read_auto_station_mean(one_vis)
        for out_pol, in_pol in enumerate((0, 3)):
            ratio = bg[:, in_pol] / one[:, in_pol]
            if np.nanmax(np.abs(ratio.imag)) > max(1e-8, 1e-8 * np.nanmax(np.abs(ratio.real))):
                print(f"[WARN] Non-negligible T_ant imaginary part at {freq_mhz} MHz pol {in_pol}: {np.nanmax(np.abs(ratio.imag))}")
            t_ant[:, jf, out_pol] = ratio.real
            auto_bg_mean[:, jf, out_pol] = bg[:, in_pol].real
            auto_1k_mean[:, jf, out_pol] = one[:, in_pol].real

    t_sys = t_ant + float(t_rx_k)
    sefd = 2.0 * K_B * t_sys / float(aeff_m2) * 1e26
    denom = math.sqrt(2.0 * 1e6 * float(time_avg_sec))
    sigma_x = sefd[:, :, 0] / denom
    sigma_y = sefd[:, :, 1] / denom
    sigma_pol = np.stack(
        [
            sigma_x,
            np.sqrt(sigma_x * sigma_y),
            np.sqrt(sigma_y * sigma_x),
            sigma_y,
        ],
        axis=2,
    )

    out_npz = run_root / f"thermal_model_Trx{int(round(t_rx_k)):03d}K.npz"
    np.savez_compressed(
        out_npz,
        freqs_mhz=np.asarray(freqs, dtype=np.float64),
        time_index=np.arange(nt, dtype=np.int64),
        time_avg_sec=np.asarray([float(time_avg_sec)]),
        t_rx_k=np.asarray([float(t_rx_k)]),
        aeff_m2=np.asarray([float(aeff_m2)]),
        t_ant_k=t_ant,
        t_sys_k=t_sys,
        sefd_jy=sefd,
        sigma_pol_jy=sigma_pol,
        auto_bg_jy=auto_bg_mean,
        auto_1k_jy_per_k=auto_1k_mean,
    )

    csv_path = run_root / f"thermal_model_Trx{int(round(t_rx_k)):03d}K_time_mean.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "freq_mhz",
                "Tant_X_mean_K",
                "Tant_Y_mean_K",
                "Tsys_X_mean_K",
                "Tsys_Y_mean_K",
                "SEFD_X_mean_Jy",
                "SEFD_Y_mean_Jy",
                "sigma_XX_mean_Jy",
                "sigma_YY_mean_Jy",
            ]
        )
        for jf, freq_mhz in enumerate(freqs):
            writer.writerow(
                [
                    freq_mhz,
                    f"{np.mean(t_ant[:, jf, 0]):.9g}",
                    f"{np.mean(t_ant[:, jf, 1]):.9g}",
                    f"{np.mean(t_sys[:, jf, 0]):.9g}",
                    f"{np.mean(t_sys[:, jf, 1]):.9g}",
                    f"{np.mean(sefd[:, jf, 0]):.9g}",
                    f"{np.mean(sefd[:, jf, 1]):.9g}",
                    f"{np.mean(sigma_pol[:, jf, 0]):.9g}",
                    f"{np.mean(sigma_pol[:, jf, 3]):.9g}",
                ]
            )

    summary = {
        "thermal_npz": str(out_npz),
        "thermal_csv": str(csv_path),
        "freq_mhz_min": float(min(freqs)),
        "freq_mhz_max": float(max(freqs)),
        "nt": nt,
        "nf": nf,
        "t_rx_k": float(t_rx_k),
        "aeff_m2": float(aeff_m2),
        "t_ant_k_min": float(np.nanmin(t_ant)),
        "t_ant_k_max": float(np.nanmax(t_ant)),
        "t_sys_k_min": float(np.nanmin(t_sys)),
        "t_sys_k_max": float(np.nanmax(t_sys)),
        "sigma_pol_jy_min": float(np.nanmin(sigma_pol)),
        "sigma_pol_jy_max": float(np.nanmax(sigma_pol)),
    }
    save_json(run_root / f"thermal_model_Trx{int(round(t_rx_k)):03d}K_summary.json", summary)
    return summary


def manager(args: argparse.Namespace) -> None:
    cfg = load_env(Path(args.config))
    data_root = Path(cfg["DATA_ROOT"])
    sky_dir = Path(args.sky_dir or cfg["SKY_DIR"])
    telescope_dir = Path(args.telescope_dir or cfg["TELESCOPE_DIR"])
    args.telescope_dir = str(telescope_dir)
    args.time_avg_sec = int(args.time_avg_sec or cfg["TIME_INC_SEC"])
    args.start_utc = args.start_utc or cfg["START_UTC"]
    args.steps = int(args.steps or cfg["NUM_TIMES"])
    freqs = list(range(int(args.freq_start), int(args.freq_stop) + 1, int(args.freq_step)))
    gpu_ids = [int(x) for x in str(args.gpu_ids).split(",") if x.strip()]
    if not gpu_ids and not args.compute_only:
        raise SystemExit("No GPU ids supplied.")

    if args.run_root:
        run_root = Path(args.run_root)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = args.tag or f"thermal_auto_gsm2016_1day{args.steps}_{stamp}"
        run_root = data_root / "thermal_noise" / tag
    run_root.mkdir(parents=True, exist_ok=True)
    log = Logger(run_root / "manager.log")
    manifest_path = run_root / "manifest.json"
    manifest = {
        "run_root": str(run_root),
        "created": ts(),
        "config": {
            "sky_dir": str(sky_dir),
            "telescope_dir": str(telescope_dir),
            "freqs_mhz": freqs,
            "start_utc": args.start_utc,
            "steps": int(args.steps),
            "time_avg_sec": int(args.time_avg_sec),
            "unit_nside": int(args.unit_nside),
            "aeff_m2": float(args.aeff_m2),
            "t_rx_k": float(args.t_rx_k),
            "gpu_ids": gpu_ids,
        },
        "jobs": {},
    }
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    save_json(manifest_path, manifest)
    log.write("=== thermal auto-products manager start ===")
    log.write(f"[CFG] run_root={run_root}")
    log.write(f"[CFG] freqs={freqs[0]}-{freqs[-1]} MHz nfreq={len(freqs)} steps={args.steps}")

    if not args.compute_only:
        jobs = build_jobs(run_root, sky_dir, freqs, int(args.steps), int(args.time_avg_sec), args.start_utc)
        if args.max_jobs > 0:
            jobs = jobs[: int(args.max_jobs)]
            log.write(f"[DEBUG] max_jobs={args.max_jobs}; truncated job list")
        run_queue(jobs, gpu_ids, args, log, manifest, manifest_path)
        failed = [k for k, v in manifest.get("jobs", {}).items() if v.get("status") != "done"]
        if failed:
            log.write(f"[ABORT] failed jobs remain: {failed[:8]} count={len(failed)}")
            log.close()
            return

    if not args.skip_compute:
        summary = compute_thermal_products(
            run_root=run_root,
            freqs=freqs,
            steps=int(args.steps),
            time_avg_sec=int(args.time_avg_sec),
            t_rx_k=float(args.t_rx_k),
            aeff_m2=float(args.aeff_m2),
        )
        log.write(f"[THERMAL] {json.dumps(summary, ensure_ascii=False)}")

    log.write("=== thermal auto-products manager end ===")
    log.close()


def build_parser() -> argparse.ArgumentParser:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "paths.env"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(default_config))
    ap.add_argument("--run-root", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sky-dir", default="")
    ap.add_argument("--telescope-dir", default="")
    ap.add_argument("--freq-start", type=int, default=50)
    ap.add_argument("--freq-stop", type=int, default=100)
    ap.add_argument("--freq-step", type=int, default=1)
    ap.add_argument("--gpu-ids", default="2")
    ap.add_argument("--start-utc", default="")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--time-avg-sec", type=int, default=0)
    ap.add_argument("--unit-nside", type=int, default=32)
    ap.add_argument("--aeff-m2", type=float, default=DEFAULT_AEFF_ANT_M2)
    ap.add_argument("--t-rx-k", type=float, default=40.0)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-sources-per-chunk", type=int, default=8192)
    ap.add_argument("--max-time-samples-per-block", type=int, default=8)
    ap.add_argument("--launch-delay-sec", type=float, default=1.0)
    ap.add_argument("--compute-only", action="store_true")
    ap.add_argument("--skip-compute", action="store_true")
    ap.add_argument("--max-jobs", type=int, default=0)

    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--kind", choices=["bg", "1k"], default="bg")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--freq-mhz", type=int)
    ap.add_argument("--sky-fits", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--vis-path", default="")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.worker:
        missing = [name for name in ("gpu", "freq_mhz", "out_dir", "vis_path") if getattr(args, name) in (None, "")]
        if missing:
            raise SystemExit(f"Worker missing args: {missing}")
        raise SystemExit(worker(args))
    manager(args)


if __name__ == "__main__":
    main()

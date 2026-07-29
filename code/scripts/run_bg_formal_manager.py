#!/usr/bin/env python3
"""Run a formal per-frequency GSM foreground-only OSKAR simulation."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_DYNAMIC", "false")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")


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


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "").replace(".0", ""))


def day_start_utc(start_utc: str, day_idx: int) -> str:
    return (parse_time(start_utc) + timedelta(days=day_idx)).strftime("%Y-%m-%d %H:%M:%S")


def vis_header_ok(vis_path: Path, expect_nch: int, expect_nt: int, expect_freq_hz: Optional[float] = None) -> bool:
    if not vis_path.is_file():
        return False
    try:
        import oskar

        hdr, _ = oskar.VisHeader.read(str(vis_path))
        def attr(name: str):
            value = getattr(hdr, name)
            return value() if callable(value) else value

        nch = int(attr("num_channels_total"))
        nt = int(attr("num_times_total"))
        f0 = float(attr("freq_start_hz"))
        if nch != expect_nch or nt != expect_nt:
            return False
        if expect_freq_hz is not None and abs(f0 - expect_freq_hz) > 0.5:
            return False
        return True
    except Exception:
        return False


@dataclass
class Job:
    tag: str
    freq_mhz: int
    out_dir: str
    vis_path: str
    sky_fits: str
    start_utc: str
    steps: int
    time_avg_sec: int
    retries: int = 0


def make_vis_name(parent_tag: str, freq_mhz: int, steps: int, time_avg_sec: int) -> str:
    return f"vis_{parent_tag}_F{freq_mhz:03d}_{steps}steps_{time_avg_sec}s.vis"


def build_settings_and_run(args: argparse.Namespace) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import oskar
    from astropy.coordinates import EarthLocation
    from astropy.time import Time
    import astropy.units as u

    telescope_dir = Path(args.telescope_dir)
    vals = (telescope_dir / "position.txt").read_text(encoding="utf-8").split()
    lon_deg, lat_deg = float(vals[0]), float(vals[1])
    loc = EarthLocation(lon=lon_deg * u.deg, lat=lat_deg * u.deg)
    lst_deg = Time(args.start_utc, scale="utc").sidereal_time("mean", longitude=loc.lon).deg
    ra_deg, dec_deg = float(lst_deg), float(lat_deg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "run.log")
    vis_path = Path(args.vis_path)
    freq_hz = float(args.freq_mhz) * 1e6
    try:
        if vis_header_ok(vis_path, expect_nch=1, expect_nt=int(args.steps), expect_freq_hz=freq_hz):
            log.write(f"[SKIP] completed vis exists: {vis_path}")
            return 0

        sky_fits = Path(args.sky_fits)
        if not sky_fits.is_file():
            raise FileNotFoundError(f"Missing sky FITS: {sky_fits}")

        sky = oskar.Sky.from_fits_file(
            str(sky_fits),
            frequency_hz=freq_hz,
            spectral_index=0.0,
            precision="double",
        )
        log.write(
            f"[SKY] freq={args.freq_mhz} MHz file={sky_fits} "
            f"sources={sky.num_sources} spectral_index=0"
        )

        s = oskar.SettingsTree("oskar_sim_interferometer")
        s["simulator/use_gpus"] = True
        s["simulator/double_precision"] = True
        s["simulator/num_devices"] = 1
        s["simulator/cuda_device_ids"] = "0"
        s["simulator/max_sources_per_chunk"] = int(args.max_sources_per_chunk)
        s["simulator/keep_log_file"] = False
        s["simulator/write_status_to_log_file"] = False

        s["observation/mode"] = "Drift scan"
        s["observation/start_frequency_hz"] = freq_hz
        s["observation/num_channels"] = 1
        s["observation/frequency_inc_hz"] = 1e6
        s["observation/phase_centre_ra_deg"] = ra_deg
        s["observation/phase_centre_dec_deg"] = dec_deg
        s["observation/start_time_utc"] = args.start_utc
        s["observation/num_time_steps"] = int(args.steps)
        s["observation/length"] = str(int(args.steps * args.time_avg_sec))

        s["telescope/input_directory"] = str(telescope_dir)
        s["telescope/allow_station_beam_duplication"] = True
        s["telescope/pol_mode"] = "Full"
        s["telescope/aperture_array/element_pattern/enable_numerical"] = True
        s["telescope/normalise_beams_at_phase_centre"] = True

        s["interferometer/time_average_sec"] = float(args.time_avg_sec)
        s["interferometer/oskar_vis_filename"] = str(vis_path)
        s["interferometer/ms_filename"] = ""
        s["interferometer/max_time_samples_per_block"] = int(args.max_time_samples_per_block)
        s["interferometer/max_channels_per_block"] = 1

        tel = oskar.Telescope(settings=s)
        sim = oskar.Interferometer(settings=s)
        sim.set_telescope_model(tel)
        sim.set_sky_model(sky)

        log.write(
            f"[RUN] GPU{args.gpu} freq={args.freq_mhz} MHz steps={args.steps} "
            f"time_avg={args.time_avg_sec}s -> {vis_path}"
        )
        t0 = time.time()
        sim.run()
        wall = time.time() - t0
        ok = vis_header_ok(vis_path, expect_nch=1, expect_nt=int(args.steps), expect_freq_hz=freq_hz)
        log.write(f"[OK] wall={wall:.2f}s header_ok={ok} -> {vis_path}")
        return 0 if ok else 2
    except Exception as exc:
        log.write(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    finally:
        log.close()


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def launch_worker(job: Job, gpu: int, args: argparse.Namespace, log_path: Path):
    cmd = [
        sys.executable,
        __file__,
        "--worker",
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
        "--max-sources-per-chunk",
        str(args.max_sources_per_chunk),
        "--max-time-samples-per-block",
        str(args.max_time_samples_per_block),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=job.out_dir)
    return proc, fh


def run_queue(
    jobs: List[Job],
    gpu_ids: List[int],
    args: argparse.Namespace,
    mlog: Logger,
    manifest: dict,
    manifest_path: Path,
) -> None:
    pending = list(jobs)
    running: Dict[int, dict] = {}
    free_gpus = list(gpu_ids)
    while pending or running:
        while pending and free_gpus:
            job = pending.pop(0)
            freq_hz = job.freq_mhz * 1e6
            if vis_header_ok(Path(job.vis_path), 1, job.steps, freq_hz):
                manifest["jobs"][job.tag] = {"status": "done", "retries": job.retries, "vis": job.vis_path}
                mlog.write(f"[SKIP] {job.tag} already complete")
                save_manifest(manifest_path, manifest)
                continue
            gpu = free_gpus.pop(0)
            proc, fh = launch_worker(job, gpu, args, Path(job.out_dir) / "worker.out")
            running[proc.pid] = {"proc": proc, "fh": fh, "gpu": gpu, "job": job, "t0": time.time()}
            manifest["jobs"][job.tag] = {
                "status": "running",
                "pid": proc.pid,
                "gpu": gpu,
                "retries": job.retries,
                "vis": job.vis_path,
            }
            save_manifest(manifest_path, manifest)
            mlog.write(f"[LAUNCH] pid={proc.pid} GPU{gpu} {job.tag}")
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
            job: Job = info["job"]
            free_gpus.append(gpu)
            wall = time.time() - float(info["t0"])
            if ret == 0 and vis_header_ok(Path(job.vis_path), 1, job.steps, job.freq_mhz * 1e6):
                manifest["jobs"][job.tag] = {
                    "status": "done",
                    "pid": pid,
                    "gpu": gpu,
                    "retries": job.retries,
                    "wall_s": wall,
                    "vis": job.vis_path,
                }
                mlog.write(f"[DONE] pid={pid} GPU{gpu} {job.tag} wall={wall:.1f}s")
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
                mlog.write(f"[RETRY] pid={pid} ret={ret} {job.tag} retry={job.retries}")
            else:
                manifest["jobs"][job.tag] = {
                    "status": "failed",
                    "pid": pid,
                    "gpu": gpu,
                    "ret": ret,
                    "retries": job.retries,
                    "vis": job.vis_path,
                }
                mlog.write(f"[FAIL] pid={pid} ret={ret} {job.tag}")
            save_manifest(manifest_path, manifest)

        time.sleep(3)


def build_jobs(
    root: Path,
    sky_dir: Path,
    freqs: List[int],
    start_utc: str,
    steps: int,
    time_avg_sec: int,
    prefix: str,
    sky_model: str,
) -> List[Job]:
    jobs: List[Job] = []
    for freq_mhz in freqs:
        sub = root / f"F{freq_mhz:03d}_N1"
        parent_tag = root.name
        vis = sub / make_vis_name(parent_tag, freq_mhz, steps, time_avg_sec)
        sky = sky_dir / (
            f"{sky_model}_TRJ_{freq_mhz:03d}MHz_equatorial_"
            f"nside{Path(sky_dir).name.split('nside')[-1]}.fits"
        )
        jobs.append(
            Job(
                tag=f"{prefix}/F{freq_mhz:03d}_N1",
                freq_mhz=freq_mhz,
                out_dir=str(sub),
                vis_path=str(vis),
                sky_fits=str(sky),
                start_utc=start_utc,
                steps=steps,
                time_avg_sec=time_avg_sec,
            )
        )
    return jobs


def run_manager(args: argparse.Namespace) -> None:
    cfg = load_env(Path(args.config))
    sky_model = str(args.sky_model).strip().lower()
    if sky_model not in {"gsm2008", "gsm2016"}:
        raise SystemExit(f"Unsupported sky model: {sky_model!r}")
    bg_vis_dir = Path(args.bg_vis_dir or cfg["BG_VIS_DIR"])
    sky_dir = Path(args.sky_dir or cfg["SKY_DIR"])
    telescope_dir = Path(args.telescope_dir or cfg["TELESCOPE_DIR"])
    args.telescope_dir = str(telescope_dir)
    time_avg_sec = int(args.time_avg_sec or cfg["TIME_INC_SEC"])
    start_utc = args.start_utc or cfg["START_UTC"]
    freqs = list(range(int(args.freq_start), int(args.freq_stop) + 1, int(args.freq_step)))
    gpu_ids = [int(x) for x in str(args.gpu_ids).split(",") if x.strip()]
    if not gpu_ids:
        raise SystemExit("No GPU ids supplied.")

    if args.run_root:
        run_root = Path(args.run_root)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = args.tag or f"bg_formal_{sky_model}_nside{cfg.get('SKY_NSIDE', '256')}_1day{args.steps}_{stamp}"
        run_root = bg_vis_dir / tag
    run_root.mkdir(parents=True, exist_ok=True)
    mlog = Logger(run_root / "manager.log")
    manifest_path = run_root / "manifest.json"
    manifest = {
        "run_root": str(run_root),
        "created": ts(),
        "config": {
            "sky_dir": str(sky_dir),
            "sky_model": sky_model,
            "telescope_dir": str(telescope_dir),
            "freqs_mhz": freqs,
            "gpu_ids": gpu_ids,
            "start_utc": start_utc,
            "days": int(args.days),
            "steps": int(args.steps),
            "time_avg_sec": time_avg_sec,
            "smoke_steps": int(args.smoke_steps),
            "skip_smoke": bool(args.skip_smoke),
            "max_sources_per_chunk": int(args.max_sources_per_chunk),
            "max_time_samples_per_block": int(args.max_time_samples_per_block),
        },
        "jobs": {},
    }
    save_manifest(manifest_path, manifest)

    mlog.write("=== BG formal manager start ===")
    mlog.write(f"[CFG] root={run_root}")
    mlog.write(f"[CFG] GPUs={gpu_ids} freqs={freqs[0]}-{freqs[-1]} MHz nfreq={len(freqs)}")
    mlog.write(f"[CFG] sky_dir={sky_dir}")

    if not args.skip_smoke:
        smoke_root = run_root / "smoke"
        smoke_jobs = build_jobs(
            smoke_root,
            sky_dir,
            freqs,
            start_utc,
            int(args.smoke_steps),
            time_avg_sec,
            "smoke",
            sky_model,
        )
        mlog.write(f"[SMOKE] jobs={len(smoke_jobs)} steps={args.smoke_steps}")
        run_queue(smoke_jobs, gpu_ids, args, mlog, manifest, manifest_path)
        failed = [k for k, v in manifest["jobs"].items() if k.startswith("smoke/") and v.get("status") != "done"]
        if failed:
            mlog.write(f"[ABORT] smoke failed: {failed}")
            mlog.close()
            return
        mlog.write("[SMOKE] complete")
    else:
        mlog.write("[SMOKE] skipped")

    for day in range(int(args.days)):
        day_tag = f"day{day:02d}"
        day_root = run_root / "days" / day_tag
        utc = day_start_utc(start_utc, day)
        jobs = build_jobs(
            day_root,
            sky_dir,
            freqs,
            utc,
            int(args.steps),
            time_avg_sec,
            f"days/{day_tag}",
            sky_model,
        )
        mlog.write(f"[DAY] {day_tag} start_utc={utc} jobs={len(jobs)} steps={args.steps}")
        run_queue(jobs, gpu_ids, args, mlog, manifest, manifest_path)

    mlog.write("=== BG formal manager end ===")
    mlog.close()


def build_parser() -> argparse.ArgumentParser:
    default_config = Path(__file__).resolve().parents[1] / "configs" / "paths.env"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(default_config))
    ap.add_argument("--run-root", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sky-dir", default="")
    ap.add_argument("--sky-model", default="gsm2016", choices=("gsm2008", "gsm2016"))
    ap.add_argument("--bg-vis-dir", default="")
    ap.add_argument("--telescope-dir", default="")
    ap.add_argument("--freq-start", type=int, default=50)
    ap.add_argument("--freq-stop", type=int, default=100)
    ap.add_argument("--freq-step", type=int, default=1)
    ap.add_argument("--gpu-ids", default="2")
    ap.add_argument("--start-utc", default="")
    ap.add_argument("--days", type=int, default=1)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--time-avg-sec", type=int, default=0)
    ap.add_argument("--smoke-steps", type=int, default=10)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-sources-per-chunk", type=int, default=8192)
    ap.add_argument("--max-time-samples-per-block", type=int, default=8)
    ap.add_argument("--launch-delay-sec", type=float, default=1.0)

    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--freq-mhz", type=int)
    ap.add_argument("--sky-fits", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--vis-path", default="")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.worker:
        missing = [name for name in ("gpu", "freq_mhz", "sky_fits", "out_dir", "vis_path") if getattr(args, name) in (None, "")]
        if missing:
            raise SystemExit(f"Worker missing args: {missing}")
        raise SystemExit(build_settings_and_run(args))
    run_manager(args)


if __name__ == "__main__":
    main()

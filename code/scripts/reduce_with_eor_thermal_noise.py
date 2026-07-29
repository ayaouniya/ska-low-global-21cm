#!/usr/bin/env python3
"""Matched global-signal reducer with in-memory EoR and thermal-noise injection.

This is the first formal extraction step for the SKA-Low short-baseline
simulation. It reads foreground/background visibilities, the 1 K global
monopole kernel, an optional EoR template, and a precomputed thermal-noise
model. It does not write noisy visibility files. Instead it constructs the
requested visibility mode in memory and applies the matched estimator

    T_hat = Re[sum K* V / sigma^2] / sum |K|^2 / sigma^2

for each time and frequency.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from program_paths import (
    SUPPORT_DIR,
    TEMPLATE_DIR,
    THERMAL_MODEL,
    WORK_ROOT,
)

OLD_PROCESS_DIR = SUPPORT_DIR
if str(OLD_PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_PROCESS_DIR))

import vis_reduction as vr  # noqa: E402


C_LIGHT = 2.99792458e8
DEFAULT_DAY_DIR = str(WORK_ROOT / "foreground_visibilities" / "day00")
DEFAULT_BEAM_VIS = str(WORK_ROOT / "uniform_sky_response.vis")
DEFAULT_TEMPLATE_NPZ = str(TEMPLATE_DIR / "globalemu_standard.npz")
DEFAULT_THERMAL_NPZ = str(THERMAL_MODEL)
DEFAULT_OUT_DIR = str(WORK_ROOT / "reduced")
VALID_MODES = {
    "eor_only": (False, True, False),
    "bg_only": (True, False, False),
    "bg_eor": (True, True, False),
    "noise_only": (False, False, True),
    "bg_noise": (True, False, True),
    "bg_eor_noise": (True, True, True),
}


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git_commit(path: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def parse_blocks(spec: str) -> List[Tuple[int, int]]:
    if not spec.strip():
        return [(f, 1) for f in range(50, 101)]
    out: List[Tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(":")
        out.append((int(a), int(b)))
    return sorted(out)


def parse_int_list(spec: str) -> Tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not vals:
        raise ValueError("Expected at least one integer index.")
    return vals


class FlexibleSegmentedDayReader:
    """Segmented reader that accepts both F50_N1 and F050_N1 directory names."""

    def __init__(self, day_dir: Path, blocks: List[Tuple[int, int]], vis_glob: str = "*.vis"):
        self.day_dir = Path(day_dir)
        self.blocks = sorted(blocks, key=lambda x: x[0])
        self.readers: List[Tuple[int, int, vr.OskarVisReader, Path]] = []
        if not self.day_dir.is_dir():
            raise FileNotFoundError(f"Day directory not found: {self.day_dir}")
        for f0, n in self.blocks:
            candidates = [self.day_dir / f"F{f0:03d}_N{n}", self.day_dir / f"F{f0}_N{n}"]
            errors = []
            for sub in candidates:
                try:
                    vis = vr.find_latest_vis(sub, vis_glob)
                    break
                except FileNotFoundError as exc:
                    errors.append(str(exc))
            else:
                raise FileNotFoundError("; ".join(errors))
            rd = vr.OskarVisReader(str(vis))
            if int(rd.dims["nc"]) != int(n):
                raise RuntimeError(f"Segment {vis} channels mismatch: expected {n}, got {int(rd.dims['nc'])}")
            self.readers.append((f0, n, rd, vis))

        nts = [int(rd.dims["nt"]) for _, _, rd, _ in self.readers]
        nbls = [int(rd.dims["nbl"]) for _, _, rd, _ in self.readers]
        npols = [int(rd.dims["npol"]) for _, _, rd, _ in self.readers]
        if len(set(nts)) != 1:
            raise RuntimeError(f"Segment nt mismatch: {nts}")
        if len(set(nbls)) != 1:
            raise RuntimeError(f"Segment nbl mismatch: {nbls}")
        if len(set(npols)) != 1:
            raise RuntimeError(f"Segment npol mismatch: {npols}")
        self.nt = nts[0]
        self.nbl = nbls[0]
        self.npol = npols[0]
        self._freqs = np.concatenate([rd.freqs_hz() for _, _, rd, _ in self.readers])
        self.nc = self._freqs.size

    def freqs_hz(self) -> np.ndarray:
        return self._freqs.copy()

    def uv_first_block(self) -> Tuple[np.ndarray, np.ndarray]:
        _, _, rd0, _ = self.readers[0]
        return rd0.uv_first_block()

    def iter_time_slices(
        self,
        reorder_to: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        max_times: int = 0,
    ):
        nt_read = self.nt if max_times <= 0 else min(self.nt, max_times)
        for t in range(nt_read):
            chunks = []
            for _, n, rd, _ in self.readers:
                arr, rep = rd.read_time_slice(t, reorder_to=reorder_to)
                if not rep["ok"]:
                    raise RuntimeError(f"Segment read failed at t={t}")
                chunks.append(arr[:n, :, :])
            yield t, np.concatenate(chunks, axis=0)


def _first_existing_key(npz: np.lib.npyio.NpzFile, keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        if key in npz:
            return key
    return None


def load_eor_template_k(freqs_mhz: np.ndarray, template_npz: str) -> Tuple[np.ndarray, Dict[str, object]]:
    data = np.load(template_npz)
    freq_key = _first_existing_key(data, ["freqs_mhz", "freq_mhz", "nu_mhz"])
    if freq_key is not None:
        src_freq_mhz = np.asarray(data[freq_key], dtype=float)
    elif "freqs_hz" in data:
        src_freq_mhz = np.asarray(data["freqs_hz"], dtype=float) / 1e6
        freq_key = "freqs_hz"
    else:
        raise KeyError(f"Could not find frequency key in {template_npz}. Keys: {list(data.files)}")

    sig_key = _first_existing_key(data, ["signal_K", "T21_K"])
    unit = "K"
    if sig_key is None:
        sig_key = _first_existing_key(data, ["signal_mK", "T21_mK"])
        unit = "mK"
    if sig_key is None:
        raise KeyError(f"Could not find signal key in {template_npz}. Keys: {list(data.files)}")

    signal = np.asarray(data[sig_key], dtype=float)
    if signal.shape != src_freq_mhz.shape:
        raise RuntimeError(
            f"Template frequency/signal shape mismatch: {freq_key}={src_freq_mhz.shape}, {sig_key}={signal.shape}"
        )
    if unit == "mK":
        signal = signal / 1000.0

    order = np.argsort(src_freq_mhz)
    src_freq_mhz = src_freq_mhz[order]
    signal = signal[order]
    if freqs_mhz.min() < src_freq_mhz.min() - 1e-6 or freqs_mhz.max() > src_freq_mhz.max() + 1e-6:
        raise RuntimeError(
            f"Target frequencies {freqs_mhz.min()}-{freqs_mhz.max()} MHz are outside "
            f"template range {src_freq_mhz.min()}-{src_freq_mhz.max()} MHz."
        )
    out = np.interp(freqs_mhz, src_freq_mhz, signal)
    return out.astype(float), {
        "path": str(template_npz),
        "freq_key": str(freq_key),
        "signal_key": str(sig_key),
        "signal_unit_in_file": unit,
        "src_freq_min_mhz": float(src_freq_mhz.min()),
        "src_freq_max_mhz": float(src_freq_mhz.max()),
        "template_min_K": float(np.nanmin(out)),
        "template_max_K": float(np.nanmax(out)),
    }


def _interp_freq_array(src_freq_mhz: np.ndarray, values: np.ndarray, dst_freq_mhz: np.ndarray) -> np.ndarray:
    src_freq_mhz = np.asarray(src_freq_mhz, dtype=float)
    dst_freq_mhz = np.asarray(dst_freq_mhz, dtype=float)
    order = np.argsort(src_freq_mhz)
    src_freq_mhz = src_freq_mhz[order]
    values = np.asarray(values)[..., order, :]

    # Exact integer grids are the normal case; preserve values without interpolation.
    idx = []
    for f in dst_freq_mhz:
        match = np.where(np.isclose(src_freq_mhz, f, rtol=0.0, atol=1e-6))[0]
        if match.size == 0:
            idx = []
            break
        idx.append(int(match[0]))
    if idx:
        return values[..., np.asarray(idx), :]

    # Fallback for future non-integer grids.
    if values.ndim != 3:
        raise RuntimeError(f"Frequency interpolation fallback expects (nt,nf,npol), got {values.shape}")
    out = np.empty((values.shape[0], dst_freq_mhz.size, values.shape[2]), dtype=float)
    for it in range(values.shape[0]):
        for ip in range(values.shape[2]):
            out[it, :, ip] = np.interp(dst_freq_mhz, src_freq_mhz, values[it, :, ip])
    return out


def load_thermal_sigma_jy(
    thermal_npz: str,
    freqs_mhz: np.ndarray,
    nt_read: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    data = np.load(thermal_npz)
    if "freqs_mhz" in data:
        src_freq_mhz = np.asarray(data["freqs_mhz"], dtype=float)
    elif "freq_mhz" in data:
        src_freq_mhz = np.asarray(data["freq_mhz"], dtype=float)
    else:
        raise KeyError(f"Could not find thermal frequency key in {thermal_npz}. Keys: {list(data.files)}")
    if "sigma_pol_jy" not in data:
        raise KeyError(f"{thermal_npz} does not contain sigma_pol_jy. Keys: {list(data.files)}")
    sigma = np.asarray(data["sigma_pol_jy"], dtype=float)
    if sigma.ndim != 3:
        raise RuntimeError(f"sigma_pol_jy should have shape (nt,nf,npol), got {sigma.shape}")
    if nt_read > sigma.shape[0]:
        raise RuntimeError(f"Requested nt={nt_read}, but thermal model only has nt={sigma.shape[0]}")
    sigma = _interp_freq_array(src_freq_mhz, sigma[:nt_read], freqs_mhz)
    if not np.all(np.isfinite(sigma)) or np.nanmin(sigma) <= 0:
        raise RuntimeError("Thermal sigma contains non-finite or non-positive values after selection.")
    return sigma.astype(float), {
        "path": str(thermal_npz),
        "src_freq_min_mhz": float(np.nanmin(src_freq_mhz)),
        "src_freq_max_mhz": float(np.nanmax(src_freq_mhz)),
        "nt_available": int(np.asarray(data["sigma_pol_jy"]).shape[0]),
        "sigma_min_jy": float(np.nanmin(sigma)),
        "sigma_max_jy": float(np.nanmax(sigma)),
    }


def select_kernel_channels(
    beam_reader: vr.OskarVisReader,
    target_freqs_hz: np.ndarray,
    reorder_to: Tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    kernel_full, rep = beam_reader.read_time_slice(0, reorder_to=reorder_to)
    if not rep["ok"]:
        raise RuntimeError("Failed to read beam-kernel channels.")
    beam_freqs_hz = beam_reader.freqs_hz()
    target_freqs_mhz = target_freqs_hz / 1e6
    beam_freqs_mhz = beam_freqs_hz / 1e6
    idx = []
    for f in target_freqs_mhz:
        match = np.where(np.isclose(beam_freqs_mhz, f, rtol=0.0, atol=1e-6))[0]
        if match.size == 0:
            raise RuntimeError(f"Beam kernel does not contain target frequency {f:.9g} MHz")
        idx.append(int(match[0]))
    return np.asarray(kernel_full[np.asarray(idx), :, :], dtype=np.complex128)


def mode_components(mode: str, no_bg: bool, no_eor: bool, no_noise: bool) -> Tuple[bool, bool, bool]:
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid: {sorted(VALID_MODES)}")
    use_bg, use_eor, use_noise = VALID_MODES[mode]
    if no_bg:
        use_bg = False
    if no_eor:
        use_eor = False
    if no_noise:
        use_noise = False
    return use_bg, use_eor, use_noise


def matched_reduce_time_slice(
    vis_slice: np.ndarray,
    kernel_slice: np.ndarray,
    ss_masks: np.ndarray,
    sigma_pol_jy_t: np.ndarray,
    pol_indices: Sequence[int],
    kernel_amp_rel_thresh: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nc, nbl, npol = kernel_slice.shape
    if vis_slice.shape != kernel_slice.shape:
        raise RuntimeError(f"vis/kernel shape mismatch: {vis_slice.shape} vs {kernel_slice.shape}")
    if sigma_pol_jy_t.shape[0] != nc:
        raise RuntimeError(f"sigma frequency mismatch: {sigma_pol_jy_t.shape} vs nc={nc}")
    for p in pol_indices:
        if p < 0 or p >= npol:
            raise RuntimeError(f"pol index {p} out of range for npol={npol}")

    t_hat = np.full(nc, np.nan, dtype=float)
    sigma_t = np.full(nc, np.nan, dtype=float)
    numerator_real = np.full(nc, np.nan, dtype=float)
    i_diag = np.full(nc, np.nan, dtype=float)
    i_diag_k = np.full(nc, np.nan, dtype=float)
    denom_out = np.zeros(nc, dtype=float)
    valid_mask = np.zeros(nc, dtype=bool)
    n_terms = np.zeros(nc, dtype=np.int32)

    for ic in range(nc):
        base_mask = ss_masks[ic]
        if not np.any(base_mask):
            continue
        num = 0.0 + 0.0j
        den = 0.0
        used = 0
        for p in pol_indices:
            sigma = float(sigma_pol_jy_t[ic, p])
            if not np.isfinite(sigma) or sigma <= 0:
                continue
            Kp = kernel_slice[ic, :, p]
            Vp = vis_slice[ic, :, p]
            finite = base_mask & np.isfinite(Kp) & np.isfinite(Vp)
            if not np.any(finite):
                continue
            amp = np.abs(Kp[finite])
            med_amp = np.nanmedian(amp)
            if not np.isfinite(med_amp) or med_amp <= 0:
                continue
            valid = finite & (np.abs(Kp) > med_amp * float(kernel_amp_rel_thresh))
            if not np.any(valid):
                continue
            inv_var = 1.0 / (sigma * sigma)
            num += np.sum(np.conjugate(Kp[valid]) * Vp[valid]) * inv_var
            den += np.sum(np.abs(Kp[valid]) ** 2) * inv_var
            used += int(np.count_nonzero(valid))
        if den > 0 and used > 0:
            numerator_real[ic] = float(num.real)
            i_diag[ic] = float(num.imag)
            t_hat[ic] = float(num.real / den)
            i_diag_k[ic] = float(num.imag / den)
            sigma_t[ic] = float(math.sqrt(1.0 / den))
            denom_out[ic] = float(den)
            valid_mask[ic] = True
            n_terms[ic] = used
    return t_hat, sigma_t, numerator_real, i_diag, i_diag_k, denom_out, valid_mask, n_terms


def add_eor_in_place(vis: np.ndarray, kernel: np.ndarray, template_k: np.ndarray, pol_indices: Sequence[int]) -> None:
    for p in pol_indices:
        vis[:, :, p] += kernel[:, :, p] * template_k[:, None]


def add_noise_in_place(
    vis: np.ndarray,
    sigma_pol_jy_t: np.ndarray,
    pol_indices: Sequence[int],
    rng: np.random.Generator,
) -> None:
    nc, nbl, _ = vis.shape
    for p in pol_indices:
        sigma = sigma_pol_jy_t[:, p]
        nr = rng.standard_normal((nc, nbl))
        ni = rng.standard_normal((nc, nbl))
        vis[:, :, p] += sigma[:, None] * (nr + 1j * ni)


def time_iterator(
    reader: FlexibleSegmentedDayReader,
    use_bg: bool,
    reorder_to: Tuple[np.ndarray, np.ndarray],
    max_times: int,
) -> Iterable[Tuple[int, Optional[np.ndarray]]]:
    nt_read = reader.nt if max_times <= 0 else min(reader.nt, max_times)
    if use_bg:
        yield from reader.iter_time_slices(reorder_to=reorder_to, max_times=max_times)
    else:
        for t in range(nt_read):
            yield t, None


def write_time_mean_csv(path: Path, freqs_mhz: np.ndarray, t_hat: np.ndarray, sigma_t: np.ndarray, template: np.ndarray) -> None:
    rows = []
    for j, f in enumerate(freqs_mhz):
        finite = np.isfinite(t_hat[:, j]) & np.isfinite(sigma_t[:, j]) & (sigma_t[:, j] > 0)
        if np.any(finite):
            w = 1.0 / np.square(sigma_t[finite, j])
            mean = float(np.sum(w * t_hat[finite, j]) / np.sum(w))
            err = float(math.sqrt(1.0 / np.sum(w)))
            std = float(np.std(t_hat[finite, j]))
            n = int(np.count_nonzero(finite))
        else:
            mean = err = std = float("nan")
            n = 0
        rows.append((float(f), float(template[j]), mean, err, std, n))
    header = "freq_mhz,T21_template_K,T_hat_weighted_mean_K,sigma_mean_K,time_std_K,n_time"
    np.savetxt(path, np.asarray(rows), delimiter=",", header=header, comments="")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--day-dir", default=DEFAULT_DAY_DIR)
    ap.add_argument("--beam-vis", default=DEFAULT_BEAM_VIS)
    ap.add_argument("--template-npz", default=DEFAULT_TEMPLATE_NPZ)
    ap.add_argument("--thermal-npz", default=DEFAULT_THERMAL_NPZ)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--blocks", default="", help="Segment list like 50:1,51:1. Empty means F050-F100 one-channel segments.")
    ap.add_argument("--vis-glob", default="*.vis")
    ap.add_argument("--rho-max", type=float, default=1.0)
    ap.add_argument("--fmin-mhz", type=float, default=50.0)
    ap.add_argument("--fmax-mhz", type=float, default=100.0)
    ap.add_argument("--pol-indices", default="0,3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=sorted(VALID_MODES), default="bg_eor_noise")
    ap.add_argument("--max-times", type=int, default=0)
    ap.add_argument("--kernel-amp-rel-thresh", type=float, default=1e-6)
    ap.add_argument("--no-bg", action="store_true")
    ap.add_argument("--no-eor", action="store_true")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--progress-every", type=int, default=20)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_label = f"seed{int(args.seed):04d}"
    out_npz = out_dir / f"reduced_{args.mode}_{seed_label}.npz"
    out_json = out_dir / f"reduced_{args.mode}_{seed_label}.json"
    out_csv = out_dir / f"reduced_{args.mode}_{seed_label}_time_mean.csv"
    if out_npz.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_npz}. Use --overwrite to replace it.")

    blocks = parse_blocks(args.blocks)
    pol_indices = parse_int_list(args.pol_indices)
    use_bg, use_eor, use_noise = mode_components(args.mode, args.no_bg, args.no_eor, args.no_noise)
    log(f"Mode {args.mode}: use_bg={use_bg} use_eor={use_eor} use_noise={use_noise}")

    reader = FlexibleSegmentedDayReader(Path(args.day_dir), blocks=blocks, vis_glob=args.vis_glob)
    freqs_hz_all = reader.freqs_hz()
    freqs_mhz_all = freqs_hz_all / 1e6
    select = (freqs_mhz_all >= float(args.fmin_mhz)) & (freqs_mhz_all <= float(args.fmax_mhz))
    if not np.any(select):
        raise RuntimeError(f"No frequencies selected by {args.fmin_mhz}-{args.fmax_mhz} MHz")
    selected_idx = np.where(select)[0]
    freqs_hz = freqs_hz_all[selected_idx]
    freqs_mhz = freqs_mhz_all[selected_idx]
    nt_read = reader.nt if int(args.max_times) <= 0 else min(reader.nt, int(args.max_times))

    u_ref, v_ref = reader.uv_first_block()
    beam_reader = vr.OskarVisReader(str(args.beam_vis))
    kernel_all = select_kernel_channels(beam_reader, freqs_hz_all, reorder_to=(u_ref, v_ref))
    kernel = kernel_all[selected_idx]
    if kernel.shape[1] != reader.nbl:
        raise RuntimeError(f"Kernel/data baseline mismatch: {kernel.shape[1]} vs {reader.nbl}")

    template_all_k, template_info = load_eor_template_k(freqs_mhz_all, args.template_npz)
    template_k = template_all_k[selected_idx]
    sigma_all_jy, thermal_info = load_thermal_sigma_jy(args.thermal_npz, freqs_mhz_all, nt_read=nt_read)
    sigma_jy = sigma_all_jy[:, selected_idx, :]

    ss_masks_all = vr.short_baseline_masks(freqs_hz_all, u_ref, v_ref, rho_max=float(args.rho_max))
    ss_masks = ss_masks_all[selected_idx]
    selected_baselines = np.count_nonzero(ss_masks, axis=1).astype(np.int32)
    if np.any(selected_baselines <= 0):
        raise RuntimeError("At least one selected frequency has zero short baselines.")

    rng = np.random.default_rng(int(args.seed))
    npol = int(reader.npol)
    shape = (nt_read, freqs_mhz.size)
    T_hat = np.full(shape, np.nan, dtype=np.float64)
    sigma_T = np.full(shape, np.nan, dtype=np.float64)
    numerator_real = np.full(shape, np.nan, dtype=np.float64)
    I_diag = np.full(shape, np.nan, dtype=np.float64)
    I_diag_K = np.full(shape, np.nan, dtype=np.float64)
    denominator = np.zeros(shape, dtype=np.float64)
    valid_mask = np.zeros(shape, dtype=bool)
    n_terms = np.zeros(shape, dtype=np.int32)
    time_index = np.arange(nt_read, dtype=np.int64)

    log(
        f"Reducing nt={nt_read}, nf={freqs_mhz.size}, nbl={reader.nbl}, pol={pol_indices}, "
        f"rho_max={args.rho_max}"
    )
    for row, (t, bg_vis_all) in enumerate(time_iterator(reader, use_bg=use_bg, reorder_to=(u_ref, v_ref), max_times=int(args.max_times))):
        if use_bg:
            assert bg_vis_all is not None
            vis = np.asarray(bg_vis_all[selected_idx], dtype=np.complex128).copy()
        else:
            vis = np.zeros((freqs_mhz.size, reader.nbl, npol), dtype=np.complex128)

        if use_eor:
            add_eor_in_place(vis, kernel, template_k, pol_indices)
        if use_noise:
            add_noise_in_place(vis, sigma_jy[row], pol_indices, rng)

        out = matched_reduce_time_slice(
            vis_slice=vis,
            kernel_slice=kernel,
            ss_masks=ss_masks,
            sigma_pol_jy_t=sigma_jy[row],
            pol_indices=pol_indices,
            kernel_amp_rel_thresh=float(args.kernel_amp_rel_thresh),
        )
        (
            T_hat[row],
            sigma_T[row],
            numerator_real[row],
            I_diag[row],
            I_diag_K[row],
            denominator[row],
            valid_mask[row],
            n_terms[row],
        ) = out
        time_index[row] = int(t)
        if (row + 1) % max(1, int(args.progress_every)) == 0:
            log(f"Processed {row + 1}/{nt_read} time samples")

    finite_t = np.isfinite(T_hat)
    finite_sig = np.isfinite(sigma_T) & (sigma_T > 0)
    if not np.any(finite_t & finite_sig):
        raise RuntimeError("No valid matched-reduction samples were produced.")

    np.savez_compressed(
        out_npz,
        freqs_mhz=freqs_mhz_all.astype(np.float64),
        selected_freqs_mhz=freqs_mhz.astype(np.float64),
        selected_freq_indices=selected_idx.astype(np.int64),
        time_index=time_index,
        T_hat_K=T_hat,
        sigma_T_K=sigma_T,
        T21_template_K=template_k.astype(np.float64),
        valid_mask=valid_mask,
        I_diag=I_diag,
        I_diag_K=I_diag_K,
        numerator_real=numerator_real,
        denominator=denominator,
        n_terms=n_terms,
        selected_baselines_per_freq=selected_baselines,
        sigma_pol_jy=sigma_jy,
        rho_max=np.asarray([float(args.rho_max)], dtype=np.float64),
        seed=np.asarray([int(args.seed)], dtype=np.int64),
        mode=np.asarray(args.mode),
        pol_indices=np.asarray(pol_indices, dtype=np.int64),
    )
    write_time_mean_csv(out_csv, freqs_mhz, T_hat, sigma_T, template_k)

    meta: Dict[str, object] = {
        "created_utc": utc_iso(),
        "script": str(Path(__file__).resolve()),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "command_args": vars(args),
        "mode": args.mode,
        "components": {"bg": use_bg, "eor": use_eor, "noise": use_noise},
        "input_paths": {
            "day_dir": str(args.day_dir),
            "beam_vis": str(args.beam_vis),
            "template_npz": str(args.template_npz),
            "thermal_npz": str(args.thermal_npz),
        },
        "output_paths": {"npz": str(out_npz), "json": str(out_json), "time_mean_csv": str(out_csv)},
        "rho_max": float(args.rho_max),
        "fmin_mhz": float(args.fmin_mhz),
        "fmax_mhz": float(args.fmax_mhz),
        "pol_indices": list(map(int, pol_indices)),
        "seed": int(args.seed),
        "nt": int(nt_read),
        "nf_selected": int(freqs_mhz.size),
        "nbl_total": int(reader.nbl),
        "selected_baselines_min": int(np.min(selected_baselines)),
        "selected_baselines_max": int(np.max(selected_baselines)),
        "n_valid": int(np.count_nonzero(valid_mask)),
        "T_hat_min_K": float(np.nanmin(T_hat)),
        "T_hat_max_K": float(np.nanmax(T_hat)),
        "sigma_T_min_K": float(np.nanmin(sigma_T)),
        "sigma_T_max_K": float(np.nanmax(sigma_T)),
        "I_diag_K_rms": float(math.sqrt(np.nanmean(I_diag_K[np.isfinite(I_diag_K)] ** 2))),
        "template": template_info,
        "thermal_model": thermal_info,
        "wall_s": float(time.time() - t0),
        "numpy_version": np.__version__,
    }
    out_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Done: {out_npz}")
    log(json.dumps({k: meta[k] for k in ["mode", "nt", "nf_selected", "n_valid", "wall_s"]}, indent=2))


if __name__ == "__main__":
    main()

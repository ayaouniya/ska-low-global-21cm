#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visibility reduction utilities for the retained SKA_SBI_SIM pipeline.

This module contains only the current vis -> T(t, nu) reduction path:

1. Read segmented or full-band OSKAR visibilities.
2. Read the 1 K beam-kernel visibilities.
3. Build short-baseline masks in units of b/lambda.
4. Reduce each time slice to T(t, nu), W(t, nu), and an XX-YY leakage proxy.
5. Optionally collapse the time axis to daily spectra for diagnostics.

No legacy MCMC fitting code lives here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

try:
    import oskar  # type: ignore
except Exception as exc:  # pragma: no cover
    oskar = None  # type: ignore
    _OSKAR_IMPORT_ERROR: Exception | None = exc
else:
    _OSKAR_IMPORT_ERROR = None


EDGES_A_K = 0.5
EDGES_NU0_MHZ = 78.3
EDGES_W_MHZ = 20.7
EDGES_TAU = 7.0
C_LIGHT = 2.99792458e8
DEFAULT_BLOCKS_SPEC = "50:17,67:17,84:17"


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


def _safe_attr(x):
    try:
        return x() if callable(x) else x
    except Exception:
        return x


def _require_oskar() -> None:
    if oskar is None:
        raise ModuleNotFoundError(
            "The OSKAR Python bindings are required to read .vis files. "
            "Install OSKAR separately from an official OSKAR release."
        ) from _OSKAR_IMPORT_ERROR


def _hdr_and_handle(vis_path: str):
    _require_oskar()
    r = oskar.VisHeader.read(str(vis_path))
    if isinstance(r, tuple) and len(r) == 2:
        return r[0], r[1]
    return r, None


def _read_block(block, hdr, handle, i: int, vis_path: str):
    try:
        block.read(hdr, handle, i)
    except TypeError:
        block.read(hdr, str(vis_path), i)


def _vis4d(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 4:
        return arr
    if arr.ndim == 3:
        return arr[np.newaxis, ...]
    if arr.ndim == 2:
        return arr[np.newaxis, np.newaxis, ...]
    raise RuntimeError(f"Unexpected visibility shape {arr.shape}")


def parse_blocks(spec: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = part.split(":")
        out.append((int(a), int(b)))
    out.sort(key=lambda x: x[0])
    return out


def parse_pol_pair(spec: str) -> Tuple[int, int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if len(vals) != 2:
        raise ValueError(f"--pol-pair expects exactly two ints, got: {spec}")
    return vals[0], vals[1]


def find_latest_vis(path: Path, glob_pat: str = "*.vis") -> Path:
    cands = sorted(path.glob(glob_pat), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No .vis found in {path} with pattern {glob_pat}")
    return cands[-1]


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(header))
        for r in rows:
            w.writerow(list(r))


def _get_dims(vis_path: str) -> Dict[str, float]:
    hdr, handle = _hdr_and_handle(vis_path)
    ns = int(_safe_attr(getattr(hdr, "num_stations", None)))
    nc = int(_safe_attr(getattr(hdr, "num_channels_total", None)) or _safe_attr(getattr(hdr, "num_channels", None)))
    nt = int(_safe_attr(getattr(hdr, "num_times_total", None)) or _safe_attr(getattr(hdr, "num_times", None)))
    f0 = float(_safe_attr(getattr(hdr, "freq_start_hz", None)))
    df = float(_safe_attr(getattr(hdr, "freq_inc_hz", None)))
    nb = int(_safe_attr(getattr(hdr, "num_blocks", 0)) or 0)

    blk = oskar.VisBlock.create_from_header(hdr)
    _read_block(blk, hdr, handle, 0, vis_path)
    arr0 = _vis4d(blk.cross_correlations())
    nt_blk, nc_blk, nbl, npol = map(int, arr0.shape)

    if nb <= 0:
        n_tb = int(math.ceil(nt / float(nt_blk)))
        n_cb = int(math.ceil(nc / float(nc_blk)))
        nb = n_tb * n_cb

    del arr0, blk
    if handle is not None:
        del handle
    return dict(
        ns=ns,
        nc=nc,
        nt=nt,
        f0=f0,
        df=df,
        nt_blk=nt_blk,
        nc_blk=nc_blk,
        nbl=nbl,
        npol=npol,
        num_blocks=nb,
    )


def build_reorder_idx(
    u_src: np.ndarray,
    v_src: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    tol: float = 5e-7,
    ndp: int = 6,
) -> Optional[np.ndarray]:
    if np.max(np.abs(u_src - u_ref)) < tol and np.max(np.abs(v_src - v_ref)) < tol:
        return None
    ref_map = {(round(float(uu), ndp), round(float(vv), ndp)): i for i, (uu, vv) in enumerate(zip(u_ref, v_ref))}
    idx = np.empty_like(u_src, dtype=np.int64)
    miss = 0
    for k, (uu, vv) in enumerate(zip(u_src, v_src)):
        j = ref_map.get((round(float(uu), ndp), round(float(vv), ndp)), -1)
        if j < 0:
            miss += 1
        idx[k] = j
    if miss or np.any(idx < 0):
        raise RuntimeError(f"Baseline reordering failed: missing {miss}/{len(u_src)}")
    return idx


class OskarVisReader:
    def __init__(self, vis_path: str):
        self.path = str(vis_path)
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Visibility file not found: {self.path}")
        self.dims = _get_dims(self.path)
        self._freqs = self.dims["f0"] + self.dims["df"] * np.arange(self.dims["nc"], dtype=np.float64)
        self._reorder_ref_u: Optional[np.ndarray] = None
        self._reorder_ref_v: Optional[np.ndarray] = None
        self._reorder_idx_cached: Optional[np.ndarray] = None

    def freqs_hz(self) -> np.ndarray:
        return self._freqs.copy()

    def header(self) -> Dict[str, float]:
        return dict(self.dims)

    def uv_first_block(self) -> Tuple[np.ndarray, np.ndarray]:
        hdr, handle = _hdr_and_handle(self.path)
        blk = oskar.VisBlock.create_from_header(hdr)
        _read_block(blk, hdr, handle, 0, self.path)
        u = blk.baseline_uu_metres()[0].astype(np.float64)
        v = blk.baseline_vv_metres()[0].astype(np.float64)
        if handle is not None:
            del handle
        return u, v

    def _resolve_reorder_idx(self, reorder_to: Optional[Tuple[np.ndarray, np.ndarray]]) -> Optional[np.ndarray]:
        if reorder_to is None:
            return None
        u_ref, v_ref = reorder_to
        if (
            self._reorder_idx_cached is not None
            and self._reorder_ref_u is not None
            and self._reorder_ref_v is not None
            and self._reorder_ref_u.shape == u_ref.shape
            and self._reorder_ref_v.shape == v_ref.shape
            and np.array_equal(self._reorder_ref_u, u_ref)
            and np.array_equal(self._reorder_ref_v, v_ref)
        ):
            return self._reorder_idx_cached
        u0, v0 = self.uv_first_block()
        idx = build_reorder_idx(u0, v0, u_ref, v_ref)
        self._reorder_ref_u = np.array(u_ref, copy=True)
        self._reorder_ref_v = np.array(v_ref, copy=True)
        self._reorder_idx_cached = idx
        return idx

    def read_time_slice(
        self, t_index: int, reorder_to: Optional[Tuple[np.ndarray, np.ndarray]] = None
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        nc, nt = int(self.dims["nc"]), int(self.dims["nt"])
        nt_blk, nc_blk = int(self.dims["nt_blk"]), int(self.dims["nc_blk"])
        if not (0 <= t_index < nt):
            raise IndexError(f"t_index {t_index} out of [0, {nt - 1}]")
        itb = t_index // nt_blk
        lt = t_index - itb * nt_blk
        n_cb = int(math.ceil(nc / float(nc_blk)))
        reorder_idx = self._resolve_reorder_idx(reorder_to)

        hdr, handle = _hdr_and_handle(self.path)
        blk = oskar.VisBlock.create_from_header(hdr)
        out = np.empty((nc, int(self.dims["nbl"]), int(self.dims["npol"])), dtype=np.complex128)
        filled = np.zeros(nc, dtype=bool)
        for icb in range(n_cb):
            i = itb * n_cb + icb
            try:
                _read_block(blk, hdr, handle, i, self.path)
            except Exception:
                break
            arr = _vis4d(blk.cross_correlations())
            if reorder_idx is not None:
                arr = arr[:, :, reorder_idx, :]
            ntb_i, ncb_i = int(arr.shape[0]), int(arr.shape[1])
            if lt >= ntb_i:
                continue
            ch0 = icb * nc_blk
            ncb_eff = min(ncb_i, nc - ch0)
            out[ch0 : ch0 + ncb_eff, :, :] = arr[lt, :ncb_eff, :, :]
            filled[ch0 : ch0 + ncb_eff] = True
        if handle is not None:
            del handle
        del blk
        return out, dict(ok=bool(np.all(filled)), filled=filled)

    def iter_time_slices(
        self, reorder_to: Optional[Tuple[np.ndarray, np.ndarray]] = None, max_times: int = 0
    ) -> Iterator[Tuple[int, np.ndarray]]:
        nt = int(self.dims["nt"])
        nt_read = nt if max_times <= 0 else min(nt, max_times)
        for t in range(nt_read):
            arr, rep = self.read_time_slice(t, reorder_to=reorder_to)
            if not rep["ok"]:
                raise RuntimeError(f"read_time_slice failed to fill channels at t={t}")
            yield t, arr


class SegmentedDayReader:
    def __init__(self, day_dir: Path, blocks: List[Tuple[int, int]], vis_glob: str = "*.vis"):
        self.day_dir = Path(day_dir)
        self.blocks = sorted(blocks, key=lambda x: x[0])
        self.readers: List[Tuple[int, int, OskarVisReader, Path]] = []
        if not self.day_dir.is_dir():
            raise FileNotFoundError(f"Day directory not found: {self.day_dir}")
        for f0, n in self.blocks:
            sub = self.day_dir / f"F{f0}_N{n}"
            vis = find_latest_vis(sub, vis_glob)
            rd = OskarVisReader(str(vis))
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
        self, reorder_to: Optional[Tuple[np.ndarray, np.ndarray]] = None, max_times: int = 0
    ) -> Iterator[Tuple[int, np.ndarray]]:
        nt_read = self.nt if max_times <= 0 else min(self.nt, max_times)
        for t in range(nt_read):
            chunks = []
            for _, n, rd, _ in self.readers:
                arr, rep = rd.read_time_slice(t, reorder_to=reorder_to)
                if not rep["ok"]:
                    raise RuntimeError(f"Segment read failed at t={t}")
                chunks.append(arr[:n, :, :])
            out = np.concatenate(chunks, axis=0)
            yield t, out


def edges_Tb_K(freqs_hz: np.ndarray) -> np.ndarray:
    nu_mhz = np.asarray(freqs_hz, float) / 1e6
    A, nu0, w, tau = EDGES_A_K, EDGES_NU0_MHZ, EDGES_W_MHZ, EDGES_TAU
    c_tau = np.log(-1.0 / tau * np.log((1.0 + np.exp(-tau)) / 2.0))
    B = 4.0 * ((nu_mhz - nu0) ** 2) / (w**2) * c_tau
    return -A * (1.0 - np.exp(-tau * np.exp(B))) / (1.0 - np.exp(-tau))


def eor_unit_template(freqs_hz: np.ndarray) -> np.ndarray:
    e = edges_Tb_K(freqs_hz) / (-EDGES_A_K)
    if not np.all(np.isfinite(e)):
        raise RuntimeError("Non-finite values in EoR template.")
    return e


def short_baseline_masks(freqs_hz: np.ndarray, u_ref: np.ndarray, v_ref: np.ndarray, rho_max: float) -> np.ndarray:
    b_len = np.sqrt(u_ref * u_ref + v_ref * v_ref)
    masks = []
    for f in freqs_hz:
        lam = C_LIGHT / f
        masks.append((b_len / lam) < rho_max)
    return np.asarray(masks, dtype=bool)


def weighted_ratio(
    Vp: np.ndarray,
    Kp: np.ndarray,
    baseline_mask: np.ndarray,
    kernel_amp_rel_thresh: float,
) -> Tuple[float, float, int]:
    finite = baseline_mask & np.isfinite(Vp) & np.isfinite(Kp)
    if not np.any(finite):
        return np.nan, 0.0, 0
    amp = np.abs(Kp[finite])
    med_amp = np.nanmedian(amp)
    thr = med_amp * kernel_amp_rel_thresh
    valid = finite & (np.abs(Kp) > thr)
    if not np.any(valid):
        return np.nan, 0.0, 0
    ratio = np.real(Vp[valid] / Kp[valid])
    w = np.abs(Kp[valid]) ** 2
    sw = np.sum(w)
    if sw <= 0:
        return np.nan, 0.0, 0
    return float(np.sum(w * ratio) / sw), float(sw), int(np.count_nonzero(valid))


def reduce_time_slice(
    vis_slice: np.ndarray,
    kernel_slice: np.ndarray,
    ss_masks: np.ndarray,
    pol_pair: Tuple[int, int],
    kernel_amp_rel_thresh: float,
    leakage_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nc, _, npol = vis_slice.shape
    px, py = pol_pair
    if px >= npol or py >= npol:
        raise RuntimeError(f"pol_pair {pol_pair} out of range for npol={npol}")

    T_t = np.full(nc, np.nan, dtype=float)
    W_t = np.zeros(nc, dtype=float)
    L_t = np.full(nc, np.nan, dtype=float)

    for ic in range(nc):
        m = ss_masks[ic]
        if not np.any(m):
            continue
        sum_wr = 0.0
        sum_w = 0.0
        for p in (px, py):
            r, w, _ = weighted_ratio(vis_slice[ic, :, p], kernel_slice[ic, :, p], m, kernel_amp_rel_thresh)
            if np.isfinite(r) and w > 0:
                sum_wr += w * r
                sum_w += w
        if sum_w > 0:
            T_t[ic] = sum_wr / sum_w
            W_t[ic] = sum_w

        if leakage_mode == "xx-yy" and npol >= 4:
            rx, wx, _ = weighted_ratio(vis_slice[ic, :, 0], kernel_slice[ic, :, 0], m, kernel_amp_rel_thresh)
            ry, wy, _ = weighted_ratio(vis_slice[ic, :, 3], kernel_slice[ic, :, 3], m, kernel_amp_rel_thresh)
            if np.isfinite(rx) and np.isfinite(ry) and wx > 0 and wy > 0:
                L_t[ic] = 0.5 * (rx - ry)
    return T_t, W_t, L_t


def robust_weighted_mean_and_se(
    x: np.ndarray,
    w: np.ndarray,
    clip_sigma: float,
    min_points: int,
) -> Tuple[float, float, float]:
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if np.count_nonzero(m) < min_points:
        return np.nan, np.nan, 0.0
    xv = x[m].astype(float)
    wv = w[m].astype(float)
    keep = np.ones_like(xv, dtype=bool)

    for _ in range(2):
        if np.count_nonzero(keep) < min_points:
            break
        xk = xv[keep]
        wk = wv[keep]
        mu = np.sum(wk * xk) / np.sum(wk)
        r = xk - mu
        mad = np.median(np.abs(r))
        sig = 1.4826 * mad if np.isfinite(mad) and mad > 0 else np.std(r)
        if not np.isfinite(sig) or sig <= 0:
            break
        keep_new = np.abs(xv - mu) <= clip_sigma * sig
        if np.array_equal(keep_new, keep):
            break
        keep = keep_new

    if np.count_nonzero(keep) < min_points:
        return np.nan, np.nan, 0.0
    xk = xv[keep]
    wk = wv[keep]
    sw = np.sum(wk)
    if sw <= 0:
        return np.nan, np.nan, 0.0
    mu = np.sum(wk * xk) / sw
    var = np.sum(wk * (xk - mu) ** 2) / sw
    neff = (sw * sw) / np.sum(wk * wk)
    se = math.sqrt(max(var, 0.0) / max(neff, 1.0))
    return float(mu), float(se), float(neff)


def collapse_time_matrix(
    Tmat: np.ndarray,
    Wmat: np.ndarray,
    clip_sigma: float,
    min_points: int,
    sigma_floor_k: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nt, nc = Tmat.shape
    mu = np.full(nc, np.nan, dtype=float)
    se = np.full(nc, np.nan, dtype=float)
    neff = np.zeros(nc, dtype=float)
    for ic in range(nc):
        mu_i, se_i, neff_i = robust_weighted_mean_and_se(Tmat[:, ic], Wmat[:, ic], clip_sigma, min_points)
        mu[ic] = mu_i
        se[ic] = se_i
        neff[ic] = neff_i
    finite = np.isfinite(se)
    floor_auto = max(np.nanmedian(se[finite]) * 1e-2, sigma_floor_k) if np.any(finite) else sigma_floor_k
    se = np.where(np.isfinite(se), np.maximum(se, floor_auto), np.nan)
    return mu, se, neff


def normalize_leakage_template(leak_spectrum: np.ndarray, band_mask: np.ndarray) -> np.ndarray:
    out = np.array(leak_spectrum, dtype=float)
    use = band_mask & np.isfinite(out)
    if np.count_nonzero(use) < 4:
        return np.zeros_like(out)
    out = np.where(np.isfinite(out), out, np.nanmedian(out[use]))
    out = out - np.mean(out[use])
    rms = np.sqrt(np.mean(out[use] ** 2))
    if not np.isfinite(rms) or rms <= 1e-12:
        return np.zeros_like(out)
    return out / rms


def reduce_day_directory(
    day_dir: Path,
    beam_vis: Path,
    blocks: List[Tuple[int, int]],
    rho_max: float,
    fmin_mhz: float,
    fmax_mhz: float,
    kernel_amp_rel_thresh: float,
    time_clip_sigma: float,
    time_min_points: int,
    sigma_floor_k: float,
    pol_pair: Tuple[int, int],
    leakage_mode: str,
    max_times: int,
) -> Dict[str, np.ndarray]:
    total_reader = SegmentedDayReader(day_dir=day_dir, blocks=blocks, vis_glob="*.vis")
    beam_reader = OskarVisReader(str(beam_vis))

    freqs = total_reader.freqs_hz()
    u_ref, v_ref = total_reader.uv_first_block()
    K_t0, rep = beam_reader.read_time_slice(0, reorder_to=(u_ref, v_ref))
    if not rep["ok"]:
        raise RuntimeError("Failed to read full channels from beam kernel.")

    ss_masks = short_baseline_masks(freqs, u_ref, v_ref, rho_max=float(rho_max))
    band_mask = (freqs / 1e6 >= float(fmin_mhz)) & (freqs / 1e6 <= float(fmax_mhz))

    T_rows, W_rows, L_rows = [], [], []
    nt_read = 0
    log("Reducing visibilities to T(t,nu)...")
    for t, vis_t in total_reader.iter_time_slices(reorder_to=(u_ref, v_ref), max_times=int(max_times)):
        T_t, W_t, L_t = reduce_time_slice(
            vis_slice=vis_t,
            kernel_slice=K_t0,
            ss_masks=ss_masks,
            pol_pair=pol_pair,
            kernel_amp_rel_thresh=float(kernel_amp_rel_thresh),
            leakage_mode=str(leakage_mode),
        )
        T_rows.append(T_t)
        W_rows.append(W_t)
        L_rows.append(L_t)
        nt_read += 1
        if nt_read % 20 == 0:
            log(f"Processed {nt_read} time samples...")
    if nt_read <= 0:
        raise RuntimeError("No time samples read from total visibility.")

    Tmat = np.vstack(T_rows)
    Wmat = np.vstack(W_rows)
    Lmat = np.vstack(L_rows)
    y_obs_bg, sigma_obs, neff = collapse_time_matrix(
        Tmat=Tmat,
        Wmat=Wmat,
        clip_sigma=float(time_clip_sigma),
        min_points=int(time_min_points),
        sigma_floor_k=float(sigma_floor_k),
    )
    leak_mu, _, _ = collapse_time_matrix(
        Tmat=Lmat,
        Wmat=np.where(np.isfinite(Lmat), Wmat, 0.0),
        clip_sigma=float(time_clip_sigma),
        min_points=max(4, int(time_min_points) // 2),
        sigma_floor_k=0.0,
    )
    leak_template = np.zeros_like(y_obs_bg) if leakage_mode == "none" else normalize_leakage_template(leak_mu, band_mask)
    fit_mask = band_mask & np.isfinite(y_obs_bg) & np.isfinite(sigma_obs) & (sigma_obs > 0)
    e_unit = eor_unit_template(freqs)
    return {
        "freqs_hz": freqs,
        "Tmat": Tmat,
        "Wmat": Wmat,
        "Lmat": Lmat,
        "y_obs_bg": y_obs_bg,
        "y_obs": y_obs_bg.copy(),
        "sigma_obs": sigma_obs,
        "neff": neff,
        "leak_template": leak_template,
        "fit_mask": fit_mask.astype(np.int8),
        "e_unit": e_unit,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Reduce segmented visibilities to T(t,nu).")
    ap.add_argument("--day-dir", required=True, help="Segmented day directory, e.g. .../days/day00")
    ap.add_argument("--beam-vis", required=True, help="1 K beam kernel visibility file")
    ap.add_argument("--blocks", default=DEFAULT_BLOCKS_SPEC, help="Segment list like 50:17,67:17,84:17")
    ap.add_argument("--out-root", default="work/reduction_runs", help="Output root directory")
    ap.add_argument("--tag", default="", help="Output directory tag")
    ap.add_argument("--rho-max", type=float, default=1.0)
    ap.add_argument("--fmin-mhz", type=float, default=50.0)
    ap.add_argument("--fmax-mhz", type=float, default=100.0)
    ap.add_argument("--kernel-amp-rel-thresh", type=float, default=1e-6)
    ap.add_argument("--time-clip-sigma", type=float, default=3.0)
    ap.add_argument("--time-min-points", type=int, default=8)
    ap.add_argument("--sigma-floor-k", type=float, default=1e-6)
    ap.add_argument("--pol-pair", type=str, default="0,3")
    ap.add_argument("--leakage-mode", choices=["xx-yy", "none"], default="xx-yy")
    ap.add_argument("--max-times", type=int, default=0)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    t0 = time.time()
    blocks = parse_blocks(str(args.blocks))
    pol_pair = parse_pol_pair(str(args.pol_pair))
    run_tag = args.tag.strip() or datetime.now().strftime("reduction_%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / run_tag
    ensure_dir(out_dir)
    write_json(out_dir / "config.json", vars(args))

    red = reduce_day_directory(
        day_dir=Path(args.day_dir),
        beam_vis=Path(args.beam_vis),
        blocks=blocks,
        rho_max=float(args.rho_max),
        fmin_mhz=float(args.fmin_mhz),
        fmax_mhz=float(args.fmax_mhz),
        kernel_amp_rel_thresh=float(args.kernel_amp_rel_thresh),
        time_clip_sigma=float(args.time_clip_sigma),
        time_min_points=int(args.time_min_points),
        sigma_floor_k=float(args.sigma_floor_k),
        pol_pair=pol_pair,
        leakage_mode=str(args.leakage_mode),
        max_times=int(args.max_times),
    )

    np.savez_compressed(out_dir / "reduction.npz", **red)
    rows = []
    freqs_mhz = red["freqs_hz"] / 1e6
    for i in range(freqs_mhz.size):
        rows.append([
            float(freqs_mhz[i]),
            float(red["y_obs_bg"][i]) if np.isfinite(red["y_obs_bg"][i]) else "",
            float(red["sigma_obs"][i]) if np.isfinite(red["sigma_obs"][i]) else "",
            float(red["neff"][i]),
            float(red["leak_template"][i]),
            int(red["fit_mask"][i]),
        ])
    write_csv(out_dir / "spectrum.csv", ["freq_mhz", "T_bg_K", "sigma_K", "neff", "leak_template", "fit_mask"], rows)
    log(f"Reduction done: {out_dir / 'reduction.npz'}")
    log(f"Wall time: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()

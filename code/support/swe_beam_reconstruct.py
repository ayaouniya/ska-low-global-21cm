
"""
swe_beam_reconstruct.py
-----------------------
Reconstruct far-field beams from FEKO TICRA SWE (.sph) spherical-wave coefficients.

Key points (tested with SKALA_4_1_FarField1.sph):
- Uses Hansen pattern functions K1 (TE) and K2 (TM).
- **FEKO export convention for this file:** multiply coefficients by sqrt(8*pi).
  Do NOT conjugate and DO NOT flip the sign of m. After field summation, multiply
  fields by sqrt(eta0/(2*pi)). This yields zenith-centered main lobe as expected.
- Works on the upper hemisphere (0 <= theta <= pi/2). You can change to full sphere if needed.

Outputs:
- numpy arrays for E_theta, E_phi, |E|, and normalized dB maps on a (theta, phi) grid.
- Optional polar plot (zenith at center, horizon at rim).

Requires: numpy, scipy, matplotlib
"""

from __future__ import annotations
import re
import math
from dataclasses import dataclass
from typing import Dict, Tuple, List, Iterable, Optional, Union

import numpy as np
from scipy.special import lpmn
import matplotlib.pyplot as plt

# ------------------------------- data structures -------------------------------

@dataclass
class SWEBlock:
    freq_hz: float
    nmax: int
    TE: Dict[Tuple[int,int], complex]   # (n,m) -> complex
    TM: Dict[Tuple[int,int], complex]

# ------------------------------- parsing utils ---------------------------------

_mode_header_re = re.compile(r"^\s*(\d+)\s+([+-]?\d\.\d+E[+\-]\d+)\s*$")

def _parse_nmax(line: str) -> int:
    """Header line with several integers; first is nmax."""
    parts = line.strip().split()
    return int(parts[0])

def _parse_freq(line: str) -> float:
    m = re.search(r"Frequency\s*=\s*([0-9.E+\-]+)\s*Hz", line)
    if not m:
        raise RuntimeError("Failed to read frequency line")
    return float(m.group(1))

def _parse_coeff(line: str) -> Tuple[complex, complex]:
    """Parse a line with four floats: TE_re TE_im TM_re TM_im."""
    parts = line.strip().split()
    if len(parts) != 4:
        raise ValueError(f"Expected 4 floats, got {len(parts)}: {line!r}")
    te = float(parts[0]) + 1j*float(parts[1])
    tm = float(parts[2]) + 1j*float(parts[3])
    return te, tm

def iter_swe_blocks(path: str) -> Iterable[SWEBlock]:
    """
    Iterate over all frequency blocks in a FEKO TICRA SWE .sph file.
    Yields SWEBlock(freq_hz, nmax, TE_raw, TM_raw) where TE/TM are raw (unscaled) maps.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    # locate each "TICRA SWE file export" header
    starts = [i for i, L in enumerate(lines) if L.strip().startswith("TICRA SWE file export")]
    if not starts:
        raise RuntimeError("Could not find any SWE headers in file")

    for b in range(len(starts)):
        i0 = starts[b]
        nmax = _parse_nmax(lines[i0+2])
        freq_hz = _parse_freq(lines[i0+3])
        # find first mode header line in this block
        j = i0 + 4
        while j < len(lines) and not _mode_header_re.match(lines[j]):
            j += 1
        end = starts[b+1] if b+1 < len(starts) else len(lines)
        block = lines[j:end]

        TE_raw: Dict[Tuple[int,int], complex] = {}
        TM_raw: Dict[Tuple[int,int], complex] = {}
        idx = 0
        while idx < len(block):
            mh = _mode_header_re.match(block[idx])
            if not mh:
                idx += 1
                continue
            mval = int(mh.group(1))
            idx += 1
            if mval == 0:
                for n in range(1, nmax+1):
                    te, tm = _parse_coeff(block[idx]); idx += 1
                    TE_raw[(n, 0)] = te
                    TM_raw[(n, 0)] = tm
            else:
                for n in range(mval, nmax+1):
                    te1, tm1 = _parse_coeff(block[idx]); idx += 1  # (-m, n)
                    te2, tm2 = _parse_coeff(block[idx]); idx += 1  # (+m, n)
                    TE_raw[(n, -mval)] = te1; TM_raw[(n, -mval)] = tm1
                    TE_raw[(n, +mval)] = te2; TM_raw[(n, +mval)] = tm2
            # skip blank lines between mode groups
            while idx < len(block) and block[idx].strip() == "":
                idx += 1

        yield SWEBlock(freq_hz=freq_hz, nmax=nmax, TE=TE_raw, TM=TM_raw)

def load_swe(path: str, select_freqs: Optional[Iterable[float]]=None, tol_hz: float=1.0) -> List[SWEBlock]:
    """
    Load specified frequencies (Hz). If select_freqs is None, load all.
    tol_hz: tolerance for matching requested frequencies.
    """
    wanted = None if select_freqs is None else list(select_freqs)
    out: List[SWEBlock] = []
    for blk in iter_swe_blocks(path):
        if wanted is None:
            out.append(blk)
            continue
        # match with tolerance
        for f in wanted:
            if abs(blk.freq_hz - f) <= tol_hz:
                out.append(blk)
                break
    return out

# ---------------------------- pattern & reconstruction --------------------------

def _legendre_bar(n: int, m_abs: int, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalized associated Legendre Pbar_n^{|m|}(x) without the Condon-Shortley phase,
    and its derivative w.r.t x. x can be vector or 2D with singleton second dim.
    """
    # Handle array input by computing for each element
    if x.ndim == 0:  # scalar
        x_scalar = float(x)
        Pmn, dPdx = lpmn(m_abs, n, x_scalar)
        phase = (-1)**m_abs
        P_noCS = phase * Pmn[m_abs, n]
        dPdx_noCS = phase * dPdx[m_abs, n]
        C = np.sqrt((2*n + 1)/2.0 * math.factorial(n - m_abs)/math.factorial(n + m_abs))
        return C*P_noCS, C*dPdx_noCS
    else:  # array
        # Reshape to 1D for processing
        x_flat = x.flatten()
        P_flat = np.zeros_like(x_flat, dtype=float)
        dP_flat = np.zeros_like(x_flat, dtype=float)
        
        for i, xi in enumerate(x_flat):
            Pmn, dPdx = lpmn(m_abs, n, xi)
            phase = (-1)**m_abs
            P_noCS = phase * Pmn[m_abs, n]
            dPdx_noCS = phase * dPdx[m_abs, n]
            C = np.sqrt((2*n + 1)/2.0 * math.factorial(n - m_abs)/math.factorial(n + m_abs))
            P_flat[i] = C*P_noCS
            dP_flat[i] = C*dPdx_noCS
        
        # Reshape back to original shape
        return P_flat.reshape(x.shape), dP_flat.reshape(x.shape)

def _pattern_K_components(n: int, m: int, theta: np.ndarray, phi: np.ndarray):
    """
    Compute K1(TE) and K2(TM) components for one (n,m) on grids theta (Nt,) and phi (Np,).
    Returns K1_th, K1_ph, K2_th, K2_ph with shape (Nt,Np). Complex.
    """
    m_abs = abs(m)
    th = theta[:, None]           # (Nt,1)
    ph = phi[None, :]             # (1,Np)
    x = np.cos(th)
    s = np.sin(th)
    s_safe = np.where(s == 0, 1e-15, s)

    Pbar, dPbar_dx = _legendre_bar(n, m_abs, x)
    dPbar_dth = -s * dPbar_dx

    sign_term = 1.0 if m == 0 else ((-m / m_abs) ** m)  # equals (+1 or -1)
    pref = np.sqrt(2.0) / (n*(n+1)) * sign_term * np.exp(1j * m * ph)
    p1 = (-1j)**(n + 1)   # TE
    p2 = (-1j)**n         # TM

    K1_th = pref * p1 * (1j * m * Pbar / s_safe)
    K1_ph = pref * p1 * (-dPbar_dth)
    K2_th = pref * p2 * (dPbar_dth)
    K2_ph = pref * p2 * (1j * m * Pbar / s_safe)
    return K1_th, K1_ph, K2_th, K2_ph

def reconstruct_block(
    blk: SWEBlock,
    n_theta: int = 181,
    n_phi: int = 360,
    hemisphere: str = "upper",
    eps: float = 1e-4,
    convention: str = "feko",
) -> Dict[str, np.ndarray]:
    """
    Reconstruct fields for one SWEBlock.

    hemisphere: "upper" -> theta in [eps, pi/2]; "full" -> [eps, pi-eps].
    convention: "feko" means scale coeffs by sqrt(8*pi), no conj, no m-flip,
                then fields *= sqrt(eta0/(2*pi)).
                "alt"   means additionally conjugate and m -> -m (for other exports).
    Returns dict with keys: theta, phi, theta_deg, phi_deg, elev_deg, E_th, E_ph, E_mag, E_db.
    """
    if hemisphere == "upper":
        th_min, th_max = eps, 0.5*np.pi
    elif hemisphere == "full":
        th_min, th_max = eps, np.pi - eps
    else:
        raise ValueError("hemisphere must be 'upper' or 'full'")

    theta = np.linspace(th_min, th_max, n_theta)
    phi   = np.linspace(0.0, 2*np.pi, n_phi, endpoint=False)

    # Prepare coefficients by convention
    scale = np.sqrt(8.0*np.pi)
    if convention == "feko":
        TE = {k: scale*v for k, v in blk.TE.items()}
        TM = {k: scale*v for k, v in blk.TM.items()}
    elif convention == "alt":
        TE = {}
        TM = {}
        for (n, m_old), val in blk.TE.items():
            TE[(n, -m_old)] = scale*np.conjugate(val)
        for (n, m_old), val in blk.TM.items():
            TM[(n, -m_old)] = scale*np.conjugate(val)
    else:
        raise ValueError("Unknown convention")

    # Sum over modes
    Nt, Np = len(theta), len(phi)
    E_th = np.zeros((Nt, Np), dtype=complex)
    E_ph = np.zeros((Nt, Np), dtype=complex)

    for n in range(1, blk.nmax + 1):
        for m in range(-n, n + 1):
            b1 = TE.get((n, m), 0.0 + 0.0j)
            b2 = TM.get((n, m), 0.0 + 0.0j)
            if b1 == 0 and b2 == 0:
                continue
            K1_th, K1_ph, K2_th, K2_ph = _pattern_K_components(n, m, theta, phi)
            E_th += b1*K1_th + b2*K2_th
            E_ph += b1*K1_ph + b2*K2_ph

    # FEKO far-field normalization
    eta0 = 376.730313668
    norm_factor = np.sqrt(eta0/(2*np.pi))
    E_th *= norm_factor
    E_ph *= norm_factor

    E_mag = np.sqrt(np.abs(E_th)**2 + np.abs(E_ph)**2)
    E_db  = 20.0*np.log10(np.clip(E_mag/np.max(E_mag), 1e-12, None))

    theta_deg = np.degrees(theta)
    phi_deg   = np.degrees(phi)
    elev_deg  = 90.0 - theta_deg

    return dict(
        theta=theta, phi=phi,
        theta_deg=theta_deg, phi_deg=phi_deg, elev_deg=elev_deg,
        E_th=E_th, E_ph=E_ph, E_mag=E_mag, E_db=E_db,
    )

# ------------------------------- plotting helpers ------------------------------

def polar_plot(E_db: np.ndarray, theta: np.ndarray, phi: np.ndarray,
               title: str = "", save: Optional[str] = None):
    """
    Plot normalized |E| (dB) on a polar grid where r=theta (zenith at center).
    """
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    fig = plt.figure(figsize=(7,7))
    ax = plt.subplot(111, projection="polar")
    ax.set_theta_zero_location("N")   # az=0 at top
    ax.set_theta_direction(-1)        # clockwise
    pcm = ax.pcolormesh(PH, TH, E_db, shading="auto")
    ax.set_rmax(np.max(theta))
    # radial ticks shown as elevation labels
    rt = np.radians([0, 30, 60, 90])
    rt = rt[rt <= np.max(theta) + 1e-9]
    ax.set_rticks(rt)
    ax.set_yticklabels([f"{90 - np.degrees(t):.0f}°" for t in rt])
    ax.set_title(title, va="bottom")
    cbar = plt.colorbar(pcm, pad=0.1)
    cbar.set_label("Normalized |E| (dB)")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200)
        plt.close(fig)
    else:
        plt.show()

# ------------------------------- convenience API -------------------------------

def reconstruct_from_file(path: str,
                          freqs: Optional[Iterable[Union[float,int]]] = None,
                          in_mhz: bool = True,
                          n_theta: int = 181, n_phi: int = 360,
                          hemisphere: str = "upper",
                          convention: str = "feko",
                          make_plots: bool = False,
                          out_npz_prefix: Optional[str] = None) -> List[Tuple[float, Dict[str, np.ndarray]]]:
    """
    High-level helper:
      - path: .sph file
      - freqs: iterable of frequencies (MHz if in_mhz=True, else Hz). If None, use all blocks.
      - hemisphere: 'upper' or 'full'
      - convention: 'feko' (recommended here) or 'alt'
      - make_plots: if True, write polar PNGs
      - out_npz_prefix: if set, save one NPZ per frequency as f'{prefix}_{freqMHz:.1f}MHz.npz'

    Returns list of (freq_hz, result_dict) in the order found.
    """
    if freqs is None:
        blocks = list(iter_swe_blocks(path))
    else:
        if in_mhz:
            wanted_hz = [float(f)*1e6 for f in freqs]
        else:
            wanted_hz = [float(f) for f in freqs]
        blocks = load_swe(path, wanted_hz)

    results: List[Tuple[float, Dict[str, np.ndarray]]] = []
    for blk in blocks:
        res = reconstruct_block(blk, n_theta=n_theta, n_phi=n_phi,
                                hemisphere=hemisphere, convention=convention)
        results.append((blk.freq_hz, res))
        if make_plots:
            title = f"{blk.freq_hz/1e6:.1f} MHz Beam (Zenith center, Horizon rim)"
            png = None
            if out_npz_prefix:
                png = f"{out_npz_prefix}_{blk.freq_hz/1e6:.1f}MHz_polar.png"
            polar_plot(res["E_db"], res["theta"], res["phi"], title=title, save=png)
        if out_npz_prefix:
            npz_path = f"{out_npz_prefix}_{blk.freq_hz/1e6:.1f}MHz.npz"
            np.savez(npz_path, freq_hz=blk.freq_hz, **res)
    return results

# ----------------------------------- CLI ---------------------------------------

def _demo():
    """
    Example usage. Adjust the path and uncomment to test.
    """
    path = "SKALA_4_1_FarField1.sph"
    # reconstruct only 50, 75 and 100 MHz, save outputs and polar plots:
    reconstruct_from_file(path, freqs=[50.0, 75.0, 100.0], in_mhz=True,
                          n_theta=181, n_phi=360, hemisphere="upper",
                          convention="feko", make_plots=True,
                          out_npz_prefix="beam_out/beam")

if __name__ == "__main__":
    _demo()

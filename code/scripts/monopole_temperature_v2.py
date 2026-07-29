#!/usr/bin/env python3
"""Core visibility-to-monopole-temperature operations for the v2 pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ReductionSlice:
    """Per-frequency, per-polarisation matched-reduction products."""

    temperature_k: np.ndarray
    sigma_temperature_k: np.ndarray
    numerator_real_per_k: np.ndarray
    numerator_imag_per_k: np.ndarray
    imaginary_temperature_k: np.ndarray
    denominator_per_k2: np.ndarray
    valid_mask: np.ndarray
    n_terms: np.ndarray
    n_effective: np.ndarray


def reduce_visibility_slice(
    vis_jy: np.ndarray,
    kernel_jy_per_k: np.ndarray,
    baseline_masks: np.ndarray,
    sigma_component_jy: np.ndarray,
    pol_indices: Sequence[int],
) -> ReductionSlice:
    """Project one visibility time slice onto the unit-monopole response.

    ``sigma_component_jy`` is the RMS of each real or imaginary visibility
    component. The phase-aligned real component therefore has the same RMS.
    XX and YY are reduced independently and occupy the final array axis.
    """

    vis = np.asarray(vis_jy, dtype=np.complex128)
    kernel = np.asarray(kernel_jy_per_k, dtype=np.complex128)
    masks = np.asarray(baseline_masks, dtype=bool)
    sigma = np.asarray(sigma_component_jy, dtype=float)
    pols = tuple(int(p) for p in pol_indices)

    if vis.shape != kernel.shape or vis.ndim != 3:
        raise ValueError(f"Expected matching (nf,nbl,npol) arrays, got {vis.shape} and {kernel.shape}")
    nf, nbl, npol = vis.shape
    if masks.shape != (nf, nbl):
        raise ValueError(f"Baseline-mask shape {masks.shape} does not match {(nf, nbl)}")
    if sigma.shape != (nf, npol):
        raise ValueError(f"Noise shape {sigma.shape} does not match {(nf, npol)}")
    if not pols:
        raise ValueError("At least one polarisation index is required")
    if min(pols) < 0 or max(pols) >= npol:
        raise ValueError(f"Polarisation indices {pols} are invalid for npol={npol}")

    shape = (nf, len(pols))
    temperature = np.full(shape, np.nan, dtype=float)
    sigma_temperature = np.full(shape, np.nan, dtype=float)
    numerator_real = np.full(shape, np.nan, dtype=float)
    numerator_imag = np.full(shape, np.nan, dtype=float)
    imaginary_temperature = np.full(shape, np.nan, dtype=float)
    denominator = np.zeros(shape, dtype=float)
    valid_mask = np.zeros(shape, dtype=bool)
    n_terms = np.zeros(shape, dtype=np.int32)
    n_effective = np.zeros(shape, dtype=float)

    for jf in range(nf):
        baseline_valid = masks[jf]
        if not np.any(baseline_valid):
            continue
        for jp, p in enumerate(pols):
            noise_rms = float(sigma[jf, p])
            if not np.isfinite(noise_rms) or noise_rms <= 0:
                continue
            k = kernel[jf, :, p]
            v = vis[jf, :, p]
            valid = baseline_valid & np.isfinite(k) & np.isfinite(v)
            if not np.any(valid):
                continue

            inv_variance = 1.0 / (noise_rms * noise_rms)
            response_weight = np.square(np.abs(k[valid])) * inv_variance
            den = float(np.sum(response_weight))
            if not np.isfinite(den) or den <= 0:
                continue
            numerator = np.sum(np.conjugate(k[valid]) * v[valid]) * inv_variance
            if not np.isfinite(numerator):
                continue

            temperature[jf, jp] = float(numerator.real / den)
            sigma_temperature[jf, jp] = float(np.sqrt(1.0 / den))
            numerator_real[jf, jp] = float(numerator.real)
            numerator_imag[jf, jp] = float(numerator.imag)
            imaginary_temperature[jf, jp] = float(numerator.imag / den)
            denominator[jf, jp] = den
            valid_mask[jf, jp] = True
            n_terms[jf, jp] = int(np.count_nonzero(valid))
            sum_w2 = float(np.sum(np.square(response_weight)))
            n_effective[jf, jp] = den * den / sum_w2 if sum_w2 > 0 else 0.0

    return ReductionSlice(
        temperature_k=temperature,
        sigma_temperature_k=sigma_temperature,
        numerator_real_per_k=numerator_real,
        numerator_imag_per_k=numerator_imag,
        imaginary_temperature_k=imaginary_temperature,
        denominator_per_k2=denominator,
        valid_mask=valid_mask,
        n_terms=n_terms,
        n_effective=n_effective,
    )


def add_uniform_signal(
    vis_jy: np.ndarray,
    kernel_jy_per_k: np.ndarray,
    signal_k: np.ndarray,
    pol_indices: Sequence[int],
) -> np.ndarray:
    """Return a copy of ``vis_jy`` with a real uniform-sky signal added."""

    vis = np.asarray(vis_jy, dtype=np.complex128).copy()
    kernel = np.asarray(kernel_jy_per_k, dtype=np.complex128)
    signal = np.asarray(signal_k, dtype=float)
    if vis.shape != kernel.shape or signal.shape != (vis.shape[0],):
        raise ValueError("Visibility, kernel, and signal shapes do not agree")
    for p in pol_indices:
        vis[:, :, int(p)] += kernel[:, :, int(p)] * signal[:, None]
    return vis


def weighted_frequency_mean(values: np.ndarray, sigma: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance mean over all axes except frequency axis 1."""

    values = np.asarray(values, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if values.shape != sigma.shape or values.shape != valid.shape or values.ndim != 3:
        raise ValueError("Expected matching (ntime,nfreq,npol) arrays")
    mask = valid & np.isfinite(values) & np.isfinite(sigma) & (sigma > 0)
    weights = np.zeros_like(sigma)
    weights[mask] = 1.0 / np.square(sigma[mask])
    sum_w = np.sum(weights, axis=(0, 2))
    mean = np.full(values.shape[1], np.nan, dtype=float)
    error = np.full(values.shape[1], np.nan, dtype=float)
    good = sum_w > 0
    mean[good] = np.sum(weights * np.where(mask, values, 0.0), axis=(0, 2))[good] / sum_w[good]
    error[good] = np.sqrt(1.0 / sum_w[good])
    return mean, error

#!/usr/bin/env python3
"""Deterministic single-GSM matched GLS used by the formal v2 validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MODEL_ORDERS = {"M0": 0, "M1": 1, "M2": 2, "M3": 3}


def load_components(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        result = {key: np.asarray(data[key]) for key in data.files}
    required = ["selected_freqs_mhz", "T_bg_K", "T21_template_K", "sigma_T_K", "valid_mask"]
    missing = [key for key in required if key not in result]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    shape = result["T_bg_K"].shape
    if len(shape) != 3:
        raise ValueError(f"T_bg_K must have shape (ntime,nfreq,npol), got {shape}")
    if result["sigma_T_K"].shape != shape or result["valid_mask"].shape != shape:
        raise ValueError("T_bg_K, sigma_T_K, and valid_mask shapes differ")
    if result["T21_template_K"].shape != (shape[1],):
        raise ValueError("T21_template_K does not match the frequency dimension")
    return result


def foreground_modes(
    foreground_k: np.ndarray,
    freqs_mhz: np.ndarray,
    model_order: str,
) -> tuple[np.ndarray, list[str], float]:
    """Return GSM-modulated log-polynomial modes through the requested order."""

    if model_order not in MODEL_ORDERS:
        raise ValueError(f"Unknown model order {model_order}; choose from {sorted(MODEL_ORDERS)}")
    foreground = np.asarray(foreground_k, dtype=float)
    freqs = np.asarray(freqs_mhz, dtype=float)
    if foreground.ndim != 3 or freqs.shape != (foreground.shape[1],):
        raise ValueError("Foreground and frequency shapes do not agree")
    pivot = float(np.exp(np.mean(np.log(freqs))))
    x = np.log(freqs / pivot)[None, :, None]
    max_power = MODEL_ORDERS[model_order]
    modes = [foreground * np.power(x, power) for power in range(max_power + 1)]
    names = ["a_FG" if power == 0 else f"a_FG_x{power}" for power in range(max_power + 1)]
    return np.stack(modes, axis=-1), names, pivot


@dataclass(frozen=True)
class FitResult:
    theta: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray
    parameter_names: tuple[str, ...]
    model_k: np.ndarray
    residual_k: np.ndarray
    chi2: float
    chi2_reduced: float
    ndof: int
    rank: int
    condition_number_scaled: float
    condition_number_raw: float
    residual_rms_k: float

    @property
    def amplitude(self) -> float:
        return float(self.theta[0])

    @property
    def sigma_amplitude(self) -> float:
        return float(np.sqrt(max(float(self.covariance[0, 0]), 0.0)))


class MatchedGLSProjector:
    """Reusable GLS projector for a fixed GSM, signal template, and covariance."""

    def __init__(
        self,
        foreground_k: np.ndarray,
        signal_k: np.ndarray,
        sigma_k: np.ndarray,
        valid_mask: np.ndarray,
        freqs_mhz: np.ndarray,
        model_order: str = "M0",
        rcond: float = 1e-12,
    ):
        self.foreground = np.asarray(foreground_k, dtype=float)
        self.signal = np.asarray(signal_k, dtype=float)
        self.sigma_cube = np.asarray(sigma_k, dtype=float)
        self.valid_mask = np.asarray(valid_mask, dtype=bool)
        self.freqs = np.asarray(freqs_mhz, dtype=float)
        self.model_order = str(model_order)
        self.rcond = float(rcond)
        if self.foreground.ndim != 3:
            raise ValueError("foreground_k must have shape (ntime,nfreq,npol)")
        if self.sigma_cube.shape != self.foreground.shape or self.valid_mask.shape != self.foreground.shape:
            raise ValueError("Foreground, sigma, and mask shapes differ")
        if self.signal.shape != (self.foreground.shape[1],) or self.freqs.shape != self.signal.shape:
            raise ValueError("Signal/frequency dimensions do not match the foreground cube")

        self.mask = (
            self.valid_mask
            & np.isfinite(self.foreground)
            & np.isfinite(self.sigma_cube)
            & (self.sigma_cube > 0)
        )
        if not np.all(np.isfinite(self.signal)):
            raise ValueError("Signal template contains non-finite values")
        fg_modes, fg_names, self.pivot_mhz = foreground_modes(
            self.foreground, self.freqs, self.model_order
        )
        signal_cube = np.broadcast_to(self.signal[None, :, None], self.foreground.shape)
        columns = [signal_cube[self.mask]]
        columns.extend(fg_modes[..., index][self.mask] for index in range(fg_modes.shape[-1]))
        self.parameter_names = tuple(["A21", *fg_names])
        self.design = np.column_stack(columns).astype(float)
        self.sigma = self.sigma_cube[self.mask].astype(float)
        self.design_white = self.design / self.sigma[:, None]

        self.column_scale = np.linalg.norm(self.design_white, axis=0)
        if np.any(~np.isfinite(self.column_scale)) or np.any(self.column_scale <= 0):
            raise RuntimeError("At least one whitened design column has invalid norm")
        design_scaled = self.design_white / self.column_scale[None, :]
        self.u, self.singular_values_scaled, self.vt = np.linalg.svd(design_scaled, full_matrices=False)
        cutoff = self.rcond * float(self.singular_values_scaled[0])
        self.keep = self.singular_values_scaled > cutoff
        self.rank = int(np.count_nonzero(self.keep))
        if self.rank != self.design.shape[1]:
            raise RuntimeError(
                f"Matched design is rank deficient: rank={self.rank}, columns={self.design.shape[1]}"
            )
        self.ndof = int(self.design.shape[0] - self.rank)
        self.condition_number_scaled = float(
            self.singular_values_scaled[0] / self.singular_values_scaled[self.keep][-1]
        )
        raw_singular = np.linalg.svd(self.design_white, compute_uv=False)
        self.condition_number_raw = float(raw_singular[0] / raw_singular[-1])

        inverse_s2 = np.zeros_like(self.singular_values_scaled)
        inverse_s2[self.keep] = 1.0 / np.square(self.singular_values_scaled[self.keep])
        covariance_scaled = (self.vt.T * inverse_s2) @ self.vt
        self.covariance = covariance_scaled / np.outer(self.column_scale, self.column_scale)
        diagonal = np.sqrt(np.maximum(np.diag(self.covariance), 0.0))
        self.correlation = self.covariance / np.outer(diagonal, diagonal)

    def fit(self, data_k: np.ndarray) -> FitResult:
        data = np.asarray(data_k, dtype=float)
        if data.shape != self.foreground.shape:
            raise ValueError(f"Data shape {data.shape} does not match {self.foreground.shape}")
        if not np.all(np.isfinite(data[self.mask])):
            raise ValueError("Data contain non-finite values in fitted cells")
        y = data[self.mask]
        y_white = y / self.sigma
        projection = self.u[:, self.keep].T @ y_white
        theta_scaled = self.vt[self.keep, :].T @ (
            projection / self.singular_values_scaled[self.keep]
        )
        theta = theta_scaled / self.column_scale
        model_flat = self.design @ theta
        residual_flat = y - model_flat
        chi2 = float(np.sum(np.square(residual_flat / self.sigma)))
        model = np.full_like(data, np.nan, dtype=float)
        residual = np.full_like(data, np.nan, dtype=float)
        model[self.mask] = model_flat
        residual[self.mask] = residual_flat
        return FitResult(
            theta=theta,
            covariance=self.covariance.copy(),
            correlation=self.correlation.copy(),
            parameter_names=self.parameter_names,
            model_k=model,
            residual_k=residual,
            chi2=chi2,
            chi2_reduced=chi2 / self.ndof if self.ndof > 0 else float("nan"),
            ndof=self.ndof,
            rank=self.rank,
            condition_number_scaled=self.condition_number_scaled,
            condition_number_raw=self.condition_number_raw,
            residual_rms_k=float(np.sqrt(np.mean(np.square(residual_flat)))),
        )

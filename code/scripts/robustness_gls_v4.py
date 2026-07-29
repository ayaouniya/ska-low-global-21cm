#!/usr/bin/env python3
"""Grouped foreground-marginalised GLS for formal robustness experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MODEL_ORDERS = {"M0": 0, "M1": 1, "M2": 2, "M3": 3}
COEFFICIENT_GRANULARITIES = {"G", "P", "L4", "L8", "T", "L4-P", "L8-P", "T-P"}


def foreground_modes(
    foreground_k: np.ndarray,
    frequencies_mhz: np.ndarray,
    model_order: str,
) -> tuple[np.ndarray, tuple[str, ...], float]:
    if model_order not in MODEL_ORDERS:
        raise ValueError(f"Unknown foreground model {model_order}")
    foreground = np.asarray(foreground_k, dtype=float)
    frequencies = np.asarray(frequencies_mhz, dtype=float)
    if foreground.ndim != 3 or frequencies.shape != (foreground.shape[1],):
        raise ValueError("Foreground cube and frequency grid do not agree")
    pivot = float(np.exp(np.mean(np.log(frequencies))))
    x = np.log(frequencies / pivot)[None, :, None]
    order = MODEL_ORDERS[model_order]
    modes = np.stack([foreground * x**power for power in range(order + 1)], axis=-1)
    names = tuple("a_FG" if power == 0 else f"a_FG_x{power}" for power in range(order + 1))
    return modes, names, pivot


def coefficient_group_ids(shape: tuple[int, int, int], granularity: str) -> np.ndarray:
    if granularity not in COEFFICIENT_GRANULARITIES:
        raise ValueError(f"Unknown coefficient granularity {granularity}")
    nt, nf, npol = shape
    time = np.arange(nt)[:, None, None]
    pol = np.arange(npol)[None, None, :]
    if granularity == "G":
        group = np.zeros((nt, 1, npol), dtype=int)
    elif granularity == "P":
        group = np.broadcast_to(pol, (nt, 1, npol)).copy()
    elif granularity in {"L4", "L8", "T", "L4-P", "L8-P", "T-P"}:
        if granularity.startswith("L4"):
            n_time_groups = 4
            time_group = np.minimum(time * n_time_groups // nt, n_time_groups - 1)
        elif granularity.startswith("L8"):
            n_time_groups = 8
            time_group = np.minimum(time * n_time_groups // nt, n_time_groups - 1)
        else:
            n_time_groups = nt
            time_group = time
        if granularity.endswith("-P"):
            group = time_group * npol + pol
        else:
            group = np.broadcast_to(time_group, (nt, 1, npol)).copy()
    else:  # pragma: no cover
        raise AssertionError(granularity)
    return np.broadcast_to(group, (nt, nf, npol)).copy()


@dataclass(frozen=True)
class RobustFitResult:
    amplitude: float
    sigma_amplitude: float
    nuisance_coefficients: np.ndarray
    nuisance_group_ids: np.ndarray
    nuisance_mode_names: tuple[str, ...]
    model_k: np.ndarray
    residual_k: np.ndarray
    residual_white: np.ndarray
    chi2: float
    chi2_reduced: float
    ndof: int
    rank: int
    residual_rms_k: float


class GroupedForegroundGLS:
    """One global signal amplitude with disjoint grouped foreground coefficients."""

    def __init__(
        self,
        foreground_k: np.ndarray,
        signal_k: np.ndarray,
        sigma_k: np.ndarray,
        valid_mask: np.ndarray,
        frequencies_mhz: np.ndarray,
        model_order: str = "M0",
        coefficient_granularity: str = "G",
        rcond: float = 1e-12,
    ):
        self.foreground = np.asarray(foreground_k, dtype=float)
        self.signal = np.asarray(signal_k, dtype=float)
        self.sigma_cube = np.asarray(sigma_k, dtype=float)
        self.valid_input = np.asarray(valid_mask, dtype=bool)
        self.frequencies = np.asarray(frequencies_mhz, dtype=float)
        self.model_order = model_order
        self.coefficient_granularity = coefficient_granularity
        self.rcond = float(rcond)
        if self.foreground.ndim != 3:
            raise ValueError("foreground_k must have shape (ntime,nfreq,npol)")
        if self.sigma_cube.shape != self.foreground.shape or self.valid_input.shape != self.foreground.shape:
            raise ValueError("Foreground, noise, and valid-mask shapes differ")
        if self.signal.shape == (self.foreground.shape[1],):
            signal_cube = np.broadcast_to(self.signal[None, :, None], self.foreground.shape)
        elif self.signal.shape == self.foreground.shape:
            signal_cube = self.signal
        else:
            raise ValueError(
                "Signal template must have shape (nfreq,) or match the foreground cube; "
                f"got {self.signal.shape} for foreground {self.foreground.shape}"
            )
        self.signal_cube = np.asarray(signal_cube, dtype=float)

        self.modes, self.mode_names, self.pivot_mhz = foreground_modes(
            self.foreground, self.frequencies, model_order
        )
        self.mask = (
            self.valid_input
            & np.isfinite(self.foreground)
            & np.isfinite(self.sigma_cube)
            & (self.sigma_cube > 0)
            & np.isfinite(self.signal_cube)
            & np.all(np.isfinite(self.modes), axis=-1)
        )
        self.flat_indices = np.flatnonzero(self.mask.ravel())
        self.sigma = self.sigma_cube.ravel()[self.flat_indices]
        self.signal_white = self.signal_cube.ravel()[self.flat_indices] / self.sigma
        modes_flat = self.modes.reshape(-1, self.modes.shape[-1])[self.flat_indices]
        self.modes_white = modes_flat / self.sigma[:, None]
        groups_cube = coefficient_group_ids(self.foreground.shape, coefficient_granularity)
        self.row_group_ids = groups_cube.ravel()[self.flat_indices]
        self.group_ids = np.unique(self.row_group_ids)
        self.n_modes = self.modes.shape[-1]
        self.groups: list[dict[str, np.ndarray | int | float]] = []
        self.signal_residual_white = self.signal_white.copy()
        local_conditions = []
        correlations = []
        total_nuisance_rank = 0
        for group_id in self.group_ids:
            rows = np.flatnonzero(self.row_group_ids == group_id)
            design = self.modes_white[rows]
            column_scale = np.linalg.norm(design, axis=0)
            if np.any(~np.isfinite(column_scale)) or np.any(column_scale <= 0):
                raise RuntimeError(f"Invalid foreground column scale in group {group_id}")
            design_scaled = design / column_scale[None, :]
            u, singular_values, vt = np.linalg.svd(design_scaled, full_matrices=False)
            keep = singular_values > self.rcond * singular_values[0]
            rank = int(np.count_nonzero(keep))
            if rank != self.n_modes:
                raise RuntimeError(
                    f"Foreground block {group_id} is rank deficient: {rank}/{self.n_modes}"
                )
            kept_u = u[:, keep]
            signal_group = self.signal_white[rows]
            self.signal_residual_white[rows] -= kept_u @ (kept_u.T @ signal_group)
            condition = float(singular_values[0] / singular_values[keep][-1])
            local_conditions.append(condition)
            total_nuisance_rank += rank

            inverse_s2 = np.zeros_like(singular_values)
            inverse_s2[keep] = 1.0 / singular_values[keep] ** 2
            covariance_scaled = (vt.T * inverse_s2) @ vt
            b_scaled = design_scaled.T @ signal_group
            z_scaled = covariance_scaled @ b_scaled
            signal_den_placeholder = 1.0
            nuisance_variance_placeholder = np.diag(covariance_scaled)
            self.groups.append(
                {
                    "group_id": int(group_id),
                    "rows": rows,
                    "design": design,
                    "column_scale": column_scale,
                    "u": kept_u,
                    "singular_values": singular_values[keep],
                    "vt": vt[keep],
                    "covariance_scaled": covariance_scaled,
                    "z_scaled": z_scaled,
                    "nuisance_variance_scaled": nuisance_variance_placeholder,
                    "signal_den_placeholder": signal_den_placeholder,
                    "condition": condition,
                }
            )

        self.signal_norm2_before_foreground = float(self.signal_white @ self.signal_white)
        self.denominator = float(self.signal_residual_white @ self.signal_residual_white)
        if not np.isfinite(self.denominator) or self.denominator <= 0:
            raise RuntimeError("Signal is fully degenerate with the grouped foreground model")
        self.sigma_amplitude = float(1.0 / np.sqrt(self.denominator))
        self.information_fraction = float(self.denominator / self.signal_norm2_before_foreground)
        self.multiple_correlation = float(np.sqrt(max(0.0, 1.0 - self.information_fraction)))
        self.local_foreground_condition_max = float(np.max(local_conditions))
        self.local_foreground_condition_median = float(np.median(local_conditions))
        self.condition_number_proxy = float(
            max(self.local_foreground_condition_max, 1.0 / np.sqrt(self.information_fraction))
        )
        self.rank = int(1 + total_nuisance_rank)
        self.ndof = int(self.flat_indices.size - self.rank)

        for group in self.groups:
            z_scaled = np.asarray(group["z_scaled"])
            covariance_scaled = np.asarray(group["covariance_scaled"])
            variance = np.diag(covariance_scaled) + z_scaled**2 / self.denominator
            corr = (-z_scaled / self.denominator) / np.sqrt((1.0 / self.denominator) * variance)
            correlations.extend(corr.tolist())
        self.signal_nuisance_correlation_max_abs = float(np.max(np.abs(correlations)))
        self.signal_nuisance_correlation_first = float(correlations[0])

    @property
    def n_rows(self) -> int:
        return int(self.flat_indices.size)

    @property
    def n_groups(self) -> int:
        return int(self.group_ids.size)

    def _data_white(self, data_k: np.ndarray) -> np.ndarray:
        data = np.asarray(data_k, dtype=float)
        if data.shape != self.foreground.shape:
            raise ValueError(f"Data shape {data.shape} does not match {self.foreground.shape}")
        values = data.ravel()[self.flat_indices]
        if not np.all(np.isfinite(values)):
            raise ValueError("Data contain non-finite values in fitted cells")
        return values / self.sigma

    def fit(self, data_k: np.ndarray) -> RobustFitResult:
        data = np.asarray(data_k, dtype=float)
        data_white = self._data_white(data)
        amplitude = float(self.signal_residual_white @ data_white / self.denominator)
        nuisance = np.empty((self.n_groups, self.n_modes), dtype=float)
        model_white = amplitude * self.signal_white
        for group_index, group in enumerate(self.groups):
            rows = np.asarray(group["rows"], dtype=int)
            u = np.asarray(group["u"], dtype=float)
            singular_values = np.asarray(group["singular_values"], dtype=float)
            vt = np.asarray(group["vt"], dtype=float)
            column_scale = np.asarray(group["column_scale"], dtype=float)
            rhs = data_white[rows] - amplitude * self.signal_white[rows]
            theta_scaled = vt.T @ ((u.T @ rhs) / singular_values)
            coefficients = theta_scaled / column_scale
            nuisance[group_index] = coefficients
            model_white[rows] += np.asarray(group["design"]) @ coefficients
        residual_white = data_white - model_white
        chi2 = float(residual_white @ residual_white)

        model = np.full_like(data, np.nan, dtype=float)
        residual = np.full_like(data, np.nan, dtype=float)
        model_values = model_white * self.sigma
        residual_values = residual_white * self.sigma
        model.ravel()[self.flat_indices] = model_values
        residual.ravel()[self.flat_indices] = residual_values
        return RobustFitResult(
            amplitude=amplitude,
            sigma_amplitude=self.sigma_amplitude,
            nuisance_coefficients=nuisance,
            nuisance_group_ids=self.group_ids.copy(),
            nuisance_mode_names=self.mode_names,
            model_k=model,
            residual_k=residual,
            residual_white=residual_white,
            chi2=chi2,
            chi2_reduced=chi2 / self.ndof if self.ndof > 0 else float("nan"),
            ndof=self.ndof,
            rank=self.rank,
            residual_rms_k=float(np.sqrt(np.mean(residual_values**2))),
        )

    def simulate_noise(
        self,
        deterministic_data_k: np.ndarray,
        seeds: np.ndarray,
        batch_size: int = 64,
    ) -> dict[str, np.ndarray]:
        """Add independent unit white noise without materialising noisy data cubes."""

        seeds = np.asarray(seeds, dtype=int)
        deterministic = self.fit(deterministic_data_k)
        amplitudes = np.empty(seeds.size, dtype=float)
        chi2 = np.empty(seeds.size, dtype=float)
        for batch_start in range(0, seeds.size, batch_size):
            batch_stop = min(seeds.size, batch_start + batch_size)
            batch_seeds = seeds[batch_start:batch_stop]
            noise = np.column_stack(
                [np.random.default_rng(int(seed)).standard_normal(self.n_rows) for seed in batch_seeds]
            )
            nuisance_residual = noise.copy()
            for group in self.groups:
                rows = np.asarray(group["rows"], dtype=int)
                u = np.asarray(group["u"], dtype=float)
                nuisance_residual[rows] -= u @ (u.T @ nuisance_residual[rows])
            amplitude_noise = self.signal_residual_white @ nuisance_residual / self.denominator
            final_noise_residual = nuisance_residual - self.signal_residual_white[:, None] * amplitude_noise
            total_residual = deterministic.residual_white[:, None] + final_noise_residual
            amplitudes[batch_start:batch_stop] = deterministic.amplitude + amplitude_noise
            chi2[batch_start:batch_stop] = np.einsum("ij,ij->j", total_residual, total_residual)
        return {
            "amplitude": amplitudes,
            "chi2": chi2,
            "chi2_reduced": chi2 / self.ndof,
            "deterministic_amplitude": np.asarray(deterministic.amplitude),
            "sigma_amplitude": np.asarray(self.sigma_amplitude),
        }

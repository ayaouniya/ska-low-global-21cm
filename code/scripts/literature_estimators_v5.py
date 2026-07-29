#!/usr/bin/env python3
"""Small, auditable spectral estimators used by the v5 method comparison.

The module contains two foreground treatments:

* the power-law series used by McKinley et al. (2020), fitted with stable
  weighted least squares; and
* a derivative-constrained version of the same basis.  The latter follows
  the maximally-smooth-function definition of Bevins et al. (2021), but is
  implemented directly with NumPy rather than depending on ``maxsmooth``.

All visibility-domain operations remain in the experiment runner.  Inputs to
this module are one-dimensional spectra in kelvin.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class SpectrumFitResult:
    amplitude: float
    sigma_amplitude: float
    foreground_coefficients: np.ndarray
    model_k: np.ndarray
    foreground_model_k: np.ndarray
    residual_k: np.ndarray
    chi2: float
    chi2_reduced: float
    residual_rms_k: float
    rank: int
    ndof: int
    condition_number: float
    signal_foreground_correlation: float
    derivative_signs: tuple[int, ...] | None = None
    maximum_constraint_violation: float = 0.0
    optimiser_success: bool = True
    active_constraint_count: int = 0


def power_law_series_basis(
    frequencies_mhz: np.ndarray,
    order: int,
    pivot_mhz: float = 75.0,
    spectral_index: float = -2.5,
) -> np.ndarray:
    """Return columns ``(nu/pivot)**(n + spectral_index)`` for ``n < order``.

    This is a rescaled form of the foreground basis in equation (7) of
    McKinley et al. (2020).  Rescaling the frequency only changes coefficient
    units and leaves the fitted function space unchanged.
    """

    frequency = np.asarray(frequencies_mhz, dtype=float)
    if frequency.ndim != 1 or np.any(~np.isfinite(frequency)) or np.any(frequency <= 0):
        raise ValueError("frequencies_mhz must be a finite positive 1D array")
    if order < 1:
        raise ValueError("order must be positive")
    x = frequency / float(pivot_mhz)
    powers = np.arange(order, dtype=float) + float(spectral_index)
    return x[:, None] ** powers[None, :]


def power_law_derivative_basis(
    frequencies_mhz: np.ndarray,
    order: int,
    derivative_order: int,
    pivot_mhz: float = 75.0,
    spectral_index: float = -2.5,
) -> np.ndarray:
    """Derivative of :func:`power_law_series_basis` with respect to ``nu/pivot``."""

    frequency = np.asarray(frequencies_mhz, dtype=float)
    if derivative_order < 0:
        raise ValueError("derivative_order must be non-negative")
    x = frequency / float(pivot_mhz)
    powers = np.arange(order, dtype=float) + float(spectral_index)
    prefactor = np.ones(order, dtype=float)
    for offset in range(derivative_order):
        prefactor *= powers - offset
    return prefactor[None, :] * x[:, None] ** (powers[None, :] - derivative_order)


def _scaled_svd_solution(
    design: np.ndarray,
    data: np.ndarray,
    sigma: np.ndarray,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    design = np.asarray(design, dtype=float)
    data = np.asarray(data, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if design.ndim != 2 or data.shape != (design.shape[0],) or sigma.shape != data.shape:
        raise ValueError("Design, data, and sigma shapes do not agree")
    if np.any(~np.isfinite(design)) or np.any(~np.isfinite(data)):
        raise ValueError("Design and data must be finite")
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("sigma must be finite and positive")

    design_white = design / sigma[:, None]
    data_white = data / sigma
    scales = np.linalg.norm(design_white, axis=0)
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise RuntimeError("A design column has zero or invalid weighted norm")
    design_scaled = design_white / scales[None, :]
    u, singular_values, vt = np.linalg.svd(design_scaled, full_matrices=False)
    keep = singular_values > float(rcond) * singular_values[0]
    rank = int(np.count_nonzero(keep))
    if rank != design.shape[1]:
        raise RuntimeError(f"Spectrum design is rank deficient: {rank}/{design.shape[1]}")
    parameters_scaled = vt[keep].T @ ((u[:, keep].T @ data_white) / singular_values[keep])
    parameters = parameters_scaled / scales
    covariance_scaled = (vt[keep].T / np.square(singular_values[keep])) @ vt[keep]
    covariance = covariance_scaled / np.outer(scales, scales)
    condition = float(singular_values[keep][0] / singular_values[keep][-1])
    return parameters, covariance, rank, condition


def fit_power_law_gls(
    data_k: np.ndarray,
    sigma_k: np.ndarray,
    frequencies_mhz: np.ndarray,
    signal_template_k: np.ndarray,
    foreground_order: int,
    rcond: float = 1e-12,
) -> SpectrumFitResult:
    """Jointly fit one signal amplitude and a McKinley foreground series."""

    data = np.asarray(data_k, dtype=float)
    sigma = np.asarray(sigma_k, dtype=float)
    signal = np.asarray(signal_template_k, dtype=float)
    foreground = power_law_series_basis(frequencies_mhz, foreground_order)
    design = np.column_stack((signal, foreground))
    parameters, covariance, rank, condition = _scaled_svd_solution(
        design, data, sigma, rcond
    )
    model = design @ parameters
    foreground_model = foreground @ parameters[1:]
    residual = data - model
    chi2 = float(np.sum(np.square(residual / sigma)))
    ndof = int(data.size - rank)
    correlation = covariance[0, 1:] / np.sqrt(covariance[0, 0] * np.diag(covariance)[1:])
    return SpectrumFitResult(
        amplitude=float(parameters[0]),
        sigma_amplitude=float(np.sqrt(covariance[0, 0])),
        foreground_coefficients=parameters[1:].copy(),
        model_k=model,
        foreground_model_k=foreground_model,
        residual_k=residual,
        chi2=chi2,
        chi2_reduced=chi2 / ndof if ndof > 0 else float("nan"),
        residual_rms_k=float(np.sqrt(np.mean(np.square(residual)))),
        rank=rank,
        ndof=ndof,
        condition_number=condition,
        signal_foreground_correlation=float(np.max(np.abs(correlation))),
    )


def fit_template_gls(
    data_k: np.ndarray,
    sigma_k: np.ndarray,
    signal_template_k: np.ndarray,
    foreground_template_k: np.ndarray,
    rcond: float = 1e-12,
) -> SpectrumFitResult:
    """Fit one signal amplitude and one foreground-template normalisation."""

    data = np.asarray(data_k, dtype=float)
    sigma = np.asarray(sigma_k, dtype=float)
    signal = np.asarray(signal_template_k, dtype=float)
    foreground = np.asarray(foreground_template_k, dtype=float)
    design = np.column_stack((signal, foreground))
    parameters, covariance, rank, condition = _scaled_svd_solution(
        design, data, sigma, rcond
    )
    model = design @ parameters
    residual = data - model
    chi2 = float(np.sum(np.square(residual / sigma)))
    ndof = int(data.size - rank)
    correlation = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    return SpectrumFitResult(
        amplitude=float(parameters[0]),
        sigma_amplitude=float(np.sqrt(covariance[0, 0])),
        foreground_coefficients=np.asarray([parameters[1]]),
        model_k=model,
        foreground_model_k=foreground * parameters[1],
        residual_k=residual,
        chi2=chi2,
        chi2_reduced=chi2 / ndof if ndof > 0 else float("nan"),
        residual_rms_k=float(np.sqrt(np.mean(np.square(residual)))),
        rank=rank,
        ndof=ndof,
        condition_number=condition,
        signal_foreground_correlation=float(correlation),
    )


class MaximallySmoothFitter:
    """Joint signal + derivative-constrained foreground quadratic fitter.

    Derivatives of foreground order ``m >= 2`` are required to retain one
    sign over a dense frequency grid.  A sign tuple can be frozen after a
    foreground-only development fit, or all sign combinations can be tested.
    """

    def __init__(
        self,
        frequencies_mhz: np.ndarray,
        sigma_k: np.ndarray,
        foreground_order: int,
        signal_template_k: np.ndarray | None = None,
        pivot_mhz: float = 75.0,
        spectral_index: float = -2.5,
        constraint_grid_size: int = 181,
        rcond: float = 1e-12,
    ):
        self.frequencies = np.asarray(frequencies_mhz, dtype=float)
        self.sigma = np.asarray(sigma_k, dtype=float)
        self.order = int(foreground_order)
        self.pivot_mhz = float(pivot_mhz)
        self.spectral_index = float(spectral_index)
        self.rcond = float(rcond)
        if self.sigma.shape != self.frequencies.shape or np.any(self.sigma <= 0):
            raise ValueError("Frequency and sigma arrays must agree and sigma must be positive")
        if self.order < 3:
            raise ValueError("A maximally smooth fit requires foreground_order >= 3")
        self.signal = None if signal_template_k is None else np.asarray(signal_template_k, dtype=float)
        if self.signal is not None and self.signal.shape != self.frequencies.shape:
            raise ValueError("Signal template and frequency arrays must agree")

        self.foreground_basis = power_law_series_basis(
            self.frequencies, self.order, self.pivot_mhz, self.spectral_index
        )
        if self.signal is None:
            self.design = self.foreground_basis
            self.foreground_offset = 0
        else:
            self.design = np.column_stack((self.signal, self.foreground_basis))
            self.foreground_offset = 1
        self.design_white = self.design / self.sigma[:, None]
        self.column_scales = np.linalg.norm(self.design_white, axis=0)
        self.design_scaled = self.design_white / self.column_scales[None, :]
        _, singular_values, vt = np.linalg.svd(self.design_scaled, full_matrices=False)
        if singular_values[-1] <= self.rcond * singular_values[0]:
            raise RuntimeError("Maximally-smooth design is rank deficient")
        self.condition_number = float(singular_values[0] / singular_values[-1])
        # R satisfies X^T X = R^T R.  Working in q=R theta coordinates
        # turns each fixed-sign constrained fit into a Euclidean projection.
        self.metric_root = singular_values[:, None] * vt

        grid = np.linspace(self.frequencies.min(), self.frequencies.max(), constraint_grid_size)
        blocks = []
        for derivative_order in range(2, self.order):
            derivative = power_law_derivative_basis(
                grid,
                self.order,
                derivative_order,
                self.pivot_mhz,
                self.spectral_index,
            )
            block = np.zeros((grid.size, self.design.shape[1]), dtype=float)
            block[:, self.foreground_offset :] = (
                derivative / self.column_scales[self.foreground_offset :][None, :]
            )
            row_norm = np.linalg.norm(block, axis=1)
            block /= row_norm[:, None]
            blocks.append(block)
        self.constraint_blocks = tuple(blocks)

    @property
    def derivative_orders(self) -> tuple[int, ...]:
        return tuple(range(2, self.order))

    @property
    def all_signs(self) -> tuple[tuple[int, ...], ...]:
        return tuple(product((-1, 1), repeat=len(self.derivative_orders)))

    def _constraint_matrix(self, signs: tuple[int, ...]) -> np.ndarray:
        if len(signs) != len(self.constraint_blocks) or any(sign not in (-1, 1) for sign in signs):
            raise ValueError(f"Expected {len(self.constraint_blocks)} derivative signs")
        return np.vstack(
            [float(sign) * block for sign, block in zip(signs, self.constraint_blocks)]
        )

    def _fit_one(self, data: np.ndarray, signs: tuple[int, ...]) -> SpectrumFitResult:
        data_white = data / self.sigma
        unconstrained = np.linalg.lstsq(self.design_scaled, data_white, rcond=self.rcond)[0]
        constraint_matrix = self._constraint_matrix(signs)
        q_unconstrained = self.metric_root @ unconstrained
        transformed_constraints = np.linalg.solve(
            self.metric_root.T, constraint_matrix.T
        ).T
        constraint_norm = np.linalg.norm(transformed_constraints, axis=1)
        transformed_constraints /= constraint_norm[:, None]
        q = q_unconstrained.copy()
        active: list[int] = []
        feasibility_tolerance = 1e-12 * max(float(np.linalg.norm(q_unconstrained)), 1.0)
        dual_tolerance = 1e-10
        rowspace = np.empty((0, self.design.shape[1]), dtype=float)

        def project(active_indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
            if not active_indices:
                return q_unconstrained.copy(), np.empty((0, self.design.shape[1]))
            active_matrix = transformed_constraints[active_indices]
            _, singular_values, vt = np.linalg.svd(active_matrix, full_matrices=False)
            keep = singular_values > self.rcond * singular_values[0]
            active_rowspace = vt[keep]
            projected = q_unconstrained - active_rowspace.T @ (
                active_rowspace @ q_unconstrained
            )
            return projected, active_rowspace

        for _ in range(4 * transformed_constraints.shape[0]):
            values = transformed_constraints @ q
            most_violated = int(np.argmin(values))
            if values[most_violated] < -feasibility_tolerance:
                if most_violated in active:
                    raise RuntimeError(
                        f"Active-set MSF projection stalled for signs={signs}"
                    )
                active.append(most_violated)
                q, rowspace = project(active)
                continue

            if active:
                active_matrix = transformed_constraints[active]
                multipliers = np.linalg.lstsq(
                    active_matrix.T, q - q_unconstrained, rcond=self.rcond
                )[0]
                multiplier_scale = max(float(np.max(np.abs(multipliers))), 1.0)
                if np.min(multipliers) < -dual_tolerance * multiplier_scale:
                    del active[int(np.argmin(multipliers))]
                    q, rowspace = project(active)
                    continue
            break
        else:
            raise RuntimeError(f"Active-set MSF projection did not converge for signs={signs}")

        final_values = transformed_constraints @ q
        violation = float(max(0.0, -np.min(final_values)))
        if violation > 10.0 * feasibility_tolerance or not np.all(np.isfinite(q)):
            raise RuntimeError(
                f"Active-set MSF projection failed for signs={signs}; violation={violation:g}"
            )
        parameters_scaled = np.linalg.solve(self.metric_root, q)
        parameters = parameters_scaled / self.column_scales
        model = self.design @ parameters
        residual = data - model
        chi2 = float(np.sum(np.square(residual / self.sigma)))
        nominal_rank = int(self.design.shape[1])
        ndof = int(data.size - nominal_rank)

        tangent_projection = np.eye(self.design.shape[1]) - rowspace.T @ rowspace
        metric_inverse = np.linalg.solve(
            self.metric_root, np.eye(self.design.shape[1])
        )
        covariance_scaled = (
            metric_inverse @ tangent_projection @ metric_inverse.T
        )
        covariance = covariance_scaled / np.outer(self.column_scales, self.column_scales)

        if self.signal is None:
            amplitude = float("nan")
            sigma_amplitude = float("nan")
            foreground_parameters = parameters
            foreground_model = model
            correlation = float("nan")
        else:
            amplitude = float(parameters[0])
            sigma_amplitude = float(np.sqrt(max(covariance[0, 0], 0.0)))
            foreground_parameters = parameters[1:]
            foreground_model = self.foreground_basis @ foreground_parameters
            diagonal = np.sqrt(np.maximum(np.diag(covariance), 0.0))
            valid = diagonal[1:] > 0
            correlations = np.zeros(self.order, dtype=float)
            if diagonal[0] > 0:
                correlations[valid] = covariance[0, 1:][valid] / (diagonal[0] * diagonal[1:][valid])
            correlation = float(np.max(np.abs(correlations)))

        return SpectrumFitResult(
            amplitude=amplitude,
            sigma_amplitude=sigma_amplitude,
            foreground_coefficients=foreground_parameters.copy(),
            model_k=model,
            foreground_model_k=foreground_model,
            residual_k=residual,
            chi2=chi2,
            chi2_reduced=chi2 / ndof if ndof > 0 else float("nan"),
            residual_rms_k=float(np.sqrt(np.mean(np.square(residual)))),
            rank=nominal_rank,
            ndof=ndof,
            condition_number=self.condition_number,
            signal_foreground_correlation=correlation,
            derivative_signs=tuple(int(value) for value in signs),
            maximum_constraint_violation=violation,
            optimiser_success=True,
            active_constraint_count=len(active),
        )

    def fit(
        self,
        data_k: np.ndarray,
        derivative_signs: tuple[int, ...] | None = None,
    ) -> SpectrumFitResult:
        data = np.asarray(data_k, dtype=float)
        if data.shape != self.frequencies.shape or np.any(~np.isfinite(data)):
            raise ValueError("Data must be a finite spectrum on the fitter frequency grid")
        sign_grid = self.all_signs if derivative_signs is None else (tuple(derivative_signs),)
        fits = []
        failures = []
        for signs in sign_grid:
            try:
                fits.append(self._fit_one(data, signs))
            except RuntimeError as error:
                if derivative_signs is not None:
                    raise
                failures.append(str(error))
        if not fits:
            raise RuntimeError(
                "All maximally-smooth derivative-sign candidates failed: " + "; ".join(failures)
            )
        return min(fits, key=lambda fit: fit.chi2)


def verify_maximally_smooth(
    frequencies_mhz: np.ndarray,
    coefficients: np.ndarray,
    spectral_index: float = -2.5,
    pivot_mhz: float = 75.0,
    grid_size: int = 4001,
) -> dict[str, object]:
    """Independently check derivative signs on a much denser grid."""

    coefficients = np.asarray(coefficients, dtype=float)
    grid = np.linspace(float(np.min(frequencies_mhz)), float(np.max(frequencies_mhz)), grid_size)
    signs = []
    minimum_absolute = []
    zero_crossings = []
    for derivative_order in range(2, coefficients.size):
        derivative = power_law_derivative_basis(
            grid,
            coefficients.size,
            derivative_order,
            pivot_mhz,
            spectral_index,
        ) @ coefficients
        tolerance = 1e-10 * max(float(np.max(np.abs(derivative))), 1.0)
        positive = np.all(derivative >= -tolerance)
        negative = np.all(derivative <= tolerance)
        zero_crossings.append(not (positive or negative))
        signs.append(1 if positive else -1 if negative else 0)
        minimum_absolute.append(float(np.min(np.abs(derivative))))
    return {
        "derivative_signs": tuple(signs),
        "zero_crossings": tuple(zero_crossings),
        "all_constraints_satisfied": not any(zero_crossings),
        "minimum_absolute_derivative": tuple(minimum_absolute),
        "grid_size": int(grid_size),
    }

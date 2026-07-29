from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from literature_estimators_v5 import (  # noqa: E402
    MaximallySmoothFitter,
    fit_power_law_gls,
    fit_template_gls,
    power_law_series_basis,
    verify_maximally_smooth,
)


def synthetic_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frequency = np.arange(50.0, 101.0)
    sigma = np.full(frequency.size, 0.01)
    signal = -0.02 * np.exp(-0.5 * np.square((frequency - 78.0) / 7.0))
    foreground_basis = power_law_series_basis(frequency, 5)
    coefficients = np.asarray([2200.0, 25.0, 2.0, 0.2, 0.02])
    foreground = foreground_basis @ coefficients
    return frequency, sigma, signal, foreground


def test_rescaled_power_law_basis_spans_published_basis() -> None:
    frequency = np.arange(50.0, 101.0)
    rescaled = power_law_series_basis(frequency, 7, pivot_mhz=75.0)
    published = np.column_stack([frequency ** (n - 2.5) for n in range(7)])
    ratios = rescaled / published
    assert np.allclose(ratios, ratios[0][None, :], rtol=1e-12, atol=0.0)


def test_linear_power_law_gls_closes_exact_injection() -> None:
    frequency, sigma, signal, foreground = synthetic_problem()
    result = fit_power_law_gls(
        foreground + 1.25 * signal,
        sigma,
        frequency,
        signal,
        foreground_order=5,
    )
    assert np.isclose(result.amplitude, 1.25, atol=1e-8)
    assert result.chi2 < 1e-12
    assert result.sigma_amplitude > 0
    assert result.ndof == frequency.size - 6


def test_template_gls_closes_exact_injection() -> None:
    frequency, sigma, signal, foreground = synthetic_problem()
    result = fit_template_gls(foreground + 0.7 * signal, sigma, signal, foreground)
    assert np.isclose(result.amplitude, 0.7, atol=1e-10)
    assert np.isclose(result.foreground_coefficients[0], 1.0, atol=1e-12)
    assert result.chi2 < 1e-14


def test_maximally_smooth_fit_closes_and_satisfies_dense_constraints() -> None:
    frequency, sigma, signal, foreground = synthetic_problem()
    fitter = MaximallySmoothFitter(
        frequency,
        sigma,
        foreground_order=5,
        signal_template_k=signal,
        constraint_grid_size=121,
    )
    result = fitter.fit(foreground + 1.1 * signal)
    repeated = fitter.fit(foreground + 1.1 * signal)
    audit = verify_maximally_smooth(frequency, result.foreground_coefficients, grid_size=4001)
    assert np.isclose(result.amplitude, 1.1, atol=1e-7)
    assert repeated.amplitude == result.amplitude
    assert repeated.chi2 == result.chi2
    assert result.chi2 < 1e-10
    assert result.maximum_constraint_violation < 1e-7
    assert audit["all_constraints_satisfied"]


def test_real_ols_noise_covariance_formula() -> None:
    rng = np.random.default_rng(7)
    kernel = rng.normal(size=200) + 1j * rng.normal(size=200)
    den_complex = np.sum(np.square(np.abs(kernel)))
    den_real = np.sum(np.square(kernel.real))
    predicted_correlation = np.sqrt(den_real / den_complex)
    draws = 200_000
    real_noise = rng.normal(size=(draws, kernel.size))
    imaginary_noise = rng.normal(size=(draws, kernel.size))
    matched = (real_noise @ kernel.real + imaginary_noise @ kernel.imag) / den_complex
    ols = (real_noise @ kernel.real) / den_real
    measured = np.corrcoef(matched, ols)[0, 1]
    assert np.isclose(measured, predicted_correlation, rtol=0.01)

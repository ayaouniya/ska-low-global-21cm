from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "code" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from matched_gls_v2 import MatchedGLSProjector  # noqa: E402
from monopole_temperature_v2 import add_uniform_signal, reduce_visibility_slice  # noqa: E402
from robustness_gls_v4 import GroupedForegroundGLS  # noqa: E402
from run_crosstalk_proxy_sweep_v4 import compressed_crosstalk_shape  # noqa: E402
from run_foreground_mismatch_sweep_v4 import mismatch_multiplier  # noqa: E402


def synthetic_visibility_problem():
    rng = np.random.default_rng(3)
    nf, nbl, npol = 5, 17, 4
    kernel = rng.normal(size=(nf, nbl, npol)) + 1j * rng.normal(size=(nf, nbl, npol))
    kernel[:, 0, :] = 0.0
    masks = np.ones((nf, nbl), dtype=bool)
    sigma = np.linspace(2.0, 4.0, nf)[:, None] * np.ones((1, npol))
    return kernel, masks, sigma


def test_one_kelvin_transfer_and_pol_separation():
    kernel, masks, sigma = synthetic_visibility_problem()
    vis = add_uniform_signal(np.zeros_like(kernel), kernel, np.ones(kernel.shape[0]), (0, 3))
    result = reduce_visibility_slice(vis, kernel, masks, sigma, (0, 3))
    np.testing.assert_allclose(result.temperature_k, 1.0, rtol=0.0, atol=2e-15)
    np.testing.assert_allclose(result.imaginary_temperature_k, 0.0, rtol=0.0, atol=2e-15)
    assert result.temperature_k.shape == (kernel.shape[0], 2)
    assert np.all(result.valid_mask)


def test_reduction_linearity_without_small_kernel_cut():
    kernel, masks, sigma = synthetic_visibility_problem()
    rng = np.random.default_rng(5)
    base = rng.normal(size=kernel.shape) + 1j * rng.normal(size=kernel.shape)
    signal = np.linspace(-0.02, -0.001, kernel.shape[0])
    reduced_base = reduce_visibility_slice(base, kernel, masks, sigma, (0, 3))
    reduced_sum = reduce_visibility_slice(
        add_uniform_signal(base, kernel, signal, (0, 3)), kernel, masks, sigma, (0, 3)
    )
    np.testing.assert_allclose(
        reduced_sum.temperature_k - reduced_base.temperature_k,
        np.broadcast_to(signal[:, None], reduced_base.temperature_k.shape),
        rtol=0.0,
        atol=3e-15,
    )
    assert np.all(reduced_base.n_terms == kernel.shape[1])


def test_analytic_temperature_noise_matches_monte_carlo():
    kernel, masks, sigma = synthetic_visibility_problem()
    rng = np.random.default_rng(7)
    jf, p = 2, 0
    draws = 12000
    noise = sigma[jf, p] * (
        rng.standard_normal((draws, kernel.shape[1]))
        + 1j * rng.standard_normal((draws, kernel.shape[1]))
    )
    k = kernel[jf, :, p]
    denominator = np.sum(np.abs(k) ** 2) / sigma[jf, p] ** 2
    estimates = np.real(noise @ np.conjugate(k) / sigma[jf, p] ** 2) / denominator
    predicted = 1.0 / np.sqrt(denominator)
    assert abs(np.mean(estimates) / predicted) < 0.03
    assert abs(np.std(estimates, ddof=1) / predicted - 1.0) < 0.025


def test_matched_gls_exact_recovery():
    rng = np.random.default_rng(11)
    nt, nf, npol = 7, 9, 2
    freqs = np.linspace(50.0, 58.0, nf)
    foreground = 1000.0 + 20.0 * rng.normal(size=(nt, nf, npol))
    signal = -0.02 * np.exp(-0.5 * ((freqs - 54.0) / 2.0) ** 2)
    sigma = 0.04 + 0.01 * rng.random((nt, nf, npol))
    valid = np.ones_like(foreground, dtype=bool)
    projector = MatchedGLSProjector(foreground, signal, sigma, valid, freqs, model_order="M0")
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)

    recovered = projector.fit(1.7 * signal_cube + 0.93 * foreground)
    np.testing.assert_allclose(recovered.theta, [1.7, 0.93], rtol=0.0, atol=2e-11)
    assert recovered.rank == 2
    assert recovered.chi2 < 1e-16


def test_matched_gls_reported_sigma_matches_noise_scatter():
    rng = np.random.default_rng(13)
    nt, nf, npol = 6, 8, 2
    freqs = np.linspace(50.0, 57.0, nf)
    foreground = 800.0 + 30.0 * rng.normal(size=(nt, nf, npol))
    signal = -0.015 * np.exp(-0.5 * ((freqs - 54.0) / 1.8) ** 2)
    sigma = np.full_like(foreground, 0.05)
    valid = np.ones_like(foreground, dtype=bool)
    projector = MatchedGLSProjector(foreground, signal, sigma, valid, freqs, model_order="M0")
    signal_cube = np.broadcast_to(signal[None, :, None], foreground.shape)
    amplitudes = []
    for _ in range(3000):
        data = foreground + signal_cube + rng.normal(size=foreground.shape) * sigma
        amplitudes.append(projector.fit(data).amplitude)
    empirical = np.std(amplitudes, ddof=1)
    formal = projector.fit(foreground + signal_cube).sigma_amplitude
    assert abs(empirical / formal - 1.0) < 0.04


def test_grouped_global_gls_matches_dense_svd():
    rng = np.random.default_rng(17)
    nt, nf, npol = 8, 11, 2
    frequencies = np.linspace(50.0, 70.0, nf)
    foreground = 900.0 + 35.0 * rng.normal(size=(nt, nf, npol))
    signal = -0.12 * np.exp(-0.5 * ((frequencies - 61.0) / 5.0) ** 2)
    sigma = 0.03 + 0.01 * rng.random(foreground.shape)
    valid = np.ones_like(foreground, dtype=bool)
    data = 0.91 * foreground + 1.23 * signal[None, :, None] + rng.normal(size=foreground.shape) * sigma
    for model_order in ("M0", "M1", "M2", "M3"):
        dense = MatchedGLSProjector(
            foreground, signal, sigma, valid, frequencies, model_order=model_order
        )
        grouped = GroupedForegroundGLS(
            foreground,
            signal,
            sigma,
            valid,
            frequencies,
            model_order=model_order,
            coefficient_granularity="G",
        )
        dense_result = dense.fit(data)
        grouped_result = grouped.fit(data)
        np.testing.assert_allclose(grouped_result.amplitude, dense_result.amplitude, atol=2e-9, rtol=0.0)
        np.testing.assert_allclose(
            grouped_result.sigma_amplitude, dense_result.sigma_amplitude, atol=2e-14, rtol=0.0
        )
        np.testing.assert_allclose(grouped_result.chi2, dense_result.chi2, atol=2e-8, rtol=0.0)


def test_grouped_gls_granularities_recover_exact_model():
    rng = np.random.default_rng(19)
    nt, nf, npol = 12, 9, 2
    frequencies = np.linspace(55.0, 75.0, nf)
    foreground = 700.0 + 20.0 * rng.normal(size=(nt, nf, npol))
    signal = -0.08 * np.exp(-0.5 * ((frequencies - 65.0) / 4.0) ** 2)
    sigma = np.full_like(foreground, 0.05)
    valid = np.ones_like(foreground, dtype=bool)
    data = foreground + 1.4 * signal[None, :, None]
    for granularity in ("G", "P", "L4", "L8", "T", "L4-P", "L8-P", "T-P"):
        projector = GroupedForegroundGLS(
            foreground,
            signal,
            sigma,
            valid,
            frequencies,
            model_order="M1",
            coefficient_granularity=granularity,
        )
        result = projector.fit(data)
        np.testing.assert_allclose(result.amplitude, 1.4, atol=2e-9, rtol=0.0)
        assert result.chi2 < 1e-15


def test_grouped_gls_accepts_time_polarisation_dependent_signal_response():
    rng = np.random.default_rng(23)
    nt, nf, npol = 7, 10, 2
    frequencies = np.linspace(50.0, 75.0, nf)
    foreground = 600.0 + 30.0 * rng.normal(size=(nt, nf, npol))
    spectrum = -0.1 * np.exp(-0.5 * ((frequencies - 64.0) / 4.5) ** 2)
    transfer = 1.0 + 0.02 * rng.normal(size=foreground.shape)
    signal_cube = transfer * spectrum[None, :, None]
    sigma = np.full_like(foreground, 0.04)
    valid = np.ones_like(foreground, dtype=bool)
    projector = GroupedForegroundGLS(
        foreground,
        signal_cube,
        sigma,
        valid,
        frequencies,
        model_order="M0",
        coefficient_granularity="G",
    )
    result = projector.fit(0.87 * foreground + 1.31 * signal_cube)
    np.testing.assert_allclose(result.amplitude, 1.31, atol=2e-10, rtol=0.0)
    assert result.chi2 < 1e-15


def test_crosstalk_proxy_uses_the_monopole_projection_normalisation():
    kernel, masks, _ = synthetic_visibility_problem()
    frequencies = np.linspace(50.0, 54.0, kernel.shape[0])
    baseline_length = np.linspace(1.0, 6.0, kernel.shape[1])
    shape, visibility_rms = compressed_crosstalk_shape(
        kernel,
        masks,
        baseline_length,
        frequencies,
        ntime=4,
        baseline_pattern="K-ALIGNED",
        spectral_family="CONST",
        time_family="STABLE",
    )
    expected = np.column_stack(
        [
            np.sum(np.abs(kernel[:, :, pol]), axis=1)
            / np.sum(np.abs(kernel[:, :, pol]) ** 2, axis=1)
            for pol in (0, 3)
        ]
    )
    np.testing.assert_allclose(
        shape, np.broadcast_to(expected[None, :, :], shape.shape), rtol=0.0, atol=2e-15
    )
    expected_visibility_rms = np.sqrt(
        np.count_nonzero(np.abs(kernel[:, :, (0, 3)]) > 0) / kernel[:, :, (0, 3)].size
    )
    np.testing.assert_allclose(
        visibility_rms, expected_visibility_rms, rtol=0.0, atol=2e-15
    )


def test_controlled_foreground_mismatch_conventions():
    shape = (6, 5, 2)
    frequencies = np.linspace(50.0, 90.0, shape[1])
    amplitude = 0.03
    tilt = mismatch_multiplier(shape, frequencies, "UNIFORM-TILT", amplitude)
    expected = (frequencies / 75.0) ** amplitude
    np.testing.assert_allclose(
        tilt, np.broadcast_to(expected[None, :, None], shape), rtol=0.0, atol=2e-15
    )

    pol_tilt = mismatch_multiplier(shape, frequencies, "POL-TILT", amplitude)
    np.testing.assert_allclose(pol_tilt[:, :, 0] * pol_tilt[:, :, 1], 1.0, atol=2e-15)


#!/usr/bin/env python3
"""Fit GSM2016 truth with foreground templates displaced toward GSM2008.

The instrument response, signal template, and thermal covariance remain
matched. Only the assumed foreground sky response changes. The interpolation
is in the analysis template, not in the simulated truth:

    F_fit(alpha) = (1 - alpha) F_2016 + alpha g_75 F_2008.

Here g_75 matches the full-sky mean brightness of the two input maps at
75 MHz. The endpoint alpha=1 is therefore a direct GSM2008-template fit; the
normalisation has no effect on that endpoint because a free foreground
amplitude is fitted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from matched_gls_v2 import MatchedGLSProjector
from program_paths import COMPONENTS_NPZ, WORK_ROOT
from run_foreground_mismatch_sweep_v4 import load_standard_template
from run_matched_validation_v3 import load_npz, validate_components


DEFAULT_TRUTH = COMPONENTS_NPZ
DEFAULT_ALTERNATIVE = WORK_ROOT / "alternative_sky" / "reduced_components_rho1p00.npz"
DEFAULT_GSM2016_MAP_MANIFEST = (
    WORK_ROOT / "sky" / "gsm2016_equatorial_nside256" / "manifest_gsm2016_maps.json"
)
DEFAULT_GSM2008_MAP_MANIFEST = (
    WORK_ROOT / "sky" / "gsm2008_equatorial_nside256" / "manifest_gsm2008_maps.json"
)
DEFAULT_OUT_ROOT = WORK_ROOT / "alternative_sky_mismatch"
DEFAULT_ALPHA = (
    0.0,
    1e-7,
    3e-7,
    1e-6,
    3e-6,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
    3e-1,
    1.0,
)
CONFIGURATIONS = {
    "template_amplitude": "M0",
    "linear_log_correction": "M1",
    "linear_quadratic_log_corrections": "M2",
}


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256(path),
    }


def parse_alpha(value: str) -> np.ndarray:
    if not value.strip():
        return np.asarray(DEFAULT_ALPHA, dtype=float)
    alpha = np.asarray([float(part) for part in value.split(",")], dtype=float)
    if np.any(~np.isfinite(alpha)) or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("alpha values must be finite and lie in [0, 1]")
    return np.unique(np.concatenate(([0.0, 1.0], alpha)))


def map_mean_at_75(path: Path) -> tuple[float, dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    matches = [record for record in manifest["maps"] if int(record["freq_mhz"]) == 75]
    if len(matches) != 1:
        raise ValueError(f"Expected one 75-MHz map in {path}, found {len(matches)}")
    value = float(matches[0]["mean_k"])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid 75-MHz map mean in {path}: {value}")
    return value, manifest


def validate_pair(truth: dict[str, np.ndarray], alternative: dict[str, np.ndarray]) -> None:
    validate_components(truth)
    validate_components(alternative)
    for key in ("selected_freqs_mhz", "time_index", "pol_indices", "pol_labels"):
        if key not in truth or key not in alternative or not np.array_equal(truth[key], alternative[key]):
            raise ValueError(f"Truth and alternative products differ in {key}")
    for key in ("T_bg_K", "sigma_T_K", "valid_mask"):
        if truth[key].shape != alternative[key].shape:
            raise ValueError(f"Truth and alternative products differ in shape for {key}")
    if not np.array_equal(truth["valid_mask"], alternative["valid_mask"]):
        raise ValueError("Truth and alternative valid masks differ")


def build_fit(
    truth_foreground: np.ndarray,
    alternative_foreground_scaled: np.ndarray,
    signal: np.ndarray,
    sigma: np.ndarray,
    valid: np.ndarray,
    frequencies: np.ndarray,
    alpha: float,
    internal_order: str,
) -> tuple[MatchedGLSProjector, Any]:
    fit_foreground = (
        (1.0 - float(alpha)) * truth_foreground
        + float(alpha) * alternative_foreground_scaled
    )
    projector = MatchedGLSProjector(
        fit_foreground,
        signal,
        sigma,
        valid,
        frequencies,
        model_order=internal_order,
    )
    signal_cube = np.broadcast_to(signal[None, :, None], truth_foreground.shape)
    result = projector.fit(truth_foreground + signal_cube)
    return projector, result


def find_first_crossing(
    truth_foreground: np.ndarray,
    alternative_foreground_scaled: np.ndarray,
    signal: np.ndarray,
    sigma: np.ndarray,
    valid: np.ndarray,
    frequencies: np.ndarray,
    internal_order: str,
    sampled_alpha: np.ndarray,
    sampled_abs_pull: np.ndarray,
) -> float:
    x = sampled_alpha
    y = sampled_abs_pull - 1.0
    candidates = np.flatnonzero((y[:-1] <= 0) & (y[1:] >= 0))
    if candidates.size == 0:
        return float("nan")
    index = int(candidates[0])
    lo, hi = float(x[index]), float(x[index + 1])

    def objective_alpha(alpha: float) -> float:
        _, result = build_fit(
            truth_foreground,
            alternative_foreground_scaled,
            signal,
            sigma,
            valid,
            frequencies,
            alpha,
            internal_order,
        )
        return abs((result.amplitude - 1.0) / result.sigma_amplitude) - 1.0

    if lo == 0.0:
        return float(brentq(objective_alpha, lo, hi, xtol=1e-14))

    def objective_log(log_alpha: float) -> float:
        return objective_alpha(float(np.exp(log_alpha)))

    return float(np.exp(brentq(objective_log, np.log(lo), np.log(hi), xtol=1e-10)))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path: Path, rows: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=180)
    labels = {
        "template_amplitude": "Template amplitude",
        "linear_log_correction": "+ linear log-frequency term",
        "linear_quadratic_log_corrections": "+ linear and quadratic terms",
    }
    for name in CONFIGURATIONS:
        values = [row for row in rows if row["foreground_configuration"] == name]
        alpha = np.asarray([row["alpha"] for row in values], dtype=float)
        pull = np.abs(np.asarray([row["bias_over_sigma"] for row in values], dtype=float))
        expected_chi2 = np.asarray([row["expected_chi2_red_with_noise"] for row in values], dtype=float)
        positive = alpha > 0
        axes[0].plot(alpha[positive], pull[positive], marker="o", markersize=3.5, label=labels[name])
        axes[1].plot(
            alpha[positive], expected_chi2[positive], marker="o", markersize=3.5, label=labels[name]
        )

    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"GSM2008 template fraction, $\alpha$")
    axes[0].set_ylabel(r"$|\widehat A_{21}-1|/\sigma_A$")
    axes[0].set_title("Signal-amplitude bias")
    axes[0].grid(alpha=0.2)

    axes[1].axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"GSM2008 template fraction, $\alpha$")
    axes[1].set_ylabel(r"Expected $\chi^2_{\rm red}$ with thermal noise")
    axes[1].set_title("Goodness of fit")
    axes[1].grid(alpha=0.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth-components", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--alternative-components", type=Path, default=DEFAULT_ALTERNATIVE)
    parser.add_argument("--gsm2016-map-manifest", type=Path, default=DEFAULT_GSM2016_MAP_MANIFEST)
    parser.add_argument("--gsm2008-map-manifest", type=Path, default=DEFAULT_GSM2008_MAP_MANIFEST)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--alpha", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "alternative_sky_mismatch_runs.csv"
    thresholds_path = args.out_root / "alternative_sky_mismatch_thresholds.csv"
    figure_path = args.out_root / "alternative_sky_mismatch.png"
    manifest_path = args.out_root / "alternative_sky_mismatch_manifest.json"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")

    truth = load_npz(args.truth_components)
    alternative = load_npz(args.alternative_components)
    validate_pair(truth, alternative)
    frequencies = np.asarray(truth["selected_freqs_mhz"], dtype=float)
    truth_foreground = np.asarray(truth["T_bg_K"], dtype=float)
    alternative_foreground = np.asarray(alternative["T_bg_K"], dtype=float)
    sigma = np.asarray(truth["sigma_T_K"], dtype=float)
    valid = np.asarray(truth["valid_mask"], dtype=bool)
    signal = load_standard_template(frequencies)

    mean_2016, manifest_2016 = map_mean_at_75(args.gsm2016_map_manifest)
    mean_2008, manifest_2008 = map_mean_at_75(args.gsm2008_map_manifest)
    scale_2008 = mean_2016 / mean_2008
    alternative_scaled = scale_2008 * alternative_foreground
    alpha_values = parse_alpha(args.alpha)

    rows: list[dict[str, Any]] = []
    thresholds: list[dict[str, Any]] = []
    for configuration, internal_order in CONFIGURATIONS.items():
        configuration_rows = []
        for alpha in alpha_values:
            projector, result = build_fit(
                truth_foreground,
                alternative_scaled,
                signal,
                sigma,
                valid,
                frequencies,
                float(alpha),
                internal_order,
            )
            row = {
                "alpha": float(alpha),
                "foreground_configuration": configuration,
                "A_inj": 1.0,
                "A_hat": result.amplitude,
                "sigma_A": result.sigma_amplitude,
                "bias": result.amplitude - 1.0,
                "bias_over_sigma": (result.amplitude - 1.0) / result.sigma_amplitude,
                "deterministic_chi2": result.chi2,
                "deterministic_chi2_red": result.chi2_reduced,
                "expected_chi2_red_with_noise": 1.0 + result.chi2_reduced,
                "residual_rms_K": result.residual_rms_k,
                "rank": result.rank,
                "ndof": result.ndof,
                "condition_number_scaled": result.condition_number_scaled,
                "signal_foreground_correlation": float(projector.correlation[0, 1]),
            }
            rows.append(row)
            configuration_rows.append(row)
        threshold = find_first_crossing(
            truth_foreground,
            alternative_scaled,
            signal,
            sigma,
            valid,
            frequencies,
            internal_order,
            np.asarray([row["alpha"] for row in configuration_rows], dtype=float),
            np.abs(np.asarray([row["bias_over_sigma"] for row in configuration_rows], dtype=float)),
        )
        thresholds.append(
            {
                "foreground_configuration": configuration,
                "alpha_at_abs_bias_over_sigma_1": threshold,
                "full_gsm2008_A_hat": configuration_rows[-1]["A_hat"],
                "full_gsm2008_sigma_A": configuration_rows[-1]["sigma_A"],
                "full_gsm2008_bias_over_sigma": configuration_rows[-1]["bias_over_sigma"],
                "full_gsm2008_expected_chi2_red_with_noise": configuration_rows[-1][
                    "expected_chi2_red_with_noise"
                ],
            }
        )
        print(f"[FIT] {configuration} threshold={threshold:.6g}", flush=True)

    write_csv(runs_path, rows)
    write_csv(thresholds_path, thresholds)
    plot_results(figure_path, rows)
    manifest = {
        "schema": "alternative_sky_template_mismatch_v6",
        "created_utc": utc_iso(),
        "definition": (
            "GSM2016 reduced foreground is fixed as truth. The analysis foreground template "
            "is (1-alpha) F_GSM2016 + alpha g75 F_GSM2008. Beam, signal, and covariance are matched."
        ),
        "scope": (
            "Controlled alternative sky-template mismatch, not a statistically independent sky survey "
            "and not a joint sky-plus-beam uncertainty inference."
        ),
        "normalisation": {
            "gsm2016_full_sky_mean_75mhz_k": mean_2016,
            "gsm2008_full_sky_mean_75mhz_k": mean_2008,
            "gsm2008_scale_to_gsm2016_at_75mhz": scale_2008,
        },
        "alpha": alpha_values.tolist(),
        "foreground_configurations": list(CONFIGURATIONS),
        "inputs": {
            "truth_components": file_record(args.truth_components),
            "alternative_components": file_record(args.alternative_components),
            "gsm2016_map_manifest": file_record(args.gsm2016_map_manifest),
            "gsm2008_map_manifest": file_record(args.gsm2008_map_manifest),
        },
        "map_models": {
            "gsm2016": manifest_2016.get("model"),
            "gsm2008": manifest_2008.get("model"),
        },
        "outputs": {
            "runs_csv": str(runs_path.resolve()),
            "thresholds_csv": str(thresholds_path.resolve()),
            "figure_png": str(figure_path.resolve()),
            "figure_pdf": str(figure_path.with_suffix(".pdf").resolve()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

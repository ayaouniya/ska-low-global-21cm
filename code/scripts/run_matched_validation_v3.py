#!/usr/bin/env python3
"""Run matched extraction for the four-template EoR validation suite."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from matched_gls_v2 import MODEL_ORDERS, FitResult, MatchedGLSProjector
from program_paths import COMPONENTS_NPZ, TEMPLATE_DIR, WORK_ROOT


DEFAULT_COMPONENTS = COMPONENTS_NPZ
DEFAULT_TEMPLATE_DIR = TEMPLATE_DIR
DEFAULT_OUT_ROOT = WORK_ROOT / "matched"

RUN_COLUMNS = [
    "template_name",
    "model_family",
    "run_type",
    "seed",
    "A_inj",
    "A_hat",
    "sigma_A",
    "bias",
    "bias_over_sigma",
    "chi2",
    "chi2_red",
    "rho_max",
    "fg_model",
    "rank",
    "ndof",
    "condition_number_scaled",
    "condition_number_raw",
]

AGGREGATE_COLUMNS = [
    "template_name",
    "model_family",
    "run_type",
    "n",
    "A_inj",
    "mean_A_hat",
    "std_A_hat",
    "mean_sigma_A",
    "mean_bias",
    "mean_pull",
    "std_pull",
    "coverage_68",
    "coverage_95",
    "mean_chi2_red",
    "rho_max",
    "fg_model",
    "condition_number_scaled",
    "condition_number_raw",
    "signal_fg_correlation",
]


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


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def load_template_suite(
    template_dir: Path,
    target_freq_mhz: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = template_dir / "template_suite_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records_by_name = {str(record["name"]): record for record in manifest["templates"]}
    templates: list[dict[str, Any]] = []
    for name in manifest["template_order"]:
        record = records_by_name[str(name)]
        path = Path(record["npz"])
        if not path.is_absolute():
            path = template_dir / path
        elif not path.exists():
            path = template_dir / path.name
        data = load_npz(path)
        freq = np.asarray(data["freq_mhz"], dtype=float)
        signal = np.asarray(data["signal_K"], dtype=float)
        if target_freq_mhz.min() < freq.min() or target_freq_mhz.max() > freq.max():
            raise ValueError(f"Template {name} does not span the analysis band")
        signal_target = np.interp(target_freq_mhz, freq, signal)
        templates.append(
            {
                "name": str(name),
                "label": str(record["label"]),
                "model_family": str(record["model_family"]),
                "record": record,
                "path": path,
                "signal_K": signal_target,
            }
        )
    return manifest, templates


def validate_components(components: dict[str, np.ndarray]) -> None:
    required = [
        "selected_freqs_mhz",
        "T_bg_K",
        "sigma_T_K",
        "valid_mask",
        "rho_max",
        "pol_indices",
        "visibility_unit",
        "kernel_unit",
        "temperature_unit",
    ]
    missing = [key for key in required if key not in components]
    if missing:
        raise KeyError(f"Reduced components are missing {missing}")
    shape = components["T_bg_K"].shape
    if len(shape) != 3:
        raise ValueError(f"T_bg_K must be three-dimensional, got {shape}")
    if components["sigma_T_K"].shape != shape or components["valid_mask"].shape != shape:
        raise ValueError("T_bg_K, sigma_T_K, and valid_mask shapes differ")
    if not np.all(np.isfinite(components["T_bg_K"])):
        raise ValueError("T_bg_K contains non-finite values")
    if not np.all(np.isfinite(components["sigma_T_K"])) or np.any(components["sigma_T_K"] <= 0):
        raise ValueError("sigma_T_K must be finite and positive")
    units = {
        "visibility": str(components["visibility_unit"].item()),
        "kernel": str(components["kernel_unit"].item()),
        "temperature": str(components["temperature_unit"].item()),
    }
    expected = {"visibility": "Jy", "kernel": "Jy/K", "temperature": "K"}
    if units != expected:
        raise ValueError(f"Unexpected unit contract: {units}")


def exact_row(
    template: dict[str, Any],
    result: FitResult,
    run_type: str,
    injected: float,
    rho_max: float,
    fg_model: str,
) -> dict[str, object]:
    bias = result.amplitude - injected
    return {
        "template_name": template["name"],
        "model_family": template["model_family"],
        "run_type": run_type,
        "seed": 0,
        "A_inj": injected,
        "A_hat": result.amplitude,
        "sigma_A": result.sigma_amplitude,
        "bias": bias,
        "bias_over_sigma": bias / result.sigma_amplitude,
        "chi2": result.chi2,
        "chi2_red": result.chi2_reduced,
        "rho_max": rho_max,
        "fg_model": fg_model,
        "rank": result.rank,
        "ndof": result.ndof,
        "condition_number_scaled": result.condition_number_scaled,
        "condition_number_raw": result.condition_number_raw,
    }


def mc_rows(
    template: dict[str, Any],
    projector: MatchedGLSProjector,
    seeds: np.ndarray,
    amplitudes: np.ndarray,
    chi2_red: np.ndarray,
    run_type: str,
    injected: float,
    rho_max: float,
    fg_model: str,
) -> list[dict[str, object]]:
    sigma_a = float(np.sqrt(projector.covariance[0, 0]))
    return [
        {
            "template_name": template["name"],
            "model_family": template["model_family"],
            "run_type": run_type,
            "seed": int(seed),
            "A_inj": injected,
            "A_hat": float(amplitude),
            "sigma_A": sigma_a,
            "bias": float(amplitude - injected),
            "bias_over_sigma": float((amplitude - injected) / sigma_a),
            "chi2": float(reduced_chi2 * projector.ndof),
            "chi2_red": float(reduced_chi2),
            "rho_max": rho_max,
            "fg_model": fg_model,
            "rank": projector.rank,
            "ndof": projector.ndof,
            "condition_number_scaled": projector.condition_number_scaled,
            "condition_number_raw": projector.condition_number_raw,
        }
        for seed, amplitude, reduced_chi2 in zip(seeds, amplitudes, chi2_red)
    ]


def aggregate_mc(
    template: dict[str, Any],
    projector: MatchedGLSProjector,
    amplitudes: np.ndarray,
    chi2_red: np.ndarray,
    run_type: str,
    injected: float,
    rho_max: float,
    fg_model: str,
) -> dict[str, object]:
    sigma_a = float(np.sqrt(projector.covariance[0, 0]))
    pulls = (amplitudes - injected) / sigma_a
    return {
        "template_name": template["name"],
        "model_family": template["model_family"],
        "run_type": run_type,
        "n": int(amplitudes.size),
        "A_inj": injected,
        "mean_A_hat": float(np.mean(amplitudes)),
        "std_A_hat": float(np.std(amplitudes, ddof=1)),
        "mean_sigma_A": sigma_a,
        "mean_bias": float(np.mean(amplitudes - injected)),
        "mean_pull": float(np.mean(pulls)),
        "std_pull": float(np.std(pulls, ddof=1)),
        "coverage_68": float(np.mean(np.abs(pulls) <= 1.0)),
        "coverage_95": float(np.mean(np.abs(pulls) <= 1.959963984540054)),
        "mean_chi2_red": float(np.mean(chi2_red)),
        "rho_max": rho_max,
        "fg_model": fg_model,
        "condition_number_scaled": projector.condition_number_scaled,
        "condition_number_raw": projector.condition_number_raw,
        "signal_fg_correlation": float(projector.correlation[0, 1]),
    }


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row[column] for column in columns} for row in rows)


def save_representative(
    path: Path,
    template: dict[str, Any],
    result: FitResult,
    data_k: np.ndarray,
    seed: int,
    freqs_mhz: np.ndarray,
) -> None:
    np.savez_compressed(
        path,
        template_name=np.asarray(template["name"]),
        template_label=np.asarray(template["label"]),
        model_family=np.asarray(template["model_family"]),
        signal_K=np.asarray(template["signal_K"], dtype=float),
        selected_freqs_mhz=freqs_mhz,
        seed=np.asarray([seed], dtype=int),
        data_K=data_k,
        theta=result.theta,
        covariance=result.covariance,
        correlation=result.correlation,
        parameter_names=np.asarray(result.parameter_names),
        model_K=result.model_k,
        residual_K=result.residual_k,
        A_hat=np.asarray([result.amplitude]),
        sigma_A=np.asarray([result.sigma_amplitude]),
        chi2=np.asarray([result.chi2]),
        chi2_red=np.asarray([result.chi2_reduced]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components-npz", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--template-dir", type=Path, default=DEFAULT_TEMPLATE_DIR)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--model-order", choices=sorted(MODEL_ORDERS), default="M0")
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--n-seeds", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rcond", type=float, default=1e-12)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result_dir = args.out_root / "05_results"
    representative_dir = result_dir / "representative_fits"
    manifest_dir = args.out_root / "00_manifests"
    for directory in (result_dir, representative_dir, manifest_dir):
        directory.mkdir(parents=True, exist_ok=True)
    runs_path = result_dir / "matched_validation_runs.csv"
    aggregate_path = result_dir / "matched_validation_aggregate.csv"
    mc_path = result_dir / "matched_mc_results.npz"
    report_path = result_dir / "MATCHED_VALIDATION_V3_REPORT.md"
    manifest_path = manifest_dir / "matched_validation_v3.json"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    if args.n_seeds < 2 or args.batch_size < 1:
        raise ValueError("n-seeds must be at least 2 and batch-size must be positive")

    components = load_npz(args.components_npz)
    validate_components(components)
    freqs = np.asarray(components["selected_freqs_mhz"], dtype=float)
    foreground = np.asarray(components["T_bg_K"], dtype=float)
    sigma = np.asarray(components["sigma_T_K"], dtype=float)
    valid = np.asarray(components["valid_mask"], dtype=bool)
    rho_max = float(np.asarray(components["rho_max"]).reshape(-1)[0])
    if not np.array_equal(freqs, np.arange(50.0, 101.0)):
        raise ValueError(f"Expected the formal 50--100 MHz grid, got {freqs}")
    suite_manifest, templates = load_template_suite(args.template_dir, freqs)
    projectors = [
        MatchedGLSProjector(
            foreground,
            template["signal_K"],
            sigma,
            valid,
            freqs,
            model_order=args.model_order,
            rcond=args.rcond,
        )
        for template in templates
    ]
    masks_identical = all(np.array_equal(projectors[0].mask, projector.mask) for projector in projectors[1:])
    if not masks_identical:
        raise RuntimeError("Template projectors do not use the same fitted cells")
    n_rows = int(projectors[0].design.shape[0])
    seeds = np.arange(args.seed_start, args.seed_start + args.n_seeds, dtype=int)
    n_templates = len(templates)
    noise_amplitudes = np.empty((n_templates, args.n_seeds), dtype=float)
    chi2_red = np.empty((n_templates, args.n_seeds), dtype=float)
    first_epsilon: np.ndarray | None = None

    u_slices: list[slice] = []
    start = 0
    u_columns = []
    for projector in projectors:
        kept_u = projector.u[:, projector.keep]
        u_columns.append(kept_u)
        stop = start + kept_u.shape[1]
        u_slices.append(slice(start, stop))
        start = stop
    u_stack = np.column_stack(u_columns)

    for batch_start in range(0, args.n_seeds, args.batch_size):
        batch_stop = min(args.n_seeds, batch_start + args.batch_size)
        batch_seeds = seeds[batch_start:batch_stop]
        epsilon = np.column_stack(
            [np.random.default_rng(int(seed)).standard_normal(n_rows) for seed in batch_seeds]
        )
        if first_epsilon is None:
            first_epsilon = epsilon[:, 0].copy()
        norm2 = np.einsum("ij,ij->j", epsilon, epsilon)
        all_projections = u_stack.T @ epsilon
        for index, projector in enumerate(projectors):
            projection = all_projections[u_slices[index]]
            theta_scaled = projector.vt[projector.keep, :].T @ (
                projection / projector.singular_values_scaled[projector.keep, None]
            )
            theta_noise = theta_scaled / projector.column_scale[:, None]
            noise_amplitudes[index, batch_start:batch_stop] = theta_noise[0]
            residual_chi2 = norm2 - np.einsum("ij,ij->j", projection, projection)
            chi2_red[index, batch_start:batch_stop] = residual_chi2 / projector.ndof
        print(f"Processed noise seeds {batch_start + 1}--{batch_stop}/{args.n_seeds}", flush=True)

    assert first_epsilon is not None
    all_rows: list[dict[str, object]] = []
    aggregate_rows: list[dict[str, object]] = []
    direct_projection_differences: dict[str, float] = {}
    exact_biases: dict[str, dict[str, float]] = {}
    for index, (template, projector) in enumerate(zip(templates, projectors)):
        signal_cube = np.broadcast_to(template["signal_K"][None, :, None], foreground.shape)
        exact_specs = [
            ("eor_only", signal_cube, 1.0),
            ("bg_only", foreground, 0.0),
            ("bg_eor", foreground + signal_cube, 1.0),
        ]
        exact_biases[template["name"]] = {}
        for run_type, data, injected in exact_specs:
            result = projector.fit(data)
            row = exact_row(template, result, run_type, injected, rho_max, args.model_order)
            all_rows.append(row)
            exact_biases[template["name"]][run_type] = float(row["bias"])

        amplitudes_by_run = {
            "noise_only": noise_amplitudes[index],
            "bg_noise": noise_amplitudes[index],
            "bg_eor_noise": 1.0 + noise_amplitudes[index],
        }
        injection_by_run = {"noise_only": 0.0, "bg_noise": 0.0, "bg_eor_noise": 1.0}
        for run_type, amplitudes in amplitudes_by_run.items():
            injected = injection_by_run[run_type]
            all_rows.extend(
                mc_rows(
                    template,
                    projector,
                    seeds,
                    amplitudes,
                    chi2_red[index],
                    run_type,
                    injected,
                    rho_max,
                    args.model_order,
                )
            )
            aggregate_rows.append(
                aggregate_mc(
                    template,
                    projector,
                    amplitudes,
                    chi2_red[index],
                    run_type,
                    injected,
                    rho_max,
                    args.model_order,
                )
            )

        noise_cube = np.zeros_like(foreground)
        noise_cube[projector.mask] = first_epsilon * projector.sigma
        representative_data = foreground + signal_cube + noise_cube
        representative_result = projector.fit(representative_data)
        projected_amplitude = float(1.0 + noise_amplitudes[index, 0])
        direct_projection_differences[template["name"]] = float(
            representative_result.amplitude - projected_amplitude
        )
        save_representative(
            representative_dir / f"{template['name']}_seed{seeds[0]}.npz",
            template,
            representative_result,
            representative_data,
            int(seeds[0]),
            freqs,
        )

    write_csv(runs_path, all_rows, RUN_COLUMNS)
    write_csv(aggregate_path, aggregate_rows, AGGREGATE_COLUMNS)
    np.savez_compressed(
        mc_path,
        template_names=np.asarray([template["name"] for template in templates]),
        template_labels=np.asarray([template["label"] for template in templates]),
        model_families=np.asarray([template["model_family"] for template in templates]),
        seeds=seeds,
        A_hat_noise_only=noise_amplitudes,
        A_hat_bg_noise=noise_amplitudes,
        A_hat_bg_eor_noise=1.0 + noise_amplitudes,
        chi2_red_noise_only=chi2_red,
        chi2_red_bg_noise=chi2_red,
        chi2_red_bg_eor_noise=chi2_red,
        sigma_A=np.asarray([np.sqrt(projector.covariance[0, 0]) for projector in projectors]),
        signal_fg_correlation=np.asarray([projector.correlation[0, 1] for projector in projectors]),
        selected_freqs_mhz=freqs,
    )

    n = args.n_seeds
    mean_tolerance = 4.0 / math.sqrt(n)
    std_tolerance = 4.0 / math.sqrt(2.0 * (n - 1))
    coverage68_tolerance = 4.0 * math.sqrt(0.682689492 * (1.0 - 0.682689492) / n)
    coverage95_tolerance = 4.0 * math.sqrt(0.95 * 0.05 / n)
    checks: dict[str, dict[str, object]] = {}
    checks["exact_recovery"] = {
        "passed": bool(max(abs(value) for by_run in exact_biases.values() for value in by_run.values()) < 1e-8),
        "evidence": exact_biases,
    }
    checks["vectorized_mc_matches_direct_fit"] = {
        "passed": bool(max(abs(value) for value in direct_projection_differences.values()) < 1e-10),
        "evidence": direct_projection_differences,
    }
    for row in aggregate_rows:
        if row["run_type"] not in {"bg_noise", "bg_eor_noise"}:
            continue
        prefix = f"{row['template_name']}:{row['run_type']}"
        passed = (
            abs(float(row["mean_pull"])) < mean_tolerance
            and abs(float(row["std_pull"]) - 1.0) < std_tolerance
            and abs(float(row["coverage_68"]) - 0.682689492) < coverage68_tolerance
            and abs(float(row["coverage_95"]) - 0.95) < coverage95_tolerance
            and abs(float(row["mean_chi2_red"]) - 1.0) < 0.002
        )
        checks[prefix] = {
            "passed": bool(passed),
            "evidence": {
                key: row[key]
                for key in (
                    "mean_A_hat",
                    "std_A_hat",
                    "mean_sigma_A",
                    "mean_pull",
                    "std_pull",
                    "coverage_68",
                    "coverage_95",
                    "mean_chi2_red",
                )
            },
        }
    all_checks_passed = all(bool(check["passed"]) for check in checks.values())
    manifest = {
        "created_utc": utc_iso(),
        "pipeline_version": "formal_matched_extraction_v3_template_suite",
        "script": str(Path(__file__).resolve()),
        "inputs": {
            "components": file_record(args.components_npz),
            "template_manifest": file_record(args.template_dir / "template_suite_manifest.json"),
            "templates": [file_record(template["path"]) for template in templates],
        },
        "configuration": {
            "frequency_mhz": [float(freqs.min()), float(freqs.max())],
            "n_frequency": int(freqs.size),
            "data_shape": list(foreground.shape),
            "pol_indices": np.asarray(components["pol_indices"], dtype=int).tolist(),
            "rho_max": rho_max,
            "foreground_model": args.model_order,
            "n_noise_seeds": n,
            "seed_start": int(seeds[0]),
            "seed_end": int(seeds[-1]),
            "paired_noise_across_templates": True,
            "noise_generation": "independent NumPy PCG64 realization for each integer seed in whitened reduced-temperature space",
            "solver": "column-scaled noise-whitened SVD",
            "science_baselines": "cross-correlations only (inherited from reduced components)",
            "no_noisy_visibilities_written": True,
        },
        "template_suite": suite_manifest,
        "direct_projection_differences": direct_projection_differences,
        "checks": checks,
        "all_checks_passed": all_checks_passed,
        "outputs": {
            "runs_csv": str(runs_path.resolve()),
            "aggregate_csv": str(aggregate_path.resolve()),
            "mc_npz": str(mc_path.resolve()),
            "representative_dir": str(representative_dir.resolve()),
            "report_md": str(report_path.resolve()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    aggregate_map = {
        (str(row["template_name"]), str(row["run_type"])): row for row in aggregate_rows
    }
    report = f"""# Matched extraction validation v3: representative EoR template suite

## Scope

This rerun replaces the previous single Globalemu example, whose absorption minimum was outside the fitted band, with four explicitly documented in-band templates. It is an exact matched-model validation, not a signal-shape mismatch claim.

## Fixed configuration

- Reduced components: `{args.components_npz.resolve()}`
- Frequency: 50--100 MHz, 51 channels
- Time and polarisation: 360 samples, XX and YY kept separate
- Baseline cut: rho_max = {rho_max:g}
- Foreground model: {args.model_order}, one global GSM2016 amplitude
- Thermal covariance: diagonal reduced-temperature covariance inherited from the validated visibility compression
- Monte Carlo: {n} paired noise realizations, seeds {seeds[0]}--{seeds[-1]}
- Solver: column-scaled, noise-whitened SVD
- No noisy `.vis` files were generated

## Template and recovery summary

| Template | Family | trough (MHz) | depth (mK) | mean A_hat | std A_hat | sigma_A | mean pull | std pull | cov. 68% | cov. 95% | mean chi2_red | corr(A,FG) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    records_by_name = {record["name"]: record for record in suite_manifest["templates"]}
    for template in templates:
        row = aggregate_map[(template["name"], "bg_eor_noise")]
        record = records_by_name[template["name"]]
        report += (
            f"| {template['name']} | {template['model_family']} | "
            f"{float(record['trough_frequency_mhz']):.2f} | {float(record['trough_depth_mK']):.2f} | "
            f"{float(row['mean_A_hat']):.7f} | {float(row['std_A_hat']):.7f} | "
            f"{float(row['mean_sigma_A']):.7f} | {float(row['mean_pull']):.4f} | "
            f"{float(row['std_pull']):.4f} | {float(row['coverage_68']):.4f} | "
            f"{float(row['coverage_95']):.4f} | {float(row['mean_chi2_red']):.6f} | "
            f"{float(row['signal_fg_correlation']):.4f} |\n"
        )
    report += f"""

All exact no-noise tests recover A=0 or A=1 with maximum absolute bias below 1e-8. The null and injected ensembles use the same noise realization for each seed; under the exact linear model their amplitude errors and chi-square values therefore differ only by the injected unit amplitude.

Automated checks passed: **{all_checks_passed}**.

## Outputs

- Per-run table: `{runs_path.resolve()}`
- Aggregate table: `{aggregate_path.resolve()}`
- Monte Carlo arrays: `{mc_path.resolve()}`
- Representative fits: `{representative_dir.resolve()}`
- Machine-readable manifest: `{manifest_path.resolve()}`
"""
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "report": str(report_path), "passed": all_checks_passed}, indent=2))
    if not all_checks_passed:
        raise SystemExit("Matched validation v3 failed at least one automated check")


if __name__ == "__main__":
    main()

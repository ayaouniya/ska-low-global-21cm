#!/usr/bin/env python3
"""Fit the formal hard-cut, fixed-physical, and tapered baseline products."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from robustness_gls_v4 import GroupedForegroundGLS
from run_analysis_choice_sweeps_v4 import run_projector_cases
from run_matched_validation_v3 import DEFAULT_TEMPLATE_DIR, load_npz
from program_paths import WORK_ROOT


DEFAULT_COMPONENT_ROOT = WORK_ROOT / "baseline_components"
DEFAULT_OUT_ROOT = WORK_ROOT / "baseline_selection"
EXTRA_COLUMNS = [
    "selection_variant",
    "rho_max",
    "reference_frequency_mhz",
    "median_nonzero_baselines",
    "membership_count_changes_total",
    "median_effective_response_count",
]


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_standard_template(target_frequency_mhz: np.ndarray) -> np.ndarray:
    data = load_npz(DEFAULT_TEMPLATE_DIR / "globalemu_standard.npz")
    return np.interp(target_frequency_mhz, data["freq_mhz"], data["signal_K"])


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_a2_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = (
        "sweep",
        "template_name",
        "model_order",
        "coefficient_granularity",
        "band_min_mhz",
        "band_max_mhz",
        "run_type",
        *EXTRA_COLUMNS,
    )
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        if int(row["seed"]) > 0:
            groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    output = []
    for group_key, values in groups.items():
        amplitudes = np.asarray([float(value["A_hat"]) for value in values])
        injected = float(values[0]["A_inj"])
        sigma_a = float(values[0]["sigma_A"])
        pulls = (amplitudes - injected) / sigma_a
        entry = {key: value for key, value in zip(keys, group_key)}
        entry.update(
            {
                "n": len(values),
                "A_inj": injected,
                "mean_A_hat": float(np.mean(amplitudes)),
                "std_A_hat": float(np.std(amplitudes, ddof=1)),
                "sigma_A": sigma_a,
                "mean_bias": float(np.mean(amplitudes - injected)),
                "mean_pull": float(np.mean(pulls)),
                "std_pull": float(np.std(pulls, ddof=1)),
                "coverage_68": float(np.mean(np.abs(pulls) <= 1.0)),
                "coverage_95": float(np.mean(np.abs(pulls) <= 1.959963984540054)),
                "mean_chi2_red": float(np.mean([float(value["chi2_red"]) for value in values])),
                "information_fraction": float(values[0]["information_fraction"]),
                "signal_fg_multiple_correlation": float(values[0]["signal_fg_multiple_correlation"]),
                "condition_number_proxy": float(values[0]["condition_number_proxy"]),
            }
        )
        output.append(entry)
    return output


def plot_sensitivity(path: Path, aggregates: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=180)
    colours = {"RHO-HARD": "#222222", "PHYS-FIXED": "#2878b5", "RHO-TAPER": "#c23b22"}
    for axis, band in zip(axes, ((50.0, 100.0), (50.0, 85.0))):
        selected = [
            row
            for row in aggregates
            if row["run_type"] == "bg_eor_noise"
            and row["model_order"] == "M0"
            and float(row["band_min_mhz"]) == band[0]
            and float(row["band_max_mhz"]) == band[1]
        ]
        for variant in ("RHO-HARD", "PHYS-FIXED", "RHO-TAPER"):
            values = sorted(
                [row for row in selected if row["selection_variant"] == variant],
                key=lambda row: float(row["rho_max"]),
            )
            axis.plot(
                [float(row["rho_max"]) for row in values],
                [float(row["sigma_A"]) for row in values],
                marker="o",
                label=variant,
                color=colours[variant],
            )
        axis.set_xlabel(r"$\rho_{\max}$ or taper scale")
        axis.set_ylabel(r"$\sigma_A$")
        axis.set_title(f"{band[0]:g}–{band[1]:g} MHz")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_baseline_diagnostics(path: Path, records: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
    for record in records:
        if abs(float(record["rho_max"]) - 1.0) > 1e-12 or float(record["band_max_mhz"]) != 100.0:
            continue
        data = load_npz(Path(str(record["components_npz"])))
        frequencies = np.asarray(data["selected_freqs_mhz"], dtype=float)
        if record["selection_variant"] == "PHYS-FIXED" and float(record["reference_frequency_mhz"]) != 100.0:
            continue
        axes[0].plot(
            frequencies,
            data["selected_baselines_per_freq"],
            label=str(record["selection_variant"]),
        )
        axes[1].plot(
            frequencies,
            np.mean(data["n_effective_response"], axis=1),
            label=str(record["selection_variant"]),
        )
    axes[0].set_ylabel("Non-zero baseline weights")
    axes[1].set_ylabel("Mean effective response count")
    for axis in axes:
        axis.set_xlabel("Frequency (MHz)")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component-root", type=Path, default=DEFAULT_COMPONENT_ROOT)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--seed-start", type=int, default=1001)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    figures_dir = args.out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.out_root / "a2_baseline_selection_runs.csv"
    if runs_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {runs_path}; pass --overwrite")
    reduction_manifest_path = args.component_root / "baseline_selection_reduction_manifest.json"
    reduction_manifest = json.loads(reduction_manifest_path.read_text(encoding="utf-8"))
    seeds = np.arange(args.seed_start, args.seed_start + args.n_seeds, dtype=int)
    sweep_definitions = [
        {
            "band": (50.0, 100.0),
            "rho_values": (0.6, 0.7, 0.8, 1.0, 1.2),
            "physical_reference": 100.0,
        },
        {
            "band": (50.0, 85.0),
            "rho_values": (0.5, 0.6, 0.7, 0.8, 1.0),
            "physical_reference": 85.0,
        },
    ]
    all_rows: list[dict[str, object]] = []
    diagnostic_records: list[dict[str, object]] = []
    for definition in sweep_definitions:
        band = definition["band"]
        for rho in definition["rho_values"]:
            for variant in ("RHO-HARD", "PHYS-FIXED", "RHO-TAPER"):
                matches = [
                    record
                    for record in reduction_manifest["configurations"]
                    if record["variant"] == variant and abs(float(record["rho"]) - rho) < 1e-12
                ]
                if variant == "PHYS-FIXED":
                    matches = [
                        record
                        for record in matches
                        if abs(float(record["reference_frequency_mhz"]) - definition["physical_reference"]) < 1e-12
                    ]
                if len(matches) != 1:
                    raise RuntimeError(f"Could not locate unique component product for {definition}, {rho}, {variant}")
                record = matches[0]
                component_path = Path(record["output_npz"])
                data = load_npz(component_path)
                frequencies_full = np.asarray(data["selected_freqs_mhz"], dtype=float)
                selected = (frequencies_full >= band[0]) & (frequencies_full <= band[1])
                frequencies = frequencies_full[selected]
                foreground = np.asarray(data["T_bg_K"][:, selected, :], dtype=float)
                sigma = np.asarray(data["sigma_T_K"][:, selected, :], dtype=float)
                valid = np.asarray(data["valid_mask"][:, selected, :], dtype=bool)
                signal = load_standard_template(frequencies)
                nonzero = np.asarray(data["selected_baselines_per_freq"], dtype=float)[selected]
                effective = np.asarray(data["n_effective_response"], dtype=float)[selected]
                diagnostics = {
                    "selection_variant": variant,
                    "rho_max": rho,
                    "reference_frequency_mhz": float(
                        np.asarray(data["reference_frequency_mhz"]).reshape(-1)[0]
                    ),
                    "median_nonzero_baselines": float(np.median(nonzero)),
                    "membership_count_changes_total": float(np.sum(np.abs(np.diff(nonzero)))),
                    "median_effective_response_count": float(np.median(effective)),
                }
                for model_order in ("M0", "M1"):
                    projector = GroupedForegroundGLS(
                        foreground,
                        signal,
                        sigma,
                        valid,
                        frequencies,
                        model_order=model_order,
                        coefficient_granularity="G",
                    )
                    rows = run_projector_cases(
                        projector,
                        foreground,
                        signal,
                        seeds,
                        "A2_baseline_selection",
                        "globalemu_standard",
                        band,
                    )
                    for row in rows:
                        row.update(diagnostics)
                    all_rows.extend(rows)
                    print(f"[A2] band={band} {variant} rho={rho:g} {model_order}-G", flush=True)
                diagnostic_records.append(
                    {
                        **diagnostics,
                        "band_min_mhz": band[0],
                        "band_max_mhz": band[1],
                        "components_npz": str(component_path),
                    }
                )

    write_rows(runs_path, all_rows)
    aggregates = aggregate_a2_rows(all_rows)
    write_rows(args.out_root / "a2_baseline_selection_aggregate.csv", aggregates)
    plot_sensitivity(figures_dir / "a2_baseline_sensitivity.png", aggregates)
    plot_baseline_diagnostics(figures_dir / "a2_baseline_counts.png", diagnostic_records)

    manifest = {
        "schema": "formal_baseline_selection_sweep_v4",
        "created_utc": utc_iso(),
        "reduction_manifest": str(reduction_manifest_path.resolve()),
        "template": "globalemu_standard",
        "model_orders": ["M0", "M1"],
        "coefficient_granularity": "G",
        "n_noise_seeds": args.n_seeds,
        "seed_start": args.seed_start,
        "sweeps": sweep_definitions,
        "runs_csv": str(runs_path.resolve()),
        "aggregate_csv": str((args.out_root / "a2_baseline_selection_aggregate.csv").resolve()),
        "figures": [
            str((figures_dir / "a2_baseline_sensitivity.png").resolve()),
            str((figures_dir / "a2_baseline_counts.png").resolve()),
        ],
    }
    manifest_path = args.out_root / "a2_baseline_selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

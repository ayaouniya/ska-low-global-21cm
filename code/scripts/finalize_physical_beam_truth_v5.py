#!/usr/bin/env python3
"""Inventory and validate all completed physical-beam truth scenarios."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from program_paths import PROGRAM_ROOT, WORK_ROOT


if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_physical_beam_mismatch_truth_v5 import (  # noqa: E402
    chunk_is_complete,
    reference_scenario_label,
    scenario_catalogue,
)


DEFAULT_ROOT = WORK_ROOT / "beam_truth"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fmin-mhz", type=int, default=50)
    parser.add_argument("--fmax-mhz", type=int, default=100)
    parser.add_argument("--num-times", type=int, default=360)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalogue = scenario_catalogue()
    frequencies = list(range(args.fmin_mhz, args.fmax_mhz + 1))
    rows: list[dict[str, object]] = []
    for label, scenario in catalogue.items():
        chunk_dir = args.root / "truth_chunks" / label
        cube_path = args.root / "truth_cubes" / f"{label}.npz"
        existing_chunks = sorted(chunk_dir.glob("F*.npz")) if chunk_dir.is_dir() else []
        if not existing_chunks and not cube_path.is_file():
            continue
        complete_frequencies = [
            frequency
            for frequency in frequencies
            if chunk_is_complete(chunk_dir / f"F{frequency:03d}.npz", args.num_times)
        ]
        missing_frequencies = sorted(set(frequencies) - set(complete_frequencies))
        cube_shape: list[int] | None = None
        cube_nside: int | None = None
        all_valid = False
        if cube_path.is_file():
            with np.load(cube_path) as cube:
                cube_shape = list(np.asarray(cube["foreground_temperature_k"]).shape)
                cube_nside = int(np.asarray(cube["nside"]).item())
                all_valid = bool(np.all(cube["valid_mask"]))
        complete = (
            len(complete_frequencies) == len(frequencies)
            and cube_path.is_file()
            and cube_shape == [args.num_times, len(frequencies), 2]
            and all_valid
        )
        rows.append(
            {
                "scenario": label,
                "family": scenario.family,
                "amplitude": scenario.amplitude,
                "amplitude_unit": scenario.amplitude_unit,
                "reference_scenario": reference_scenario_label(scenario),
                "complete_chunk_count": len(complete_frequencies),
                "expected_chunk_count": len(frequencies),
                "missing_frequencies_mhz": ",".join(map(str, missing_frequencies)),
                "cube_exists": cube_path.is_file(),
                "cube_shape": "x".join(map(str, cube_shape)) if cube_shape else "",
                "cube_nside": cube_nside,
                "all_valid": all_valid,
                "complete": complete,
                "cube_path": str(cube_path.resolve()) if cube_path.is_file() else "",
                "cube_size_bytes": cube_path.stat().st_size if cube_path.is_file() else 0,
                "cube_sha256": sha256(cube_path) if cube_path.is_file() else "",
            }
        )
    frame = pd.DataFrame(rows).sort_values(["family", "amplitude", "scenario"])
    csv_path = args.root / "physical_beam_truth_inventory.csv"
    frame.to_csv(csv_path, index=False)
    payload = {
        "schema": "physical_beam_truth_inventory_v1",
        "created_utc": utc_iso(),
        "root": str(args.root.resolve()),
        "frequencies_mhz": frequencies,
        "num_times": args.num_times,
        "scenario_count": int(frame.shape[0]),
        "complete_scenario_count": int(frame.complete.sum()),
        "all_inventoried_scenarios_complete": bool(frame.complete.all()),
        "inventory_csv": str(csv_path.resolve()),
        "stage_manifests": [
            str(path.resolve())
            for path in sorted(args.root.glob("physical_beam_truth_manifest_stage*.json"))
        ],
    }
    json_path = args.root / "physical_beam_truth_inventory.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(csv_path, flush=True)
    print(json_path, flush=True)
    print(json.dumps(payload, indent=2), flush=True)
    if not payload["all_inventoried_scenarios_complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

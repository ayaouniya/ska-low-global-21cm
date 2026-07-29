#!/usr/bin/env python3
"""Generate physically perturbed-beam foreground and monopole truth with OSKAR.

Each worker runs the full OSKAR sky integral for one frequency and immediately
projects the resulting visibility blocks onto the frozen nominal 1 K kernel.
Clean foreground visibilities are therefore evaluated, but only the compact
time/polarisation products are retained. A second, inexpensive uniform-sky run
measures the perturbed-beam signal-transfer response independently.
"""

from __future__ import annotations

import os as _os

_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
_os.environ.setdefault("OMP_DYNAMIC", "false")
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from program_paths import (
    PROGRAM_ROOT,
    SUPPORT_DIR,
    TELESCOPE_DIR,
    THERMAL_MODEL,
    WORK_ROOT,
)

VIS_TOOLS = SUPPORT_DIR
if str(VIS_TOOLS) not in sys.path:
    sys.path.insert(0, str(VIS_TOOLS))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import vis_reduction as vr  # noqa: E402
from reduce_with_eor_thermal_noise import load_thermal_sigma_jy  # noqa: E402


KB = 1.380649e-23
C_LIGHT = 2.99792458e8
DEFAULT_TELESCOPE = TELESCOPE_DIR
DEFAULT_BEAM_VIS = WORK_ROOT / "uniform_sky_response.vis"
DEFAULT_THERMAL = THERMAL_MODEL
DEFAULT_DATA_ROOT = WORK_ROOT
DEFAULT_OUT_ROOT = WORK_ROOT / "beam_truth"


def utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Scenario:
    label: str
    family: str
    amplitude: float
    amplitude_unit: str
    direction: str = "NONE"
    description: str = ""


def scenario_catalogue() -> dict[str, Scenario]:
    scenarios = [
        Scenario("NOMINAL", "NOMINAL", 0.0, "none", description="Frozen numerical element beam"),
        Scenario(
            "GAUSSIAN_NOMINAL",
            "GAUSSIAN_NOMINAL",
            0.0,
            "none",
            description="Auxiliary circular Gaussian beam, 90 deg FWHM at 75 MHz",
        ),
    ]
    for strength in (3e-8, 6e-8, 1e-7, 1e-6, 1e-5):
        tag = f"{strength:.0e}".replace("-", "M").replace("+", "P")
        scenarios.append(
            Scenario(
                f"TAPER_STATIC_Q{tag}",
                "TAPER_STATIC",
                strength,
                "rad^-2 voltage exponent",
                description="Numerical voltage beam multiplied by exp(-q theta^2)",
            )
        )
        scenarios.append(
            Scenario(
                f"TAPER_CHROM_Q{tag}",
                "TAPER_CHROMATIC",
                strength,
                "rad^-2 voltage exponent at 50/100 MHz",
                description="q(nu)=q_edge*((nu-75)/25)^2",
            )
        )
    for offset_deg in (-1e-2, -1e-3, -3e-4, -1e-4, 1e-4, 3e-4, 1e-3, 1e-2):
        sign = "M" if offset_deg < 0 else "P"
        magnitude = f"{abs(offset_deg):.0e}".replace("-", "M").replace("+", "P")
        scenarios.append(
            Scenario(
                f"POINT_STATIC_NS_{sign}{magnitude}",
                "POINTING_STATIC",
                offset_deg,
                "deg",
                direction="NS",
                description="Fixed common zenith-pointing offset; sign is north/south",
            )
        )
        scenarios.append(
            Scenario(
                f"POINT_CHROM_EW_{sign}{magnitude}",
                "POINTING_CHROMATIC",
                offset_deg,
                "offset deg at 100 MHz",
                direction="EW",
                description="Offset=(nu-75)/25 times the 100 MHz amplitude; sign is east/west",
            )
        )
    for fraction in (
        -1e-3,
        -1e-4,
        -1e-5,
        -1e-6,
        -1e-7,
        1e-7,
        1e-6,
        1e-5,
        1e-4,
        1e-3,
    ):
        sign = "M" if fraction < 0 else "P"
        magnitude = f"{abs(fraction):.0e}".replace("-", "M").replace("+", "P")
        scenarios.append(
            Scenario(
                f"GAUSS_WIDTH_STATIC_{sign}{magnitude}",
                "GAUSSIAN_WIDTH_STATIC",
                fraction,
                "fractional FWHM",
                description="Common Gaussian FWHM error at the 75 MHz reference frequency",
            )
        )
        scenarios.append(
            Scenario(
                f"GAUSS_WIDTH_CHROM_{sign}{magnitude}",
                "GAUSSIAN_WIDTH_CHROMATIC",
                fraction,
                "fractional FWHM at 100 MHz",
                description="FWHM error fraction=(nu-75)/25 times the 100 MHz amplitude",
            )
        )
    for fraction in (1e-6, 1e-5, 1e-4, 1e-3, 3e-3):
        tag = f"{fraction:.0e}".replace("-", "M").replace("+", "P")
        scenarios.append(
            Scenario(
                f"GAUSS_XY_WIDTH_{tag}",
                "GAUSSIAN_XY_WIDTH",
                fraction,
                "opposite fractional X/Y FWHM",
                direction="XY",
                description="X width multiplied by 1+d and Y width by 1-d",
            )
        )
    for rms_deg in (1e-4, 3e-4, 1e-3, 3e-3):
        tag = f"{rms_deg:.0e}".replace("-", "M").replace("+", "P")
        scenarios.append(
            Scenario(
                f"XY_ORIENT_RMS{tag}",
                "XY_ORIENTATION",
                rms_deg,
                "configured RMS deg",
                direction="XY",
                description="Frozen OSKAR X/Y feed-angle-error realisation",
            )
        )
    return {scenario.label: scenario for scenario in scenarios}


def scenario_at_frequency(scenario: Scenario, frequency_mhz: float) -> dict[str, float | str]:
    x = (float(frequency_mhz) - 75.0) / 25.0
    q = 0.0
    pointing_deg = 0.0
    x_orientation_rms_deg = 0.0
    y_orientation_rms_deg = 0.0
    gaussian_width_fraction = 0.0
    gaussian_xy_width_fraction = 0.0
    if scenario.family == "TAPER_STATIC":
        q = scenario.amplitude
    elif scenario.family == "TAPER_CHROMATIC":
        q = scenario.amplitude * x * x
    elif scenario.family == "POINTING_STATIC":
        pointing_deg = scenario.amplitude
    elif scenario.family == "POINTING_CHROMATIC":
        pointing_deg = scenario.amplitude * x
    elif scenario.family == "XY_ORIENTATION":
        x_orientation_rms_deg = scenario.amplitude
        y_orientation_rms_deg = scenario.amplitude
    elif scenario.family == "GAUSSIAN_WIDTH_STATIC":
        gaussian_width_fraction = scenario.amplitude
    elif scenario.family == "GAUSSIAN_WIDTH_CHROMATIC":
        gaussian_width_fraction = scenario.amplitude * x
    elif scenario.family == "GAUSSIAN_XY_WIDTH":
        gaussian_xy_width_fraction = scenario.amplitude
    elif scenario.family not in {"NOMINAL", "GAUSSIAN_NOMINAL"}:
        raise ValueError(f"Unsupported scenario family {scenario.family}")
    fwhm_deg = math.degrees(math.sqrt(4.0 * math.log(2.0) / q)) if q > 0 else math.inf
    return {
        "q_rad2": q,
        "gaussian_voltage_fwhm_deg": fwhm_deg,
        "pointing_offset_deg": pointing_deg,
        "x_orientation_rms_deg": x_orientation_rms_deg,
        "y_orientation_rms_deg": y_orientation_rms_deg,
        "gaussian_width_fraction": gaussian_width_fraction,
        "gaussian_xy_width_fraction": gaussian_xy_width_fraction,
    }


def reference_scenario_label(scenario: Scenario) -> str:
    gaussian_families = {
        "GAUSSIAN_NOMINAL",
        "POINTING_STATIC",
        "POINTING_CHROMATIC",
        "GAUSSIAN_WIDTH_STATIC",
        "GAUSSIAN_WIDTH_CHROMATIC",
        "GAUSSIAN_XY_WIDTH",
    }
    return "GAUSSIAN_NOMINAL" if scenario.family in gaussian_families else "NOMINAL"


def read_lonlat_deg(path: Path) -> tuple[float, float]:
    values = path.read_text(encoding="utf-8").replace(",", " ").split()
    return float(values[0]), float(values[1])


def pointing_azel(offset_deg: float, direction: str) -> tuple[float, float]:
    if abs(offset_deg) < 1e-18:
        return 0.0, 90.0
    if direction == "NS":
        azimuth_deg = 0.0 if offset_deg > 0 else 180.0
    elif direction == "EW":
        azimuth_deg = 90.0 if offset_deg > 0 else 270.0
    else:
        raise ValueError(f"Pointing direction must be NS or EW, got {direction}")
    return azimuth_deg, 90.0 - abs(offset_deg)


def make_settings(
    oskar,
    args: argparse.Namespace,
    scenario: Scenario,
    realised: dict[str, float | str],
    ra_deg: float,
    dec_deg: float,
    pointing_file: Path | None,
    telescope_dir: Path,
):
    settings = oskar.SettingsTree("oskar_sim_interferometer")
    settings["simulator/use_gpus"] = not args.no_gpus
    settings["simulator/double_precision"] = True
    settings["simulator/num_devices"] = 1
    settings["simulator/cuda_device_ids"] = "0"
    settings["simulator/max_sources_per_chunk"] = int(args.max_sources_per_chunk)
    settings["simulator/keep_log_file"] = False
    settings["simulator/write_status_to_log_file"] = False

    settings["observation/mode"] = "Drift scan"
    settings["observation/start_time_utc"] = args.start_utc
    settings["observation/num_time_steps"] = int(args.num_times)
    settings["observation/length"] = str(float(args.observation_length_sec))
    settings["observation/phase_centre_ra_deg"] = float(ra_deg)
    settings["observation/phase_centre_dec_deg"] = float(dec_deg)
    settings["observation/start_frequency_hz"] = float(args.frequency_mhz * 1e6)
    settings["observation/num_channels"] = 1
    settings["observation/frequency_inc_hz"] = 1e6
    if pointing_file is not None:
        settings["observation/pointing_file"] = str(pointing_file.resolve())

    settings["telescope/input_directory"] = str(telescope_dir.resolve())
    settings["telescope/allow_station_beam_duplication"] = True
    settings["telescope/pol_mode"] = "Full"
    settings["telescope/normalise_beams_at_phase_centre"] = True
    gaussian_families = {
        "GAUSSIAN_NOMINAL",
        "POINTING_STATIC",
        "POINTING_CHROMATIC",
        "GAUSSIAN_WIDTH_STATIC",
        "GAUSSIAN_WIDTH_CHROMATIC",
        "GAUSSIAN_XY_WIDTH",
    }
    if scenario.family in gaussian_families:
        settings["telescope/station_type"] = "Gaussian beam"
        settings["telescope/gaussian_beam/ref_freq_hz"] = 75e6
        width_fraction = float(realised["gaussian_width_fraction"])
        xy_fraction = float(realised["gaussian_xy_width_fraction"])
        if scenario.family == "GAUSSIAN_XY_WIDTH":
            settings["telescope/gaussian_beam/elliptical"] = True
            settings["telescope/gaussian_beam/x_fwhm_major_deg"] = 90.0 * (1.0 + xy_fraction)
            settings["telescope/gaussian_beam/x_fwhm_minor_deg"] = 90.0 * (1.0 + xy_fraction)
            settings["telescope/gaussian_beam/x_angle_deg"] = 0.0
            settings["telescope/gaussian_beam/y_fwhm_major_deg"] = 90.0 * (1.0 - xy_fraction)
            settings["telescope/gaussian_beam/y_fwhm_minor_deg"] = 90.0 * (1.0 - xy_fraction)
            settings["telescope/gaussian_beam/y_angle_deg"] = 0.0
        else:
            settings["telescope/gaussian_beam/elliptical"] = False
            settings["telescope/gaussian_beam/fwhm_deg"] = 90.0 * (1.0 + width_fraction)
    else:
        settings["telescope/station_type"] = "Aperture array"
        settings["telescope/aperture_array/element_pattern/enable_numerical"] = True
        q = float(realised["q_rad2"])
        if q > 0:
            settings["telescope/aperture_array/element_pattern/taper/type"] = "Gaussian"
            settings["telescope/aperture_array/element_pattern/taper/gaussian_fwhm_deg"] = float(
                realised["gaussian_voltage_fwhm_deg"]
            )
        if scenario.family == "XY_ORIENTATION":
            group = "telescope/aperture_array/array_pattern/element"
            settings[f"{group}/x_orientation_error_deg"] = float(realised["x_orientation_rms_deg"])
            settings[f"{group}/y_orientation_error_deg"] = float(realised["y_orientation_rms_deg"])
            settings[f"{group}/seed_x_orientation_error"] = 31415
            settings[f"{group}/seed_y_orientation_error"] = 27182

    settings["interferometer/time_average_sec"] = float(args.integration_sec)
    settings["interferometer/channel_bandwidth_hz"] = 1e6
    settings["interferometer/correlation_type"] = "Cross-correlations"
    settings["interferometer/oskar_vis_filename"] = ""
    settings["interferometer/ms_filename"] = ""
    settings["interferometer/max_time_samples_per_block"] = int(args.max_times_per_block)
    settings["interferometer/max_channels_per_block"] = 1
    return settings


def make_reducer_class(oskar):
    class StreamingReducer(oskar.Interferometer):
        def process_block(self, block, block_index):
            vis = np.asarray(block.cross_correlations())
            if vis.ndim != 4 or vis.shape[1] != 1:
                raise RuntimeError(f"Unexpected OSKAR visibility block shape {vis.shape}")
            time0 = block.start_time_index
            time0 = time0() if callable(time0) else time0
            uu = np.asarray(block.baseline_uu_metres(), dtype=float)
            vv = np.asarray(block.baseline_vv_metres(), dtype=float)
            for local_time in range(vis.shape[0]):
                time_index = int(time0) + local_time
                if time_index >= self.output_temperature.shape[0]:
                    raise RuntimeError(f"OSKAR time index {time_index} is out of range")
                if not self.uv_checked:
                    max_uv_error = max(
                        float(np.max(np.abs(uu[local_time] - self.reference_u_m))),
                        float(np.max(np.abs(vv[local_time] - self.reference_v_m))),
                    )
                    if max_uv_error > 1e-9:
                        raise RuntimeError(f"Baseline order/coordinates differ by {max_uv_error:g} m")
                    self.uv_max_error_m = max_uv_error
                    self.uv_checked = True
                for output_pol, pol_index in enumerate(self.pol_indices):
                    kernel = self.kernel[:, pol_index]
                    values = vis[local_time, 0, :, pol_index] * self.visibility_scale
                    valid = self.baseline_mask & np.isfinite(kernel) & np.isfinite(values)
                    denominator = float(np.sum(np.square(np.abs(kernel[valid]))))
                    if denominator <= 0:
                        raise RuntimeError("Non-positive matched-projection denominator")
                    numerator = np.sum(np.conjugate(kernel[valid]) * values[valid])
                    self.output_temperature[time_index, output_pol] = float(numerator.real / denominator)
                    self.output_imaginary[time_index, output_pol] = float(numerator.imag / denominator)
                    self.output_denominator[time_index, output_pol] = denominator
                    sigma_jy = float(self.sigma_component_jy[time_index, pol_index])
                    self.output_sigma[time_index, output_pol] = sigma_jy / math.sqrt(denominator)
                    self.output_valid[time_index, output_pol] = True

    return StreamingReducer


def run_streaming_simulation(
    oskar,
    settings,
    sky,
    kernel: np.ndarray,
    baseline_mask: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    sigma_component_jy: np.ndarray,
    num_times: int,
    pol_indices: tuple[int, ...],
    visibility_scale: float,
) -> dict[str, np.ndarray | float]:
    reducer_class = make_reducer_class(oskar)
    simulator = reducer_class(settings=settings)
    simulator.kernel = np.asarray(kernel, dtype=np.complex128)
    simulator.baseline_mask = np.asarray(baseline_mask, dtype=bool)
    simulator.reference_u_m = np.asarray(u_ref, dtype=float)
    simulator.reference_v_m = np.asarray(v_ref, dtype=float)
    simulator.sigma_component_jy = np.asarray(sigma_component_jy, dtype=float)
    simulator.pol_indices = pol_indices
    simulator.visibility_scale = float(visibility_scale)
    shape = (num_times, len(pol_indices))
    simulator.output_temperature = np.full(shape, np.nan, dtype=float)
    simulator.output_imaginary = np.full(shape, np.nan, dtype=float)
    simulator.output_sigma = np.full(shape, np.nan, dtype=float)
    simulator.output_denominator = np.full(shape, np.nan, dtype=float)
    simulator.output_valid = np.zeros(shape, dtype=bool)
    simulator.uv_checked = False
    simulator.uv_max_error_m = math.nan
    telescope = oskar.Telescope(settings=settings)
    simulator.set_telescope_model(telescope)
    simulator.set_sky_model(sky)
    started = time.time()
    simulator.run()
    wall_seconds = time.time() - started
    if not np.all(simulator.output_valid):
        raise RuntimeError(
            f"Only {np.count_nonzero(simulator.output_valid)}/{simulator.output_valid.size} "
            "streamed cells were reduced"
        )
    return {
        "temperature_k": simulator.output_temperature,
        "imaginary_temperature_k": simulator.output_imaginary,
        "sigma_temperature_k": simulator.output_sigma,
        "denominator_per_k2": simulator.output_denominator,
        "valid_mask": simulator.output_valid,
        "uv_max_error_m": float(simulator.uv_max_error_m),
        "wall_seconds": wall_seconds,
    }


def worker(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import astropy.units as u
    import oskar
    from astropy.coordinates import EarthLocation
    from astropy.time import Time

    catalogue = scenario_catalogue()
    if args.scenario_label not in catalogue:
        raise KeyError(f"Unknown scenario {args.scenario_label}")
    scenario = catalogue[args.scenario_label]
    realised = scenario_at_frequency(scenario, args.frequency_mhz)
    chunk_dir = args.out_root / "truth_chunks" / scenario.label
    chunk_dir.mkdir(parents=True, exist_ok=True)
    output_npz = chunk_dir / f"F{int(round(args.frequency_mhz)):03d}.npz"
    output_json = chunk_dir / f"F{int(round(args.frequency_mhz)):03d}.json"
    if output_npz.exists() and not args.overwrite:
        with np.load(output_npz) as existing:
            if existing["foreground_temperature_k"].shape == (args.num_times, 2):
                print(f"[SKIP] {output_npz}", flush=True)
                return
        raise RuntimeError(f"Existing output has wrong dimensions: {output_npz}")

    frequency_index = int(round(args.frequency_mhz))
    sky_path = args.sky_dir / (
        f"gsm2016_TRJ_{frequency_index:03d}MHz_equatorial_nside{args.nside}.fits"
    )
    if not sky_path.is_file():
        raise FileNotFoundError(sky_path)
    if not args.uniform_map.is_file():
        raise FileNotFoundError(args.uniform_map)

    beam_reader = vr.OskarVisReader(str(args.beam_vis))
    frequencies_mhz = beam_reader.freqs_hz() / 1e6
    matches = np.flatnonzero(np.isclose(frequencies_mhz, args.frequency_mhz, atol=1e-9, rtol=0.0))
    if matches.size != 1:
        raise RuntimeError(f"Nominal kernel does not contain {args.frequency_mhz:g} MHz")
    kernel_all, report = beam_reader.read_time_slice(0)
    if not report["ok"]:
        raise RuntimeError("Could not read nominal kernel")
    kernel = np.asarray(kernel_all[int(matches[0])], dtype=np.complex128)
    u_ref, v_ref = beam_reader.uv_first_block()
    baseline_mask = vr.short_baseline_masks(
        np.asarray([args.frequency_mhz * 1e6]), u_ref, v_ref, rho_max=args.rho_max
    )[0]
    with np.load(args.thermal_npz) as thermal_data:
        thermal_num_times = int(np.asarray(thermal_data["sigma_pol_jy"]).shape[0])
    if args.num_times > thermal_num_times:
        raise RuntimeError(
            f"Requested {args.num_times} times, but thermal model has {thermal_num_times}"
        )
    sigma_jy_full, thermal_info = load_thermal_sigma_jy(
        str(args.thermal_npz),
        np.asarray([args.frequency_mhz]),
        nt_read=thermal_num_times,
    )
    time_scale = thermal_num_times / args.num_times
    thermal_time_indices = np.rint(
        (np.arange(args.num_times, dtype=float) + 0.5) * time_scale - 0.5
    ).astype(int)
    sigma_jy = sigma_jy_full[thermal_time_indices]
    thermal_info["sampled_time_indices"] = thermal_time_indices.tolist()
    thermal_info["time_sampling"] = "nearest thermal-model sample to each OSKAR time-bin centre"
    sigma_component_jy = sigma_jy[:, 0, :]

    lon_deg, lat_deg = read_lonlat_deg(args.telescope_dir / "position.txt")
    location = EarthLocation(lon=lon_deg * u.deg, lat=lat_deg * u.deg)
    ra_deg = float(Time(args.start_utc, scale="utc").sidereal_time("mean", longitude=location.lon).deg)
    dec_deg = float(lat_deg)
    pointing_file = None
    offset_deg = float(realised["pointing_offset_deg"])
    if abs(offset_deg) > 0:
        azimuth_deg, elevation_deg = pointing_azel(offset_deg, scenario.direction)
        pointing_file = chunk_dir / f"pointing_F{frequency_index:03d}.txt"
        pointing_file.write_text(
            f"* AZEL {azimuth_deg:.12g} {elevation_deg:.12g}\n", encoding="ascii"
        )
    effective_telescope_dir = args.telescope_dir
    settings = make_settings(
        oskar,
        args,
        scenario,
        realised,
        ra_deg,
        dec_deg,
        pointing_file,
        effective_telescope_dir,
    )

    foreground_sky = oskar.Sky.from_fits_file(
        str(sky_path),
        frequency_hz=args.frequency_mhz * 1e6,
        spectral_index=0.0,
        precision="double",
    )
    print(
        f"[RUN] {scenario.label} F{frequency_index:03d} foreground, "
        f"sources={foreground_sky.num_sources}, GPU={args.gpu}",
        flush=True,
    )
    foreground = run_streaming_simulation(
        oskar,
        settings,
        foreground_sky,
        kernel,
        baseline_mask,
        u_ref,
        v_ref,
        sigma_component_jy,
        args.num_times,
        (0, 3),
        1.0,
    )

    uniform_sky = oskar.Sky.from_fits_file(
        str(args.uniform_map),
        frequency_hz=args.frequency_mhz * 1e6,
        spectral_index=0.0,
        precision="double",
    )
    print(f"[RUN] {scenario.label} F{frequency_index:03d} 1 K monopole transfer", flush=True)
    monopole = run_streaming_simulation(
        oskar,
        settings,
        uniform_sky,
        kernel,
        baseline_mask,
        u_ref,
        v_ref,
        sigma_component_jy,
        args.num_times,
        (0, 3),
        1.0,
    )
    monopole_transfer = np.asarray(monopole["temperature_k"], dtype=float)
    if scenario.family == "NOMINAL":
        maximum_closure_error = float(np.max(np.abs(monopole_transfer - 1.0)))
        if maximum_closure_error > 0.01:
            raise RuntimeError(
                "Nominal 1 K monopole closure failed: "
                f"maximum |transfer-1|={maximum_closure_error:.6g}"
            )

    spotcheck: dict[str, object] | None = None
    if args.write_vis_spotcheck:
        vis_path = chunk_dir / f"{scenario.label}_F{frequency_index:03d}_{args.num_times}time_spotcheck.vis"
        if vis_path.exists():
            vis_path.unlink()
        vis_settings = make_settings(
            oskar,
            args,
            scenario,
            realised,
            ra_deg,
            dec_deg,
            pointing_file,
            effective_telescope_dir,
        )
        vis_settings["interferometer/oskar_vis_filename"] = str(vis_path.resolve())
        vis_sky = oskar.Sky.from_fits_file(
            str(sky_path),
            frequency_hz=args.frequency_mhz * 1e6,
            spectral_index=0.0,
            precision="double",
        )
        vis_simulator = oskar.Interferometer(settings=vis_settings)
        vis_simulator.set_telescope_model(oskar.Telescope(settings=vis_settings))
        vis_simulator.set_sky_model(vis_sky)
        vis_started = time.time()
        vis_simulator.run()
        vis_wall_seconds = time.time() - vis_started
        direct_reader = vr.OskarVisReader(str(vis_path))
        direct_temperature = np.full((args.num_times, 2), np.nan, dtype=float)
        for time_index in range(args.num_times):
            direct_vis, direct_report = direct_reader.read_time_slice(time_index)
            if not direct_report["ok"]:
                raise RuntimeError(f"Spot-check visibility read failed at time {time_index}")
            values = direct_vis[0]
            for output_pol, pol_index in enumerate((0, 3)):
                kernel_pol = kernel[:, pol_index]
                valid_pol = baseline_mask & np.isfinite(kernel_pol) & np.isfinite(values[:, pol_index])
                denominator = float(np.sum(np.square(np.abs(kernel_pol[valid_pol]))))
                numerator = np.sum(
                    np.conjugate(kernel_pol[valid_pol]) * values[valid_pol, pol_index]
                )
                direct_temperature[time_index, output_pol] = float(numerator.real / denominator)
        stream_temperature = np.asarray(foreground["temperature_k"], dtype=float)
        maximum_difference_k = float(np.max(np.abs(direct_temperature - stream_temperature)))
        if maximum_difference_k > 1e-9:
            raise RuntimeError(
                f"Stream/direct visibility reduction differs by {maximum_difference_k:g} K"
            )
        spotcheck = {
            "vis_path": str(vis_path.resolve()),
            "size_bytes": vis_path.stat().st_size,
            "wall_seconds": vis_wall_seconds,
            "maximum_stream_direct_difference_k": maximum_difference_k,
            "clean_foreground_only": True,
        }

    np.savez_compressed(
        output_npz,
        frequency_mhz=np.asarray(args.frequency_mhz, dtype=float),
        time_index=np.arange(args.num_times, dtype=int),
        pol_indices=np.asarray([0, 3], dtype=int),
        foreground_temperature_k=np.asarray(foreground["temperature_k"], dtype=float),
        foreground_imaginary_temperature_k=np.asarray(
            foreground["imaginary_temperature_k"], dtype=float
        ),
        signal_transfer=monopole_transfer,
        signal_transfer_imaginary=np.asarray(monopole["imaginary_temperature_k"], dtype=float),
        sigma_temperature_k=np.asarray(foreground["sigma_temperature_k"], dtype=float),
        denominator_per_k2=np.asarray(foreground["denominator_per_k2"], dtype=float),
        valid_mask=np.asarray(foreground["valid_mask"], dtype=bool),
        selected_baseline_count=np.asarray(np.count_nonzero(baseline_mask), dtype=int),
        q_rad2=np.asarray(realised["q_rad2"], dtype=float),
        pointing_offset_deg=np.asarray(realised["pointing_offset_deg"], dtype=float),
        x_orientation_rms_deg=np.asarray(realised["x_orientation_rms_deg"], dtype=float),
        y_orientation_rms_deg=np.asarray(realised["y_orientation_rms_deg"], dtype=float),
        gaussian_width_fraction=np.asarray(realised["gaussian_width_fraction"], dtype=float),
        gaussian_xy_width_fraction=np.asarray(realised["gaussian_xy_width_fraction"], dtype=float),
    )
    metadata = {
        "schema": "physical_beam_mismatch_frequency_truth_v1",
        "created_utc": utc_iso(),
        "scenario": asdict(scenario),
        "realised_at_frequency": realised,
        "frequency_mhz": args.frequency_mhz,
        "nside": args.nside,
        "num_times": args.num_times,
        "observation_length_sec": args.observation_length_sec,
        "integration_sec": args.integration_sec,
        "rho_max": args.rho_max,
        "sky_path": str(sky_path.resolve()),
        "telescope_dir": str(effective_telescope_dir.resolve()),
        "parent_telescope_dir": str(args.telescope_dir.resolve()),
        "beam_vis": str(args.beam_vis.resolve()),
        "thermal_npz": str(args.thermal_npz.resolve()),
        "pointing_file": str(pointing_file.resolve()) if pointing_file else None,
        "beam_normalisation": "normalise at nominal phase centre",
        "reference_scenario": reference_scenario_label(scenario),
        "numerical_element_pattern": reference_scenario_label(scenario) == "NOMINAL",
        "foreground_wall_seconds": float(foreground["wall_seconds"]),
        "monopole_wall_seconds": float(monopole["wall_seconds"]),
        "uv_max_error_m": max(
            float(foreground["uv_max_error_m"]), float(monopole["uv_max_error_m"])
        ),
        "thermal_info": thermal_info,
        "direct_visibility_spotcheck": spotcheck,
        "output_npz": str(output_npz.resolve()),
    }
    output_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"[OK] {output_npz} fg={metadata['foreground_wall_seconds']:.1f}s "
        f"mono={metadata['monopole_wall_seconds']:.1f}s",
        flush=True,
    )


def chunk_is_complete(path: Path, num_times: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as data:
            return (
                data["foreground_temperature_k"].shape == (num_times, 2)
                and data["signal_transfer"].shape == (num_times, 2)
                and np.all(data["valid_mask"])
            )
    except Exception:
        return False


def collate_scenario(args: argparse.Namespace, scenario: Scenario, frequencies: list[int]) -> Path:
    chunks = []
    for frequency in frequencies:
        path = args.out_root / "truth_chunks" / scenario.label / f"F{frequency:03d}.npz"
        if not chunk_is_complete(path, args.num_times):
            raise RuntimeError(f"Incomplete chunk: {path}")
        chunks.append(np.load(path))
    frequencies_mhz = np.asarray(frequencies, dtype=float)
    foreground = np.stack([data["foreground_temperature_k"] for data in chunks], axis=1)
    imaginary = np.stack([data["foreground_imaginary_temperature_k"] for data in chunks], axis=1)
    transfer = np.stack([data["signal_transfer"] for data in chunks], axis=1)
    transfer_imaginary = np.stack([data["signal_transfer_imaginary"] for data in chunks], axis=1)
    sigma = np.stack([data["sigma_temperature_k"] for data in chunks], axis=1)
    valid = np.stack([data["valid_mask"] for data in chunks], axis=1)
    baseline_count = np.asarray([data["selected_baseline_count"].item() for data in chunks], dtype=int)
    q_rad2 = np.asarray([data["q_rad2"].item() for data in chunks], dtype=float)
    pointing = np.asarray([data["pointing_offset_deg"].item() for data in chunks], dtype=float)
    for data in chunks:
        data.close()
    cube_dir = args.out_root / "truth_cubes"
    cube_dir.mkdir(parents=True, exist_ok=True)
    output = cube_dir / f"{scenario.label}.npz"
    np.savez_compressed(
        output,
        frequencies_mhz=frequencies_mhz,
        time_index=np.arange(args.num_times, dtype=int),
        pol_indices=np.asarray([0, 3], dtype=int),
        foreground_temperature_k=foreground,
        foreground_imaginary_temperature_k=imaginary,
        signal_transfer=transfer,
        signal_transfer_imaginary=transfer_imaginary,
        sigma_temperature_k=sigma,
        valid_mask=valid,
        selected_baseline_count=baseline_count,
        q_rad2=q_rad2,
        pointing_offset_deg=pointing,
        scenario_family=np.asarray(scenario.family),
        scenario_amplitude=np.asarray(scenario.amplitude),
        scenario_amplitude_unit=np.asarray(scenario.amplitude_unit),
        reference_scenario=np.asarray(reference_scenario_label(scenario)),
        nside=np.asarray(args.nside),
        rho_max=np.asarray(args.rho_max),
    )
    return output


def parse_selection(value: str, catalogue: dict[str, Scenario]) -> list[Scenario]:
    if not value or value.upper() == "ALL":
        return list(catalogue.values())
    labels = [label.strip() for label in value.split(",") if label.strip()]
    unknown = [label for label in labels if label not in catalogue]
    if unknown:
        raise KeyError(f"Unknown scenarios: {unknown}")
    return [catalogue[label] for label in labels]


def manager(args: argparse.Namespace) -> None:
    args.out_root.mkdir(parents=True, exist_ok=True)
    catalogue = scenario_catalogue()
    scenarios = parse_selection(args.scenarios, catalogue)
    frequencies = list(range(args.fmin_mhz, args.fmax_mhz + 1))
    gpu_ids = [int(value) for value in args.gpus.split(",") if value.strip()]
    if not gpu_ids and not args.no_gpus:
        raise SystemExit("At least one GPU is required unless --no-gpus is used")
    if args.no_gpus:
        gpu_ids = [0]

    jobs: list[tuple[Scenario, int]] = []
    skipped_jobs: list[tuple[Scenario, int]] = []
    for scenario in scenarios:
        for frequency in frequencies:
            chunk = args.out_root / "truth_chunks" / scenario.label / f"F{frequency:03d}.npz"
            if args.overwrite or not chunk_is_complete(chunk, args.num_times):
                jobs.append((scenario, frequency))
            else:
                skipped_jobs.append((scenario, frequency))
    manifest_path = args.out_root / "physical_beam_truth_manifest.json"
    manifest: dict[str, Any] = {
        "schema": "physical_beam_mismatch_truth_v1",
        "created_utc": utc_iso(),
        "scenarios": [asdict(scenario) for scenario in scenarios],
        "frequencies_mhz": frequencies,
        "nside": args.nside,
        "num_times": args.num_times,
        "rho_max": args.rho_max,
        "sky_dir": str(args.sky_dir.resolve()),
        "telescope_dir": str(args.telescope_dir.resolve()),
        "beam_vis": {"path": str(args.beam_vis.resolve()), "sha256": sha256(args.beam_vis)},
        "thermal_npz": {"path": str(args.thermal_npz.resolve()), "sha256": sha256(args.thermal_npz)},
        "jobs": {},
    }
    for scenario, frequency in skipped_jobs:
        manifest["jobs"][f"{scenario.label}/F{frequency:03d}"] = {
            "status": "existing-complete",
            "exit_code": 0,
            "gpu": None,
            "wall_seconds": 0.0,
        }
    pending = list(jobs)
    running: dict[int, tuple[subprocess.Popen, Any, Scenario, int, float]] = {}
    free_gpus = list(gpu_ids)
    print(f"[QUEUE] {len(pending)} jobs, GPUs={gpu_ids}", flush=True)
    while pending or running:
        while pending and free_gpus:
            scenario, frequency = pending.pop(0)
            gpu = free_gpus.pop(0)
            log_dir = args.out_root / "logs" / scenario.label
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"F{frequency:03d}.log"
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--scenario-label",
                scenario.label,
                "--frequency-mhz",
                str(frequency),
                "--gpu",
                str(gpu),
                "--out-root",
                str(args.out_root),
                "--sky-dir",
                str(args.sky_dir),
                "--nside",
                str(args.nside),
                "--num-times",
                str(args.num_times),
                "--observation-length-sec",
                str(args.observation_length_sec),
                "--integration-sec",
                str(args.integration_sec),
                "--rho-max",
                str(args.rho_max),
                "--telescope-dir",
                str(args.telescope_dir),
                "--beam-vis",
                str(args.beam_vis),
                "--thermal-npz",
                str(args.thermal_npz),
                "--uniform-map",
                str(args.uniform_map),
                "--max-sources-per-chunk",
                str(args.max_sources_per_chunk),
                "--max-times-per-block",
                str(args.max_times_per_block),
            ]
            if args.no_gpus:
                command.append("--no-gpus")
            if args.overwrite:
                command.append("--overwrite")
            handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
            )
            running[gpu] = (process, handle, scenario, frequency, time.time())
            print(f"[START] GPU{gpu} {scenario.label} F{frequency:03d}", flush=True)
        completed = []
        for gpu, (process, handle, scenario, frequency, started) in running.items():
            code = process.poll()
            if code is None:
                continue
            handle.close()
            elapsed = time.time() - started
            job_key = f"{scenario.label}/F{frequency:03d}"
            manifest["jobs"][job_key] = {
                "status": "done" if code == 0 else "failed",
                "exit_code": code,
                "gpu": gpu,
                "wall_seconds": elapsed,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[{'DONE' if code == 0 else 'FAIL'}] GPU{gpu} {job_key} {elapsed:.1f}s", flush=True)
            if code != 0:
                raise RuntimeError(f"Worker failed: {job_key}; inspect logs")
            completed.append(gpu)
        for gpu in completed:
            del running[gpu]
            free_gpus.append(gpu)
        if running and not completed:
            time.sleep(2.0)

    cubes = [str(collate_scenario(args, scenario, frequencies).resolve()) for scenario in scenarios]
    manifest["completed_utc"] = utc_iso()
    manifest["truth_cubes"] = cubes
    manifest["all_jobs_complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] {manifest_path}", flush=True)
    for cube in cubes:
        print(f"[OK] {cube}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--scenario-label", default="")
    parser.add_argument("--frequency-mhz", type=float, default=75.0)
    parser.add_argument("--scenarios", default="ALL")
    parser.add_argument("--fmin-mhz", type=int, default=50)
    parser.add_argument("--fmax-mhz", type=int, default=100)
    parser.add_argument("--gpus", default="0,1,2")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--no-gpus", action="store_true")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--nside", type=int, default=64)
    parser.add_argument(
        "--sky-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT / "sky/gsm2016_equatorial_nside64",
    )
    parser.add_argument(
        "--uniform-map",
        type=Path,
        default=DEFAULT_DATA_ROOT
        / "sky/gsm2016_equatorial_nside64/uniform_1K_equatorial_nside64.fits",
    )
    parser.add_argument("--telescope-dir", type=Path, default=DEFAULT_TELESCOPE)
    parser.add_argument("--beam-vis", type=Path, default=DEFAULT_BEAM_VIS)
    parser.add_argument("--thermal-npz", type=Path, default=DEFAULT_THERMAL)
    parser.add_argument("--start-utc", default="2025-08-01 00:00:00")
    parser.add_argument("--num-times", type=int, default=360)
    parser.add_argument("--observation-length-sec", type=float, default=86400.0)
    parser.add_argument("--integration-sec", type=float, default=240.0)
    parser.add_argument("--rho-max", type=float, default=1.0)
    parser.add_argument("--max-sources-per-chunk", type=int, default=8192)
    parser.add_argument("--max-times-per-block", type=int, default=4)
    parser.add_argument("--write-vis-spotcheck", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.worker:
        worker(args)
    else:
        manager(args)


if __name__ == "__main__":
    main()

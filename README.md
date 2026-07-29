# SKA-Low Global 21-cm Analysis

Python programs for simulating and analysing global 21-cm signal recovery with
SKA-Low short-spacing interferometry.

The repository includes the analysis scripts, simulation settings, tests,
compact signal and noise inputs, and a reduced visibility product for running
the main fits. Large OSKAR visibility files and intermediate Monte Carlo
products are not included.

## Contents

- `code/`: simulation, reduction, fitting, validation, and plotting programs.
- `configs/`: analysis settings and a path template.
- `data/`: compact inputs and the reduced temperature data.
- `reference_results/`: summary tables from the main analysis.
- `tests/`: lightweight code tests.

## Environment

The analysis used Python 3.12 and OSKAR 2.11.1.
OSKAR is needed only to regenerate visibility products and must be installed
separately from an [official OSKAR release](https://github.com/OxfordSKA/OSKAR/releases).

```bash
conda env create -f environment.yml
conda activate ska-low-global-21cm
python -m pytest -q
```

Alternatively, install the Python dependencies with
`python -m pip install -r requirements.txt`.

The included signal products can be used directly. Regenerating the
Globalemu template suite and population requires a separate environment
installed from `requirements-globalemu.txt`.

## Example

```bash
python code/scripts/run_matched_validation_v3.py \
  --components-npz data/reduced/reduced_components_rho1p00.npz \
  --template-dir data/eor_templates \
  --out-root work/matched \
  --overwrite
```

The simulation settings used for the 50--100 MHz analysis are listed in
`configs/analysis.yml`.

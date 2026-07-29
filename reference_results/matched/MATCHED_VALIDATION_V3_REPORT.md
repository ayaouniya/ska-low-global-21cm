# Matched extraction validation v3: representative EoR template suite

## Scope

This rerun replaces the previous single Globalemu example, whose absorption minimum was outside the fitted band, with four explicitly documented in-band templates. It is an exact matched-model validation, not a signal-shape mismatch claim.

## Fixed configuration

- Reduced components: `data/reduced/reduced_components_rho1p00.npz`
- Frequency: 50--100 MHz, 51 channels
- Time and polarisation: 360 samples, XX and YY kept separate
- Baseline cut: rho_max = 1
- Foreground model: M0, one global GSM2016 amplitude
- Thermal covariance: diagonal reduced-temperature covariance inherited from the validated visibility compression
- Monte Carlo: 10000 paired noise realizations, seeds 1001--11000
- Solver: column-scaled, noise-whitened SVD
- No noisy `.vis` files were generated

## Template and recovery summary

| Template | Family | trough (MHz) | depth (mK) | mean A_hat | std A_hat | sigma_A | mean pull | std pull | cov. 68% | cov. 95% | mean chi2_red | corr(A,FG) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| edges_lowband | flattened_gaussian | 78.30 | -520.00 | 1.0000021 | 0.0004594 | 0.0004567 | 0.0046 | 1.0060 | 0.6812 | 0.9481 | 1.000019 | 0.5454 |
| globalemu_standard | globalemu_T_release | 73.60 | -149.72 | 1.0000111 | 0.0023915 | 0.0023876 | 0.0047 | 1.0016 | 0.6800 | 0.9491 | 1.000019 | 0.8678 |
| globalemu_moderate | globalemu_T_release | 77.60 | -100.02 | 1.0000084 | 0.0031095 | 0.0031145 | 0.0027 | 0.9984 | 0.6801 | 0.9509 | 1.000019 | 0.8738 |
| globalemu_shallow | globalemu_T_release | 79.80 | -51.05 | 1.0000315 | 0.0038128 | 0.0037724 | 0.0083 | 1.0107 | 0.6709 | 0.9471 | 1.000018 | 0.0958 |


All exact no-noise tests recover A=0 or A=1 with maximum absolute bias below 1e-8. The null and injected ensembles use the same noise realization for each seed; under the exact linear model their amplitude errors and chi-square values therefore differ only by the injected unit amplitude.

Automated checks passed: **True**.

## Outputs

- Aggregate table: `reference_results/matched/matched_validation_aggregate.csv`
- New runs are written below the directory passed with `--out-root`.

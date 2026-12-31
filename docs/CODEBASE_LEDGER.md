# Codebase Ledger — `psychscale-rs`

## Architecture & Module Map
Workspace root: `Cargo.toml` (`edition = "2024"`, `[profile.release]` with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). Zero external crate dependencies across both crates.

- `crates/psychscale-core/src/`
  - `lib.rs` — Public API re-exports.
  - `error.rs` — `PsychError` enum (`InvalidDimensions`, `InvalidParameter`, `NonFiniteData`, `ZeroVariance`, `SingularMatrix`, `ConvergenceFailure`).
  - `linalg.rs` — Row-major `Matrix`, 4-way unrolled `dot_slice`, 4×4 register-blocked `syrk_rows_into`, zero-allocation EISPACK `tred1`+`tql1` (`sym_eigenvalues_only_into` with slice-split non-aliasing Householder updates), full `tred2`+`tql2` (`sym_eigen_desc`), Cholesky inverse + log-det, LU solve/inverse, eigendecomposition pseudoinverse & symmetric matrix square root, one-sided Jacobi SVD polar projection (`polar_orthogonal`).
  - `stats.rs` — Cody rational `erfc_exact`, `norm_pdf`, `norm_cdf`, Acklam+Halley `norm_inv`, Genz (2004) / Drezner-Wesolowsky (1990) 20-pt Gauss-Legendre `bvn_cdf`, shared-$\rho$ precomputed `bvn_cdf_pdf_grid`, Lanczos `ln_gamma`, incomplete gamma `gamma_q` / `chi2_sf`, Lentz incomplete beta `beta_inc` / `f_cdf` / `f_sf` / safeguarded Newton-bisection `f_inv`, `Xoshiro256++` + Marsaglia polar normal + Marsaglia-Tsang Gamma/Chi PRNG (`Rng`).
  - `correlation.rs` — `covariance_matrix`, `pearson_correlation`, `spearman_correlation` (exact average-rank ties), Olsson (1979) two-step `polychoric_correlation` & `polychoric_from_table` (Plackett Fisher scoring + monotone backtracking line search), `smooth_correlation` (eigenvalue floor + unit-diagonal projection).
  - `adequacy.rs` — `kmo` (overall, Kaiser rating, per-item anti-image MSA, anti-image cov/corr) and `bartlett_sphericity`.
  - `retention.rs` — `horn_parallel_analysis` & `horn_parallel_from_corr` (`ParametricWishart` exact Bartlett decomposition $O(p^3)$ and `Permutation` Buja-Eyuboglu column shuffles; PCA and SMC-reduced FA targets) and `velicer_map` (1976 $\text{MAP}_2$ & 2000 $\text{MAP}_4$).
  - `efa.rs` — `efa_from_corr` supporting `Pca`, `Paf`, `Ml`, `Uls`, and `Gls`; box-constrained L-BFGS (`lbfgs_box`) with analytical profiled gradients (`ml_objective_and_grad`, `uls_objective_and_grad`, `gls_objective_and_grad`), Heywood-case diagnostics (`Boundary`, `UltraHeywood`), Hofmann complexity, RMSR, fit off-diagonal, $\chi^2$, TLI, RMSEA, and BIC.
  - `rotation.rs` — `rotate_loadings` implementing Jennrich (2001) Orthogonal GPA (`Varimax`, `Quartimax`, `Equamax`), Jennrich (2002) Oblique GPA (`DirectOblimin`, multi-start `Geomin`), and `Promax` (Hendrickson & White 1964), with optional Kaiser row normalization and canonical factor ordering/sign alignment.
  - `scores.rs` — `factor_scores` (`Regression`, `Bartlett`, `AndersonRubin`) + Grice (2001) determinacy.
  - `reliability.rs` — `cronbach_alpha` (raw/std, item-deleted table, exact Feldt 1965 CI), `mcdonald_omega_from_corr` (Schmid-Leiman 1957 $\omega_h$ and $\omega_t$), `guttman_lambdas` / `guttman_lambdas_from_cov` ($\lambda_1 \dots \lambda_6$ with branchless Gray-code exact $\lambda_4$ for $k \le 20$), `icc_all` (all 6 Shrout-Fleiss / McGraw-Wong forms + McGraw-Wong Table 7 Satterthwaite CIs), `fleiss_kappa_from_counts` / `fleiss_kappa_from_ratings` (with Fleiss-Nee-Landis SE), and `krippendorff_alpha` (Nominal, Ordinal, Interval, Ratio with missing values).
- `crates/psychscale-cli/src/`
  - `main.rs` — Zero-dependency CSV/JSON CLI (`corr`, `adequacy`, `parallel`, `map`, `efa`, `reliability`, `icc`, `krippendorff`, `fleiss`).
  - `bench.rs` — Dedicated in-process kernel benchmark binary (`psychscale-bench`).
- `benchmarks/`
  - `reference.c` — Equivalent Clang `-O3` C99 reference benchmark.
  - `check.py` — Cross-implementation numerical parity verifier, CLI vs. SciPy verifier, and `results.json` generator.
  - `results.json` — Real same-host measured benchmark receipts.
- `scripts/verify.sh` — Executable local CI gate (zero hosted GitHub Actions CI).

## Verified Mathematical Invariants & Test Receipts
Verified by `scripts/verify.sh` (exit 0 on Apple M4, `rustc 1.101.0`, `Apple clang 21.0.0`, `Python 3.13.3 / NumPy 2.2.6 / SciPy 1.15.3`):
1. **Linear algebra & special functions** (`cargo test --release`, 5 unit tests): `sym_eigen_desc` satisfies $\|AV - V\Lambda\|_\infty < 10^{-12}$ and $\|V^T V - I\|_\infty < 10^{-12}$; `sym_eigenvalues_only_into` matches full eigendecomposition to $< 10^{-12}$; `bvn_cdf(0, 0; \rho)` matches Sheppard's exact $\frac{1}{4} + \frac{\arcsin\rho}{2\pi}$ to $< 10^{-13}$ for $|\rho| \le 0.999$; `norm_inv(norm_cdf(x))` round-trips to $< 10^{-13}$; `f_inv` and `chi2_sf` match exact quantiles to $< 10^{-10}$.
2. **Analytical EFA gradients** (`tests/psychometrics.rs`, 8 integration tests): `ml_objective_and_grad`, `uls_objective_and_grad`, and `gls_objective_and_grad` verified against central finite differences to $< 10^{-6}$.
3. **Rotation & factor score invariants**: All 6 rotations preserve reproduced common correlations $L \Phi L^T = \Lambda_0 \Lambda_0^T$ to $< 10^{-8}$; Anderson-Rubin factor scores satisfy exact orthogonality $\|\operatorname{Corr}(\hat{F}) - I_m\|_\infty < 10^{-10}$.
4. **Published textbook benchmarks**:
   - Shrout & Fleiss (1979, Table 2) 6×4 ratings: all 6 ICC forms match exact values (`0.165742`, `0.289764`, `0.714841`, `0.442797`, `0.620051`, `0.909316`) to $< 10^{-12}$.
   - Fleiss (1971) 10×5 counts: $P_{\text{obs}} = 0.378022$, $P_e = 0.212755$, $\kappa = 0.209931$ to $< 10^{-10}$.
   - Guttman identities: $\lambda_3 = \alpha_{\text{raw}}$ to $< 10^{-12}$, $\lambda_1 < \lambda_3 \le \lambda_2 \le \lambda_4$.
   - Krippendorff (2011) missing-data 12-unit table: correctly skips single-coded units (`n_pairable_units = 10`) across Nominal, Ordinal, Interval, and Ratio levels.
5. **Cross-implementation benchmark checksum parity** (`benchmarks/check.py`):
   - `polychoric_50x2000`: Rust `12.24 ms` vs C `-O3` `34.18 ms` (`2.79x`) vs Python/SciPy `162.49 ms` (`13.27x`), `diff_C = 6.26e-08`, `diff_Py = 4.10e-07`.
   - `parallel_60x1000_2000iter`: Rust `235.91 ms` vs C `-O3` `230.83 ms` (`0.98x`) vs NumPy `240.36 ms` (`1.02x`), `diff_C = 0.0`.
   - `efa_pipeline_80x2000`: Rust `6.75 ms` vs C `-O3` `7.30 ms` (`1.08x`) vs NumPy/Accelerate `4.35 ms`, `diff_C = 0.0`, `diff_Py = 1.28e-13`.
   - `reliability_suite_20x2000`: Rust `2.46 ms` vs C `-O3` `3.02 ms` (`1.22x`) vs NumPy/SciPy `257.57 ms` (`104.62x`), `diff_C = 0.0`, `diff_Py = 4.46e-13`.

# Codebase Ledger — `psychscale-rs` (SOTA v2)

## Architecture & Module Map
Workspace root: `Cargo.toml` (`edition = "2024"`, `[profile.release]` with `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`). Zero external crate dependencies across both crates; parallelism uses Rust standard library `std::thread::scope` (controlled via `PSYCHSCALE_THREADS`, defaulting to `available_parallelism().clamp(1, 16)`).

- `data/` (1.09 MB total, 5 canonical real public datasets + `MANIFEST.md` with SHA-256 checksums)
  - `sipp1991_401k.csv` — SIPP 1991 401(k) household survey ($9,915 \times 14$, continuous + 7 binary indicators; also expanded deterministically to $200,000 \times 14$ for large-scale stress benchmarks).
  - `nlsw88.csv` — NLSW 1988 exported from StataNow 19.5 SE `sysuse nlsw88` ($2,246 \times 17$, 412 real missing values).
  - `harman74_cor.csv` — Holzinger & Swineford (1939) / Harman (1976) 24 Psychological Ability Tests correlation matrix ($24 \times 24, N = 145$).
  - `us_judge_ratings.csv` — New Haven Register (1977) US Superior Court Judge ratings ($43 \times 12$).
  - `cms_hcris_fy2024_sth.csv` — CMS HCRIS FY2024 short-term acute care hospitals ($2,977 \times 18$, mixed quoted strings + numeric columns).
- `crates/psychscale-core/src/`
  - `lib.rs` — Public API re-exports.
  - `error.rs` — `PsychError` enum (`InvalidDimensions`, `InvalidParameter`, `NonFiniteData`, `ZeroVariance`, `SingularMatrix`, `ConvergenceFailure`).
  - `data.rs` — Native RFC-4180 CSV & JSON `DataTable` ingestion, `--cols` column selection by name/index, Stata/R/SPSS missing-token detection (`NA`, `NaN`, `null`, blank, `.`, `.a`–`.z`), `MissingHandling::{Listwise, Pairwise}`, `filter_listwise`, and `MissingSummary`.
  - `linalg.rs` — Row-major `Matrix`, `num_threads()`, 4-way unrolled `dot_slice`, cache-blocked parallel 4×4 `syrk_rows_into`, zero-allocation EISPACK `tred1`+`tql1` (`sym_eigenvalues_only_into`), full `tred2`+`tql2` (`sym_eigen_desc`), Cholesky inverse + log-det, LU solve/inverse, eigendecomposition pseudoinverse & symmetric matrix square root, one-sided Jacobi SVD (`svd_thin`, `svd_pinv`, `matrix_rank`), column-pivoted Householder QR (`pivoted_qr`, `pivoted_qr_solve_ls`), and polar projection (`polar_orthogonal`).
  - `stats.rs` — Cody rational `erfc_exact`, `norm_pdf`, `norm_cdf`, Acklam+Halley `norm_inv`, Genz (2004) 20-pt Gauss-Legendre `bvn_cdf` & shared-$\rho$ `bvn_cdf_pdf_grid`, Lanczos `ln_gamma`, `gamma_q` / `chi2_sf`, Lentz `beta_inc` / `f_cdf` / `f_sf` / safeguarded Newton-bisection `f_inv`, and `Xoshiro256++` + Marsaglia-Tsang Gamma/Chi PRNG (`Rng`).
  - `correlation.rs` — Zero-transpose L1-resident parallel `means_and_covariance` (fused finiteness check + tuned thread threshold), `corr_from_covariance`, `covariance_matrix`, `pearson_correlation`, parallel `spearman_correlation`, work-stealing parallel Olsson (1979) two-step `polychoric_correlation` & `polychoric_from_table`, `smooth_correlation`, and missing-data variants (`covariance_matrix_missing`, `pearson_correlation_missing`, `spearman_correlation_missing`, `polychoric_correlation_missing`).
  - `adequacy.rs` — `kmo` (overall, Kaiser rating, per-item anti-image MSA, anti-image cov/corr, pseudoinverse flag) and `bartlett_sphericity` (with singular/rank-deficient positive-eigenvalue fallback reporting `is_singular` and `effective_rank`).
  - `retention.rs` — Parallel `horn_parallel_analysis` & `horn_parallel_from_corr` (exact Bartlett-Wishart $O(p^3)$ and Buja-Eyuboglu permutation; deterministic per-iteration seeding across thread counts) and `velicer_map` ($\text{MAP}_2$ & $\text{MAP}_4$).
  - `efa.rs` — `efa_from_corr` (`Pca`, `Paf`, `Ml`, `Uls`, `Gls`), box-constrained L-BFGS with analytical profiled gradients, rank-revealing `squared_multiple_correlations`, Heywood diagnostics, Hofmann complexity, RMSR, fit off-diagonal, $\chi^2$, TLI, CFI, RMSEA, and BIC.
  - `rotation.rs` — `rotate_loadings`: zero-allocation Kaiser planar Givens `Varimax`, Jennrich (2001) Orthogonal GPA (`Quartimax`, `Equamax`), Jennrich (2002) Oblique GPA (`DirectOblimin`, multi-start `Geomin`), and `Promax`.
  - `scores.rs` — `factor_scores` (`Regression`, `Bartlett`, `AndersonRubin`) + Grice (2001) determinacy.
  - `reliability.rs` — `cronbach_alpha` & `cronbach_alpha_from_cov` & `cronbach_alpha_missing` (raw/std, item-deleted diagnostics, exact Feldt 1965 CI), parallel `bootstrap_cronbach_alpha` (percentile + BC CI), `mcdonald_omega_from_corr` / `mcdonald_omega_from_data` / `bootstrap_omega` (Schmid-Leiman 1957), `guttman_lambdas` / `guttman_lambdas_from_cov` (parallel Gray-code exact $\lambda_4$ for $k \le 20$), parallel `icc_all` & `icc_all_missing` (all 6 Shrout-Fleiss / McGraw-Wong forms + Satterthwaite CIs), `fleiss_kappa_from_counts` / `fleiss_kappa_from_ratings`, and `krippendorff_alpha`.
- `crates/psychscale-cli/src/`
  - `main.rs` — Zero-dependency CSV/JSON CLI supporting `--cols`, `--missing listwise|pairwise`, `--corr-matrix`, `--n-obs`, and `--bootstrap`.
  - `bench.rs` — Dedicated in-process 7-workload real-data & scale benchmark binary (`psychscale-bench`).
- `benchmarks/`
  - `reference.c` — Symmetric `clang -O3 -mcpu=native` C99 reference across all 7 workloads.
  - `bench_r.R` — Actual R 4.6.2 benchmark (`stats::factanal`, `stats::cor`, `stats::varimax`, `data.table`).
  - `bench_stata.do` — Actual StataNow 19.5 SE benchmark (`factormat`, `factor ..., ipf`, `estat kmo`, `rotate, varimax kaiser`, `alpha`).
  - `check.py` — 5-engine orchestrator, `<= 1e-10` scalar parity verifier, real-data CLI verifier, and `results.json` generator.
  - `results.json` — Real same-host 5-engine measured receipts & dataset SHA-256 checksums.
- `scripts/verify.sh` — Executable local CI gate (zero hosted GitHub Actions CI, zero tracked runner junk).

## Verified Mathematical Invariants & 5-Engine Receipts
Verified by `./scripts/verify.sh` (exit 0 on Apple M4, 10-core arm64, `rustc 1.101.0`, `Apple clang 21.0.0 -O3 -mcpu=native`, `Python 3.12.13 / NumPy 2.6.0 / SciPy 1.18.1 / Pandas 3.1.2`, `R 4.6.2`, `StataNow 19.5 SE`):
1. **Unit & integration suite** (`cargo test --release`, 17 tests: 7 unit + 10 integration):
   - Eigendecomposition, Cholesky/LU, pivoted QR rank-deficiency LS, SVD Moore-Penrose pseudoinverse ($A A^+ A = A$), singular-matrix Bartlett & KMO guards, special functions, analytical ML/ULS/GLS gradients vs. finite differences, rotation correlation invariance, Anderson-Rubin orthogonality, Heywood detection, Shrout-Fleiss (1979) Table 2 ICCs, Fleiss (1971) $\kappa$, Krippendorff (2011) missing-data $\alpha$, and end-to-end real-data verification on all 5 datasets in `data/`.
2. **5-Engine Scalar Parity (`benchmarks/results.json`)**:
   - `harman74_kmo = 0.881333502410017`: `diff_Py = 4.44e-16`, `diff_R = 0.0`, `diff_Stata = 0.0`.
   - `harman74_ml_chi2 = 226.683844723261`: `diff_Py = 2.16e-11`, `diff_R = 5.16e-08` (vs. `stats::factanal`).
   - `sipp1991_kmo = 0.703564828032111`, `alpha_raw = 0.653678482571108`, `alpha_std = 0.756827866555298`: max diff across Python, R, and StataNow 19.5 SE $\le 7.99 \times 10^{-15}$.
   - `nlsw88` missing-data listwise ($N = 2,225$): `kmo`, `alpha_raw`, `alpha_std` match Python, R, and StataNow 19.5 SE (`casewise`) to $\le 6.99 \times 10^{-15}$.
   - `sipp200k` ($200,000 \times 14$): `kmo` and `alpha_raw` match Python, R, and StataNow 19.5 SE to $\le 1.31 \times 10^{-13}$.
3. **5-Engine Performance Highlights (`benchmarks/results.json`)**:
   - `sipp1991_scale_200kx14`: Rust **5.58 ms** vs. Clang `-O3 -mcpu=native` 9.70 ms (**1.74×**) vs. Python/SciPy 10.56 ms (**1.89×**) vs. R 4.6.2 62.21 ms (**11.14×**) vs. StataNow 19.5 SE 949.0 ms compute (**170.0×**) / 1,881.7 ms wall (**337.1×**).
   - `polychoric_50x2000`: Rust **4.60 ms** vs. Clang `-O3 -mcpu=native` 34.77 ms (**7.57×**) vs. Python/SciPy 135.66 ms (**29.52×**) vs. R 4.6.2 219.91 ms (**47.85×**).
   - `parallel_60x1000_2000iter`: Rust **51.17 ms** vs. Clang `-O3 -mcpu=native` 222.76 ms (**4.35×**) vs. Python/NumPy 241.19 ms (**4.71×**) vs. R 4.6.2 326.84 ms (**6.39×**), `diff_C = 0.0`.

# psychscale-rs

Pure-Rust Classical Test Theory (CTT), Exploratory Factor Analysis (EFA), and Inter-Rater Reliability engine replacing IBM SPSS `FACTOR` / `RELIABILITY` and R `psych` — with zero external crate dependencies.

## Implemented Methods

### Correlation Matrices (`psychscale_core::correlation`)
- **Pearson** product-moment correlation (`pearson_correlation`) via transposed contiguous standardization and a 4×4 register-blocked symmetric cross-product (`syrk_rows_into`).
- **Spearman** rank correlation (`spearman_correlation`) with exact average-rank tie handling.
- **Olsson (1979) two-step Polychoric & Tetrachoric MLE** (`polychoric_correlation`, `polychoric_from_table`):
  - Step 1: Marginal cumulative normal thresholds $\tau_{j,r} = \Phi^{-1}(F_{j,r})$ via Acklam + Halley refinement.
  - Step 2: Maximum likelihood estimation of latent $\rho \in (-1, 1)$ via Plackett's identity ($\partial \Phi_2/\partial \rho = \phi_2$) and monotone Fisher-scoring updates with a shared-$\rho$ 20-point Gauss-Legendre Genz (2004) / Drezner-Wesolowsky (1990) bivariate normal CDF grid.
  - Includes eigenvalue-floor correlation smoothing (`smooth_correlation`, matching `psych::cor.smooth`) for non-positive-definite raw polychoric matrices.

### Sampling Adequacy & Factor Retention (`adequacy`, `retention`)
- **Kaiser-Meyer-Olkin (KMO)** overall statistic, Kaiser qualitative rating, per-item anti-image Measure of Sampling Adequacy (MSA), anti-image covariance, and anti-image correlation matrices (`kmo`).
- **Bartlett's (1950) Test of Sphericity**: $\chi^2 = -(N - 1 - (2p + 5)/6)\ln|R|$, $\text{df} = p(p-1)/2$, exact upper-tail chi-square $p$-value (`bartlett_sphericity`).
- **Horn's (1965) Parallel Analysis** (`horn_parallel_analysis`, `horn_parallel_from_corr`):
  - **Parametric Wishart** mode: exact Bartlett decomposition of $W_p(N-1, I_p)$ ($O(p^3)$ per draw independent of $N$) using `Xoshiro256++` + Marsaglia-Tsang Gamma/Chi draws and zero-allocation EISPACK `tred1`/`tql1` eigenvalues-only Householder-QL.
  - **Permutation** mode: Buja & Eyuboglu (1992) column-wise Fisher-Yates permutation preserving exact empirical Likert item marginals.
  - Supports both PCA (full $R$) and Common Factor Analysis (SMC-reduced $R$) targets, reporting mean and configurable percentile thresholds (default 95th).
- **Velicer's (1976) MAP & Revised MAP (Velicer, Eaton & Fava 2000)** (`velicer_map`): incremental residualization across $m = 0 \dots p-1$ for squared ($\text{MAP}_2$) and fourth-power ($\text{MAP}_4$) average partial correlations.

### EFA Extraction, Rotations & Factor Scores (`efa`, `rotation`, `scores`)
- **Extractors** (`efa_from_corr`):
  - **PCA** (Principal Components Analysis)
  - **PAF** (Principal Axis Factoring with SMC communality initialization and convergence diagnostics)
  - **ML** (Jöreskog 1967 profiled Maximum Likelihood over uniquenesses $\psi \in [\epsilon, 1]^p$ via box-constrained L-BFGS and analytical gradient $\partial F_{ML}/\partial \psi_i = (\psi_i + h_i^2 - r_{ii})/\psi_i^2$)
  - **ULS / Minres** (Harman & Jones 1966 / Jöreskog 1977 profiled Unweighted Least Squares via box-constrained L-BFGS and analytical gradient $\partial F_{ULS}/\partial \psi_i = \psi_i + h_i^2 - r_{ii}$)
  - **GLS** (Jöreskog & Goldberger 1972 Generalized Least Squares via profiled $R^{-1/2}\Psi R^{-1/2}$ eigensystem and analytical gradient)
  - **Heywood-case diagnostics** (`HeywoodSeverity::Boundary` and `HeywoodSeverity::UltraHeywood`), Hofmann item complexity, RMSR, off-diagonal fit, and (for ML/GLS with `n_obs`) Bartlett-corrected $\chi^2$, $\text{df}$, $p$-value, TLI, RMSEA, and BIC.
- **Rotations** (`rotate_loadings`):
  - **Orthogonal GPA (Jennrich 2001)** over $O(m)$ with exact Jacobi polar projection and optional Kaiser row normalization: **Varimax** ($\gamma = 1$), **Quartimax** ($\gamma = 0$), **Equamax** ($\gamma = m/2$).
  - **Oblique GPA (Jennrich 2002)** over $\mathcal{O}\mathcal{B}(m)$: **Direct Oblimin** (Jennrich & Sampson 1966, configurable $\gamma$, default $\gamma = 0$) and multi-start **Geomin** (Yates 1987; Browne 2001, default $\epsilon = 0.01$).
  - **Promax** (Hendrickson & White 1964, configurable power $\kappa$, default $\kappa = 4$).
- **Factor Scores** (`factor_scores`): **Thurstone Regression** ($W = R^{-1} S$), **Bartlett WLS** ($W = \Psi^{-1}\Lambda(\Lambda^T\Psi^{-1}\Lambda)^{-1}$), and **Anderson-Rubin** exact orthogonal scores ($W^T R W = I_m$), plus Grice (2001) factor score determinacy.

### Reliability, ICC & Inter-Rater Agreement (`reliability`)
- **Cronbach's $\alpha$** (`cronbach_alpha`): raw and standardized $\alpha$, exact **Feldt (1965)** $F$-distribution confidence intervals, and full per-item-deleted diagnostics (mean, SD, scale mean/variance if deleted, raw & corrected item-total $r$, SMC, raw & standardized $\alpha$ if deleted).
- **McDonald's $\omega_t$ & hierarchical $\omega_h$** (`mcdonald_omega_from_corr`): Schmid-Leiman (1957) bifactor orthogonalization from primary oblique ULS/Oblimin extraction, reporting $\omega_h$, $\omega_t$, $\omega_{\text{asymptotic}} = \omega_h/\omega_t$, model-implied $\omega_t$, and general/group loading matrices.
- **Guttman's $\lambda_1 \dots \lambda_6$** (`guttman_lambdas`, `guttman_lambdas_from_cov`): exact branchless Gray-code enumeration of all $2^{k-1}-1$ bipartitions for $\lambda_4$ when $k \le 20$ (multi-start local search for $k > 20$).
- **All 6 Shrout-Fleiss (1979) / McGraw-Wong (1996) ICC forms** (`icc_all`): `ICC(1,1)`, `ICC(1,k)`, `ICC(2,1)/ICC(A,1)`, `ICC(2,k)/ICC(A,k)`, `ICC(3,1)/ICC(C,1)`, and `ICC(3,k)/ICC(C,k)` with exact $F$-tests, $p$-values, and McGraw-Wong (1996 Table 7) Satterthwaite confidence intervals.
- **Fleiss's $\kappa$** (`fleiss_kappa_from_counts`, `fleiss_kappa_from_ratings`): overall $\kappa$, $\bar{P}$, $\bar{P}_e$, Fleiss-Nee-Landis (1979) null standard error, $z$, $p$-value, and per-category $\kappa_j$.
- **Krippendorff's $\alpha$** (`krippendorff_alpha`): full support for missing ratings (`Option<f64>`), variable coders per unit, and all 4 measurement levels (**Nominal**, **Ordinal**, **Interval**, **Ratio**).

## Benchmarks

Measured in-process (zero CLI spawn overhead) on **Apple M4 (10-core arm64, macOS Darwin 25.6.0)** with `rustc 1.101.0` (`opt-level = 3, lto = "fat", codegen-units = 1`), `Apple clang 21.0.0 -O3`, and `Python 3.13.3 / NumPy 2.2.6 / SciPy 1.15.3`. Medians over 9 timed runs (Rust & C) and 7 timed runs (Python) after warmup, directly from [`benchmarks/results.json`](benchmarks/results.json):

| Workload | Rust Median | Clang `-O3` C99 | Python / NumPy / SciPy | vs. C `-O3` | vs. Python/SciPy | Max Checksum Diff (Rust vs. C / Py) |
|---|---:|---:|---:|---:|---:|---|
| `polychoric_50x2000` (50 Likert items, $N=2000$, 1,225 pairs) | **12.24 ms** | 34.18 ms | 162.49 ms | **2.79×** | **13.27×** | `6.26e-08` / `4.10e-07` |
| `parallel_60x1000_2000iter` (Horn PA, $p=60, N=1000$, 2,000 draws) | **235.91 ms** | 230.83 ms | 240.36 ms | **0.98×** | **1.02×** | `0.00e+00` / `2.65e-03`* |
| `efa_pipeline_80x2000` (Pearson + KMO + Bartlett + MAP + PAF $m=5$ + Oblimin) | **6.75 ms** | 7.30 ms | 4.35 ms | **1.08×** | **0.64×**† | `0.00e+00` / `1.28e-13` |
| `reliability_suite_20x2000` ($\alpha$ + Feldt CI + exact $2^{19}-1$ $\lambda_4$ + $\lambda_{1..6}$ + ICC) | **2.46 ms** | 3.02 ms | 257.57 ms | **1.22×** | **104.62×** | `0.00e+00` / `4.46e-13` |

\* For `parallel_60x1000_2000iter`, Rust and C share the identical `Xoshiro256++` stream (`diff = 0.0`), while Python uses idiomatic vectorized NumPy `default_rng` (Monte Carlo sampling variance across 2,000 draws on the sum of 180 eigenvalues = `2.65e-3`).  
† On `efa_pipeline_80x2000`, Apple's Accelerate framework offloads `np.corrcoef` and `np.linalg.eigh` to the M4 AMX matrix coprocessor; pure-Rust `psychscale-core` uses portable zero-dependency code with no vendor BLAS linkage and outperforms Clang `-O3` C99 (`1.08×`).

## Usage

### Library (`psychscale-core`)
```rust
use psychscale_core::*;

fn analyze(data: &Matrix) -> Result<()> {
    let poly = polychoric_correlation(data, PolychoricOptions {
        smooth_non_pd: true,
        ..PolychoricOptions::default()
    })?;
    let kmo_res = kmo(&poly.correlation)?;
    let bart = bartlett_sphericity(&poly.correlation, data.nrows)?;
    let map = velicer_map(&poly.correlation)?;
    let pa = horn_parallel_analysis(data, ParallelOptions::default())?;

    let efa = efa_from_corr(&poly.correlation, EfaOptions {
        n_factors: pa.n_retain_percentile.max(1),
        extraction: ExtractionMethod::Ml,
        rotation: RotationMethod::DirectOblimin { gamma: 0.0 },
        n_obs: Some(data.nrows),
        ..EfaOptions::default()
    })?;
    let scores = factor_scores(data, &poly.correlation, &efa, ScoreMethod::AndersonRubin)?;
    let alpha = cronbach_alpha(data, 0.95)?;
    let omega = mcdonald_omega_from_corr(&poly.correlation, OmegaOptions::default())?;
    let lambdas = guttman_lambdas(data)?;
    println!("KMO={:.3}, Bartlett p={:.2e}, MAP2={}, alpha={:.3}, omega_h={:.3}, lambda4={:.3}, det={:?}",
        kmo_res.overall, bart.p_value, map.n_factors_map2, alpha.raw_alpha, omega.omega_h, lambdas.lambda_4, scores.determinacy);
    Ok(())
}
```

### CLI (`psychscale`)
```bash
cargo build --release
./target/release/psychscale corr items.csv --method polychoric --smooth
./target/release/psychscale adequacy items.csv --corr polychoric
./target/release/psychscale parallel items.csv --iter 2000 --mode wishart --target fa
./target/release/psychscale map items.csv
./target/release/psychscale efa items.csv --factors 3 --method ml --rotate oblimin
./target/release/psychscale reliability items.csv --omega-factors 3 --conf 0.95
./target/release/psychscale icc ratings.csv --conf 0.95
./target/release/psychscale krippendorff coder_matrix.csv --level ordinal
./target/release/psychscale fleiss categorical_ratings.csv
```

### Local Verification & Benchmarks
All CI runs 100% locally (zero GitHub Actions hosted minutes):
```bash
./scripts/verify.sh
```
This runs `cargo test --release`, compiles `benchmarks/reference.c` with Clang `-O3`, verifies numerical parity across Rust, C99, and Python/NumPy/SciPy, validates CLI outputs against SciPy, checks zero hosted CI workflows, and regenerates `benchmarks/results.json`.

## Limitations
- **Missing data**: Correlation matrices, EFA, Cronbach's $\alpha$, and ICC expect complete finite matrices (listwise deletion should be applied upstream); `krippendorff_alpha` natively handles arbitrary missingness (`Option<f64>` / `NA`).
- **Two-step vs. joint Olsson polychoric**: Implements Olsson (1979) two-step MLE (fixed marginal thresholds, matching SPSS macros and `psych::polychoric` default), not simultaneous threshold+correlation joint MLE.
- **Guttman $\lambda_4$ for $k > 20$**: Exhaustive exact enumeration runs for $k \le 20$ (`lambda_4_exact = true`); for $k > 20$, 64-start greedy 1-flip local search is used (`lambda_4_exact = false`).
- **Single-threaded core kernels**: All benchmarks and library routines execute single-threaded with zero external dependencies (no Rayon or vendor BLAS/LAPACK linkage); on very large dense $p \ge 300$ eigendecompositions, vendor BLAS/AMX will outperform pure-Rust `tred2`/`tql2`.

## License
MIT

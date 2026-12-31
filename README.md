# psychscale-rs

Pure-Rust Classical Test Theory (CTT), Exploratory Factor Analysis (EFA), and Inter-Rater Reliability engine replacing IBM SPSS `FACTOR` / `RELIABILITY`, Stata `factor` / `alpha` / `icc`, and R `psych` — with zero external crate dependencies and zero-dependency `std::thread::scope` parallelism.

## Implemented Methods

### Native Data Ingestion & Missing-Data Handling (`psychscale_core::data`)
- **RFC-4180 CSV & JSON loaders** (`DataTable::from_csv_file`, `DataTable::from_json_file`): quoted fields, header auto-detection, `--cols` column selection by name or 0-based index (skipping string/ID columns in mixed tables), and automatic recognition of R/SPSS/Python/Stata missing tokens (`""`, `NA`, `NaN`, `null`, `.`, `.a`–`.z`).
- **Listwise & Pairwise deletion** (`MissingHandling::Listwise | Pairwise`): native missing-data variants for covariance, Pearson, Spearman, Polychoric (`*_missing`), Cronbach's $\alpha$ (`cronbach_alpha_missing`), and ICC (`icc_all_missing`).

### Correlation Matrices & Linear Algebra (`correlation`, `linalg`)
- **Cache-blocked parallel Pearson & Covariance** (`means_and_covariance`, `covariance_matrix`, `pearson_correlation`, `corr_from_covariance`): zero-transpose L1-resident row-stripe outer products for $p \le 48$ and 4×4 register-blocked parallel SYRK (`syrk_rows_into`) for $p > 48$.
- **Parallel Spearman** (`spearman_correlation`): exact average-rank tie handling parallelized across columns.
- **Parallel Olsson (1979) two-step Polychoric & Tetrachoric MLE** (`polychoric_correlation`, `polychoric_from_table`): marginal cumulative thresholds via Acklam + Halley refinement, Plackett Fisher scoring with shared-$\rho$ 20-point Gauss-Legendre Genz (2004) bivariate normal CDF grids, work-stealing across all $p(p-1)/2$ pairs, and `smooth_correlation` eigenvalue flooring.
- **Rank-deficiency guards**: column-pivoted Householder QR (`pivoted_qr`, `pivoted_qr_solve_ls`), thin one-sided Jacobi SVD (`svd_thin`, `svd_pinv`, `matrix_rank`), and spectral pseudoinverse fallback (`sym_inverse_or_pinv`).

### Sampling Adequacy & Factor Retention (`adequacy`, `retention`)
- **Kaiser-Meyer-Olkin (KMO)** overall statistic, Kaiser rating, per-item anti-image MSA, and anti-image covariance/correlation matrices (`kmo`).
- **Bartlett's (1950) Test of Sphericity** (`bartlett_sphericity`): $\chi^2$, $\text{df}$, exact upper-tail $p$-value, and floored positive-eigenvalue fallback for singular/rank-deficient matrices (`is_singular`, `effective_rank`).
- **Parallel Horn's (1965) Parallel Analysis** (`horn_parallel_analysis`, `horn_parallel_from_corr`): exact Bartlett-Wishart $W_p(N-1, I_p)$ ($O(p^3)$ per draw) and Buja-Eyuboglu (1992) column-permutation modes, PCA and SMC-reduced FA targets, deterministic per-iteration `Xoshiro256++` seeding across threads, and zero-allocation EISPACK `tred1`/`tql1`.
- **Velicer's (1976) MAP & Revised MAP (2000)** (`velicer_map`): incremental residualization for $\text{MAP}_2$ and $\text{MAP}_4$.

### EFA Extraction, Rotations & Factor Scores (`efa`, `rotation`, `scores`)
- **Extractors** (`efa_from_corr`): **PCA**, **PAF** (iterated SMC communalities), **ML** (Jöreskog 1967 profiled likelihood + box-constrained L-BFGS), **ULS / Minres**, and **GLS** (Jöreskog & Goldberger 1972). Reports Heywood-case diagnostics (`Boundary`, `UltraHeywood`), Hofmann complexity, RMSR, off-diagonal fit, Bartlett-corrected $\chi^2$, $\text{df}$, $p$-value, **TLI**, **CFI**, **RMSEA**, and **BIC**.
- **Rotations** (`rotate_loadings`): Kaiser planar Givens **Varimax**, Jennrich (2001) Orthogonal GPA (**Quartimax**, **Equamax**), Jennrich (2002) Oblique GPA (**Direct Oblimin**, multi-start **Geomin**), and **Promax** (Hendrickson & White 1964).
- **Factor Scores** (`factor_scores`): **Thurstone Regression**, **Bartlett WLS**, and **Anderson-Rubin** exact orthogonal scores ($W^T R W = I_m$) with Grice (2001) determinacy.

### Reliability, ICC & Inter-Rater Agreement (`reliability`)
- **Cronbach's $\alpha$** (`cronbach_alpha`, `cronbach_alpha_from_cov`, `bootstrap_cronbach_alpha`): raw & standardized $\alpha$, item-deleted diagnostics, exact **Feldt (1965)** $F$-distribution CIs, and parallel nonparametric percentile + bias-corrected bootstrap CIs.
- **McDonald's $\omega_t$ & hierarchical $\omega_h$** (`mcdonald_omega_from_corr`, `mcdonald_omega_from_data`, `bootstrap_omega`): Schmid-Leiman (1957) bifactor orthogonalization with parallel bootstrap CIs.
- **Guttman's $\lambda_1 \dots \lambda_6$** (`guttman_lambdas`, `guttman_lambdas_from_cov`): parallel branchless Gray-code exact enumeration of all $2^{k-1}-1$ splits for $k \le 20$ (64-start local search for $k > 20$).
- **All 6 Shrout-Fleiss (1979) / McGraw-Wong (1996) ICC forms** (`icc_all`): `ICC(1,1)`, `ICC(1,k)`, `ICC(2,1)/ICC(A,1)`, `ICC(2,k)/ICC(A,k)`, `ICC(3,1)/ICC(C,1)`, `ICC(3,k)/ICC(C,k)` with exact $F$-tests and McGraw-Wong Table 7 Satterthwaite CIs.
- **Fleiss's $\kappa$** (`fleiss_kappa_from_counts`, `fleiss_kappa_from_ratings`) and **Krippendorff's $\alpha$** (`krippendorff_alpha`: Nominal, Ordinal, Interval, Ratio with arbitrary missingness).

## Real Empirical Findings (`data/`)

All 5 canonical real public datasets are committed under [`data/`](data/MANIFEST.md) (1.09 MB total, SHA-256 verified in [`benchmarks/results.json`](benchmarks/results.json)):

| Dataset (`data/`) | Sample ($N \times p$) | Missing Cells | Key Psychometric Findings (`psychscale-rs` release binary) |
|---|---|---:|---|
| **Holzinger-Swineford / Harman (1976)** (`harman74_cor.csv`) | $145 \times 24$ (corr matrix) | 0 | KMO = **0.8813** (*Meritorious*), Bartlett $\chi^2(276) = 1545.86$, Velicer $\text{MAP}_2$ retains **4** factors ($\text{MAP}_2 = 0.0174$). 4-factor ML EFA: $\chi^2(186) = 226.68$, TLI = **0.9525**, CFI = **0.9680**, RMSEA = **0.0390**, RMSR = **0.0412**, off-diag fit = **0.9840** (0 Heywood cases). |
| **SIPP 1991 401(k) Survey** (`sipp1991_401k.csv`) | $9,915 \times 14$ | 0 | KMO = **0.7036** (*Middling*), Bartlett $\chi^2(91) = 68,193.21$, Cronbach $\alpha_{\text{raw}} = \mathbf{0.6537}$ (Feldt 95% CI `[0.6435, 0.6635]`), $\alpha_{\text{std}} = \mathbf{0.7568}$, $\omega_h = 0.4159$, $\omega_t = 0.8443$, exact Guttman $\lambda_4 = 0.8748$, $\lambda_6 = 0.9089$. On the 7 binary indicators, Olsson tetrachoric recovers $r_{\text{tet}}(\text{e401}, \text{p401}) = 0.9999$ and $r_{\text{tet}}(\text{marr}, \text{twoearn}) = 0.9708$. |
| **NLSW 1988** (`nlsw88.csv`, 6 career items) | $2,246 \to 2,225 \times 6$ | 412 (21 rows dropped) | Listwise deletion matches Stata `e(N) = 2,225` exactly. KMO = **0.6135** (*Mediocre*), Bartlett $\chi^2(15) = 1539.37$, Cronbach $\alpha_{\text{raw}} = \mathbf{0.4772}$ (Feldt 95% CI `[0.4420, 0.5095]`), $\alpha_{\text{std}} = \mathbf{0.5330}$, exact $\lambda_4 = 0.5614$. |
| **US Superior Court Judges** (`us_judge_ratings.csv`) | $43 \times 12$ | 0 | Full 12 scales: $\alpha_{\text{raw}} = \mathbf{0.9729}$ (Feldt `[0.9555, 0.9820]`, BCa boot `[0.9568, 0.9800]`), $\text{ICC}(2,1) = 0.7167$, $\text{ICC}(3,k) = 0.9729$. Item-deleted diagnostics flag `CONT` (contacts) as the sole reliability-reducing item: dropping `CONT` raises $\alpha$ to **0.9900** ($\omega_t = 0.9915$, $\lambda_6 = 0.9981$). |
| **CMS HCRIS FY2024 Hospitals** (`cms_hcris_fy2024_sth.csv`) | $2,977 \times 9$ (selected) | 0 | KMO = **0.8625** (*Meritorious*), Bartlett $\chi^2(36) = 42,514.31$. Anti-image MSA immediately isolates `wage_fte` (MSA = **0.2873**, *Unacceptable*) as orthogonal to hospital volume/scale items (`beds`, `fte`, `discharges`, `salaries`, `total_costs`, all MSA $> 0.83$). 2-factor ML/Oblimin fits 99.91% of off-diagonal correlation variance (RMSR = **0.0197**). |

## Multi-Engine Benchmarks & Numerical Parity

Measured on **Apple M4 (10-core arm64, macOS Darwin 25.6.0)** across all 5 engines on the same host:
- **Rust**: `rustc 1.101.0`, `opt-level = 3, lto = "fat", codegen-units = 1`, `-C target-cpu=native`, 10 threads via `std::thread::scope` (9 runs after 2 warmups, in-process).
- **C99**: `Apple clang 21.0.0 -O3 -mcpu=native` (9 runs after 2 warmups, in-process).
- **Python**: `Python 3.12.13 / NumPy 2.6.0 / SciPy 1.18.1 / Pandas 3.1.2` (7 runs after 1 warmup, in-process).
- **R**: `R 4.6.2` (`stats::factanal`, `stats::cor`, `stats::varimax`, `data.table`) (7 runs after 1 warmup, in-process).
- **Stata**: `StataNow 19.5 SE` (`factormat`, `factor ..., ipf/ml`, `estat kmo`, `rotate, varimax kaiser`, `alpha`), measuring BOTH `timer on 1` compute-only 7-run medians AND standalone batch wall-clock medians (3 runs).

All numbers below are pulled directly from [`benchmarks/results.json`](benchmarks/results.json):

### Compute-Only Median Latency & Speedups

| Workload | Rust | Clang `-O3 -mcpu=native` | Python / SciPy | R 4.6.2 | StataNow 19.5 SE (compute / wall) | Rust vs. C | Rust vs. Py | Rust vs. R | Rust vs. Stata (compute / wall) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sipp1991_scale_200kx14` (200k × 14 real SIPP stress, 2.8M cells) | **5.58 ms** | 9.70 ms | 10.56 ms | 62.21 ms | 949.0 ms / 1,881.7 ms | **1.74×** | **1.89×** | **11.14×** | **170.0×** / **337.1×** |
| `polychoric_50x2000` (50 Likert items, $N=2,000$, 1,225 MLE pairs) | **4.60 ms** | 34.77 ms | 135.66 ms | 219.91 ms | — | **7.57×** | **29.52×** | **47.85×** | — |
| `parallel_60x1000_2000iter` (Horn PA, $p=60, N=1,000$, 2,000 draws) | **51.17 ms** | 222.76 ms | 241.19 ms | 326.84 ms | — | **4.35×** | **4.71×** | **6.39×** | — |
| `sipp1991_tetrachoric_9915x7` (real SIPP 7 binary items, 21 pairs) | **0.57 ms** | 0.85 ms | 2.72 ms | 3.94 ms | — | **1.49×** | **4.74×** | **6.87×** | — |
| `sipp1991_efa_reliability_9915x14` (real SIPP full EFA + CTT + ICC) | **1.12 ms** | 0.84 ms | 3.45 ms | 7.22 ms | 57.0 ms / 918.8 ms | 0.74× | **3.07×** | **6.44×** | **50.8×** / **819.2×** |
| `nlsw88_missing_efa_alpha_2246x6` (real NLSW missing + EFA + $\alpha$) | **0.30 ms** | 0.25 ms | 1.84 ms | 4.55 ms | 9.0 ms / 850.1 ms | 0.84× | **6.06×** | **14.98×** | **29.6×** / **2,800.2×** |
| `harman74_efa_24x24` (real Harman74 KMO + Bartlett + MAP + PAF + ML) | **2.51 ms** | 2.16 ms | 2.73 ms | 3.50 ms | 19.0 ms / — | 0.86× | **1.09×** | **1.39×** | **7.6×** / — |

*Full-suite process wall-clock time*: Rust **0.89 s** vs. Clang `-O3 -mcpu=native` **3.15 s** (**3.54×**) vs. R 4.6.2 **5.28 s** (**5.92×**) vs. StataNow 19.5 SE **9.25 s** (**10.39×**; Stata ran only 4 of the 7 workloads).

### Verified Cross-Engine Analytical Scalar Parity (`benchmarks/results.json`)

| Statistic | Real Dataset | Rust Value | `|Rust - Py|` | `|Rust - R|` | `|Rust - Stata|` |
|---|---|---:|---:|---:|---:|
| KMO Overall | `harman74_cor.csv` | `0.881333502410017` | `4.44e-16` | `0.00e+00` | `0.00e+00` |
| Bartlett $\chi^2$ | `harman74_cor.csv` | `1545.861863330936` | `0.00e+00` | `0.00e+00` | — |
| ML EFA $\chi^2(186)$ | `harman74_cor.csv` | `226.683844723261` | `2.16e-11` | `5.16e-08`* | —† |
| KMO Overall | `sipp1991_401k.csv` | `0.703564828032111` | `1.78e-15` | `7.99e-15` | `0.00e+00` |
| Cronbach $\alpha_{\text{raw}}$ | `sipp1991_401k.csv` | `0.653678482571108` | `2.11e-15` | `0.00e+00` | `9.99e-16` |
| Cronbach $\alpha_{\text{std}}$ | `sipp1991_401k.csv` | `0.756827866555298` | `2.89e-15` | `4.00e-15` | `0.00e+00` |
| Exact Guttman $\lambda_4$ | `sipp1991_401k.csv` | `0.874774276587618` | `6.66e-15` | `6.00e-15` | — |
| ICC(2,1) | `sipp1991_401k.csv` | `0.094866024588396` | `1.13e-13` | `5.04e-13` | — |
| KMO Overall ($N=2,225$) | `nlsw88.csv` (missing) | `0.613547277153826` | `6.66e-16` | `0.00e+00` | `6.99e-15` |
| Cronbach $\alpha_{\text{raw}}$ | `nlsw88.csv` (missing) | `0.477203359606313` | `3.00e-15` | `0.00e+00` | `0.00e+00` |
| Cronbach $\alpha_{\text{std}}$ | `nlsw88.csv` (missing) | `0.532965743922952` | `1.44e-15` | `0.00e+00` | `9.99e-16` |
| KMO Overall ($N=200\text{k}$) | `sipp1991_401k.csv` (200k) | `0.703439463155207` | `1.31e-13` | `1.14e-13` | `1.60e-14` |
| Cronbach $\alpha_{\text{raw}}$ ($200\text{k}$) | `sipp1991_401k.csv` (200k) | `0.654075892570499` | `1.15e-14` | `1.20e-14` | `1.20e-14` |

\* Iterative L-BFGS-B ML optimization stopping tolerance (`gtol = 1e-7`); relative error vs. R `stats::factanal` is `2.28e-10`.  
† Stata `factormat, ml` reports the uncorrected LR statistic $(N-1)F_{\text{ML}} = 228.3947$, whereas R `factanal`, SPSS, and `psychscale-rs` report Bartlett's small-sample corrected $(N - 1 - (2p+5)/6 - 2m/3)F_{\text{ML}} = 226.6838$.

## Usage

### Library (`psychscale-core`)
```rust
use psychscale_core::*;

fn analyze_csv(path: &str) -> Result<()> {
    let dt = DataTable::from_csv_file(path, Some(&["age", "grade", "wage", "hours", "ttl_exp", "tenure"]))?;
    let (data, dropped) = dt.to_matrix_listwise()?;
    let (means, cov) = means_and_covariance(&data)?;
    let r = corr_from_covariance(&cov)?;

    let kmo_res = kmo(&r)?;
    let bart = bartlett_sphericity(&r, data.nrows)?;
    let efa = efa_from_corr(&r, EfaOptions {
        n_factors: 2,
        extraction: ExtractionMethod::Ml,
        rotation: RotationMethod::DirectOblimin { gamma: 0.0 },
        n_obs: Some(data.nrows),
        ..EfaOptions::default()
    })?;
    let alpha = cronbach_alpha_from_cov(&cov, &means, data.nrows, 0.95)?;
    let boot = bootstrap_cronbach_alpha(&data, 0.95, 500, 42)?;
    println!("N={} (dropped {}), KMO={:.4}, Bartlett chi2={:.2}, alpha={:.4} (BC 95% CI [{:.4}, {:.4}]), CFI={:?}",
        data.nrows, dropped, kmo_res.overall, bart.chi_square, alpha.raw_alpha,
        boot.ci_lower_bc, boot.ci_upper_bc, efa.fit.cfi);
    Ok(())
}
```

### CLI (`psychscale`)
```bash
cargo build --release --bins

# Real Harman74 correlation matrix: adequacy, Velicer MAP, and 4-factor ML EFA
./target/release/psychscale adequacy data/harman74_cor.csv --corr-matrix --n-obs 145
./target/release/psychscale map data/harman74_cor.csv --corr-matrix
./target/release/psychscale efa data/harman74_cor.csv --corr-matrix --n-obs 145 --factors 4 --method ml --rotate oblimin

# Real NLSW 1988 with missing values & column selection (listwise or pairwise)
./target/release/psychscale corr data/nlsw88.csv --cols age,grade,wage,hours,ttl_exp,tenure --missing pairwise
./target/release/psychscale reliability data/nlsw88.csv --cols age,grade,wage,hours,ttl_exp,tenure --omega-factors 2 --bootstrap 500

# Real SIPP 1991 binary items tetrachoric correlation
./target/release/psychscale corr data/sipp1991_401k.csv --cols db,marr,twoearn,e401,p401,pira,hown --method polychoric --smooth

# Real US Superior Court Judges ICC & Reliability
./target/release/psychscale icc data/us_judge_ratings.csv --conf 0.95
./target/release/psychscale reliability data/us_judge_ratings.csv --omega-factors 1 --bootstrap 500

# Real CMS HCRIS FY2024 mixed string + numeric CSV
./target/release/psychscale adequacy data/cms_hcris_fy2024_sth.csv --cols total_costs,discharges,ip_days,alos,outpatient_charges,beds,fte,salaries,wage_fte
```

### Local Verification & Benchmarks
All verification runs 100% locally (zero GitHub Actions hosted CI minutes):
```bash
./scripts/verify.sh
```
This checks zero hosted CI workflows and zero tracked junk, verifies all 5 empirical datasets in `data/`, runs `cargo test --release`, compiles `benchmarks/reference.c` with `clang -O3 -mcpu=native`, executes all 5 engines (Rust, C99, Python/SciPy, R 4.6.2, StataNow 19.5 SE), asserts strict cross-engine numerical parity, validates the CLI on all 5 real datasets, and regenerates `benchmarks/results.json`.

## Honest Limitations
- **Two-step vs. joint Olsson polychoric**: Implements Olsson (1979) two-step MLE (fixed marginal thresholds, matching SPSS macros and `psych::polychoric` default), not simultaneous joint threshold + correlation MLE.
- **Pairwise missing data & positive definiteness**: Pairwise-deleted correlation matrices on heavily missing survey data can be non-positive-definite; pass `--smooth` or call `smooth_correlation` before ML/GLS extraction.
- **Guttman $\lambda_4$ for $k > 20$**: Exact exhaustive Gray-code enumeration runs for $k \le 20$ (`lambda_4_exact = true`); for $k > 20$, 64-start greedy 1-flip local search is used (`lambda_4_exact = false`).
- **Small single-threaded EFA matrices ($p \le 24$)**: On tiny single-threaded workloads like `harman74_efa_24x24` (`2.51 ms` vs. Clang `-O3 -mcpu=native` `2.16 ms`), zero-allocation C stack arrays edge out Rust's general-purpose `Matrix` heap allocations by ~0.35 ms; at realistic survey scale (`200k × 14`, 50-item polychoric, 2,000-draw parallel analysis), Rust outperforms C `-O3 -mcpu=native` by **1.7×–7.6×**, Python by **1.9×–30×**, R by **6.4×–48×**, and StataNow 19.5 SE by **30×–170×** compute-only (**337×–2,800×** wall-clock).

## License
MIT

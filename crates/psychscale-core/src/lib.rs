//! `psychscale-core`: Pure-Rust Classical Test Theory, Exploratory Factor Analysis,
//! and Inter-Rater Reliability engine.
//!
//! # Capabilities
//! - **Native Data Ingestion**: RFC-4180 CSV and JSON loaders with column selection by name/index,
//!   Stata/R/SPSS missing-value parsing, and listwise/pairwise deletion (`data`).
//! - **Correlations**: Cache-blocked parallel Pearson, Spearman (exact tie-averaged ranks),
//!   and parallel Olsson (1979) two-step polychoric & tetrachoric MLE with Genz (2004) bivariate
//!   normal CDF and Plackett Fisher scoring (`correlation`).
//! - **Factorability**: Kaiser-Meyer-Olkin (overall + per-item anti-image MSA) and Bartlett's
//!   (1950) test of sphericity with rank-deficiency guards (`adequacy`).
//! - **Factor Retention**: Parallel Horn's (1965) Parallel Analysis (exact Bartlett-Wishart
//!   parametric Monte Carlo & Buja-Eyuboglu column permutation) and Velicer's (1976, 2000) MAP
//!   tests (`retention`).
//! - **EFA Extraction**: PCA, Principal Axis Factoring (PAF), Maximum Likelihood (ML),
//!   Unweighted Least Squares (ULS/Minres), and Generalized Least Squares (GLS) with Heywood-case
//!   diagnostics and model fit indices (RMSR, fit off-diagonal, chi-square, TLI, CFI, RMSEA, BIC).
//! - **Rotations**: Jennrich (2001, 2002) Gradient Projection orthogonal (Varimax, Quartimax,
//!   Equamax) and oblique (Direct Oblimin, Geomin multi-start) plus Promax (Hendrickson & White).
//! - **Factor Scores**: Thurstone Regression, Bartlett WLS, and Anderson-Rubin orthogonal scores
//!   with Grice (2001) factor score determinacy.
//! - **Reliability & Agreement**: Cronbach's alpha (item-deleted diagnostics, Feldt 1965 CIs,
//!   parallel nonparametric bootstrap CIs), McDonald's `omega_t` & hierarchical `omega_h`
//!   (Schmid-Leiman 1957 + bootstrap CIs), Guttman `lambda_1..lambda_6` (parallel branchless
//!   Gray-code exact `lambda_4`), all 6 Shrout-Fleiss / McGraw-Wong ICC forms with CIs,
//!   Fleiss's kappa, and Krippendorff's alpha (Nominal, Ordinal, Interval, Ratio with missing data).

pub mod adequacy;
pub mod correlation;
pub mod data;
pub mod efa;
pub mod error;
pub mod linalg;
pub mod reliability;
pub mod retention;
pub mod rotation;
pub mod scores;
pub mod stats;

pub use adequacy::{BartlettResult, KmoRating, KmoResult, bartlett_sphericity, kmo};
pub use correlation::{
    CorrelationWithN, PolychoricOptions, PolychoricResult, corr_from_covariance,
    covariance_matrix, covariance_matrix_missing, means_and_covariance, pearson_correlation,
    pearson_correlation_missing, polychoric_correlation, polychoric_correlation_missing,
    polychoric_from_table, smooth_correlation, spearman_correlation, spearman_correlation_missing,
};
pub use data::{DataTable, MissingHandling, MissingSummary, filter_listwise};
pub use efa::{
    EfaFitStats, EfaOptions, EfaResult, ExtractionMethod, HeywoodItem, HeywoodSeverity,
    efa_from_corr, squared_multiple_correlations,
};
pub use error::{PsychError, Result};
pub use linalg::{
    EigenScratch, Matrix, PivotedQr, SvdResult, SymEigen, matrix_rank, num_threads, pivoted_qr,
    pivoted_qr_solve_ls, svd_pinv, svd_thin, sym_eigen_desc, sym_eigenvalues_only_into,
};
pub use reliability::{
    BootstrapCi, CronbachAlphaResult, FleissKappaResult, GuttmanLambdasResult, IccAllResult,
    IccFormResult, ItemDeletedStat, KrippendorffAlphaResult, McDonaldOmegaResult, MetricLevel,
    OmegaOptions, bootstrap_cronbach_alpha, bootstrap_omega, cronbach_alpha,
    cronbach_alpha_from_cov, cronbach_alpha_missing, fleiss_kappa_from_counts,
    fleiss_kappa_from_ratings, guttman_lambdas, guttman_lambdas_from_cov, icc_all,
    icc_all_missing, krippendorff_alpha, mcdonald_omega_from_corr, mcdonald_omega_from_data,
};
pub use retention::{
    MapResult, ParallelMode, ParallelOptions, ParallelResult, ParallelTarget,
    horn_parallel_analysis, horn_parallel_from_corr, velicer_map,
};
pub use rotation::{RotationMethod, RotationOptions, RotationResult, rotate_loadings};
pub use scores::{FactorScoresResult, ScoreMethod, factor_scores};

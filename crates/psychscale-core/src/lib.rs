//! `psychscale-core`: Pure-Rust Classical Test Theory, Exploratory Factor Analysis,
//! and Inter-Rater Reliability engine.
//!
//! # Capabilities
//! - **Correlations**: Pearson, Spearman (exact tie-averaged ranks), Olsson (1979) two-step
//!   polychoric & tetrachoric MLE with Genz (2004) bivariate normal CDF and Plackett Fisher scoring.
//! - **Factorability**: Kaiser-Meyer-Olkin (overall + per-item anti-image MSA) and Bartlett's
//!   (1950) test of sphericity.
//! - **Factor Retention**: Horn's (1965) Parallel Analysis (exact Bartlett-Wishart parametric
//!   Monte Carlo & Buja-Eyuboglu column permutation) and Velicer's (1976, 2000) MAP tests.
//! - **EFA Extraction**: PCA, Principal Axis Factoring (PAF), Maximum Likelihood (ML),
//!   Unweighted Least Squares (ULS/Minres), and Generalized Least Squares (GLS) with Heywood-case
//!   diagnostics and model fit indices (RMSR, fit off-diagonal, chi-square, TLI, RMSEA, BIC).
//! - **Rotations**: Jennrich (2001, 2002) Gradient Projection orthogonal (Varimax, Quartimax,
//!   Equamax) and oblique (Direct Oblimin, Geomin multi-start) plus Promax (Hendrickson & White).
//! - **Factor Scores**: Thurstone Regression, Bartlett WLS, and Anderson-Rubin orthogonal scores
//!   with Grice (2001) factor score determinacy.
//! - **Reliability & Agreement**: Cronbach's alpha (item-deleted diagnostics + Feldt 1965 CIs),
//!   McDonald's `omega_t` & hierarchical `omega_h` (Schmid-Leiman 1957), Guttman `lambda_1..lambda_6`,
//!   all 6 Shrout-Fleiss / McGraw-Wong ICC forms with CIs, Fleiss's kappa, and Krippendorff's alpha
//!   (Nominal, Ordinal, Interval, Ratio with missing data).

pub mod adequacy;
pub mod correlation;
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
    PolychoricOptions, PolychoricResult, covariance_matrix, pearson_correlation,
    polychoric_correlation, polychoric_from_table, smooth_correlation, spearman_correlation,
};
pub use efa::{
    EfaFitStats, EfaOptions, EfaResult, ExtractionMethod, HeywoodItem, HeywoodSeverity,
    efa_from_corr, squared_multiple_correlations,
};
pub use error::{PsychError, Result};
pub use linalg::{EigenScratch, Matrix, SymEigen, sym_eigen_desc, sym_eigenvalues_only_into};
pub use reliability::{
    CronbachAlphaResult, FleissKappaResult, GuttmanLambdasResult, IccAllResult, IccFormResult,
    ItemDeletedStat, KrippendorffAlphaResult, McDonaldOmegaResult, MetricLevel, OmegaOptions,
    cronbach_alpha, fleiss_kappa_from_counts, fleiss_kappa_from_ratings, guttman_lambdas,
    guttman_lambdas_from_cov, icc_all, krippendorff_alpha, mcdonald_omega_from_corr,
};
pub use retention::{
    MapResult, ParallelMode, ParallelOptions, ParallelResult, ParallelTarget,
    horn_parallel_analysis, horn_parallel_from_corr, velicer_map,
};
pub use rotation::{RotationMethod, RotationOptions, RotationResult, rotate_loadings};
pub use scores::{FactorScoresResult, ScoreMethod, factor_scores};

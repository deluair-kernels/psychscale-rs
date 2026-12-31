use std::fmt;

/// Error type returned by all `psychscale-core` algorithms.
#[derive(Debug, Clone, PartialEq)]
pub enum PsychError {
    /// Input matrix or vector has invalid dimensions (e.g., empty, mismatched rows/cols).
    InvalidDimensions(String),
    /// A parameter value is out of its mathematically valid domain.
    InvalidParameter(String),
    /// Non-finite value (`NaN` or `Inf`) where finite values are required.
    NonFiniteData(String),
    /// Constant or zero-variance variable prevents standardization or correlation.
    ZeroVariance { item: usize },
    /// Matrix is singular or not positive definite where invertibility is required.
    SingularMatrix(String),
    /// Iterative numerical solver failed to converge within its iteration budget.
    ConvergenceFailure(String),
}

impl fmt::Display for PsychError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(msg) => write!(f, "invalid dimensions: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NonFiniteData(msg) => write!(f, "non-finite data: {msg}"),
            Self::ZeroVariance { item } => write!(f, "item {item} has zero variance"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
        }
    }
}

impl std::error::Error for PsychError {}

pub type Result<T> = std::result::Result<T, PsychError>;

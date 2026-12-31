use crate::correlation::{pearson_correlation, standardize_columns_transposed};
use crate::efa::EfaResult;
use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, sym_inverse_or_pinv, sym_sqrt_and_inv_sqrt};

/// Factor score estimation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreMethod {
    /// Thurstone (1935) Regression factor scores: `W = R^{-1} S`.
    Regression,
    /// Bartlett (1937) unbiased weighted least squares scores:
    /// `W = Psi^{-1} Lambda (Lambda^T Psi^{-1} Lambda)^{-1}`.
    Bartlett,
    /// Anderson-Rubin (1956) exact orthogonal factor scores (`W^T R W = I_m`):
    /// `W = Psi^{-1} Lambda (Lambda^T Psi^{-1} R Psi^{-1} Lambda)^{-1/2}`.
    AndersonRubin,
}

/// Output of factor score computation.
#[derive(Debug, Clone)]
pub struct FactorScoresResult {
    /// Estimated factor scores (`n x m`).
    pub scores: Matrix,
    /// Scoring weight matrix (`p x m`), where `scores = Z * weights`.
    pub weights: Matrix,
    /// Grice (2001) multiple correlation / factor score determinacy `rho = sqrt(diag(S^T R^{-1} S))`.
    pub determinacy: Vec<f64>,
    /// Empirical correlation matrix of the estimated factor scores (`m x m`).
    pub score_correlations: Matrix,
}

/// Compute factor scoring weights `W` (`p x m`), scores `F = Z * W` (`n x m`),
/// and Grice (2001) factor score determinacy from raw data `data` (`n x p`),
/// correlation matrix `r` (`p x p`), and fitted `efa`.
pub fn factor_scores(
    data: &Matrix,
    r: &Matrix,
    efa: &EfaResult,
    method: ScoreMethod,
) -> Result<FactorScoresResult> {
    let p = r.nrows;
    let m = efa.pattern.ncols;
    if data.ncols != p {
        return Err(PsychError::InvalidDimensions(format!(
            "data has {} columns, expected {p}",
            data.ncols
        )));
    }

    let (z_t, _, _) = standardize_columns_transposed(data)?;
    let n = data.nrows;
    // Transpose z_t (p x n) to Z (n x p)
    let mut z = Matrix::zeros(n, p);
    for j in 0..p {
        let src = &z_t[j * n..(j + 1) * n];
        for i in 0..n {
            z.set(i, j, src[i]);
        }
    }

    let (r_inv, _) = sym_inverse_or_pinv(r, 1e-10)?;
    let r_inv_s = r_inv.matmul(&efa.structure)?;
    let det_mat = efa.structure.t_matmul(&r_inv_s)?;
    let determinacy: Vec<f64> = (0..m)
        .map(|k| det_mat.get(k, k).clamp(0.0, 1.0).sqrt())
        .collect();

    let weights = match method {
        ScoreMethod::Regression => r_inv_s,
        ScoreMethod::Bartlett => {
            // Psi^{-1} * Lambda
            let mut psi_inv_l = Matrix::zeros(p, m);
            for i in 0..p {
                let inv_u = 1.0 / efa.uniquenesses[i].max(1e-6);
                for k in 0..m {
                    psi_inv_l.set(i, k, efa.pattern.get(i, k) * inv_u);
                }
            }
            let lt_psi_inv_l = efa.pattern.t_matmul(&psi_inv_l)?;
            let (gram_inv, _) = sym_inverse_or_pinv(&lt_psi_inv_l, 1e-10)?;
            psi_inv_l.matmul(&gram_inv)?
        }
        ScoreMethod::AndersonRubin => {
            let mut psi_inv_l = Matrix::zeros(p, m);
            for i in 0..p {
                let inv_u = 1.0 / efa.uniquenesses[i].max(1e-6);
                for k in 0..m {
                    psi_inv_l.set(i, k, efa.pattern.get(i, k) * inv_u);
                }
            }
            let r_psi_inv_l = r.matmul(&psi_inv_l)?;
            let middle = psi_inv_l.t_matmul(&r_psi_inv_l)?;
            let (_, mid_inv_sqrt) = sym_sqrt_and_inv_sqrt(&middle, 1e-12)?;
            psi_inv_l.matmul(&mid_inv_sqrt)?
        }
    };

    let scores = z.matmul(&weights)?;
    let score_correlations = if m > 1 {
        pearson_correlation(&scores)?
    } else {
        Matrix::identity(1)
    };

    Ok(FactorScoresResult {
        scores,
        weights,
        determinacy,
        score_correlations,
    })
}

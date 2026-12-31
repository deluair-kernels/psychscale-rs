use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, cholesky_inverse_and_logdet, sym_eigen_desc, sym_inverse_or_pinv};
use crate::stats::chi2_sf;

/// Qualitative Kaiser (1974) interpretation of overall KMO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KmoRating {
    Marvelous,
    Meritorious,
    Middling,
    Mediocre,
    Miserable,
    Unacceptable,
}

impl KmoRating {
    pub fn from_kmo(val: f64) -> Self {
        if val >= 0.90 {
            Self::Marvelous
        } else if val >= 0.80 {
            Self::Meritorious
        } else if val >= 0.70 {
            Self::Middling
        } else if val >= 0.60 {
            Self::Mediocre
        } else if val >= 0.50 {
            Self::Miserable
        } else {
            Self::Unacceptable
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Marvelous => "Marvelous",
            Self::Meritorious => "Meritorious",
            Self::Middling => "Middling",
            Self::Mediocre => "Mediocre",
            Self::Miserable => "Miserable",
            Self::Unacceptable => "Unacceptable",
        }
    }
}

/// Kaiser-Meyer-Olkin Measure of Sampling Adequacy diagnostics.
#[derive(Debug, Clone)]
pub struct KmoResult {
    /// Overall KMO statistic in `[0, 1]`.
    pub overall: f64,
    /// Kaiser (1974) qualitative rating.
    pub rating: KmoRating,
    /// Per-item Measure of Sampling Adequacy (diagonal of the SPSS anti-image correlation table).
    pub per_item_msa: Vec<f64>,
    /// Anti-image covariance matrix `A_cov = D^{-1} R^{-1} D^{-1}` where `D = diag(R^{-1})`.
    pub anti_image_cov: Matrix,
    /// Anti-image correlation matrix (off-diagonal entries are negative partial correlations
    /// `-q_{ij}`; diagonal entries equal `per_item_msa[i]`).
    pub anti_image_corr: Matrix,
    /// Whether pseudoinverse fallback was required because `R` was near-singular.
    pub used_pseudoinverse: bool,
}

/// Bartlett's (1950) test of sphericity (`H_0: R = I_p`).
#[derive(Debug, Clone)]
pub struct BartlettResult {
    pub chi_square: f64,
    pub df: usize,
    pub p_value: f64,
    pub log_det: f64,
    /// `true` if `R` was singular or numerically rank-deficient and floored log-det was used.
    pub is_singular: bool,
    /// Effective numerical rank of `R` (equals `p` when positive definite).
    pub effective_rank: usize,
}

/// Compute Kaiser-Meyer-Olkin (KMO) overall and per-item anti-image MSA from a correlation matrix `R`.
pub fn kmo(r: &Matrix) -> Result<KmoResult> {
    if !r.is_square() || r.nrows < 2 {
        return Err(PsychError::InvalidDimensions(
            "KMO requires a square correlation matrix of size >= 2".into(),
        ));
    }
    r.check_finite()?;
    let p = r.nrows;
    let (r_inv, used_pinv) = sym_inverse_or_pinv(r, 1e-10)?;

    let mut inv_diag = Vec::with_capacity(p);
    let mut inv_sqrt_diag = Vec::with_capacity(p);
    for i in 0..p {
        let d = r_inv.get(i, i);
        if d <= 1e-15 {
            return Err(PsychError::SingularMatrix(format!(
                "non-positive diagonal in R^{{-1}} at index {i} ({d:.3e})"
            )));
        }
        inv_diag.push(1.0 / d);
        inv_sqrt_diag.push(1.0 / d.sqrt());
    }

    let mut anti_cov = Matrix::zeros(p, p);
    let mut anti_corr = Matrix::zeros(p, p);
    let mut per_item_msa = vec![0.0; p];

    let mut total_r2 = 0.0;
    let mut total_q2 = 0.0;

    for i in 0..p {
        let mut item_r2 = 0.0;
        let mut item_q2 = 0.0;
        anti_cov.set(i, i, inv_diag[i]);
        for j in 0..p {
            if i == j {
                continue;
            }
            let rij = r.get(i, j);
            let qij = -r_inv.get(i, j) * inv_sqrt_diag[i] * inv_sqrt_diag[j];
            anti_cov.set(i, j, r_inv.get(i, j) * inv_diag[i] * inv_diag[j]);
            // Off-diagonal anti-image correlation is -q_{ij} = +r^{ij} / sqrt(r^{ii} r^{jj})
            anti_corr.set(i, j, -qij);

            let r2 = rij * rij;
            let q2 = qij * qij;
            item_r2 += r2;
            item_q2 += q2;
            total_r2 += r2;
            total_q2 += q2;
        }
        let msa_i = if item_r2 + item_q2 > 0.0 {
            item_r2 / (item_r2 + item_q2)
        } else {
            0.0
        };
        per_item_msa[i] = msa_i;
        anti_corr.set(i, i, msa_i);
    }

    let overall = if total_r2 + total_q2 > 0.0 {
        total_r2 / (total_r2 + total_q2)
    } else {
        0.0
    };

    Ok(KmoResult {
        overall,
        rating: KmoRating::from_kmo(overall),
        per_item_msa,
        anti_image_cov: anti_cov,
        anti_image_corr: anti_corr,
        used_pseudoinverse: used_pinv,
    })
}

/// Compute Bartlett's (1950) test of sphericity given correlation matrix `R` and sample size `n_obs`.
pub fn bartlett_sphericity(r: &Matrix, n_obs: usize) -> Result<BartlettResult> {
    if !r.is_square() || r.nrows < 2 {
        return Err(PsychError::InvalidDimensions(
            "Bartlett's test requires a square correlation matrix of size >= 2".into(),
        ));
    }
    let p = r.nrows;
    if n_obs <= p {
        return Err(PsychError::InvalidParameter(format!(
            "Bartlett's test requires n_obs ({n_obs}) > p ({p})"
        )));
    }
    let (log_det, is_singular, effective_rank) = match cholesky_inverse_and_logdet(r) {
        Ok((_, ld)) => (ld, false, p),
        Err(_) => {
            // Rank-deficient / near-singular correlation matrix: use positive-eigenvalue pseudo-logdet
            let eig = sym_eigen_desc(r)?;
            let max_ev = eig.values.first().copied().unwrap_or(1.0).max(1.0);
            let cutoff = 1e-12 * max_ev;
            let mut ld = 0.0;
            let mut rank = 0usize;
            for &ev in &eig.values {
                if ev > cutoff {
                    ld += ev.ln();
                    rank += 1;
                } else {
                    ld += cutoff.ln();
                }
            }
            (ld, true, rank)
        }
    };
    let scale = (n_obs as f64 - 1.0) - (2.0 * p as f64 + 5.0) / 6.0;
    let chi_square = (-scale * log_det).max(0.0);
    let df = p * (p - 1) / 2;
    let p_value = chi2_sf(chi_square, df as f64);
    Ok(BartlettResult {
        chi_square,
        df,
        p_value,
        log_det,
        is_singular,
        effective_rank,
    })
}

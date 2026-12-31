use crate::error::{PsychError, Result};
use crate::linalg::{
    Matrix, cholesky_inverse_and_logdet, sym_eigen_desc, sym_inverse_or_pinv,
    sym_sqrt_and_inv_sqrt,
};
use crate::rotation::{RotationMethod, RotationOptions, rotate_loadings};
use crate::stats::chi2_sf;

/// EFA extraction estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionMethod {
    /// Principal Components Analysis (total variance, no uniquenesses).
    Pca,
    /// Principal Axis Factoring (iterative SMC communality extraction).
    Paf,
    /// Maximum Likelihood Factor Analysis (Jöreskog 1967 profiled likelihood + L-BFGS-B).
    Ml,
    /// Unweighted Least Squares / Minimum Residual (Harman & Jones 1966 / Jöreskog 1977).
    Uls,
    /// Generalized Least Squares (Jöreskog & Goldberger 1972).
    Gls,
}

/// Severity classification for Heywood cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeywoodSeverity {
    /// Uniqueness hit lower boundary `min_uniqueness` (`h^2 >= 1 - min_uniqueness`).
    Boundary,
    /// Raw communality exceeded 1.0 (`uniqueness < 0`) prior to clamping.
    UltraHeywood,
}

/// Per-item Heywood case diagnostic record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeywoodItem {
    pub item: usize,
    pub communality: f64,
    pub uniqueness: f64,
    pub severity: HeywoodSeverity,
}

/// Model fit summary for an EFA solution.
#[derive(Debug, Clone)]
pub struct EfaFitStats {
    /// Objective discrepancy value (`F_ML`, `F_ULS`, `F_GLS`, or off-diag residual SSR for PAF/PCA).
    pub objective: f64,
    /// Root mean square of off-diagonal residuals `R - R_hat`.
    pub rmsr: f64,
    /// Off-diagonal fit `1 - sum_{i!=j} res_{ij}^2 / sum_{i!=j} r_{ij}^2`.
    pub fit_off_diagonal: f64,
    /// Model degrees of freedom `((p - m)^2 - (p + m)) / 2` (if positive).
    pub df: Option<usize>,
    /// Bartlett-corrected goodness-of-fit chi-square (ML/GLS when `n_obs` is provided and `df > 0`).
    pub chi_square: Option<f64>,
    /// Goodness-of-fit p-value.
    pub p_value: Option<f64>,
    /// Tucker-Lewis Index (NNFI).
    pub tli: Option<f64>,
    /// Comparative Fit Index (Bentler 1990).
    pub cfi: Option<f64>,
    /// Root Mean Square Error of Approximation.
    pub rmsea: Option<f64>,
    /// Bayesian Information Criterion (`chi2 - df * ln(n)`).
    pub bic: Option<f64>,
}

/// Configuration for `efa_from_corr`.
#[derive(Debug, Clone, Copy)]
pub struct EfaOptions {
    pub n_factors: usize,
    pub extraction: ExtractionMethod,
    pub rotation: RotationMethod,
    pub kaiser_normalize: bool,
    pub max_iter: usize,
    pub tol: f64,
    /// Lower bound on uniquenesses (default `0.005`, matching R `factanal` / `psych::fa`).
    pub min_uniqueness: f64,
    /// Optional sample size `N` to compute chi-square, TLI, RMSEA, and BIC fit indices.
    pub n_obs: Option<usize>,
}

impl Default for EfaOptions {
    fn default() -> Self {
        Self {
            n_factors: 1,
            extraction: ExtractionMethod::Paf,
            rotation: RotationMethod::Varimax,
            kaiser_normalize: true,
            max_iter: 200,
            tol: 1e-7,
            min_uniqueness: 0.005,
            n_obs: None,
        }
    }
}

/// Full Exploratory Factor Analysis result.
#[derive(Debug, Clone)]
pub struct EfaResult {
    /// Unrotated loading matrix (`p x m`).
    pub unrotated_loadings: Matrix,
    /// Rotated pattern matrix (`p x m`); equals `unrotated_loadings` when `RotationMethod::None`.
    pub pattern: Matrix,
    /// Structure matrix `S = pattern * phi` (`p x m`).
    pub structure: Matrix,
    /// Factor correlation matrix `Phi` (`m x m`; identity for orthogonal rotations).
    pub phi: Matrix,
    /// Factor rotation transformation matrix (`m x m`).
    pub rotation_matrix: Matrix,
    /// Item communalities `h_i^2` (`p`).
    pub communalities: Vec<f64>,
    /// Item uniquenesses `psi_i = 1 - h_i^2` (`p`).
    pub uniquenesses: Vec<f64>,
    /// Hofmann (1978) item complexity `(sum l^2)^2 / sum l^4`.
    pub complexity: Vec<f64>,
    /// Initial correlation matrix eigenvalues (descending, `p`).
    pub eigenvalues: Vec<f64>,
    /// Sum of squared loadings / variance accounted for per rotated factor (`m`).
    pub ss_loadings: Vec<f64>,
    /// Proportion of total variance accounted for per factor (`ss_loadings / p`).
    pub proportion_variance: Vec<f64>,
    /// Cumulative proportion of total variance (`m`).
    pub cumulative_variance: Vec<f64>,
    /// Heywood-case diagnostics.
    pub has_heywood: bool,
    pub heywood_items: Vec<HeywoodItem>,
    /// Fit diagnostics.
    pub fit: EfaFitStats,
    pub iterations: usize,
    pub converged: bool,
}

/// Compute Squared Multiple Correlations (SMC) `1 - 1 / (R^{-1})_{ii}` for communality initialization.
/// Uses Cholesky inverse when `R` is strictly positive definite, falling back to rank-revealing
/// spectral pseudoinverse (`sym_inverse_or_pinv`) and finally max squared off-diagonal correlation
/// for collinear / singular empirical correlation matrices.
pub fn squared_multiple_correlations(r: &Matrix) -> Result<Vec<f64>> {
    let p = r.nrows;
    if let Ok((inv, _)) = cholesky_inverse_and_logdet(r) {
        let mut smc = Vec::with_capacity(p);
        for i in 0..p {
            let d = inv.get(i, i);
            smc.push(if d > 1e-12 {
                (1.0 - 1.0 / d).clamp(0.0, 1.0 - 1e-6)
            } else {
                0.0
            });
        }
        return Ok(smc);
    }
    if let Ok((pinv, _)) = sym_inverse_or_pinv(r, 1e-10) {
        let mut smc = Vec::with_capacity(p);
        let mut all_valid = true;
        for i in 0..p {
            let d = pinv.get(i, i);
            if d > 1.0 - 1e-9 {
                smc.push((1.0 - 1.0 / d).clamp(0.0, 1.0 - 1e-6));
            } else {
                all_valid = false;
                break;
            }
        }
        if all_valid {
            return Ok(smc);
        }
    }
    // Fallback for strictly singular R: max squared off-diagonal correlation
    let mut smc = vec![0.0; p];
    for i in 0..p {
        let mut m = 0.0_f64;
        for j in 0..p {
            if i != j {
                let v = r.get(i, j);
                m = m.max(v * v);
            }
        }
        smc[i] = m.clamp(0.0, 1.0 - 1e-6);
    }
    Ok(smc)
}

/// Box-constrained L-BFGS optimizer (`x in [lo, hi]^p`) with projected Armijo backtracking line search.
fn lbfgs_box<F>(
    x0: &[f64],
    lo: f64,
    hi: f64,
    max_iter: usize,
    tol: f64,
    mut eval: F,
) -> Result<(Vec<f64>, f64, usize, bool)>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    const M_HIST: usize = 10;
    let p = x0.len();
    let mut x: Vec<f64> = x0.iter().map(|&v| v.clamp(lo, hi)).collect();
    let (mut f, mut g) = eval(&x)?;

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M_HIST);

    let mut converged = false;
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        // Projected gradient norm on box [lo, hi]
        let mut pg_inf = 0.0_f64;
        let mut g_free = vec![0.0; p];
        for i in 0..p {
            let at_lo = x[i] <= lo + 1e-12 && g[i] > 0.0;
            let at_hi = x[i] >= hi - 1e-12 && g[i] < 0.0;
            if !at_lo && !at_hi {
                g_free[i] = g[i];
                pg_inf = pg_inf.max(g[i].abs());
            }
        }
        if pg_inf < tol {
            converged = true;
            break;
        }

        // L-BFGS two-loop recursion on free coordinates
        let mut q = g_free.clone();
        let k_len = s_hist.len();
        let mut alpha = vec![0.0; k_len];
        for k in (0..k_len).rev() {
            let mut dot = 0.0;
            for i in 0..p {
                dot += s_hist[k][i] * q[i];
            }
            let a = rho_hist[k] * dot;
            alpha[k] = a;
            for i in 0..p {
                q[i] -= a * y_hist[k][i];
            }
        }
        let gamma = if k_len > 0 {
            let s_last = &s_hist[k_len - 1];
            let y_last = &y_hist[k_len - 1];
            let sy: f64 = s_last.iter().zip(y_last.iter()).map(|(a, b)| a * b).sum();
            let yy: f64 = y_last.iter().map(|b| b * b).sum();
            if yy > 1e-24 { (sy / yy).clamp(1e-6, 1e6) } else { 1.0 }
        } else {
            1.0
        };
        let mut d: Vec<f64> = q.iter().map(|&v| -gamma * v).collect();
        for k in 0..k_len {
            let mut dot = 0.0;
            for i in 0..p {
                dot += y_hist[k][i] * d[i];
            }
            let beta = rho_hist[k] * dot;
            for i in 0..p {
                d[i] += s_hist[k][i] * (alpha[k] - beta);
            }
        }

        // Zero out active-bound components and guarantee descent direction
        let mut dg = 0.0;
        for i in 0..p {
            let at_lo = x[i] <= lo + 1e-12 && g[i] > 0.0;
            let at_hi = x[i] >= hi - 1e-12 && g[i] < 0.0;
            if at_lo || at_hi {
                d[i] = 0.0;
            }
            dg += d[i] * g[i];
        }
        if dg >= -1e-16 {
            for i in 0..p {
                d[i] = -g_free[i];
            }
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
        }

        // Projected Armijo backtracking line search
        let mut step = 1.0;
        let mut x_next = vec![0.0; p];
        let mut f_next = f;
        let mut g_next = g.clone();
        let mut accepted = false;
        for _ in 0..25 {
            let mut g_dx = 0.0;
            for i in 0..p {
                let xi = (x[i] + step * d[i]).clamp(lo, hi);
                x_next[i] = xi;
                g_dx += g[i] * (xi - x[i]);
            }
            if g_dx >= 0.0 {
                step *= 0.5;
                continue;
            }
            let (fn_val, gn_val) = eval(&x_next)?;
            if fn_val <= f + 1e-4 * g_dx {
                f_next = fn_val;
                g_next = gn_val;
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            // Try tiny steepest-descent step before declaring stationarity
            let mut step_sd = 1e-4;
            for _ in 0..10 {
                let mut g_dx = 0.0;
                for i in 0..p {
                    let xi = (x[i] - step_sd * g_free[i]).clamp(lo, hi);
                    x_next[i] = xi;
                    g_dx += g[i] * (xi - x[i]);
                }
                let (fn_val, gn_val) = eval(&x_next)?;
                if fn_val < f + 1e-12 && g_dx < 0.0 {
                    f_next = fn_val;
                    g_next = gn_val;
                    accepted = true;
                    break;
                }
                step_sd *= 0.25;
            }
            if !accepted {
                converged = pg_inf < tol * 100.0;
                break;
            }
        }

        let mut s_vec = vec![0.0; p];
        let mut y_vec = vec![0.0; p];
        let mut sy = 0.0;
        let mut max_dx = 0.0_f64;
        for i in 0..p {
            s_vec[i] = x_next[i] - x[i];
            y_vec[i] = g_next[i] - g[i];
            sy += s_vec[i] * y_vec[i];
            max_dx = max_dx.max(s_vec[i].abs());
        }
        let df = (f - f_next).abs();

        x = x_next;
        f = f_next;
        g = g_next;

        if sy > 1e-14 {
            if s_hist.len() == M_HIST {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        if df < 1e-13 * (1.0 + f.abs()) && max_dx < tol {
            converged = true;
            break;
        }
    }

    Ok((x, f, iters, converged))
}

/// Evaluate ML profiled objective and exact analytical gradient for uniqueness vector `psi`.
pub fn ml_objective_and_grad(r: &Matrix, m: usize, psi: &[f64]) -> Result<(f64, Vec<f64>)> {
    let p = r.nrows;
    let inv_sqrt_psi: Vec<f64> = psi.iter().map(|&v| 1.0 / v.sqrt()).collect();
    let mut s_star = Matrix::zeros(p, p);
    for i in 0..p {
        let si = inv_sqrt_psi[i];
        s_star.set(i, i, r.get(i, i) * si * si);
        for j in (i + 1)..p {
            let v = r.get(i, j) * si * inv_sqrt_psi[j];
            s_star.set(i, j, v);
            s_star.set(j, i, v);
        }
    }
    let eig = sym_eigen_desc(&s_star)?;
    let mut obj = 0.0;
    let mut grad = vec![0.0; p];
    for k in 0..p {
        let theta = eig.values[k].max(1e-15);
        if k >= m || theta <= 1.0 {
            obj += theta - theta.ln() - 1.0;
            let coeff = 1.0 - theta;
            for i in 0..p {
                let w = eig.vectors.get(i, k);
                grad[i] += coeff * w * w;
            }
        }
    }
    for i in 0..p {
        grad[i] /= psi[i];
    }
    Ok((obj, grad))
}

/// Evaluate ULS / Minres profiled objective and exact analytical gradient for uniqueness vector `psi`.
pub fn uls_objective_and_grad(r: &Matrix, m: usize, psi: &[f64]) -> Result<(f64, Vec<f64>)> {
    let p = r.nrows;
    let mut reduced = r.clone();
    for i in 0..p {
        reduced.set(i, i, r.get(i, i) - psi[i]);
    }
    let eig = sym_eigen_desc(&reduced)?;
    let mut obj = 0.0;
    let mut grad = vec![0.0; p];
    for k in 0..p {
        let gamma = eig.values[k];
        if k >= m || gamma <= 0.0 {
            obj += 0.5 * gamma * gamma;
            for i in 0..p {
                let v = eig.vectors.get(i, k);
                grad[i] -= gamma * v * v;
            }
        }
    }
    Ok((obj, grad))
}

/// Evaluate GLS (Jöreskog & Goldberger 1972) profiled objective and exact analytical gradient.
pub fn gls_objective_and_grad(
    r_inv_sqrt: &Matrix,
    m: usize,
    psi: &[f64],
) -> Result<(f64, Vec<f64>)> {
    let p = r_inv_sqrt.nrows;
    // B = R^{-1/2} * diag(psi) * R^{-1/2}
    let mut b = Matrix::zeros(p, p);
    for i in 0..p {
        for j in 0..=i {
            let mut sum = 0.0;
            for l in 0..p {
                sum += r_inv_sqrt.get(i, l) * psi[l] * r_inv_sqrt.get(j, l);
            }
            b.set(i, j, sum);
            b.set(j, i, sum);
        }
    }
    let eig = sym_eigen_desc(&b)?;
    // Descending order: bottom-m indices are (p - m)..p (smallest eigenvalues mu_k)
    let split = p - m;
    let mut obj = 0.0;
    let mut grad = vec![0.0; p];
    for k in 0..p {
        let mu = eig.values[k];
        let is_retained = k >= split && mu < 1.0;
        if !is_retained {
            let diff = mu - 1.0;
            obj += 0.5 * diff * diff;
            // z_k = R^{-1/2} * q_k
            for i in 0..p {
                let mut zi = 0.0;
                for l in 0..p {
                    zi += r_inv_sqrt.get(i, l) * eig.vectors.get(l, k);
                }
                grad[i] += diff * zi * zi;
            }
        }
    }
    Ok((obj, grad))
}

/// Run Exploratory Factor Analysis from a correlation matrix `R`.
pub fn efa_from_corr(r: &Matrix, opts: EfaOptions) -> Result<EfaResult> {
    if !r.is_square() || r.nrows < 2 {
        return Err(PsychError::InvalidDimensions(
            "EFA requires a square correlation matrix of size >= 2".into(),
        ));
    }
    r.check_finite()?;
    let p = r.nrows;
    let m = opts.n_factors;
    if m == 0 || m > p {
        return Err(PsychError::InvalidParameter(format!(
            "n_factors ({m}) must satisfy 1 <= m <= p ({p})"
        )));
    }
    if opts.min_uniqueness <= 0.0 || opts.min_uniqueness >= 1.0 {
        return Err(PsychError::InvalidParameter(
            "min_uniqueness must lie in (0, 1)".into(),
        ));
    }

    let init_eig = sym_eigen_desc(r)?;
    let eigenvalues = init_eig.values.clone();
    let smc = squared_multiple_correlations(r)?;
    let init_psi: Vec<f64> = smc
        .iter()
        .map(|&h2| (1.0 - h2).clamp(opts.min_uniqueness, 0.995))
        .collect();

    let mut unrotated = Matrix::zeros(p, m);
    let mut communalities = vec![0.0; p];
    let mut uniquenesses = vec![0.0; p];
    let mut heywood_items: Vec<HeywoodItem> = Vec::new();
    let mut iterations = 1usize;
    let mut converged = true;
    let mut objective = 0.0;

    match opts.extraction {
        ExtractionMethod::Pca => {
            for k in 0..m {
                let s = init_eig.values[k].max(0.0).sqrt();
                for i in 0..p {
                    unrotated.set(i, k, init_eig.vectors.get(i, k) * s);
                }
            }
            for i in 0..p {
                let h2: f64 = (0..m).map(|k| unrotated.get(i, k).powi(2)).sum();
                communalities[i] = h2;
                uniquenesses[i] = (1.0 - h2).max(0.0);
            }
        }
        ExtractionMethod::Paf => {
            let mut h2 = smc.clone();
            let mut reduced = r.clone();
            let max_h2 = 1.0 - opts.min_uniqueness;
            let mut raw_h2 = h2.clone();
            converged = false;
            for iter in 0..opts.max_iter {
                iterations = iter + 1;
                for i in 0..p {
                    reduced.set(i, i, h2[i]);
                }
                let eig = sym_eigen_desc(&reduced)?;
                for k in 0..m {
                    let s = eig.values[k].max(0.0).sqrt();
                    for i in 0..p {
                        unrotated.set(i, k, eig.vectors.get(i, k) * s);
                    }
                }
                let mut max_diff = 0.0_f64;
                for i in 0..p {
                    let mut sum_sq = 0.0;
                    for k in 0..m {
                        let v = unrotated.get(i, k);
                        sum_sq += v * v;
                    }
                    raw_h2[i] = sum_sq;
                    let clamped = sum_sq.clamp(0.0, max_h2);
                    max_diff = max_diff.max((clamped - h2[i]).abs());
                    h2[i] = clamped;
                }
                if max_diff < opts.tol {
                    converged = true;
                    break;
                }
            }
            for i in 0..p {
                communalities[i] = h2[i];
                uniquenesses[i] = 1.0 - h2[i];
                if raw_h2[i] > 1.0 + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: raw_h2[i],
                        uniqueness: 1.0 - raw_h2[i],
                        severity: HeywoodSeverity::UltraHeywood,
                    });
                } else if raw_h2[i] >= max_h2 - 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: raw_h2[i],
                        uniqueness: (1.0 - raw_h2[i]).max(0.0),
                        severity: HeywoodSeverity::Boundary,
                    });
                }
            }
        }
        ExtractionMethod::Ml => {
            if *eigenvalues.last().unwrap_or(&0.0) <= 1e-10 {
                return Err(PsychError::SingularMatrix(
                    "ML extraction requires a positive definite correlation matrix".into(),
                ));
            }
            let (psi_opt, f_val, iters, conv) = lbfgs_box(
                &init_psi,
                opts.min_uniqueness,
                1.0,
                opts.max_iter,
                opts.tol,
                |psi| ml_objective_and_grad(r, m, psi),
            )?;
            objective = f_val;
            iterations = iters;
            converged = conv;

            // Recover unrotated loadings Lambda = Psi^{1/2} * Omega_m * (Theta_m - I)_+^{1/2}
            let inv_sqrt_psi: Vec<f64> = psi_opt.iter().map(|&v| 1.0 / v.sqrt()).collect();
            let sqrt_psi: Vec<f64> = psi_opt.iter().map(|&v| v.sqrt()).collect();
            let mut s_star = Matrix::zeros(p, p);
            for i in 0..p {
                let si = inv_sqrt_psi[i];
                s_star.set(i, i, r.get(i, i) * si * si);
                for j in (i + 1)..p {
                    let v = r.get(i, j) * si * inv_sqrt_psi[j];
                    s_star.set(i, j, v);
                    s_star.set(j, i, v);
                }
            }
            let eig = sym_eigen_desc(&s_star)?;
            for k in 0..m {
                let s = (eig.values[k] - 1.0).max(0.0).sqrt();
                for i in 0..p {
                    unrotated.set(i, k, sqrt_psi[i] * eig.vectors.get(i, k) * s);
                }
            }
            for i in 0..p {
                let h2: f64 = (0..m).map(|k| unrotated.get(i, k).powi(2)).sum();
                communalities[i] = h2;
                uniquenesses[i] = psi_opt[i];
                if h2 > 1.0 + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: 1.0 - h2,
                        severity: HeywoodSeverity::UltraHeywood,
                    });
                } else if psi_opt[i] <= opts.min_uniqueness + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: psi_opt[i],
                        severity: HeywoodSeverity::Boundary,
                    });
                }
            }
        }
        ExtractionMethod::Uls => {
            let (psi_opt, f_val, iters, conv) = lbfgs_box(
                &init_psi,
                opts.min_uniqueness,
                1.0,
                opts.max_iter,
                opts.tol,
                |psi| uls_objective_and_grad(r, m, psi),
            )?;
            objective = f_val;
            iterations = iters;
            converged = conv;

            let mut reduced = r.clone();
            for i in 0..p {
                reduced.set(i, i, r.get(i, i) - psi_opt[i]);
            }
            let eig = sym_eigen_desc(&reduced)?;
            for k in 0..m {
                let s = eig.values[k].max(0.0).sqrt();
                for i in 0..p {
                    unrotated.set(i, k, eig.vectors.get(i, k) * s);
                }
            }
            for i in 0..p {
                let h2: f64 = (0..m).map(|k| unrotated.get(i, k).powi(2)).sum();
                communalities[i] = h2;
                uniquenesses[i] = psi_opt[i];
                if h2 > 1.0 + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: 1.0 - h2,
                        severity: HeywoodSeverity::UltraHeywood,
                    });
                } else if psi_opt[i] <= opts.min_uniqueness + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: psi_opt[i],
                        severity: HeywoodSeverity::Boundary,
                    });
                }
            }
        }
        ExtractionMethod::Gls => {
            if *eigenvalues.last().unwrap_or(&0.0) <= 1e-10 {
                return Err(PsychError::SingularMatrix(
                    "GLS extraction requires a positive definite correlation matrix".into(),
                ));
            }
            let (r_sqrt, r_inv_sqrt) = sym_sqrt_and_inv_sqrt(r, 1e-12)?;
            let (psi_opt, f_val, iters, conv) = lbfgs_box(
                &init_psi,
                opts.min_uniqueness,
                1.0,
                opts.max_iter,
                opts.tol,
                |psi| gls_objective_and_grad(&r_inv_sqrt, m, psi),
            )?;
            objective = f_val;
            iterations = iters;
            converged = conv;

            // Recover unrotated loadings from smallest m eigenvalues of B = R^{-1/2} Psi R^{-1/2}
            let mut b = Matrix::zeros(p, p);
            for i in 0..p {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for l in 0..p {
                        sum += r_inv_sqrt.get(i, l) * psi_opt[l] * r_inv_sqrt.get(j, l);
                    }
                    b.set(i, j, sum);
                    b.set(j, i, sum);
                }
            }
            let eig = sym_eigen_desc(&b)?;
            // Bottom-m in ascending order: p-1, p-2, ..., p-m
            for f_idx in 0..m {
                let k = p - 1 - f_idx;
                let s = (1.0 - eig.values[k]).max(0.0).sqrt();
                for i in 0..p {
                    let mut val = 0.0;
                    for l in 0..p {
                        val += r_sqrt.get(i, l) * eig.vectors.get(l, k);
                    }
                    unrotated.set(i, f_idx, val * s);
                }
            }
            for i in 0..p {
                let h2: f64 = (0..m).map(|k| unrotated.get(i, k).powi(2)).sum();
                communalities[i] = h2;
                uniquenesses[i] = psi_opt[i];
                if h2 > 1.0 + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: 1.0 - h2,
                        severity: HeywoodSeverity::UltraHeywood,
                    });
                } else if psi_opt[i] <= opts.min_uniqueness + 1e-6 {
                    heywood_items.push(HeywoodItem {
                        item: i,
                        communality: h2,
                        uniqueness: psi_opt[i],
                        severity: HeywoodSeverity::Boundary,
                    });
                }
            }
        }
    }

    // Apply rotation (if m > 1 and rotation != None)
    let rot_res = rotate_loadings(
        &unrotated,
        RotationOptions {
            method: opts.rotation,
            kaiser_normalize: opts.kaiser_normalize,
            max_iter: 1000,
            tol: 1e-7,
        },
    )?;

    // Variance accounted for per factor: diag(Phi * Pattern^T * Pattern) = diag(Structure^T * Pattern)
    let st_p = rot_res.structure.t_matmul(&rot_res.pattern)?;
    let mut ss_loadings = Vec::with_capacity(m);
    for k in 0..m {
        ss_loadings.push(st_p.get(k, k).max(0.0));
    }
    let proportion_variance: Vec<f64> = ss_loadings.iter().map(|&v| v / (p as f64)).collect();
    let mut cumulative_variance = Vec::with_capacity(m);
    let mut acc = 0.0;
    for &pv in &proportion_variance {
        acc += pv;
        cumulative_variance.push(acc);
    }

    // Hofmann item complexity
    let mut complexity = Vec::with_capacity(p);
    for i in 0..p {
        let mut s2 = 0.0;
        let mut s4 = 0.0;
        for k in 0..m {
            let l2 = rot_res.pattern.get(i, k).powi(2);
            s2 += l2;
            s4 += l2 * l2;
        }
        complexity.push(if s4 > 1e-24 { (s2 * s2) / s4 } else { 1.0 });
    }

    // Reproduced correlation matrix R_hat = Pattern * Phi * Pattern^T + diag(uniquenesses)
    let r_hat_common = rot_res.pattern.matmul(&rot_res.structure.transpose())?;
    let mut res_ss = 0.0;
    let mut r_off_ss = 0.0;
    let n_off = (p * (p - 1)) as f64;
    for i in 0..p {
        for j in (i + 1)..p {
            let diff = r.get(i, j) - r_hat_common.get(i, j);
            res_ss += 2.0 * diff * diff;
            let rij = r.get(i, j);
            r_off_ss += 2.0 * rij * rij;
        }
    }
    let rmsr = (res_ss / n_off).sqrt();
    let fit_off_diagonal = if r_off_ss > 1e-24 {
        1.0 - res_ss / r_off_ss
    } else {
        1.0
    };
    if matches!(opts.extraction, ExtractionMethod::Pca | ExtractionMethod::Paf) {
        objective = 0.5 * res_ss;
    }

    // Model df and ML/GLS chi-square, TLI, RMSEA, BIC
    let df_signed = ((p as isize - m as isize).pow(2) - (p as isize + m as isize)) / 2;
    let df = if df_signed > 0 {
        Some(df_signed as usize)
    } else {
        None
    };

    let mut chi_square = None;
    let mut p_value = None;
    let mut tli = None;
    let mut cfi = None;
    let mut rmsea = None;
    let mut bic = None;

    if let (Some(n_obs), Some(df_val)) = (opts.n_obs, df)
        && matches!(opts.extraction, ExtractionMethod::Ml | ExtractionMethod::Gls)
        && n_obs > p
    {
        let scale = (n_obs as f64 - 1.0) - (2.0 * p as f64 + 5.0) / 6.0 - (2.0 * m as f64) / 3.0;
        let chi2 = (scale * objective).max(0.0);
        let pval = chi2_sf(chi2, df_val as f64);
        chi_square = Some(chi2);
        p_value = Some(pval);
        let rmsea_val = ((chi2 - df_val as f64).max(0.0) / (df_val as f64 * (n_obs as f64 - 1.0))).sqrt();
        rmsea = Some(rmsea_val);
        bic = Some(chi2 - (df_val as f64) * (n_obs as f64).ln());

        if let Ok((_, log_det)) = cholesky_inverse_and_logdet(r) {
            let chi2_null = (-((n_obs as f64 - 1.0) - (2.0 * p as f64 + 5.0) / 6.0) * log_det).max(0.0);
            let df_null = (p * (p - 1) / 2) as f64;
            let num = chi2_null / df_null - chi2 / (df_val as f64);
            let den = chi2_null / df_null - 1.0;
            if den.abs() > 1e-12 {
                tli = Some(num / den);
            }
            let cfi_den = (chi2_null - df_null).max(0.0);
            if cfi_den > 1e-12 {
                cfi = Some((1.0 - (chi2 - df_val as f64).max(0.0) / cfi_den).clamp(0.0, 1.0));
            }
        }
    }

    Ok(EfaResult {
        unrotated_loadings: unrotated,
        pattern: rot_res.pattern,
        structure: rot_res.structure,
        phi: rot_res.phi,
        rotation_matrix: rot_res.rotation_matrix,
        communalities,
        uniquenesses,
        complexity,
        eigenvalues,
        ss_loadings,
        proportion_variance,
        cumulative_variance,
        has_heywood: !heywood_items.is_empty(),
        heywood_items,
        fit: EfaFitStats {
            objective,
            rmsr,
            fit_off_diagonal,
            df,
            chi_square,
            p_value,
            tli,
            cfi,
            rmsea,
            bic,
        },
        iterations,
        converged,
    })
}

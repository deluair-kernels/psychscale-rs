use crate::correlation::{pearson_correlation, standardize_columns_transposed};
use crate::error::{PsychError, Result};
use crate::linalg::{
    EigenScratch, Matrix, cholesky_inverse_and_logdet, sym_eigen_desc, sym_eigenvalues_only_into,
    syrk_rows_into,
};
use crate::stats::Rng;

/// Simulation generator for Horn's (1965) Parallel Analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelMode {
    /// Exact parametric Gaussian null via Bartlett decomposition of Wishart `W_p(N-1, I_p)`
    /// (`O(p^3)` per iteration, independent of `N`, mathematically identical to drawing
    /// `N x p` i.i.d. `N(0, 1)` data matrices).
    ParametricWishart,
    /// Buja & Eyuboglu (1992) column-wise permutation of the observed data matrix,
    /// preserving exact empirical marginal distributions (e.g., skewed Likert items).
    Permutation,
}

/// Eigenvalue target for Horn's Parallel Analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelTarget {
    /// Principal Components Analysis (full correlation matrix eigenvalues).
    Pca,
    /// Common Factor Analysis (SMC-reduced correlation matrix eigenvalues, matching `psych::fa.parallel`).
    FactorAnalysis,
}

/// Configuration for Horn's (1965) Parallel Analysis.
#[derive(Debug, Clone, Copy)]
pub struct ParallelOptions {
    pub n_iter: usize,
    pub percentile: f64,
    pub seed: u64,
    pub mode: ParallelMode,
    pub target: ParallelTarget,
}

impl Default for ParallelOptions {
    fn default() -> Self {
        Self {
            n_iter: 1000,
            percentile: 0.95,
            seed: 42,
            mode: ParallelMode::ParametricWishart,
            target: ParallelTarget::Pca,
        }
    }
}

/// Result of Horn's (1965) Parallel Analysis.
#[derive(Debug, Clone)]
pub struct ParallelResult {
    pub observed_eigenvalues: Vec<f64>,
    pub mean_random_eigenvalues: Vec<f64>,
    pub percentile_random_eigenvalues: Vec<f64>,
    pub n_retain_mean: usize,
    pub n_retain_percentile: usize,
    pub n_iter: usize,
    pub percentile: f64,
}

/// Result of Velicer's (1976) Minimum Average Partial (MAP) and Revised MAP (2000) tests.
#[derive(Debug, Clone)]
pub struct MapResult {
    /// Squared average partial correlations for `m = 0..p-1` (Velicer 1976).
    pub map_squared: Vec<f64>,
    /// Fourth-power average partial correlations for `m = 0..p-1` (Velicer, Eaton & Fava 2000).
    pub map_fourth: Vec<f64>,
    /// Recommended factor count minimizing `map_squared`.
    pub n_factors_map2: usize,
    /// Recommended factor count minimizing `map_fourth`.
    pub n_factors_map4: usize,
}

/// Replace diagonal of correlation matrix `r` in place with Squared Multiple Correlations (SMCs).
fn replace_diag_with_smc(r_data: &mut [f64], p: usize) {
    let mat = Matrix {
        nrows: p,
        ncols: p,
        data: r_data.to_vec(),
    };
    if let Ok((inv, _)) = cholesky_inverse_and_logdet(&mat) {
        for i in 0..p {
            let d = inv.get(i, i);
            let smc = if d > 1e-12 {
                (1.0 - 1.0 / d).clamp(0.0, 1.0)
            } else {
                0.0
            };
            r_data[i * p + i] = smc;
        }
    } else {
        // Fallback: maximum squared off-diagonal correlation
        for i in 0..p {
            let mut max_r2 = 0.0_f64;
            for j in 0..p {
                if i != j {
                    let v = r_data[i * p + j];
                    max_r2 = max_r2.max(v * v);
                }
            }
            r_data[i * p + i] = max_r2;
        }
    }
}

/// Run Horn's (1965) Parallel Analysis on observed data matrix `data` (`n x p`).
///
/// Uses zero-allocation Householder tridiagonalization + implicit QL (`tred1` + `tql1`)
/// inside the Monte Carlo / permutation hot loop.
pub fn horn_parallel_analysis(data: &Matrix, opts: ParallelOptions) -> Result<ParallelResult> {
    data.check_finite()?;
    let n = data.nrows;
    let p = data.ncols;
    if n <= p {
        return Err(PsychError::InvalidDimensions(format!(
            "parallel analysis requires n ({n}) > p ({p})"
        )));
    }
    if opts.n_iter == 0 {
        return Err(PsychError::InvalidParameter("n_iter must be >= 1".into()));
    }
    if !(0.0..=1.0).contains(&opts.percentile) {
        return Err(PsychError::InvalidParameter(
            "percentile must lie in [0, 1]".into(),
        ));
    }

    let obs_r = pearson_correlation(data)?;
    let mut obs_target = obs_r.data.clone();
    if opts.target == ParallelTarget::FactorAnalysis {
        replace_diag_with_smc(&mut obs_target, p);
    }
    let mut scratch = EigenScratch::new(p);
    let mut observed_eigenvalues = vec![0.0; p];
    sym_eigenvalues_only_into(&obs_target, &mut scratch, &mut observed_eigenvalues)?;

    // Run simulation loop with pre-allocated buffers (zero heap allocation in hot loop)
    let mut rng = Rng::from_seed(opts.seed);
    let mut sim_r = vec![0.0; p * p];
    let mut sim_eigs = vec![0.0; p];
    let mut sum_eigs = vec![0.0; p];
    // Store all draws per rank k for exact percentile calculation: draws[k * n_iter + it]
    let mut draws = vec![0.0; p * opts.n_iter];

    match opts.mode {
        ParallelMode::ParametricWishart => {
            // Exact Bartlett decomposition of Wishart W_p(n - 1, I_p):
            // L is lower triangular with L[i, i] ~ chi(n - 1 - i), L[i, j] ~ N(0, 1) for j < i.
            // Normalizing each row of L to unit Euclidean norm gives R = L_norm * L_norm^T
            // with the exact distribution of a sample correlation matrix of n x p iid N(0, 1).
            let mut l_mat = vec![0.0; p * p];
            for it in 0..opts.n_iter {
                for i in 0..p {
                    let row = &mut l_mat[i * p..(i + 1) * p];
                    let mut norm2 = 0.0;
                    for j in 0..i {
                        let z = rng.next_std_normal();
                        row[j] = z;
                        norm2 += z * z;
                    }
                    let diag = rng.next_chi((n - 1 - i) as f64);
                    row[i] = diag;
                    norm2 += diag * diag;
                    let inv_norm = 1.0 / norm2.sqrt();
                    for j in 0..=i {
                        row[j] *= inv_norm;
                    }
                }
                // R[i, j] = sum_{k=0..=min(i, j)} L[i, k] * L[j, k]
                for i in 0..p {
                    sim_r[i * p + i] = 1.0;
                    let ri = &l_mat[i * p..i * p + i + 1];
                    for j in 0..i {
                        let rj = &l_mat[j * p..j * p + j + 1];
                        let mut dot = 0.0;
                        for k in 0..=j {
                            dot += ri[k] * rj[k];
                        }
                        sim_r[i * p + j] = dot;
                        sim_r[j * p + i] = dot;
                    }
                }
                if opts.target == ParallelTarget::FactorAnalysis {
                    replace_diag_with_smc(&mut sim_r, p);
                }
                sym_eigenvalues_only_into(&sim_r, &mut scratch, &mut sim_eigs)?;
                for k in 0..p {
                    let ev = sim_eigs[k];
                    sum_eigs[k] += ev;
                    draws[k * opts.n_iter + it] = ev;
                }
            }
        }
        ParallelMode::Permutation => {
            let (mut z_t, _, _) = standardize_columns_transposed(data)?;
            let inv_nm1 = 1.0 / ((n - 1) as f64);
            for it in 0..opts.n_iter {
                // In-place Fisher-Yates shuffle of columns 1..p (column 0 fixed by permutation invariance)
                for j in 1..p {
                    let col = &mut z_t[j * n..(j + 1) * n];
                    for i in (1..n).rev() {
                        let swap_idx = rng.gen_range_usize(i + 1);
                        col.swap(i, swap_idx);
                    }
                }
                syrk_rows_into(&z_t, p, n, inv_nm1, &mut sim_r);
                for i in 0..p {
                    sim_r[i * p + i] = 1.0;
                }
                if opts.target == ParallelTarget::FactorAnalysis {
                    replace_diag_with_smc(&mut sim_r, p);
                }
                sym_eigenvalues_only_into(&sim_r, &mut scratch, &mut sim_eigs)?;
                for k in 0..p {
                    let ev = sim_eigs[k];
                    sum_eigs[k] += ev;
                    draws[k * opts.n_iter + it] = ev;
                }
            }
        }
    }

    let inv_iter = 1.0 / (opts.n_iter as f64);
    let mean_random_eigenvalues: Vec<f64> = sum_eigs.iter().map(|&s| s * inv_iter).collect();
    let mut percentile_random_eigenvalues = Vec::with_capacity(p);
    for k in 0..p {
        let slice = &mut draws[k * opts.n_iter..(k + 1) * opts.n_iter];
        slice.sort_by(|a, b| a.total_cmp(b));
        let pos = opts.percentile * ((opts.n_iter - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        let q = slice[lo] * (1.0 - frac) + slice[hi] * frac;
        percentile_random_eigenvalues.push(q);
    }

    let n_retain_mean = observed_eigenvalues
        .iter()
        .zip(mean_random_eigenvalues.iter())
        .take_while(|&(obs, rnd)| obs > rnd)
        .count();
    let n_retain_percentile = observed_eigenvalues
        .iter()
        .zip(percentile_random_eigenvalues.iter())
        .take_while(|&(obs, rnd)| obs > rnd)
        .count();

    Ok(ParallelResult {
        observed_eigenvalues,
        mean_random_eigenvalues,
        percentile_random_eigenvalues,
        n_retain_mean,
        n_retain_percentile,
        n_iter: opts.n_iter,
        percentile: opts.percentile,
    })
}

/// Convenience entry point for Horn's Parametric Parallel Analysis directly from a correlation
/// matrix `R` and sample size `n_obs` (no raw data matrix required).
pub fn horn_parallel_from_corr(
    r: &Matrix,
    n_obs: usize,
    opts: ParallelOptions,
) -> Result<ParallelResult> {
    if !r.is_square() || r.nrows < 2 {
        return Err(PsychError::InvalidDimensions(
            "parallel analysis requires square correlation matrix of size >= 2".into(),
        ));
    }
    let p = r.nrows;
    if n_obs <= p {
        return Err(PsychError::InvalidParameter(format!(
            "parallel analysis requires n_obs ({n_obs}) > p ({p})"
        )));
    }
    if opts.n_iter == 0 {
        return Err(PsychError::InvalidParameter("n_iter must be >= 1".into()));
    }

    let mut obs_target = r.data.clone();
    if opts.target == ParallelTarget::FactorAnalysis {
        replace_diag_with_smc(&mut obs_target, p);
    }
    let mut scratch = EigenScratch::new(p);
    let mut observed_eigenvalues = vec![0.0; p];
    sym_eigenvalues_only_into(&obs_target, &mut scratch, &mut observed_eigenvalues)?;

    let mut rng = Rng::from_seed(opts.seed);
    let mut l_mat = vec![0.0; p * p];
    let mut sim_r = vec![0.0; p * p];
    let mut sim_eigs = vec![0.0; p];
    let mut sum_eigs = vec![0.0; p];
    let mut draws = vec![0.0; p * opts.n_iter];

    for it in 0..opts.n_iter {
        for i in 0..p {
            let row = &mut l_mat[i * p..(i + 1) * p];
            let mut norm2 = 0.0;
            for j in 0..i {
                let z = rng.next_std_normal();
                row[j] = z;
                norm2 += z * z;
            }
            let diag = rng.next_chi((n_obs - 1 - i) as f64);
            row[i] = diag;
            norm2 += diag * diag;
            let inv_norm = 1.0 / norm2.sqrt();
            for j in 0..=i {
                row[j] *= inv_norm;
            }
        }
        let need_upper = opts.target == ParallelTarget::FactorAnalysis;
        for i in 0..p {
            sim_r[i * p + i] = 1.0;
            let ri = &l_mat[i * p..i * p + i + 1];
            for j in 0..i {
                let rj = &l_mat[j * p..j * p + j + 1];
                let dot = crate::linalg::dot_slice(&ri[..=j], rj);
                sim_r[i * p + j] = dot;
                if need_upper {
                    sim_r[j * p + i] = dot;
                }
            }
        }
        if opts.target == ParallelTarget::FactorAnalysis {
            replace_diag_with_smc(&mut sim_r, p);
        }
        sym_eigenvalues_only_into(&sim_r, &mut scratch, &mut sim_eigs)?;
        for k in 0..p {
            let ev = sim_eigs[k];
            sum_eigs[k] += ev;
            draws[k * opts.n_iter + it] = ev;
        }
    }

    let inv_iter = 1.0 / (opts.n_iter as f64);
    let mean_random_eigenvalues: Vec<f64> = sum_eigs.iter().map(|&s| s * inv_iter).collect();
    let mut percentile_random_eigenvalues = Vec::with_capacity(p);
    for k in 0..p {
        let slice = &mut draws[k * opts.n_iter..(k + 1) * opts.n_iter];
        slice.sort_by(|a, b| a.total_cmp(b));
        let pos = opts.percentile * ((opts.n_iter - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        percentile_random_eigenvalues.push(slice[lo] * (1.0 - frac) + slice[hi] * frac);
    }

    let n_retain_mean = observed_eigenvalues
        .iter()
        .zip(mean_random_eigenvalues.iter())
        .take_while(|&(obs, rnd)| obs > rnd)
        .count();
    let n_retain_percentile = observed_eigenvalues
        .iter()
        .zip(percentile_random_eigenvalues.iter())
        .take_while(|&(obs, rnd)| obs > rnd)
        .count();

    Ok(ParallelResult {
        observed_eigenvalues,
        mean_random_eigenvalues,
        percentile_random_eigenvalues,
        n_retain_mean,
        n_retain_percentile,
        n_iter: opts.n_iter,
        percentile: opts.percentile,
    })
}

/// Velicer's (1976) Minimum Average Partial (MAP) and Revised MAP (Velicer, Eaton & Fava 2000).
pub fn velicer_map(r: &Matrix) -> Result<MapResult> {
    if !r.is_square() || r.nrows < 3 {
        return Err(PsychError::InvalidDimensions(
            "Velicer's MAP requires a square correlation matrix of size >= 3".into(),
        ));
    }
    r.check_finite()?;
    let p = r.nrows;
    let eig = sym_eigen_desc(r)?;

    // Component loadings A[:, k] = sqrt(max(ev_k, 0)) * v_k
    let mut loadings = Matrix::zeros(p, p);
    for k in 0..p {
        let s = eig.values[k].max(0.0).sqrt();
        for i in 0..p {
            loadings.set(i, k, eig.vectors.get(i, k) * s);
        }
    }

    let denom = (p * (p - 1)) as f64;
    let mut map_squared = Vec::with_capacity(p);
    let mut map_fourth = Vec::with_capacity(p);

    // m = 0: raw off-diagonal correlations
    let mut sum2 = 0.0;
    let mut sum4 = 0.0;
    for i in 0..p {
        for j in (i + 1)..p {
            let v2 = r.get(i, j) * r.get(i, j);
            sum2 += 2.0 * v2;
            sum4 += 2.0 * v2 * v2;
        }
    }
    map_squared.push(sum2 / denom);
    map_fourth.push(sum4 / denom);

    // Incrementally partial out components m = 1..p-1: C_m = C_{m-1} - a_m a_m^T
    let mut c_partial = r.data.clone();
    for m in 0..(p - 1) {
        for i in 0..p {
            let ai = loadings.get(i, m);
            for j in 0..=i {
                let delta = ai * loadings.get(j, m);
                c_partial[i * p + j] -= delta;
                if i != j {
                    c_partial[j * p + i] -= delta;
                }
            }
        }
        let mut inv_sd = vec![0.0; p];
        let mut degenerate = false;
        for i in 0..p {
            let d = c_partial[i * p + i];
            if d <= 1e-12 {
                degenerate = true;
                break;
            }
            inv_sd[i] = 1.0 / d.sqrt();
        }
        if degenerate {
            map_squared.push(f64::INFINITY);
            map_fourth.push(f64::INFINITY);
            continue;
        }
        let mut s2 = 0.0;
        let mut s4 = 0.0;
        for i in 0..p {
            let di = inv_sd[i];
            for j in (i + 1)..p {
                let pr = (c_partial[i * p + j] * di * inv_sd[j]).clamp(-1.0, 1.0);
                let pr2 = pr * pr;
                s2 += 2.0 * pr2;
                s4 += 2.0 * pr2 * pr2;
            }
        }
        map_squared.push(s2 / denom);
        map_fourth.push(s4 / denom);
    }

    let n_factors_map2 = map_squared
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let n_factors_map4 = map_fourth
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    Ok(MapResult {
        map_squared,
        map_fourth,
        n_factors_map2,
        n_factors_map4,
    })
}

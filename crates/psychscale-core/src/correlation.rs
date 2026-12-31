use crate::data::{MissingHandling, filter_listwise};
use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, num_threads, sym_eigen_desc, syrk_rows_into};
use crate::stats::{bvn_cdf_pdf_grid, norm_cdf, norm_inv};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Options for Olsson (1979) two-step polychoric/tetrachoric correlation estimation.
#[derive(Debug, Clone, Copy)]
pub struct PolychoricOptions {
    /// Optional continuity correction added to zero cells (default `0.0` = exact Olsson MLE).
    pub continuity_correction: f64,
    /// Maximum Fisher-scoring / Newton iterations per item pair.
    pub max_iter: usize,
    /// Convergence tolerance on `|delta_rho|`.
    pub tol: f64,
    /// If `true` and the raw polychoric matrix is not positive definite, smooth it to the
    /// nearest correlation matrix with eigenvalues floored at `min_eigenvalue`.
    pub smooth_non_pd: bool,
    /// Minimum eigenvalue floor when smoothing non-PD correlation matrices.
    pub min_eigenvalue: f64,
}

impl Default for PolychoricOptions {
    fn default() -> Self {
        Self {
            continuity_correction: 0.0,
            max_iter: 40,
            tol: 1e-11,
            smooth_non_pd: false,
            min_eigenvalue: 1e-6,
        }
    }
}

/// Output of Olsson (1979) two-step polychoric/tetrachoric correlation estimation.
#[derive(Debug, Clone)]
pub struct PolychoricResult {
    /// Estimated `p x p` polychoric (or tetrachoric for binary items) correlation matrix.
    pub correlation: Matrix,
    /// Marginal normal thresholds `tau_{j, 1..K_j-1}` for each item `j`.
    pub thresholds: Vec<Vec<f64>>,
    /// Sorted distinct observed category values for each item `j`.
    pub categories: Vec<Vec<f64>>,
    /// Minimum eigenvalue of the raw polychoric matrix (before any smoothing).
    pub raw_min_eigenvalue: f64,
    /// Whether the raw polychoric matrix was strictly positive definite (`min_eig > 1e-10`).
    pub raw_is_positive_definite: bool,
    /// Whether eigenvalue smoothing was applied to `correlation`.
    pub was_smoothed: bool,
}

/// Correlation matrix computed with missing-data handling, plus pairwise observation counts.
#[derive(Debug, Clone)]
pub struct CorrelationWithN {
    pub correlation: Matrix,
    /// Row-major `p x p` matrix of pairwise valid observation counts `N_{ij}`.
    pub pairwise_n: Vec<usize>,
    pub min_n: usize,
    pub max_n: usize,
    /// Number of rows dropped under listwise deletion (`None` for pairwise deletion).
    pub n_dropped_listwise: Option<usize>,
}

/// Fast single-allocation / zero-transpose parallel mean + unbiased sample covariance computation.
///
/// For `p <= 48` (typical psychometric & survey matrices including large `N = 200k+`), avoids
/// allocating a transposed `p x n` copy by accumulating upper-triangular outer products directly
/// in parallel row stripes over `data`, staying L1-resident and saturating memory bandwidth.
/// For larger `p > 48`, uses parallel transposed standardization + cache-blocked 4x4 SYRK.
pub fn means_and_covariance(data: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    means_and_covariance_fast(data)
}

pub(crate) fn means_and_covariance_fast(data: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "covariance requires at least 2 observations".into(),
        ));
    }

    let threads = num_threads();
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);

    if p <= 48 {
        // Pass 1: Parallel row-stripe column means + fused finiteness check (saves 1 full RAM pass)
        let bad_idx = AtomicUsize::new(usize::MAX);
        let means: Vec<f64> = if threads > 1 && n * p >= 350_000 {
            let n_chunks = threads.min(n / 1024).max(1);
            let chunk = n.div_ceil(n_chunks);
            let mut partials: Vec<Vec<f64>> = (0..n_chunks).map(|_| vec![0.0; p]).collect();
            std::thread::scope(|s| {
                for (t_idx, part) in partials.iter_mut().enumerate() {
                    let start = t_idx * chunk;
                    let end = (start + chunk).min(n);
                    if start >= end {
                        continue;
                    }
                    let slice = &data.data[start * p..end * p];
                    let bad = &bad_idx;
                    s.spawn(move || {
                        let mut any_non_finite = false;
                        for row in slice.chunks_exact(p) {
                            for j in 0..p {
                                let x = row[j];
                                part[j] += x;
                                if !x.is_finite() {
                                    any_non_finite = true;
                                }
                            }
                        }
                        if any_non_finite {
                            for (offset, &x) in slice.iter().enumerate() {
                                if !x.is_finite() {
                                    bad.fetch_min(start * p + offset, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    });
                }
            });
            let bi = bad_idx.load(Ordering::Relaxed);
            if bi != usize::MAX {
                return Err(PsychError::NonFiniteData(format!(
                    "non-finite value at ({}, {})",
                    bi / p,
                    bi % p
                )));
            }
            let mut m = vec![0.0; p];
            for part in &partials {
                for j in 0..p {
                    m[j] += part[j];
                }
            }
            for v in m.iter_mut() {
                *v *= inv_n;
            }
            m
        } else {
            data.check_finite()?;
            let mut m = vec![0.0; p];
            for row in data.data.chunks_exact(p) {
                for j in 0..p {
                    m[j] += row[j];
                }
            }
            for v in m.iter_mut() {
                *v *= inv_n;
            }
            m
        };

        // Pass 2: Parallel row-stripe upper-triangle outer product accumulation (zero heap transpose)
        let mut cov_data = vec![0.0; p * p];
        if threads > 1 && n * p * p >= 4_000_000 && n >= 16_384 {
            let n_chunks = threads.min(n / 1024).max(1);
            let chunk = n.div_ceil(n_chunks);
            let mut partials: Vec<Vec<f64>> = (0..n_chunks).map(|_| vec![0.0; p * p]).collect();
            let means_ref = &means;
            std::thread::scope(|s| {
                for (t_idx, part) in partials.iter_mut().enumerate() {
                    let start = t_idx * chunk;
                    let end = (start + chunk).min(n);
                    if start >= end {
                        continue;
                    }
                    let slice = &data.data[start * p..end * p];
                    s.spawn(move || {
                        let mut dx = [0.0_f64; 48];
                        for row in slice.chunks_exact(p) {
                            for j in 0..p {
                                dx[j] = row[j] - means_ref[j];
                            }
                            for a in 0..p {
                                let da = dx[a];
                                let dst = &mut part[a * p..a * p + p];
                                for b in a..p {
                                    dst[b] += da * dx[b];
                                }
                            }
                        }
                    });
                }
            });
            for part in &partials {
                for a in 0..p {
                    for b in a..p {
                        cov_data[a * p + b] += part[a * p + b];
                    }
                }
            }
        } else {
            let mut dx = [0.0_f64; 48];
            for row in data.data.chunks_exact(p) {
                for j in 0..p {
                    dx[j] = row[j] - means[j];
                }
                for a in 0..p {
                    let da = dx[a];
                    let dst = &mut cov_data[a * p..a * p + p];
                    for b in a..p {
                        dst[b] += da * dx[b];
                    }
                }
            }
        }

        for a in 0..p {
            cov_data[a * p + a] *= inv_nm1;
            for b in (a + 1)..p {
                let v = cov_data[a * p + b] * inv_nm1;
                cov_data[a * p + b] = v;
                cov_data[b * p + a] = v;
            }
        }
        return Ok((means, Matrix::from_row_major(p, p, cov_data)?));
    }

    // Large p > 48: transposed contiguous centering + parallel blocked 4x4 SYRK
    data.check_finite()?;
    let mut centered = vec![0.0; p * n];
    let mut means = vec![0.0; p];
    if threads > 1 && n * p >= 65_536 {
        let data_ref = &data.data;
        std::thread::scope(|s| {
            let cols_per = p.div_ceil(threads);
            for (t_idx, (c_chunk, m_chunk)) in centered
                .chunks_mut(cols_per * n)
                .zip(means.chunks_mut(cols_per))
                .enumerate()
            {
                let j_start = t_idx * cols_per;
                s.spawn(move || {
                    for (local_j, mean_slot) in m_chunk.iter_mut().enumerate() {
                        let j = j_start + local_j;
                        let mut sum = 0.0;
                        for i in 0..n {
                            sum += data_ref[i * p + j];
                        }
                        let mean = sum * inv_n;
                        *mean_slot = mean;
                        let dst = &mut c_chunk[local_j * n..(local_j + 1) * n];
                        for i in 0..n {
                            dst[i] = data_ref[i * p + j] - mean;
                        }
                    }
                });
            }
        });
    } else {
        for j in 0..p {
            let mut sum = 0.0;
            for i in 0..n {
                sum += data.data[i * p + j];
            }
            let mean = sum * inv_n;
            means[j] = mean;
            let dst = &mut centered[j * n..(j + 1) * n];
            for i in 0..n {
                dst[i] = data.data[i * p + j] - mean;
            }
        }
    }
    let mut cov = vec![0.0; p * p];
    syrk_rows_into(&centered, p, n, inv_nm1, &mut cov);
    Ok((means, Matrix::from_row_major(p, p, cov)?))
}

/// Compute unbiased sample covariance matrix `S` (`1 / (n - 1)`) from an `n x p` data matrix.
pub fn covariance_matrix(data: &Matrix) -> Result<Matrix> {
    Ok(means_and_covariance_fast(data)?.1)
}

/// Standardize an `n x p` data matrix into a transposed `p x n` contiguous buffer
/// where each row `j` has mean 0 and sample variance 1 (ddof=1).
pub(crate) fn standardize_columns_transposed(
    data: &Matrix,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    data.check_finite()?;
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "standardization requires at least 2 observations".into(),
        ));
    }
    let mut z_t = vec![0.0; p * n];
    let mut means = vec![0.0; p];
    let mut sds = vec![0.0; p];
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);

    let threads = num_threads();
    if threads > 1 && n * p >= 65_536 && p >= 4 {
        let data_ref = &data.data;
        let zero_var_item = AtomicUsize::new(usize::MAX);
        std::thread::scope(|s| {
            let cols_per = p.div_ceil(threads);
            for (t_idx, ((z_chunk, m_chunk), sd_chunk)) in z_t
                .chunks_mut(cols_per * n)
                .zip(means.chunks_mut(cols_per))
                .zip(sds.chunks_mut(cols_per))
                .enumerate()
            {
                let j_start = t_idx * cols_per;
                let zvi = &zero_var_item;
                s.spawn(move || {
                    for local_j in 0..m_chunk.len() {
                        let j = j_start + local_j;
                        let mut sum = 0.0;
                        for i in 0..n {
                            sum += data_ref[i * p + j];
                        }
                        let mean = sum * inv_n;
                        m_chunk[local_j] = mean;
                        let dst = &mut z_chunk[local_j * n..(local_j + 1) * n];
                        let mut ss = 0.0;
                        for i in 0..n {
                            let d = data_ref[i * p + j] - mean;
                            dst[i] = d;
                            ss += d * d;
                        }
                        let var = ss * inv_nm1;
                        if var <= 1e-24 {
                            zvi.fetch_min(j, Ordering::Relaxed);
                            continue;
                        }
                        let sd = var.sqrt();
                        sd_chunk[local_j] = sd;
                        let inv_sd = 1.0 / sd;
                        for v in dst.iter_mut() {
                            *v *= inv_sd;
                        }
                    }
                });
            }
        });
        let bad = zero_var_item.load(Ordering::Relaxed);
        if bad != usize::MAX {
            return Err(PsychError::ZeroVariance { item: bad });
        }
        return Ok((z_t, means, sds));
    }

    for j in 0..p {
        let mut sum = 0.0;
        for i in 0..n {
            sum += data.data[i * p + j];
        }
        let mean = sum * inv_n;
        means[j] = mean;
        let dst = &mut z_t[j * n..(j + 1) * n];
        let mut ss = 0.0;
        for i in 0..n {
            let d = data.data[i * p + j] - mean;
            dst[i] = d;
            ss += d * d;
        }
        let var = ss * inv_nm1;
        if var <= 1e-24 {
            return Err(PsychError::ZeroVariance { item: j });
        }
        let sd = var.sqrt();
        sds[j] = sd;
        let inv_sd = 1.0 / sd;
        for v in dst.iter_mut() {
            *v *= inv_sd;
        }
    }
    Ok((z_t, means, sds))
}

/// Convert a covariance matrix `cov` to its Pearson correlation matrix in `O(p^2)`.
pub fn corr_from_covariance(cov: &Matrix) -> Result<Matrix> {
    let p = cov.nrows;
    let mut inv_sd = Vec::with_capacity(p);
    for j in 0..p {
        let v = cov.get(j, j);
        if v <= 1e-24 {
            return Err(PsychError::ZeroVariance { item: j });
        }
        inv_sd.push(1.0 / v.sqrt());
    }
    let mut r = vec![0.0; p * p];
    for i in 0..p {
        r[i * p + i] = 1.0;
        for j in (i + 1)..p {
            let v = (cov.get(i, j) * inv_sd[i] * inv_sd[j]).clamp(-1.0, 1.0);
            r[i * p + j] = v;
            r[j * p + i] = v;
        }
    }
    Matrix::from_row_major(p, p, r)
}

/// Compute Pearson product-moment correlation matrix from an `n x p` data matrix.
pub fn pearson_correlation(data: &Matrix) -> Result<Matrix> {
    if data.ncols <= 48 {
        let (_, cov) = means_and_covariance_fast(data)?;
        return corr_from_covariance(&cov);
    }
    let n = data.nrows;
    let p = data.ncols;
    let (z_t, _, _) = standardize_columns_transposed(data)?;
    let mut r = vec![0.0; p * p];
    syrk_rows_into(&z_t, p, n, 1.0 / ((n - 1) as f64), &mut r);
    for i in 0..p {
        r[i * p + i] = 1.0;
        for j in (i + 1)..p {
            let v = r[i * p + j].clamp(-1.0, 1.0);
            r[i * p + j] = v;
            r[j * p + i] = v;
        }
    }
    Matrix::from_row_major(p, p, r)
}

/// Compute covariance matrix with missing (`NaN`) value support (`Listwise` or `Pairwise`).
pub fn covariance_matrix_missing(data: &Matrix, missing: MissingHandling) -> Result<Matrix> {
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "covariance requires at least 2 observations".into(),
        ));
    }
    match missing {
        MissingHandling::Listwise => {
            let (clean, _) = filter_listwise(data)?;
            covariance_matrix(&clean)
        }
        MissingHandling::Pairwise => {
            let mut cov = vec![0.0; p * p];
            for i in 0..p {
                for j in i..p {
                    let mut cnt = 0usize;
                    let mut si = 0.0;
                    let mut sj = 0.0;
                    for r in 0..n {
                        let vi = data.get(r, i);
                        let vj = data.get(r, j);
                        if vi.is_finite() && vj.is_finite() {
                            si += vi;
                            sj += vj;
                            cnt += 1;
                        }
                    }
                    if cnt < 2 {
                        return Err(PsychError::InvalidDimensions(format!(
                            "pairwise covariance ({i}, {j}) has fewer than 2 valid pairs ({cnt})"
                        )));
                    }
                    let mi = si / (cnt as f64);
                    let mj = sj / (cnt as f64);
                    let mut sxy = 0.0;
                    for r in 0..n {
                        let vi = data.get(r, i);
                        let vj = data.get(r, j);
                        if vi.is_finite() && vj.is_finite() {
                            sxy += (vi - mi) * (vj - mj);
                        }
                    }
                    let v = sxy / ((cnt - 1) as f64);
                    cov[i * p + j] = v;
                    cov[j * p + i] = v;
                }
            }
            Matrix::from_row_major(p, p, cov)
        }
    }
}

/// Compute Pearson correlation matrix with missing (`NaN`) value support (`Listwise` or `Pairwise`).
pub fn pearson_correlation_missing(
    data: &Matrix,
    missing: MissingHandling,
) -> Result<CorrelationWithN> {
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "Pearson correlation requires at least 2 observations".into(),
        ));
    }
    match missing {
        MissingHandling::Listwise => {
            let (clean, dropped) = filter_listwise(data)?;
            let corr = pearson_correlation(&clean)?;
            let eff_n = clean.nrows;
            Ok(CorrelationWithN {
                correlation: corr,
                pairwise_n: vec![eff_n; p * p],
                min_n: eff_n,
                max_n: eff_n,
                n_dropped_listwise: Some(dropped),
            })
        }
        MissingHandling::Pairwise => {
            let mut r_data = vec![0.0; p * p];
            let mut pair_n = vec![0usize; p * p];
            let mut min_n = usize::MAX;
            let mut max_n = 0usize;

            for i in 0..p {
                let mut valid_i = 0usize;
                for r in 0..n {
                    if data.get(r, i).is_finite() {
                        valid_i += 1;
                    }
                }
                r_data[i * p + i] = 1.0;
                pair_n[i * p + i] = valid_i;
                min_n = min_n.min(valid_i);
                max_n = max_n.max(valid_i);

                for j in (i + 1)..p {
                    let mut cnt = 0usize;
                    let mut si = 0.0;
                    let mut sj = 0.0;
                    for r in 0..n {
                        let vi = data.get(r, i);
                        let vj = data.get(r, j);
                        if vi.is_finite() && vj.is_finite() {
                            si += vi;
                            sj += vj;
                            cnt += 1;
                        }
                    }
                    if cnt < 2 {
                        return Err(PsychError::InvalidDimensions(format!(
                            "pairwise Pearson ({i}, {j}) has fewer than 2 valid pairs ({cnt})"
                        )));
                    }
                    let mi = si / (cnt as f64);
                    let mj = sj / (cnt as f64);
                    let mut sxx = 0.0;
                    let mut syy = 0.0;
                    let mut sxy = 0.0;
                    for r in 0..n {
                        let vi = data.get(r, i);
                        let vj = data.get(r, j);
                        if vi.is_finite() && vj.is_finite() {
                            let dx = vi - mi;
                            let dy = vj - mj;
                            sxx += dx * dx;
                            syy += dy * dy;
                            sxy += dx * dy;
                        }
                    }
                    if sxx <= 1e-24 {
                        return Err(PsychError::ZeroVariance { item: i });
                    }
                    if syy <= 1e-24 {
                        return Err(PsychError::ZeroVariance { item: j });
                    }
                    let rho = (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0);
                    r_data[i * p + j] = rho;
                    r_data[j * p + i] = rho;
                    pair_n[i * p + j] = cnt;
                    pair_n[j * p + i] = cnt;
                    min_n = min_n.min(cnt);
                    max_n = max_n.max(cnt);
                }
            }
            Ok(CorrelationWithN {
                correlation: Matrix::from_row_major(p, p, r_data)?,
                pairwise_n: pair_n,
                min_n,
                max_n,
                n_dropped_listwise: None,
            })
        }
    }
}

/// Helper: compute standardized average-tie ranks for a single slice of length `n`.
fn rank_and_standardize(col: &[f64], dst: &mut [f64], order: &mut Vec<usize>) -> bool {
    let n = col.len();
    order.clear();
    order.extend(0..n);
    order.sort_by(|&a, &b| col[a].total_cmp(&col[b]));

    let mut idx = 0;
    while idx < n {
        let mut end = idx + 1;
        let val = col[order[idx]];
        while end < n && col[order[end]] == val {
            end += 1;
        }
        let avg_rank = 0.5 * ((idx + 1) + end) as f64;
        for k in idx..end {
            dst[order[k]] = avg_rank;
        }
        idx = end;
    }

    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mean: f64 = dst.iter().sum::<f64>() * inv_n;
    let mut ss = 0.0;
    for v in dst.iter_mut() {
        *v -= mean;
        ss += *v * *v;
    }
    let var = ss * inv_nm1;
    if var <= 1e-24 {
        return false;
    }
    let inv_sd = 1.0 / var.sqrt();
    for v in dst.iter_mut() {
        *v *= inv_sd;
    }
    true
}

/// Compute Spearman rank correlation matrix (with exact average-rank tie handling)
/// from an `n x p` data matrix, parallelized across columns via `std::thread::scope`.
pub fn spearman_correlation(data: &Matrix) -> Result<Matrix> {
    data.check_finite()?;
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "Spearman correlation requires at least 2 observations".into(),
        ));
    }

    let mut ranks_t = vec![0.0; p * n];
    let threads = num_threads();

    if threads > 1 && n * p >= 32_768 && p >= 2 {
        let data_ref = &data.data;
        let zero_var_item = AtomicUsize::new(usize::MAX);
        std::thread::scope(|s| {
            let cols_per = p.div_ceil(threads);
            for (t_idx, r_chunk) in ranks_t.chunks_mut(cols_per * n).enumerate() {
                let j_start = t_idx * cols_per;
                let n_local = r_chunk.len() / n;
                let zvi = &zero_var_item;
                s.spawn(move || {
                    let mut col_buf = vec![0.0; n];
                    let mut order = Vec::with_capacity(n);
                    for local_j in 0..n_local {
                        let j = j_start + local_j;
                        for i in 0..n {
                            col_buf[i] = data_ref[i * p + j];
                        }
                        let dst = &mut r_chunk[local_j * n..(local_j + 1) * n];
                        if !rank_and_standardize(&col_buf, dst, &mut order) {
                            zvi.fetch_min(j, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let bad = zero_var_item.load(Ordering::Relaxed);
        if bad != usize::MAX {
            return Err(PsychError::ZeroVariance { item: bad });
        }
    } else {
        let mut order: Vec<usize> = Vec::with_capacity(n);
        let mut col_buf = vec![0.0; n];
        for j in 0..p {
            for i in 0..n {
                col_buf[i] = data.data[i * p + j];
            }
            let dst = &mut ranks_t[j * n..(j + 1) * n];
            if !rank_and_standardize(&col_buf, dst, &mut order) {
                return Err(PsychError::ZeroVariance { item: j });
            }
        }
    }

    let mut r = vec![0.0; p * p];
    syrk_rows_into(&ranks_t, p, n, 1.0 / ((n - 1) as f64), &mut r);
    for i in 0..p {
        r[i * p + i] = 1.0;
        for j in (i + 1)..p {
            let v = r[i * p + j].clamp(-1.0, 1.0);
            r[i * p + j] = v;
            r[j * p + i] = v;
        }
    }
    Matrix::from_row_major(p, p, r)
}

/// Compute Spearman rank correlation matrix with missing (`NaN`) value support.
pub fn spearman_correlation_missing(
    data: &Matrix,
    missing: MissingHandling,
) -> Result<CorrelationWithN> {
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "Spearman correlation requires at least 2 observations".into(),
        ));
    }
    match missing {
        MissingHandling::Listwise => {
            let (clean, dropped) = filter_listwise(data)?;
            let corr = spearman_correlation(&clean)?;
            let eff_n = clean.nrows;
            Ok(CorrelationWithN {
                correlation: corr,
                pairwise_n: vec![eff_n; p * p],
                min_n: eff_n,
                max_n: eff_n,
                n_dropped_listwise: Some(dropped),
            })
        }
        MissingHandling::Pairwise => {
            let mut r_data = vec![0.0; p * p];
            let mut pair_n = vec![0usize; p * p];
            let mut min_n = usize::MAX;
            let mut max_n = 0usize;
            let mut xi = Vec::with_capacity(n);
            let mut xj = Vec::with_capacity(n);
            let mut ri = Vec::with_capacity(n);
            let mut rj = Vec::with_capacity(n);
            let mut order = Vec::with_capacity(n);

            for i in 0..p {
                let valid_i = (0..n).filter(|&r| data.get(r, i).is_finite()).count();
                r_data[i * p + i] = 1.0;
                pair_n[i * p + i] = valid_i;
                min_n = min_n.min(valid_i);
                max_n = max_n.max(valid_i);

                for j in (i + 1)..p {
                    xi.clear();
                    xj.clear();
                    for r in 0..n {
                        let vi = data.get(r, i);
                        let vj = data.get(r, j);
                        if vi.is_finite() && vj.is_finite() {
                            xi.push(vi);
                            xj.push(vj);
                        }
                    }
                    let cnt = xi.len();
                    if cnt < 2 {
                        return Err(PsychError::InvalidDimensions(format!(
                            "pairwise Spearman ({i}, {j}) has fewer than 2 valid pairs ({cnt})"
                        )));
                    }
                    ri.resize(cnt, 0.0);
                    rj.resize(cnt, 0.0);
                    if !rank_and_standardize(&xi, &mut ri, &mut order) {
                        return Err(PsychError::ZeroVariance { item: i });
                    }
                    if !rank_and_standardize(&xj, &mut rj, &mut order) {
                        return Err(PsychError::ZeroVariance { item: j });
                    }
                    let rho = (crate::linalg::dot_slice(&ri, &rj) / ((cnt - 1) as f64))
                        .clamp(-1.0, 1.0);
                    r_data[i * p + j] = rho;
                    r_data[j * p + i] = rho;
                    pair_n[i * p + j] = cnt;
                    pair_n[j * p + i] = cnt;
                    min_n = min_n.min(cnt);
                    max_n = max_n.max(cnt);
                }
            }
            Ok(CorrelationWithN {
                correlation: Matrix::from_row_major(p, p, r_data)?,
                pairwise_n: pair_n,
                min_n,
                max_n,
                n_dropped_listwise: None,
            })
        }
    }
}

/// Estimate the two-step Olsson (1979) polychoric (or tetrachoric for 2x2) correlation
/// directly from a contingency table `counts` (`kr x kc`, row-major) and marginal thresholds.
pub fn polychoric_from_table(
    counts: &[f64],
    kr: usize,
    kc: usize,
    tau_r: &[f64],
    tau_c: &[f64],
    init_rho: f64,
    max_iter: usize,
    tol: f64,
) -> f64 {
    debug_assert_eq!(counts.len(), kr * kc);
    debug_assert_eq!(tau_r.len(), kr - 1);
    debug_assert_eq!(tau_c.len(), kc - 1);

    let total_n: f64 = counts.iter().sum();
    if total_n <= 0.0 {
        return 0.0;
    }

    // Marginal CDFs at thresholds: phi_r[r] = Phi(tau_r[r-1]), phi_r[0]=0, phi_r[kr]=1
    let mut phi_r = [0.0_f64; 33];
    let mut phi_c = [0.0_f64; 33];
    let use_stack = kr <= 32 && kc <= 32;
    let mut phi_r_vec = Vec::new();
    let mut phi_c_vec = Vec::new();
    let (pr_slice, pc_slice): (&mut [f64], &mut [f64]) = if use_stack {
        (&mut phi_r[..=kr], &mut phi_c[..=kc])
    } else {
        phi_r_vec.resize(kr + 1, 0.0);
        phi_c_vec.resize(kc + 1, 0.0);
        (&mut phi_r_vec, &mut phi_c_vec)
    };
    pr_slice[0] = 0.0;
    pr_slice[kr] = 1.0;
    for r in 1..kr {
        pr_slice[r] = norm_cdf(tau_r[r - 1]);
    }
    pc_slice[0] = 0.0;
    pc_slice[kc] = 1.0;
    for c in 1..kc {
        pc_slice[c] = norm_cdf(tau_c[c - 1]);
    }

    // Stack buffers for fast Likert (<= 16 categories) grid evaluation
    let grid_len = (kr + 1) * (kc + 1);
    let mut f_stack = [0.0_f64; 289];
    let mut g_stack = [0.0_f64; 289];
    let mut f_vec = Vec::new();
    let mut g_vec = Vec::new();
    let (f_grid, g_grid): (&mut [f64], &mut [f64]) = if grid_len <= 289 {
        (&mut f_stack[..grid_len], &mut g_stack[..grid_len])
    } else {
        f_vec.resize(grid_len, 0.0);
        g_vec.resize(grid_len, 0.0);
        (&mut f_vec, &mut g_vec)
    };

    // Initialize fixed borders of F and G
    let stride = kc + 1;
    for c in 0..=kc {
        f_grid[c] = 0.0;
        f_grid[kr * stride + c] = pc_slice[c];
        g_grid[c] = 0.0;
        g_grid[kr * stride + c] = 0.0;
    }
    for r in 0..=kr {
        f_grid[r * stride] = 0.0;
        f_grid[r * stride + kc] = pr_slice[r];
        g_grid[r * stride] = 0.0;
        g_grid[r * stride + kc] = 0.0;
    }

    // Evaluate log-likelihood, score (d ell / d rho), and Fisher information I(rho)
    let eval = |rho: f64, f_grid: &mut [f64], g_grid: &mut [f64]| -> (f64, f64, f64) {
        bvn_cdf_pdf_grid(
            tau_r, tau_c, pr_slice, pc_slice, rho, f_grid, g_grid, stride,
        );
        let mut ll = 0.0;
        let mut grad = 0.0;
        let mut fisher = 0.0;
        for r in 0..kr {
            let r0 = r * stride;
            let r1 = (r + 1) * stride;
            let c_row = r * kc;
            for c in 0..kc {
                let p_rc =
                    (f_grid[r1 + c + 1] - f_grid[r0 + c + 1] - f_grid[r1 + c] + f_grid[r0 + c])
                        .max(1e-15);
                let dp_rc =
                    g_grid[r1 + c + 1] - g_grid[r0 + c + 1] - g_grid[r1 + c] + g_grid[r0 + c];
                let n_rc = counts[c_row + c];
                if n_rc > 0.0 {
                    ll += n_rc * p_rc.ln();
                    grad += n_rc * (dp_rc / p_rc);
                }
                fisher += (dp_rc * dp_rc) / p_rc;
            }
        }
        (ll, grad, total_n * fisher)
    };

    const RHO_MAX: f64 = 0.9999;
    let mut rho = init_rho.clamp(-0.95, 0.95);
    let (mut ll, mut grad, mut fisher) = eval(rho, f_grid, g_grid);

    for _ in 0..max_iter {
        if grad.abs() < 1e-12 * total_n.max(1.0) {
            break;
        }
        if (rho >= RHO_MAX && grad > 0.0) || (rho <= -RHO_MAX && grad < 0.0) {
            break;
        }
        let raw_step = if fisher > 1e-12 {
            grad / fisher
        } else {
            grad.signum() * 0.05
        };
        let mut step = raw_step.clamp(-0.35, 0.35);

        // Backtracking line search to guarantee monotone log-likelihood ascent
        let mut accepted = false;
        let mut cand_rho = rho;
        let mut cand_ll = ll;
        let mut cand_grad = grad;
        let mut cand_fisher = fisher;
        for _ in 0..16 {
            cand_rho = (rho + step).clamp(-RHO_MAX, RHO_MAX);
            if (cand_rho - rho).abs() < 1e-14 {
                break;
            }
            let (ll2, g2, f2) = eval(cand_rho, f_grid, g_grid);
            if ll2 >= ll - 1e-13 {
                cand_ll = ll2;
                cand_grad = g2;
                cand_fisher = f2;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
        let delta = (cand_rho - rho).abs();
        rho = cand_rho;
        ll = cand_ll;
        grad = cand_grad;
        fisher = cand_fisher;
        if delta < tol {
            break;
        }
    }

    rho
}

/// Compute Olsson (1979) two-step polychoric/tetrachoric correlation matrix from
/// an `n x p` matrix of ordinal/binary item responses.
/// Parallelizes the `p * (p - 1) / 2` independent pairwise MLE optimizations across
/// available CPU cores using zero-dependency `std::thread::scope`.
pub fn polychoric_correlation(data: &Matrix, opts: PolychoricOptions) -> Result<PolychoricResult> {
    data.check_finite()?;
    let n = data.nrows;
    let p = data.ncols;
    if n < 3 {
        return Err(PsychError::InvalidDimensions(
            "polychoric correlation requires at least 3 observations".into(),
        ));
    }

    // Step 1: Discover categories, encode compact contiguous p x n codes, and compute thresholds
    let mut categories: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut thresholds: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut codes: Vec<u16> = vec![0; p * n];
    let mut standardized_t: Vec<f64> = vec![0.0; p * n];

    let inv_n = 1.0 / (n as f64);
    for j in 0..p {
        let mut vals: Vec<f64> = (0..n).map(|i| data.data[i * p + j]).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        vals.dedup();
        if vals.len() < 2 {
            return Err(PsychError::ZeroVariance { item: j });
        }
        let k = vals.len();
        let mut counts = vec![0usize; k];
        let code_row = &mut codes[j * n..(j + 1) * n];
        let mut sum = 0.0;
        for i in 0..n {
            let v = data.data[i * p + j];
            sum += v;
            let idx = vals.binary_search_by(|probe| probe.total_cmp(&v)).unwrap();
            code_row[i] = idx as u16;
            counts[idx] += 1;
        }

        // Standardize original values for Pearson warm-start
        let mean = sum * inv_n;
        let z_row = &mut standardized_t[j * n..(j + 1) * n];
        let mut ss = 0.0;
        for i in 0..n {
            let d = data.data[i * p + j] - mean;
            z_row[i] = d;
            ss += d * d;
        }
        let inv_sd = 1.0 / (ss / ((n - 1) as f64)).sqrt();
        for v in z_row.iter_mut() {
            *v *= inv_sd;
        }

        // Step 1 marginal cumulative thresholds tau_r = Phi^{-1}(cum_count / n)
        let mut tau = Vec::with_capacity(k - 1);
        let mut cum = 0usize;
        for r in 0..(k - 1) {
            cum += counts[r];
            tau.push(norm_inv((cum as f64) * inv_n));
        }
        categories.push(vals);
        thresholds.push(tau);
    }

    // Step 2: Pairwise MLE across all p*(p-1)/2 pairs (parallelized via work-stealing)
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(p * (p - 1) / 2);
    for j in 0..p {
        for k in (j + 1)..p {
            pairs.push((j, k));
        }
    }
    let n_pairs = pairs.len();
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let threads = num_threads();

    let mut r_mat = Matrix::identity(p);
    if threads > 1 && n_pairs >= 15 {
        let next_idx = AtomicUsize::new(0);
        let n_workers = threads.min(n_pairs);
        let mut worker_out: Vec<Vec<(usize, usize, f64)>> =
            (0..n_workers).map(|_| Vec::new()).collect();
        let pairs_ref = &pairs;
        let codes_ref = &codes;
        let std_ref = &standardized_t;
        let cats_ref = &categories;
        let taus_ref = &thresholds;

        std::thread::scope(|s| {
            for slot in worker_out.iter_mut() {
                let counter = &next_idx;
                s.spawn(move || {
                    let mut table_buf: Vec<f64> = Vec::with_capacity(64);
                    loop {
                        // Grab small chunk of 4 pairs per atomic fetch to minimize contention
                        let start = counter.fetch_add(4, Ordering::Relaxed);
                        if start >= n_pairs {
                            break;
                        }
                        let end = (start + 4).min(n_pairs);
                        for idx in start..end {
                            let (j, k) = pairs_ref[idx];
                            let kr = cats_ref[j].len();
                            let kc = cats_ref[k].len();
                            let cj = &codes_ref[j * n..(j + 1) * n];
                            let ck = &codes_ref[k * n..(k + 1) * n];
                            let zj = &std_ref[j * n..(j + 1) * n];
                            let zk = &std_ref[k * n..(k + 1) * n];

                            let pearson_init =
                                (crate::linalg::dot_slice(zj, zk) * inv_nm1).clamp(-0.95, 0.95);
                            table_buf.clear();
                            table_buf.resize(kr * kc, 0.0);
                            for i in 0..n {
                                table_buf[(cj[i] as usize) * kc + (ck[i] as usize)] += 1.0;
                            }
                            if opts.continuity_correction > 0.0 {
                                for cell in table_buf.iter_mut() {
                                    if *cell == 0.0 {
                                        *cell = opts.continuity_correction;
                                    }
                                }
                            }
                            let rho = polychoric_from_table(
                                &table_buf,
                                kr,
                                kc,
                                &taus_ref[j],
                                &taus_ref[k],
                                pearson_init,
                                opts.max_iter,
                                opts.tol,
                            );
                            slot.push((j, k, rho));
                        }
                    }
                });
            }
        });
        for batch in worker_out {
            for (j, k, rho) in batch {
                r_mat.set(j, k, rho);
                r_mat.set(k, j, rho);
            }
        }
    } else {
        let mut table_buf: Vec<f64> = Vec::with_capacity(64);
        for &(j, k) in &pairs {
            let kr = categories[j].len();
            let kc = categories[k].len();
            let cj = &codes[j * n..(j + 1) * n];
            let ck = &codes[k * n..(k + 1) * n];
            let zj = &standardized_t[j * n..(j + 1) * n];
            let zk = &standardized_t[k * n..(k + 1) * n];

            let pearson_init = (crate::linalg::dot_slice(zj, zk) * inv_nm1).clamp(-0.95, 0.95);
            table_buf.clear();
            table_buf.resize(kr * kc, 0.0);
            for i in 0..n {
                table_buf[(cj[i] as usize) * kc + (ck[i] as usize)] += 1.0;
            }
            if opts.continuity_correction > 0.0 {
                for cell in table_buf.iter_mut() {
                    if *cell == 0.0 {
                        *cell = opts.continuity_correction;
                    }
                }
            }
            let rho = polychoric_from_table(
                &table_buf,
                kr,
                kc,
                &thresholds[j],
                &thresholds[k],
                pearson_init,
                opts.max_iter,
                opts.tol,
            );
            r_mat.set(j, k, rho);
            r_mat.set(k, j, rho);
        }
    }

    let eig = sym_eigen_desc(&r_mat)?;
    let raw_min_eigenvalue = *eig.values.last().unwrap_or(&0.0);
    let raw_is_positive_definite = raw_min_eigenvalue > 1e-10;
    let mut was_smoothed = false;
    if opts.smooth_non_pd && !raw_is_positive_definite {
        r_mat = smooth_correlation(&r_mat, opts.min_eigenvalue)?;
        was_smoothed = true;
    }

    Ok(PolychoricResult {
        correlation: r_mat,
        thresholds,
        categories,
        raw_min_eigenvalue,
        raw_is_positive_definite,
        was_smoothed,
    })
}

/// Compute Olsson (1979) two-step polychoric/tetrachoric correlation matrix with missing (`NaN`)
/// value handling (`Listwise` or `Pairwise`).
pub fn polychoric_correlation_missing(
    data: &Matrix,
    missing: MissingHandling,
    opts: PolychoricOptions,
) -> Result<PolychoricResult> {
    match missing {
        MissingHandling::Listwise => {
            let (clean, _) = filter_listwise(data)?;
            polychoric_correlation(&clean, opts)
        }
        MissingHandling::Pairwise => {
            let n = data.nrows;
            let p = data.ncols;
            let mut categories: Vec<Vec<f64>> = Vec::with_capacity(p);
            let mut thresholds: Vec<Vec<f64>> = Vec::with_capacity(p);

            for j in 0..p {
                let mut vals: Vec<f64> = (0..n)
                    .map(|i| data.get(i, j))
                    .filter(|v| v.is_finite())
                    .collect();
                if vals.len() < 3 {
                    return Err(PsychError::InvalidDimensions(format!(
                        "item {j} has fewer than 3 finite observations"
                    )));
                }
                let n_valid = vals.len();
                let mut uniq = vals.clone();
                uniq.sort_by(|a, b| a.total_cmp(b));
                uniq.dedup();
                if uniq.len() < 2 {
                    return Err(PsychError::ZeroVariance { item: j });
                }
                let mut counts = vec![0usize; uniq.len()];
                for v in &vals {
                    let idx = uniq.binary_search_by(|p| p.total_cmp(v)).unwrap();
                    counts[idx] += 1;
                }
                let mut tau = Vec::with_capacity(uniq.len() - 1);
                let mut cum = 0usize;
                for r in 0..(uniq.len() - 1) {
                    cum += counts[r];
                    tau.push(norm_inv((cum as f64) / (n_valid as f64)));
                }
                categories.push(uniq);
                thresholds.push(tau);
                vals.clear();
            }

            let mut r_mat = Matrix::identity(p);
            for j in 0..p {
                let kr = categories[j].len();
                for k in (j + 1)..p {
                    let kc = categories[k].len();
                    let mut table = vec![0.0; kr * kc];
                    let mut cnt = 0usize;
                    let mut sj = 0.0;
                    let mut sk = 0.0;
                    for i in 0..n {
                        let vj = data.get(i, j);
                        let vk = data.get(i, k);
                        if vj.is_finite() && vk.is_finite() {
                            let r_idx =
                                categories[j].binary_search_by(|p| p.total_cmp(&vj)).unwrap();
                            let c_idx =
                                categories[k].binary_search_by(|p| p.total_cmp(&vk)).unwrap();
                            table[r_idx * kc + c_idx] += 1.0;
                            sj += vj;
                            sk += vk;
                            cnt += 1;
                        }
                    }
                    if cnt < 3 {
                        return Err(PsychError::InvalidDimensions(format!(
                            "pairwise polychoric ({j}, {k}) has fewer than 3 valid pairs"
                        )));
                    }
                    let mj = sj / (cnt as f64);
                    let mk = sk / (cnt as f64);
                    let mut sxx = 0.0;
                    let mut syy = 0.0;
                    let mut sxy = 0.0;
                    for i in 0..n {
                        let vj = data.get(i, j);
                        let vk = data.get(i, k);
                        if vj.is_finite() && vk.is_finite() {
                            let dx = vj - mj;
                            let dy = vk - mk;
                            sxx += dx * dx;
                            syy += dy * dy;
                            sxy += dx * dy;
                        }
                    }
                    let init = if sxx > 1e-24 && syy > 1e-24 {
                        (sxy / (sxx * syy).sqrt()).clamp(-0.95, 0.95)
                    } else {
                        0.0
                    };
                    if opts.continuity_correction > 0.0 {
                        for cell in table.iter_mut() {
                            if *cell == 0.0 {
                                *cell = opts.continuity_correction;
                            }
                        }
                    }
                    let rho = polychoric_from_table(
                        &table,
                        kr,
                        kc,
                        &thresholds[j],
                        &thresholds[k],
                        init,
                        opts.max_iter,
                        opts.tol,
                    );
                    r_mat.set(j, k, rho);
                    r_mat.set(k, j, rho);
                }
            }

            let eig = sym_eigen_desc(&r_mat)?;
            let raw_min_eigenvalue = *eig.values.last().unwrap_or(&0.0);
            let raw_is_positive_definite = raw_min_eigenvalue > 1e-10;
            let mut was_smoothed = false;
            if opts.smooth_non_pd && !raw_is_positive_definite {
                r_mat = smooth_correlation(&r_mat, opts.min_eigenvalue)?;
                was_smoothed = true;
            }
            Ok(PolychoricResult {
                correlation: r_mat,
                thresholds,
                categories,
                raw_min_eigenvalue,
                raw_is_positive_definite,
                was_smoothed,
            })
        }
    }
}

/// Project a symmetric near-correlation matrix onto the positive-definite correlation
/// cone via eigenvalue flooring + diagonal rescaling (matching `psych::cor.smooth`).
pub fn smooth_correlation(r: &Matrix, min_eigenvalue: f64) -> Result<Matrix> {
    if !r.is_square() {
        return Err(PsychError::InvalidDimensions(
            "smooth_correlation requires square matrix".into(),
        ));
    }
    let floor = min_eigenvalue.max(1e-12);
    let eig = sym_eigen_desc(r)?;
    let p = r.nrows;
    let mut recon = Matrix::zeros(p, p);
    for k in 0..p {
        let ev = eig.values[k].max(floor);
        for i in 0..p {
            let vi = eig.vectors.get(i, k) * ev;
            for j in 0..=i {
                let delta = vi * eig.vectors.get(j, k);
                recon.data[i * p + j] += delta;
                if i != j {
                    recon.data[j * p + i] += delta;
                }
            }
        }
    }
    let inv_sd: Vec<f64> = (0..p).map(|i| 1.0 / recon.get(i, i).sqrt()).collect();
    for i in 0..p {
        recon.set(i, i, 1.0);
        for j in (i + 1)..p {
            let v = (recon.get(i, j) * inv_sd[i] * inv_sd[j]).clamp(-1.0, 1.0);
            recon.set(i, j, v);
            recon.set(j, i, v);
        }
    }
    Ok(recon)
}

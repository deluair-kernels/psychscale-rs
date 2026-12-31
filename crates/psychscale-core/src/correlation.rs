use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, sym_eigen_desc, syrk_rows_into};
use crate::stats::{bvn_cdf_pdf_grid, norm_cdf, norm_inv};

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

/// Compute unbiased sample covariance matrix `S` (`1 / (n - 1)`) from an `n x p` data matrix.
pub fn covariance_matrix(data: &Matrix) -> Result<Matrix> {
    data.check_finite()?;
    let n = data.nrows;
    let p = data.ncols;
    if n < 2 {
        return Err(PsychError::InvalidDimensions(
            "covariance requires at least 2 observations".into(),
        ));
    }
    // Transpose and mean-center into contiguous p x n buffer
    let mut centered = vec![0.0; p * n];
    let inv_n = 1.0 / (n as f64);
    for j in 0..p {
        let mut sum = 0.0;
        for i in 0..n {
            sum += data.data[i * p + j];
        }
        let mean = sum * inv_n;
        let dst = &mut centered[j * n..(j + 1) * n];
        for i in 0..n {
            dst[i] = data.data[i * p + j] - mean;
        }
    }
    let mut cov = vec![0.0; p * p];
    syrk_rows_into(&centered, p, n, 1.0 / ((n - 1) as f64), &mut cov);
    Matrix::from_row_major(p, p, cov)
}

/// Standardize an `n x p` data matrix into a transposed `p x n` contiguous buffer
/// where each row `j` has mean 0 and sample variance 1 (ddof=1).
pub(crate) fn standardize_columns_transposed(data: &Matrix) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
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

/// Compute Pearson product-moment correlation matrix from an `n x p` data matrix.
pub fn pearson_correlation(data: &Matrix) -> Result<Matrix> {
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

/// Compute Spearman rank correlation matrix (with exact average-rank tie handling)
/// from an `n x p` data matrix.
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
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut col_buf = vec![0.0; n];
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);

    for j in 0..p {
        for i in 0..n {
            col_buf[i] = data.data[i * p + j];
        }
        order.clear();
        order.extend(0..n);
        order.sort_by(|&a, &b| col_buf[a].total_cmp(&col_buf[b]));

        let dst = &mut ranks_t[j * n..(j + 1) * n];
        let mut idx = 0;
        while idx < n {
            let mut end = idx + 1;
            let val = col_buf[order[idx]];
            while end < n && col_buf[order[end]] == val {
                end += 1;
            }
            // Average 1-based rank for tied range [idx, end)
            let avg_rank = 0.5 * ((idx + 1) + end) as f64;
            for k in idx..end {
                dst[order[k]] = avg_rank;
            }
            idx = end;
        }

        // Standardize ranks in place
        let mean: f64 = dst.iter().sum::<f64>() * inv_n;
        let mut ss = 0.0;
        for v in dst.iter_mut() {
            *v -= mean;
            ss += *v * *v;
        }
        let var = ss * inv_nm1;
        if var <= 1e-24 {
            return Err(PsychError::ZeroVariance { item: j });
        }
        let inv_sd = 1.0 / var.sqrt();
        for v in dst.iter_mut() {
            *v *= inv_sd;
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
        bvn_cdf_pdf_grid(tau_r, tau_c, pr_slice, pc_slice, rho, f_grid, g_grid, stride);
        let mut ll = 0.0;
        let mut grad = 0.0;
        let mut fisher = 0.0;
        for r in 0..kr {
            let r0 = r * stride;
            let r1 = (r + 1) * stride;
            let c_row = r * kc;
            for c in 0..kc {
                let p_rc = (f_grid[r1 + c + 1] - f_grid[r0 + c + 1] - f_grid[r1 + c] + f_grid[r0 + c])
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

    // Step 2: Pairwise MLE with stack contingency tables
    let mut r_mat = Matrix::identity(p);
    let mut table_buf: Vec<f64> = Vec::with_capacity(64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);

    for j in 0..p {
        let kr = categories[j].len();
        let cj = &codes[j * n..(j + 1) * n];
        let zj = &standardized_t[j * n..(j + 1) * n];
        for k in (j + 1)..p {
            let kc = categories[k].len();
            let ck = &codes[k * n..(k + 1) * n];
            let zk = &standardized_t[k * n..(k + 1) * n];

            let pearson_init = (crate::linalg::dot_slice(zj, zk) * inv_nm1).clamp(-0.95, 0.95);

            table_buf.clear();
            table_buf.resize(kr * kc, 0.0);
            for i in 0..n {
                let r_idx = cj[i] as usize;
                let c_idx = ck[i] as usize;
                table_buf[r_idx * kc + c_idx] += 1.0;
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

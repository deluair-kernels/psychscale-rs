use crate::correlation::{
    corr_from_covariance, covariance_matrix, means_and_covariance_fast, pearson_correlation,
};
use crate::data::filter_listwise;
use crate::efa::{EfaOptions, ExtractionMethod, efa_from_corr, squared_multiple_correlations};
use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, num_threads, sym_inverse_or_pinv};
use crate::rotation::RotationMethod;
use crate::stats::{Rng, f_inv, f_sf, norm_cdf, norm_inv, z_two_sided_p};

/// Per-item reliability diagnostic ("if item deleted").
#[derive(Debug, Clone)]
pub struct ItemDeletedStat {
    pub item: usize,
    pub mean: f64,
    pub sd: f64,
    pub scale_mean_if_deleted: f64,
    pub scale_var_if_deleted: f64,
    pub raw_item_total_r: f64,
    pub corrected_item_total_r: f64,
    pub smc: f64,
    pub alpha_if_deleted: f64,
    pub std_alpha_if_deleted: f64,
}

/// Full Cronbach's alpha result with item-deleted diagnostics and Feldt (1965) confidence interval.
#[derive(Debug, Clone)]
pub struct CronbachAlphaResult {
    pub raw_alpha: f64,
    pub standardized_alpha: f64,
    pub average_inter_item_r: f64,
    pub feldt_ci_lower: f64,
    pub feldt_ci_upper: f64,
    pub conf_level: f64,
    pub n_obs: usize,
    pub n_items: usize,
    pub scale_mean: f64,
    pub scale_sd: f64,
    pub item_stats: Vec<ItemDeletedStat>,
}

/// Compute Cronbach's alpha (raw & standardized), Feldt (1965) exact confidence interval,
/// and per-item-deleted diagnostics directly from a precomputed `k x k` sample covariance matrix
/// `cov`, item `means`, and sample size `n_obs` (avoids re-scanning raw data when covariance
/// is already computed).
pub fn cronbach_alpha_from_cov(
    cov: &Matrix,
    means: &[f64],
    n_obs: usize,
    conf_level: f64,
) -> Result<CronbachAlphaResult> {
    if !cov.is_square() {
        return Err(PsychError::InvalidDimensions(
            "covariance matrix must be square".into(),
        ));
    }
    let k = cov.nrows;
    let n = n_obs;
    if n < 3 {
        return Err(PsychError::InvalidDimensions(
            "Cronbach's alpha requires at least 3 observations".into(),
        ));
    }
    if k < 2 {
        return Err(PsychError::InvalidDimensions(
            "Cronbach's alpha requires at least 2 items".into(),
        ));
    }
    if means.len() != k {
        return Err(PsychError::InvalidDimensions(format!(
            "means length ({}) must match covariance size ({k})",
            means.len()
        )));
    }
    if !(0.0..1.0).contains(&conf_level) {
        return Err(PsychError::InvalidParameter(
            "conf_level must lie in (0, 1)".into(),
        ));
    }

    let corr = corr_from_covariance(cov)?;
    let smc = squared_multiple_correlations(&corr)?;
    let scale_mean: f64 = means.iter().sum();

    let mut sum_diag = 0.0;
    let mut sum_total = 0.0;
    let mut row_cov_sums = vec![0.0; k];
    for i in 0..k {
        sum_diag += cov.get(i, i);
        let mut rs = 0.0;
        for j in 0..k {
            let c = cov.get(i, j);
            sum_total += c;
            rs += c;
        }
        row_cov_sums[i] = rs;
    }
    if sum_total <= 1e-24 {
        return Err(PsychError::SingularMatrix(
            "total scale variance is zero".into(),
        ));
    }

    let kf = k as f64;
    let raw_alpha = (kf / (kf - 1.0)) * (1.0 - sum_diag / sum_total);

    let mut sum_off_r = 0.0;
    let mut row_r_sums = vec![0.0; k];
    for i in 0..k {
        let mut rs = 0.0;
        for j in 0..k {
            if i != j {
                let r = corr.get(i, j);
                sum_off_r += r;
                rs += r;
            }
        }
        row_r_sums[i] = rs;
    }
    let avg_r = sum_off_r / (kf * (kf - 1.0));
    let standardized_alpha = (kf * avg_r) / (1.0 + (kf - 1.0) * avg_r);

    // Feldt (1965) exact CI: (1 - alpha) / (1 - alpha_hat) ~ F((n-1)(k-1), n-1)
    let sig = 1.0 - conf_level;
    let df1 = ((n - 1) * (k - 1)) as f64;
    let df2 = (n - 1) as f64;
    let f_hi = f_inv(1.0 - 0.5 * sig, df1, df2);
    let f_lo = f_inv(0.5 * sig, df1, df2);
    let feldt_ci_lower = 1.0 - (1.0 - raw_alpha) * f_hi;
    let feldt_ci_upper = 1.0 - (1.0 - raw_alpha) * f_lo;

    let scale_sd = sum_total.sqrt();
    let mut item_stats = Vec::with_capacity(k);
    for i in 0..k {
        let vi = cov.get(i, i);
        let sdi = vi.sqrt();
        let cov_i_t = row_cov_sums[i];
        let raw_r = (cov_i_t / (sdi * scale_sd)).clamp(-1.0, 1.0);

        let var_rest = (sum_total - 2.0 * cov_i_t + vi).max(0.0);
        let cov_i_rest = cov_i_t - vi;
        let corr_r = if var_rest > 1e-24 {
            (cov_i_rest / (sdi * var_rest.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let (alpha_del, std_alpha_del) = if k > 2 {
            let km1 = (k - 1) as f64;
            let diag_del = sum_diag - vi;
            let a_del = if var_rest > 1e-24 {
                (km1 / (km1 - 1.0)) * (1.0 - diag_del / var_rest)
            } else {
                f64::NAN
            };
            let off_r_del = sum_off_r - 2.0 * row_r_sums[i];
            let avg_r_del = off_r_del / (km1 * (km1 - 1.0));
            let sa_del = (km1 * avg_r_del) / (1.0 + (km1 - 1.0) * avg_r_del);
            (a_del, sa_del)
        } else {
            (f64::NAN, f64::NAN)
        };

        item_stats.push(ItemDeletedStat {
            item: i,
            mean: means[i],
            sd: sdi,
            scale_mean_if_deleted: scale_mean - means[i],
            scale_var_if_deleted: var_rest,
            raw_item_total_r: raw_r,
            corrected_item_total_r: corr_r,
            smc: smc[i],
            alpha_if_deleted: alpha_del,
            std_alpha_if_deleted: std_alpha_del,
        });
    }

    Ok(CronbachAlphaResult {
        raw_alpha,
        standardized_alpha,
        average_inter_item_r: avg_r,
        feldt_ci_lower,
        feldt_ci_upper,
        conf_level,
        n_obs: n,
        n_items: k,
        scale_mean,
        scale_sd,
        item_stats,
    })
}

/// Compute Cronbach's alpha (raw & standardized), Feldt (1965) exact confidence interval,
/// and per-item-deleted diagnostics on an `n x k` item response matrix.
pub fn cronbach_alpha(data: &Matrix, conf_level: f64) -> Result<CronbachAlphaResult> {
    let n = data.nrows;
    let k = data.ncols;
    if n < 3 {
        return Err(PsychError::InvalidDimensions(
            "Cronbach's alpha requires at least 3 observations".into(),
        ));
    }
    if k < 2 {
        return Err(PsychError::InvalidDimensions(
            "Cronbach's alpha requires at least 2 items".into(),
        ));
    }
    let (means, cov) = means_and_covariance_fast(data)?;
    cronbach_alpha_from_cov(&cov, &means, n, conf_level)
}

/// Options for McDonald's omega (`omega_t` and hierarchical `omega_h`).
#[derive(Debug, Clone, Copy)]
pub struct OmegaOptions {
    /// Number of group factors in the Schmid-Leiman bifactor model (`1` = unidimensional omega;
    /// typically `3` for multidimensional scales, matching `psych::omega` default).
    pub n_factors: usize,
    /// Extraction method for primary oblique factor analysis (default `Uls` = Minres).
    pub extraction: ExtractionMethod,
    /// Oblique rotation for primary factors (default `DirectOblimin { gamma: 0.0 }`).
    pub rotation: RotationMethod,
}

impl Default for OmegaOptions {
    fn default() -> Self {
        Self {
            n_factors: 3,
            extraction: ExtractionMethod::Uls,
            rotation: RotationMethod::DirectOblimin { gamma: 0.0 },
        }
    }
}

/// McDonald's omega total (`omega_t`) and hierarchical (`omega_h`) via Schmid-Leiman (1957).
#[derive(Debug, Clone)]
pub struct McDonaldOmegaResult {
    /// Hierarchical omega `omega_h = (sum g_i)^2 / (1^T R 1)` (proportion of variance due to `g`).
    pub omega_h: f64,
    /// Total omega `omega_t = 1 - (sum psi_i) / (1^T R 1)` (total reliable common variance).
    pub omega_t: f64,
    /// Asymptotic omega `omega_h / omega_t` (proportion of reliable variance attributable to `g`).
    pub omega_asymptotic: f64,
    /// Model-implied unidimensional / bifactor omega total `(1^T C 1) / (1^T C 1 + sum psi_i)`.
    pub omega_t_model: f64,
    /// General factor loadings `g` (`p`) from Schmid-Leiman orthogonalization.
    pub general_loadings: Vec<f64>,
    /// Orthogonalized group factor loadings `F*` (`p x m`).
    pub group_loadings: Matrix,
    /// Item uniquenesses `psi` (`p`).
    pub uniquenesses: Vec<f64>,
    /// General factor loadings on the primary factors (`m`).
    pub factor_g_loadings: Vec<f64>,
}

/// Compute McDonald's `omega_t` and hierarchical `omega_h` from a correlation matrix `R`
/// via the Schmid-Leiman (1957) bifactor transformation (Revelle & Zinbarg 2009).
pub fn mcdonald_omega_from_corr(r: &Matrix, opts: OmegaOptions) -> Result<McDonaldOmegaResult> {
    if !r.is_square() || r.nrows < 3 {
        return Err(PsychError::InvalidDimensions(
            "McDonald's omega requires a square correlation matrix of size >= 3".into(),
        ));
    }
    let p = r.nrows;
    let m = opts.n_factors.min(p - 1).max(1);
    let total_var: f64 = r.data.iter().sum();
    if total_var <= 1e-24 {
        return Err(PsychError::SingularMatrix("total standardized variance is zero".into()));
    }

    if m == 1 {
        let efa1 = efa_from_corr(
            r,
            EfaOptions {
                n_factors: 1,
                extraction: opts.extraction,
                rotation: RotationMethod::None,
                ..EfaOptions::default()
            },
        )?;
        let mut g: Vec<f64> = (0..p).map(|i| efa1.pattern.get(i, 0)).collect();
        let sum_g: f64 = g.iter().sum();
        if sum_g < 0.0 {
            for v in g.iter_mut() {
                *v = -*v;
            }
        }
        let sum_g_abs: f64 = g.iter().sum();
        let sum_psi: f64 = efa1.uniquenesses.iter().sum();
        let omega_h = (sum_g_abs * sum_g_abs) / total_var;
        let omega_t = (1.0 - sum_psi / total_var).clamp(0.0, 1.0);
        let omega_t_model = (sum_g_abs * sum_g_abs) / (sum_g_abs * sum_g_abs + sum_psi);
        return Ok(McDonaldOmegaResult {
            omega_h,
            omega_t,
            omega_asymptotic: if omega_t > 1e-12 { omega_h / omega_t } else { 0.0 },
            omega_t_model,
            general_loadings: g,
            group_loadings: Matrix::zeros(p, 1),
            uniquenesses: efa1.uniquenesses,
            factor_g_loadings: vec![1.0],
        });
    }

    // Step 1: Primary oblique EFA
    let efa = efa_from_corr(
        r,
        EfaOptions {
            n_factors: m,
            extraction: opts.extraction,
            rotation: opts.rotation,
            ..EfaOptions::default()
        },
    )?;

    // Step 2: Second-order 1-factor extraction on factor correlation matrix Phi
    let g1: Vec<f64> = if m == 2 {
        let phi12 = efa.phi.get(0, 1);
        let mag = phi12.abs().sqrt().clamp(0.0, 0.999);
        if phi12 >= 0.0 {
            vec![mag, mag]
        } else {
            vec![mag, -mag]
        }
    } else {
        let efa_g = efa_from_corr(
            &efa.phi,
            EfaOptions {
                n_factors: 1,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::None,
                ..EfaOptions::default()
            },
        )?;
        let mut v: Vec<f64> = (0..m).map(|k| efa_g.pattern.get(k, 0).clamp(-0.999, 0.999)).collect();
        if v.iter().sum::<f64>() < 0.0 {
            for x in v.iter_mut() {
                *x = -*x;
            }
        }
        v
    };

    // Step 3: Schmid-Leiman orthogonalization: g = L * g1, F* = L * diag(sqrt(1 - g1^2))
    let mut general = vec![0.0; p];
    for i in 0..p {
        let mut s = 0.0;
        for k in 0..m {
            s += efa.pattern.get(i, k) * g1[k];
        }
        general[i] = s;
    }
    if general.iter().sum::<f64>() < 0.0 {
        for v in general.iter_mut() {
            *v = -*v;
        }
    }

    let mut group = Matrix::zeros(p, m);
    for k in 0..m {
        let u_k = (1.0 - g1[k] * g1[k]).max(0.0).sqrt();
        for i in 0..p {
            group.set(i, k, efa.pattern.get(i, k) * u_k);
        }
    }

    let sum_g: f64 = general.iter().sum();
    let sum_psi: f64 = efa.uniquenesses.iter().sum();
    let omega_h = (sum_g * sum_g) / total_var;
    let omega_t = (1.0 - sum_psi / total_var).clamp(0.0, 1.0);

    // Model-implied total common variance: (sum g_i)^2 + sum_k (sum_i F*_{ik})^2
    let mut common_sum = sum_g * sum_g;
    for k in 0..m {
        let col_sum: f64 = (0..p).map(|i| group.get(i, k)).sum();
        common_sum += col_sum * col_sum;
    }
    let omega_t_model = common_sum / (common_sum + sum_psi);

    Ok(McDonaldOmegaResult {
        omega_h,
        omega_t,
        omega_asymptotic: if omega_t > 1e-12 { omega_h / omega_t } else { 0.0 },
        omega_t_model,
        general_loadings: general,
        group_loadings: group,
        uniquenesses: efa.uniquenesses,
        factor_g_loadings: g1,
    })
}

/// All 6 Guttman (1945) lower bounds to reliability (`lambda_1` through `lambda_6`).
#[derive(Debug, Clone)]
pub struct GuttmanLambdasResult {
    pub lambda_1: f64,
    pub lambda_2: f64,
    /// Identically equal to Cronbach's raw alpha.
    pub lambda_3: f64,
    /// Greatest split-half reliability.
    pub lambda_4: f64,
    /// `true` when `lambda_4` was found by exact exhaustive enumeration (`k <= 20`);
    /// `false` when multi-start local search was used (`k > 20`).
    pub lambda_4_exact: bool,
    pub lambda_5: f64,
    /// Lower bound based on item Squared Multiple Correlations (SMCs).
    pub lambda_6: f64,
}

/// Compute Guttman's `lambda_1` through `lambda_6` directly from a `k x k` item covariance matrix `S`.
pub fn guttman_lambdas_from_cov(cov: &Matrix) -> Result<GuttmanLambdasResult> {
    if !cov.is_square() || cov.nrows < 2 {
        return Err(PsychError::InvalidDimensions(
            "Guttman lambdas require a square covariance matrix of size >= 2".into(),
        ));
    }
    cov.check_finite()?;
    let k = cov.nrows;
    let kf = k as f64;

    let mut v_d = 0.0;
    let mut v_t = 0.0;
    let mut c2 = 0.0;
    let mut max_row_c2 = 0.0_f64;

    for i in 0..k {
        let sii = cov.get(i, i);
        v_d += sii;
        let mut row_c2 = 0.0;
        for j in 0..k {
            let sij = cov.get(i, j);
            v_t += sij;
            if i != j {
                let s2 = sij * sij;
                c2 += s2;
                row_c2 += s2;
            }
        }
        max_row_c2 = max_row_c2.max(row_c2);
    }
    if v_t <= 1e-24 {
        return Err(PsychError::SingularMatrix("total variance is zero".into()));
    }

    let lambda_1 = 1.0 - v_d / v_t;
    let lambda_2 = lambda_1 + ((kf / (kf - 1.0)) * c2).sqrt() / v_t;
    let lambda_3 = (kf / (kf - 1.0)) * lambda_1;
    let lambda_5 = lambda_1 + 2.0 * max_row_c2.sqrt() / v_t;

    // lambda_6 = 1 - (sum e_i^2) / V_T, where e_i^2 = S_{ii} * (1 - SMC_i) = S_{ii} / (R^{-1})_{ii}
    let mut corr = Matrix::identity(k);
    let sds: Vec<f64> = (0..k).map(|i| cov.get(i, i).max(1e-24).sqrt()).collect();
    for i in 0..k {
        for j in (i + 1)..k {
            let r = (cov.get(i, j) / (sds[i] * sds[j])).clamp(-1.0, 1.0);
            corr.set(i, j, r);
            corr.set(j, i, r);
        }
    }
    let (r_inv, _) = sym_inverse_or_pinv(&corr, 1e-10)?;
    let mut sum_e2 = 0.0;
    for i in 0..k {
        let rii = r_inv.get(i, i);
        let e2 = if rii > 1e-12 {
            (cov.get(i, i) / rii).clamp(0.0, cov.get(i, i))
        } else {
            cov.get(i, i)
        };
        sum_e2 += e2;
    }
    let lambda_6 = 1.0 - sum_e2 / v_t;

    // lambda_4 = max_{A, B} 4 * Cov(A, B) / V_T
    // Note: Cov(A, B) = 0.5 * (V_T - V_A - V_B) = sum_{i in A, j in B} S_{ij}
    let (max_cross, is_exact) = if k <= 20 {
        // Exact exhaustive enumeration over all 2^{k-1}-1 non-trivial splits (item 0 fixed in A)
        // using Gray-code incremental updates with a branchless +/-1 sign dot product.
        // Parallelized across CPU cores for k >= 15 by partitioning the top bits of the bitmask space.
        let n_masks = 1usize << (k - 1);
        let threads = num_threads();
        if threads > 1 && k >= 15 {
            let n_parts = (1usize << (k - 13).min(4)).min(threads.next_power_of_two()).max(2);
            let part_size = n_masks / n_parts;
            let cov_data = &cov.data;
            let mut part_bests = vec![f64::NEG_INFINITY; n_parts];

            std::thread::scope(|s| {
                for (p_idx, best_slot) in part_bests.iter_mut().enumerate() {
                    let start = p_idx * part_size;
                    let end = start + part_size;
                    s.spawn(move || {
                        // Compute initial Gray code and signs at step `start`
                        let mut prev_gray = start ^ (start >> 1);
                        let mut signs = [-1.0_f64; 24];
                        signs[0] = 1.0;
                        for bit in 0..(k - 1) {
                            if ((prev_gray >> bit) & 1) == 1 {
                                signs[bit + 1] = 1.0;
                            }
                        }
                        let mut cross = 0.0;
                        for i in 0..k {
                            if signs[i] > 0.0 {
                                for j in 0..k {
                                    if signs[j] < 0.0 {
                                        cross += cov_data[i * k + j];
                                    }
                                }
                            }
                        }
                        let mut local_best = if prev_gray != n_masks - 1 {
                            cross
                        } else {
                            f64::NEG_INFINITY
                        };
                        let s_slice = &mut signs[..k];
                        for step in (start + 1)..end {
                            let gray = step ^ (step >> 1);
                            let item = ((gray ^ prev_gray).trailing_zeros() as usize) + 1;
                            let new_sign = -s_slice[item];
                            s_slice[item] = new_sign;
                            let row = &cov_data[item * k..item * k + k];
                            let mut dot = 0.0;
                            for j in 0..k {
                                dot += row[j] * s_slice[j];
                            }
                            cross += row[item] - new_sign * dot;
                            if gray != n_masks - 1 && cross > local_best {
                                local_best = cross;
                            }
                            prev_gray = gray;
                        }
                        *best_slot = local_best;
                    });
                }
            });
            let best_cross = part_bests
                .into_iter()
                .fold(f64::NEG_INFINITY, |a, b| a.max(b));
            (best_cross, true)
        } else {
            let mut signs = [-1.0_f64; 24];
            signs[0] = 1.0;
            let mut cross = 0.0;
            for j in 1..k {
                cross += cov.get(0, j);
            }
            let mut best_cross = cross;
            let mut prev_gray = 0usize;
            let cov_data = &cov.data;
            let s_slice = &mut signs[..k];
            for step in 1..n_masks {
                let gray = step ^ (step >> 1);
                let item = ((gray ^ prev_gray).trailing_zeros() as usize) + 1;
                let new_sign = -s_slice[item];
                s_slice[item] = new_sign;
                let row = &cov_data[item * k..item * k + k];
                let mut dot = 0.0;
                for j in 0..k {
                    dot += row[j] * s_slice[j];
                }
                cross += row[item] - new_sign * dot;
                if gray != n_masks - 1 && cross > best_cross {
                    best_cross = cross;
                }
                prev_gray = gray;
            }
            (best_cross, true)
        }
    } else {
        // Multi-start greedy 1-flip local search (64 starts) for k > 20
        let mut rng = Rng::from_seed(1945);
        let mut best_cross = f64::NEG_INFINITY;
        let mut in_a = vec![false; k];
        for _ in 0..64 {
            let mut count_a = 0usize;
            for i in 0..k {
                let b = (rng.next_u64() & 1) == 1;
                in_a[i] = b;
                if b {
                    count_a += 1;
                }
            }
            if count_a == 0 {
                in_a[0] = true;
                count_a = 1;
            } else if count_a == k {
                in_a[k - 1] = false;
                count_a = k - 1;
            }
            let mut cross = 0.0;
            for i in 0..k {
                if in_a[i] {
                    for j in 0..k {
                        if !in_a[j] {
                            cross += cov.get(i, j);
                        }
                    }
                }
            }
            loop {
                let mut best_gain = 1e-12;
                let mut best_item = None;
                for item in 0..k {
                    if in_a[item] && count_a == 1 {
                        continue;
                    }
                    if !in_a[item] && count_a == k - 1 {
                        continue;
                    }
                    let mut gain = 0.0;
                    for j in 0..k {
                        if j == item {
                            continue;
                        }
                        if in_a[j] == in_a[item] {
                            gain += cov.get(item, j);
                        } else {
                            gain -= cov.get(item, j);
                        }
                    }
                    if gain > best_gain {
                        best_gain = gain;
                        best_item = Some(item);
                    }
                }
                if let Some(item) = best_item {
                    in_a[item] = !in_a[item];
                    if in_a[item] {
                        count_a += 1;
                    } else {
                        count_a -= 1;
                    }
                    cross += best_gain;
                } else {
                    break;
                }
            }
            if cross > best_cross {
                best_cross = cross;
            }
        }
        (best_cross, false)
    };
    let lambda_4 = (4.0 * max_cross) / v_t;

    Ok(GuttmanLambdasResult {
        lambda_1,
        lambda_2,
        lambda_3,
        lambda_4,
        lambda_4_exact: is_exact,
        lambda_5,
        lambda_6,
    })
}

/// Compute Guttman's `lambda_1..lambda_6` from an `n x k` raw item response matrix.
pub fn guttman_lambdas(data: &Matrix) -> Result<GuttmanLambdasResult> {
    let cov = covariance_matrix(data)?;
    guttman_lambdas_from_cov(&cov)
}

/// Single ICC form estimate with F-test and confidence interval.
#[derive(Debug, Clone)]
pub struct IccFormResult {
    pub shrout_fleiss_name: &'static str,
    pub mcgraw_wong_name: &'static str,
    pub value: f64,
    pub f_value: f64,
    pub df1: f64,
    pub df2: f64,
    pub p_value: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Complete ANOVA table and all 6 Shrout-Fleiss (1979) / McGraw-Wong (1996) ICC forms.
#[derive(Debug, Clone)]
pub struct IccAllResult {
    pub n_targets: usize,
    pub n_raters: usize,
    pub conf_level: f64,
    pub msr: f64,
    pub msc: f64,
    pub mse: f64,
    pub msw: f64,
    pub icc1_1: IccFormResult,
    pub icc1_k: IccFormResult,
    pub icc2_1: IccFormResult,
    pub icc2_k: IccFormResult,
    pub icc3_1: IccFormResult,
    pub icc3_k: IccFormResult,
}

/// Compute all 6 Shrout-Fleiss (1979) / McGraw-Wong (1996) Intraclass Correlation Coefficients
/// with exact F-tests, p-values, and McGraw-Wong (1996 Table 7) confidence intervals.
/// Input `ratings` is `n_targets x n_raters`.
pub fn icc_all(ratings: &Matrix, conf_level: f64) -> Result<IccAllResult> {
    let n = ratings.nrows;
    let k = ratings.ncols;
    if n < 2 || k < 2 {
        return Err(PsychError::InvalidDimensions(
            "ICC requires at least 2 targets (rows) and 2 raters (columns)".into(),
        ));
    }
    if !(0.0..1.0).contains(&conf_level) {
        return Err(PsychError::InvalidParameter(
            "conf_level must lie in (0, 1)".into(),
        ));
    }

    let nf = n as f64;
    let kf = k as f64;
    let threads = num_threads();

    let (grand_mean, ssr, ssc, sst) = if threads > 1 && n * k >= 350_000 && n >= 16_384 {
        let n_chunks = threads.min(n / 1024).max(1);
        let chunk = n.div_ceil(n_chunks);
        let data_ref = &ratings.data;

        // Pass 1: parallel column sums + total sum + fused finiteness check
        let mut col_parts: Vec<Vec<f64>> = (0..n_chunks).map(|_| vec![0.0; k]).collect();
        let mut tot_parts = vec![0.0; n_chunks];
        let bad_idx = std::sync::atomic::AtomicUsize::new(usize::MAX);

        std::thread::scope(|s| {
            for (t_idx, (cp, tp)) in col_parts.iter_mut().zip(tot_parts.iter_mut()).enumerate() {
                let start = t_idx * chunk;
                let end = (start + chunk).min(n);
                if start >= end {
                    continue;
                }
                let slice = &data_ref[start * k..end * k];
                let bad = &bad_idx;
                s.spawn(move || {
                    let mut tot = 0.0;
                    let mut any_nf = false;
                    for row in slice.chunks_exact(k) {
                        for j in 0..k {
                            let x = row[j];
                            cp[j] += x;
                            tot += x;
                            if !x.is_finite() {
                                any_nf = true;
                            }
                        }
                    }
                    if any_nf {
                        for (off, &x) in slice.iter().enumerate() {
                            if !x.is_finite() {
                                bad.fetch_min(start * k + off, std::sync::atomic::Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    *tp = tot;
                });
            }
        });
        let bi = bad_idx.load(std::sync::atomic::Ordering::Relaxed);
        if bi != usize::MAX {
            return Err(PsychError::NonFiniteData(format!(
                "non-finite value at ({}, {})",
                bi / k,
                bi % k
            )));
        }

        let total_sum: f64 = tot_parts.iter().sum();
        let gm = total_sum / (nf * kf);
        let mut col_sums = vec![0.0; k];
        for cp in &col_parts {
            for j in 0..k {
                col_sums[j] += cp[j];
            }
        }
        let ssc_v: f64 = nf
            * col_sums
                .iter()
                .map(|&cs| (cs / nf - gm).powi(2))
                .sum::<f64>();

        // Centered Pass 2 for catastrophic-cancellation-free SSR and SST
        let mut ssr_parts = vec![0.0; n_chunks];
        let mut sst_parts = vec![0.0; n_chunks];
        std::thread::scope(|s| {
            for (t_idx, (ssrp, sstp)) in ssr_parts.iter_mut().zip(sst_parts.iter_mut()).enumerate()
            {
                let start = t_idx * chunk;
                let end = (start + chunk).min(n);
                if start >= end {
                    continue;
                }
                let slice = &data_ref[start * k..end * k];
                s.spawn(move || {
                    let mut l_ssr = 0.0;
                    let mut l_sst = 0.0;
                    for row in slice.chunks_exact(k) {
                        let mut rs = 0.0;
                        for j in 0..k {
                            let d = row[j] - gm;
                            rs += d;
                            l_sst += d * d;
                        }
                        let rm_d = rs / kf;
                        l_ssr += rm_d * rm_d;
                    }
                    *ssrp = kf * l_ssr;
                    *sstp = l_sst;
                });
            }
        });
        (gm, ssr_parts.iter().sum(), ssc_v, sst_parts.iter().sum())
    } else {
        ratings.check_finite()?;
        let gm = ratings.data.iter().sum::<f64>() / (nf * kf);
        let mut row_means = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..k {
                s += ratings.get(i, j);
            }
            row_means[i] = s / kf;
        }
        let mut col_means = vec![0.0; k];
        for j in 0..k {
            let mut s = 0.0;
            for i in 0..n {
                s += ratings.get(i, j);
            }
            col_means[j] = s / nf;
        }
        let ssr_v: f64 = kf * row_means.iter().map(|&m| (m - gm).powi(2)).sum::<f64>();
        let ssc_v: f64 = nf * col_means.iter().map(|&m| (m - gm).powi(2)).sum::<f64>();
        let sst_v: f64 = ratings.data.iter().map(|&x| (x - gm).powi(2)).sum();
        (gm, ssr_v, ssc_v, sst_v)
    };
    let _ = grand_mean;
    let sse = (sst - ssr - ssc).max(0.0);
    let ssw = (ssc + sse).max(0.0);

    let df_r = nf - 1.0;
    let df_c = kf - 1.0;
    let df_e = (nf - 1.0) * (kf - 1.0);
    let df_w = nf * (kf - 1.0);

    let msr = ssr / df_r;
    let msc = ssc / df_c;
    let mse = sse / df_e;
    let msw = ssw / df_w;

    let alpha_half = 0.5 * (1.0 - conf_level);

    // 1 & 2: One-way random ICC(1,1) and ICC(1,k)
    let f1 = if msw > 1e-24 { msr / msw } else { f64::INFINITY };
    let p1 = if f1.is_finite() { f_sf(f1, df_r, df_w) } else { 0.0 };
    let f1_l = f1 / f_inv(1.0 - alpha_half, df_r, df_w);
    let f1_u = f1 * f_inv(1.0 - alpha_half, df_w, df_r);

    let v_icc1_1 = (msr - msw) / (msr + (kf - 1.0) * msw);
    let v_icc1_k = (msr - msw) / msr;

    let icc1_1 = IccFormResult {
        shrout_fleiss_name: "ICC(1,1)",
        mcgraw_wong_name: "ICC(1)",
        value: v_icc1_1,
        f_value: f1,
        df1: df_r,
        df2: df_w,
        p_value: p1,
        ci_lower: (f1_l - 1.0) / (f1_l + kf - 1.0),
        ci_upper: (f1_u - 1.0) / (f1_u + kf - 1.0),
    };
    let icc1_k = IccFormResult {
        shrout_fleiss_name: "ICC(1,k)",
        mcgraw_wong_name: "ICC(k)",
        value: v_icc1_k,
        f_value: f1,
        df1: df_r,
        df2: df_w,
        p_value: p1,
        ci_lower: 1.0 - 1.0 / f1_l,
        ci_upper: 1.0 - 1.0 / f1_u,
    };

    // 5 & 6: Two-way mixed consistency ICC(3,1) and ICC(3,k)
    let f3 = if mse > 1e-24 { msr / mse } else { f64::INFINITY };
    let p3 = if f3.is_finite() { f_sf(f3, df_r, df_e) } else { 0.0 };
    let f3_l = f3 / f_inv(1.0 - alpha_half, df_r, df_e);
    let f3_u = f3 * f_inv(1.0 - alpha_half, df_e, df_r);

    let v_icc3_1 = (msr - mse) / (msr + (kf - 1.0) * mse);
    let v_icc3_k = (msr - mse) / msr;

    let icc3_1 = IccFormResult {
        shrout_fleiss_name: "ICC(3,1)",
        mcgraw_wong_name: "ICC(C,1)",
        value: v_icc3_1,
        f_value: f3,
        df1: df_r,
        df2: df_e,
        p_value: p3,
        ci_lower: (f3_l - 1.0) / (f3_l + kf - 1.0),
        ci_upper: (f3_u - 1.0) / (f3_u + kf - 1.0),
    };
    let icc3_k = IccFormResult {
        shrout_fleiss_name: "ICC(3,k)",
        mcgraw_wong_name: "ICC(C,k)",
        value: v_icc3_k,
        f_value: f3,
        df1: df_r,
        df2: df_e,
        p_value: p3,
        ci_lower: 1.0 - 1.0 / f3_l,
        ci_upper: 1.0 - 1.0 / f3_u,
    };

    // 3 & 4: Two-way random absolute agreement ICC(2,1) and ICC(2,k) (McGraw & Wong 1996 Table 7)
    let v_icc2_1 = (msr - mse) / (msr + (kf - 1.0) * mse + (kf / nf) * (msc - mse));
    let v_icc2_k = (msr - mse) / (msr + (msc - mse) / nf);

    let (ci2_1_lo, ci2_1_hi) = if (1.0 - v_icc2_1).abs() > 1e-12 && mse > 1e-24 {
        let a = (kf * v_icc2_1) / (nf * (1.0 - v_icc2_1));
        let b = 1.0 + (kf * v_icc2_1 * (nf - 1.0)) / (nf * (1.0 - v_icc2_1));
        let num = (a * msc + b * mse).powi(2);
        let den = (a * msc).powi(2) / df_c + (b * mse).powi(2) / df_e;
        let v_df = (num / den.max(1e-24)).max(1.0);
        let f_star = f_inv(1.0 - alpha_half, df_r, v_df);
        let f_dstar = f_inv(1.0 - alpha_half, v_df, df_r);
        let denom_mid = kf * msc + (kf * nf - kf - nf) * mse;
        let lo = (nf * (msr - f_star * mse)) / (f_star * denom_mid + nf * msr);
        let hi = (nf * (f_dstar * msr - mse)) / (denom_mid + nf * f_dstar * msr);
        (lo, hi)
    } else {
        (v_icc2_1, v_icc2_1)
    };

    let (ci2_k_lo, ci2_k_hi) = if (1.0 - v_icc2_k).abs() > 1e-12 && mse > 1e-24 {
        let c = v_icc2_k / (nf * (1.0 - v_icc2_k));
        let d = 1.0 + (v_icc2_k * (nf - 1.0)) / (nf * (1.0 - v_icc2_k));
        let num = (c * msc + d * mse).powi(2);
        let den = (c * msc).powi(2) / df_c + (d * mse).powi(2) / df_e;
        let v_df = (num / den.max(1e-24)).max(1.0);
        let f_star = f_inv(1.0 - alpha_half, df_r, v_df);
        let f_dstar = f_inv(1.0 - alpha_half, v_df, df_r);
        let lo = (nf * (msr - f_star * mse)) / (f_star * (msc - mse) + nf * msr);
        let hi = (nf * (f_dstar * msr - mse)) / ((msc - mse) + nf * f_dstar * msr);
        (lo, hi)
    } else {
        (v_icc2_k, v_icc2_k)
    };

    let icc2_1 = IccFormResult {
        shrout_fleiss_name: "ICC(2,1)",
        mcgraw_wong_name: "ICC(A,1)",
        value: v_icc2_1,
        f_value: f3,
        df1: df_r,
        df2: df_e,
        p_value: p3,
        ci_lower: ci2_1_lo,
        ci_upper: ci2_1_hi,
    };
    let icc2_k = IccFormResult {
        shrout_fleiss_name: "ICC(2,k)",
        mcgraw_wong_name: "ICC(A,k)",
        value: v_icc2_k,
        f_value: f3,
        df1: df_r,
        df2: df_e,
        p_value: p3,
        ci_lower: ci2_k_lo,
        ci_upper: ci2_k_hi,
    };

    Ok(IccAllResult {
        n_targets: n,
        n_raters: k,
        conf_level,
        msr,
        msc,
        mse,
        msw,
        icc1_1,
        icc1_k,
        icc2_1,
        icc2_k,
        icc3_1,
        icc3_k,
    })
}

/// Fleiss's (1971) multi-rater Kappa result with Fleiss-Nee-Landis (1979) asymptotic SE & p-value.
#[derive(Debug, Clone)]
pub struct FleissKappaResult {
    pub kappa: f64,
    pub p_observed: f64,
    pub p_expected: f64,
    pub se_null: f64,
    pub z_stat: f64,
    pub p_value: f64,
    pub per_category_kappa: Vec<f64>,
    pub n_subjects: usize,
    pub n_raters: usize,
    pub n_categories: usize,
}

/// Compute Fleiss's (1971) kappa from a `subjects x categories` table of integer rater counts
/// (every row must sum to the same number of raters `m >= 2`).
pub fn fleiss_kappa_from_counts(counts: &[Vec<usize>]) -> Result<FleissKappaResult> {
    if counts.is_empty() || counts[0].len() < 2 {
        return Err(PsychError::InvalidDimensions(
            "Fleiss's kappa requires >= 1 subject and >= 2 categories".into(),
        ));
    }
    let n = counts.len();
    let k = counts[0].len();
    let m: usize = counts[0].iter().sum();
    if m < 2 {
        return Err(PsychError::InvalidParameter(
            "Fleiss's kappa requires at least 2 raters per subject".into(),
        ));
    }
    for (i, row) in counts.iter().enumerate() {
        if row.len() != k {
            return Err(PsychError::InvalidDimensions(format!(
                "row {i} has {} categories, expected {k}",
                row.len()
            )));
        }
        let s: usize = row.iter().sum();
        if s != m {
            return Err(PsychError::InvalidParameter(format!(
                "subject {i} has {s} raters, expected constant {m} raters"
            )));
        }
    }

    let nf = n as f64;
    let mf = m as f64;
    let total = nf * mf;

    let mut col_sums = vec![0.0; k];
    let mut sum_pi = 0.0;
    for row in counts {
        let mut sq_sum = 0.0;
        for (j, &c) in row.iter().enumerate() {
            let cf = c as f64;
            col_sums[j] += cf;
            sq_sum += cf * cf;
        }
        sum_pi += (sq_sum - mf) / (mf * (mf - 1.0));
    }
    let p_observed = sum_pi / nf;

    let mut p_expected = 0.0;
    let mut sum_p3 = 0.0;
    let mut props = vec![0.0; k];
    for j in 0..k {
        let pj = col_sums[j] / total;
        props[j] = pj;
        p_expected += pj * pj;
        sum_p3 += pj * pj * pj;
    }

    let denom = 1.0 - p_expected;
    let kappa = if denom.abs() > 1e-15 {
        (p_observed - p_expected) / denom
    } else {
        1.0
    };

    // Fleiss, Nee & Landis (1979) asymptotic SE under H_0: kappa = 0
    let var_num = p_expected - (2.0 * mf - 3.0) * p_expected * p_expected + 2.0 * (mf - 2.0) * sum_p3;
    let se_null = if denom.abs() > 1e-15 && var_num > 0.0 {
        (2.0 * var_num / (nf * mf * (mf - 1.0))).sqrt() / denom
    } else {
        0.0
    };
    let z_stat = if se_null > 1e-15 { kappa / se_null } else { 0.0 };
    let p_value = z_two_sided_p(z_stat);

    // Per-category kappa_j (Fleiss, Levin & Paik 2003, eq. 18.43)
    let mut per_category_kappa = vec![0.0; k];
    for j in 0..k {
        let pj = props[j];
        if pj > 0.0 && pj < 1.0 {
            let mut sum_nij_term = 0.0;
            for row in counts {
                let c = row[j] as f64;
                sum_nij_term += c * (mf - c);
            }
            per_category_kappa[j] = 1.0 - sum_nij_term / (nf * mf * (mf - 1.0) * pj * (1.0 - pj));
        }
    }

    Ok(FleissKappaResult {
        kappa,
        p_observed,
        p_expected,
        se_null,
        z_stat,
        p_value,
        per_category_kappa,
        n_subjects: n,
        n_raters: m,
        n_categories: k,
    })
}

/// Compute Fleiss's kappa directly from a `subjects x raters` matrix of categorical labels.
pub fn fleiss_kappa_from_ratings(ratings: &[Vec<i64>]) -> Result<FleissKappaResult> {
    if ratings.is_empty() || ratings[0].len() < 2 {
        return Err(PsychError::InvalidDimensions(
            "Fleiss's kappa requires >= 1 subject and >= 2 raters".into(),
        ));
    }
    let m = ratings[0].len();
    let mut cats: Vec<i64> = Vec::new();
    for (i, row) in ratings.iter().enumerate() {
        if row.len() != m {
            return Err(PsychError::InvalidDimensions(format!(
                "subject {i} has {} raters, expected {m}",
                row.len()
            )));
        }
        cats.extend_from_slice(row);
    }
    cats.sort_unstable();
    cats.dedup();
    let k = cats.len();
    let mut counts = vec![vec![0usize; k]; ratings.len()];
    for (i, row) in ratings.iter().enumerate() {
        for &val in row {
            let idx = cats.binary_search(&val).unwrap();
            counts[i][idx] += 1;
        }
    }
    fleiss_kappa_from_counts(&counts)
}

/// Measurement scale for Krippendorff's (2004, 2011) alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricLevel {
    Nominal,
    Ordinal,
    Interval,
    Ratio,
}

/// Result of Krippendorff's (2004, 2011) alpha reliability calculation.
#[derive(Debug, Clone)]
pub struct KrippendorffAlphaResult {
    pub alpha: f64,
    pub observed_disagreement: f64,
    pub expected_disagreement: f64,
    pub n_pairable_units: usize,
    pub n_pairable_values: usize,
    pub level: MetricLevel,
}

/// Compute Krippendorff's (2004, 2011) alpha supporting missing values (`None`),
/// arbitrary numbers of coders per unit, and all 4 measurement levels
/// (`Nominal`, `Ordinal`, `Interval`, `Ratio`).
///
/// Input `units` is indexed as `units[unit_idx][coder_idx] = Option<f64>`.
pub fn krippendorff_alpha(
    units: &[Vec<Option<f64>>],
    level: MetricLevel,
) -> Result<KrippendorffAlphaResult> {
    if units.is_empty() {
        return Err(PsychError::InvalidDimensions(
            "Krippendorff's alpha requires at least 1 unit".into(),
        ));
    }

    // Collect valid values per unit (only units with >= 2 non-missing ratings contribute)
    let mut valid_units: Vec<Vec<f64>> = Vec::with_capacity(units.len());
    let mut all_vals: Vec<f64> = Vec::new();
    for unit in units {
        let mut vals = Vec::new();
        for opt in unit {
            if let Some(v) = *opt {
                if !v.is_finite() {
                    return Err(PsychError::NonFiniteData(
                        "non-finite value in Krippendorff ratings".into(),
                    ));
                }
                vals.push(v);
            }
        }
        if vals.len() >= 2 {
            all_vals.extend_from_slice(&vals);
            valid_units.push(vals);
        }
    }

    let n_pairable_units = valid_units.len();
    let n_total = all_vals.len();
    if n_pairable_units == 0 || n_total < 2 {
        return Err(PsychError::InvalidDimensions(
            "Krippendorff's alpha requires at least one unit with >= 2 valid ratings".into(),
        ));
    }

    // Sort unique values & their total pairable frequencies n_c
    all_vals.sort_by(|a, b| a.total_cmp(b));
    let mut uniq_vals: Vec<f64> = Vec::new();
    let mut freq: Vec<f64> = Vec::new();
    for &v in &all_vals {
        if let Some(&last) = uniq_vals.last()
            && (v - last).abs() == 0.0
        {
            *freq.last_mut().unwrap() += 1.0;
        } else {
            uniq_vals.push(v);
            freq.push(1.0);
        }
    }
    let v_len = uniq_vals.len();

    // For Ordinal level, precompute Krippendorff (2011) mid-ranks R_a = sum_{g<=a} n_g - 0.5*n_a
    let mut mid_ranks = vec![0.0; v_len];
    let mut cum = 0.0;
    for a in 0..v_len {
        cum += freq[a];
        mid_ranks[a] = cum - 0.5 * freq[a];
    }

    let delta2 = |idx_a: usize, idx_b: usize| -> f64 {
        if idx_a == idx_b {
            return 0.0;
        }
        match level {
            MetricLevel::Nominal => 1.0,
            MetricLevel::Ordinal => {
                let d = mid_ranks[idx_a] - mid_ranks[idx_b];
                d * d
            }
            MetricLevel::Interval => {
                let d = uniq_vals[idx_a] - uniq_vals[idx_b];
                d * d
            }
            MetricLevel::Ratio => {
                let va = uniq_vals[idx_a];
                let vb = uniq_vals[idx_b];
                let denom = va + vb;
                if denom.abs() < 1e-15 {
                    0.0
                } else {
                    let r = (va - vb) / denom;
                    r * r
                }
            }
        }
    };

    // Observed disagreement: D_o = (1 / n) * sum_u (1 / (m_u - 1)) * sum_{a != b} delta^2(v_a, v_b)
    let mut do_num = 0.0;
    for u in &valid_units {
        let mu = u.len();
        let inv_m1 = 1.0 / ((mu - 1) as f64);
        let idxs: Vec<usize> = u
            .iter()
            .map(|&v| uniq_vals.binary_search_by(|p| p.total_cmp(&v)).unwrap())
            .collect();
        let mut unit_sum = 0.0;
        for a in 0..mu {
            for b in (a + 1)..mu {
                unit_sum += 2.0 * delta2(idxs[a], idxs[b]);
            }
        }
        do_num += unit_sum * inv_m1;
    }
    let nf = n_total as f64;
    let d_o = do_num / nf;

    // Expected disagreement: D_e = (1 / (n * (n - 1))) * sum_{c != k} n_c * n_k * delta^2(c, k)
    let mut de_num = 0.0;
    for a in 0..v_len {
        let fa = freq[a];
        for b in (a + 1)..v_len {
            de_num += 2.0 * fa * freq[b] * delta2(a, b);
        }
    }
    let d_e = de_num / (nf * (nf - 1.0));

    let alpha = if d_e > 1e-24 {
        1.0 - d_o / d_e
    } else if d_o <= 1e-24 {
        1.0
    } else {
        0.0
    };

    Ok(KrippendorffAlphaResult {
        alpha,
        observed_disagreement: d_o,
        expected_disagreement: d_e,
        n_pairable_units,
        n_pairable_values: n_total,
        level,
    })
}

/// Nonparametric bootstrap confidence interval (percentile + BCa bias-corrected).
#[derive(Debug, Clone)]
pub struct BootstrapCi {
    pub estimate: f64,
    pub se: f64,
    pub bias: f64,
    pub ci_lower_percentile: f64,
    pub ci_upper_percentile: f64,
    pub ci_lower_bc: f64,
    pub ci_upper_bc: f64,
    pub conf_level: f64,
    pub n_boot: usize,
}

/// Listwise Cronbach's alpha for matrices containing missing (`NaN`) values.
/// Returns `(CronbachAlphaResult, n_dropped_rows)`.
pub fn cronbach_alpha_missing(data: &Matrix, conf_level: f64) -> Result<(CronbachAlphaResult, usize)> {
    let (clean, dropped) = filter_listwise(data)?;
    Ok((cronbach_alpha(&clean, conf_level)?, dropped))
}

/// Listwise all-6 ICC forms for rating matrices containing missing (`NaN`) values.
/// Returns `(IccAllResult, n_dropped_targets)`.
pub fn icc_all_missing(ratings: &Matrix, conf_level: f64) -> Result<(IccAllResult, usize)> {
    let (clean, dropped) = filter_listwise(ratings)?;
    Ok((icc_all(&clean, conf_level)?, dropped))
}

/// Compute McDonald's `omega_t` and `omega_h` directly from raw item data (listwise deletion on `NaN`).
pub fn mcdonald_omega_from_data(data: &Matrix, opts: OmegaOptions) -> Result<McDonaldOmegaResult> {
    let (clean, _) = filter_listwise(data)?;
    let r = pearson_correlation(&clean)?;
    mcdonald_omega_from_corr(&r, opts)
}

fn summarize_bootstrap(estimate: f64, mut draws: Vec<f64>, conf_level: f64) -> BootstrapCi {
    draws.retain(|v| v.is_finite());
    draws.sort_by(|a, b| a.total_cmp(b));
    let b = draws.len();
    let bf = b as f64;
    let mean = draws.iter().sum::<f64>() / bf;
    let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (bf - 1.0).max(1.0);
    let se = var.sqrt();
    let bias = mean - estimate;

    let quantile = |p: f64| -> f64 {
        let pos = p.clamp(0.0, 1.0) * ((b - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let f = pos - (lo as f64);
        draws[lo] * (1.0 - f) + draws[hi] * f
    };

    let alpha_half = 0.5 * (1.0 - conf_level);
    let ci_lower_percentile = quantile(alpha_half);
    let ci_upper_percentile = quantile(1.0 - alpha_half);

    // Bias-corrected (BC) quantiles: z0 = Phi^{-1}(prop(boot < estimate))
    let less = draws.iter().filter(|&&x| x < estimate).count() as f64;
    let prop = (less / bf).clamp(1.0 / (2.0 * bf), 1.0 - 1.0 / (2.0 * bf));
    let z0 = norm_inv(prop);
    let z_lo = norm_inv(alpha_half);
    let z_hi = norm_inv(1.0 - alpha_half);
    let ci_lower_bc = quantile(norm_cdf(2.0 * z0 + z_lo));
    let ci_upper_bc = quantile(norm_cdf(2.0 * z0 + z_hi));

    BootstrapCi {
        estimate,
        se,
        bias,
        ci_lower_percentile,
        ci_upper_percentile,
        ci_lower_bc,
        ci_upper_bc,
        conf_level,
        n_boot: b,
    }
}

/// Parallel nonparametric bootstrap confidence interval (percentile + bias-corrected)
/// for Cronbach's raw alpha using deterministic per-replicate seeding.
pub fn bootstrap_cronbach_alpha(
    data: &Matrix,
    conf_level: f64,
    n_boot: usize,
    seed: u64,
) -> Result<BootstrapCi> {
    data.check_finite()?;
    if n_boot < 20 {
        return Err(PsychError::InvalidParameter("n_boot must be >= 20".into()));
    }
    let base = cronbach_alpha(data, conf_level)?;
    let n = data.nrows;
    let k = data.ncols;
    let kf = k as f64;
    let threads = num_threads();
    let n_workers = threads.min(n_boot).max(1);
    let chunk = n_boot.div_ceil(n_workers);
    let mut draws = vec![0.0; n_boot];
    let data_ref = &data.data;

    std::thread::scope(|s| {
        for (w_idx, slot) in draws.chunks_mut(chunk).enumerate() {
            let base_b = w_idx * chunk;
            s.spawn(move || {
                // Fast O(n * k) single-pass raw alpha per bootstrap replicate:
                // alpha = (k / (k - 1)) * (1 - sum_j Var(X_j) / Var(sum_j X_j))
                let mut sum_j = vec![0.0; k];
                let mut sum_j2 = vec![0.0; k];
                let nf = n as f64;
                for (loc, out) in slot.iter_mut().enumerate() {
                    let b_idx = base_b + loc;
                    let mut rng =
                        Rng::from_seed(seed.wrapping_add((b_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    sum_j.fill(0.0);
                    sum_j2.fill(0.0);
                    let mut sum_t = 0.0;
                    let mut sum_t2 = 0.0;
                    for _ in 0..n {
                        let r = rng.gen_range_usize(n);
                        let row = &data_ref[r * k..(r + 1) * k];
                        let mut tot = 0.0;
                        for j in 0..k {
                            let x = row[j];
                            sum_j[j] += x;
                            sum_j2[j] += x * x;
                            tot += x;
                        }
                        sum_t += tot;
                        sum_t2 += tot * tot;
                    }
                    let var_t = sum_t2 - (sum_t * sum_t) / nf;
                    let mut sum_var_j = 0.0;
                    for j in 0..k {
                        sum_var_j += (sum_j2[j] - (sum_j[j] * sum_j[j]) / nf).max(0.0);
                    }
                    *out = if var_t > 1e-24 {
                        (kf / (kf - 1.0)) * (1.0 - sum_var_j / var_t)
                    } else {
                        f64::NAN
                    };
                }
            });
        }
    });

    Ok(summarize_bootstrap(base.raw_alpha, draws, conf_level))
}

/// Parallel nonparametric bootstrap confidence intervals for McDonald's `omega_h` and `omega_t`.
pub fn bootstrap_omega(
    data: &Matrix,
    opts: OmegaOptions,
    conf_level: f64,
    n_boot: usize,
    seed: u64,
) -> Result<(BootstrapCi, BootstrapCi)> {
    data.check_finite()?;
    if n_boot < 20 {
        return Err(PsychError::InvalidParameter("n_boot must be >= 20".into()));
    }
    let r_base = pearson_correlation(data)?;
    let base = mcdonald_omega_from_corr(&r_base, opts)?;
    let n = data.nrows;
    let p = data.ncols;
    let threads = num_threads();
    let n_workers = threads.min(n_boot).max(1);
    let chunk = n_boot.div_ceil(n_workers);
    let mut draws_h = vec![f64::NAN; n_boot];
    let mut draws_t = vec![f64::NAN; n_boot];
    let data_ref = &data.data;

    std::thread::scope(|s| {
        for (w_idx, (sh, st)) in draws_h
            .chunks_mut(chunk)
            .zip(draws_t.chunks_mut(chunk))
            .enumerate()
        {
            let base_b = w_idx * chunk;
            s.spawn(move || {
                let mut boot_buf = vec![0.0; n * p];
                for loc in 0..sh.len() {
                    let b_idx = base_b + loc;
                    let mut rng =
                        Rng::from_seed(seed.wrapping_add((b_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                    for i in 0..n {
                        let r_idx = rng.gen_range_usize(n);
                        boot_buf[i * p..(i + 1) * p]
                            .copy_from_slice(&data_ref[r_idx * p..(r_idx + 1) * p]);
                    }
                    let mat = Matrix {
                        nrows: n,
                        ncols: p,
                        data: boot_buf.clone(),
                    };
                    if let Ok(r_b) = pearson_correlation(&mat)
                        && let Ok(om) = mcdonald_omega_from_corr(&r_b, opts)
                    {
                        sh[loc] = om.omega_h;
                        st[loc] = om.omega_t;
                    }
                }
            });
        }
    });

    Ok((
        summarize_bootstrap(base.omega_h, draws_h, conf_level),
        summarize_bootstrap(base.omega_t, draws_t, conf_level),
    ))
}

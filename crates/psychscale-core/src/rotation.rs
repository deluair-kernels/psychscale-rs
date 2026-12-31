use crate::error::{PsychError, Result};
use crate::linalg::{Matrix, lu_inverse, lu_solve, polar_orthogonal};
use crate::stats::Rng;

/// Orthogonal and oblique factor rotation criteria.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RotationMethod {
    /// No rotation.
    None,
    /// Orthogonal Varimax (Kaiser 1958; Orthomax `gamma = 1`).
    Varimax,
    /// Orthogonal Quartimax (Orthomax `gamma = 0`).
    Quartimax,
    /// Orthogonal Equamax (Orthomax `gamma = m / 2`).
    Equamax,
    /// Oblique Direct Oblimin (Jennrich & Sampson 1966; `gamma = 0.0` is Quartimin / SPSS default).
    DirectOblimin { gamma: f64 },
    /// Oblique Promax (Hendrickson & White 1964; standard `power = 4.0`).
    Promax { power: f64 },
    /// Oblique Geomin (Yates 1987; Browne 2001; default `epsilon = 0.01`, multi-start).
    Geomin {
        epsilon: f64,
        n_starts: usize,
        seed: u64,
    },
}

/// Configuration for `rotate_loadings`.
#[derive(Debug, Clone, Copy)]
pub struct RotationOptions {
    pub method: RotationMethod,
    /// Apply Kaiser row normalization before rotation and denormalize after.
    pub kaiser_normalize: bool,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for RotationOptions {
    fn default() -> Self {
        Self {
            method: RotationMethod::Varimax,
            kaiser_normalize: true,
            max_iter: 1000,
            tol: 1e-7,
        }
    }
}

/// Output of factor rotation.
#[derive(Debug, Clone)]
pub struct RotationResult {
    /// Rotated pattern matrix `L` (`p x m`).
    pub pattern: Matrix,
    /// Structure matrix `S = L * Phi` (`p x m`).
    pub structure: Matrix,
    /// Factor correlation matrix `Phi` (`m x m`; identity for orthogonal rotations).
    pub phi: Matrix,
    /// Rotation matrix `T` (`m x m`; `L = A * T` for orthogonal, `L = A * (T^T)^{-1}` for oblique).
    pub rotation_matrix: Matrix,
    /// Final rotation criterion value `Q(L)`.
    pub criterion: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Apply Kaiser row normalization `A_norm[i, :] = A[i, :] / ||A[i, :]||_2`, returning `(A_norm, row_norms)`.
fn kaiser_normalize_rows(a: &Matrix) -> (Matrix, Vec<f64>) {
    let p = a.nrows;
    let m = a.ncols;
    let mut out = a.clone();
    let mut norms = vec![1.0; p];
    for i in 0..p {
        let mut s2 = 0.0;
        for j in 0..m {
            let v = a.get(i, j);
            s2 += v * v;
        }
        let h = s2.sqrt();
        if h > 1e-12 {
            norms[i] = h;
            let inv = 1.0 / h;
            for j in 0..m {
                out.set(i, j, a.get(i, j) * inv);
            }
        }
    }
    (out, norms)
}

fn kaiser_denormalize_rows(a: &mut Matrix, norms: &[f64]) {
    let p = a.nrows;
    let m = a.ncols;
    for i in 0..p {
        let h = norms[i];
        for j in 0..m {
            a.set(i, j, a.get(i, j) * h);
        }
    }
}

/// Orthomax criterion and gradient `Q_gamma(L)` (minimized by Jennrich Orthogonal GPA):
/// `Q = -1/4 * (sum_{i,j} L_{ij}^4 - (gamma / p) * sum_j (sum_i L_{ij}^2)^2)`
/// `G_Q = -L * (L^2 - (gamma / p) * 1 * col_sum(L^2)^T)`
fn orthomax_criterion_and_grad(l: &Matrix, gamma: f64) -> (f64, Matrix) {
    let p = l.nrows;
    let m = l.ncols;
    let mut col_ss = vec![0.0; m];
    let mut sum_l4 = 0.0;
    for i in 0..p {
        for j in 0..m {
            let l2 = l.get(i, j).powi(2);
            col_ss[j] += l2;
            sum_l4 += l2 * l2;
        }
    }
    let scale = gamma / (p as f64);
    let sum_col_ss2: f64 = col_ss.iter().map(|&s| s * s).sum();
    let crit = -0.25 * (sum_l4 - scale * sum_col_ss2);

    let mut gq = Matrix::zeros(p, m);
    for i in 0..p {
        for j in 0..m {
            let lij = l.get(i, j);
            gq.set(i, j, -lij * (lij * lij - scale * col_ss[j]));
        }
    }
    (crit, gq)
}

/// Direct Oblimin criterion and gradient (Jennrich & Sampson 1966):
/// `Q = 1/4 * <L^2, (I - (gamma/p) 11^T) L^2 N>`, `N = 11^T - I`.
fn oblimin_criterion_and_grad(l: &Matrix, gamma: f64) -> (f64, Matrix) {
    let p = l.nrows;
    let m = l.ncols;
    let mut l2 = Matrix::zeros(p, m);
    let mut col_sum = vec![0.0; m];
    for i in 0..p {
        for j in 0..m {
            let v = l.get(i, j).powi(2);
            l2.set(i, j, v);
            col_sum[j] += v;
        }
    }
    // C = (I - (gamma / p) 11^T) L^2
    let scale = gamma / (p as f64);
    let mut c_mat = Matrix::zeros(p, m);
    for i in 0..p {
        for j in 0..m {
            c_mat.set(i, j, l2.get(i, j) - scale * col_sum[j]);
        }
    }
    // X = C * N where N = 11^T - I => X[i, j] = (sum_k C[i, k]) - C[i, j]
    let mut crit = 0.0;
    let mut gq = Matrix::zeros(p, m);
    for i in 0..p {
        let row_sum: f64 = (0..m).map(|k| c_mat.get(i, k)).sum();
        for j in 0..m {
            let x_ij = row_sum - c_mat.get(i, j);
            crit += l2.get(i, j) * x_ij;
            gq.set(i, j, l.get(i, j) * x_ij);
        }
    }
    (0.25 * crit, gq)
}

/// Geomin criterion and gradient (Yates 1987; Browne 2001):
/// `Q = sum_i (prod_j (L_{ij}^2 + eps))^{1/m}`.
fn geomin_criterion_and_grad(l: &Matrix, eps: f64) -> (f64, Matrix) {
    let p = l.nrows;
    let m = l.ncols;
    let inv_m = 1.0 / (m as f64);
    let mut crit = 0.0;
    let mut gq = Matrix::zeros(p, m);
    for i in 0..p {
        let mut log_prod = 0.0;
        for j in 0..m {
            let v = l.get(i, j);
            log_prod += (v * v + eps).ln();
        }
        let geom = (log_prod * inv_m).exp();
        crit += geom;
        let coeff = 2.0 * inv_m * geom;
        for j in 0..m {
            let v = l.get(i, j);
            gq.set(i, j, coeff * v / (v * v + eps));
        }
    }
    (crit, gq)
}

/// Jennrich (2001) Orthogonal Gradient Projection Algorithm (GPA) over `T in O(m)`.
fn gpa_orthogonal<F>(
    a: &Matrix,
    t_init: Matrix,
    max_iter: usize,
    tol: f64,
    crit_grad: F,
) -> Result<(Matrix, Matrix, f64, usize, bool)>
where
    F: Fn(&Matrix) -> (f64, Matrix),
{
    let m = a.ncols;
    let mut t = t_init;
    let mut l = a.matmul(&t)?;
    let (mut f, mut gq) = crit_grad(&l);
    let mut g = a.t_matmul(&gq)?;
    let mut alpha = 1.0;
    let mut converged = false;
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;
        // Symmetric skew projection onto tangent space of O(m):
        // M = T^T * G, S = 0.5 * (M + M^T), G_p = G - T * S
        let mt = t.t_matmul(&g)?;
        let mut sym_m = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                sym_m.set(i, j, 0.5 * (mt.get(i, j) + mt.get(j, i)));
            }
        }
        let ts = t.matmul(&sym_m)?;
        let mut gp = Matrix::zeros(m, m);
        for i in 0..m * m {
            gp.data[i] = g.data[i] - ts.data[i];
        }
        let s = gp.frobenius_norm();
        if s < tol {
            converged = true;
            break;
        }
        alpha *= 2.0;
        let mut accepted = false;
        for _ in 0..25 {
            let mut x = Matrix::zeros(m, m);
            for i in 0..m * m {
                x.data[i] = t.data[i] - alpha * gp.data[i];
            }
            let t_try = polar_orthogonal(&x)?;
            let l_try = a.matmul(&t_try)?;
            let (f_try, gq_try) = crit_grad(&l_try);
            if f_try < f - 0.5 * s * s * alpha * 1e-4 {
                t = t_try;
                l = l_try;
                f = f_try;
                gq = gq_try;
                g = a.t_matmul(&gq)?;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Ok((l, t, f, iterations, converged))
}

/// Normalize every column of an `m x m` matrix to unit Euclidean norm (oblique manifold projection).
fn normalize_columns(mat: &mut Matrix) {
    let m = mat.nrows;
    for j in 0..m {
        let mut s2 = 0.0;
        for i in 0..m {
            let v = mat.get(i, j);
            s2 += v * v;
        }
        let norm = s2.sqrt().max(1e-15);
        let inv = 1.0 / norm;
        for i in 0..m {
            mat.set(i, j, mat.get(i, j) * inv);
        }
    }
}

/// Jennrich (2002) Oblique Gradient Projection Algorithm (GPA) over `T in OB(m)`.
/// Pattern matrix `L = A * (T^T)^{-1}`, factor correlation matrix `Phi = T^T * T`.
fn gpa_oblique<F>(
    a: &Matrix,
    t_init: Matrix,
    max_iter: usize,
    tol: f64,
    crit_grad: F,
) -> Result<(Matrix, Matrix, f64, usize, bool)>
where
    F: Fn(&Matrix) -> (f64, Matrix),
{
    let m = a.ncols;
    let mut t = t_init;
    normalize_columns(&mut t);

    let mut t_inv = lu_inverse(&t)?;
    // L = A * (T^T)^{-1} = A * (T^{-1})^T
    let mut l = a.matmul_t(&t_inv)?;
    let (mut f, mut gq) = crit_grad(&l);
    // Gradient w.r.t. T (Jennrich 2002 eq. 5): G = -(L^T * G_Q * T^{-1})^T
    let lt_gq = l.t_matmul(&gq)?;
    let mut g = lt_gq.matmul(&t_inv)?.transpose();
    for v in g.data.iter_mut() {
        *v = -*v;
    }

    let mut alpha = 1.0;
    let mut converged = false;
    let mut iterations = 0;

    for iter in 0..max_iter {
        iterations = iter + 1;
        // Tangent projection on unit-column-norm manifold: G_p = G - T * diag(col_dot(T, G))
        let mut gp = Matrix::zeros(m, m);
        for j in 0..m {
            let mut dot = 0.0;
            for i in 0..m {
                dot += t.get(i, j) * g.get(i, j);
            }
            for i in 0..m {
                gp.set(i, j, g.get(i, j) - t.get(i, j) * dot);
            }
        }
        let s = gp.frobenius_norm();
        if s < tol {
            converged = true;
            break;
        }
        alpha *= 2.0;
        let mut accepted = false;
        for _ in 0..25 {
            let mut t_try = Matrix::zeros(m, m);
            for i in 0..m * m {
                t_try.data[i] = t.data[i] - alpha * gp.data[i];
            }
            normalize_columns(&mut t_try);
            let Ok(t_inv_try) = lu_inverse(&t_try) else {
                alpha *= 0.5;
                continue;
            };
            let l_try = a.matmul_t(&t_inv_try)?;
            let (f_try, gq_try) = crit_grad(&l_try);
            if f_try < f - 0.5 * s * s * alpha * 1e-4 {
                t = t_try;
                t_inv = t_inv_try;
                l = l_try;
                f = f_try;
                gq = gq_try;
                let lt_gq_n = l.t_matmul(&gq)?;
                g = lt_gq_n.matmul(&t_inv)?.transpose();
                for v in g.data.iter_mut() {
                    *v = -*v;
                }
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    Ok((l, t, f, iterations, converged))
}

/// Generate a random Haar-distributed `m x m` orthogonal matrix for Geomin multi-start.
fn random_orthogonal(m: usize, rng: &mut Rng) -> Result<Matrix> {
    let mut g = Matrix::zeros(m, m);
    for v in g.data.iter_mut() {
        *v = rng.next_std_normal();
    }
    polar_orthogonal(&g)
}

/// Canonicalize rotated factors: order descending by variance explained (`diag(S^T L)`)
/// and flip column signs so the sum of loadings in each column is non-negative.
fn canonicalize_factors(
    mut pattern: Matrix,
    mut phi: Matrix,
    mut rot: Matrix,
) -> Result<(Matrix, Matrix, Matrix, Matrix)> {
    let p = pattern.nrows;
    let m = pattern.ncols;
    let structure_init = pattern.matmul(&phi)?;
    let mut ss: Vec<(usize, f64)> = (0..m)
        .map(|k| {
            let mut val = 0.0;
            for i in 0..p {
                val += structure_init.get(i, k) * pattern.get(i, k);
            }
            (k, val)
        })
        .collect();
    ss.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut pat_ord = Matrix::zeros(p, m);
    let mut phi_ord = Matrix::zeros(m, m);
    let mut rot_ord = Matrix::zeros(m, m);
    let mut signs = vec![1.0; m];

    for (new_k, &(old_k, _)) in ss.iter().enumerate() {
        let mut col_sum = 0.0;
        for i in 0..p {
            col_sum += pattern.get(i, old_k);
        }
        let sgn = if col_sum < 0.0 { -1.0 } else { 1.0 };
        signs[new_k] = sgn;
        for i in 0..p {
            pat_ord.set(i, new_k, pattern.get(i, old_k) * sgn);
        }
        for i in 0..m {
            rot_ord.set(i, new_k, rot.get(i, old_k) * sgn);
        }
    }
    for (ni, &(oi, _)) in ss.iter().enumerate() {
        for (nj, &(oj, _)) in ss.iter().enumerate() {
            let val = if ni == nj {
                1.0
            } else {
                (phi.get(oi, oj) * signs[ni] * signs[nj]).clamp(-1.0, 1.0)
            };
            phi_ord.set(ni, nj, val);
        }
    }
    pattern = pat_ord;
    phi = phi_ord;
    rot = rot_ord;
    let structure = pattern.matmul(&phi)?;
    Ok((pattern, structure, phi, rot))
}

/// Rotate an unrotated `p x m` factor loading matrix `loadings`.
pub fn rotate_loadings(loadings: &Matrix, opts: RotationOptions) -> Result<RotationResult> {
    let p = loadings.nrows;
    let m = loadings.ncols;
    if p == 0 || m == 0 {
        return Err(PsychError::InvalidDimensions(
            "loadings matrix must be non-empty".into(),
        ));
    }

    if m == 1 || matches!(opts.method, RotationMethod::None) {
        let phi = Matrix::identity(m);
        let rot = Matrix::identity(m);
        let (pattern, structure, phi, rot) = canonicalize_factors(loadings.clone(), phi, rot)?;
        return Ok(RotationResult {
            pattern,
            structure,
            phi,
            rotation_matrix: rot,
            criterion: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    let (work_a, row_norms) = if opts.kaiser_normalize {
        kaiser_normalize_rows(loadings)
    } else {
        (loadings.clone(), vec![1.0; p])
    };

    match opts.method {
        RotationMethod::None => unreachable!(),
        RotationMethod::Varimax => {
            // Exact Kaiser (1958) planar Givens Varimax (zero heap allocations in inner loop)
            let mut pat = work_a.clone();
            let mut t = Matrix::identity(m);
            let mut iters = 0usize;
            let mut conv = false;
            let pf = p as f64;
            for sw in 0..opts.max_iter {
                iters = sw + 1;
                let mut max_ang = 0.0_f64;
                for j in 0..m {
                    for k in (j + 1)..m {
                        let mut a_sum = 0.0;
                        let mut b_sum = 0.0;
                        let mut c_sum = 0.0;
                        let mut d_sum = 0.0;
                        for i in 0..p {
                            let x = pat.get(i, j);
                            let y = pat.get(i, k);
                            let u = x * x - y * y;
                            let v = 2.0 * x * y;
                            a_sum += u;
                            b_sum += v;
                            c_sum += u * u - v * v;
                            d_sum += 2.0 * u * v;
                        }
                        let num = d_sum - 2.0 * a_sum * b_sum / pf;
                        let den = c_sum - (a_sum * a_sum - b_sum * b_sum) / pf;
                        let phi = 0.25 * num.atan2(den);
                        if phi.abs() > max_ang {
                            max_ang = phi.abs();
                        }
                        if phi.abs() > 1e-12 {
                            let (sn, cs) = phi.sin_cos();
                            for i in 0..p {
                                let x = pat.get(i, j);
                                let y = pat.get(i, k);
                                pat.set(i, j, cs * x + sn * y);
                                pat.set(i, k, -sn * x + cs * y);
                            }
                            for i in 0..m {
                                let tx = t.get(i, j);
                                let ty = t.get(i, k);
                                t.set(i, j, cs * tx + sn * ty);
                                t.set(i, k, -sn * tx + cs * ty);
                            }
                        }
                    }
                }
                if max_ang < opts.tol.min(1e-8) {
                    conv = true;
                    break;
                }
            }
            let (crit, _) = orthomax_criterion_and_grad(&pat, 1.0);
            if opts.kaiser_normalize {
                kaiser_denormalize_rows(&mut pat, &row_norms);
            }
            let (pattern, structure, phi, rotation_matrix) =
                canonicalize_factors(pat, Matrix::identity(m), t)?;
            Ok(RotationResult {
                pattern,
                structure,
                phi,
                rotation_matrix,
                criterion: crit,
                iterations: iters,
                converged: conv,
            })
        }
        RotationMethod::Quartimax | RotationMethod::Equamax => {
            let gamma = match opts.method {
                RotationMethod::Quartimax => 0.0,
                RotationMethod::Equamax => 0.5 * (m as f64),
                _ => unreachable!(),
            };
            let (mut pat, t, crit, iters, conv) = gpa_orthogonal(
                &work_a,
                Matrix::identity(m),
                opts.max_iter,
                opts.tol,
                |l| orthomax_criterion_and_grad(l, gamma),
            )?;
            if opts.kaiser_normalize {
                kaiser_denormalize_rows(&mut pat, &row_norms);
            }
            let (pattern, structure, phi, rotation_matrix) =
                canonicalize_factors(pat, Matrix::identity(m), t)?;
            Ok(RotationResult {
                pattern,
                structure,
                phi,
                rotation_matrix,
                criterion: crit,
                iterations: iters,
                converged: conv,
            })
        }
        RotationMethod::DirectOblimin { gamma } => {
            let (mut pat, t, crit, iters, conv) = gpa_oblique(
                &work_a,
                Matrix::identity(m),
                opts.max_iter,
                opts.tol,
                |l| oblimin_criterion_and_grad(l, gamma),
            )?;
            if opts.kaiser_normalize {
                kaiser_denormalize_rows(&mut pat, &row_norms);
            }
            let phi = t.t_matmul(&t)?;
            let (pattern, structure, phi, rotation_matrix) = canonicalize_factors(pat, phi, t)?;
            Ok(RotationResult {
                pattern,
                structure,
                phi,
                rotation_matrix,
                criterion: crit,
                iterations: iters,
                converged: conv,
            })
        }
        RotationMethod::Geomin {
            epsilon,
            n_starts,
            seed,
        } => {
            if epsilon <= 0.0 {
                return Err(PsychError::InvalidParameter(
                    "Geomin epsilon must be > 0".into(),
                ));
            }
            let starts = n_starts.max(1);
            let mut rng = Rng::from_seed(seed);
            let mut best: Option<(Matrix, Matrix, f64, usize, bool)> = None;
            for s_idx in 0..starts {
                let t0 = if s_idx == 0 {
                    Matrix::identity(m)
                } else {
                    random_orthogonal(m, &mut rng)?
                };
                if let Ok(cand) = gpa_oblique(&work_a, t0, opts.max_iter, opts.tol, |l| {
                    geomin_criterion_and_grad(l, epsilon)
                }) {
                    let is_better = match &best {
                        None => true,
                        Some(b) => cand.2 < b.2,
                    };
                    if is_better {
                        best = Some(cand);
                    }
                }
            }
            let (mut pat, t, crit, iters, conv) = best.ok_or_else(|| {
                PsychError::ConvergenceFailure("Geomin failed on all random starts".into())
            })?;
            if opts.kaiser_normalize {
                kaiser_denormalize_rows(&mut pat, &row_norms);
            }
            let phi = t.t_matmul(&t)?;
            let (pattern, structure, phi, rotation_matrix) = canonicalize_factors(pat, phi, t)?;
            Ok(RotationResult {
                pattern,
                structure,
                phi,
                rotation_matrix,
                criterion: crit,
                iterations: iters,
                converged: conv,
            })
        }
        RotationMethod::Promax { power } => {
            if power <= 1.0 {
                return Err(PsychError::InvalidParameter(
                    "Promax power must be > 1.0 (typically 4.0)".into(),
                ));
            }
            // Step 1: Orthogonal Varimax rotation
            let (mut v, t_varimax, crit, iters, conv) = gpa_orthogonal(
                &work_a,
                Matrix::identity(m),
                opts.max_iter,
                opts.tol,
                |l| orthomax_criterion_and_grad(l, 1.0),
            )?;
            if opts.kaiser_normalize {
                kaiser_denormalize_rows(&mut v, &row_norms);
            }
            // Step 2: Target matrix P[i, j] = sign(V[i, j]) * |V[i, j]|^power
            let mut target = Matrix::zeros(p, m);
            for i in 0..p {
                for j in 0..m {
                    let val = v.get(i, j);
                    target.set(i, j, val * val.abs().powf(power - 1.0));
                }
            }
            // Step 3: Procrustes least-squares U = (V^T V)^{-1} V^T P
            let vtv = v.t_matmul(&v)?;
            let vtp = v.t_matmul(&target)?;
            let u = lu_solve(&vtv, &vtp)?;

            // Step 4: Rescale columns of U so Phi = (U_norm^T U_norm)^{-1} has unit diagonal
            let utu = u.t_matmul(&u)?;
            let c = lu_inverse(&utu)?;
            let mut d = vec![0.0; m];
            for j in 0..m {
                let cjj = c.get(j, j);
                if cjj <= 1e-15 {
                    return Err(PsychError::SingularMatrix(
                        "Promax Procrustes transform is singular".into(),
                    ));
                }
                d[j] = cjj.sqrt();
            }
            let mut u_norm = Matrix::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    u_norm.set(i, j, u.get(i, j) * d[j]);
                }
            }
            let mut phi = Matrix::zeros(m, m);
            for i in 0..m {
                for j in 0..m {
                    phi.set(i, j, (c.get(i, j) / (d[i] * d[j])).clamp(-1.0, 1.0));
                }
            }
            let pat = v.matmul(&u_norm)?;
            let rot_total = t_varimax.matmul(&u_norm)?;
            let (pattern, structure, phi, rotation_matrix) =
                canonicalize_factors(pat, phi, rot_total)?;
            Ok(RotationResult {
                pattern,
                structure,
                phi,
                rotation_matrix,
                criterion: crit,
                iterations: iters,
                converged: conv,
            })
        }
    }
}

use crate::error::{PsychError, Result};
use std::sync::OnceLock;

/// Determine worker thread count for zero-dependency `std::thread::scope` parallelism.
/// Honors `PSYCHSCALE_THREADS` environment variable if set (e.g., `PSYCHSCALE_THREADS=1`).
#[inline]
pub fn num_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(val) = std::env::var("PSYCHSCALE_THREADS")
            && let Ok(n) = val.trim().parse::<usize>()
        {
            return n.clamp(1, 64);
        }
        std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 16))
            .unwrap_or(1)
    })
}

/// Contiguous row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub nrows: usize,
    pub ncols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    #[inline]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    #[inline]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    pub fn from_row_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PsychError::InvalidDimensions(
                "matrix must have non-zero rows and columns".into(),
            ));
        }
        if data.len() != nrows * ncols {
            return Err(PsychError::InvalidDimensions(format!(
                "expected {} elements for {}x{} matrix, got {}",
                nrows * ncols,
                nrows,
                ncols,
                data.len()
            )));
        }
        Ok(Self { nrows, ncols, data })
    }

    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        if rows.is_empty() || rows[0].is_empty() {
            return Err(PsychError::InvalidDimensions(
                "input rows must be non-empty".into(),
            ));
        }
        let nrows = rows.len();
        let ncols = rows[0].len();
        let mut data = Vec::with_capacity(nrows * ncols);
        for (i, r) in rows.iter().enumerate() {
            if r.len() != ncols {
                return Err(PsychError::InvalidDimensions(format!(
                    "row {i} has length {}, expected {ncols}",
                    r.len()
                )));
            }
            data.extend_from_slice(r);
        }
        Ok(Self { nrows, ncols, data })
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.ncols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.ncols + c] = val;
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.ncols;
        &self.data[start..start + self.ncols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.ncols;
        &mut self.data[start..start + self.ncols]
    }

    #[inline]
    pub fn is_square(&self) -> bool {
        self.nrows == self.ncols
    }

    pub fn check_finite(&self) -> Result<()> {
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(PsychError::NonFiniteData(format!(
                    "non-finite value at ({}, {})",
                    idx / self.ncols,
                    idx % self.ncols
                )));
            }
        }
        Ok(())
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.ncols, self.nrows);
        let nr = self.nrows;
        let nc = self.ncols;
        // Cache-blocked transpose (16x16 tiles)
        const B: usize = 16;
        let mut ii = 0;
        while ii < nr {
            let i_end = (ii + B).min(nr);
            let mut jj = 0;
            while jj < nc {
                let j_end = (jj + B).min(nc);
                for i in ii..i_end {
                    let row_i = &self.data[i * nc..i * nc + nc];
                    for j in jj..j_end {
                        out.data[j * nr + i] = row_i[j];
                    }
                }
                jj += B;
            }
            ii += B;
        }
        out
    }

    /// Cache-friendly `ikj` dense matrix multiplication `self * rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.ncols != rhs.nrows {
            return Err(PsychError::InvalidDimensions(format!(
                "matmul mismatch: {}x{} * {}x{}",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            )));
        }
        let m = self.nrows;
        let k = self.ncols;
        let n = rhs.ncols;
        let mut out = Self::zeros(m, n);
        for i in 0..m {
            let c_row = &mut out.data[i * n..i * n + n];
            let a_row = &self.data[i * k..i * k + k];
            for p in 0..k {
                let a_ip = a_row[p];
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[p * n..p * n + n];
                for j in 0..n {
                    c_row[j] += a_ip * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Compute `self^T * rhs` without explicitly allocating `self^T`.
    pub fn t_matmul(&self, rhs: &Self) -> Result<Self> {
        if self.nrows != rhs.nrows {
            return Err(PsychError::InvalidDimensions(format!(
                "t_matmul mismatch: ({}x{})^T * {}x{}",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            )));
        }
        let k = self.nrows;
        let m = self.ncols;
        let n = rhs.ncols;
        let mut out = Self::zeros(m, n);
        for p in 0..k {
            let a_row = &self.data[p * m..p * m + m];
            let b_row = &rhs.data[p * n..p * n + n];
            for i in 0..m {
                let a_pi = a_row[i];
                let c_row = &mut out.data[i * n..i * n + n];
                for j in 0..n {
                    c_row[j] += a_pi * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Compute `self * rhs^T` using contiguous row dot products.
    pub fn matmul_t(&self, rhs: &Self) -> Result<Self> {
        if self.ncols != rhs.ncols {
            return Err(PsychError::InvalidDimensions(format!(
                "matmul_t mismatch: {}x{} * ({}x{})^T",
                self.nrows, self.ncols, rhs.nrows, rhs.ncols
            )));
        }
        let m = self.nrows;
        let k = self.ncols;
        let n = rhs.nrows;
        let mut out = Self::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..i * k + k];
            let c_row = &mut out.data[i * n..i * n + n];
            for j in 0..n {
                let b_row = &rhs.data[j * k..j * k + k];
                c_row[j] = dot_slice(a_row, b_row);
            }
        }
        Ok(out)
    }

    pub fn diag(&self) -> Vec<f64> {
        let n = self.nrows.min(self.ncols);
        (0..n).map(|i| self.get(i, i)).collect()
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }
}

/// 4-way unrolled dot product for SIMD auto-vectorization.
#[inline(always)]
pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 4;
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut idx = 0;
    for _ in 0..chunks {
        s0 += a[idx] * b[idx];
        s1 += a[idx + 1] * b[idx + 1];
        s2 += a[idx + 2] * b[idx + 2];
        s3 += a[idx + 3] * b[idx + 3];
        idx += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while idx < n {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Single-threaded 4x4 register-blocked SYRK on row slice `rows[0..p]` of length `n`
/// accumulating `out[i, j] += dot(rows[i][k_start..k_end], rows[j][k_start..k_end])` (upper triangle).
fn syrk_rows_block_upper(
    rows: &[f64],
    p: usize,
    n: usize,
    k_start: usize,
    k_end: usize,
    out: &mut [f64],
) {
    let mut i = 0;
    while i + 4 <= p {
        let r0 = &rows[i * n + k_start..i * n + k_end];
        let r1 = &rows[(i + 1) * n + k_start..(i + 1) * n + k_end];
        let r2 = &rows[(i + 2) * n + k_start..(i + 2) * n + k_end];
        let r3 = &rows[(i + 3) * n + k_start..(i + 3) * n + k_end];
        let len = k_end - k_start;

        for a in 0..4 {
            let ra = &rows[(i + a) * n + k_start..(i + a) * n + k_end];
            for b in a..4 {
                let rb = &rows[(i + b) * n + k_start..(i + b) * n + k_end];
                out[(i + a) * p + (i + b)] += dot_slice(ra, rb);
            }
        }

        let mut j = i + 4;
        while j + 4 <= p {
            let c0 = &rows[j * n + k_start..j * n + k_end];
            let c1 = &rows[(j + 1) * n + k_start..(j + 1) * n + k_end];
            let c2 = &rows[(j + 2) * n + k_start..(j + 2) * n + k_end];
            let c3 = &rows[(j + 3) * n + k_start..(j + 3) * n + k_end];

            let mut a00 = 0.0;
            let mut a01 = 0.0;
            let mut a02 = 0.0;
            let mut a03 = 0.0;
            let mut a10 = 0.0;
            let mut a11 = 0.0;
            let mut a12 = 0.0;
            let mut a13 = 0.0;
            let mut a20 = 0.0;
            let mut a21 = 0.0;
            let mut a22 = 0.0;
            let mut a23 = 0.0;
            let mut a30 = 0.0;
            let mut a31 = 0.0;
            let mut a32 = 0.0;
            let mut a33 = 0.0;

            for k in 0..len {
                let x0 = r0[k];
                let x1 = r1[k];
                let x2 = r2[k];
                let x3 = r3[k];
                let y0 = c0[k];
                let y1 = c1[k];
                let y2 = c2[k];
                let y3 = c3[k];
                a00 += x0 * y0;
                a01 += x0 * y1;
                a02 += x0 * y2;
                a03 += x0 * y3;
                a10 += x1 * y0;
                a11 += x1 * y1;
                a12 += x1 * y2;
                a13 += x1 * y3;
                a20 += x2 * y0;
                a21 += x2 * y1;
                a22 += x2 * y2;
                a23 += x2 * y3;
                a30 += x3 * y0;
                a31 += x3 * y1;
                a32 += x3 * y2;
                a33 += x3 * y3;
            }

            out[i * p + j] += a00;
            out[i * p + j + 1] += a01;
            out[i * p + j + 2] += a02;
            out[i * p + j + 3] += a03;
            out[(i + 1) * p + j] += a10;
            out[(i + 1) * p + j + 1] += a11;
            out[(i + 1) * p + j + 2] += a12;
            out[(i + 1) * p + j + 3] += a13;
            out[(i + 2) * p + j] += a20;
            out[(i + 2) * p + j + 1] += a21;
            out[(i + 2) * p + j + 2] += a22;
            out[(i + 2) * p + j + 3] += a23;
            out[(i + 3) * p + j] += a30;
            out[(i + 3) * p + j + 1] += a31;
            out[(i + 3) * p + j + 2] += a32;
            out[(i + 3) * p + j + 3] += a33;
            j += 4;
        }
        while j < p {
            let cj = &rows[j * n + k_start..j * n + k_end];
            out[i * p + j] += dot_slice(r0, cj);
            out[(i + 1) * p + j] += dot_slice(r1, cj);
            out[(i + 2) * p + j] += dot_slice(r2, cj);
            out[(i + 3) * p + j] += dot_slice(r3, cj);
            j += 1;
        }
        i += 4;
    }

    while i < p {
        let ri = &rows[i * n + k_start..i * n + k_end];
        for j in i..p {
            let rj = &rows[j * n + k_start..j * n + k_end];
            out[i * p + j] += dot_slice(ri, rj);
        }
        i += 1;
    }
}

/// Compute symmetric cross-product `out[i, j] = scale * dot(rows[i], rows[j])`
/// where `rows` is stored as `p` contiguous rows of length `n`, using a 4x4 register-blocked
/// micro-kernel with cache blocking and zero-dependency `std::thread::scope` parallelism.
pub fn syrk_rows_into(rows: &[f64], p: usize, n: usize, scale: f64, out: &mut [f64]) {
    debug_assert_eq!(rows.len(), p * n);
    debug_assert_eq!(out.len(), p * p);

    let threads = num_threads();
    let flops = p * p * n;

    if threads > 1 && flops >= 2_000_000 && n >= 1024 {
        // Partition the `n` dimension across threads with L1/L2 cache blocking (B_K = 2048)
        let n_chunks = threads.min(n / 512).max(1);
        let chunk = n.div_ceil(n_chunks);
        let mut partials: Vec<Vec<f64>> = (0..n_chunks).map(|_| vec![0.0; p * p]).collect();
        std::thread::scope(|s| {
            for (t_idx, part) in partials.iter_mut().enumerate() {
                let start = t_idx * chunk;
                let end = (start + chunk).min(n);
                if start >= end {
                    continue;
                }
                s.spawn(move || {
                    const BK: usize = 2048;
                    let mut ks = start;
                    while ks < end {
                        let ke = (ks + BK).min(end);
                        syrk_rows_block_upper(rows, p, n, ks, ke, part);
                        ks = ke;
                    }
                });
            }
        });
        out.fill(0.0);
        for part in &partials {
            for i in 0..p {
                for j in i..p {
                    out[i * p + j] += part[i * p + j];
                }
            }
        }
        for i in 0..p {
            out[i * p + i] *= scale;
            for j in (i + 1)..p {
                let v = out[i * p + j] * scale;
                out[i * p + j] = v;
                out[j * p + i] = v;
            }
        }
        return;
    }

    out.fill(0.0);
    const BK: usize = 2048;
    let mut ks = 0;
    while ks < n {
        let ke = (ks + BK).min(n);
        syrk_rows_block_upper(rows, p, n, ks, ke, out);
        ks = ke;
    }
    for i in 0..p {
        out[i * p + i] *= scale;
        for j in (i + 1)..p {
            let v = out[i * p + j] * scale;
            out[i * p + j] = v;
            out[j * p + i] = v;
        }
    }
}

/// Eigenpairs of a symmetric matrix, sorted in descending order of eigenvalue.
#[derive(Debug, Clone)]
pub struct SymEigen {
    pub values: Vec<f64>,
    /// Columns are unit eigenvectors corresponding to `values`.
    pub vectors: Matrix,
}

/// Scratch workspace for zero-allocation repeated symmetric eigenvalues-only computation
/// (used in Horn's Parallel Analysis Monte Carlo loop).
#[derive(Debug, Clone)]
pub struct EigenScratch {
    pub n: usize,
    pub a: Vec<f64>,
    pub d: Vec<f64>,
    pub e: Vec<f64>,
}

impl EigenScratch {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            a: vec![0.0; n * n],
            d: vec![0.0; n],
            e: vec![0.0; n],
        }
    }
}

#[inline(always)]
fn pythag(a: f64, b: f64) -> f64 {
    let abs_a = a.abs();
    let abs_b = b.abs();
    if abs_a > abs_b {
        let r = abs_b / abs_a;
        abs_a * (1.0 + r * r).sqrt()
    } else if abs_b == 0.0 {
        0.0
    } else {
        let r = abs_a / abs_b;
        abs_b * (1.0 + r * r).sqrt()
    }
}

/// EISPACK `tred1` (Householder tridiagonalization without accumulating Q) + `tql1`
/// (implicit QL with Wilkinson shift) for symmetric eigenvalues ONLY.
/// Writes sorted descending eigenvalues into `out_desc` (length `n`).
/// Performs ZERO heap allocations.
pub fn sym_eigenvalues_only_into(sym_a: &[f64], scratch: &mut EigenScratch, out_desc: &mut [f64]) -> Result<()> {
    let n = scratch.n;
    debug_assert_eq!(sym_a.len(), n * n);
    debug_assert_eq!(out_desc.len(), n);

    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        out_desc[0] = sym_a[0];
        return Ok(());
    }

    scratch.a.copy_from_slice(sym_a);
    let a = &mut scratch.a;
    let d = &mut scratch.d;
    let e = &mut scratch.e;

    // Householder tridiagonalization (EISPACK tred1 on lower triangle)
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        let row_i = i * n;

        if l > 0 {
            for k in 0..=l {
                scale += a[row_i + k].abs();
            }
            if scale == 0.0 {
                e[i] = a[row_i + l];
                d[i] = 0.0;
            } else {
                // Split `a` into rows 0..i and row i so LLVM proves non-aliasing & eliminates bounds checks
                let (a_upper, a_rest) = a.split_at_mut(row_i);
                let u_row = &mut a_rest[..=l];
                let inv_scale = 1.0 / scale;
                for v in u_row.iter_mut() {
                    *v *= inv_scale;
                    h += (*v) * (*v);
                }
                let f = u_row[l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                u_row[l] = f - g;
                let inv_h = 1.0 / h;
                let mut f_dot = 0.0;

                // p = A * u / h  (stored in e[0..=l])
                let e_sub = &mut e[..=l];
                for j in 0..=l {
                    let row_j = &a_upper[j * n..j * n + j + 1];
                    let u_sub = &u_row[..=j];
                    let mut g_acc = 0.0;
                    for k in 0..=j {
                        g_acc += row_j[k] * u_sub[k];
                    }
                    e_sub[j] = g_acc;
                }
                for k in 1..=l {
                    let row_k = &a_upper[k * n..k * n + k];
                    let u_k = u_row[k];
                    let e_k = &mut e_sub[..k];
                    for j in 0..k {
                        e_k[j] += row_k[j] * u_k;
                    }
                }
                for j in 0..=l {
                    let ej = e_sub[j] * inv_h;
                    e_sub[j] = ej;
                    f_dot += ej * u_row[j];
                }

                let hh = f_dot / (h + h);
                for j in 0..=l {
                    e_sub[j] -= hh * u_row[j];
                }

                // Rank-2 symmetric update of lower triangle: A[j, k] -= u[j]*e[k] + e[j]*u[k]
                for j in 0..=l {
                    let f_j = u_row[j];
                    let g_j = e_sub[j];
                    let row_j = &mut a_upper[j * n..j * n + j + 1];
                    let e_k = &e_sub[..=j];
                    let u_k = &u_row[..=j];
                    for k in 0..=j {
                        row_j[k] -= f_j * e_k[k] + g_j * u_k[k];
                    }
                }
                d[i] = h;
            }
        } else {
            e[i] = a[row_i + l];
            d[i] = 0.0;
        }
    }
    e[0] = 0.0;
    for i in 0..n {
        d[i] = a[i * n + i];
    }

    // Shift subdiagonal e[1..n] -> e[0..n-1]
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Implicit QL with Wilkinson shift (EISPACK tql1)
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(PsychError::ConvergenceFailure(
                    "QL tridiagonal eigensolver exceeded 60 iterations".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = pythag(f, g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    out_desc.copy_from_slice(&d[0..n]);
    out_desc.sort_by(|x, y| y.total_cmp(x));
    Ok(())
}

/// Full symmetric eigendecomposition (EISPACK `tred2` + `tql2`), sorted descending.
pub fn sym_eigen_desc(mat: &Matrix) -> Result<SymEigen> {
    if !mat.is_square() {
        return Err(PsychError::InvalidDimensions(format!(
            "sym_eigen_desc requires square matrix, got {}x{}",
            mat.nrows, mat.ncols
        )));
    }
    let n = mat.nrows;
    if n == 1 {
        return Ok(SymEigen {
            values: vec![mat.data[0]],
            vectors: Matrix::identity(1),
        });
    }

    // Symmetrize defensively
    let mut z = vec![0.0; n * n];
    for i in 0..n {
        z[i * n + i] = mat.data[i * n + i];
        for j in 0..i {
            let v = 0.5 * (mat.data[i * n + j] + mat.data[j * n + i]);
            z[i * n + j] = v;
            z[j * n + i] = v;
        }
    }

    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];

    // Householder tridiagonalization (tred2)
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0;
        let mut scale = 0.0;
        let row_i = i * n;
        if l > 0 {
            for k in 0..=l {
                scale += z[row_i + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[row_i + l];
            } else {
                let inv_scale = 1.0 / scale;
                for k in 0..=l {
                    let v = z[row_i + k] * inv_scale;
                    z[row_i + k] = v;
                    h += v * v;
                }
                let f = z[row_i + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[row_i + l] = f - g;
                let inv_h = 1.0 / h;
                let mut f_dot = 0.0;

                for j in 0..=l {
                    z[j * n + i] = z[row_i + j] * inv_h;
                    let mut g_acc = 0.0;
                    let row_j = j * n;
                    for k in 0..=j {
                        g_acc += z[row_j + k] * z[row_i + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[row_i + k];
                    }
                    let ej = g_acc * inv_h;
                    e[j] = ej;
                    f_dot += ej * z[row_i + j];
                }
                let hh = f_dot / (h + h);
                for j in 0..=l {
                    let f_j = z[row_i + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    let row_j = j * n;
                    for k in 0..=j {
                        z[row_j + k] -= f_j * e[k] + g_j * z[row_i + k];
                    }
                }
            }
        } else {
            e[i] = z[row_i + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate transformation matrix Q in z
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    // Shift subdiagonal
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Implicit QL with eigenvector accumulation (tql2)
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(PsychError::ConvergenceFailure(
                    "QL eigensolver exceeded 60 iterations".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = pythag(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = pythag(f, g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let zk_i1 = z[k * n + i + 1];
                    let zk_i = z[k * n + i];
                    z[k * n + i + 1] = s * zk_i + c * zk_i1;
                    z[k * n + i] = c * zk_i - s * zk_i1;
                }
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Sort eigenvalues descending and permute columns of z
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[b].total_cmp(&d[a]));
    let mut values = Vec::with_capacity(n);
    let mut vecs = Matrix::zeros(n, n);
    for (new_c, &old_c) in order.iter().enumerate() {
        values.push(d[old_c]);
        // Canonicalize eigenvector sign: largest-magnitude entry positive
        let mut max_abs = -1.0;
        let mut sign = 1.0;
        for r in 0..n {
            let v = z[r * n + old_c];
            if v.abs() > max_abs {
                max_abs = v.abs();
                sign = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        for r in 0..n {
            vecs.set(r, new_c, z[r * n + old_c] * sign);
        }
    }

    Ok(SymEigen {
        values,
        vectors: vecs,
    })
}

/// Cholesky factorization `A = L * L^T` for symmetric positive definite `A`.
pub fn cholesky_lower(a: &Matrix) -> Result<Matrix> {
    if !a.is_square() {
        return Err(PsychError::InvalidDimensions(
            "cholesky requires square matrix".into(),
        ));
    }
    let n = a.nrows;
    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a.get(i, j);
            for k in 0..j {
                sum -= l.get(i, k) * l.get(j, k);
            }
            if i == j {
                if sum <= 1e-15 {
                    return Err(PsychError::SingularMatrix(format!(
                        "matrix not positive definite at pivot {i} (val={sum:.3e})"
                    )));
                }
                l.set(i, j, sum.sqrt());
            } else {
                l.set(i, j, sum / l.get(j, j));
            }
        }
    }
    Ok(l)
}

/// Compute `A^{-1}` and `ln|A|` via Cholesky for SPD symmetric matrices.
pub fn cholesky_inverse_and_logdet(a: &Matrix) -> Result<(Matrix, f64)> {
    let l = cholesky_lower(a)?;
    let n = a.nrows;
    let mut log_det = 0.0;
    for i in 0..n {
        log_det += 2.0 * l.get(i, i).ln();
    }

    // Invert lower triangular L into linv
    let mut linv = Matrix::zeros(n, n);
    for i in 0..n {
        linv.set(i, i, 1.0 / l.get(i, i));
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l.get(i, k) * linv.get(k, j);
            }
            linv.set(i, j, sum / l.get(i, i));
        }
    }

    // A^{-1} = L^{-T} * L^{-1}
    let mut inv = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..n {
                sum += linv.get(k, i) * linv.get(k, j);
            }
            inv.set(i, j, sum);
            inv.set(j, i, sum);
        }
    }

    Ok((inv, log_det))
}

/// Symmetric matrix inverse with automatic eigendecomposition pseudoinverse fallback
/// when the matrix is nearly singular or slightly non-PD.
pub fn sym_inverse_or_pinv(a: &Matrix, tol: f64) -> Result<(Matrix, bool)> {
    if let Ok((inv, _)) = cholesky_inverse_and_logdet(a) {
        return Ok((inv, false));
    }
    let eig = sym_eigen_desc(a)?;
    let n = a.nrows;
    let max_ev = eig
        .values
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let cutoff = tol * max_ev.max(1.0);
    let mut inv = Matrix::zeros(n, n);
    for k in 0..n {
        let ev = eig.values[k];
        if ev.abs() > cutoff {
            let inv_ev = 1.0 / ev;
            for i in 0..n {
                let vi = eig.vectors.get(i, k) * inv_ev;
                for j in 0..=i {
                    let delta = vi * eig.vectors.get(j, k);
                    inv.data[i * n + j] += delta;
                    if i != j {
                        inv.data[j * n + i] += delta;
                    }
                }
            }
        }
    }
    Ok((inv, true))
}

/// Symmetric matrix square root `A^{1/2}` and inverse square root `A^{-1/2}` for SPD `A`.
pub fn sym_sqrt_and_inv_sqrt(a: &Matrix, floor: f64) -> Result<(Matrix, Matrix)> {
    let eig = sym_eigen_desc(a)?;
    let n = a.nrows;
    let mut s = Matrix::zeros(n, n);
    let mut sinv = Matrix::zeros(n, n);
    for k in 0..n {
        let ev = eig.values[k].max(floor);
        let sq = ev.sqrt();
        let isq = 1.0 / sq;
        for i in 0..n {
            let vi = eig.vectors.get(i, k);
            for j in 0..=i {
                let vj = eig.vectors.get(j, k);
                let prod = vi * vj;
                s.data[i * n + j] += sq * prod;
                sinv.data[i * n + j] += isq * prod;
                if i != j {
                    s.data[j * n + i] += sq * prod;
                    sinv.data[j * n + i] += isq * prod;
                }
            }
        }
    }
    Ok((s, sinv))
}

/// Solve `A * X = B` via Gaussian elimination with partial pivoting.
pub fn lu_solve(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if !a.is_square() || a.nrows != b.nrows {
        return Err(PsychError::InvalidDimensions(format!(
            "lu_solve dimension mismatch: A={}x{}, B={}x{}",
            a.nrows, a.ncols, b.nrows, b.ncols
        )));
    }
    let n = a.nrows;
    let nrhs = b.ncols;
    let mut lu = a.data.clone();
    let mut rhs = b.data.clone();

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = lu[col * n + col].abs();
        for r in (col + 1)..n {
            let v = lu[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-14 {
            return Err(PsychError::SingularMatrix(format!(
                "LU pivot near zero at column {col} ({max_val:.3e})"
            )));
        }
        if pivot_row != col {
            for j in col..n {
                lu.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..nrhs {
                rhs.swap(col * nrhs + j, pivot_row * nrhs + j);
            }
        }
        let diag = lu[col * n + col];
        for r in (col + 1)..n {
            let factor = lu[r * n + col] / diag;
            lu[r * n + col] = 0.0;
            for j in (col + 1)..n {
                lu[r * n + j] -= factor * lu[col * n + j];
            }
            for j in 0..nrhs {
                rhs[r * nrhs + j] -= factor * rhs[col * nrhs + j];
            }
        }
    }

    // Back-substitution
    let mut x = Matrix::zeros(n, nrhs);
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for j in 0..nrhs {
            let mut sum = rhs[i * nrhs + j];
            for k in (i + 1)..n {
                sum -= lu[i * n + k] * x.get(k, j);
            }
            x.set(i, j, sum / diag);
        }
    }
    Ok(x)
}

/// Invert a general square matrix via LU with partial pivoting.
pub fn lu_inverse(a: &Matrix) -> Result<Matrix> {
    if !a.is_square() {
        return Err(PsychError::InvalidDimensions(
            "lu_inverse requires square matrix".into(),
        ));
    }
    lu_solve(a, &Matrix::identity(a.nrows))
}

/// Polar orthogonal projection `P_O(X) = U * V^T` for an `m x m` matrix `X = U * S * V^T`
/// using one-sided Jacobi SVD (exact to machine precision for small `m`).
pub fn polar_orthogonal(x: &Matrix) -> Result<Matrix> {
    if !x.is_square() {
        return Err(PsychError::InvalidDimensions(
            "polar_orthogonal requires square matrix".into(),
        ));
    }
    let m = x.nrows;
    if m == 1 {
        let s = if x.data[0] < 0.0 { -1.0 } else { 1.0 };
        return Matrix::from_row_major(1, 1, vec![s]);
    }

    // One-sided Jacobi SVD: B = X * V has mutually orthogonal columns
    let mut b = x.clone();
    let mut v = Matrix::identity(m);

    for _sweep in 0..60 {
        let mut converged = true;
        for p in 0..m {
            for q in (p + 1)..m {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for i in 0..m {
                    let bp = b.get(i, p);
                    let bq = b.get(i, q);
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt().max(1e-30) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for i in 0..m {
                    let bp = b.get(i, p);
                    let bq = b.get(i, q);
                    b.set(i, p, c * bp - s * bq);
                    b.set(i, q, s * bp + c * bq);

                    let vp = v.get(i, p);
                    let vq = v.get(i, q);
                    v.set(i, p, c * vp - s * vq);
                    v.set(i, q, s * vp + c * vq);
                }
            }
        }
        if converged {
            break;
        }
    }

    // Normalize columns of B to get U
    let mut u = Matrix::zeros(m, m);
    for j in 0..m {
        let mut norm2 = 0.0;
        for i in 0..m {
            let val = b.get(i, j);
            norm2 += val * val;
        }
        let norm = norm2.sqrt();
        if norm > 1e-15 {
            for i in 0..m {
                u.set(i, j, b.get(i, j) / norm);
            }
        } else {
            u.set(j, j, 1.0);
        }
    }

    // U * V^T
    u.matmul_t(&v)
}

/// Column-pivoted Householder QR decomposition `A * P = Q * R` (`A` is `m x n`, `m >= n`).
#[derive(Debug, Clone)]
pub struct PivotedQr {
    pub q: Matrix,
    pub r: Matrix,
    /// Column permutation vector (`perm[j]` is original column index placed at position `j`).
    pub perm: Vec<usize>,
    /// Numerical rank determined at relative threshold `tol`.
    pub rank: usize,
}

/// Compute column-pivoted Householder QR decomposition for rank-deficient / collinear systems.
pub fn pivoted_qr(a: &Matrix, tol: f64) -> Result<PivotedQr> {
    a.check_finite()?;
    let m = a.nrows;
    let n = a.ncols;
    let k_max = m.min(n);

    let mut r = a.clone();
    let mut q = Matrix::identity(m);
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norms: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|i| r.get(i, j).powi(2)).sum::<f64>())
        .collect();

    for k in 0..k_max {
        // Select column >= k with maximum remaining Euclidean norm
        let mut piv = k;
        let mut best_norm = col_norms[k];
        for j in (k + 1)..n {
            if col_norms[j] > best_norm {
                best_norm = col_norms[j];
                piv = j;
            }
        }
        if piv != k {
            perm.swap(k, piv);
            col_norms.swap(k, piv);
            for i in 0..m {
                let tmp = r.get(i, k);
                r.set(i, k, r.get(i, piv));
                r.set(i, piv, tmp);
            }
        }

        // Householder reflector for column k, rows k..m
        let mut norm2 = 0.0;
        for i in k..m {
            let v = r.get(i, k);
            norm2 += v * v;
        }
        let norm = norm2.sqrt();
        if norm <= 1e-15 {
            continue;
        }
        let x0 = r.get(k, k);
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0; m - k];
        v[0] = x0 - alpha;
        for i in (k + 1)..m {
            v[i - k] = r.get(i, k);
        }
        let v_norm2: f64 = v.iter().map(|&x| x * x).sum();
        if v_norm2 <= 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm2;

        // Apply reflector to R[k..m, k..n]
        for j in k..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += v[i - k] * r.get(i, j);
            }
            let scale = beta * dot;
            for i in k..m {
                r.set(i, j, r.get(i, j) - scale * v[i - k]);
            }
        }
        // Apply reflector to Q[:, k..m] from right: Q <- Q * (I - beta v v^T)
        for i in 0..m {
            let mut dot = 0.0;
            for j in k..m {
                dot += q.get(i, j) * v[j - k];
            }
            let scale = beta * dot;
            for j in k..m {
                q.set(i, j, q.get(i, j) - scale * v[j - k]);
            }
        }
        // Recompute remaining column norms accurately
        for j in (k + 1)..n {
            let mut s2 = 0.0;
            for i in (k + 1)..m {
                let val = r.get(i, j);
                s2 += val * val;
            }
            col_norms[j] = s2;
        }
    }

    let r00 = r.get(0, 0).abs();
    let cutoff = tol * r00.max(1.0);
    let mut rank = 0usize;
    for k in 0..k_max {
        if r.get(k, k).abs() > cutoff {
            rank += 1;
        } else {
            break;
        }
    }

    // Extract thin Q (m x k_max) and R (k_max x n)
    let mut q_thin = Matrix::zeros(m, k_max);
    for i in 0..m {
        for j in 0..k_max {
            q_thin.set(i, j, q.get(i, j));
        }
    }
    let mut r_thin = Matrix::zeros(k_max, n);
    for i in 0..k_max {
        for j in i..n {
            r_thin.set(i, j, r.get(i, j));
        }
    }

    Ok(PivotedQr {
        q: q_thin,
        r: r_thin,
        perm,
        rank,
    })
}

/// Rank-revealing least-squares solver `min ||A X - B||_F` via column-pivoted QR.
/// Sets dependent columns to zero cleanly instead of failing on singular/collinear matrices.
pub fn pivoted_qr_solve_ls(a: &Matrix, b: &Matrix, tol: f64) -> Result<Matrix> {
    if a.nrows != b.nrows {
        return Err(PsychError::InvalidDimensions(format!(
            "pivoted_qr_solve_ls mismatch: A={}x{}, B={}x{}",
            a.nrows, a.ncols, b.nrows, b.ncols
        )));
    }
    let qr = pivoted_qr(a, tol)?;
    let n = a.ncols;
    let nrhs = b.ncols;
    let qtb = qr.q.t_matmul(b)?;

    let mut x_perm = Matrix::zeros(n, nrhs);
    for i in (0..qr.rank).rev() {
        let diag = qr.r.get(i, i);
        for j in 0..nrhs {
            let mut sum = qtb.get(i, j);
            for k in (i + 1)..qr.rank {
                sum -= qr.r.get(i, k) * x_perm.get(k, j);
            }
            x_perm.set(i, j, sum / diag);
        }
    }

    let mut x = Matrix::zeros(n, nrhs);
    for (p_idx, &orig_col) in qr.perm.iter().enumerate() {
        for j in 0..nrhs {
            x.set(orig_col, j, x_perm.get(p_idx, j));
        }
    }
    Ok(x)
}

/// Thin Singular Value Decomposition `A = U * diag(s) * V^T` via one-sided Jacobi SVD.
#[derive(Debug, Clone)]
pub struct SvdResult {
    pub u: Matrix,
    pub s: Vec<f64>,
    pub vt: Matrix,
    pub rank: usize,
}

/// Compute thin SVD of an `m x n` matrix (`m >= n`) via one-sided Jacobi rotations.
pub fn svd_thin(a: &Matrix, tol: f64) -> Result<SvdResult> {
    a.check_finite()?;
    let m = a.nrows;
    let n = a.ncols;
    if m < n {
        // Compute SVD of A^T and swap U / V
        let at = a.transpose();
        let svd_t = svd_thin(&at, tol)?;
        return Ok(SvdResult {
            u: svd_t.vt.transpose(),
            s: svd_t.s,
            vt: svd_t.u.transpose(),
            rank: svd_t.rank,
        });
    }

    let mut b = a.clone();
    let mut v = Matrix::identity(n);
    for _sweep in 0..80 {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for i in 0..m {
                    let bp = b.get(i, p);
                    let bq = b.get(i, q);
                    alpha += bp * bp;
                    beta += bq * bq;
                    gamma += bp * bq;
                }
                if gamma.abs() <= 1e-14 * (alpha * beta).sqrt().max(1e-30) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for i in 0..m {
                    let bp = b.get(i, p);
                    let bq = b.get(i, q);
                    b.set(i, p, c * bp - s * bq);
                    b.set(i, q, s * bp + c * bq);
                }
                for i in 0..n {
                    let vp = v.get(i, p);
                    let vq = v.get(i, q);
                    v.set(i, p, c * vp - s * vq);
                    v.set(i, q, s * vp + c * vq);
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|j| {
            let s2: f64 = (0..m).map(|i| b.get(i, j).powi(2)).sum();
            (j, s2.sqrt())
        })
        .collect();
    norms.sort_by(|x, y| y.1.total_cmp(&x.1));

    let max_s = norms.first().map(|x| x.1).unwrap_or(0.0);
    let cutoff = tol * max_s.max(1.0);
    let mut s = Vec::with_capacity(n);
    let mut u = Matrix::zeros(m, n);
    let mut vt = Matrix::zeros(n, n);
    let mut rank = 0usize;

    for (new_k, &(old_k, sig)) in norms.iter().enumerate() {
        s.push(sig);
        if sig > cutoff {
            rank += 1;
            let inv_s = 1.0 / sig;
            for i in 0..m {
                u.set(i, new_k, b.get(i, old_k) * inv_s);
            }
        }
        for j in 0..n {
            vt.set(new_k, j, v.get(j, old_k));
        }
    }

    Ok(SvdResult { u, s, vt, rank })
}

/// Moore-Penrose pseudoinverse `A^+ = V * S^+ * U^T` via thin SVD.
pub fn svd_pinv(a: &Matrix, tol: f64) -> Result<(Matrix, usize)> {
    let svd = svd_thin(a, tol)?;
    let n = a.ncols;
    let m = a.nrows;
    let k = svd.s.len();
    let max_s = svd.s.first().copied().unwrap_or(0.0);
    let cutoff = tol * max_s.max(1.0);

    // Compute V * S^+ (n x k) then multiply by U^T (k x m)
    let mut v_sp = Matrix::zeros(n, k);
    for r in 0..k {
        if svd.s[r] > cutoff {
            let inv_s = 1.0 / svd.s[r];
            for i in 0..n {
                v_sp.set(i, r, svd.vt.get(r, i) * inv_s);
            }
        }
    }
    let pinv = v_sp.matmul_t(&svd.u)?;
    debug_assert_eq!(pinv.nrows, n);
    debug_assert_eq!(pinv.ncols, m);
    Ok((pinv, svd.rank))
}

/// Numerical rank of a general matrix `A` via thin SVD at relative tolerance `tol`.
pub fn matrix_rank(a: &Matrix, tol: f64) -> Result<usize> {
    Ok(svd_thin(a, tol)?.rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sym_eigen_accuracy() {
        let a = Matrix::from_row_major(
            4,
            4,
            vec![
                4.0, 1.0, -2.0, 2.0, 1.0, 2.0, 0.0, 1.0, -2.0, 0.0, 3.0, -2.0, 2.0, 1.0, -2.0,
                -1.0,
            ],
        )
        .unwrap();
        let eig = sym_eigen_desc(&a).unwrap();

        // Check eigenvalues-only parity
        let mut scratch = EigenScratch::new(4);
        let mut vals_only = vec![0.0; 4];
        sym_eigenvalues_only_into(&a.data, &mut scratch, &mut vals_only).unwrap();
        for i in 0..4 {
            assert!((eig.values[i] - vals_only[i]).abs() < 1e-12);
        }

        // Check A * V = V * diag(values) and V^T * V = I
        let av = a.matmul(&eig.vectors).unwrap();
        let vt_v = eig.vectors.t_matmul(&eig.vectors).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((vt_v.get(i, j) - target).abs() < 1e-12);
                assert!((av.get(i, j) - eig.vectors.get(i, j) * eig.values[j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_cholesky_and_lu() {
        let a = Matrix::from_row_major(
            3,
            3,
            vec![1.0, 0.6, 0.3, 0.6, 1.0, 0.5, 0.3, 0.5, 1.0],
        )
        .unwrap();
        let (inv, logdet) = cholesky_inverse_and_logdet(&a).unwrap();
        let prod = a.matmul(&inv).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((prod.get(i, j) - target).abs() < 1e-13);
            }
        }
        // Exact det = 1*(1-0.25) - 0.6*(0.6-0.15) + 0.3*(0.3-0.3) = 0.75 - 0.27 = 0.48
        assert!((logdet.exp() - 0.48).abs() < 1e-13);
    }
}

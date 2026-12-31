use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

const INV_SQRT_2PI: f64 = 0.39894228040143267794;
const INV_2PI: f64 = 0.15915494309189533577;

/// Standard normal probability density function `phi(x)`.
#[inline(always)]
pub fn norm_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Complementary error function `erfc(x)` using Cody's (1969) rational Chebyshev
/// approximation, accurate to full IEEE 754 `f64` precision (~1e-15).
#[inline]
pub fn erfc_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let res = if ax < 0.46875 {
        // Compute erf(ax), then 1 - erf(ax)
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-1,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = ax * ax;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_ax = ax * (xnum + A[3]) / (xden + B[3]);
        if x < 0.0 {
            1.0 + erf_ax
        } else {
            1.0 - erf_ax
        }
    } else if ax < 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-1,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-8,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        let mut val = (xnum + C[7]) / (xden + D[7]);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        val *= (-ysq * ysq).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - val
        } else {
            val
        }
    } else if ax < 26.5 {
        const P: [f64; 6] = [
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
            1.63153871373020978e-2,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut val = ysq * (xnum + P[4]) / (xden + Q[4]);
        val = (0.56418958354775628695 - val) / ax;
        let ysq_i = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq_i) * (ax + ysq_i);
        val *= (-ysq_i * ysq_i).exp() * (-del).exp();
        if x < 0.0 {
            2.0 - val
        } else {
            val
        }
    } else if x < 0.0 {
        2.0
    } else {
        0.0
    };
    res
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline(always)]
pub fn norm_cdf(x: f64) -> f64 {
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    0.5 * erfc_exact(-x * FRAC_1_SQRT_2)
}

/// Inverse standard normal CDF `Phi^{-1}(p)` using Acklam's rational approximation
/// refined by one Halley iteration to full IEEE 754 `f64` precision.
pub fn norm_inv(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if (p - 0.5).abs() == 0.0 {
        return 0.0;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full f64 accuracy
    let e = norm_cdf(x) - p;
    let pdf = norm_pdf(x);
    if pdf > 1e-300 {
        let u = e / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    x
}

/// Bivariate standard normal density `phi_2(h, k; rho)`.
#[inline(always)]
pub fn bvn_pdf(h: f64, k: f64, rho: f64) -> f64 {
    if !h.is_finite() || !k.is_finite() {
        return 0.0;
    }
    let one_m_r2 = (1.0 - rho * rho).max(1e-30);
    let exponent = -(h * h - 2.0 * rho * h * k + k * k) / (2.0 * one_m_r2);
    INV_2PI / one_m_r2.sqrt() * exponent.exp()
}

// 10-node symmetric Gauss-Legendre abscissas & weights on [0, 1] (20-point total on [-1, 1])
const GL10_X: [f64; 10] = [
    0.076526521133497333755,
    0.227785851141645078080,
    0.373706088715419560673,
    0.510867001950827098004,
    0.636053680726515025453,
    0.746331906460150792614,
    0.839116971822218823395,
    0.912234428251325905868,
    0.963971927277913791268,
    0.993128599185094924786,
];
const GL10_W: [f64; 10] = [
    0.152753387130725850698,
    0.149172986472603746788,
    0.142096109318382051329,
    0.131688638449176626898,
    0.118194531961518417312,
    0.101930119817240435037,
    0.083276741576704748725,
    0.062672048334109063570,
    0.040601429800386941331,
    0.017614007139152118312,
];

/// Exact bivariate normal CDF `Phi_2(h, k; rho) = P(X <= h, Y <= k)` using
/// Genz (2004) / Drezner & Wesolowsky (1990) 20-point Gauss-Legendre quadrature.
/// Accurate to ~1e-15 across all `(h, k)` and `rho in [-1, 1]`.
pub fn bvn_cdf(h: f64, k: f64, rho: f64) -> f64 {
    if h == f64::NEG_INFINITY || k == f64::NEG_INFINITY {
        return 0.0;
    }
    if h == f64::INFINITY {
        return norm_cdf(k);
    }
    if k == f64::INFINITY {
        return norm_cdf(h);
    }
    if rho == 0.0 {
        return norm_cdf(h) * norm_cdf(k);
    }
    if rho >= 1.0 {
        return norm_cdf(h.min(k));
    }
    if rho <= -1.0 {
        return (norm_cdf(h) + norm_cdf(k) - 1.0).max(0.0);
    }

    // Genz (2004) computes upper tail BVN(-h, -k; rho) = P(X > -h, Y > -k) = P(X <= h, Y <= k)
    let dh = -h;
    let dk = -k;
    let hk = dh * dk;
    let mut bvn = 0.0;

    if rho.abs() < 0.925 {
        let hs = 0.5 * (dh * dh + dk * dk);
        let asr = rho.asin();
        for i in 0..10 {
            let x_i = GL10_X[i];
            let w_i = GL10_W[i];
            for &sign in &[-1.0_f64, 1.0_f64] {
                let sn = (0.5 * asr * (sign * x_i + 1.0)).sin();
                bvn += w_i * ((sn * hk - hs) / (1.0 - sn * sn)).exp();
            }
        }
        bvn = bvn * asr / (4.0 * PI) + norm_cdf(-dh) * norm_cdf(-dk);
    } else {
        let dh_eff = dh;
        let mut dk_eff = dk;
        let mut hk_eff = hk;
        if rho < 0.0 {
            dk_eff = -dk_eff;
            hk_eff = -hk_eff;
        }
        let ass = (1.0 - rho) * (1.0 + rho);
        let a = ass.sqrt();
        let bs = (dh_eff - dk_eff) * (dh_eff - dk_eff);
        let c = (4.0 - hk_eff) / 8.0;
        let d = (12.0 - hk_eff) / 16.0;
        let asr = -(bs / ass + hk_eff) / 2.0;
        if asr > -100.0 {
            bvn = a
                * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
        }
        if -hk_eff < 100.0 {
            let b = bs.sqrt();
            bvn -= (-hk_eff / 2.0).exp()
                * (2.0 * PI).sqrt()
                * norm_cdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let a_half = 0.5 * a;
        for i in 0..10 {
            let x_i = GL10_X[i];
            let w_i = GL10_W[i];
            for &sign in &[-1.0_f64, 1.0_f64] {
                let xs = a_half * (sign * x_i + 1.0);
                let xs2 = xs * xs;
                let rs = (1.0 - xs2).sqrt();
                let asr_i = -(bs / xs2 + hk_eff) / 2.0;
                if asr_i > -100.0 {
                    let term = (-hk_eff * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                        - (1.0 + c * xs2 * (1.0 + d * xs2));
                    bvn += a_half * w_i * asr_i.exp() * term;
                }
            }
        }
        bvn = -bvn / (2.0 * PI);
        if rho > 0.0 {
            bvn += norm_cdf(-dh_eff.max(dk_eff));
        } else {
            bvn = -bvn;
            if dk_eff > dh_eff {
                bvn += norm_cdf(dk_eff) - norm_cdf(dh_eff);
            }
        }
    }
    bvn.clamp(0.0, 1.0)
}

/// Evaluate interior `(kr - 1) x (kc - 1)` grid of `(bvn_cdf, bvn_pdf)` at a shared `rho`,
/// precomputing the 20 Gauss-Legendre `sin()` quadrature nodes ONCE per `rho` instead of
/// repeating them for every `(tau_r, tau_c)` cell.
pub fn bvn_cdf_pdf_grid(
    tau_r: &[f64],
    tau_c: &[f64],
    phi_r: &[f64],
    phi_c: &[f64],
    rho: f64,
    f_grid: &mut [f64],
    g_grid: &mut [f64],
    stride: usize,
) {
    let nr = tau_r.len();
    let nc = tau_c.len();
    let omr2 = (1.0 - rho * rho).max(1e-30);
    let inv_2omr2 = 0.5 / omr2;
    let pdf_scale = INV_2PI / omr2.sqrt();

    if rho.abs() < 0.925 && rho != 0.0 {
        let asr = rho.asin();
        let quad_scale = asr / (4.0 * PI);
        let mut sn_over_den = [0.0_f64; 20];
        let mut neg_inv_den = [0.0_f64; 20];
        let mut weights = [0.0_f64; 20];
        for i in 0..10 {
            let xi = GL10_X[i];
            let wi = GL10_W[i];
            let s1 = (0.5 * asr * (1.0 - xi)).sin();
            let inv1 = 1.0 / (1.0 - s1 * s1);
            sn_over_den[2 * i] = s1 * inv1;
            neg_inv_den[2 * i] = -inv1;
            weights[2 * i] = wi;

            let s2 = (0.5 * asr * (1.0 + xi)).sin();
            let inv2 = 1.0 / (1.0 - s2 * s2);
            sn_over_den[2 * i + 1] = s2 * inv2;
            neg_inv_den[2 * i + 1] = -inv2;
            weights[2 * i + 1] = wi;
        }
        for r in 0..nr {
            let hr = tau_r[r];
            let hr2 = hr * hr;
            let pr = phi_r[r + 1];
            let row_off = (r + 1) * stride;
            for c in 0..nc {
                let kc_val = tau_c[c];
                let hk = hr * kc_val;
                let hs = 0.5 * (hr2 + kc_val * kc_val);
                let mut acc = 0.0;
                for q in 0..20 {
                    acc += weights[q] * (hk * sn_over_den[q] + hs * neg_inv_den[q]).exp();
                }
                f_grid[row_off + c + 1] = (acc * quad_scale + pr * phi_c[c + 1]).clamp(0.0, 1.0);
                g_grid[row_off + c + 1] =
                    pdf_scale * (-(hr2 - 2.0 * rho * hk + kc_val * kc_val) * inv_2omr2).exp();
            }
        }
    } else {
        for r in 0..nr {
            let hr = tau_r[r];
            let row_off = (r + 1) * stride;
            for c in 0..nc {
                let kc_val = tau_c[c];
                f_grid[row_off + c + 1] = bvn_cdf(hr, kc_val, rho);
                g_grid[row_off + c + 1] = bvn_pdf(hr, kc_val, rho);
            }
        }
    }
}

/// Natural log of the Gamma function `ln Gamma(z)` via Lanczos approximation (`g=7`, `n=9`).
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        PI.ln() - (PI * z).sin().abs().ln() - ln_gamma(1.0 - z)
    } else {
        let z1 = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z1 + i as f64);
        }
        let t = z1 + 7.5;
        0.5 * (2.0 * PI).ln() + (z1 + 0.5) * t.ln() - t + x.ln()
    }
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if a <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        1.0 - gamma_p_series(a, x)
    } else {
        gamma_q_cf(a, x)
    }
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    let gln = ln_gamma(a);
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 0..500 {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * 1e-15 {
            break;
        }
    }
    (sum * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0)
}

fn gamma_q_cf(a: f64, x: f64) -> f64 {
    let gln = ln_gamma(a);
    const FPMIN: f64 = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=500 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    ((-x + a * x.ln() - gln).exp() * h).clamp(0.0, 1.0)
}

/// Upper-tail survival probability `P(Chi2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if df <= 0.0 {
        return f64::NAN;
    }
    gamma_q(0.5 * df, 0.5 * x)
}

/// Regularized incomplete beta function `I_x(a, b)` via Lentz continued fraction.
pub fn beta_inc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lbeta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let front = (a * x.ln() + b * (1.0 - x).ln() - lbeta).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (front * beta_cf(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - front * beta_cf(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// F-distribution cumulative distribution function `P(F_{d1, d2} <= x)`.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let y = (d1 * x) / (d1 * x + d2);
    beta_inc(0.5 * d1, 0.5 * d2, y)
}

/// F-distribution survival function `P(F_{d1, d2} >= x)`.
pub fn f_sf(x: f64, d1: f64, d2: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let y = d2 / (d1 * x + d2);
    beta_inc(0.5 * d2, 0.5 * d1, y)
}

/// Inverse regularized incomplete beta `I_x^{-1}(a, b) = p` via safeguarded Newton-bisection.
pub fn beta_inc_inv(a: f64, b: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let lbeta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);

    // Initial guess via normal approximation on logit / Wilson-Hilferty
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut x = if a > 1.0 && b > 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut z = t - (2.30753 + 0.27061 * t) / (1.0 + (0.99229 + 0.04481 * t) * t);
        if p < 0.5 {
            z = -z;
        }
        let al = (z * z - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (z * (h + al).sqrt() / h)
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0))
                * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        (a / (a + b * (2.0 * w).exp())).clamp(1e-12, 1.0 - 1e-12)
    } else {
        (a / (a + b)).clamp(1e-12, 1.0 - 1e-12)
    };

    for _ in 0..80 {
        let fx = beta_inc(a, b, x) - p;
        if fx.abs() < 1e-13 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - lbeta).exp();
        let next = if pdf > 1e-300 { x - fx / pdf } else { 0.5 * (lo + hi) };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) < 1e-14 * x.max(1e-14) {
            break;
        }
    }
    x
}

/// F-distribution quantile `F^{-1}(p; d1, d2)`.
pub fn f_inv(p: f64, d1: f64, d2: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let y = beta_inc_inv(0.5 * d1, 0.5 * d2, p);
    if y >= 1.0 {
        return f64::INFINITY;
    }
    (d2 * y) / (d1 * (1.0 - y))
}

/// Deterministic `Xoshiro256++` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut splitmix = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
            spare_normal: None,
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)`.
    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform integer in `[0, bound)`.
    #[inline(always)]
    pub fn gen_range_usize(&mut self, bound: usize) -> usize {
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }

    /// Standard normal draw via Marsaglia polar method.
    #[inline]
    pub fn next_std_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let m = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = Some(v * m);
                return u * m;
            }
        }
    }

    /// Gamma(shape, scale=1) draw via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.next_f64().max(1e-300);
            return self.next_gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let mut x;
            let mut v;
            loop {
                x = self.next_std_normal();
                v = 1.0 + c * x;
                if v > 0.0 {
                    break;
                }
            }
            v = v * v * v;
            let u = self.next_f64();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Chi(df) draw = `sqrt(Chi2(df))`, used for Bartlett decomposition of Wishart matrices.
    #[inline]
    pub fn next_chi(&mut self, df: f64) -> f64 {
        (2.0 * self.next_gamma(0.5 * df)).sqrt()
    }
}

/// Two-sided p-value from standard normal z-score.
#[inline]
pub fn z_two_sided_p(z: f64) -> f64 {
    erfc_exact(z.abs() / SQRT_2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_and_inverse() {
        for &p in &[1e-12, 1e-6, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-12] {
            let z = norm_inv(p);
            let p2 = norm_cdf(z);
            assert!((p - p2).abs() < 1e-13, "p={p}, z={z}, p2={p2}");
        }
    }

    #[test]
    fn test_bvn_cdf_known_values() {
        // BVN(0, 0; rho) = 1/4 + arcsin(rho) / (2*pi) (Sheppard's theorem!)
        for &rho in &[-0.99_f64, -0.8, -0.5, 0.0, 0.3, 0.7, 0.95, 0.999] {
            let exact = 0.25 + rho.asin() / (2.0 * PI);
            let got = bvn_cdf(0.0, 0.0, rho);
            assert!((got - exact).abs() < 1e-13, "rho={rho}: got={got}, exact={exact}");
        }
        // Symmetry: BVN(h, k; rho) == BVN(k, h; rho)
        assert!((bvn_cdf(1.2, -0.7, 0.65) - bvn_cdf(-0.7, 1.2, 0.65)).abs() < 1e-14);
        assert!((bvn_cdf(1.2, -0.7, 0.98) - bvn_cdf(-0.7, 1.2, 0.98)).abs() < 1e-14);
    }

    #[test]
    fn test_chi2_and_f_quantiles() {
        // chi2(df=10) at 18.307038053275146 -> sf = 0.05
        assert!((chi2_sf(18.307038053275146, 10.0) - 0.05).abs() < 1e-10);
        // F(5, 20) 95th percentile = 2.71088983720969
        let q = f_inv(0.95, 5.0, 20.0);
        assert!((q - 2.71088983720969).abs() < 1e-10, "got {q}");
        assert!((f_cdf(q, 5.0, 20.0) - 0.95).abs() < 1e-12);
    }
}

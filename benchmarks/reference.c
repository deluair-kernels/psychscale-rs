/*
 * Equivalent Clang -O3 C99 reference benchmark for psychscale-rs.
 * Implements the exact same 4 psychometric workloads, algorithms, and deterministic
 * dataset generators as `crates/psychscale-cli/src/bench.rs`, timed in-process over
 * 9 runs after 2 warmups.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmp_double_desc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (db > da) - (db < da);
}

/* ---------- SplitMix64 dataset generator (identical to Rust & Python) ---------- */
typedef struct { uint64_t state; } SplitMix;

static inline uint64_t sm_next_u64(SplitMix *sm) {
    sm->state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = sm->state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double sm_next_f64(SplitMix *sm) {
    return (double)(sm_next_u64(sm) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void sm_next_norm_pair(SplitMix *sm, double *z0, double *z1) {
    double u1 = sm_next_f64(sm);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = sm_next_f64(sm);
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * M_PI * u2;
    *z0 = r * cos(theta);
    *z1 = r * sin(theta);
}

static double *generate_likert_dataset(int n, int p, int n_factors, uint64_t seed) {
    SplitMix sm = { seed };
    double *data = (double *)malloc((size_t)n * (size_t)p * sizeof(double));
    double *f = (double *)malloc((size_t)n_factors * sizeof(double));
    const double cuts[4] = { -1.15, -0.35, 0.35, 1.15 };
    for (int i = 0; i < n; ++i) {
        double g, dummy;
        sm_next_norm_pair(&sm, &g, &dummy);
        for (int k = 0; k < n_factors; k += 2) {
            double z0, z1;
            sm_next_norm_pair(&sm, &z0, &z1);
            f[k] = 0.5 * g + 0.8660254037844386 * z0;
            if (k + 1 < n_factors) f[k + 1] = 0.5 * g + 0.8660254037844386 * z1;
        }
        for (int j = 0; j < p; j += 2) {
            double e0, e1;
            sm_next_norm_pair(&sm, &e0, &e1);
            double x0 = 0.72 * f[j % n_factors] + 0.6939740629158989 * e0;
            double c0 = 1.0;
            for (int c = 0; c < 4; ++c) if (x0 > cuts[c]) c0 += 1.0;
            data[i * p + j] = c0;
            if (j + 1 < p) {
                double x1 = 0.72 * f[(j + 1) % n_factors] + 0.6939740629158989 * e1;
                double c1 = 1.0;
                for (int c = 0; c < 4; ++c) if (x1 > cuts[c]) c1 += 1.0;
                data[i * p + j + 1] = c1;
            }
        }
    }
    free(f);
    return data;
}

static double *generate_continuous_dataset(int n, int p, int n_factors, uint64_t seed) {
    SplitMix sm = { seed };
    double *data = (double *)malloc((size_t)n * (size_t)p * sizeof(double));
    double *f = (double *)malloc((size_t)n_factors * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double g, dummy;
        sm_next_norm_pair(&sm, &g, &dummy);
        for (int k = 0; k < n_factors; k += 2) {
            double z0, z1;
            sm_next_norm_pair(&sm, &z0, &z1);
            f[k] = 0.55 * g + 0.8351646544245032 * z0;
            if (k + 1 < n_factors) f[k + 1] = 0.55 * g + 0.8351646544245032 * z1;
        }
        for (int j = 0; j < p; j += 2) {
            double e0, e1;
            sm_next_norm_pair(&sm, &e0, &e1);
            double l0 = 0.68 + 0.02 * (double)(j % 5);
            data[i * p + j] = l0 * f[j % n_factors] + sqrt(1.0 - l0 * l0) * e0;
            if (j + 1 < p) {
                double l1 = 0.68 + 0.02 * (double)((j + 1) % 5);
                data[i * p + j + 1] = l1 * f[(j + 1) % n_factors] + sqrt(1.0 - l1 * l1) * e1;
            }
        }
    }
    free(f);
    return data;
}

/* ---------- Xoshiro256++ PRNG (identical to Rust stats::Rng) ---------- */
typedef struct {
    uint64_t s[4];
    int has_spare;
    double spare;
} Rng;

static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static void rng_init(Rng *r, uint64_t seed) {
    SplitMix sm = { seed };
    for (int i = 0; i < 4; ++i) r->s[i] = sm_next_u64(&sm);
    r->has_spare = 0;
    r->spare = 0.0;
}

static inline uint64_t rng_u64(Rng *r) {
    uint64_t res = rotl(r->s[0] + r->s[3], 23) + r->s[0];
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return res;
}

static inline double rng_f64(Rng *r) {
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double rng_norm(Rng *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    for (;;) {
        double u = 2.0 * rng_f64(r) - 1.0;
        double v = 2.0 * rng_f64(r) - 1.0;
        double s = u * u + v * v;
        if (s > 0.0 && s < 1.0) {
            double m = sqrt(-2.0 * log(s) / s);
            r->spare = v * m;
            r->has_spare = 1;
            return u * m;
        }
    }
}

static double rng_gamma(Rng *r, double shape) {
    if (shape < 1.0) {
        double u = rng_f64(r);
        if (u < 1e-300) u = 1e-300;
        return rng_gamma(r, shape + 1.0) * pow(u, 1.0 / shape);
    }
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            x = rng_norm(r);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        double u = rng_f64(r);
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
    }
}

static inline double rng_chi(Rng *r, double df) {
    return sqrt(2.0 * rng_gamma(r, 0.5 * df));
}

/* ---------- Special functions ---------- */
static inline double norm_cdf(double x) {
    return 0.5 * erfc(-x * 0.70710678118654752440);
}

static inline double norm_pdf(double x) {
    return 0.39894228040143267794 * exp(-0.5 * x * x);
}

static double norm_inv(double p) {
    static const double A[6] = { -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                  1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    static const double B[5] = { -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                  6.680131188771972e+01, -1.328068155288572e+01 };
    static const double C[6] = { -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                 -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    static const double D[4] = {  7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                  3.754408661907416e+00 };
    double x;
    if (p < 0.02425) {
        double q = sqrt(-2.0 * log(p));
        x = (((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0);
    } else if (p <= 1.0 - 0.02425) {
        double q = p - 0.5, r = q * q;
        x = (((((A[0]*r+A[1])*r+A[2])*r+A[3])*r+A[4])*r+A[5])*q / (((((B[0]*r+B[1])*r+B[2])*r+B[3])*r+B[4])*r+1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        x = -(((((C[0]*q+C[1])*q+C[2])*q+C[3])*q+C[4])*q+C[5]) / ((((D[0]*q+D[1])*q+D[2])*q+D[3])*q+1.0);
    }
    double e = norm_cdf(x) - p;
    double pdf = norm_pdf(x);
    if (pdf > 1e-300) {
        double u = e / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

static inline double bvn_pdf(double h, double k, double rho) {
    double omr2 = 1.0 - rho * rho;
    if (omr2 < 1e-30) omr2 = 1e-30;
    return 0.15915494309189533577 / sqrt(omr2) * exp(-(h*h - 2.0*rho*h*k + k*k) / (2.0 * omr2));
}

static const double GL10_X[10] = {
    0.076526521133497333755, 0.227785851141645078080, 0.373706088715419560673,
    0.510867001950827098004, 0.636053680726515025453, 0.746331906460150792614,
    0.839116971822218823395, 0.912234428251325905868, 0.963971927277913791268,
    0.993128599185094924786
};
static const double GL10_W[10] = {
    0.152753387130725850698, 0.149172986472603746788, 0.142096109318382051329,
    0.131688638449176626898, 0.118194531961518417312, 0.101930119817240435037,
    0.083276741576704748725, 0.062672048334109063570, 0.040601429800386941331,
    0.017614007139152118312
};

static double bvn_cdf(double h, double k, double rho) {
    if (rho == 0.0) return norm_cdf(h) * norm_cdf(k);
    double dh = -h, dk = -k, hk = dh * dk, bvn = 0.0;
    if (fabs(rho) < 0.925) {
        double hs = 0.5 * (dh * dh + dk * dk);
        double asr = asin(rho);
        for (int i = 0; i < 10; ++i) {
            double xi = GL10_X[i], wi = GL10_W[i];
            double sn1 = sin(0.5 * asr * (-xi + 1.0));
            double sn2 = sin(0.5 * asr * (xi + 1.0));
            bvn += wi * (exp((sn1 * hk - hs) / (1.0 - sn1 * sn1)) +
                         exp((sn2 * hk - hs) / (1.0 - sn2 * sn2)));
        }
        bvn = bvn * asr / (4.0 * M_PI) + norm_cdf(-dh) * norm_cdf(-dk);
    } else {
        double dh_eff = dh, dk_eff = dk, hk_eff = hk;
        if (rho < 0.0) { dk_eff = -dk_eff; hk_eff = -hk_eff; }
        double ass = (1.0 - rho) * (1.0 + rho), a = sqrt(ass);
        double bs = (dh_eff - dk_eff) * (dh_eff - dk_eff);
        double c = (4.0 - hk_eff) / 8.0, d = (12.0 - hk_eff) / 16.0;
        double asr = -(bs / ass + hk_eff) / 2.0;
        if (asr > -100.0) {
            bvn = a * exp(asr) * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
        }
        if (-hk_eff < 100.0) {
            double b = sqrt(bs);
            bvn -= exp(-hk_eff / 2.0) * sqrt(2.0 * M_PI) * norm_cdf(-b / a) * b *
                   (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        double a_half = 0.5 * a;
        for (int i = 0; i < 10; ++i) {
            double xi = GL10_X[i], wi = GL10_W[i];
            for (int s = 0; s < 2; ++s) {
                double sign = s == 0 ? -1.0 : 1.0;
                double xs = a_half * (sign * xi + 1.0);
                double xs2 = xs * xs;
                double rs = sqrt(1.0 - xs2);
                double asr_i = -(bs / xs2 + hk_eff) / 2.0;
                if (asr_i > -100.0) {
                    double term = exp(-hk_eff * (1.0 - rs) / (2.0 * (1.0 + rs))) / rs -
                                  (1.0 + c * xs2 * (1.0 + d * xs2));
                    bvn += a_half * wi * exp(asr_i) * term;
                }
            }
        }
        bvn = -bvn / (2.0 * M_PI);
        if (rho > 0.0) {
            bvn += norm_cdf(-(dh_eff > dk_eff ? dh_eff : dk_eff));
        } else {
            bvn = -bvn;
            if (dk_eff > dh_eff) bvn += norm_cdf(dk_eff) - norm_cdf(dh_eff);
        }
    }
    if (bvn < 0.0) bvn = 0.0;
    if (bvn > 1.0) bvn = 1.0;
    return bvn;
}

static double beta_cf(double a, double b, double x) {
    const double FPMIN = 1e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 500; ++m) {
        double mf = (double)m, m2 = 2.0 * mf;
        double aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c; if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d; h *= d * c;
        double aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d; if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa2 / c; if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c; h *= del;
        if (fabs(del - 1.0) < 1e-15) break;
    }
    return h;
}

static double beta_inc(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double lb = lgamma(a) + lgamma(b) - lgamma(a + b);
    double front = exp(a * log(x) + b * log(1.0 - x) - lb);
    if (x < (a + 1.0) / (a + b + 2.0)) return front * beta_cf(a, b, x) / a;
    return 1.0 - front * beta_cf(b, a, 1.0 - x) / b;
}

static double f_inv(double p, double d1, double d2) {
    double a = 0.5 * d1, b = 0.5 * d2;
    double lb = lgamma(a) + lgamma(b) - lgamma(a + b);
    double lo = 0.0, hi = 1.0, x = a / (a + b);
    for (int it = 0; it < 80; ++it) {
        double fx = beta_inc(a, b, x) - p;
        if (fabs(fx) < 1e-13) break;
        if (fx < 0.0) lo = x; else hi = x;
        double pdf = exp((a - 1.0) * log(x) + (b - 1.0) * log(1.0 - x) - lb);
        double nx = pdf > 1e-300 ? x - fx / pdf : 0.5 * (lo + hi);
        x = (nx > lo && nx < hi) ? nx : 0.5 * (lo + hi);
        if (hi - lo < 1e-14 * (x > 1e-14 ? x : 1e-14)) break;
    }
    return (d2 * x) / (d1 * (1.0 - x));
}

/* ---------- Linear Algebra (EISPACK tred1/tql1, tred2/tql2, Cholesky, LU) ---------- */
static inline double pythag_c(double a, double b) {
    double aa = fabs(a), ab = fabs(b);
    if (aa > ab) { double r = ab / aa; return aa * sqrt(1.0 + r * r); }
    if (ab == 0.0) return 0.0;
    double r = aa / ab; return ab * sqrt(1.0 + r * r);
}

static void sym_eigenvalues_only(const double *sym_a, int n, double *a, double *d, double *e, double *out_desc) {
    memcpy(a, sym_a, (size_t)n * (size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        double *row_i = a + i * n;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += fabs(row_i[k]);
            if (scale == 0.0) {
                e[i] = row_i[l];
                d[i] = 0.0;
            } else {
                double inv_s = 1.0 / scale;
                for (int k = 0; k <= l; ++k) {
                    row_i[k] *= inv_s;
                    h += row_i[k] * row_i[k];
                }
                double f = row_i[l];
                double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                row_i[l] = f - g;
                double inv_h = 1.0 / h;
                double f_dot = 0.0;
                for (int j = 0; j <= l; ++j) {
                    double acc = 0.0;
                    double *row_j = a + j * n;
                    for (int k = 0; k <= j; ++k) acc += row_j[k] * row_i[k];
                    e[j] = acc;
                }
                for (int k = 1; k <= l; ++k) {
                    double *row_k = a + k * n;
                    double uk = row_i[k];
                    for (int j = 0; j < k; ++j) e[j] += row_k[j] * uk;
                }
                for (int j = 0; j <= l; ++j) {
                    e[j] *= inv_h;
                    f_dot += e[j] * row_i[j];
                }
                double hh = f_dot / (h + h);
                for (int j = 0; j <= l; ++j) e[j] -= hh * row_i[j];
                for (int j = 0; j <= l; ++j) {
                    double fj = row_i[j], gj = e[j];
                    double *row_j = a + j * n;
                    for (int k = 0; k <= j; ++k) row_j[k] -= fj * e[k] + gj * row_i[k];
                }
                d[i] = h;
            }
        } else {
            e[i] = row_i[l];
            d[i] = 0.0;
        }
    }
    e[0] = 0.0;
    for (int i = 0; i < n; ++i) d[i] = a[i * n + i];
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m + 1 < n) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 2.220446049250313e-16 * dd) break;
                m++;
            }
            if (m == l || ++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i], b = c * e[i];
                r = pythag_c(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    memcpy(out_desc, d, (size_t)n * sizeof(double));
    qsort(out_desc, (size_t)n, sizeof(double), cmp_double_desc);
}

static void sym_eigen_full(const double *mat, int n, double *vals_desc, double *vecs_desc) {
    double *z = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));
    memcpy(z, mat, (size_t)n * (size_t)n * sizeof(double));

    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; ++k) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l];
                double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                double f_dot = 0.0;
                for (int j = 0; j <= l; ++j) {
                    z[j * n + i] = z[i * n + j] / h;
                    double acc = 0.0;
                    for (int k = 0; k <= j; ++k) acc += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; ++k) acc += z[k * n + j] * z[i * n + k];
                    e[j] = acc / h;
                    f_dot += e[j] * z[i * n + j];
                }
                double hh = f_dot / (h + h);
                for (int j = 0; j <= l; ++j) {
                    double fj = z[i * n + j], gj = e[j] - hh * fj;
                    e[j] = gj;
                    for (int k = 0; k <= j; ++k) z[j * n + k] -= fj * e[k] + gj * z[i * n + k];
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (int j = 0; j < i; ++j) {
                double g = 0.0;
                for (int k = 0; k < i; ++k) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k < i; ++k) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for (int j = 0; j < i; ++j) { z[j * n + i] = 0.0; z[i * n + j] = 0.0; }
    }
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m + 1 < n) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 2.220446049250313e-16 * dd) break;
                m++;
            }
            if (m == l || ++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i], b = c * e[i];
                r = pythag_c(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    double z1 = z[k * n + i + 1], z0 = z[k * n + i];
                    z[k * n + i + 1] = s * z0 + c * z1;
                    z[k * n + i] = c * z0 - s * z1;
                }
            }
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    int *ord = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) ord[i] = i;
    for (int i = 0; i < n; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) if (d[ord[j]] > d[ord[best]]) best = j;
        int tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
    }
    for (int nc = 0; nc < n; ++nc) {
        int oc = ord[nc];
        vals_desc[nc] = d[oc];
        double ma = -1.0, sgn = 1.0;
        for (int r = 0; r < n; ++r) {
            double v = z[r * n + oc];
            if (fabs(v) > ma) { ma = fabs(v); sgn = v < 0.0 ? -1.0 : 1.0; }
        }
        for (int r = 0; r < n; ++r) vecs_desc[r * n + nc] = z[r * n + oc] * sgn;
    }
    free(ord); free(z); free(d); free(e);
}

static int cholesky_inv_logdet(const double *a, int n, double *inv, double *logdet) {
    double *l = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *linv = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double ld = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = a[i * n + j];
            for (int k = 0; k < j; ++k) sum -= l[i * n + k] * l[j * n + k];
            if (i == j) {
                if (sum <= 1e-15) { free(l); free(linv); return 0; }
                l[i * n + j] = sqrt(sum);
                ld += 2.0 * log(l[i * n + j]);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        linv[i * n + i] = 1.0 / l[i * n + i];
        for (int j = 0; j < i; ++j) {
            double sum = 0.0;
            for (int k = j; k < i; ++k) sum -= l[i * n + k] * linv[k * n + j];
            linv[i * n + j] = sum / l[i * n + i];
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int k = i; k < n; ++k) sum += linv[k * n + i] * linv[k * n + j];
            inv[i * n + j] = sum;
            inv[j * n + i] = sum;
        }
    }
    *logdet = ld;
    free(l); free(linv);
    return 1;
}

static int lu_inv_small(const double *a, int n, double *inv) {
    double *lu = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *rhs = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    memcpy(lu, a, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) rhs[i * n + i] = 1.0;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double mv = fabs(lu[col * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = fabs(lu[r * n + col]);
            if (v > mv) { mv = v; piv = r; }
        }
        if (mv < 1e-14) { free(lu); free(rhs); return 0; }
        if (piv != col) {
            for (int j = col; j < n; ++j) { double t = lu[col*n+j]; lu[col*n+j] = lu[piv*n+j]; lu[piv*n+j] = t; }
            for (int j = 0; j < n; ++j) { double t = rhs[col*n+j]; rhs[col*n+j] = rhs[piv*n+j]; rhs[piv*n+j] = t; }
        }
        double diag = lu[col * n + col];
        for (int r = col + 1; r < n; ++r) {
            double f = lu[r * n + col] / diag;
            lu[r * n + col] = 0.0;
            for (int j = col + 1; j < n; ++j) lu[r * n + j] -= f * lu[col * n + j];
            for (int j = 0; j < n; ++j) rhs[r * n + j] -= f * rhs[col * n + j];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double diag = lu[i * n + i];
        for (int j = 0; j < n; ++j) {
            double s = rhs[i * n + j];
            for (int k = i + 1; k < n; ++k) s -= lu[i * n + k] * inv[k * n + j];
            inv[i * n + j] = s / diag;
        }
    }
    free(lu); free(rhs);
    return 1;
}

static void pearson_corr(const double *data, int n, int p, double *r_out) {
    double *zt = (double *)malloc((size_t)p * (size_t)n * sizeof(double));
    for (int j = 0; j < p; ++j) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += data[i * p + j];
        double mean = sum / (double)n;
        double ss = 0.0;
        double *row = zt + j * n;
        for (int i = 0; i < n; ++i) {
            double d = data[i * p + j] - mean;
            row[i] = d;
            ss += d * d;
        }
        double inv_sd = 1.0 / sqrt(ss / (double)(n - 1));
        for (int i = 0; i < n; ++i) row[i] *= inv_sd;
    }
    double inv_nm1 = 1.0 / (double)(n - 1);
    for (int i = 0; i < p; ++i) {
        r_out[i * p + i] = 1.0;
        const double *ri = zt + i * n;
        for (int j = i + 1; j < p; ++j) {
            const double *rj = zt + j * n;
            double dot = 0.0;
            for (int k = 0; k < n; ++k) dot += ri[k] * rj[k];
            double v = dot * inv_nm1;
            if (v > 1.0) v = 1.0;
            if (v < -1.0) v = -1.0;
            r_out[i * p + j] = v;
            r_out[j * p + i] = v;
        }
    }
    free(zt);
}

/* ---------- Workload 1: Polychoric 50 x 2000 ---------- */
static double bench_polychoric(const double *data, int n, int p) {
    uint8_t *codes = (uint8_t *)malloc((size_t)p * (size_t)n);
    double *zt = (double *)malloc((size_t)p * (size_t)n * sizeof(double));
    double *taus = (double *)malloc((size_t)p * 4 * sizeof(double));
    double *phis = (double *)malloc((size_t)p * 6 * sizeof(double));

    for (int j = 0; j < p; ++j) {
        int cnt[5] = {0, 0, 0, 0, 0};
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = data[i * p + j];
            sum += v;
            int idx = (int)(v - 1.0);
            codes[j * n + i] = (uint8_t)idx;
            cnt[idx]++;
        }
        double mean = sum / (double)n, ss = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = data[i * p + j] - mean;
            zt[j * n + i] = d;
            ss += d * d;
        }
        double inv_sd = 1.0 / sqrt(ss / (double)(n - 1));
        for (int i = 0; i < n; ++i) zt[j * n + i] *= inv_sd;

        int cum = 0;
        phis[j * 6 + 0] = 0.0;
        phis[j * 6 + 5] = 1.0;
        for (int r = 0; r < 4; ++r) {
            cum += cnt[r];
            double t = norm_inv((double)cum / (double)n);
            taus[j * 4 + r] = t;
            phis[j * 6 + r + 1] = norm_cdf(t);
        }
    }

    double sum_off = 0.0;
    double inv_nm1 = 1.0 / (double)(n - 1);
    double f_grid[36], g_grid[36];
    memset(f_grid, 0, sizeof(f_grid));
    memset(g_grid, 0, sizeof(g_grid));

    for (int j = 0; j < p; ++j) {
        const uint8_t *cj = codes + j * n;
        const double *zj = zt + j * n;
        const double *tr = taus + j * 4;
        const double *pr = phis + j * 6;
        for (int k = j + 1; k < p; ++k) {
            const uint8_t *ck = codes + k * n;
            const double *zk = zt + k * n;
            const double *tc = taus + k * 4;
            const double *pc = phis + k * 6;

            double dot = 0.0;
            for (int i = 0; i < n; ++i) dot += zj[i] * zk[i];
            double rho = dot * inv_nm1;
            if (rho > 0.95) rho = 0.95;
            if (rho < -0.95) rho = -0.95;

            double counts[25];
            memset(counts, 0, sizeof(counts));
            for (int i = 0; i < n; ++i) counts[cj[i] * 5 + ck[i]] += 1.0;

            for (int c = 0; c <= 5; ++c) { f_grid[c] = 0.0; f_grid[30 + c] = pc[c]; }
            for (int r = 0; r <= 5; ++r) { f_grid[r * 6] = 0.0; f_grid[r * 6 + 5] = pr[r]; }

            double ll = 0.0, grad = 0.0, fisher = 0.0;
            for (int iter = 0; iter <= 40; ++iter) {
                double eval_rho = rho;
                for (int r = 1; r < 5; ++r) {
                    for (int c = 1; c < 5; ++c) {
                        f_grid[r * 6 + c] = bvn_cdf(tr[r - 1], tc[c - 1], eval_rho);
                        g_grid[r * 6 + c] = bvn_pdf(tr[r - 1], tc[c - 1], eval_rho);
                    }
                }
                ll = 0.0; grad = 0.0; fisher = 0.0;
                for (int r = 0; r < 5; ++r) {
                    for (int c = 0; c < 5; ++c) {
                        double prc = f_grid[(r+1)*6 + c+1] - f_grid[r*6 + c+1] - f_grid[(r+1)*6 + c] + f_grid[r*6 + c];
                        if (prc < 1e-15) prc = 1e-15;
                        double dprc = g_grid[(r+1)*6 + c+1] - g_grid[r*6 + c+1] - g_grid[(r+1)*6 + c] + g_grid[r*6 + c];
                        double nrc = counts[r * 5 + c];
                        if (nrc > 0.0) { ll += nrc * log(prc); grad += nrc * (dprc / prc); }
                        fisher += (dprc * dprc) / prc;
                    }
                }
                fisher *= (double)n;
                if (iter == 40 || fabs(grad) < 1e-12 * (double)n) break;
                if ((rho >= 0.9999 && grad > 0.0) || (rho <= -0.9999 && grad < 0.0)) break;
                double step = fisher > 1e-12 ? grad / fisher : (grad > 0 ? 0.05 : -0.05);
                if (step > 0.35) step = 0.35;
                if (step < -0.35) step = -0.35;

                int accepted = 0;
                double new_rho = rho;
                for (int ls = 0; ls < 16; ++ls) {
                    new_rho = rho + step;
                    if (new_rho > 0.9999) new_rho = 0.9999;
                    if (new_rho < -0.9999) new_rho = -0.9999;
                    if (fabs(new_rho - rho) < 1e-14) break;
                    for (int r = 1; r < 5; ++r) {
                        for (int c = 1; c < 5; ++c) {
                            f_grid[r * 6 + c] = bvn_cdf(tr[r - 1], tc[c - 1], new_rho);
                        }
                    }
                    double ll2 = 0.0;
                    for (int r = 0; r < 5; ++r) {
                        for (int c = 0; c < 5; ++c) {
                            double nrc = counts[r * 5 + c];
                            if (nrc > 0.0) {
                                double prc = f_grid[(r+1)*6 + c+1] - f_grid[r*6 + c+1] - f_grid[(r+1)*6 + c] + f_grid[r*6 + c];
                                if (prc < 1e-15) prc = 1e-15;
                                ll2 += nrc * log(prc);
                            }
                        }
                    }
                    if (ll2 >= ll - 1e-13) { accepted = 1; break; }
                    step *= 0.5;
                }
                if (!accepted) break;
                double delta = fabs(new_rho - rho);
                rho = new_rho;
                if (delta < 1e-11) break;
            }
            sum_off += rho;
        }
    }

    free(codes); free(zt); free(taus); free(phis);
    return sum_off;
}

/* ---------- Workload 2: Horn's Parallel Analysis (p=60, n=1000, 2000 iter) ---------- */
static double bench_parallel(const double *r_obs, int n_obs, int p, int n_iter) {
    double *l_mat = (double *)calloc((size_t)p * (size_t)p, sizeof(double));
    double *sim_r = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *a_buf = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *d_buf = (double *)malloc((size_t)p * sizeof(double));
    double *e_buf = (double *)malloc((size_t)p * sizeof(double));
    double *obs_ev = (double *)malloc((size_t)p * sizeof(double));
    double *sim_ev = (double *)malloc((size_t)p * sizeof(double));
    double *sum_ev = (double *)calloc((size_t)p, sizeof(double));
    double *draws = (double *)malloc((size_t)p * (size_t)n_iter * sizeof(double));

    sym_eigenvalues_only(r_obs, p, a_buf, d_buf, e_buf, obs_ev);

    Rng rng;
    rng_init(&rng, 42);
    for (int it = 0; it < n_iter; ++it) {
        for (int i = 0; i < p; ++i) {
            double *row = l_mat + i * p;
            double norm2 = 0.0;
            for (int j = 0; j < i; ++j) {
                double z = rng_norm(&rng);
                row[j] = z;
                norm2 += z * z;
            }
            double diag = rng_chi(&rng, (double)(n_obs - 1 - i));
            row[i] = diag;
            norm2 += diag * diag;
            double inv_n = 1.0 / sqrt(norm2);
            for (int j = 0; j <= i; ++j) row[j] *= inv_n;
        }
        for (int i = 0; i < p; ++i) {
            sim_r[i * p + i] = 1.0;
            const double *ri = l_mat + i * p;
            for (int j = 0; j < i; ++j) {
                const double *rj = l_mat + j * p;
                double dot = 0.0;
                for (int k = 0; k <= j; ++k) dot += ri[k] * rj[k];
                sim_r[i * p + j] = dot;
                sim_r[j * p + i] = dot;
            }
        }
        sym_eigenvalues_only(sim_r, p, a_buf, d_buf, e_buf, sim_ev);
        for (int k = 0; k < p; ++k) {
            sum_ev[k] += sim_ev[k];
            draws[k * n_iter + it] = sim_ev[k];
        }
    }

    double cs = 0.0;
    for (int k = 0; k < p; ++k) {
        cs += obs_ev[k] + sum_ev[k] / (double)n_iter;
        double *sl = draws + k * n_iter;
        qsort(sl, (size_t)n_iter, sizeof(double), cmp_double);
        double pos = 0.95 * (double)(n_iter - 1);
        int lo = (int)floor(pos), hi = (int)ceil(pos);
        double frac = pos - (double)lo;
        cs += sl[lo] * (1.0 - frac) + sl[hi] * frac;
    }

    free(l_mat); free(sim_r); free(a_buf); free(d_buf); free(e_buf);
    free(obs_ev); free(sim_ev); free(sum_ev); free(draws);
    return cs;
}

/* ---------- Workload 3: Full EFA pipeline (80 x 2000, KMO + Bartlett + MAP + PAF m=5 + Oblimin) ---------- */
static double bench_efa_pipeline(const double *data, int n, int p, int m) {
    double *r = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *rinv = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double logdet = 0.0;
    pearson_corr(data, n, p, r);
    cholesky_inv_logdet(r, p, rinv, &logdet);

    // KMO
    double total_r2 = 0.0, total_q2 = 0.0;
    double *isd = (double *)malloc((size_t)p * sizeof(double));
    for (int i = 0; i < p; ++i) isd[i] = 1.0 / sqrt(rinv[i * p + i]);
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            if (i == j) continue;
            double rij = r[i * p + j];
            double qij = -rinv[i * p + j] * isd[i] * isd[j];
            total_r2 += rij * rij;
            total_q2 += qij * qij;
        }
    }
    double kmo_val = total_r2 / (total_r2 + total_q2);
    double bart_chi2 = -(((double)n - 1.0) - (2.0 * (double)p + 5.0) / 6.0) * logdet;

    // Eigendecomposition of R (for MAP & PAF)
    double *ev = (double *)malloc((size_t)p * sizeof(double));
    double *vecs = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    sym_eigen_full(r, p, ev, vecs);

    // Velicer MAP (first 10 values)
    double *c_part = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    memcpy(c_part, r, (size_t)p * (size_t)p * sizeof(double));
    double denom_map = (double)(p * (p - 1));
    double map_sum10 = 0.0;
    {
        double s2 = 0.0;
        for (int i = 0; i < p; ++i)
            for (int j = i + 1; j < p; ++j) s2 += 2.0 * r[i*p+j] * r[i*p+j];
        map_sum10 += s2 / denom_map;
    }
    double *pc_inv = (double *)malloc((size_t)p * sizeof(double));
    for (int step = 0; step < p - 1; ++step) {
        double sc = ev[step] > 0.0 ? sqrt(ev[step]) : 0.0;
        for (int i = 0; i < p; ++i) {
            double ai = vecs[i * p + step] * sc;
            for (int j = 0; j <= i; ++j) {
                double d = ai * vecs[j * p + step] * sc;
                c_part[i * p + j] -= d;
                if (i != j) c_part[j * p + i] -= d;
            }
        }
        if (step + 1 < 10) {
            for (int i = 0; i < p; ++i) pc_inv[i] = 1.0 / sqrt(c_part[i * p + i]);
            double s2 = 0.0;
            for (int i = 0; i < p; ++i) {
                for (int j = i + 1; j < p; ++j) {
                    double pr = c_part[i * p + j] * pc_inv[i] * pc_inv[j];
                    s2 += 2.0 * pr * pr;
                }
            }
            map_sum10 += s2 / denom_map;
        }
    }

    // PAF extraction (m=5)
    double *h2 = (double *)malloc((size_t)p * sizeof(double));
    for (int i = 0; i < p; ++i) {
        double smc = 1.0 - 1.0 / rinv[i * p + i];
        if (smc < 0.0) smc = 0.0;
        if (smc > 0.995) smc = 0.995;
        h2[i] = smc;
    }
    double *red = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *load = (double *)malloc((size_t)p * (size_t)m * sizeof(double));
    memcpy(red, r, (size_t)p * (size_t)p * sizeof(double));
    for (int it = 0; it < 200; ++it) {
        for (int i = 0; i < p; ++i) red[i * p + i] = h2[i];
        sym_eigen_full(red, p, ev, vecs);
        double max_diff = 0.0;
        for (int i = 0; i < p; ++i) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) {
                double l_ik = vecs[i * p + k] * (ev[k] > 0.0 ? sqrt(ev[k]) : 0.0);
                load[i * m + k] = l_ik;
                s += l_ik * l_ik;
            }
            if (s > 0.995) s = 0.995;
            double diff = fabs(s - h2[i]);
            if (diff > max_diff) max_diff = diff;
            h2[i] = s;
        }
        if (max_diff < 1e-7) break;
    }
    double sum_h2 = 0.0;
    for (int i = 0; i < p; ++i) sum_h2 += h2[i];

    // Direct Oblimin (gamma=0) with Kaiser normalization
    double *rn = (double *)malloc((size_t)p * sizeof(double));
    double *a_norm = (double *)malloc((size_t)p * (size_t)m * sizeof(double));
    for (int i = 0; i < p; ++i) {
        double s2 = 0.0;
        for (int k = 0; k < m; ++k) s2 += load[i * m + k] * load[i * m + k];
        rn[i] = sqrt(s2);
        double inv = rn[i] > 1e-12 ? 1.0 / rn[i] : 1.0;
        for (int k = 0; k < m; ++k) a_norm[i * m + k] = load[i * m + k] * inv;
    }

    double t[25], tinv[25], t_try[25], tinv_try[25], g_mat[25], gp[25];
    memset(t, 0, sizeof(t));
    for (int i = 0; i < m; ++i) t[i * m + i] = 1.0;
    double *l_cur = (double *)malloc((size_t)p * (size_t)m * sizeof(double));
    double *l_try = (double *)malloc((size_t)p * (size_t)m * sizeof(double));
    double *gq = (double *)malloc((size_t)p * (size_t)m * sizeof(double));

    lu_inv_small(t, m, tinv);
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) s += a_norm[i*m+k] * tinv[j*m+k];
            l_cur[i*m+j] = s;
        }

    // Eval oblimin gamma=0
    double f_cur = 0.0;
    for (int i = 0; i < p; ++i) {
        double rs = 0.0;
        for (int j = 0; j < m; ++j) rs += l_cur[i*m+j] * l_cur[i*m+j];
        for (int j = 0; j < m; ++j) {
            double l2 = l_cur[i*m+j] * l_cur[i*m+j];
            double xij = rs - l2;
            f_cur += 0.25 * l2 * xij;
            gq[i*m+j] = l_cur[i*m+j] * xij;
        }
    }
    double alpha = 1.0;
    for (int iter = 0; iter < 1000; ++iter) {
        double ltgq[25] = {0};
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                double s = 0.0;
                for (int r_i = 0; r_i < p; ++r_i) s += l_cur[r_i*m+i] * gq[r_i*m+j];
                ltgq[i*m+j] = s;
            }
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) {
                double s = 0.0;
                for (int k = 0; k < m; ++k) s += ltgq[j*m+k] * tinv[k*m+i];
                g_mat[i*m+j] = -s;
            }
        double snorm2 = 0.0;
        for (int j = 0; j < m; ++j) {
            double dot = 0.0;
            for (int i = 0; i < m; ++i) dot += t[i*m+j] * g_mat[i*m+j];
            for (int i = 0; i < m; ++i) {
                double v = g_mat[i*m+j] - t[i*m+j] * dot;
                gp[i*m+j] = v;
                snorm2 += v * v;
            }
        }
        double snorm = sqrt(snorm2);
        if (snorm < 1e-7) break;
        alpha *= 2.0;
        int accepted = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int idx = 0; idx < m*m; ++idx) t_try[idx] = t[idx] - alpha * gp[idx];
            for (int j = 0; j < m; ++j) {
                double n2 = 0.0;
                for (int i = 0; i < m; ++i) n2 += t_try[i*m+j] * t_try[i*m+j];
                double inv_n = 1.0 / sqrt(n2);
                for (int i = 0; i < m; ++i) t_try[i*m+j] *= inv_n;
            }
            if (!lu_inv_small(t_try, m, tinv_try)) { alpha *= 0.5; continue; }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < m; ++j) {
                    double s = 0.0;
                    for (int k = 0; k < m; ++k) s += a_norm[i*m+k] * tinv_try[j*m+k];
                    l_try[i*m+j] = s;
                }
            double f_try = 0.0;
            for (int i = 0; i < p; ++i) {
                double rs = 0.0;
                for (int j = 0; j < m; ++j) rs += l_try[i*m+j] * l_try[i*m+j];
                for (int j = 0; j < m; ++j) {
                    double l2 = l_try[i*m+j] * l_try[i*m+j];
                    f_try += 0.25 * l2 * (rs - l2);
                }
            }
            if (f_try < f_cur - 0.5 * snorm * snorm * alpha * 1e-4) {
                memcpy(t, t_try, (size_t)(m*m)*sizeof(double));
                memcpy(tinv, tinv_try, (size_t)(m*m)*sizeof(double));
                memcpy(l_cur, l_try, (size_t)(p*m)*sizeof(double));
                f_cur = f_try;
                for (int i = 0; i < p; ++i) {
                    double rs = 0.0;
                    for (int j = 0; j < m; ++j) rs += l_cur[i*m+j] * l_cur[i*m+j];
                    for (int j = 0; j < m; ++j) {
                        double l2 = l_cur[i*m+j] * l_cur[i*m+j];
                        gq[i*m+j] = l_cur[i*m+j] * (rs - l2);
                    }
                }
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
    }

    // Denormalize pattern & compute sum of SS loadings = trace(Phi * L^T * L)
    for (int i = 0; i < p; ++i)
        for (int j = 0; j < m; ++j) l_cur[i*m+j] *= rn[i];
    double phi[25] = {0};
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) s += t[k*m+i] * t[k*m+j];
            phi[i*m+j] = s;
        }
    double sum_ss = 0.0;
    for (int k = 0; k < m; ++k) {
        for (int i = 0; i < p; ++i) {
            double s_ik = 0.0;
            for (int j = 0; j < m; ++j) s_ik += l_cur[i*m+j] * phi[j*m+k];
            sum_ss += s_ik * l_cur[i*m+k];
        }
    }

    free(r); free(rinv); free(isd); free(ev); free(vecs); free(c_part); free(pc_inv);
    free(h2); free(red); free(load); free(rn); free(a_norm); free(l_cur); free(l_try); free(gq);

    return kmo_val + bart_chi2 * 1e-6 + map_sum10 + sum_h2 + sum_ss;
}

/* ---------- Workload 4: Reliability Suite (N=2000, k=20: Cronbach + Feldt + Guttman 1..6 + ICC) ---------- */
static double bench_reliability_suite(const double *data, int n, int k) {
    // Covariance matrix
    double *ct = (double *)malloc((size_t)k * (size_t)n * sizeof(double));
    for (int j = 0; j < k; ++j) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += data[i * k + j];
        double mean = s / (double)n;
        for (int i = 0; i < n; ++i) ct[j * n + i] = data[i * k + j] - mean;
    }
    double *cov = (double *)malloc((size_t)k * (size_t)k * sizeof(double));
    double *corr = (double *)malloc((size_t)k * (size_t)k * sizeof(double));
    double *rinv = (double *)malloc((size_t)k * (size_t)k * sizeof(double));
    double inv_nm1 = 1.0 / (double)(n - 1);
    for (int i = 0; i < k; ++i) {
        for (int j = i; j < k; ++j) {
            double dot = 0.0;
            for (int r = 0; r < n; ++r) dot += ct[i * n + r] * ct[j * n + r];
            cov[i * k + j] = dot * inv_nm1;
            cov[j * k + i] = dot * inv_nm1;
        }
    }
    double v_d = 0.0, v_t = 0.0, c2 = 0.0, max_row_c2 = 0.0;
    for (int i = 0; i < k; ++i) {
        v_d += cov[i * k + i];
        double rc2 = 0.0;
        for (int j = 0; j < k; ++j) {
            double s = cov[i * k + j];
            v_t += s;
            if (i != j) { c2 += s * s; rc2 += s * s; }
        }
        if (rc2 > max_row_c2) max_row_c2 = rc2;
    }
    double kf = (double)k;
    double l1 = 1.0 - v_d / v_t;
    double l2 = l1 + sqrt((kf / (kf - 1.0)) * c2) / v_t;
    double l3 = (kf / (kf - 1.0)) * l1;
    double l5 = l1 + 2.0 * sqrt(max_row_c2) / v_t;

    double sds[64];
    for (int i = 0; i < k; ++i) sds[i] = sqrt(cov[i * k + i]);
    for (int i = 0; i < k; ++i) {
        corr[i * k + i] = 1.0;
        for (int j = i + 1; j < k; ++j) {
            double rv = cov[i * k + j] / (sds[i] * sds[j]);
            corr[i * k + j] = rv;
            corr[j * k + i] = rv;
        }
    }
    double ld = 0.0;
    cholesky_inv_logdet(corr, k, rinv, &ld);
    double sum_e2 = 0.0;
    for (int i = 0; i < k; ++i) sum_e2 += cov[i * k + i] / rinv[i * k + i];
    double l6 = 1.0 - sum_e2 / v_t;

    // Exact Feldt 95% CI
    double df1 = (double)((n - 1) * (k - 1)), df2 = (double)(n - 1);
    double ci_lo = 1.0 - (1.0 - l3) * f_inv(0.975, df1, df2);
    double ci_hi = 1.0 - (1.0 - l3) * f_inv(0.025, df1, df2);

    // Exact Guttman lambda_4 via Gray-code enumeration
    int n_masks = 1 << (k - 1);
    uint8_t in_a[32];
    memset(in_a, 0, sizeof(in_a));
    in_a[0] = 1;
    double cross = 0.0;
    for (int j = 1; j < k; ++j) cross += cov[j];
    double best_cross = cross;
    int prev_gray = 0;
    for (int step = 1; step < n_masks; ++step) {
        int gray = step ^ (step >> 1);
        int bit = __builtin_ctz((unsigned)(gray ^ prev_gray));
        int item = bit + 1;
        uint8_t was = in_a[item];
        in_a[item] = !was;
        double delta = 0.0;
        const double *row = cov + item * k;
        for (int j = 0; j < k; ++j) {
            if (j == item) continue;
            delta += (in_a[j] == was) ? row[j] : -row[j];
        }
        cross += delta;
        if (gray != n_masks - 1 && cross > best_cross) best_cross = cross;
        prev_gray = gray;
    }
    double l4 = (4.0 * best_cross) / v_t;

    // ICC(2,1) and ICC(3,k)
    double nf = (double)n;
    double gm = 0.0;
    for (int i = 0; i < n * k; ++i) gm += data[i];
    gm /= (nf * kf);
    double ssr = 0.0, ssc = 0.0, sst = 0.0;
    for (int i = 0; i < n; ++i) {
        double rm = 0.0;
        for (int j = 0; j < k; ++j) {
            double x = data[i * k + j];
            rm += x;
            sst += (x - gm) * (x - gm);
        }
        rm /= kf;
        ssr += kf * (rm - gm) * (rm - gm);
    }
    for (int j = 0; j < k; ++j) {
        double cm = 0.0;
        for (int i = 0; i < n; ++i) cm += data[i * k + j];
        cm /= nf;
        ssc += nf * (cm - gm) * (cm - gm);
    }
    double sse = sst - ssr - ssc;
    double msr = ssr / (nf - 1.0);
    double msc = ssc / (kf - 1.0);
    double mse = sse / ((nf - 1.0) * (kf - 1.0));
    double icc2_1 = (msr - mse) / (msr + (kf - 1.0) * mse + (kf / nf) * (msc - mse));
    double icc3_k = (msr - mse) / msr;

    free(ct); free(cov); free(corr); free(rinv);
    return l3 + ci_lo + ci_hi + l1 + l2 + l3 + l4 + l5 + l6 + icc2_1 + icc3_k;
}

typedef struct {
    double median_ms, min_ms, max_ms, checksum;
    double runs[9];
} BenchOut;

static void print_bench(const char *name, const BenchOut *b, int trailing_comma) {
    printf("  \"%s\": { \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"checksum\": %.12f, \"runs_ms\": [",
           name, b->median_ms, b->min_ms, b->max_ms, b->checksum);
    for (int i = 0; i < 9; ++i) printf("%.4f%s", b->runs[i], i < 8 ? ", " : "");
    printf("] }%s\n", trailing_comma ? "," : "");
}

int main(void) {
    double *likert_50 = generate_likert_dataset(2000, 50, 5, 202601ULL);
    double *cont_60 = generate_continuous_dataset(1000, 60, 5, 202602ULL);
    double *r_60 = (double *)malloc(60 * 60 * sizeof(double));
    pearson_corr(cont_60, 1000, 60, r_60);
    double *cont_80 = generate_continuous_dataset(2000, 80, 5, 202603ULL);
    double *cont_20 = generate_continuous_dataset(2000, 20, 2, 202604ULL);

    volatile double sink = 0.0;
    BenchOut b1, b2, b3, b4;
    double tmp[9];

    // W1
    for (int w = 0; w < 2; ++w) sink = bench_polychoric(likert_50, 2000, 50);
    for (int r = 0; r < 9; ++r) {
        double t0 = now_ms();
        b1.checksum = bench_polychoric(likert_50, 2000, 50);
        b1.runs[r] = now_ms() - t0;
        sink = b1.checksum;
    }
    memcpy(tmp, b1.runs, sizeof(tmp)); qsort(tmp, 9, sizeof(double), cmp_double);
    b1.median_ms = tmp[4]; b1.min_ms = tmp[0]; b1.max_ms = tmp[8];

    // W2
    for (int w = 0; w < 2; ++w) sink = bench_parallel(r_60, 1000, 60, 2000);
    for (int r = 0; r < 9; ++r) {
        double t0 = now_ms();
        b2.checksum = bench_parallel(r_60, 1000, 60, 2000);
        b2.runs[r] = now_ms() - t0;
        sink = b2.checksum;
    }
    memcpy(tmp, b2.runs, sizeof(tmp)); qsort(tmp, 9, sizeof(double), cmp_double);
    b2.median_ms = tmp[4]; b2.min_ms = tmp[0]; b2.max_ms = tmp[8];

    // W3
    for (int w = 0; w < 2; ++w) sink = bench_efa_pipeline(cont_80, 2000, 80, 5);
    for (int r = 0; r < 9; ++r) {
        double t0 = now_ms();
        b3.checksum = bench_efa_pipeline(cont_80, 2000, 80, 5);
        b3.runs[r] = now_ms() - t0;
        sink = b3.checksum;
    }
    memcpy(tmp, b3.runs, sizeof(tmp)); qsort(tmp, 9, sizeof(double), cmp_double);
    b3.median_ms = tmp[4]; b3.min_ms = tmp[0]; b3.max_ms = tmp[8];

    // W4
    for (int w = 0; w < 2; ++w) sink = bench_reliability_suite(cont_20, 2000, 20);
    for (int r = 0; r < 9; ++r) {
        double t0 = now_ms();
        b4.checksum = bench_reliability_suite(cont_20, 2000, 20);
        b4.runs[r] = now_ms() - t0;
        sink = b4.checksum;
    }
    memcpy(tmp, b4.runs, sizeof(tmp)); qsort(tmp, 9, sizeof(double), cmp_double);
    b4.median_ms = tmp[4]; b4.min_ms = tmp[0]; b4.max_ms = tmp[8];

    (void)sink;
    printf("{\n");
    print_bench("polychoric_50x2000", &b1, 1);
    print_bench("parallel_60x1000_2000iter", &b2, 1);
    print_bench("efa_pipeline_80x2000", &b3, 1);
    print_bench("reliability_suite_20x2000", &b4, 0);
    printf("}\n");

    free(likert_50); free(cont_60); free(r_60); free(cont_80); free(cont_20);
    return 0;
}

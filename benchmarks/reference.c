/*
 * Symmetric Clang -O3 -mcpu=native C99 reference benchmark for psychscale-rs (SOTA v2).
 * Loads the exact same real empirical datasets from `data/` and runs the exact same
 * 7 psychometric & scale workloads as `crates/psychscale-cli/src/bench.rs`, timed
 * in-process over 9 runs after 2 warmups.
 */
#include <ctype.h>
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

/* ---------- Minimal CSV Loader with Column Selection & NaN Missing Support ---------- */
static double *load_csv_cols(const char *path, const int *col_idx, int n_sel, int *out_nrows) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "Failed to open CSV: %s\n", path);
        exit(1);
    }
    size_t cap = 4096;
    int nrows = 0;
    double *data = (double *)malloc(cap * (size_t)n_sel * sizeof(double));
    char line[8192];
    int line_no = 0;
    while (fgets(line, sizeof(line), fp)) {
        // Strip trailing newline
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        line_no++;
        if (line_no == 1) continue; // skip header

        if ((size_t)nrows >= cap) {
            cap *= 2;
            data = (double *)realloc(data, cap * (size_t)n_sel * sizeof(double));
        }

        // Tokenize CSV (handles simple unquoted numeric CSVs)
        const char *fields[64];
        int nf = 0;
        char *p = line;
        while (nf < 64) {
            fields[nf++] = p;
            char *comma = strchr(p, ',');
            if (!comma) break;
            *comma = '\0';
            p = comma + 1;
        }
        for (int s = 0; s < n_sel; ++s) {
            int ci = col_idx[s];
            const char *tok = (ci < nf) ? fields[ci] : "";
            while (*tok && isspace((unsigned char)*tok)) tok++;
            if (*tok == '\0' || strcmp(tok, "NA") == 0 || strcmp(tok, "NaN") == 0 || strcmp(tok, ".") == 0) {
                data[(size_t)nrows * (size_t)n_sel + (size_t)s] = NAN;
            } else {
                char *endp = NULL;
                double v = strtod(tok, &endp);
                data[(size_t)nrows * (size_t)n_sel + (size_t)s] = (endp == tok) ? NAN : v;
            }
        }
        nrows++;
    }
    fclose(fp);
    *out_nrows = nrows;
    return data;
}

static double *expand_empirical(const double *base, int base_n, int p, int target_n) {
    double *out = (double *)malloc((size_t)target_n * (size_t)p * sizeof(double));
    for (int i = 0; i < target_n; ++i) {
        memcpy(out + (size_t)i * (size_t)p,
               base + (size_t)(i % base_n) * (size_t)p,
               (size_t)p * sizeof(double));
    }
    return out;
}

/* ---------- SplitMix64 + Xoshiro256++ PRNG (identical to Rust) ---------- */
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

typedef struct { uint64_t s[4]; int has_spare; double spare; } Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static void rng_init(Rng *r, uint64_t seed) {
    SplitMix sm = { seed };
    for (int i = 0; i < 4; ++i) r->s[i] = sm_next_u64(&sm);
    r->has_spare = 0; r->spare = 0.0;
}
static inline uint64_t rng_u64(Rng *r) {
    uint64_t res = rotl(r->s[0] + r->s[3], 23) + r->s[0];
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
    return res;
}
static inline double rng_f64(Rng *r) { return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline double rng_norm(Rng *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    for (;;) {
        double u = 2.0 * rng_f64(r) - 1.0, v = 2.0 * rng_f64(r) - 1.0;
        double s = u * u + v * v;
        if (s > 0.0 && s < 1.0) {
            double m = sqrt(-2.0 * log(s) / s);
            r->spare = v * m; r->has_spare = 1; return u * m;
        }
    }
}
static double rng_gamma(Rng *r, double shape) {
    if (shape < 1.0) {
        double u = rng_f64(r); if (u < 1e-300) u = 1e-300;
        return rng_gamma(r, shape + 1.0) * pow(u, 1.0 / shape);
    }
    double d = shape - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do { x = rng_norm(r); v = 1.0 + c * x; } while (v <= 0.0);
        v = v * v * v;
        double u = rng_f64(r);
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
    }
}
static inline double rng_chi(Rng *r, double df) { return sqrt(2.0 * rng_gamma(r, 0.5 * df)); }

/* ---------- Special Functions ---------- */
static inline double norm_cdf(double x) { return 0.5 * erfc(-x * 0.70710678118654752440); }
static inline double norm_pdf(double x) { return 0.39894228040143267794 * exp(-0.5 * x * x); }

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
    double e = norm_cdf(x) - p, pdf = norm_pdf(x);
    if (pdf > 1e-300) { double u = e / pdf; x -= u / (1.0 + 0.5 * x * u); }
    return x;
}

static inline double bvn_pdf(double h, double k, double rho) {
    double omr2 = 1.0 - rho * rho; if (omr2 < 1e-30) omr2 = 1e-30;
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
        double hs = 0.5 * (dh * dh + dk * dk), asr = asin(rho);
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
        if (asr > -100.0) bvn = a * exp(asr) * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0);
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
                double xs = a_half * (sign * xi + 1.0), xs2 = xs * xs, rs = sqrt(1.0 - xs2);
                double asr_i = -(bs / xs2 + hk_eff) / 2.0;
                if (asr_i > -100.0) {
                    double term = exp(-hk_eff * (1.0 - rs) / (2.0 * (1.0 + rs))) / rs - (1.0 + c * xs2 * (1.0 + d * xs2));
                    bvn += a_half * wi * exp(asr_i) * term;
                }
            }
        }
        bvn = -bvn / (2.0 * M_PI);
        if (rho > 0.0) bvn += norm_cdf(-(dh_eff > dk_eff ? dh_eff : dk_eff));
        else { bvn = -bvn; if (dk_eff > dh_eff) bvn += norm_cdf(dk_eff) - norm_cdf(dh_eff); }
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
    d = 1.0 / d; double h = d;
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

/* ---------- Linear Algebra (EISPACK tred1/tql1, tred2/tql2, Cholesky) ---------- */
static inline double pythag_c(double a, double b) {
    double aa = fabs(a), ab = fabs(b);
    if (aa > ab) { double r = ab / aa; return aa * sqrt(1.0 + r * r); }
    if (ab == 0.0) return 0.0;
    double r = aa / ab; return ab * sqrt(1.0 + r * r);
}

static void sym_eigenvalues_only(const double *sym_a, int n, double *a, double *d, double *e, double *out_desc) {
    memcpy(a, sym_a, (size_t)n * (size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; --i) {
        int l = i - 1; double h = 0.0, scale = 0.0; double *row_i = a + i * n;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += fabs(row_i[k]);
            if (scale == 0.0) { e[i] = row_i[l]; d[i] = 0.0; }
            else {
                double inv_s = 1.0 / scale;
                for (int k = 0; k <= l; ++k) { row_i[k] *= inv_s; h += row_i[k] * row_i[k]; }
                double f = row_i[l], g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; row_i[l] = f - g;
                double inv_h = 1.0 / h, f_dot = 0.0;
                for (int j = 0; j <= l; ++j) {
                    double acc = 0.0; double *row_j = a + j * n;
                    for (int k = 0; k <= j; ++k) acc += row_j[k] * row_i[k];
                    e[j] = acc;
                }
                for (int k = 1; k <= l; ++k) {
                    double *row_k = a + k * n; double uk = row_i[k];
                    for (int j = 0; j < k; ++j) e[j] += row_k[j] * uk;
                }
                for (int j = 0; j <= l; ++j) { e[j] *= inv_h; f_dot += e[j] * row_i[j]; }
                double hh = f_dot / (h + h);
                for (int j = 0; j <= l; ++j) e[j] -= hh * row_i[j];
                for (int j = 0; j <= l; ++j) {
                    double fj = row_i[j], gj = e[j]; double *row_j = a + j * n;
                    for (int k = 0; k <= j; ++k) row_j[k] -= fj * e[k] + gj * row_i[k];
                }
                d[i] = h;
            }
        } else { e[i] = row_i[l]; d[i] = 0.0; }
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
                if (fabs(e[m]) <= 2.220446049250313e-16 * (fabs(d[m]) + fabs(d[m + 1]))) break;
                m++;
            }
            if (m == l || ++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i], b = c * e[i]; r = pythag_c(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b; p = s * r;
                d[i + 1] = g + p; g = c * r - b;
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
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) scale += fabs(z[i * n + k]);
            if (scale == 0.0) e[i] = z[i * n + l];
            else {
                for (int k = 0; k <= l; ++k) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l], g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; z[i * n + l] = f - g;
                double f_dot = 0.0;
                for (int j = 0; j <= l; ++j) {
                    z[j * n + i] = z[i * n + j] / h;
                    double acc = 0.0;
                    for (int k = 0; k <= j; ++k) acc += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; ++k) acc += z[k * n + j] * z[i * n + k];
                    e[j] = acc / h; f_dot += e[j] * z[i * n + j];
                }
                double hh = f_dot / (h + h);
                for (int j = 0; j <= l; ++j) {
                    double fj = z[i * n + j], gj = e[j] - hh * fj; e[j] = gj;
                    for (int k = 0; k <= j; ++k) z[j * n + k] -= fj * e[k] + gj * z[i * n + k];
                }
            }
        } else e[i] = z[i * n + l];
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
        d[i] = z[i * n + i]; z[i * n + i] = 1.0;
        for (int j = 0; j < i; ++j) { z[j * n + i] = 0.0; z[i * n + j] = 0.0; }
    }
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m + 1 < n) {
                if (fabs(e[m]) <= 2.220446049250313e-16 * (fabs(d[m]) + fabs(d[m + 1]))) break;
                m++;
            }
            if (m == l || ++iter > 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = pythag_c(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; --i) {
                double f = s * e[i], b = c * e[i]; r = pythag_c(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b; p = s * r;
                d[i + 1] = g + p; g = c * r - b;
                for (int k = 0; k < n; ++k) {
                    double z1 = z[k * n + i + 1], z0 = z[k * n + i];
                    z[k * n + i + 1] = s * z0 + c * z1; z[k * n + i] = c * z0 - s * z1;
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
        int oc = ord[nc]; vals_desc[nc] = d[oc];
        double ma = -1.0, sgn = 1.0;
        for (int r = 0; r < n; ++r) { double v = z[r * n + oc]; if (fabs(v) > ma) { ma = fabs(v); sgn = v < 0.0 ? -1.0 : 1.0; } }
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
                l[i * n + j] = sqrt(sum); ld += 2.0 * log(l[i * n + j]);
            } else l[i * n + j] = sum / l[j * n + j];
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
            inv[i * n + j] = sum; inv[j * n + i] = sum;
        }
    }
    *logdet = ld; free(l); free(linv); return 1;
}

static void cov_and_corr(const double *data, int n, int p, double *cov, double *corr) {
    double means[64];
    for (int j = 0; j < p; ++j) means[j] = 0.0;
    for (int i = 0; i < n; ++i) {
        const double *row = data + (size_t)i * (size_t)p;
        for (int j = 0; j < p; ++j) means[j] += row[j];
    }
    for (int j = 0; j < p; ++j) means[j] /= (double)n;
    memset(cov, 0, (size_t)p * (size_t)p * sizeof(double));
    double dx[64];
    for (int i = 0; i < n; ++i) {
        const double *row = data + (size_t)i * (size_t)p;
        for (int j = 0; j < p; ++j) dx[j] = row[j] - means[j];
        for (int a = 0; a < p; ++a) {
            double da = dx[a];
            double *dst = cov + a * p;
            for (int b = a; b < p; ++b) dst[b] += da * dx[b];
        }
    }
    double inv_nm1 = 1.0 / (double)(n - 1);
    double inv_sd[64];
    for (int a = 0; a < p; ++a) {
        cov[a * p + a] *= inv_nm1;
        inv_sd[a] = 1.0 / sqrt(cov[a * p + a]);
        for (int b = a + 1; b < p; ++b) {
            double v = cov[a * p + b] * inv_nm1;
            cov[a * p + b] = v; cov[b * p + a] = v;
        }
    }
    for (int a = 0; a < p; ++a) {
        corr[a * p + a] = 1.0;
        for (int b = a + 1; b < p; ++b) {
            double r = cov[a * p + b] * inv_sd[a] * inv_sd[b];
            if (r > 1.0) r = 1.0;
            if (r < -1.0) r = -1.0;
            corr[a * p + b] = r; corr[b * p + a] = r;
        }
    }
}

static double compute_kmo_and_bartlett(const double *r, int p, int n_obs, double *out_bart, double *rinv_out) {
    double logdet = 0.0;
    cholesky_inv_logdet(r, p, rinv_out, &logdet);
    double isd[64];
    for (int i = 0; i < p; ++i) isd[i] = 1.0 / sqrt(rinv_out[i * p + i]);
    double tr2 = 0.0, tq2 = 0.0;
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) {
            if (i == j) continue;
            double rij = r[i * p + j];
            double qij = -rinv_out[i * p + j] * isd[i] * isd[j];
            tr2 += rij * rij; tq2 += qij * qij;
        }
    }
    *out_bart = -(((double)n_obs - 1.0) - (2.0 * (double)p + 5.0) / 6.0) * logdet;
    return tr2 / (tr2 + tq2);
}

static double run_paf_and_varimax(const double *r, const double *rinv, int p, int m, double *load_out) {
    double h2[64];
    for (int i = 0; i < p; ++i) {
        double smc = 1.0 - 1.0 / rinv[i * p + i];
        if (smc < 0.0) smc = 0.0;
        if (smc > 0.995) smc = 0.995;
        h2[i] = smc;
    }
    double *red = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    double *ev = (double *)malloc((size_t)p * sizeof(double));
    double *vecs = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
    memcpy(red, r, (size_t)p * (size_t)p * sizeof(double));
    for (int it = 0; it < 200; ++it) {
        for (int i = 0; i < p; ++i) red[i * p + i] = h2[i];
        sym_eigen_full(red, p, ev, vecs);
        double md = 0.0;
        for (int i = 0; i < p; ++i) {
            double s = 0.0;
            for (int k = 0; k < m; ++k) {
                double l = vecs[i * p + k] * (ev[k] > 0.0 ? sqrt(ev[k]) : 0.0);
                load_out[i * m + k] = l; s += l * l;
            }
            if (s > 0.995) s = 0.995;
            double d = fabs(s - h2[i]); if (d > md) md = d;
            h2[i] = s;
        }
        if (md < 1e-7) break;
    }
    // Kaiser Varimax via pairwise planar Givens sweeps (exact orthogonal Varimax)
    double rn[64];
    for (int i = 0; i < p; ++i) {
        double s2 = 0.0;
        for (int k = 0; k < m; ++k) s2 += load_out[i * m + k] * load_out[i * m + k];
        rn[i] = sqrt(s2);
        double inv = rn[i] > 1e-12 ? 1.0 / rn[i] : 1.0;
        for (int k = 0; k < m; ++k) load_out[i * m + k] *= inv;
    }
    for (int sw = 0; sw < 100; ++sw) {
        double max_ang = 0.0;
        for (int j = 0; j < m; ++j) {
            for (int k = j + 1; k < m; ++k) {
                double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
                for (int i = 0; i < p; ++i) {
                    double x = load_out[i * m + j], y = load_out[i * m + k];
                    double u = x * x - y * y, v = 2.0 * x * y;
                    a += u; b += v; c += u * u - v * v; d += 2.0 * u * v;
                }
                double num = d - 2.0 * a * b / (double)p;
                double den = c - (a * a - b * b) / (double)p;
                double phi = 0.25 * atan2(num, den);
                if (fabs(phi) > max_ang) max_ang = fabs(phi);
                if (fabs(phi) > 1e-10) {
                    double cs = cos(phi), sn = sin(phi);
                    for (int i = 0; i < p; ++i) {
                        double x = load_out[i * m + j], y = load_out[i * m + k];
                        load_out[i * m + j] = cs * x + sn * y;
                        load_out[i * m + k] = -sn * x + cs * y;
                    }
                }
            }
        }
        if (max_ang < 1e-9) break;
    }
    for (int i = 0; i < p; ++i)
        for (int k = 0; k < m; ++k) load_out[i * m + k] *= rn[i];

    double sum_h2 = 0.0;
    for (int i = 0; i < p; ++i) sum_h2 += h2[i];
    free(red); free(ev); free(vecs);
    return sum_h2;
}

/* ---------- ML EFA via Box-Constrained L-BFGS (matches Rust ml_objective_and_grad) ---------- */
static double ml_obj_grad(const double *r, int p, int m, const double *psi, double *grad) {
    double s_star[64 * 64], ev[64], vecs[64 * 64], isq[64];
    for (int i = 0; i < p; ++i) isq[i] = 1.0 / sqrt(psi[i]);
    for (int i = 0; i < p; ++i) {
        s_star[i * p + i] = r[i * p + i] * isq[i] * isq[i];
        for (int j = i + 1; j < p; ++j) {
            double v = r[i * p + j] * isq[i] * isq[j];
            s_star[i * p + j] = v; s_star[j * p + i] = v;
        }
    }
    sym_eigen_full(s_star, p, ev, vecs);
    double obj = 0.0;
    for (int i = 0; i < p; ++i) grad[i] = 0.0;
    for (int k = 0; k < p; ++k) {
        double th = ev[k] > 1e-15 ? ev[k] : 1e-15;
        if (k >= m || th <= 1.0) {
            obj += th - log(th) - 1.0;
            double coeff = 1.0 - th;
            for (int i = 0; i < p; ++i) {
                double w = vecs[i * p + k];
                grad[i] += coeff * w * w;
            }
        }
    }
    for (int i = 0; i < p; ++i) grad[i] /= psi[i];
    return obj;
}

static double run_ml_efa_chi2(const double *r, const double *rinv, int p, int m, int n_obs) {
    double x[64], g[64], xn[64], gn[64], d[64], q[64], gf[64];
    double s_h[10][64], y_h[10][64], rho_h[10];
    int hlen = 0;
    for (int i = 0; i < p; ++i) {
        double smc = 1.0 - 1.0 / rinv[i * p + i];
        double u = 1.0 - smc;
        if (u < 0.005) u = 0.005;
        if (u > 0.995) u = 0.995;
        x[i] = u;
    }
    double f = ml_obj_grad(r, p, m, x, g);
    for (int it = 0; it < 200; ++it) {
        double pg = 0.0;
        for (int i = 0; i < p; ++i) {
            int alo = (x[i] <= 0.005 + 1e-12 && g[i] > 0.0);
            int ahi = (x[i] >= 1.0 - 1e-12 && g[i] < 0.0);
            gf[i] = (!alo && !ahi) ? g[i] : 0.0;
            if (fabs(gf[i]) > pg) pg = fabs(gf[i]);
        }
        if (pg < 1e-7) break;
        memcpy(q, gf, (size_t)p * sizeof(double));
        double al[10];
        for (int k = hlen - 1; k >= 0; --k) {
            double dot = 0.0; for (int i = 0; i < p; ++i) dot += s_h[k][i] * q[i];
            al[k] = rho_h[k] * dot;
            for (int i = 0; i < p; ++i) q[i] -= al[k] * y_h[k][i];
        }
        double gam = 1.0;
        if (hlen > 0) {
            double sy = 0.0, yy = 0.0;
            for (int i = 0; i < p; ++i) { sy += s_h[hlen-1][i]*y_h[hlen-1][i]; yy += y_h[hlen-1][i]*y_h[hlen-1][i]; }
            if (yy > 1e-24) { gam = sy / yy; if (gam < 1e-6) gam = 1e-6; if (gam > 1e6) gam = 1e6; }
        }
        for (int i = 0; i < p; ++i) d[i] = -gam * q[i];
        for (int k = 0; k < hlen; ++k) {
            double dot = 0.0; for (int i = 0; i < p; ++i) dot += y_h[k][i] * d[i];
            double be = rho_h[k] * dot;
            for (int i = 0; i < p; ++i) d[i] += s_h[k][i] * (al[k] - be);
        }
        double dg = 0.0;
        for (int i = 0; i < p; ++i) {
            if ((x[i] <= 0.005 + 1e-12 && g[i] > 0.0) || (x[i] >= 1.0 - 1e-12 && g[i] < 0.0)) d[i] = 0.0;
            dg += d[i] * g[i];
        }
        if (dg >= -1e-16) { for (int i = 0; i < p; ++i) d[i] = -gf[i]; hlen = 0; }
        double step = 1.0, fn = f; int acc = 0;
        for (int ls = 0; ls < 25; ++ls) {
            double gdx = 0.0;
            for (int i = 0; i < p; ++i) {
                double xi = x[i] + step * d[i];
                if (xi < 0.005) xi = 0.005;
                if (xi > 1.0) xi = 1.0;
                xn[i] = xi; gdx += g[i] * (xi - x[i]);
            }
            if (gdx >= 0.0) { step *= 0.5; continue; }
            fn = ml_obj_grad(r, p, m, xn, gn);
            if (fn <= f + 1e-4 * gdx) { acc = 1; break; }
            step *= 0.5;
        }
        if (!acc) break;
        double sy = 0.0, mdx = 0.0;
        double sv[64], yv[64];
        for (int i = 0; i < p; ++i) {
            sv[i] = xn[i] - x[i]; yv[i] = gn[i] - g[i];
            sy += sv[i] * yv[i]; if (fabs(sv[i]) > mdx) mdx = fabs(sv[i]);
        }
        double df = fabs(f - fn);
        memcpy(x, xn, (size_t)p * sizeof(double));
        memcpy(g, gn, (size_t)p * sizeof(double));
        f = fn;
        if (sy > 1e-14) {
            if (hlen == 10) {
                for (int k = 1; k < 10; ++k) { memcpy(s_h[k-1], s_h[k], (size_t)p*sizeof(double)); memcpy(y_h[k-1], y_h[k], (size_t)p*sizeof(double)); rho_h[k-1] = rho_h[k]; }
                hlen = 9;
            }
            memcpy(s_h[hlen], sv, (size_t)p * sizeof(double));
            memcpy(y_h[hlen], yv, (size_t)p * sizeof(double));
            rho_h[hlen] = 1.0 / sy; hlen++;
        }
        if (df < 1e-13 * (1.0 + fabs(f)) && mdx < 1e-7) break;
    }
    double scale = ((double)n_obs - 1.0) - (2.0 * (double)p + 5.0) / 6.0 - (2.0 * (double)m) / 3.0;
    return scale * f;
}

static void guttman_from_cov_corr(const double *cov, const double *rinv, int k, double out[6]) {
    double v_d = 0.0, v_t = 0.0, c2 = 0.0, max_rc2 = 0.0;
    for (int i = 0; i < k; ++i) {
        v_d += cov[i * k + i];
        double rc2 = 0.0;
        for (int j = 0; j < k; ++j) {
            double s = cov[i * k + j]; v_t += s;
            if (i != j) { c2 += s * s; rc2 += s * s; }
        }
        if (rc2 > max_rc2) max_rc2 = rc2;
    }
    double kf = (double)k;
    out[0] = 1.0 - v_d / v_t;
    out[1] = out[0] + sqrt((kf / (kf - 1.0)) * c2) / v_t;
    out[2] = (kf / (kf - 1.0)) * out[0];
    out[4] = out[0] + 2.0 * sqrt(max_rc2) / v_t;
    double sum_e2 = 0.0;
    for (int i = 0; i < k; ++i) sum_e2 += cov[i * k + i] / rinv[i * k + i];
    out[5] = 1.0 - sum_e2 / v_t;
    int n_masks = 1 << (k - 1);
    double signs[24];
    for (int i = 0; i < k; ++i) signs[i] = -1.0;
    signs[0] = 1.0;
    double cross = 0.0; for (int j = 1; j < k; ++j) cross += cov[j];
    double best_cross = cross; int prev_gray = 0;
    for (int step = 1; step < n_masks; ++step) {
        int gray = step ^ (step >> 1);
        int item = __builtin_ctz((unsigned)(gray ^ prev_gray)) + 1;
        double ns = -signs[item]; signs[item] = ns;
        const double *row = cov + item * k;
        double dot = 0.0; for (int j = 0; j < k; ++j) dot += row[j] * signs[j];
        cross += row[item] - ns * dot;
        if (gray != n_masks - 1 && cross > best_cross) best_cross = cross;
        prev_gray = gray;
    }
    out[3] = (4.0 * best_cross) / v_t;
}

static void icc_21_3k(const double *data, int n, int k, double *icc2_1, double *icc3_k) {
    double nf = (double)n, kf = (double)k, gm = 0.0;
    double col_s[64] = {0};
    for (int i = 0; i < n; ++i) {
        const double *row = data + (size_t)i * (size_t)k;
        for (int j = 0; j < k; ++j) { double x = row[j]; gm += x; col_s[j] += x; }
    }
    gm /= (nf * kf);
    double ssr = 0.0, ssc = 0.0, sst = 0.0;
    for (int j = 0; j < k; ++j) { double d = col_s[j] / nf - gm; ssc += nf * d * d; }
    for (int i = 0; i < n; ++i) {
        const double *row = data + (size_t)i * (size_t)k;
        double rs = 0.0;
        for (int j = 0; j < k; ++j) { double d = row[j] - gm; rs += d; sst += d * d; }
        double rm = rs / kf; ssr += kf * rm * rm;
    }
    double sse = sst - ssr - ssc;
    double msr = ssr / (nf - 1.0), msc = ssc / (kf - 1.0), mse = sse / ((nf - 1.0) * (kf - 1.0));
    *icc2_1 = (msr - mse) / (msr + (kf - 1.0) * mse + (kf / nf) * (msc - mse));
    *icc3_k = (msr - mse) / msr;
}

/* ---------- Workloads ---------- */
static double bench_harman74(const double *r_h) {
    const int p = 24;
    double rinv[24 * 24], bart = 0.0, ev[24], vecs[24 * 24];
    double kmo = compute_kmo_and_bartlett(r_h, p, 145, &bart, rinv);
    sym_eigen_full(r_h, p, ev, vecs);
    double c_part[24 * 24]; memcpy(c_part, r_h, sizeof(c_part));
    double denom = (double)(p * (p - 1)), map6 = 0.0;
    { double s2 = 0.0; for (int i = 0; i < p; ++i) for (int j = i + 1; j < p; ++j) s2 += 2.0 * r_h[i*p+j]*r_h[i*p+j]; map6 += s2 / denom; }
    for (int st = 0; st < 5; ++st) {
        double sc = ev[st] > 0.0 ? sqrt(ev[st]) : 0.0;
        for (int i = 0; i < p; ++i) {
            double ai = vecs[i * p + st] * sc;
            for (int j = 0; j <= i; ++j) {
                double d = ai * vecs[j * p + st] * sc;
                c_part[i*p+j] -= d; if (i != j) c_part[j*p+i] -= d;
            }
        }
        double isd[24]; for (int i = 0; i < p; ++i) isd[i] = 1.0 / sqrt(c_part[i*p+i]);
        double s2 = 0.0;
        for (int i = 0; i < p; ++i) for (int j = i + 1; j < p; ++j) {
            double pr = c_part[i*p+j] * isd[i] * isd[j]; s2 += 2.0 * pr * pr;
        }
        map6 += s2 / denom;
    }
    double load[24 * 4];
    double paf_h2 = run_paf_and_varimax(r_h, rinv, p, 4, load);
    double ml_chi2 = run_ml_efa_chi2(r_h, rinv, p, 4, 145);
    return kmo + bart * 1e-4 + map6 + paf_h2 + ml_chi2 * 1e-3;
}

static double bench_sipp_suite(const double *data, int n, int is_200k) {
    const int p = 14;
    double cov[14 * 14], corr[14 * 14], rinv[14 * 14], load[14 * 3], bart = 0.0;
    cov_and_corr(data, n, p, cov, corr);
    double kmo = compute_kmo_and_bartlett(corr, p, n, &bart, rinv);
    double paf_h2 = run_paf_and_varimax(corr, rinv, p, 3, load);
    double g[6]; guttman_from_cov_corr(cov, rinv, p, g);
    double a_raw = g[2];
    double sum_off_r = 0.0;
    for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) if (i != j) sum_off_r += corr[i*p+j];
    double avg_r = sum_off_r / (double)(p * (p - 1));
    double a_std = ((double)p * avg_r) / (1.0 + ((double)p - 1.0) * avg_r);
    double df1 = (double)((n - 1) * (p - 1)), df2 = (double)(n - 1);
    double ci_lo = 1.0 - (1.0 - a_raw) * f_inv(0.975, df1, df2);
    double ci_hi = 1.0 - (1.0 - a_raw) * f_inv(0.025, df1, df2);
    double icc21 = 0.0, icc3k = 0.0;
    icc_21_3k(data, n, p, &icc21, &icc3k);
    if (is_200k) {
        return kmo + bart * 1e-6 + paf_h2 + a_raw + a_std + g[3] + g[5] + icc21 + icc3k;
    }
    return kmo + bart * 1e-5 + paf_h2 + a_raw + a_std + ci_lo + ci_hi + g[0] + g[1] + g[3] + g[4] + g[5] + icc21 + icc3k;
}

static double bench_nlsw88(const double *raw, int raw_n) {
    const int p = 6;
    double *clean = (double *)malloc((size_t)raw_n * (size_t)p * sizeof(double));
    int n = 0;
    for (int i = 0; i < raw_n; ++i) {
        int ok = 1;
        for (int j = 0; j < p; ++j) if (!isfinite(raw[i * p + j])) { ok = 0; break; }
        if (ok) {
            memcpy(clean + n * p, raw + i * p, (size_t)p * sizeof(double));
            n++;
        }
    }
    double cov[36], corr[36], rinv[36], load[12], bart = 0.0;
    cov_and_corr(clean, n, p, cov, corr);
    double kmo = compute_kmo_and_bartlett(corr, p, n, &bart, rinv);
    double paf_h2 = run_paf_and_varimax(corr, rinv, p, 2, load);
    double v_d = 0.0, v_t = 0.0, sum_off_r = 0.0;
    for (int i = 0; i < p; ++i) {
        v_d += cov[i*p+i];
        for (int j = 0; j < p; ++j) { v_t += cov[i*p+j]; if (i != j) sum_off_r += corr[i*p+j]; }
    }
    double a_raw = ((double)p / ((double)p - 1.0)) * (1.0 - v_d / v_t);
    double avg_r = sum_off_r / (double)(p * (p - 1));
    double a_std = ((double)p * avg_r) / (1.0 + ((double)p - 1.0) * avg_r);
    double df1 = (double)((n - 1) * (p - 1)), df2 = (double)(n - 1);
    double ci_lo = 1.0 - (1.0 - a_raw) * f_inv(0.975, df1, df2);
    double ci_hi = 1.0 - (1.0 - a_raw) * f_inv(0.025, df1, df2);
    free(clean);
    return kmo + bart * 1e-4 + paf_h2 + a_raw + a_std + ci_lo + ci_hi;
}

static double bench_polychoric_k(const double *data, int n, int p, int k_cats, double min_cat) {
    uint8_t *codes = (uint8_t *)malloc((size_t)p * (size_t)n);
    double *zt = (double *)malloc((size_t)p * (size_t)n * sizeof(double));
    double *taus = (double *)malloc((size_t)p * (size_t)(k_cats - 1) * sizeof(double));
    double *phis = (double *)malloc((size_t)p * (size_t)(k_cats + 1) * sizeof(double));
    for (int j = 0; j < p; ++j) {
        int cnt[16] = {0}; double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double v = data[i * p + j]; sum += v;
            int idx = (int)(v - min_cat);
            codes[j * n + i] = (uint8_t)idx; cnt[idx]++;
        }
        double mean = sum / (double)n, ss = 0.0;
        for (int i = 0; i < n; ++i) { double d = data[i*p+j] - mean; zt[j*n+i] = d; ss += d * d; }
        double inv_sd = 1.0 / sqrt(ss / (double)(n - 1));
        for (int i = 0; i < n; ++i) zt[j*n+i] *= inv_sd;
        int cum = 0;
        phis[j*(k_cats+1) + 0] = 0.0; phis[j*(k_cats+1) + k_cats] = 1.0;
        for (int r = 0; r < k_cats - 1; ++r) {
            cum += cnt[r];
            double t = norm_inv((double)cum / (double)n);
            taus[j*(k_cats-1) + r] = t;
            phis[j*(k_cats+1) + r + 1] = norm_cdf(t);
        }
    }
    int stride = k_cats + 1;
    double sum_off = 0.0, inv_nm1 = 1.0 / (double)(n - 1);
    double f_grid[64], g_grid[64], counts[64];
    memset(f_grid, 0, sizeof(f_grid)); memset(g_grid, 0, sizeof(g_grid));
    for (int j = 0; j < p; ++j) {
        const uint8_t *cj = codes + j * n; const double *zj = zt + j * n;
        const double *tr = taus + j * (k_cats - 1); const double *pr = phis + j * stride;
        for (int k = j + 1; k < p; ++k) {
            const uint8_t *ck = codes + k * n; const double *zk = zt + k * n;
            const double *tc = taus + k * (k_cats - 1); const double *pc = phis + k * stride;
            double dot = 0.0; for (int i = 0; i < n; ++i) dot += zj[i] * zk[i];
            double rho = dot * inv_nm1; if (rho > 0.95) rho = 0.95; if (rho < -0.95) rho = -0.95;
            memset(counts, 0, (size_t)(k_cats * k_cats) * sizeof(double));
            for (int i = 0; i < n; ++i) counts[cj[i] * k_cats + ck[i]] += 1.0;
            for (int c = 0; c <= k_cats; ++c) { f_grid[c] = 0.0; f_grid[k_cats * stride + c] = pc[c]; }
            for (int r = 0; r <= k_cats; ++r) { f_grid[r * stride] = 0.0; f_grid[r * stride + k_cats] = pr[r]; }
            for (int iter = 0; iter <= 40; ++iter) {
                for (int r = 1; r < k_cats; ++r)
                    for (int c = 1; c < k_cats; ++c) {
                        f_grid[r * stride + c] = bvn_cdf(tr[r-1], tc[c-1], rho);
                        g_grid[r * stride + c] = bvn_pdf(tr[r-1], tc[c-1], rho);
                    }
                double ll = 0.0, grad = 0.0, fisher = 0.0;
                for (int r = 0; r < k_cats; ++r)
                    for (int c = 0; c < k_cats; ++c) {
                        double prc = f_grid[(r+1)*stride+c+1] - f_grid[r*stride+c+1] - f_grid[(r+1)*stride+c] + f_grid[r*stride+c];
                        if (prc < 1e-15) prc = 1e-15;
                        double dprc = g_grid[(r+1)*stride+c+1] - g_grid[r*stride+c+1] - g_grid[(r+1)*stride+c] + g_grid[r*stride+c];
                        double nrc = counts[r * k_cats + c];
                        if (nrc > 0.0) { ll += nrc * log(prc); grad += nrc * (dprc / prc); }
                        fisher += (dprc * dprc) / prc;
                    }
                fisher *= (double)n;
                if (iter == 40 || fabs(grad) < 1e-12 * (double)n) break;
                if ((rho >= 0.9999 && grad > 0.0) || (rho <= -0.9999 && grad < 0.0)) break;
                double step = fisher > 1e-12 ? grad / fisher : (grad > 0 ? 0.05 : -0.05);
                if (step > 0.35) step = 0.35; if (step < -0.35) step = -0.35;
                int acc = 0; double new_rho = rho;
                for (int ls = 0; ls < 16; ++ls) {
                    new_rho = rho + step; if (new_rho > 0.9999) new_rho = 0.9999; if (new_rho < -0.9999) new_rho = -0.9999;
                    if (fabs(new_rho - rho) < 1e-14) break;
                    for (int r = 1; r < k_cats; ++r)
                        for (int c = 1; c < k_cats; ++c) f_grid[r * stride + c] = bvn_cdf(tr[r-1], tc[c-1], new_rho);
                    double ll2 = 0.0;
                    for (int r = 0; r < k_cats; ++r)
                        for (int c = 0; c < k_cats; ++c) {
                            double nrc = counts[r * k_cats + c];
                            if (nrc > 0.0) {
                                double prc = f_grid[(r+1)*stride+c+1] - f_grid[r*stride+c+1] - f_grid[(r+1)*stride+c] + f_grid[r*stride+c];
                                if (prc < 1e-15) prc = 1e-15;
                                ll2 += nrc * log(prc);
                            }
                        }
                    if (ll2 >= ll - 1e-13) { acc = 1; break; }
                    step *= 0.5;
                }
                if (!acc) break;
                double delta = fabs(new_rho - rho); rho = new_rho;
                if (delta < 1e-11) break;
            }
            sum_off += rho;
        }
    }
    free(codes); free(zt); free(taus); free(phis);
    return sum_off;
}

static double bench_parallel_det(const double *r_obs, int n_obs, int p, int n_iter, uint64_t seed) {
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
    for (int it = 0; it < n_iter; ++it) {
        Rng rng;
        rng_init(&rng, seed + (uint64_t)it * 0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < p; ++i) {
            double *row = l_mat + i * p; double norm2 = 0.0;
            for (int j = 0; j < i; ++j) { double z = rng_norm(&rng); row[j] = z; norm2 += z * z; }
            double diag = rng_chi(&rng, (double)(n_obs - 1 - i));
            row[i] = diag; norm2 += diag * diag;
            double inv_n = 1.0 / sqrt(norm2);
            for (int j = 0; j <= i; ++j) row[j] *= inv_n;
        }
        for (int i = 0; i < p; ++i) {
            sim_r[i * p + i] = 1.0;
            const double *ri = l_mat + i * p;
            for (int j = 0; j < i; ++j) {
                const double *rj = l_mat + j * p; double dot = 0.0;
                for (int k = 0; k <= j; ++k) dot += ri[k] * rj[k];
                sim_r[i * p + j] = dot; sim_r[j * p + i] = dot;
            }
        }
        sym_eigenvalues_only(sim_r, p, a_buf, d_buf, e_buf, sim_ev);
        for (int k = 0; k < p; ++k) { sum_ev[k] += sim_ev[k]; draws[k * n_iter + it] = sim_ev[k]; }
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

typedef struct { double median_ms, min_ms, max_ms, checksum; double runs[9]; } BenchOut;
static void finish_bench(BenchOut *b) {
    double tmp[9]; memcpy(tmp, b->runs, sizeof(tmp));
    qsort(tmp, 9, sizeof(double), cmp_double);
    b->median_ms = tmp[4]; b->min_ms = tmp[0]; b->max_ms = tmp[8];
}
static void print_bench(const char *name, const BenchOut *b, int trailing_comma) {
    printf("  \"%s\": { \"median_ms\": %.4f, \"min_ms\": %.4f, \"max_ms\": %.4f, \"checksum\": %.12f, \"runs_ms\": [",
           name, b->median_ms, b->min_ms, b->max_ms, b->checksum);
    for (int i = 0; i < 9; ++i) printf("%.4f%s", b->runs[i], i < 8 ? ", " : "");
    printf("] }%s\n", trailing_comma ? "," : "");
}

int main(void) {
    int c24[24]; for (int i = 0; i < 24; ++i) c24[i] = i;
    int h_nr = 0; double *r_harman = load_csv_cols("data/harman74_cor.csv", c24, 24, &h_nr);

    int c14[14]; for (int i = 0; i < 14; ++i) c14[i] = i;
    int sipp_n = 0; double *sipp = load_csv_cols("data/sipp1991_401k.csv", c14, 14, &sipp_n);
    int cbin[7] = {7, 8, 9, 10, 11, 12, 13};
    int sipp_bn = 0; double *sipp_bin = load_csv_cols("data/sipp1991_401k.csv", cbin, 7, &sipp_bn);

    // nlsw88 columns: idcode(0),age(1),race(2),married(3),never_married(4),grade(5),collgrad(6),south(7),smsa(8),c_city(9),industry(10),occupation(11),union(12),wage(13),hours(14),ttl_exp(15),tenure(16)
    int cnlsw[6] = {1, 5, 13, 14, 15, 16};
    int nlsw_n = 0; double *nlsw_raw = load_csv_cols("data/nlsw88.csv", cnlsw, 6, &nlsw_n);

    double *sipp_200k = expand_empirical(sipp, sipp_n, 14, 200000);
    double *likert_50 = generate_likert_dataset(2000, 50, 5, 202601ULL);
    double *cont_60 = generate_continuous_dataset(1000, 60, 5, 202602ULL);
    double *cov_60 = (double *)malloc(60 * 60 * sizeof(double));
    double *r_60 = (double *)malloc(60 * 60 * sizeof(double));
    cov_and_corr(cont_60, 1000, 60, cov_60, r_60);

    volatile double sink = 0.0;
    BenchOut b1, b2, b3, b4, b5a, b5b, b6;

#define RUN_BENCH(B, EXPR) do { \
    for (int w = 0; w < 2; ++w) sink = (EXPR); \
    for (int r = 0; r < 9; ++r) { double t0 = now_ms(); B.checksum = (EXPR); B.runs[r] = now_ms() - t0; sink = B.checksum; } \
    finish_bench(&B); \
} while (0)

    RUN_BENCH(b1, bench_harman74(r_harman));
    RUN_BENCH(b2, bench_sipp_suite(sipp, sipp_n, 0));
    RUN_BENCH(b3, bench_nlsw88(nlsw_raw, nlsw_n));
    RUN_BENCH(b4, bench_sipp_suite(sipp_200k, 200000, 1));
    RUN_BENCH(b5a, bench_polychoric_k(sipp_bin, sipp_bn, 7, 2, 0.0));
    RUN_BENCH(b5b, bench_polychoric_k(likert_50, 2000, 50, 5, 1.0));
    RUN_BENCH(b6, bench_parallel_det(r_60, 1000, 60, 2000, 42ULL));

    (void)sink;
    printf("{\n");
    print_bench("harman74_efa_24x24", &b1, 1);
    print_bench("sipp1991_efa_reliability_9915x14", &b2, 1);
    print_bench("nlsw88_missing_efa_alpha_2246x6", &b3, 1);
    print_bench("sipp1991_scale_200kx14", &b4, 1);
    print_bench("sipp1991_tetrachoric_9915x7", &b5a, 1);
    print_bench("polychoric_50x2000", &b5b, 1);
    print_bench("parallel_60x1000_2000iter", &b6, 0);
    printf("}\n");

    free(r_harman); free(sipp); free(sipp_bin); free(nlsw_raw);
    free(sipp_200k); free(likert_50); free(cont_60); free(cov_60); free(r_60);
    return 0;
}

//! Dedicated in-process benchmark binary for `psychscale-rs` (SOTA v2).
//! Loads real empirical datasets from `data/` and times pure Rust kernels over 9 runs
//! after 2 warmup runs (zero CLI spawn overhead), emitting structured JSON with medians,
//! min/max, exact parity scalars, and checksums matching `benchmarks/reference.c`,
//! `benchmarks/bench_r.R`, `benchmarks/bench_stata.do`, and `benchmarks/check.py`.

use psychscale_core::*;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

struct SplitMix {
    state: u64,
}

impl SplitMix {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline(always)]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline(always)]
    fn next_norm_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

fn generate_likert_dataset(n: usize, p: usize, n_factors: usize, seed: u64) -> Matrix {
    let mut sm = SplitMix::new(seed);
    let mut data = vec![0.0; n * p];
    let mut f = vec![0.0; n_factors];
    let cuts = [-1.15, -0.35, 0.35, 1.15];

    for i in 0..n {
        let (g, _) = sm.next_norm_pair();
        let mut k = 0;
        while k < n_factors {
            let (z0, z1) = sm.next_norm_pair();
            f[k] = 0.5 * g + 0.8660254037844386 * z0;
            if k + 1 < n_factors {
                f[k + 1] = 0.5 * g + 0.8660254037844386 * z1;
            }
            k += 2;
        }
        let mut j = 0;
        while j < p {
            let (e0, e1) = sm.next_norm_pair();
            let f0 = f[j % n_factors];
            let x0 = 0.72 * f0 + 0.6939740629158989 * e0;
            let mut c0 = 1.0;
            for &c in &cuts {
                if x0 > c {
                    c0 += 1.0;
                }
            }
            data[i * p + j] = c0;
            if j + 1 < p {
                let f1 = f[(j + 1) % n_factors];
                let x1 = 0.72 * f1 + 0.6939740629158989 * e1;
                let mut c1 = 1.0;
                for &c in &cuts {
                    if x1 > c {
                        c1 += 1.0;
                    }
                }
                data[i * p + j + 1] = c1;
            }
            j += 2;
        }
    }
    Matrix::from_row_major(n, p, data).unwrap()
}

fn generate_continuous_dataset(n: usize, p: usize, n_factors: usize, seed: u64) -> Matrix {
    let mut sm = SplitMix::new(seed);
    let mut data = vec![0.0; n * p];
    let mut f = vec![0.0; n_factors];
    for i in 0..n {
        let (g, _) = sm.next_norm_pair();
        let mut k = 0;
        while k < n_factors {
            let (z0, z1) = sm.next_norm_pair();
            f[k] = 0.55 * g + 0.8351646544245032 * z0;
            if k + 1 < n_factors {
                f[k + 1] = 0.55 * g + 0.8351646544245032 * z1;
            }
            k += 2;
        }
        let mut j = 0;
        while j < p {
            let (e0, e1) = sm.next_norm_pair();
            let loading = 0.68 + 0.02 * ((j % 5) as f64);
            let uniq = (1.0 - loading * loading).sqrt();
            data[i * p + j] = loading * f[j % n_factors] + uniq * e0;
            if j + 1 < p {
                let loading1 = 0.68 + 0.02 * (((j + 1) % 5) as f64);
                let uniq1 = (1.0 - loading1 * loading1).sqrt();
                data[i * p + j + 1] = loading1 * f[(j + 1) % n_factors] + uniq1 * e1;
            }
            j += 2;
        }
    }
    Matrix::from_row_major(n, p, data).unwrap()
}

/// Deterministic survey-block expansion of a real empirical matrix to `target_n` rows
/// (`row[i] = base[i % base.nrows]`), preserving exact empirical marginals and covariance.
fn expand_empirical(base: &Matrix, target_n: usize) -> Matrix {
    let p = base.ncols;
    let mut out = vec![0.0; target_n * p];
    for i in 0..target_n {
        let src = base.row(i % base.nrows);
        out[i * p..(i + 1) * p].copy_from_slice(src);
    }
    Matrix::from_row_major(target_n, p, out).unwrap()
}

struct BenchTiming {
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    runs_ms: Vec<f64>,
    checksum: f64,
}

fn time_kernel<F: FnMut() -> f64>(warmup: usize, runs: usize, mut f: F) -> BenchTiming {
    let mut last_cs = 0.0;
    for _ in 0..warmup {
        last_cs = black_box(f());
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        last_cs = black_box(f());
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        times.push(dt);
    }
    let mut sorted = times.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median_ms = sorted[sorted.len() / 2];
    BenchTiming {
        median_ms,
        min_ms: sorted[0],
        max_ms: *sorted.last().unwrap(),
        runs_ms: times,
        checksum: last_cs,
    }
}

fn data_dir() -> PathBuf {
    let mut p = std::env::current_dir().unwrap();
    if p.join("data").is_dir() {
        return p.join("data");
    }
    p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data");
    p
}

fn main() {
    let ddir = data_dir();

    // Load real empirical datasets from data/
    let harman_dt = DataTable::from_csv_file(ddir.join("harman74_cor.csv"), None).unwrap();
    let (r_harman, _) = harman_dt.to_matrix_listwise().unwrap();

    let sipp_dt = DataTable::from_csv_file(ddir.join("sipp1991_401k.csv"), None).unwrap();
    let (sipp_mat, _) = sipp_dt.to_matrix_listwise().unwrap();

    let sipp_bin_dt = DataTable::from_csv_file(
        ddir.join("sipp1991_401k.csv"),
        Some(&["db", "marr", "twoearn", "e401", "p401", "pira", "hown"]),
    )
    .unwrap();
    let (sipp_bin_mat, _) = sipp_bin_dt.to_matrix_listwise().unwrap();

    let nlsw_dt = DataTable::from_csv_file(
        ddir.join("nlsw88.csv"),
        Some(&["age", "grade", "wage", "hours", "ttl_exp", "tenure"]),
    )
    .unwrap();
    let nlsw_raw = nlsw_dt.to_matrix_raw().unwrap();

    // Large-scale real-data stress workload: 200,000 rows x 14 SIPP 1991 columns (2.8M cells)
    let sipp_200k = expand_empirical(&sipp_mat, 200_000);

    // W1: Real Harman74 (24x24, N=145) — KMO + Bartlett + Velicer MAP + PAF(4) + ML(4) + Varimax
    let mut harman_kmo = 0.0;
    let mut harman_bart = 0.0;
    let mut harman_ml_chi2 = 0.0;
    let mut harman_ml_sum_u = 0.0;
    let mut harman_paf_sum_h2 = 0.0;
    let w1 = time_kernel(2, 9, || {
        let k = kmo(&r_harman).unwrap();
        let b = bartlett_sphericity(&r_harman, 145).unwrap();
        let map = velicer_map(&r_harman).unwrap();
        let paf = efa_from_corr(
            &r_harman,
            EfaOptions {
                n_factors: 4,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::Varimax,
                n_obs: Some(145),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        let ml = efa_from_corr(
            &r_harman,
            EfaOptions {
                n_factors: 4,
                extraction: ExtractionMethod::Ml,
                rotation: RotationMethod::Varimax,
                n_obs: Some(145),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        harman_kmo = k.overall;
        harman_bart = b.chi_square;
        harman_ml_chi2 = ml.fit.chi_square.unwrap();
        harman_ml_sum_u = ml.uniquenesses.iter().sum();
        harman_paf_sum_h2 = paf.communalities.iter().sum();
        k.overall
            + b.chi_square * 1e-4
            + map.map_squared.iter().take(6).sum::<f64>()
            + harman_paf_sum_h2
            + harman_ml_chi2 * 1e-3
    });

    // W2: Real SIPP 1991 (9,915 x 14) — Pearson + KMO + Bartlett + PAF(3, Varimax) + Alpha + Feldt CI + exact Guttman lambda_1..6 + ICC
    let mut sipp_kmo = 0.0;
    let mut sipp_bart = 0.0;
    let mut sipp_alpha_raw = 0.0;
    let mut sipp_alpha_std = 0.0;
    let mut sipp_l4 = 0.0;
    let mut sipp_icc2_1 = 0.0;
    let w2 = time_kernel(2, 9, || {
        let (means, cov) = means_and_covariance(&sipp_mat).unwrap();
        let r = corr_from_covariance(&cov).unwrap();
        let k = kmo(&r).unwrap();
        let b = bartlett_sphericity(&r, sipp_mat.nrows).unwrap();
        let paf = efa_from_corr(
            &r,
            EfaOptions {
                n_factors: 3,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::Varimax,
                n_obs: Some(sipp_mat.nrows),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        let a = cronbach_alpha_from_cov(&cov, &means, sipp_mat.nrows, 0.95).unwrap();
        let g = guttman_lambdas_from_cov(&cov).unwrap();
        let icc = icc_all(&sipp_mat, 0.95).unwrap();
        sipp_kmo = k.overall;
        sipp_bart = b.chi_square;
        sipp_alpha_raw = a.raw_alpha;
        sipp_alpha_std = a.standardized_alpha;
        sipp_l4 = g.lambda_4;
        sipp_icc2_1 = icc.icc2_1.value;
        k.overall
            + b.chi_square * 1e-5
            + paf.communalities.iter().sum::<f64>()
            + a.raw_alpha
            + a.standardized_alpha
            + a.feldt_ci_lower
            + a.feldt_ci_upper
            + g.lambda_1
            + g.lambda_2
            + g.lambda_4
            + g.lambda_5
            + g.lambda_6
            + icc.icc2_1.value
            + icc.icc3_k.value
    });

    // W3: Real NLSW 1988 (2,246 -> 2,225 listwise, 6 items) — Missing filter + Pearson + KMO + Bartlett + PAF(2, Varimax) + Alpha
    let mut nlsw_kmo = 0.0;
    let mut nlsw_bart = 0.0;
    let mut nlsw_alpha_raw = 0.0;
    let mut nlsw_alpha_std = 0.0;
    let mut nlsw_n_clean = 0usize;
    let w3 = time_kernel(2, 9, || {
        let (clean, _) = filter_listwise(&nlsw_raw).unwrap();
        nlsw_n_clean = clean.nrows;
        let (means, cov) = means_and_covariance(&clean).unwrap();
        let r = corr_from_covariance(&cov).unwrap();
        let k = kmo(&r).unwrap();
        let b = bartlett_sphericity(&r, clean.nrows).unwrap();
        let paf = efa_from_corr(
            &r,
            EfaOptions {
                n_factors: 2,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::Varimax,
                n_obs: Some(clean.nrows),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        let a = cronbach_alpha_from_cov(&cov, &means, clean.nrows, 0.95).unwrap();
        nlsw_kmo = k.overall;
        nlsw_bart = b.chi_square;
        nlsw_alpha_raw = a.raw_alpha;
        nlsw_alpha_std = a.standardized_alpha;
        k.overall
            + b.chi_square * 1e-4
            + paf.communalities.iter().sum::<f64>()
            + a.raw_alpha
            + a.standardized_alpha
            + a.feldt_ci_lower
            + a.feldt_ci_upper
    });

    // W4: Large-Scale Empirical Stress Workload — Real SIPP 1991 expanded to N=200,000 x 14 (2.8M cells)
    let mut s200_kmo = 0.0;
    let mut s200_alpha_raw = 0.0;
    let mut s200_alpha_std = 0.0;
    let w4 = time_kernel(2, 9, || {
        let (means, cov) = means_and_covariance(&sipp_200k).unwrap();
        let r = corr_from_covariance(&cov).unwrap();
        let k = kmo(&r).unwrap();
        let b = bartlett_sphericity(&r, sipp_200k.nrows).unwrap();
        let paf = efa_from_corr(
            &r,
            EfaOptions {
                n_factors: 3,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::Varimax,
                n_obs: Some(sipp_200k.nrows),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        let a = cronbach_alpha_from_cov(&cov, &means, sipp_200k.nrows, 0.95).unwrap();
        let g = guttman_lambdas_from_cov(&cov).unwrap();
        let icc = icc_all(&sipp_200k, 0.95).unwrap();
        s200_kmo = k.overall;
        s200_alpha_raw = a.raw_alpha;
        s200_alpha_std = a.standardized_alpha;
        k.overall
            + b.chi_square * 1e-6
            + paf.communalities.iter().sum::<f64>()
            + a.raw_alpha
            + a.standardized_alpha
            + g.lambda_4
            + g.lambda_6
            + icc.icc2_1.value
            + icc.icc3_k.value
    });

    // W5a: Real SIPP 1991 Tetrachoric correlation matrix (N=9,915, 7 binary indicators, 21 pairs)
    let w5a = time_kernel(2, 9, || {
        let res = polychoric_correlation(&sipp_bin_mat, PolychoricOptions::default()).unwrap();
        let mut sum = 0.0;
        for i in 0..7 {
            for j in (i + 1)..7 {
                sum += res.correlation.get(i, j);
            }
        }
        sum
    });

    // W5b: Large-scale Olsson (1979) two-step Polychoric correlation matrix (N=2,000, p=50 5-pt Likert, 1,225 pairs)
    let likert_50 = generate_likert_dataset(2000, 50, 5, 202601);
    let w5b = time_kernel(2, 9, || {
        let res = polychoric_correlation(&likert_50, PolychoricOptions::default()).unwrap();
        let mut sum = 0.0;
        for i in 0..50 {
            for j in (i + 1)..50 {
                sum += res.correlation.get(i, j);
            }
        }
        sum
    });

    // W6: Horn's (1965) Parallel Analysis (N=1,000, p=60, 2,000 Bartlett-Wishart draws, PCA)
    let cont_60 = generate_continuous_dataset(1000, 60, 5, 202602);
    let r_60 = pearson_correlation(&cont_60).unwrap();
    let w6 = time_kernel(2, 9, || {
        let res = horn_parallel_from_corr(
            &r_60,
            1000,
            ParallelOptions {
                n_iter: 2000,
                percentile: 0.95,
                seed: 42,
                mode: ParallelMode::ParametricWishart,
                target: ParallelTarget::Pca,
            },
        )
        .unwrap();
        res.mean_random_eigenvalues.iter().sum::<f64>()
            + res.percentile_random_eigenvalues.iter().sum::<f64>()
            + res.observed_eigenvalues.iter().sum::<f64>()
    });

    let fmt_runs = |v: &[f64]| -> String {
        let s: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
        format!("[{}]", s.join(", "))
    };
    let fmt_entry = |t: &BenchTiming| -> String {
        format!(
            "{{ \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}, \"checksum\": {:.12}, \"runs_ms\": {} }}",
            t.median_ms, t.min_ms, t.max_ms, t.checksum, fmt_runs(&t.runs_ms)
        )
    };

    println!(
        "{{\n  \"threads\": {},\n  \"workloads\": {{\n    \"harman74_efa_24x24\": {},\n    \"sipp1991_efa_reliability_9915x14\": {},\n    \"nlsw88_missing_efa_alpha_2246x6\": {},\n    \"sipp1991_scale_200kx14\": {},\n    \"sipp1991_tetrachoric_9915x7\": {},\n    \"polychoric_50x2000\": {},\n    \"parallel_60x1000_2000iter\": {}\n  }},\n  \"parity_scalars\": {{\n    \"harman74_kmo\": {:.15},\n    \"harman74_bartlett_chi2\": {:.15},\n    \"harman74_ml_chi2\": {:.15},\n    \"harman74_ml_sum_uniq\": {:.15},\n    \"harman74_paf_sum_h2\": {:.15},\n    \"sipp1991_kmo\": {:.15},\n    \"sipp1991_bartlett_chi2\": {:.15},\n    \"sipp1991_alpha_raw\": {:.15},\n    \"sipp1991_alpha_std\": {:.15},\n    \"sipp1991_guttman_l4\": {:.15},\n    \"sipp1991_icc2_1\": {:.15},\n    \"nlsw88_n_clean\": {},\n    \"nlsw88_kmo\": {:.15},\n    \"nlsw88_bartlett_chi2\": {:.15},\n    \"nlsw88_alpha_raw\": {:.15},\n    \"nlsw88_alpha_std\": {:.15},\n    \"sipp200k_kmo\": {:.15},\n    \"sipp200k_alpha_raw\": {:.15},\n    \"sipp200k_alpha_std\": {:.15}\n  }}\n}}",
        num_threads(),
        fmt_entry(&w1),
        fmt_entry(&w2),
        fmt_entry(&w3),
        fmt_entry(&w4),
        fmt_entry(&w5a),
        fmt_entry(&w5b),
        fmt_entry(&w6),
        harman_kmo,
        harman_bart,
        harman_ml_chi2,
        harman_ml_sum_u,
        harman_paf_sum_h2,
        sipp_kmo,
        sipp_bart,
        sipp_alpha_raw,
        sipp_alpha_std,
        sipp_l4,
        sipp_icc2_1,
        nlsw_n_clean,
        nlsw_kmo,
        nlsw_bart,
        nlsw_alpha_raw,
        nlsw_alpha_std,
        s200_kmo,
        s200_alpha_raw,
        s200_alpha_std,
    );
}

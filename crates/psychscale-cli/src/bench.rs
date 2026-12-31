//! Dedicated in-process benchmark binary for `psychscale-rs`.
//! Times pure Rust kernels over 9 runs after 2 warmup runs (zero CLI spawn overhead)
//! and prints structured JSON with medians, min/max, and exact numerical checksums
//! matching `benchmarks/reference.c` and `benchmarks/check.py`.

use psychscale_core::stats::Rng;
use psychscale_core::*;
use std::hint::black_box;
use std::time::Instant;

/// Deterministic multi-factor Likert matrix generator (identical in Rust, C, and Python).
/// Uses SplitMix64 + Box-Muller for exact cross-language reproducibility.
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

fn main() {
    // Workload 1: Olsson (1979) two-step Polychoric correlation matrix (N=2000, p=50 5-pt Likert)
    let likert_50 = generate_likert_dataset(2000, 50, 5, 202601);
    let w1 = time_kernel(2, 9, || {
        let res = polychoric_correlation(&likert_50, PolychoricOptions::default()).unwrap();
        let mut sum = 0.0;
        for i in 0..50 {
            for j in (i + 1)..50 {
                sum += res.correlation.get(i, j);
            }
        }
        sum
    });

    // Workload 2: Horn's (1965) Parallel Analysis (N=1000, p=60, 2000 Bartlett-Wishart draws, PCA)
    let cont_60 = generate_continuous_dataset(1000, 60, 5, 202602);
    let r_60 = pearson_correlation(&cont_60).unwrap();
    let w2 = time_kernel(2, 9, || {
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

    // Workload 3: Full EFA Pipeline on N=2000 x p=80 (Pearson + KMO + Bartlett + Velicer MAP + PAF m=5 + Direct Oblimin)
    let cont_80 = generate_continuous_dataset(2000, 80, 5, 202603);
    let w3 = time_kernel(2, 9, || {
        let r = pearson_correlation(&cont_80).unwrap();
        let k = kmo(&r).unwrap();
        let b = bartlett_sphericity(&r, cont_80.nrows).unwrap();
        let map = velicer_map(&r).unwrap();
        let efa = efa_from_corr(
            &r,
            EfaOptions {
                n_factors: 5,
                extraction: ExtractionMethod::Paf,
                rotation: RotationMethod::DirectOblimin { gamma: 0.0 },
                n_obs: Some(cont_80.nrows),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        k.overall
            + b.chi_square * 1e-6
            + map.map_squared.iter().take(10).sum::<f64>()
            + efa.communalities.iter().sum::<f64>()
            + efa.ss_loadings.iter().sum::<f64>()
    });

    // Workload 4: Classical Reliability Suite (N=2000, k=20: Cronbach alpha + item-deleted + Feldt CI + exact Guttman lambda_1..6)
    let cont_20 = generate_continuous_dataset(2000, 20, 2, 202604);
    let w4 = time_kernel(2, 9, || {
        let a = cronbach_alpha(&cont_20, 0.95).unwrap();
        let g = guttman_lambdas(&cont_20).unwrap();
        let icc = icc_all(&cont_20, 0.95).unwrap();
        a.raw_alpha
            + a.feldt_ci_lower
            + a.feldt_ci_upper
            + g.lambda_1
            + g.lambda_2
            + g.lambda_3
            + g.lambda_4
            + g.lambda_5
            + g.lambda_6
            + icc.icc2_1.value
            + icc.icc3_k.value
    });

    // Also emit reference parity values for exact cross-verification in check.py
    let _ = Rng::from_seed(1);
    let fmt_runs = |v: &[f64]| -> String {
        let s: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
        format!("[{}]", s.join(", "))
    };
    println!(
        "{{\n  \"polychoric_50x2000\": {{ \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}, \"checksum\": {:.12}, \"runs_ms\": {} }},\n  \"parallel_60x1000_2000iter\": {{ \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}, \"checksum\": {:.12}, \"runs_ms\": {} }},\n  \"efa_pipeline_80x2000\": {{ \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}, \"checksum\": {:.12}, \"runs_ms\": {} }},\n  \"reliability_suite_20x2000\": {{ \"median_ms\": {:.4}, \"min_ms\": {:.4}, \"max_ms\": {:.4}, \"checksum\": {:.12}, \"runs_ms\": {} }}\n}}",
        w1.median_ms, w1.min_ms, w1.max_ms, w1.checksum, fmt_runs(&w1.runs_ms),
        w2.median_ms, w2.min_ms, w2.max_ms, w2.checksum, fmt_runs(&w2.runs_ms),
        w3.median_ms, w3.min_ms, w3.max_ms, w3.checksum, fmt_runs(&w3.runs_ms),
        w4.median_ms, w4.min_ms, w4.max_ms, w4.checksum, fmt_runs(&w4.runs_ms),
    );
}

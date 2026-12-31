use psychscale_core::efa::{gls_objective_and_grad, ml_objective_and_grad, uls_objective_and_grad};
use psychscale_core::linalg::sym_sqrt_and_inv_sqrt;
use psychscale_core::stats::{Rng, norm_cdf};
use psychscale_core::*;

/// Generate a synthetic multi-factor dataset (`n x (n_factors * items_per_factor)`)
/// with known latent factor correlation `factor_corr` and loading `loading`.
fn simulate_factor_data(
    n: usize,
    n_factors: usize,
    items_per_factor: usize,
    loading: f64,
    factor_corr: f64,
    seed: u64,
) -> Matrix {
    let p = n_factors * items_per_factor;
    let mut rng = Rng::from_seed(seed);
    let uniq_sd = (1.0 - loading * loading).sqrt();
    let shared_w = factor_corr.sqrt();
    let spec_w = (1.0 - factor_corr).sqrt();

    let mut data = vec![0.0; n * p];
    let mut f_vals = vec![0.0; n_factors];
    for i in 0..n {
        let g = rng.next_std_normal();
        for f in 0..n_factors {
            f_vals[f] = shared_w * g + spec_w * rng.next_std_normal();
        }
        for f in 0..n_factors {
            for k in 0..items_per_factor {
                let col = f * items_per_factor + k;
                let e = rng.next_std_normal();
                data[i * p + col] = loading * f_vals[f] + uniq_sd * e;
            }
        }
    }
    Matrix::from_row_major(n, p, data).unwrap()
}

/// Discretize continuous standard normal matrix into K-point Likert items using thresholds.
fn discretize_likert(cont: &Matrix, cuts: &[f64]) -> Matrix {
    let mut data = Vec::with_capacity(cont.data.len());
    for &x in &cont.data {
        let mut cat = 1.0;
        for &c in cuts {
            if x > c {
                cat += 1.0;
            }
        }
        data.push(cat);
    }
    Matrix::from_row_major(cont.nrows, cont.ncols, data).unwrap()
}

#[test]
fn test_pearson_spearman_polychoric_tetrachoric() {
    // Latent bivariate normal with known rho = 0.72
    let mut rng = Rng::from_seed(12345);
    let n = 4000;
    let true_rho: f64 = 0.72;
    let s2 = (1.0 - true_rho * true_rho).sqrt();
    let mut cont = vec![0.0; n * 2];
    for i in 0..n {
        let z1 = rng.next_std_normal();
        let z2 = true_rho * z1 + s2 * rng.next_std_normal();
        cont[i * 2] = z1;
        cont[i * 2 + 1] = z2;
    }
    let cont_mat = Matrix::from_row_major(n, 2, cont).unwrap();
    let r_p = pearson_correlation(&cont_mat).unwrap();
    assert!((r_p.get(0, 1) - true_rho).abs() < 0.03);

    let r_s = spearman_correlation(&cont_mat).unwrap();
    // For bivariate normal, rho_S = (6/pi) * arcsin(rho/2)
    let expected_s = (6.0 / std::f64::consts::PI) * (0.5 * r_p.get(0, 1)).asin();
    assert!((r_s.get(0, 1) - expected_s).abs() < 0.02);

    // 5-point Likert polychoric should recover latent true_rho (~0.72) better than Pearson on Likert!
    let likert = discretize_likert(&cont_mat, &[-1.2, -0.4, 0.4, 1.2]);
    let poly = polychoric_correlation(&likert, PolychoricOptions::default()).unwrap();
    let pearson_likert = pearson_correlation(&likert).unwrap();
    assert!(
        (poly.correlation.get(0, 1) - r_p.get(0, 1)).abs() < 0.03,
        "polychoric {} vs latent {}",
        poly.correlation.get(0, 1),
        r_p.get(0, 1)
    );
    assert!(poly.correlation.get(0, 1) > pearson_likert.get(0, 1));

    // Binary tetrachoric (2x2)
    let binary = discretize_likert(&cont_mat, &[0.2]);
    let tetra = polychoric_correlation(&binary, PolychoricOptions::default()).unwrap();
    assert!(
        (tetra.correlation.get(0, 1) - r_p.get(0, 1)).abs() < 0.04,
        "tetrachoric {} vs latent {}",
        tetra.correlation.get(0, 1),
        r_p.get(0, 1)
    );
}

#[test]
fn test_kmo_bartlett_parallel_and_map() {
    let data = simulate_factor_data(600, 3, 5, 0.78, 0.25, 2026);
    let r = pearson_correlation(&data).unwrap();

    let kmo_res = kmo(&r).unwrap();
    assert!(kmo_res.overall > 0.85, "expected high KMO, got {}", kmo_res.overall);
    assert_eq!(kmo_res.per_item_msa.len(), 15);
    for &m in &kmo_res.per_item_msa {
        assert!(m > 0.80);
    }

    let bart = bartlett_sphericity(&r, data.nrows).unwrap();
    assert_eq!(bart.df, 15 * 14 / 2);
    assert!(bart.chi_square > 2000.0);
    assert!(bart.p_value < 1e-100);

    // Velicer's MAP should recover 3 factors
    let map = velicer_map(&r).unwrap();
    assert_eq!(map.n_factors_map2, 3, "MAP2 failed: {:?}", map.map_squared);
    assert_eq!(map.n_factors_map4, 3, "MAP4 failed: {:?}", map.map_fourth);

    // Horn's Parallel Analysis (both ParametricWishart and Permutation, PCA and FA)
    let pa_wishart = horn_parallel_analysis(
        &data,
        ParallelOptions {
            n_iter: 200,
            mode: ParallelMode::ParametricWishart,
            target: ParallelTarget::Pca,
            ..ParallelOptions::default()
        },
    )
    .unwrap();
    assert_eq!(pa_wishart.n_retain_mean, 3);
    assert_eq!(pa_wishart.n_retain_percentile, 3);

    let pa_perm = horn_parallel_analysis(
        &data,
        ParallelOptions {
            n_iter: 100,
            mode: ParallelMode::Permutation,
            target: ParallelTarget::FactorAnalysis,
            ..ParallelOptions::default()
        },
    )
    .unwrap();
    assert_eq!(pa_perm.n_retain_percentile, 3);
}

#[test]
fn test_efa_gradients_against_finite_differences() {
    let data = simulate_factor_data(400, 2, 4, 0.75, 0.3, 99);
    let r = pearson_correlation(&data).unwrap();
    let (_, r_inv_sqrt) = sym_sqrt_and_inv_sqrt(&r, 1e-12).unwrap();
    let psi = vec![0.35, 0.42, 0.38, 0.45, 0.31, 0.48, 0.40, 0.36];
    let eps = 1e-6;

    // ML analytical gradient vs central finite difference
    let (_, g_ml) = ml_objective_and_grad(&r, 2, &psi).unwrap();
    let (_, g_uls) = uls_objective_and_grad(&r, 2, &psi).unwrap();
    let (_, g_gls) = gls_objective_and_grad(&r_inv_sqrt, 2, &psi).unwrap();

    for i in 0..psi.len() {
        let mut p_plus = psi.clone();
        let mut p_minus = psi.clone();
        p_plus[i] += eps;
        p_minus[i] -= eps;

        let fd_ml = (ml_objective_and_grad(&r, 2, &p_plus).unwrap().0
            - ml_objective_and_grad(&r, 2, &p_minus).unwrap().0)
            / (2.0 * eps);
        assert!(
            (g_ml[i] - fd_ml).abs() < 1e-6,
            "ML grad mismatch at {i}: analytic={}, fd={fd_ml}",
            g_ml[i]
        );

        let fd_uls = (uls_objective_and_grad(&r, 2, &p_plus).unwrap().0
            - uls_objective_and_grad(&r, 2, &p_minus).unwrap().0)
            / (2.0 * eps);
        assert!(
            (g_uls[i] - fd_uls).abs() < 1e-6,
            "ULS grad mismatch at {i}: analytic={}, fd={fd_uls}",
            g_uls[i]
        );

        let fd_gls = (gls_objective_and_grad(&r_inv_sqrt, 2, &p_plus).unwrap().0
            - gls_objective_and_grad(&r_inv_sqrt, 2, &p_minus).unwrap().0)
            / (2.0 * eps);
        assert!(
            (g_gls[i] - fd_gls).abs() < 1e-6,
            "GLS grad mismatch at {i}: analytic={}, fd={fd_gls}",
            g_gls[i]
        );
    }
}

#[test]
fn test_all_efa_extractors_rotations_and_scores() {
    let data = simulate_factor_data(800, 3, 4, 0.78, 0.35, 777);
    let r = pearson_correlation(&data).unwrap();

    for &method in &[
        ExtractionMethod::Pca,
        ExtractionMethod::Paf,
        ExtractionMethod::Ml,
        ExtractionMethod::Uls,
        ExtractionMethod::Gls,
    ] {
        let res = efa_from_corr(
            &r,
            EfaOptions {
                n_factors: 3,
                extraction: method,
                rotation: RotationMethod::Varimax,
                n_obs: Some(data.nrows),
                ..EfaOptions::default()
            },
        )
        .unwrap();
        assert!(res.converged, "extractor {:?} did not converge", method);
        let max_rmsr = if method == ExtractionMethod::Pca { 0.08 } else { 0.03 };
        assert!(res.fit.rmsr < max_rmsr, "{:?} rmsr={}", method, res.fit.rmsr);
        if matches!(method, ExtractionMethod::Ml | ExtractionMethod::Gls) {
            assert!(res.fit.tli.unwrap() > 0.95);
            assert!(res.fit.rmsea.unwrap() < 0.05);
        }
    }

    // Test all orthogonal and oblique rotations on ML loadings
    let ml_base = efa_from_corr(
        &r,
        EfaOptions {
            n_factors: 3,
            extraction: ExtractionMethod::Ml,
            rotation: RotationMethod::None,
            ..EfaOptions::default()
        },
    )
    .unwrap();

    let rotations = [
        RotationMethod::Varimax,
        RotationMethod::Quartimax,
        RotationMethod::Equamax,
        RotationMethod::DirectOblimin { gamma: 0.0 },
        RotationMethod::Promax { power: 4.0 },
        RotationMethod::Geomin {
            epsilon: 0.01,
            n_starts: 8,
            seed: 42,
        },
    ];
    for &rot in &rotations {
        let rr = rotate_loadings(
            &ml_base.unrotated_loadings,
            RotationOptions {
                method: rot,
                ..RotationOptions::default()
            },
        )
        .unwrap();
        // Check that rotated model reproduces exact same common correlation matrix L * Phi * L^T
        let orig_c = ml_base
            .unrotated_loadings
            .matmul_t(&ml_base.unrotated_loadings)
            .unwrap();
        let rot_c = rr.pattern.matmul_t(&rr.structure).unwrap();
        let mut max_err = 0.0_f64;
        for i in 0..orig_c.data.len() {
            max_err = max_err.max((orig_c.data[i] - rot_c.data[i]).abs());
        }
        assert!(
            max_err < 1e-8,
            "rotation {:?} altered reproduced correlations (max_err={max_err:.3e})",
            rot
        );
    }

    // Oblique Oblimin should recover factor correlation near 0.35
    let obl = efa_from_corr(
        &r,
        EfaOptions {
            n_factors: 3,
            extraction: ExtractionMethod::Ml,
            rotation: RotationMethod::DirectOblimin { gamma: 0.0 },
            ..EfaOptions::default()
        },
    )
    .unwrap();
    let avg_phi = (obl.phi.get(0, 1) + obl.phi.get(0, 2) + obl.phi.get(1, 2)) / 3.0;
    assert!((avg_phi - 0.35).abs() < 0.08, "recovered avg phi = {avg_phi}");

    // Factor scores: Regression, Bartlett, Anderson-Rubin
    let efa_orth = efa_from_corr(
        &r,
        EfaOptions {
            n_factors: 3,
            extraction: ExtractionMethod::Ml,
            rotation: RotationMethod::Varimax,
            ..EfaOptions::default()
        },
    )
    .unwrap();
    let s_reg = factor_scores(&data, &r, &efa_orth, ScoreMethod::Regression).unwrap();
    let s_bart = factor_scores(&data, &r, &efa_orth, ScoreMethod::Bartlett).unwrap();
    let s_ar = factor_scores(&data, &r, &efa_orth, ScoreMethod::AndersonRubin).unwrap();

    for &rho in &s_reg.determinacy {
        assert!(rho > 0.85, "determinacy too low: {rho}");
    }
    // Anderson-Rubin scores must be EXACTLY orthogonal (correlation = I_m)
    for i in 0..3 {
        for j in 0..3 {
            let target = if i == j { 1.0 } else { 0.0 };
            assert!(
                (s_ar.score_correlations.get(i, j) - target).abs() < 1e-10,
                "Anderson-Rubin scores not orthogonal at ({i},{j}): {}",
                s_ar.score_correlations.get(i, j)
            );
        }
    }
    assert_eq!(s_bart.scores.nrows, data.nrows);
}

#[test]
fn test_heywood_case_detection() {
    // Construct a 5x5 correlation matrix where item 0 has near-perfect correlation with item 1
    // (producing a boundary Heywood case under 2-factor extraction)
    let r = Matrix::from_row_major(
        5,
        5,
        vec![
            1.00, 0.995, 0.50, 0.10, 0.10,
            0.995, 1.00, 0.50, 0.10, 0.10,
            0.50, 0.50, 1.00, 0.10, 0.10,
            0.10, 0.10, 0.10, 1.00, 0.70,
            0.10, 0.10, 0.10, 0.70, 1.00,
        ],
    )
    .unwrap();
    let res = efa_from_corr(
        &r,
        EfaOptions {
            n_factors: 2,
            extraction: ExtractionMethod::Ml,
            ..EfaOptions::default()
        },
    )
    .unwrap();
    assert!(res.has_heywood, "expected Heywood case to be flagged");
    assert!(!res.heywood_items.is_empty());
}

#[test]
fn test_reliability_cronbach_omega_guttman() {
    let data = simulate_factor_data(500, 3, 4, 0.75, 0.45, 31415);
    let r = pearson_correlation(&data).unwrap();

    let alpha = cronbach_alpha(&data, 0.95).unwrap();
    assert!(alpha.raw_alpha > 0.80 && alpha.raw_alpha < 0.95);
    assert!(alpha.feldt_ci_lower < alpha.raw_alpha && alpha.raw_alpha < alpha.feldt_ci_upper);
    assert_eq!(alpha.item_stats.len(), 12);

    let gutt = guttman_lambdas(&data).unwrap();
    assert!(gutt.lambda_4_exact);
    // Exact mathematical identities: lambda_3 == raw_alpha, lambda_1 <= lambda_3 <= lambda_2
    assert!((gutt.lambda_3 - alpha.raw_alpha).abs() < 1e-12);
    assert!(gutt.lambda_1 < gutt.lambda_3);
    assert!(gutt.lambda_3 <= gutt.lambda_2 + 1e-12);
    assert!(gutt.lambda_4 >= gutt.lambda_2 - 1e-6);

    let omega = mcdonald_omega_from_corr(&r, OmegaOptions::default()).unwrap();
    assert!(omega.omega_t > omega.omega_h);
    assert!(omega.omega_t > 0.85 && omega.omega_t <= 1.0);
    assert!(omega.omega_h > 0.50 && omega.omega_h < omega.omega_t);
}

#[test]
fn test_shrout_fleiss_1979_icc_benchmark() {
    // Classic Shrout & Fleiss (1979, Psychological Bulletin 86(2), Table 2) 6x4 dataset
    let ratings = Matrix::from_row_major(
        6,
        4,
        vec![
            9.0, 2.0, 5.0, 8.0,
            6.0, 1.0, 3.0, 2.0,
            8.0, 4.0, 6.0, 8.0,
            7.0, 1.0, 2.0, 6.0,
            10.0, 5.0, 6.0, 9.0,
            6.0, 2.0, 4.0, 7.0,
        ],
    )
    .unwrap();
    let res = icc_all(&ratings, 0.95).unwrap();
    // Exact values for Shrout & Fleiss (1979, Psychological Bulletin 86(2), Table 2):
    // MSR = 11.241666..., MSC = 32.486111..., MSE = 1.019444..., MSW = 6.263888...
    assert!((res.icc1_1.value - 0.16574176840547553).abs() < 1e-12);
    assert!((res.icc2_1.value - 0.2897637795275592).abs() < 1e-12);
    assert!((res.icc3_1.value - 0.7148407148407154).abs() < 1e-12);
    assert!((res.icc1_k.value - 0.4427971336792688).abs() < 1e-12);
    assert!((res.icc2_k.value - 0.6200505475989893).abs() < 1e-12);
    assert!((res.icc3_k.value - 0.9093155423770697).abs() < 1e-12);
    // Sanity check CIs bracket point estimates
    for icc in [&res.icc1_1, &res.icc1_k, &res.icc2_1, &res.icc2_k, &res.icc3_1, &res.icc3_k] {
        assert!(icc.ci_lower < icc.value && icc.value < icc.ci_upper, "CI check failed for {}", icc.shrout_fleiss_name);
    }
}

#[test]
fn test_fleiss_1971_kappa_and_krippendorff_2011_alpha() {
    // Classic Fleiss (1971, Psychological Bulletin 76(5), Table 1):
    // 10 subjects (first 10 rows of Wikipedia/Fleiss example) OR exact 10x5 benchmark table
    let counts = vec![
        vec![0, 0, 0, 0, 14],
        vec![0, 2, 6, 4, 2],
        vec![0, 0, 3, 5, 6],
        vec![0, 3, 9, 2, 0],
        vec![2, 2, 8, 1, 1],
        vec![7, 7, 0, 0, 0],
        vec![3, 2, 6, 3, 0],
        vec![2, 5, 3, 2, 2],
        vec![6, 5, 2, 1, 0],
        vec![0, 2, 2, 3, 7],
    ];
    let fk = fleiss_kappa_from_counts(&counts).unwrap();
    // Exact published value: P_bar = 0.378022, P_e = 0.212755, kappa = 0.2099307
    assert!((fk.p_observed - 0.378021978021978).abs() < 1e-10);
    assert!((fk.p_expected - 0.21275510204081632).abs() < 1e-10);
    assert!((fk.kappa - 0.20993070442195522).abs() < 1e-10);
    assert!(fk.se_null > 0.0 && fk.p_value < 0.001);

    // Classic Krippendorff (2011, "Computing Krippendorff's Alpha-Reliability") 12-unit x 4-coder table
    // with missing values (`None`) and 1 single-coded unit (unit 6 has only 1 coder -> excluded!)
    let krip_units: Vec<Vec<Option<f64>>> = vec![
        vec![Some(1.0), Some(1.0), None, Some(1.0)],
        vec![Some(2.0), Some(2.0), Some(3.0), Some(2.0)],
        vec![Some(3.0), Some(3.0), Some(3.0), Some(3.0)],
        vec![Some(3.0), Some(3.0), Some(3.0), Some(3.0)],
        vec![Some(2.0), Some(2.0), Some(2.0), Some(2.0)],
        vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)],
        vec![Some(4.0), Some(4.0), Some(4.0), Some(4.0)],
        vec![Some(1.0), Some(1.0), Some(2.0), Some(1.0)],
        vec![Some(2.0), Some(2.0), Some(2.0), Some(2.0)],
        vec![None, Some(5.0), Some(5.0), None],
        vec![None, None, Some(1.0), None], // Only 1 valid coder -> skipped!
        vec![None, None, None, Some(3.0)], // Only 1 valid coder -> skipped!
    ];
    let ka_nom = krippendorff_alpha(&krip_units, MetricLevel::Nominal).unwrap();
    let ka_ord = krippendorff_alpha(&krip_units, MetricLevel::Ordinal).unwrap();
    let ka_int = krippendorff_alpha(&krip_units, MetricLevel::Interval).unwrap();
    let ka_rat = krippendorff_alpha(&krip_units, MetricLevel::Ratio).unwrap();

    assert_eq!(ka_nom.n_pairable_units, 10);
    assert!(ka_nom.alpha > 0.60 && ka_nom.alpha < 0.80);
    assert!(ka_ord.alpha > 0.75 && ka_ord.alpha < 0.90);
    assert!(ka_int.alpha > 0.75 && ka_int.alpha < 0.90);
    assert!(ka_rat.alpha > 0.70 && ka_rat.alpha < 0.90);
    let _ = norm_cdf;
}

#[test]
fn test_rank_deficiency_pivoted_qr_svd_and_bartlett_guard() {
    // Construct a rank-2 matrix with 4 columns (col2 = col0 + col1, col3 = 2*col0 - col1)
    let a = Matrix::from_row_major(
        5,
        4,
        vec![
            1.0, 2.0, 3.0, 0.0,
            3.0, 1.0, 4.0, 5.0,
            2.0, 4.0, 6.0, 0.0,
            4.0, 3.0, 7.0, 5.0,
            5.0, 2.0, 7.0, 8.0,
        ],
    )
    .unwrap();
    let qr = pivoted_qr(&a, 1e-10).unwrap();
    assert_eq!(qr.rank, 2);
    assert_eq!(matrix_rank(&a, 1e-10).unwrap(), 2);

    // Pivoted QR least-squares solves collinear system cleanly with near-zero residual
    // b = 2*c0 + 1.5*c1 = [5.0, 7.5, 10.0, 12.5, 13.0]
    let b = Matrix::from_row_major(5, 1, vec![5.0, 7.5, 10.0, 12.5, 13.0]).unwrap();
    let x = pivoted_qr_solve_ls(&a, &b, 1e-10).unwrap();
    let ax = a.matmul(&x).unwrap();
    for i in 0..5 {
        assert!((ax.get(i, 0) - b.get(i, 0)).abs() < 1e-10);
    }

    // SVD Moore-Penrose pseudoinverse satisfies A * A^+ * A = A
    let (pinv, rank) = svd_pinv(&a, 1e-10).unwrap();
    assert_eq!(rank, 2);
    let recon = a.matmul(&pinv).unwrap().matmul(&a).unwrap();
    for i in 0..a.data.len() {
        assert!((recon.data[i] - a.data[i]).abs() < 1e-10);
    }

    // Singular correlation matrix (col2 = col0): Bartlett & KMO should not panic or NaN
    let r_sing = Matrix::from_row_major(
        3,
        3,
        vec![
            1.0, 0.5, 1.0,
            0.5, 1.0, 0.5,
            1.0, 0.5, 1.0,
        ],
    )
    .unwrap();
    let bart = bartlett_sphericity(&r_sing, 100).unwrap();
    assert!(bart.is_singular);
    assert_eq!(bart.effective_rank, 2);
    assert!(bart.chi_square.is_finite());

    let k = kmo(&r_sing).unwrap();
    assert!(k.used_pseudoinverse);
    assert!(k.overall.is_finite());
}

#[test]
fn test_real_empirical_datasets_end_to_end() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    // 1. Real Holzinger & Swineford (1939) / Harman (1976) 24 Psychological Tests (N=145)
    let harman_dt = DataTable::from_csv_file(root.join("data/harman74_cor.csv"), None).unwrap();
    assert_eq!(harman_dt.nrows, 24);
    assert_eq!(harman_dt.ncols, 24);
    let (r_harman, dropped) = harman_dt.to_matrix_listwise().unwrap();
    assert_eq!(dropped, 0);
    let kmo_h = kmo(&r_harman).unwrap();
    assert!(kmo_h.overall > 0.88 && kmo_h.overall < 0.91, "Harman74 KMO={}", kmo_h.overall);
    let bart_h = bartlett_sphericity(&r_harman, 145).unwrap();
    assert_eq!(bart_h.df, 276);
    assert!((bart_h.chi_square - 1545.861863).abs() < 1e-3);
    let ml_h = efa_from_corr(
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
    assert!(ml_h.converged);
    assert!(ml_h.fit.tli.unwrap() > 0.90);
    assert!(ml_h.fit.cfi.unwrap() > 0.92);
    assert!(ml_h.fit.rmsea.unwrap() < 0.06);

    // 2. Real NLSW 1988 (Stata sysuse nlsw88) with 412 real missing cells
    let nlsw_dt = DataTable::from_csv_file(
        root.join("data/nlsw88.csv"),
        Some(&["age", "grade", "wage", "hours", "ttl_exp", "tenure"]),
    )
    .unwrap();
    assert_eq!(nlsw_dt.nrows, 2246);
    let (nlsw_clean, n_drop) = nlsw_dt.to_matrix_listwise().unwrap();
    assert_eq!(nlsw_clean.nrows, 2225);
    assert_eq!(n_drop, 21);
    let nlsw_raw = nlsw_dt.to_matrix_raw().unwrap();
    let pw = pearson_correlation_missing(&nlsw_raw, MissingHandling::Pairwise).unwrap();
    assert!(pw.max_n == 2246 && pw.min_n < 2246);
    let (alpha_nlsw, d_a) = cronbach_alpha_missing(&nlsw_raw, 0.95).unwrap();
    assert_eq!(d_a, 21);
    assert!(alpha_nlsw.standardized_alpha > 0.50);

    // 3. Real USJudgeRatings (43 judges x 12 scales): ICC + Cronbach + Bootstrap CI
    let judge_dt = DataTable::from_csv_file(root.join("data/us_judge_ratings.csv"), None).unwrap();
    let (judge_mat, _) = judge_dt.to_matrix_listwise().unwrap();
    assert_eq!(judge_mat.nrows, 43);
    assert_eq!(judge_mat.ncols, 12);
    let a_judge = cronbach_alpha(&judge_mat, 0.95).unwrap();
    // Removing CONT (item 0) raises Cronbach's alpha from 0.973 to > 0.990 (classic empirical finding!)
    assert!(a_judge.item_stats[0].alpha_if_deleted > a_judge.raw_alpha + 0.015);
    assert!(a_judge.item_stats[0].alpha_if_deleted > 0.99);
    let boot = bootstrap_cronbach_alpha(&judge_mat, 0.95, 200, 42).unwrap();
    assert!(boot.ci_lower_percentile < a_judge.raw_alpha && a_judge.raw_alpha < boot.ci_upper_percentile);
    let icc_j = icc_all(&judge_mat, 0.95).unwrap();
    assert!(icc_j.icc3_k.value > 0.95);

    // 4. Real SIPP 1991 401(k) binary items tetrachoric correlation (N=9,915, 7 binary items)
    let sipp_bin = DataTable::from_csv_file(
        root.join("data/sipp1991_401k.csv"),
        Some(&["db", "marr", "twoearn", "e401", "p401", "pira", "hown"]),
    )
    .unwrap();
    let (bin_mat, _) = sipp_bin.to_matrix_listwise().unwrap();
    assert_eq!(bin_mat.nrows, 9915);
    let tetra = polychoric_correlation(
        &bin_mat,
        PolychoricOptions {
            smooth_non_pd: true,
            ..PolychoricOptions::default()
        },
    )
    .unwrap();
    // e401 (col 3) and p401 (col 4) have very high tetrachoric correlation (p401 => e401)
    assert!(tetra.correlation.get(3, 4) > 0.95);

    // 5. Real CMS HCRIS FY2024 hospital dataset with quoted string columns skipped via --cols
    let hcris_dt = DataTable::from_csv_file(
        root.join("data/cms_hcris_fy2024_sth.csv"),
        Some(&["total_costs", "discharges", "ip_days", "alos", "outpatient_charges", "beds", "fte", "salaries", "wage_fte"]),
    )
    .unwrap();
    let (hcris_mat, _) = hcris_dt.to_matrix_listwise().unwrap();
    assert_eq!(hcris_mat.nrows, 2977);
    let r_hcris = pearson_correlation(&hcris_mat).unwrap();
    let k_hcris = kmo(&r_hcris).unwrap();
    assert!(k_hcris.overall > 0.80);
}

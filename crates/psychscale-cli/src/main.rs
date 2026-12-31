use psychscale_core::*;
use std::env;
use std::fs;
use std::process;

fn print_usage() {
    eprintln!(
        "psychscale — Classical Test Theory, EFA & Inter-Rater Reliability CLI\n\n\
Usage:\n\
  psychscale corr <csv> [--method pearson|spearman|polychoric] [--smooth]\n\
  psychscale adequacy <csv> [--corr pearson|spearman|polychoric]\n\
  psychscale parallel <csv> [--iter 1000] [--mode wishart|permutation] [--target pca|fa] [--seed 42]\n\
  psychscale map <csv> [--corr pearson|spearman|polychoric]\n\
  psychscale efa <csv> --factors <m> [--method pca|paf|ml|uls|gls] [--rotate none|varimax|quartimax|equamax|oblimin|promax|geomin] [--corr pearson|spearman|polychoric]\n\
  psychscale reliability <csv> [--omega-factors 3] [--conf 0.95]\n\
  psychscale icc <csv> [--conf 0.95]\n\
  psychscale krippendorff <csv> [--level nominal|ordinal|interval|ratio]\n\
  psychscale fleiss <csv>\n\n\
All CSV files are numeric with optional header row (auto-detected). Missing cells in `krippendorff` may be blank or `NA`/`NaN`."
    );
}

fn read_csv_matrix(path: &str) -> std::result::Result<Matrix, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        let parsed: std::result::Result<Vec<f64>, _> = parts.iter().map(|s| s.parse::<f64>()).collect();
        match parsed {
            Ok(vals) => rows.push(vals),
            Err(_) if line_idx == 0 => continue, // skip header row
            Err(e) => return Err(format!("CSV parse error at line {}: {e}", line_idx + 1)),
        }
    }
    Matrix::from_rows(&rows).map_err(|e| e.to_string())
}

fn read_csv_optional(path: &str) -> std::result::Result<Vec<Vec<Option<f64>>>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let mut rows: Vec<Vec<Option<f64>>> = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        let mut row = Vec::with_capacity(parts.len());
        let mut parse_failed = false;
        for s in &parts {
            if s.is_empty() || s.eq_ignore_ascii_case("na") || s.eq_ignore_ascii_case("nan") {
                row.push(None);
            } else if let Ok(v) = s.parse::<f64>() {
                if v.is_nan() {
                    row.push(None);
                } else {
                    row.push(Some(v));
                }
            } else {
                parse_failed = true;
                break;
            }
        }
        if parse_failed {
            if line_idx == 0 {
                continue;
            }
            return Err(format!("CSV parse error at line {}", line_idx + 1));
        }
        rows.push(row);
    }
    Ok(rows)
}

fn get_flag<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].as_str());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn compute_corr(data: &Matrix, method: &str, smooth: bool) -> std::result::Result<Matrix, String> {
    match method {
        "pearson" => pearson_correlation(data).map_err(|e| e.to_string()),
        "spearman" => spearman_correlation(data).map_err(|e| e.to_string()),
        "polychoric" => {
            let mut opts = PolychoricOptions::default();
            opts.smooth_non_pd = smooth;
            polychoric_correlation(data, opts)
                .map(|r| r.correlation)
                .map_err(|e| e.to_string())
        }
        other => Err(format!("unknown correlation method: {other}")),
    }
}

fn fmt_vec(v: &[f64]) -> String {
    let items: Vec<String> = v
        .iter()
        .map(|&x| {
            if x.is_finite() {
                format!("{x:.6}")
            } else {
                "null".to_string()
            }
        })
        .collect();
    format!("[{}]", items.join(", "))
}

fn fmt_mat(m: &Matrix) -> String {
    let mut rows = Vec::with_capacity(m.nrows);
    for r in 0..m.nrows {
        rows.push(fmt_vec(m.row(r)));
    }
    format!("[\n    {}\n  ]", rows.join(",\n    "))
}

fn run() -> std::result::Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args[1] == "-h" || args[1] == "--help" {
        print_usage();
        if args.len() < 3 {
            return Err("missing command or input file".into());
        }
        return Ok(());
    }
    let cmd = args[1].as_str();
    let csv_path = args[2].as_str();
    let rest = &args[3..];

    match cmd {
        "corr" => {
            let data = read_csv_matrix(csv_path)?;
            let method = get_flag(rest, "--method").unwrap_or("pearson");
            let smooth = has_flag(rest, "--smooth");
            let r = compute_corr(&data, method, smooth)?;
            println!(
                "{{\n  \"method\": \"{method}\",\n  \"n_obs\": {},\n  \"n_items\": {},\n  \"matrix\": {}\n}}",
                data.nrows,
                data.ncols,
                fmt_mat(&r)
            );
        }
        "adequacy" => {
            let data = read_csv_matrix(csv_path)?;
            let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
            let r = compute_corr(&data, corr_method, true)?;
            let k = kmo(&r).map_err(|e| e.to_string())?;
            let b = bartlett_sphericity(&r, data.nrows).map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"kmo_overall\": {:.6},\n  \"kmo_rating\": \"{}\",\n  \"per_item_msa\": {},\n  \"bartlett_chi_square\": {:.6},\n  \"bartlett_df\": {},\n  \"bartlett_p_value\": {:.6e}\n}}",
                k.overall,
                k.rating.as_str(),
                fmt_vec(&k.per_item_msa),
                b.chi_square,
                b.df,
                b.p_value
            );
        }
        "parallel" => {
            let data = read_csv_matrix(csv_path)?;
            let n_iter: usize = get_flag(rest, "--iter")
                .unwrap_or("1000")
                .parse()
                .map_err(|_| "invalid --iter")?;
            let seed: u64 = get_flag(rest, "--seed")
                .unwrap_or("42")
                .parse()
                .map_err(|_| "invalid --seed")?;
            let mode = match get_flag(rest, "--mode").unwrap_or("wishart") {
                "wishart" => ParallelMode::ParametricWishart,
                "permutation" => ParallelMode::Permutation,
                other => return Err(format!("unknown --mode: {other}")),
            };
            let target = match get_flag(rest, "--target").unwrap_or("pca") {
                "pca" => ParallelTarget::Pca,
                "fa" => ParallelTarget::FactorAnalysis,
                other => return Err(format!("unknown --target: {other}")),
            };
            let res = horn_parallel_analysis(
                &data,
                ParallelOptions {
                    n_iter,
                    seed,
                    mode,
                    target,
                    ..ParallelOptions::default()
                },
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"n_iter\": {},\n  \"n_retain_mean\": {},\n  \"n_retain_percentile\": {},\n  \"observed_eigenvalues\": {},\n  \"mean_random_eigenvalues\": {},\n  \"p95_random_eigenvalues\": {}\n}}",
                res.n_iter,
                res.n_retain_mean,
                res.n_retain_percentile,
                fmt_vec(&res.observed_eigenvalues),
                fmt_vec(&res.mean_random_eigenvalues),
                fmt_vec(&res.percentile_random_eigenvalues)
            );
        }
        "map" => {
            let data = read_csv_matrix(csv_path)?;
            let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
            let r = compute_corr(&data, corr_method, true)?;
            let res = velicer_map(&r).map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"n_factors_map2\": {},\n  \"n_factors_map4\": {},\n  \"map_squared\": {},\n  \"map_fourth\": {}\n}}",
                res.n_factors_map2,
                res.n_factors_map4,
                fmt_vec(&res.map_squared),
                fmt_vec(&res.map_fourth)
            );
        }
        "efa" => {
            let data = read_csv_matrix(csv_path)?;
            let m: usize = get_flag(rest, "--factors")
                .ok_or("missing required --factors <m>")?
                .parse()
                .map_err(|_| "invalid --factors")?;
            let extraction = match get_flag(rest, "--method").unwrap_or("paf") {
                "pca" => ExtractionMethod::Pca,
                "paf" => ExtractionMethod::Paf,
                "ml" => ExtractionMethod::Ml,
                "uls" => ExtractionMethod::Uls,
                "gls" => ExtractionMethod::Gls,
                other => return Err(format!("unknown --method: {other}")),
            };
            let rotation = match get_flag(rest, "--rotate").unwrap_or("varimax") {
                "none" => RotationMethod::None,
                "varimax" => RotationMethod::Varimax,
                "quartimax" => RotationMethod::Quartimax,
                "equamax" => RotationMethod::Equamax,
                "oblimin" => RotationMethod::DirectOblimin { gamma: 0.0 },
                "promax" => RotationMethod::Promax { power: 4.0 },
                "geomin" => RotationMethod::Geomin {
                    epsilon: 0.01,
                    n_starts: 10,
                    seed: 42,
                },
                other => return Err(format!("unknown --rotate: {other}")),
            };
            let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
            let r = compute_corr(&data, corr_method, true)?;
            let res = efa_from_corr(
                &r,
                EfaOptions {
                    n_factors: m,
                    extraction,
                    rotation,
                    n_obs: Some(data.nrows),
                    ..EfaOptions::default()
                },
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"converged\": {},\n  \"iterations\": {},\n  \"has_heywood\": {},\n  \"rmsr\": {:.6},\n  \"fit_off_diagonal\": {:.6},\n  \"ss_loadings\": {},\n  \"proportion_variance\": {},\n  \"communalities\": {},\n  \"uniquenesses\": {},\n  \"pattern\": {},\n  \"phi\": {}\n}}",
                res.converged,
                res.iterations,
                res.has_heywood,
                res.fit.rmsr,
                res.fit.fit_off_diagonal,
                fmt_vec(&res.ss_loadings),
                fmt_vec(&res.proportion_variance),
                fmt_vec(&res.communalities),
                fmt_vec(&res.uniquenesses),
                fmt_mat(&res.pattern),
                fmt_mat(&res.phi)
            );
        }
        "reliability" => {
            let data = read_csv_matrix(csv_path)?;
            let conf: f64 = get_flag(rest, "--conf")
                .unwrap_or("0.95")
                .parse()
                .map_err(|_| "invalid --conf")?;
            let omega_m: usize = get_flag(rest, "--omega-factors")
                .unwrap_or("3")
                .parse()
                .map_err(|_| "invalid --omega-factors")?;
            let alpha = cronbach_alpha(&data, conf).map_err(|e| e.to_string())?;
            let gutt = guttman_lambdas(&data).map_err(|e| e.to_string())?;
            let r = pearson_correlation(&data).map_err(|e| e.to_string())?;
            let omega = mcdonald_omega_from_corr(
                &r,
                OmegaOptions {
                    n_factors: omega_m,
                    ..OmegaOptions::default()
                },
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"cronbach_alpha_raw\": {:.6},\n  \"cronbach_alpha_std\": {:.6},\n  \"feldt_ci_lower\": {:.6},\n  \"feldt_ci_upper\": {:.6},\n  \"omega_h\": {:.6},\n  \"omega_t\": {:.6},\n  \"guttman_lambda1\": {:.6},\n  \"guttman_lambda2\": {:.6},\n  \"guttman_lambda3\": {:.6},\n  \"guttman_lambda4\": {:.6},\n  \"guttman_lambda5\": {:.6},\n  \"guttman_lambda6\": {:.6}\n}}",
                alpha.raw_alpha,
                alpha.standardized_alpha,
                alpha.feldt_ci_lower,
                alpha.feldt_ci_upper,
                omega.omega_h,
                omega.omega_t,
                gutt.lambda_1,
                gutt.lambda_2,
                gutt.lambda_3,
                gutt.lambda_4,
                gutt.lambda_5,
                gutt.lambda_6
            );
        }
        "icc" => {
            let data = read_csv_matrix(csv_path)?;
            let conf: f64 = get_flag(rest, "--conf")
                .unwrap_or("0.95")
                .parse()
                .map_err(|_| "invalid --conf")?;
            let res = icc_all(&data, conf).map_err(|e| e.to_string())?;
            let forms = [
                &res.icc1_1,
                &res.icc1_k,
                &res.icc2_1,
                &res.icc2_k,
                &res.icc3_1,
                &res.icc3_k,
            ];
            println!("{{");
            for (idx, f) in forms.iter().enumerate() {
                let comma = if idx + 1 < forms.len() { "," } else { "" };
                println!(
                    "  \"{}\": {{ \"mcgraw_wong\": \"{}\", \"value\": {:.6}, \"f\": {:.6}, \"p\": {:.6e}, \"ci_lower\": {:.6}, \"ci_upper\": {:.6} }}{comma}",
                    f.shrout_fleiss_name, f.mcgraw_wong_name, f.value, f.f_value, f.p_value, f.ci_lower, f.ci_upper
                );
            }
            println!("}}");
        }
        "krippendorff" => {
            let units = read_csv_optional(csv_path)?;
            let level = match get_flag(rest, "--level").unwrap_or("nominal") {
                "nominal" => MetricLevel::Nominal,
                "ordinal" => MetricLevel::Ordinal,
                "interval" => MetricLevel::Interval,
                "ratio" => MetricLevel::Ratio,
                other => return Err(format!("unknown --level: {other}")),
            };
            let res = krippendorff_alpha(&units, level).map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"alpha\": {:.6},\n  \"observed_disagreement\": {:.6},\n  \"expected_disagreement\": {:.6},\n  \"n_pairable_units\": {},\n  \"n_pairable_values\": {}\n}}",
                res.alpha, res.observed_disagreement, res.expected_disagreement, res.n_pairable_units, res.n_pairable_values
            );
        }
        "fleiss" => {
            let mat = read_csv_matrix(csv_path)?;
            let mut ratings = Vec::with_capacity(mat.nrows);
            for r in 0..mat.nrows {
                ratings.push(mat.row(r).iter().map(|&x| x.round() as i64).collect());
            }
            let res = fleiss_kappa_from_ratings(&ratings).map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"kappa\": {:.6},\n  \"p_observed\": {:.6},\n  \"p_expected\": {:.6},\n  \"se_null\": {:.6},\n  \"z\": {:.6},\n  \"p_value\": {:.6e}\n}}",
                res.kappa, res.p_observed, res.p_expected, res.se_null, res.z_stat, res.p_value
            );
        }
        other => return Err(format!("unknown subcommand: {other}")),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        process::exit(1);
    }
}

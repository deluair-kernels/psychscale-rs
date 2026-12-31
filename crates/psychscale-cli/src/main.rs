use psychscale_core::*;
use std::env;
use std::process;

fn print_usage() {
    eprintln!(
        "psychscale — Classical Test Theory, EFA & Inter-Rater Reliability CLI\n\n\
Usage:\n\
  psychscale corr <csv|json> [--method pearson|spearman|polychoric] [--missing listwise|pairwise] [--cols c1,c2,...] [--smooth]\n\
  psychscale adequacy <csv|json> [--corr pearson|spearman|polychoric] [--corr-matrix] [--n-obs N] [--missing listwise|pairwise] [--cols c1,c2,...]\n\
  psychscale parallel <csv|json> [--iter 1000] [--mode wishart|permutation] [--target pca|fa] [--seed 42] [--corr-matrix] [--n-obs N] [--cols c1,c2,...]\n\
  psychscale map <csv|json> [--corr pearson|spearman|polychoric] [--corr-matrix] [--missing listwise|pairwise] [--cols c1,c2,...]\n\
  psychscale efa <csv|json> --factors <m> [--method pca|paf|ml|uls|gls] [--rotate none|varimax|quartimax|equamax|oblimin|promax|geomin] [--corr pearson|spearman|polychoric] [--corr-matrix] [--n-obs N] [--missing listwise|pairwise] [--cols c1,c2,...]\n\
  psychscale reliability <csv|json> [--omega-factors 3] [--conf 0.95] [--bootstrap B] [--cols c1,c2,...]\n\
  psychscale icc <csv|json> [--conf 0.95] [--cols c1,c2,...]\n\
  psychscale krippendorff <csv|json> [--level nominal|ordinal|interval|ratio] [--cols c1,c2,...]\n\
  psychscale fleiss <csv|json> [--cols c1,c2,...]\n\n\
Supports RFC-4180 CSV (quoted strings, header auto-detection, --cols selection) and JSON 2D matrices.\n\
Missing values (blank, NA, NaN, null, Stata `.`/`.a`..`.z`) are handled natively via listwise or pairwise deletion."
    );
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

fn parse_missing(rest: &[String]) -> std::result::Result<MissingHandling, String> {
    match get_flag(rest, "--missing").unwrap_or("listwise") {
        "listwise" => Ok(MissingHandling::Listwise),
        "pairwise" => Ok(MissingHandling::Pairwise),
        other => Err(format!("unknown --missing mode: {other} (expected listwise|pairwise)")),
    }
}

fn load_table(path: &str, rest: &[String]) -> std::result::Result<DataTable, String> {
    let cols_owned: Vec<String> = match get_flag(rest, "--cols") {
        Some(spec) => spec
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect(),
        None => Vec::new(),
    };
    let cols_refs: Vec<&str> = cols_owned.iter().map(|s| s.as_str()).collect();
    let sel = if cols_refs.is_empty() {
        None
    } else {
        Some(cols_refs.as_slice())
    };
    if path.ends_with(".json") {
        DataTable::from_json_file(path).map_err(|e| e.to_string())
    } else {
        DataTable::from_csv_file(path, sel).map_err(|e| e.to_string())
    }
}

fn compute_corr_from_table(
    dt: &DataTable,
    method: &str,
    missing: MissingHandling,
    smooth: bool,
) -> std::result::Result<(Matrix, usize, Option<usize>), String> {
    let raw = dt.to_matrix_raw().map_err(|e| e.to_string())?;
    match method {
        "pearson" => {
            let res = pearson_correlation_missing(&raw, missing).map_err(|e| e.to_string())?;
            Ok((res.correlation, res.min_n, res.n_dropped_listwise))
        }
        "spearman" => {
            let res = spearman_correlation_missing(&raw, missing).map_err(|e| e.to_string())?;
            Ok((res.correlation, res.min_n, res.n_dropped_listwise))
        }
        "polychoric" => {
            let mut opts = PolychoricOptions::default();
            opts.smooth_non_pd = smooth;
            let res = polychoric_correlation_missing(&raw, missing, opts)
                .map_err(|e| e.to_string())?;
            let (eff_n, dropped) = if missing == MissingHandling::Listwise {
                let (clean, d) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
                (clean.nrows, Some(d))
            } else {
                (dt.nrows, None)
            };
            Ok((res.correlation, eff_n, dropped))
        }
        other => Err(format!("unknown correlation method: {other}")),
    }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.6}"),
        _ => "null".to_string(),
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

fn fmt_headers(h: &[String]) -> String {
    let items: Vec<String> = h.iter().map(|s| format!("\"{}\"", s.replace('"', "\\\""))).collect();
    format!("[{}]", items.join(", "))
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
    let input_path = args[2].as_str();
    let rest = &args[3..];

    match cmd {
        "corr" => {
            let dt = load_table(input_path, rest)?;
            let method = get_flag(rest, "--method").unwrap_or("pearson");
            let missing = parse_missing(rest)?;
            let smooth = has_flag(rest, "--smooth");
            let (r, eff_n, dropped) = compute_corr_from_table(&dt, method, missing, smooth)?;
            println!(
                "{{\n  \"method\": \"{method}\",\n  \"missing\": \"{}\",\n  \"n_obs\": {eff_n},\n  \"n_dropped\": {},\n  \"n_items\": {},\n  \"columns\": {},\n  \"matrix\": {}\n}}",
                if missing == MissingHandling::Listwise { "listwise" } else { "pairwise" },
                dropped.map(|d| d.to_string()).unwrap_or_else(|| "null".into()),
                dt.ncols,
                fmt_headers(&dt.headers),
                fmt_mat(&r)
            );
        }
        "adequacy" => {
            let dt = load_table(input_path, rest)?;
            let (r, n_obs) = if has_flag(rest, "--corr-matrix") {
                let (m, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
                let n: usize = get_flag(rest, "--n-obs")
                    .ok_or("--corr-matrix requires --n-obs <N> for Bartlett's test")?
                    .parse()
                    .map_err(|_| "invalid --n-obs")?;
                (m, n)
            } else {
                let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
                let missing = parse_missing(rest)?;
                let (m, eff_n, _) = compute_corr_from_table(&dt, corr_method, missing, true)?;
                (m, eff_n)
            };
            let k = kmo(&r).map_err(|e| e.to_string())?;
            let b = bartlett_sphericity(&r, n_obs).map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"n_obs\": {n_obs},\n  \"kmo_overall\": {:.6},\n  \"kmo_rating\": \"{}\",\n  \"used_pseudoinverse\": {},\n  \"per_item_msa\": {},\n  \"bartlett_chi_square\": {:.6},\n  \"bartlett_df\": {},\n  \"bartlett_p_value\": {:.6e},\n  \"bartlett_is_singular\": {},\n  \"effective_rank\": {}\n}}",
                k.overall,
                k.rating.as_str(),
                k.used_pseudoinverse,
                fmt_vec(&k.per_item_msa),
                b.chi_square,
                b.df,
                b.p_value,
                b.is_singular,
                b.effective_rank
            );
        }
        "parallel" => {
            let dt = load_table(input_path, rest)?;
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
            let opts = ParallelOptions {
                n_iter,
                seed,
                mode,
                target,
                ..ParallelOptions::default()
            };
            let res = if has_flag(rest, "--corr-matrix") {
                let (r, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
                let n_obs: usize = get_flag(rest, "--n-obs")
                    .ok_or("--corr-matrix requires --n-obs <N>")?
                    .parse()
                    .map_err(|_| "invalid --n-obs")?;
                horn_parallel_from_corr(&r, n_obs, opts).map_err(|e| e.to_string())?
            } else {
                let (data, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
                horn_parallel_analysis(&data, opts).map_err(|e| e.to_string())?
            };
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
            let dt = load_table(input_path, rest)?;
            let r = if has_flag(rest, "--corr-matrix") {
                dt.to_matrix_listwise().map_err(|e| e.to_string())?.0
            } else {
                let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
                let missing = parse_missing(rest)?;
                compute_corr_from_table(&dt, corr_method, missing, true)?.0
            };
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
            let dt = load_table(input_path, rest)?;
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
            let (r, n_obs_opt, dropped) = if has_flag(rest, "--corr-matrix") {
                let (mat, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
                let n_obs = match get_flag(rest, "--n-obs") {
                    Some(v) => Some(v.parse::<usize>().map_err(|_| "invalid --n-obs")?),
                    None => None,
                };
                (mat, n_obs, None)
            } else {
                let corr_method = get_flag(rest, "--corr").unwrap_or("pearson");
                let missing = parse_missing(rest)?;
                let (mat, eff_n, d) = compute_corr_from_table(&dt, corr_method, missing, true)?;
                (mat, Some(eff_n), d)
            };
            let res = efa_from_corr(
                &r,
                EfaOptions {
                    n_factors: m,
                    extraction,
                    rotation,
                    n_obs: n_obs_opt,
                    ..EfaOptions::default()
                },
            )
            .map_err(|e| e.to_string())?;
            println!(
                "{{\n  \"n_obs\": {},\n  \"n_dropped\": {},\n  \"columns\": {},\n  \"converged\": {},\n  \"iterations\": {},\n  \"has_heywood\": {},\n  \"rmsr\": {:.6},\n  \"fit_off_diagonal\": {:.6},\n  \"chi_square\": {},\n  \"tli\": {},\n  \"cfi\": {},\n  \"rmsea\": {},\n  \"bic\": {},\n  \"ss_loadings\": {},\n  \"proportion_variance\": {},\n  \"communalities\": {},\n  \"uniquenesses\": {},\n  \"pattern\": {},\n  \"phi\": {}\n}}",
                n_obs_opt.map(|n| n.to_string()).unwrap_or_else(|| "null".into()),
                dropped.map(|d| d.to_string()).unwrap_or_else(|| "null".into()),
                fmt_headers(&dt.headers),
                res.converged,
                res.iterations,
                res.has_heywood,
                res.fit.rmsr,
                res.fit.fit_off_diagonal,
                fmt_opt_f64(res.fit.chi_square),
                fmt_opt_f64(res.fit.tli),
                fmt_opt_f64(res.fit.cfi),
                fmt_opt_f64(res.fit.rmsea),
                fmt_opt_f64(res.fit.bic),
                fmt_vec(&res.ss_loadings),
                fmt_vec(&res.proportion_variance),
                fmt_vec(&res.communalities),
                fmt_vec(&res.uniquenesses),
                fmt_mat(&res.pattern),
                fmt_mat(&res.phi)
            );
        }
        "reliability" => {
            let dt = load_table(input_path, rest)?;
            let (data, dropped) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
            let conf: f64 = get_flag(rest, "--conf")
                .unwrap_or("0.95")
                .parse()
                .map_err(|_| "invalid --conf")?;
            let omega_m: usize = get_flag(rest, "--omega-factors")
                .unwrap_or("3")
                .parse()
                .map_err(|_| "invalid --omega-factors")?;
            let boot_b: usize = get_flag(rest, "--bootstrap")
                .unwrap_or("0")
                .parse()
                .map_err(|_| "invalid --bootstrap")?;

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
            let boot_json = if boot_b >= 20 {
                let b = bootstrap_cronbach_alpha(&data, conf, boot_b, 42)
                    .map_err(|e| e.to_string())?;
                format!(
                    ",\n  \"bootstrap_alpha_se\": {:.6},\n  \"bootstrap_alpha_ci_bc\": [{:.6}, {:.6}]",
                    b.se, b.ci_lower_bc, b.ci_upper_bc
                )
            } else {
                String::new()
            };
            println!(
                "{{\n  \"n_obs\": {},\n  \"n_dropped\": {dropped},\n  \"n_items\": {},\n  \"cronbach_alpha_raw\": {:.6},\n  \"cronbach_alpha_std\": {:.6},\n  \"feldt_ci_lower\": {:.6},\n  \"feldt_ci_upper\": {:.6},\n  \"omega_h\": {:.6},\n  \"omega_t\": {:.6},\n  \"guttman_lambda1\": {:.6},\n  \"guttman_lambda2\": {:.6},\n  \"guttman_lambda3\": {:.6},\n  \"guttman_lambda4\": {:.6},\n  \"guttman_lambda5\": {:.6},\n  \"guttman_lambda6\": {:.6}{boot_json}\n}}",
                alpha.n_obs,
                alpha.n_items,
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
            let dt = load_table(input_path, rest)?;
            let (data, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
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
            let dt = load_table(input_path, rest)?;
            let units = dt.to_optional_rows();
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
                res.alpha,
                res.observed_disagreement,
                res.expected_disagreement,
                res.n_pairable_units,
                res.n_pairable_values
            );
        }
        "fleiss" => {
            let dt = load_table(input_path, rest)?;
            let (mat, _) = dt.to_matrix_listwise().map_err(|e| e.to_string())?;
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

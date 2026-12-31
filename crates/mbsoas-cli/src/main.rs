#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! CLI binary `mbsoas` for Agency MBS/CMO prepayment, Hull-White/LMM OAS, Z-spread, OAD/OAC, KRD, and `MBSOAS01` benchmark execution.

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use mbsoas_core::{
    evaluate_cmo_tranches, evaluate_pool_risk, simulate_pool_path, AgencyType, CmoStructure,
    CmoTrancheSpec, HayreParams, HullWhite1F, LmmModel, MbsoasBinaryDataset, McConfig, PoolSpec,
    PrepayModel, RateModel, RichardRollParams, YieldCurve, KRD_LABELS,
};

fn usage() -> &'static str {
    "Usage:
  mbsoas attribution --curve gsw.csv --spreads results.json [--lags 6]
  mbsoas bench-bin <path.bin> [--threads N]
  mbsoas pool [--curve gsw.csv --date YYYY-MM-DD] [--wac 0.065] [--coupon 0.06] [--price 101.5] [--wam 360] [--wala 0]
              [--agency fnma|fhlmc|gnma1|gnma2] [--prepay hayre|rr|psa|fixed] [--psa 1.5] [--cpr 0.06]
              [--model hw|lmm] [--paths 256] [--threads 0] [--bump-bps 25] [--sigma 0.012] [--seed 42]
  mbsoas cmo [--curve gsw.csv --date YYYY-MM-DD] [--prices PAC,SUP,Z,IO] [--wac 0.065] [--coupon 0.06] [--wam 180] [--model hw|lmm] [--paths 128]
  mbsoas prepay [--wac 0.065] [--coupon 0.06] [--wam 360] [--refi 0.052] [--prepay hayre|rr|psa|fixed] [--psa 1.5] [--cpr 0.06]"
}

fn parse_flag_f64(args: &[String], name: &str, default: f64) -> Result<f64, String> {
    if let Some(pos) = args.iter().position(|a| a == name) {
        let val = args
            .get(pos + 1)
            .ok_or_else(|| format!("missing value for {name}"))?;
        val.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("invalid f64 for {name}: {val}"))
    } else {
        Ok(default)
    }
}

fn parse_flag_usize(args: &[String], name: &str, default: usize) -> Result<usize, String> {
    if let Some(pos) = args.iter().position(|a| a == name) {
        let val = args
            .get(pos + 1)
            .ok_or_else(|| format!("missing value for {name}"))?;
        val.parse::<usize>()
            .map_err(|_| format!("invalid usize for {name}: {val}"))
    } else {
        Ok(default)
    }
}

fn parse_flag_str<'a>(args: &'a [String], name: &str, default: &'a str) -> Result<&'a str, String> {
    if let Some(pos) = args.iter().position(|a| a == name) {
        args.get(pos + 1)
            .map(String::as_str)
            .ok_or_else(|| format!("missing value for {name}"))
    } else {
        Ok(default)
    }
}

fn selected_curve(args: &[String]) -> Result<(YieldCurve, usize, String), String> {
    let path = parse_flag_str(args, "--curve", "")?;
    let date = parse_flag_str(args, "--date", "")?;
    if !path.is_empty() {
        let mut history = mbsoas_cli::read_history(Path::new(path))?;
        let (day, curve) = if date.is_empty() {
            history
                .into_iter()
                .rev()
                .find_map(|(d, c)| c.map(|v| (d, v)))
                .ok_or("no usable date")?
        } else {
            (
                date.to_owned(),
                history
                    .remove(date)
                    .flatten()
                    .ok_or_else(|| format!("missing curve or missing endpoint yields on {date}"))?,
            )
        };
        let start = day[5..7].parse::<usize>().map_err(|e| e.to_string())? % 12;
        return Ok((curve, start, day));
    }
    if !date.is_empty() {
        return Err("--date requires --curve".into());
    }
    let curve = YieldCurve::new(
        vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        vec![
            0.041, 0.042, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.049, 0.049,
        ],
    )
    .map_err(|e| e.to_string())?;
    Ok((curve, 0, String::new()))
}

fn parse_agency(s: &str) -> Result<AgencyType, String> {
    match s.to_ascii_lowercase().as_str() {
        "fnma" => Ok(AgencyType::Fnma),
        "fhlmc" => Ok(AgencyType::Fhlmc),
        "fhlmc-pc" => Ok(AgencyType::FhlmcLegacyPc),
        "gnma1" | "gnma" => Ok(AgencyType::GnmaI),
        "gnma2" => Ok(AgencyType::GnmaII),
        _ => Err(format!("unknown agency: {s}")),
    }
}

fn parse_prepay(s: &str, psa_mult: f64, args: &[String]) -> Result<PrepayModel, String> {
    match s.to_ascii_lowercase().as_str() {
        "hayre" => Ok(PrepayModel::HayreSCurve(HayreParams::default())),
        "rr" | "richard-roll" => Ok(PrepayModel::RichardRoll(RichardRollParams::default())),
        "fixed" => Ok(PrepayModel::FixedCpr {
            cpr: parse_flag_f64(args, "--cpr", 0.06)?,
        }),
        "psa" => Ok(PrepayModel::Psa {
            multiplier: psa_mult,
        }),
        _ => Err(format!("unknown prepay model: {s}")),
    }
}

fn validate_options(cmd: &str, args: &[String]) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for pair in args.chunks(2) {
        let option = pair[0].as_str();
        let valid = match option {
            "--curve" => matches!(cmd, "pool" | "cmo" | "attribution"),
            "--spreads" | "--lags" => cmd == "attribution",
            "--threads" => matches!(cmd, "pool" | "cmo" | "bench-bin"),
            "--date" | "--model" | "--paths" | "--bump-bps" | "--agency" | "--sigma" | "--seed"
            | "--refi-spread" => matches!(cmd, "pool" | "cmo"),
            "--wac" | "--coupon" | "--wam" | "--wala" | "--prepay" | "--psa" | "--cpr" => {
                matches!(cmd, "pool" | "cmo" | "prepay")
            }
            "--price" => cmd == "pool",
            "--prices" => cmd == "cmo",
            "--out" | "--refi" => cmd == "prepay",
            _ => false,
        };
        if !valid || !seen.insert(option) {
            return Err(format!("unknown or repeated {cmd} option {option}"));
        }
        if pair.len() != 2 || pair[1].is_empty() || pair[1].starts_with("--") {
            return Err(format!("missing value for {option}"));
        }
    }
    let model = parse_flag_str(args, "--prepay", "hayre")?.to_ascii_lowercase();
    if (seen.contains("--psa") && model != "psa") || (seen.contains("--cpr") && model != "fixed") {
        return Err("--psa requires --prepay psa and --cpr requires --prepay fixed".into());
    }
    if seen.contains("--sigma") && parse_flag_str(args, "--model", "hw")? != "hw" {
        return Err("--sigma requires Hull-White".into());
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let offset = if cmd == "bench-bin" { 3 } else { 2 };
    validate_options(cmd, args.get(offset..).unwrap_or_default())?;
    match cmd {
        "attribution" => {
            let sub = &args[2..];
            let history = mbsoas_cli::read_history(Path::new(parse_flag_str(sub, "--curve", "")?))?;
            let input =
                fs::read(parse_flag_str(sub, "--spreads", "")?).map_err(|e| e.to_string())?;
            let data: serde_json::Value =
                serde_json::from_slice(&input).map_err(|e| e.to_string())?;
            let rows = data["month_end"]
                .as_object()
                .ok_or("expected month_end object")?;
            let mut spreads = std::collections::BTreeMap::new();
            for (date, row) in rows {
                spreads.insert(
                    date.clone(),
                    row["oas_bps"]
                        .as_f64()
                        .ok_or_else(|| format!("missing oas_bps on {date}"))?,
                );
            }
            let fit =
                mbsoas_cli::attribution(&history, &spreads, parse_flag_usize(sub, "--lags", 6)?)?;
            println!("{fit}");
            Ok(())
        }
        "bench-bin" => {
            let path = args
                .get(2)
                .ok_or_else(|| "missing <path.bin> argument".to_string())?;
            let threads = parse_flag_usize(&args[3..], "--threads", 0)?;
            let ds = MbsoasBinaryDataset::from_file(Path::new(path)).map_err(|e| e.to_string())?;
            let res = ds.evaluate(threads).map_err(|e| e.to_string())?;
            println!("BASE_PV_0={:.12}", res.base_pv_0);
            println!("PRICE_AT_OAS={:.12}", res.price_at_oas);
            println!("OAS_BPS={:.12}", res.oas_bps);
            println!("PRICE_UP={:.12}", res.price_up);
            println!("PRICE_DN={:.12}", res.price_dn);
            println!("OAD={:.12}", res.oad);
            println!("OAC={:.12}", res.oac);
            println!("WAL={:.12}", res.wal);
            println!("MEAN_CPR={:.12}", res.mean_cpr);
            println!("MEAN_BURNOUT={:.12}", res.mean_burnout);
            Ok(())
        }
        "pool" => {
            let sub = &args[2..];
            let wac = parse_flag_f64(sub, "--wac", 0.065)?;
            let coupon = parse_flag_f64(sub, "--coupon", 0.060)?;
            let price = parse_flag_f64(sub, "--price", 101.5)?;
            let wam = parse_flag_usize(sub, "--wam", 360)?;
            let wala = parse_flag_usize(sub, "--wala", 0)?;
            let psa = parse_flag_f64(sub, "--psa", 1.5)?;
            let agency = parse_agency(parse_flag_str(sub, "--agency", "fnma")?)?;
            let prepay = parse_prepay(parse_flag_str(sub, "--prepay", "hayre")?, psa, sub)?;
            let (curve, start, date) = selected_curve(sub)?;
            let model_str = parse_flag_str(sub, "--model", "hw")?;
            let n_paths = parse_flag_usize(sub, "--paths", 256)?;
            let n_threads = parse_flag_usize(sub, "--threads", 0)?;
            let bump_bps = parse_flag_f64(sub, "--bump-bps", 25.0)?;

            let rate_model = match model_str {
                "hw" => RateModel::HullWhite(HullWhite1F {
                    mean_reversion: 0.05,
                    sigma: parse_flag_f64(sub, "--sigma", 0.012)?,
                }),
                "lmm" => RateModel::Lmm(LmmModel::default()),
                other => return Err(format!("unknown rate model: {other}")),
            };
            let pool = PoolSpec {
                initial_balance: 100.0,
                wac,
                pass_through_coupon: coupon,
                wam,
                wala,
                start_month_of_year: start,
                agency,
                prepay_model: prepay,
                refi_spread: parse_flag_f64(sub, "--refi-spread", 0.014)?,
            };

            let mc = McConfig {
                n_paths,
                use_sobol: true,
                antithetic: true,
                seed: parse_flag_usize(sub, "--seed", 42)? as u64,
                n_threads,
            };
            let rep = evaluate_pool_risk(&pool, &curve, rate_model, &mc, price, bump_bps)
                .map_err(|e| e.to_string())?;

            let mut krd_pairs = Vec::new();
            for (lbl, val) in KRD_LABELS.iter().zip(rep.krd.iter()) {
                krd_pairs.push(format!("\"{lbl}\": {val:.8}"));
            }
            println!(
                "{{\n  \"curve_date\": \"{date}\",\n  \"base_mc_pv\": {:.8},\n  \"market_price\": {:.8},\n  \"z_spread_bps\": {:.8},\n  \"oas_bps\": {:.8},\n  \"oad\": {:.8},\n  \"oac\": {:.8},\n  \"wal_years\": {:.8},\n  \"mean_cpr\": {:.8},\n  \"mean_burnout\": {:.8},\n  \"krd_sum\": {:.8},\n  \"krd\": {{ {} }}\n}}",
                rep.base_mc_pv,
                rep.market_price,
                rep.z_spread_bps,
                rep.oas_bps,
                rep.oad,
                rep.oac,
                rep.wal_years,
                rep.mean_cpr,
                rep.mean_burnout,
                rep.krd_sum,
                krd_pairs.join(", ")
            );
            Ok(())
        }
        "cmo" => {
            let sub = &args[2..];
            let wac = parse_flag_f64(sub, "--wac", 0.065)?;
            let coupon = parse_flag_f64(sub, "--coupon", 0.060)?;
            let wam = parse_flag_usize(sub, "--wam", 180)?;
            let (curve, start, date) = selected_curve(sub)?;
            let model_str = parse_flag_str(sub, "--model", "hw")?;
            let n_paths = parse_flag_usize(sub, "--paths", 128)?;

            let rate_model = match model_str {
                "hw" => RateModel::HullWhite(HullWhite1F {
                    mean_reversion: 0.05,
                    sigma: parse_flag_f64(sub, "--sigma", 0.012)?,
                }),
                "lmm" => RateModel::Lmm(LmmModel::default()),
                other => return Err(format!("unknown rate model: {other}")),
            };
            let pool = PoolSpec {
                initial_balance: 100.0,
                wac,
                pass_through_coupon: coupon,
                wam,
                wala: parse_flag_usize(sub, "--wala", 0)?,
                start_month_of_year: start,
                agency: parse_agency(parse_flag_str(sub, "--agency", "fnma")?)?,
                prepay_model: parse_prepay(
                    parse_flag_str(sub, "--prepay", "hayre")?,
                    parse_flag_f64(sub, "--psa", 1.5)?,
                    sub,
                )?,
                refi_spread: parse_flag_f64(sub, "--refi-spread", 0.014)?,
            };
            let cmo = CmoStructure {
                tranches: vec![
                    CmoTrancheSpec::Pac {
                        name: "PAC".to_string(),
                        balance: 55.0,
                        coupon: coupon - 0.005,
                        lower_psa: 1.0,
                        upper_psa: 3.0,
                    },
                    CmoTrancheSpec::Support {
                        name: "SUP".to_string(),
                        balance: 25.0,
                        coupon: coupon + 0.0025,
                    },
                    CmoTrancheSpec::Sequential {
                        name: "Z".to_string(),
                        balance: 20.0,
                        coupon,
                        is_z_accrual: true,
                    },
                    CmoTrancheSpec::Io {
                        name: "IO".to_string(),
                        notional_share: 1.0,
                        coupon_strip: 0.0025,
                    },
                ],
            };

            let mc = McConfig {
                n_paths,
                use_sobol: true,
                antithetic: true,
                seed: parse_flag_usize(sub, "--seed", 42)? as u64,
                n_threads: parse_flag_usize(sub, "--threads", 0)?,
            };
            let prices = if sub.iter().any(|a| a == "--prices") {
                Some(
                    parse_flag_str(sub, "--prices", "")?
                        .split(',')
                        .map(|v| v.parse::<f64>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let reps = evaluate_cmo_tranches(
                &pool,
                &cmo,
                &curve,
                rate_model,
                &mc,
                prices.as_deref(),
                parse_flag_f64(sub, "--bump-bps", 25.0)?,
            )
            .map_err(|e| e.to_string())?;
            let mut items = Vec::new();
            for r in reps {
                let mut krd_pairs = Vec::new();
                for (lbl, val) in KRD_LABELS.iter().zip(r.krd.iter()) {
                    krd_pairs.push(format!("\"{lbl}\": {val:.8}"));
                }
                items.push(format!(
                    "  {{\"curve_date\": \"{date}\", \"tranche\": \"{}\", \"pv\": {:.6}, \"z_spread_bps\": {:.6}, \"oas_bps\": {:.6}, \"oad\": {:.6}, \"oac\": {:.6}, \"wal_years\": {:.6}, \"mean_cpr\": {:.6}, \"mean_burnout\": {:.6}, \"krd_sum\": {:.6}, \"krd\": {{ {} }}}}",
                    r.name,
                    r.base_mc_pv,
                    r.z_spread_bps,
                    r.oas_bps,
                    r.oad,
                    r.oac,
                    r.wal_years,
                    r.mean_cpr,
                    r.mean_burnout,
                    r.krd_sum,
                    krd_pairs.join(", ")
                ));
            }
            println!("[\n{}\n]", items.join(",\n"));
            Ok(())
        }
        "prepay" => {
            let sub = &args[2..];
            let wac = parse_flag_f64(sub, "--wac", 0.065)?;
            let coupon = parse_flag_f64(sub, "--coupon", 0.060)?;
            let wam = parse_flag_usize(sub, "--wam", 360)?;
            let refi = parse_flag_f64(sub, "--refi", 0.052)?;
            let psa = parse_flag_f64(sub, "--psa", 1.5)?;
            let prepay = parse_prepay(parse_flag_str(sub, "--prepay", "hayre")?, psa, sub)?;
            let out_path = args
                .iter()
                .position(|a| a == "--out")
                .and_then(|i| args.get(i + 1));

            let pool = PoolSpec {
                initial_balance: 100.0,
                wac,
                pass_through_coupon: coupon,
                wam,
                wala: parse_flag_usize(sub, "--wala", 0)?,
                start_month_of_year: 0,
                agency: AgencyType::Fnma,
                prepay_model: prepay,
                refi_spread: 0.014,
            };
            pool.validate().map_err(|e| e.to_string())?;
            let cfs = simulate_pool_path(&pool, &vec![refi; wam]).map_err(|e| e.to_string())?;
            let mut lines = vec![
                "month,cpr,smm,burnout,beg_bal,sched_prin,prepay_prin,interest,total_cf,end_bal"
                    .to_string(),
            ];
            for r in &cfs {
                lines.push(format!(
                    "{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8}",
                    r.month,
                    r.cpr,
                    r.smm,
                    r.burnout,
                    r.beginning_balance,
                    r.scheduled_principal,
                    r.prepay_principal,
                    r.interest,
                    r.total_cashflow,
                    r.ending_balance
                ));
            }
            let csv = lines.join("\n") + "\n";
            if let Some(p) = out_path {
                fs::write(p, csv).map_err(|e| e.to_string())?;
            } else {
                print!("{csv}");
            }
            Ok(())
        }
        _ => Err(usage().to_string()),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        process::exit(1);
    }
}

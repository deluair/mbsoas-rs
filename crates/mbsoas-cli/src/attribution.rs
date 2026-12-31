//! Model spread sensitivity to observed changes in Treasury zero yields.
use crate::History;
use nalgebra::{DMatrix, DVector};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn se(scores: &DMatrix<f64>) -> Vec<f64> {
    scores.row_iter().map(|row| row.norm()).collect()
}

/// Regress monthly OAS changes on changes in 1Y, 10Y and 30Y yields (all bp).
/// Reject underidentified sensitivities rather than assigning arbitrary betas.
pub fn attribution(
    history: &History,
    spreads: &BTreeMap<String, f64>,
    lags: usize,
) -> Result<Value, String> {
    let mut series = Vec::new();
    let mut prior = None;
    for (day, &oas) in spreads {
        let curve = history
            .get(day)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("missing curve on {day}"))?;
        let year = day[..4].parse::<usize>().map_err(|e| e.to_string())?;
        let month = year * 12 + day[5..7].parse::<usize>().map_err(|e| e.to_string())?;
        if prior.is_some_and(|prev| month != prev + 1) || !oas.is_finite() {
            return Err("expected consecutive monthly observations with finite spreads".into());
        }
        prior = Some(month);
        series.push((year, oas, [1., 10., 30.].map(|t| curve.zero_rate(t) * 1e4)));
    }
    let n = series.len().saturating_sub(1);
    const K: usize = 4;
    if n <= K || lags >= n {
        return Err("insufficient monthly changes or excessive HAC lag".into());
    }
    let x = DMatrix::from_fn(n, K, |i, j| {
        if j == 0 {
            1.
        } else {
            series[i + 1].2[j - 1] - series[i].2[j - 1]
        }
    });
    let y = DVector::from_fn(n, |i, _| series[i + 1].1 - series[i].1);
    if !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return Err("non-finite change".into());
    }
    let svd = x.clone().svd(true, true);
    let tol = svd.singular_values[0] * n as f64 * f64::EPSILON;
    let rank = svd.rank(tol);
    if rank < K {
        return Err(format!("rank-deficient curve changes: rank {rank} of {K}"));
    }
    let condition = svd.singular_values[0] / svd.singular_values[K - 1];
    let pinv = svd.pseudo_inverse(tol).map_err(str::to_string)?;
    let beta = &pinv * &y;
    let errors = &y - &x * &beta;
    let leverage = DVector::from_fn(n, |i, _| x.row(i).transpose().dot(&pinv.column(i)));
    if leverage.max() >= 1. - 1e-12 {
        return Err("unit leverage prevents HC2/HC3 inference".into());
    }
    let scores = |power: f64| {
        DMatrix::from_fn(K, n, |j, i| {
            pinv[(j, i)] * errors[i] / (1. - leverage[i]).powf(power)
        })
    };
    let s = scores(0.);
    let hc1 = &s * (n as f64 / (n - K) as f64).sqrt();
    let mut hac = &s * s.transpose();
    for lag in 1..=lags {
        let cross = s.columns(lag, n - lag) * s.columns(0, n - lag).transpose();
        hac += (&cross + cross.transpose()) * (1. - lag as f64 / (lags + 1) as f64);
    }
    let groups: Vec<_> = series[1..].chunk_by(|a, b| a.0 == b.0).collect();
    let g = groups.len();
    if g < 2 {
        return Err("at least two calendar-year clusters required".into());
    }
    let mut raw = DMatrix::zeros(K, g);
    let mut cr2 = DMatrix::zeros(K, g);
    let mut cr3 = DMatrix::zeros(K, g);
    let mut start = 0;
    for (j, group) in groups.iter().enumerate() {
        let len = group.len();
        let p = pinv.columns(start, len);
        let e = errors.rows(start, len);
        let residualizer = DMatrix::identity(len, len) - x.rows(start, len) * p;
        let eig = residualizer.symmetric_eigen();
        if eig.eigenvalues.min() <= 1e-12 {
            return Err("singular leave-year-out design".into());
        }
        let q = &eig.eigenvectors;
        let rotated = q.transpose() * e;
        let adjusted =
            |power: f64| p * q * rotated.component_div(&eig.eigenvalues.map(|v| v.powf(power)));
        raw.set_column(j, &(p * e));
        cr2.set_column(j, &adjusted(0.5));
        cr3.set_column(j, &adjusted(1.));
        start += len;
    }
    let cr1 = &raw * (g as f64 / (g - 1) as f64).sqrt();
    // With fixed X, refitting on fitted values plus signed residuals gives
    // exactly beta + X^+ diag(signs) e. One sign per calendar year.
    const DRAWS: usize = 999;
    let mut rng = SmallRng::seed_from_u64(42);
    let signs = DMatrix::from_fn(
        g,
        DRAWS,
        |_, _| if rng.random::<bool>() { 1.0 } else { -1.0 },
    );
    let bootstrap = raw * signs;
    let boot_se: Vec<_> = bootstrap
        .row_iter()
        .map(|r| (r.variance() * DRAWS as f64 / (DRAWS - 1) as f64).sqrt())
        .collect();
    let total = y.variance() * n as f64;
    let r2 = if total > 0.0 {
        Some(1. - errors.norm_squared() / total)
    } else {
        None
    };
    Ok(json!({
        "terms":["intercept","1Y","10Y","30Y"],"changes":n,"rank":rank,"condition":condition,
        "max_leverage":leverage.max(),"r_squared":r2,"year_clusters":g,"hac_lags":lags,
        "wild_cluster_draws":DRAWS,"seed":42,"coefficients":beta.as_slice(),
        "standard_errors":{"HC0":se(&s),"HC1":se(&hc1),"HC2":se(&scores(0.5)),"HC3":se(&scores(1.)),
            "CRV1":se(&cr1),"CRV2":se(&cr2),"CRV3":se(&cr3),
            "HAC":hac.diagonal().map(f64::sqrt).as_slice(),"wild_cluster":boot_se}
    }))
}

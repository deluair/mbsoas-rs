//! In-process month-end pricing. Export identical untimed HW rates for the references.
#![forbid(unsafe_code)]
use mbsoas_core::{
    simulate_rate_paths, valuation::project_with_delay, AgencyType, HayreParams, HullWhite1F,
    McConfig, PoolSpec, PrepayModel, RateModel, RatePaths,
};
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const PATHS: usize = 256;
const MONTHS: usize = 360;
const DY: f64 = 0.01;
const PRICE: f64 = 101.5;

struct Month {
    pool: PoolSpec,
    scenarios: Vec<(Vec<f64>, RatePaths)>,
}

fn price(month: &Month) -> mbsoas_core::Result<[f64; 10]> {
    let project = |i: usize| {
        let (delay, paths) = &month.scenarios[i];
        project_with_delay(&month.pool, paths, delay)
    };
    let base = project(0)?;
    let spread = base.spread(PRICE)?;
    let pv = base.price_at_oas(spread);
    let up = project(1)?.price_at_oas(spread);
    let down = project(2)?.price_at_oas(spread);
    Ok([
        base.price_at_oas(0.),
        spread * 1e4,
        pv,
        up,
        down,
        (down - up) / (2. * DY * pv),
        ((up - pv) + (down - pv)) / (DY * DY * pv),
        base.wal_years,
        base.mean_cpr,
        base.mean_burnout,
    ])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let workers = args[3].parse::<usize>()?;
    let history = mbsoas_cli::read_history(Path::new(&args[1]))?;
    let mut ends = BTreeMap::new();
    for (d, curve) in &history {
        if let Some(c) = curve {
            ends.insert(&d[..7], (d, c));
        }
    }
    let mut export = BufWriter::new(File::create(&args[2])?);
    let mut book = Vec::new();
    let mut dates = Vec::new();
    let cfg = McConfig {
        n_paths: PATHS,
        n_threads: 1,
        antithetic: true,
        use_sobol: true,
        seed: 42,
    };
    let model = RateModel::HullWhite(HullWhite1F {
        mean_reversion: 0.05,
        sigma: 0.012,
    });
    for (d, base) in ends.into_values() {
        dates.push(d.clone());
        let start = d[5..7].parse::<usize>()? % 12;
        let pool = PoolSpec {
            initial_balance: 100.,
            wac: 0.065,
            pass_through_coupon: 0.06,
            wam: MONTHS,
            wala: 0,
            start_month_of_year: start,
            agency: AgencyType::Fnma,
            prepay_model: PrepayModel::HayreSCurve(HayreParams::default()),
            refi_spread: 0.014,
        };
        export.write_all(&(start as f64).to_le_bytes())?;
        let mut scenarios = Vec::new();
        for shift in [0., DY, -DY] {
            let curve = base.shift_parallel(shift);
            let mut paths = simulate_rate_paths(&curve, model, MONTHS, &cfg)?;
            paths.short_rates = Vec::new();
            let mut delay = Vec::with_capacity(MONTHS);
            for m in 1..=MONTHS {
                let t = m as f64 / 12.;
                let df =
                    curve.discount_factor(t + pool.agency.delay_years()) / curve.discount_factor(t);
                delay.push(df);
                export.write_all(&df.to_le_bytes())?;
            }
            for x in paths.refi_bench_rates.iter().chain(&paths.cum_short_rates) {
                export.write_all(&x.to_le_bytes())?;
            }
            scenarios.push((delay, paths));
        }
        book.push(Month { pool, scenarios });
    }
    export.flush()?;
    let mut results = vec![[0.; 10]; book.len()];

    let mut times = Vec::new();
    for run in 0..10 {
        let t = Instant::now();
        let batches = std::sync::Mutex::new(book.chunks(2).zip(results.chunks_mut(2)));
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let batch = batches.lock().expect("batch queue poisoned").next();
                    let Some((rows, out)) = batch else { break };
                    for (row, slot) in rows.iter().zip(out) {
                        *slot = price(row).expect("historical valuation failed");
                    }
                });
            }
        });
        black_box(&results);
        let elapsed = t.elapsed().as_secs_f64() * 1000.;
        if run > 0 {
            times.push(elapsed);
        }
    }
    let spreads = dates
        .iter()
        .cloned()
        .zip(results.iter().map(|row| row[1]))
        .collect();
    let fit = mbsoas_cli::attribution(&history, &spreads, 6)?;
    println!(
        "{}",
        serde_json::json!({"times_ms":times,"values":results,"attribution":fit,"dates":dates})
    );
    Ok(())
}

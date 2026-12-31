//! `MBSOAS01` binary fixture parser and multi-threaded Pure Rust path-dependent
//! prepayment, Brent OAS, OAD, OAC, and WAL evaluator.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{MbsError, Result};
use crate::valuation::brent_solve;

/// Magic 8-byte header identifier for `MBSOAS01` binary fixtures.
pub const MBSOAS_MAGIC: &[u8; 8] = b"MBSOAS01";
const HEADER_BYTES: usize = 128;
const CPR_CAP: f64 = 0.90;

/// Parsed `MBSOAS01` binary benchmark/parity fixture.
#[derive(Debug, Clone)]
pub struct MbsoasBinaryDataset {
    /// Number of Monte Carlo rate paths.
    pub n_paths: usize,
    /// Number of monthly steps (`1..=360`).
    pub n_months: usize,
    /// Reserved flags field (0 = Hayre S-curve + Burnout + Seasoning + Seasonality).
    pub flags: u64,
    /// Initial pool principal balance (typically `100.0`).
    pub initial_balance: f64,
    /// Gross Weighted Average Coupon (decimal).
    pub wac: f64,
    /// Net pass-through investor coupon (decimal).
    pub pass_through_coupon: f64,
    /// Target market dirty price for OAS root-finding.
    pub market_price: f64,
    /// Agency effective delay in years (`(stated_delay - 30) / 365`).
    pub delay_years: f64,
    /// Floor turnover CPR.
    pub cpr_min: f64,
    /// Ceiling refinancing CPR.
    pub cpr_max: f64,
    /// Hayre S-curve slope on `(WAC - refi_rate - refi_thresh)`.
    pub refi_slope: f64,
    /// Refinancing threshold (decimal).
    pub refi_thresh: f64,
    /// Minimum burnout multiplier floor.
    pub burn_floor: f64,
    /// Exponential burnout decay rate.
    pub burn_decay: f64,
    /// Parallel yield-curve bump size in decimal (`0.0025` = 25 bps).
    pub dy_shift: f64,
    /// Monthly seasoning age ramp `[n_months]`.
    pub age_ramp: Vec<f64>,
    /// Monthly turnover seasonality multipliers `[n_months]`.
    pub seasonality: Vec<f64>,
    /// Monthly scheduled level-pay payment rate `[n_months]`.
    pub sched_pmt_rate: Vec<f64>,
    /// Monthly investor cashflow payment time in years `[n_months]`.
    pub t_pay: Vec<f64>,
    /// SoA monthly short rates `[month * n_paths + path]`.
    pub r_short: Vec<f64>,
    /// SoA monthly benchmark mortgage refinancing rates `[month * n_paths + path]`.
    pub refi_rate: Vec<f64>,
}

/// Numerical summary metrics emitted by `bench-bin`, C `-O3`, and Silicon ARM64+NEON.
#[derive(Debug, Clone, PartialEq)]
pub struct MbsoasBenchResult {
    /// Zero-OAS base Monte Carlo PV.
    pub base_pv_0: f64,
    /// Base MC PV evaluated at solved OAS (equals `market_price`).
    pub price_at_oas: f64,
    /// Solved Option-Adjusted Spread in basis points.
    pub oas_bps: f64,
    /// Parallel `+dy_shift` curve-bumped PV at OAS.
    pub price_up: f64,
    /// Parallel `-dy_shift` curve-bumped PV at OAS.
    pub price_dn: f64,
    /// Effective Option-Adjusted Duration.
    pub oad: f64,
    /// Effective Option-Adjusted Convexity.
    pub oac: f64,
    /// Weighted Average Life in years.
    pub wal: f64,
    /// Mean annualized CPR across months and paths.
    pub mean_cpr: f64,
    /// Mean burnout multiplier across months and paths.
    pub mean_burnout: f64,
}

fn read_u64(buf: &[u8], off: usize) -> Result<u64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| MbsError::BinaryFormatError("truncated u64 header field".to_string()))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

fn read_f64(buf: &[u8], off: usize) -> Result<f64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| MbsError::BinaryFormatError("truncated f64 header field".to_string()))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    let v = f64::from_le_bytes(arr);
    if !v.is_finite() {
        return Err(MbsError::BinaryFormatError(
            "non-finite f64 in MBSOAS01 header".to_string(),
        ));
    }
    Ok(v)
}

fn read_f64_vec(buf: &[u8], off: &mut usize, count: usize) -> Result<Vec<f64>> {
    let byte_len = count
        .checked_mul(8)
        .ok_or_else(|| MbsError::BinaryFormatError("size overflow".to_string()))?;
    let end = off
        .checked_add(byte_len)
        .ok_or_else(|| MbsError::BinaryFormatError("offset overflow".to_string()))?;
    let slice = buf.get(*off..end).ok_or_else(|| {
        MbsError::BinaryFormatError("unexpected EOF in MBSOAS01 payload".to_string())
    })?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.chunks_exact(8) {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(chunk);
        let v = f64::from_le_bytes(arr);
        if !v.is_finite() {
            return Err(MbsError::BinaryFormatError(
                "non-finite f64 value in MBSOAS01 payload".to_string(),
            ));
        }
        out.push(v);
    }
    *off = end;
    Ok(out)
}

impl MbsoasBinaryDataset {
    /// Load and strictly validate an `MBSOAS01` binary file from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)?;
        Self::from_bytes(&raw)
    }

    /// Parse and validate an `MBSOAS01` payload from an in-memory byte slice.
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        if raw.len() < HEADER_BYTES {
            return Err(MbsError::BinaryFormatError(
                "file smaller than 128-byte MBSOAS01 header".to_string(),
            ));
        }
        if &raw[0..8] != MBSOAS_MAGIC {
            return Err(MbsError::BinaryFormatError(
                "invalid magic bytes (expected MBSOAS01)".to_string(),
            ));
        }

        let n_paths = read_u64(raw, 8)? as usize;
        let n_months = read_u64(raw, 16)? as usize;
        let flags = read_u64(raw, 24)?;

        if n_paths == 0 {
            return Err(MbsError::BinaryFormatError(
                "n_paths must be >= 1".to_string(),
            ));
        }
        if n_months == 0 || n_months > 360 {
            return Err(MbsError::BinaryFormatError(
                "n_months must be in 1..=360".to_string(),
            ));
        }

        let initial_balance = read_f64(raw, 32)?;
        let wac = read_f64(raw, 40)?;
        let pass_through_coupon = read_f64(raw, 48)?;
        let market_price = read_f64(raw, 56)?;
        let delay_years = read_f64(raw, 64)?;
        let cpr_min = read_f64(raw, 72)?;
        let cpr_max = read_f64(raw, 80)?;
        let refi_slope = read_f64(raw, 88)?;
        let refi_thresh = read_f64(raw, 96)?;
        let burn_floor = read_f64(raw, 104)?;
        let burn_decay = read_f64(raw, 112)?;
        let dy_shift = read_f64(raw, 120)?;

        if initial_balance <= 0.0 || market_price <= 0.0 || dy_shift <= 0.0 {
            return Err(MbsError::BinaryFormatError(
                "initial_balance, market_price, and dy_shift must be positive".to_string(),
            ));
        }

        let path_elems = n_months
            .checked_mul(n_paths)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                MbsError::BinaryFormatError("n_paths * n_months overflow".to_string())
            })?;
        let expected_elems = n_months
            .checked_mul(4)
            .and_then(|v| v.checked_add(path_elems))
            .ok_or_else(|| MbsError::BinaryFormatError("element count overflow".to_string()))?;
        let expected_bytes = expected_elems
            .checked_mul(8)
            .and_then(|v| v.checked_add(HEADER_BYTES))
            .ok_or_else(|| MbsError::BinaryFormatError("byte length overflow".to_string()))?;
        if raw.len() != expected_bytes {
            return Err(MbsError::BinaryFormatError(format!(
                "file size mismatch: got {} bytes, expected {expected_bytes}",
                raw.len()
            )));
        }

        let mut off = HEADER_BYTES;
        let age_ramp = read_f64_vec(raw, &mut off, n_months)?;
        let seasonality = read_f64_vec(raw, &mut off, n_months)?;
        let sched_pmt_rate = read_f64_vec(raw, &mut off, n_months)?;
        let t_pay = read_f64_vec(raw, &mut off, n_months)?;
        let r_short = read_f64_vec(raw, &mut off, n_months * n_paths)?;
        let refi_rate = read_f64_vec(raw, &mut off, n_months * n_paths)?;

        Ok(Self {
            n_paths,
            n_months,
            flags,
            initial_balance,
            wac,
            pass_through_coupon,
            market_price,
            delay_years,
            cpr_min,
            cpr_max,
            refi_slope,
            refi_thresh,
            burn_floor,
            burn_decay,
            dy_shift,
            age_ramp,
            seasonality,
            sched_pmt_rate,
            t_pay,
            r_short,
            refi_rate,
        })
    }

    /// Evaluate the full path-dependent prepayment, OAS, OAD, OAC, and WAL pipeline
    /// across all paths using multi-threaded `std::thread::scope` parallelism.
    pub fn evaluate(&self, requested_threads: usize) -> Result<MbsoasBenchResult> {
        let n_paths = self.n_paths;
        let n_months = self.n_months;
        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let n_threads = if requested_threads == 0 {
            hw_threads
        } else {
            requested_threads
        }
        .max(1)
        .min(n_paths);

        let wac_m = self.wac / 12.0;
        let cpn_m = self.pass_through_coupon / 12.0;
        let inv12 = 1.0 / 12.0;
        let cpr_span = self.cpr_max - self.cpr_min;
        let burn_span = 1.0 - self.burn_floor;

        // Path-major scratch caches for fast parallel OAS evaluation without atomic contention.
        let mut cf_base = vec![0.0_f64; n_paths * n_months];
        let mut cum_r_base = vec![0.0_f64; n_paths * n_months];

        let mut chunk_stats = vec![(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); n_threads];
        let chunk_len = n_paths.div_ceil(n_threads);

        std::thread::scope(|scope| {
            let cf_chunks: Vec<&mut [f64]> = cf_base.chunks_mut(chunk_len * n_months).collect();
            let cr_chunks: Vec<&mut [f64]> = cum_r_base.chunks_mut(chunk_len * n_months).collect();

            for (tid, ((cf_c, cr_c), stat_slot)) in cf_chunks
                .into_iter()
                .zip(cr_chunks)
                .zip(chunk_stats.iter_mut())
                .enumerate()
            {
                let p_start = tid * chunk_len;
                let p_count = cf_c.len() / n_months;
                scope.spawn(move || {
                    let mut pv0_acc = 0.0_f64;
                    let mut wal_acc = 0.0_f64;
                    let mut cpr_acc = 0.0_f64;
                    let mut burn_acc = 0.0_f64;

                    for lp in 0..p_count {
                        let p = p_start + lp;
                        let out_off = lp * n_months;
                        let mut bal = self.initial_balance;
                        let mut cum_inc = 0.0_f64;
                        let mut cum_r = 0.0_f64;

                        for m in 0..n_months {
                            let in_idx = m * n_paths + p;
                            let r_s = self.r_short[in_idx];
                            let refi = self.refi_rate[in_idx];

                            let inc = self.wac - refi - self.refi_thresh;
                            let sig = 1.0 / (1.0 + (-self.refi_slope * inc).exp());
                            let ri = self.cpr_min + cpr_span * sig;
                            let burnout =
                                self.burn_floor + burn_span * (-self.burn_decay * cum_inc).exp();
                            let cpr = (ri * self.age_ramp[m] * burnout * self.seasonality[m])
                                .clamp(0.0, CPR_CAP);

                            let pos_inc = (self.wac - refi).max(0.0) * inv12;
                            cum_inc += pos_inc;

                            let smm = if m + 1 == n_months {
                                0.0
                            } else {
                                1.0 - (inv12 * (1.0 - cpr).ln()).exp()
                            };

                            let sched_pmt = bal * self.sched_pmt_rate[m];
                            let gross_int = bal * wac_m;
                            let sched_prin = (sched_pmt - gross_int).clamp(0.0, bal);
                            let prepay_prin = (bal - sched_prin).max(0.0) * smm;
                            let tot_prin = (sched_prin + prepay_prin).min(bal);
                            let cf = tot_prin + bal * cpn_m;
                            bal = (bal - tot_prin).max(0.0);

                            cum_r += r_s * inv12;
                            cf_c[out_off + m] = cf;
                            cr_c[out_off + m] = cum_r;

                            pv0_acc += cf * (-cum_r).exp();
                            wal_acc += tot_prin * self.t_pay[m];
                            cpr_acc += cpr;
                            burn_acc += burnout;
                        }
                    }
                    *stat_slot = (pv0_acc, wal_acc, cpr_acc, burn_acc);
                });
            }
        });

        let mut pv0_sum = 0.0;
        let mut wal_sum = 0.0;
        let mut cpr_sum = 0.0;
        let mut burn_sum = 0.0;
        for (a, b, c, d) in chunk_stats {
            pv0_sum += a;
            wal_sum += b;
            cpr_sum += c;
            burn_sum += d;
        }

        let base_pv_0 = pv0_sum / (n_paths as f64);
        let wal = wal_sum / (self.initial_balance * (n_paths as f64));
        let mean_cpr = cpr_sum / ((n_months * n_paths) as f64);
        let mean_burnout = burn_sum / ((n_months * n_paths) as f64);

        let price_base_fn = |oas: f64| -> f64 {
            let mut per_thread = vec![0.0_f64; n_threads];
            std::thread::scope(|scope| {
                let cf_chunks: Vec<&[f64]> = cf_base.chunks(chunk_len * n_months).collect();
                let cr_chunks: Vec<&[f64]> = cum_r_base.chunks(chunk_len * n_months).collect();
                for ((cf_c, cr_c), slot) in cf_chunks
                    .into_iter()
                    .zip(cr_chunks)
                    .zip(per_thread.iter_mut())
                {
                    scope.spawn(move || {
                        let p_count = cf_c.len() / n_months;
                        let mut acc = 0.0_f64;
                        for lp in 0..p_count {
                            let off = lp * n_months;
                            for m in 0..n_months {
                                acc +=
                                    cf_c[off + m] * (-(cr_c[off + m] + oas * self.t_pay[m])).exp();
                            }
                        }
                        *slot = acc;
                    });
                }
            });
            per_thread.iter().sum::<f64>() / (n_paths as f64)
        };

        let oas = brent_solve(
            |s| price_base_fn(s) - self.market_price,
            -0.20,
            0.30,
            1e-13,
            100,
        )?;
        let price_at_oas = price_base_fn(oas);

        // Parallel +dy and -dy sweeps (using base cum_r + (dy + oas)*t_pay)
        let eval_shifted = |shift: f64| -> f64 {
            let mut per_thread = vec![0.0_f64; n_threads];
            std::thread::scope(|scope| {
                let cr_chunks: Vec<&[f64]> = cum_r_base.chunks(chunk_len * n_months).collect();
                for (tid, (cr_c, slot)) in
                    cr_chunks.into_iter().zip(per_thread.iter_mut()).enumerate()
                {
                    let p_start = tid * chunk_len;
                    scope.spawn(move || {
                        let p_count = cr_c.len() / n_months;
                        let mut acc = 0.0_f64;
                        for lp in 0..p_count {
                            let p = p_start + lp;
                            let off = lp * n_months;
                            let mut bal = self.initial_balance;
                            let mut cum_inc = 0.0_f64;
                            for m in 0..n_months {
                                let in_idx = m * n_paths + p;
                                let refi = self.refi_rate[in_idx] + shift;

                                let inc = self.wac - refi - self.refi_thresh;
                                let sig = 1.0 / (1.0 + (-self.refi_slope * inc).exp());
                                let ri = self.cpr_min + cpr_span * sig;
                                let burnout = self.burn_floor
                                    + burn_span * (-self.burn_decay * cum_inc).exp();
                                let cpr = (ri * self.age_ramp[m] * burnout * self.seasonality[m])
                                    .clamp(0.0, CPR_CAP);

                                let pos_inc = (self.wac - refi).max(0.0) * inv12;
                                cum_inc += pos_inc;

                                let smm = if m + 1 == n_months {
                                    0.0
                                } else {
                                    1.0 - (inv12 * (1.0 - cpr).ln()).exp()
                                };

                                let sched_pmt = bal * self.sched_pmt_rate[m];
                                let gross_int = bal * wac_m;
                                let sched_prin = (sched_pmt - gross_int).clamp(0.0, bal);
                                let prepay_prin = (bal - sched_prin).max(0.0) * smm;
                                let tot_prin = (sched_prin + prepay_prin).min(bal);
                                let cf = tot_prin + bal * cpn_m;
                                bal = (bal - tot_prin).max(0.0);

                                let disc_exp = cr_c[off + m] + (shift + oas) * self.t_pay[m];
                                acc += cf * (-disc_exp).exp();
                            }
                        }
                        *slot = acc;
                    });
                }
            });
            per_thread.iter().sum::<f64>() / (n_paths as f64)
        };

        let price_up = eval_shifted(self.dy_shift);
        let price_dn = eval_shifted(-self.dy_shift);
        let oad = (price_dn - price_up) / (2.0 * price_at_oas * self.dy_shift);
        let oac = (price_dn + price_up - 2.0 * price_at_oas)
            / (price_at_oas * self.dy_shift * self.dy_shift);

        Ok(MbsoasBenchResult {
            base_pv_0,
            price_at_oas,
            oas_bps: oas * 1e4,
            price_up,
            price_dn,
            oad,
            oac,
            wal,
            mean_cpr,
            mean_burnout,
        })
    }
}

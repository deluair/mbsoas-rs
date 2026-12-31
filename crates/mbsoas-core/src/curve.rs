//! Zero-coupon yield curves, forward rates, par yields, and bucketed key-rate shifts.

use crate::error::{MbsError, Result};

/// Standard 10 key-rate tenors in years (`3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y`).
pub const KRD_TENORS: [f64; 10] = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0];

/// Human-readable labels for the 10 key-rate tenors.
pub const KRD_LABELS: [&str; 10] = [
    "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y",
];

/// Continuous zero-rate yield curve with piecewise-linear zero-rate interpolation
/// and flat extrapolation outside `[tenors[0], tenors[last]]`.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldCurve {
    tenors: Vec<f64>,
    zero_rates: Vec<f64>,
}

impl YieldCurve {
    /// Construct a yield curve from strictly increasing positive tenors (years)
    /// and continuous zero rates (decimal, e.g. `0.045` for `4.5%`).
    pub fn new(tenors: Vec<f64>, zero_rates: Vec<f64>) -> Result<Self> {
        if tenors.is_empty() || tenors.len() != zero_rates.len() {
            return Err(MbsError::InvalidInput(
                "tenors and zero_rates must be non-empty and have equal length".to_string(),
            ));
        }
        for i in 0..tenors.len() {
            if !tenors[i].is_finite() || tenors[i] <= 0.0 {
                return Err(MbsError::InvalidInput(
                    "curve tenors must be finite and strictly positive".to_string(),
                ));
            }
            if !zero_rates[i].is_finite() {
                return Err(MbsError::InvalidInput(
                    "curve zero_rates must be finite".to_string(),
                ));
            }
            if i > 0 && tenors[i] <= tenors[i - 1] {
                return Err(MbsError::InvalidInput(
                    "curve tenors must be strictly increasing".to_string(),
                ));
            }
        }
        Ok(Self { tenors, zero_rates })
    }

    /// Construct a flat continuous zero-rate curve across standard key-rate tenors.
    pub fn flat(rate: f64) -> Result<Self> {
        Self::new(KRD_TENORS.to_vec(), vec![rate; KRD_TENORS.len()])
    }

    /// Reference tenors in years.
    pub fn tenors(&self) -> &[f64] {
        &self.tenors
    }

    /// Continuous zero rates at reference tenors.
    pub fn zero_rates(&self) -> &[f64] {
        &self.zero_rates
    }

    /// Interpolated continuous zero rate `z(t)` at maturity `t` (years).
    pub fn zero_rate(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        if t <= self.tenors[0] {
            return self.zero_rates[0];
        }
        let last = self.tenors.len() - 1;
        if t >= self.tenors[last] {
            return self.zero_rates[last];
        }
        let idx = self.tenors.partition_point(|&x| x < t);
        let t0 = self.tenors[idx - 1];
        let t1 = self.tenors[idx];
        let r0 = self.zero_rates[idx - 1];
        let r1 = self.zero_rates[idx];
        let w = (t - t0) / (t1 - t0);
        r0 + w * (r1 - r0)
    }

    /// Continuous-compounding discount factor `P(0, t) = exp(-z(t) * t)`.
    pub fn discount_factor(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return 1.0;
        }
        (-self.zero_rate(t) * t).exp()
    }

    /// Instantaneous forward rate `f(0, t) = -d/dt ln P(0, t)` via centered finite difference.
    pub fn inst_forward(&self, t: f64) -> f64 {
        let eps = 1e-4;
        let t_lo = (t - eps).max(0.0);
        let t_hi = t + eps;
        let p_lo = self.discount_factor(t_lo).max(1e-300);
        let p_hi = self.discount_factor(t_hi).max(1e-300);
        (p_lo.ln() - p_hi.ln()) / (t_hi - t_lo)
    }

    /// Forward rate over `[t1, t2]` (simple annualized or continuous).
    pub fn forward_rate(&self, t1: f64, t2: f64) -> f64 {
        if t2 <= t1 {
            return self.inst_forward(t1);
        }
        (self.zero_rate(t2) * t2 - self.zero_rate(t1) * t1).exp_m1() / (t2 - t1)
    }

    /// Semiannual par swap / Treasury yield of maturity `maturity_years` starting at `t0`.
    pub fn par_rate(&self, t0: f64, maturity_years: f64) -> f64 {
        if !t0.is_finite() || !maturity_years.is_finite() || maturity_years <= 0.0 {
            return f64::NAN;
        }
        let n_semi = ((maturity_years * 2.0).round() as usize).max(1);
        let dt = 0.5;
        let p_start = self.discount_factor(t0).max(1e-300);
        let p_end = self.discount_factor(t0 + (n_semi as f64) * dt);
        let mut annuity = 0.0;
        for k in 1..=n_semi {
            annuity += dt * self.discount_factor(t0 + (k as f64) * dt);
        }
        if annuity <= 1e-15 {
            return self.zero_rate(t0 + maturity_years);
        }
        ((p_start - p_end) / annuity).max(1e-4)
    }

    /// Return a new curve shifted uniformly in parallel by `delta_rate` (decimal, e.g. `0.0025` for `+25 bps`).
    pub fn shift_parallel(&self, delta_rate: f64) -> Self {
        let shifted = self.zero_rates.iter().map(|&r| r + delta_rate).collect();
        Self {
            tenors: self.tenors.clone(),
            zero_rates: shifted,
        }
    }

    /// Return a new curve shifted by a partition-of-unity key-rate tent centered at `KRD_TENORS[bucket_idx]`.
    ///
    /// Because the 10 tent weights sum to `1.0` at every maturity `t`, summing the 10
    /// bucketed KRDs recovers the parallel OAD (up to small nonlinearity).
    pub fn shift_key_rate(&self, bucket_idx: usize, delta_rate: f64) -> Result<Self> {
        if bucket_idx >= KRD_TENORS.len() {
            return Err(MbsError::InvalidInput(format!(
                "key-rate bucket index {bucket_idx} out of range 0..{}",
                KRD_TENORS.len()
            )));
        }
        // Build a curve on the union of self.tenors and KRD_TENORS so every tent vertex is preserved.
        let mut grid: Vec<f64> = self.tenors.clone();
        grid.extend_from_slice(&KRD_TENORS);
        grid.sort_by(|a, b| a.total_cmp(b));
        grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let mut shifted_rates = Vec::with_capacity(grid.len());
        for &t in &grid {
            let base = self.zero_rate(t);
            let w = key_rate_tent_weight(bucket_idx, t);
            shifted_rates.push(base + delta_rate * w);
        }
        Self::new(grid, shifted_rates)
    }
}

/// Partition-of-unity linear tent weight for key-rate bucket `idx` at maturity `t`.
pub fn key_rate_tent_weight(idx: usize, t: f64) -> f64 {
    let center = KRD_TENORS[idx];
    if idx == 0 {
        if t <= center {
            1.0
        } else if t >= KRD_TENORS[1] {
            0.0
        } else {
            (KRD_TENORS[1] - t) / (KRD_TENORS[1] - center)
        }
    } else if idx == KRD_TENORS.len() - 1 {
        let prev = KRD_TENORS[idx - 1];
        if t >= center {
            1.0
        } else if t <= prev {
            0.0
        } else {
            (t - prev) / (center - prev)
        }
    } else {
        let prev = KRD_TENORS[idx - 1];
        let next = KRD_TENORS[idx + 1];
        if t <= prev || t >= next {
            0.0
        } else if t <= center {
            (t - prev) / (center - prev)
        } else {
            (next - t) / (next - center)
        }
    }
}

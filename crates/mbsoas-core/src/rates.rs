//! Stochastic short-rate and forward-rate Monte Carlo engines (1-Factor Hull-White and
//! LIBOR Market Model) with Sobol QMC, antithetic variates, and `std::thread::scope` parallelism.

use crate::curve::YieldCurve;
use crate::error::{MbsError, Result};

/// Standard normal inverse CDF using Acklam's rational approximation.
pub fn norm_inv_cdf(p_in: f64) -> f64 {
    let p = p_in.clamp(1e-15, 1.0 - 1e-15);

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Deterministic Xoshiro256++ PRNG for Monte Carlo simulation.
#[derive(Debug, Clone)]
struct Xoshiro256Pp {
    s: [u64; 4],
}

impl Xoshiro256Pp {
    fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    fn next_u64(&mut self) -> u64 {
        let res = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        res
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Generate low-discrepancy Sobol direction numbers (32-bit) for `dim` dimensions.
pub struct SobolSequence {
    dim: usize,
    dirs: Vec<[u32; 32]>,
}

impl SobolSequence {
    /// Construct a Sobol sequence generator for `dim` dimensions (`1..=1111`).
    pub fn new(dim: usize) -> Result<Self> {
        if dim == 0 || dim > 1111 {
            return Err(MbsError::InvalidInput(
                "Sobol dimension must be in 1..=1111".to_string(),
            ));
        }
        let mut dirs = Vec::with_capacity(dim);
        // Dimension 0: standard Van der Corput base-2.
        let mut d0 = [0u32; 32];
        for (bit, slot) in d0.iter_mut().enumerate() {
            *slot = 1u32 << (31 - bit);
        }
        dirs.push(d0);

        if dim > 1 {
            let polys = primitive_polynomials_gf2(dim - 1);
            if polys.len() < dim - 1 {
                return Err(MbsError::InvalidInput(format!(
                    "insufficient GF(2) primitive polynomials for dim={dim}"
                )));
            }
            let mut init = Xoshiro256Pp::from_seed(0);
            for (deg, poly_mask) in polys {
                let mut v = [0u32; 32];
                for (i, slot) in v.iter_mut().enumerate().take(deg) {
                    // Varied odd initial direction integers 1 <= m_i < 2^(i+1) to prevent
                    // small-N high-dimensional correlation collapse across dimensions.
                    let limit = 1u32 << i;
                    let h = (init.next_u64() >> 32) as u32;
                    let m_i = ((h % limit) * 2) + 1;
                    *slot = m_i << (31 - i);
                }
                for i in deg..32 {
                    let mut acc = v[i - deg] ^ (v[i - deg] >> deg);
                    for k in 1..deg {
                        if ((poly_mask >> (deg - k)) & 1) != 0 {
                            acc ^= v[i - k];
                        }
                    }
                    v[i] = acc;
                }
                dirs.push(v);
            }
        }

        Ok(Self { dim, dirs })
    }

    /// Evaluate point `index` (`1`-based recommended to skip origin) across all dimensions in `(0, 1)`.
    pub fn point_into(&self, index: u32, out: &mut [f64]) {
        let g = index ^ (index >> 1);
        for (d, slot) in out.iter_mut().enumerate().take(self.dim) {
            let mut acc = 0u32;
            let mut x = g;
            let mut bit = 0usize;
            while x != 0 && bit < 32 {
                if (x & 1) != 0 {
                    acc ^= self.dirs[d][bit];
                }
                x >>= 1;
                bit += 1;
            }
            *slot = ((acc as f64) + 0.5) / 4_294_967_296.0;
        }
    }
}

/// Enumerate primitive polynomials over GF(2) (returns `(degree, coeff_mask)`).
fn primitive_polynomials_gf2(count: usize) -> Vec<(usize, u32)> {
    let mut out = Vec::with_capacity(count);
    for deg in 1u32..=13 {
        let order = (1u32 << deg) - 1;
        let max_inner = 1u32 << (deg - 1);
        for inner in 0..max_inner {
            let poly = (1u32 << deg) | (inner << 1) | 1;
            if is_primitive_gf2(poly, deg, order) {
                out.push((deg as usize, poly));
                if out.len() == count {
                    return out;
                }
            }
        }
    }
    out
}

fn is_primitive_gf2(poly: u32, deg: u32, order: u32) -> bool {
    if deg == 1 {
        return poly == 0b11;
    }
    // Verify x^order == 1 mod poly and x^(order/p) != 1 mod poly for prime divisors p of order.
    if gf2_pow_x(order, poly, deg) != 1 {
        return false;
    }
    let mut rem = order;
    let mut p = 2u32;
    while p * p <= rem {
        if rem.is_multiple_of(p) {
            if gf2_pow_x(order / p, poly, deg) == 1 {
                return false;
            }
            while rem.is_multiple_of(p) {
                rem /= p;
            }
        }
        p += 1;
    }
    if rem > 1 && gf2_pow_x(order / rem, poly, deg) == 1 {
        return false;
    }
    true
}

fn gf2_pow_x(mut exp: u32, poly: u32, deg: u32) -> u32 {
    let mut res = 1u32;
    let mut base = 2u32; // x
    while exp > 0 {
        if (exp & 1) != 0 {
            res = gf2_mul_mod(res, base, poly, deg);
        }
        base = gf2_mul_mod(base, base, poly, deg);
        exp >>= 1;
    }
    res
}

fn gf2_mul_mod(a: u32, mut b: u32, poly: u32, deg: u32) -> u32 {
    let mut acc = 0u32;
    let top_bit = 1u32 << deg;
    let mut x = a;
    while b != 0 {
        if (b & 1) != 0 {
            acc ^= x;
        }
        x <<= 1;
        if (x & top_bit) != 0 {
            x ^= poly;
        }
        b >>= 1;
    }
    acc
}

/// Parameters for 1-Factor Hull-White short-rate model `dr_t = (theta(t) - a r_t) dt + sigma dW_t`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhite1F {
    /// Mean reversion speed `a > 0` (e.g., `0.05`).
    pub mean_reversion: f64,
    /// Annual short-rate volatility `sigma > 0` (e.g., `0.012` = 120 bps).
    pub sigma: f64,
}

impl HullWhite1F {
    /// Validate Hull-White parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.mean_reversion.is_finite() || self.mean_reversion <= 1e-6 {
            return Err(MbsError::InvalidInput(
                "Hull-White mean_reversion must be > 1e-6".to_string(),
            ));
        }
        if !self.sigma.is_finite() || self.sigma < 0.0 {
            return Err(MbsError::InvalidInput(
                "Hull-White sigma must be non-negative".to_string(),
            ));
        }
        Ok(())
    }

    /// Closed-form Hull-White `B(t, T) = (1 - exp(-a (T - t))) / a`.
    pub fn b_coeff(&self, t: f64, big_t: f64) -> f64 {
        let tau = (big_t - t).max(0.0);
        let a = self.mean_reversion;
        (-(-a * tau).exp_m1()) / a
    }

    /// Deterministic curve-fitting shift `alpha(t) = f(0, t) + (sigma^2 / (2 a^2)) * (1 - exp(-a t))^2`.
    pub fn alpha(&self, curve: &YieldCurve, t: f64) -> f64 {
        let a = self.mean_reversion;
        let s = self.sigma;
        let e = -(-a * t).exp_m1();
        curve.inst_forward(t) + (s * s / (2.0 * a * a)) * e * e
    }

    /// Analytical zero-coupon bond price `P(t, T | r_t) = A(t, T) * exp(-B(t, T) * r_t)`
    /// matching initial yield curve `curve` exactly.
    pub fn discount_bond(&self, curve: &YieldCurve, t: f64, big_t: f64, r_t: f64) -> f64 {
        if big_t <= t {
            return 1.0;
        }
        let p0_t = curve.discount_factor(t).max(1e-300);
        let p0_big_t = curve.discount_factor(big_t).max(1e-300);
        let f0_t = curve.inst_forward(t);
        let b = self.b_coeff(t, big_t);
        let a = self.mean_reversion;
        let s = self.sigma;
        let var_adj = (s * s / (4.0 * a)) * (-(-2.0 * a * t).exp_m1()) * b * b;
        let ln_a = (p0_big_t / p0_t).ln() + b * f0_t - var_adj;
        (ln_a - b * r_t).exp()
    }

    /// Pathwise 10Y semiannual par swap / Treasury benchmark yield implied by `r_t` at time `t`.
    pub fn par_10y_rate(&self, curve: &YieldCurve, t: f64, r_t: f64) -> f64 {
        let mut annuity = 0.0;
        for k in 1..=20 {
            let mat = t + 0.5 * (k as f64);
            annuity += 0.5 * self.discount_bond(curve, t, mat, r_t);
        }
        let p_end = self.discount_bond(curve, t, t + 10.0, r_t);
        if annuity <= 1e-12 {
            return r_t.max(1e-4);
        }
        ((1.0 - p_end) / annuity).max(1e-4)
    }

    /// Verify trinomial-lattice curve calibration error across monthly nodes up to `n_months`.
    pub fn trinomial_calibration_max_err(&self, curve: &YieldCurve, n_months: usize) -> f64 {
        let dt = 1.0_f64 / 12.0;
        let a = self.mean_reversion;
        let s = self.sigma;
        let dr = s * (3.0 * dt).sqrt();
        if dr <= 1e-12 {
            return 0.0;
        }
        let j_max = ((0.184 / (a * dt)).ceil() as isize)
            .max(10)
            .min(n_months as isize + 1);
        let mut q = vec![0.0_f64; (2 * j_max + 1) as usize];
        q[j_max as usize] = 1.0;

        let mut max_err = 0.0_f64;
        let mut t = 0.0;
        for m in 1..=n_months {
            let mut sum_q_exp = 0.0;
            for j in -j_max..=j_max {
                let idx = (j + j_max) as usize;
                let x = (j as f64) * dr;
                sum_q_exp += q[idx] * (-x * dt).exp();
            }
            let p_target = curve.discount_factor(t + dt).max(1e-300);
            let alpha = (sum_q_exp / p_target).ln() / dt;

            let mut next_q = vec![0.0_f64; (2 * j_max + 1) as usize];
            for j in -j_max..=j_max {
                let idx = (j + j_max) as usize;
                if q[idx] == 0.0 {
                    continue;
                }
                let r_node = alpha + (j as f64) * dr;
                let disc = q[idx] * (-r_node * dt).exp();
                let aj = a * (j as f64) * dt;
                if j == j_max {
                    let pu = (7.0 / 6.0) + 0.5 * (aj * aj - 3.0 * aj);
                    let pm = -(1.0 / 3.0) - aj * aj + 2.0 * aj;
                    let pd = (1.0 / 6.0) + 0.5 * (aj * aj - aj);
                    next_q[(j + j_max) as usize] += disc * pu;
                    next_q[(j - 1 + j_max) as usize] += disc * pm;
                    next_q[(j - 2 + j_max) as usize] += disc * pd;
                } else if j == -j_max {
                    let pu = (1.0 / 6.0) + 0.5 * (aj * aj + aj);
                    let pm = -(1.0 / 3.0) - aj * aj - 2.0 * aj;
                    let pd = (7.0 / 6.0) + 0.5 * (aj * aj + 3.0 * aj);
                    next_q[(j + 2 + j_max) as usize] += disc * pu;
                    next_q[(j + 1 + j_max) as usize] += disc * pm;
                    next_q[(j + j_max) as usize] += disc * pd;
                } else {
                    let pu = (1.0 / 6.0) + 0.5 * (aj * aj - aj);
                    let pm = (2.0 / 3.0) - aj * aj;
                    let pd = (1.0 / 6.0) + 0.5 * (aj * aj + aj);
                    next_q[(j + 1 + j_max) as usize] += disc * pu;
                    next_q[(j + j_max) as usize] += disc * pm;
                    next_q[(j - 1 + j_max) as usize] += disc * pd;
                }
            }
            let p_model: f64 = next_q.iter().sum();
            let err = (p_model - p_target).abs();
            if err > max_err {
                max_err = err;
            }
            q = next_q;
            t = (m as f64) * dt;
        }
        max_err
    }
}

/// Parameters for lognormal LIBOR / Forward Market Model (LMM) with Rebonato volatility
/// `sigma_k(tau) = (a + b * tau) * exp(-c * tau) + d` and exponential correlation `exp(-beta * |t_i - t_j|)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LmmModel {
    /// Rebonato `a` parameter (short-end level offset).
    pub a: f64,
    /// Rebonato `b` parameter (hump slope).
    pub b: f64,
    /// Rebonato `c` parameter (exponential decay rate).
    pub c: f64,
    /// Rebonato `d` parameter (long-run asymptotic vol, e.g., `0.18`).
    pub d: f64,
    /// Correlation decay speed `beta >= 0` across forward maturities.
    pub corr_beta: f64,
    /// Number of anchor factors (`1..=16`, default `3`).
    pub n_factors: usize,
}

impl Default for LmmModel {
    fn default() -> Self {
        Self {
            a: -0.02,
            b: 0.28,
            c: 1.5,
            d: 0.18,
            corr_beta: 0.10,
            n_factors: 3,
        }
    }
}

impl LmmModel {
    /// Validate LMM parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.a.is_finite()
            || !self.b.is_finite()
            || !self.c.is_finite()
            || !self.d.is_finite()
            || self.c <= 0.0
            || self.d <= 0.0
        {
            return Err(MbsError::InvalidInput(
                "invalid LMM Rebonato parameters".to_string(),
            ));
        }
        if !self.corr_beta.is_finite() || self.corr_beta < 0.0 {
            return Err(MbsError::InvalidInput(
                "LMM corr_beta must be >= 0".to_string(),
            ));
        }
        if self.n_factors == 0 || self.n_factors > 16 {
            return Err(MbsError::InvalidInput(
                "LMM n_factors must be in 1..=16".to_string(),
            ));
        }
        Ok(())
    }

    /// Rebonato instantaneous volatility `sigma(tau)` for time-to-fixing `tau >= 0`.
    pub fn inst_vol(&self, tau: f64) -> f64 {
        ((self.a + self.b * tau) * (-self.c * tau).exp() + self.d).max(0.01)
    }

    /// Factor loadings `[n_rates x n_factors]` from normalized Nyström projection of exponential correlation.
    fn factor_loadings(&self, n_rates: usize) -> Vec<Vec<f64>> {
        let dt = 1.0 / 12.0;
        let k_fac = self.n_factors.min(n_rates).max(1);
        let mut loadings = vec![vec![0.0_f64; k_fac]; n_rates];
        if k_fac == 1 || self.corr_beta == 0.0 {
            for row in &mut loadings {
                row[0] = 1.0;
            }
            return loadings;
        }
        // Build reduced correlation on k_fac anchor points, invert, and project Nystrom-style,
        // then normalize each row to unit L2 norm so total forward variance is exact.
        let mut anchors = Vec::with_capacity(k_fac);
        for f in 0..k_fac {
            anchors.push(((f as f64) / ((k_fac - 1) as f64)) * ((n_rates - 1) as f64) * dt);
        }
        let mut corr_aa = vec![vec![0.0_f64; k_fac]; k_fac];
        for i in 0..k_fac {
            for j in 0..k_fac {
                corr_aa[i][j] = (-self.corr_beta * (anchors[i] - anchors[j]).abs()).exp();
            }
            corr_aa[i][i] += 1e-10;
        }
        // Cholesky L of corr_aa
        let mut chol = vec![vec![0.0_f64; k_fac]; k_fac];
        for i in 0..k_fac {
            for j in 0..=i {
                let mut s = corr_aa[i][j];
                for (c_im, c_jm) in chol[i].iter().zip(chol[j].iter()).take(j) {
                    s -= c_im * c_jm;
                }
                chol[i][j] = if i == j {
                    s.max(1e-12).sqrt()
                } else {
                    s / chol[j][j]
                };
            }
        }
        // For each rate r_i at t_i, solve L * w = c_{i, anchors}, then normalize ||w||_2 = 1.
        for (i, row_slot) in loadings.iter_mut().enumerate().take(n_rates) {
            let ti = (i as f64) * dt;
            let mut rhs = vec![0.0_f64; k_fac];
            for j in 0..k_fac {
                rhs[j] = (-self.corr_beta * (ti - anchors[j]).abs()).exp();
            }
            let mut w = vec![0.0_f64; k_fac];
            for r in 0..k_fac {
                let mut s = rhs[r];
                for m in 0..r {
                    s -= chol[r][m] * w[m];
                }
                w[r] = s / chol[r][r];
            }
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            for v in &mut w {
                *v /= norm;
            }
            *row_slot = w;
        }
        loadings
    }
}

/// Interest rate dynamics model choice for Monte Carlo simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateModel {
    /// 1-factor Hull-White curve-fitting short-rate model.
    HullWhite(HullWhite1F),
    /// Multi-factor lognormal LIBOR / Forward Market Model (LMM).
    Lmm(LmmModel),
}

/// Monte Carlo configuration for rate-path generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McConfig {
    /// Total number of simulated paths (even preferred for antithetic pairing).
    pub n_paths: usize,
    /// Use Sobol low-discrepancy QMC sequence (`true`) or Xoshiro256++ PRNG (`false`).
    pub use_sobol: bool,
    /// Pair paths with antithetic variates `-Z` (`true` recommended).
    pub antithetic: bool,
    /// Seed for Sobol digital shifts and pseudorandom draws.
    pub seed: u64,
    /// Worker thread count (`0` = auto-detect via `available_parallelism`).
    pub n_threads: usize,
}

impl Default for McConfig {
    fn default() -> Self {
        Self {
            n_paths: 1024,
            use_sobol: true,
            antithetic: true,
            seed: 42,
            n_threads: 0,
        }
    }
}

/// Simulated monthly interest-rate paths stored in Structure-of-Arrays (`[month * n_paths + path]`).
#[derive(Debug, Clone)]
pub struct RatePaths {
    /// Number of simulated paths.
    pub n_paths: usize,
    /// Number of monthly steps (`<= 360`).
    pub n_months: usize,
    /// Annualized short rate `r_t` over each month `[t * n_paths + p]`.
    pub short_rates: Vec<f64>,
    /// Negative log discount at month end `[t * n_paths + p]`.
    /// Hull-White integrates out the OU bridge between successive observations.
    pub cum_short_rates: Vec<f64>,
    /// Pathwise 10Y benchmark Treasury/swap yield `[t * n_paths + p]`.
    pub refi_bench_rates: Vec<f64>,
}

/// Generate `n_months` monthly stochastic rate paths under `model` calibrated to `curve`.
pub fn simulate_rate_paths(
    curve: &YieldCurve,
    model: RateModel,
    n_months: usize,
    cfg: &McConfig,
) -> Result<RatePaths> {
    if n_months == 0 || n_months > 360 {
        return Err(MbsError::InvalidInput(
            "n_months must be in 1..=360".to_string(),
        ));
    }
    if cfg.n_paths == 0 {
        return Err(MbsError::InvalidInput("n_paths must be >= 1".to_string()));
    }
    match model {
        RateModel::HullWhite(hw) => hw.validate()?,
        RateModel::Lmm(lmm) => lmm.validate()?,
    }

    let n_paths = cfg.n_paths;
    let total = n_months
        .checked_mul(n_paths)
        .filter(|&n| {
            n <= isize::MAX as usize / (16 * size_of::<f64>()) && n_paths <= u32::MAX as usize
        })
        .ok_or_else(|| MbsError::InvalidInput("path dimensions overflow".into()))?;
    let mut short_rates = vec![0.0_f64; total];
    let mut cum_short_rates = vec![0.0_f64; total];
    let mut refi_bench_rates = vec![0.0_f64; total];

    let dt = 1.0 / 12.0;
    let half_n = if cfg.antithetic {
        n_paths.div_ceil(2)
    } else {
        n_paths
    };

    // Precompute path-independent Hull-White constants or LMM initial curve / loadings.
    match model {
        RateModel::HullWhite(hw) => {
            let a = hw.mean_reversion;
            let s = hw.sigma;
            let decay = (-a * dt).exp();
            let std_x = if s > 0.0 {
                s * ((-(-2.0 * a * dt).exp_m1()) / (2.0 * a)).sqrt()
            } else {
                0.0
            };

            let mut alphas = Vec::with_capacity(n_months);
            let mut step_df_adj = Vec::with_capacity(n_months);
            let mut bonds = Vec::with_capacity(n_months);
            // Conditional mean of the OU integral given its two endpoints.
            // Bridge variance cancels against the deterministic curve fit.
            let bridge = (0.5 * a * dt).tanh() / a;
            let mut weight = 1.0;
            for m in 0..n_months {
                let t = (m as f64) * dt;
                alphas.push(hw.alpha(curve, t));
                let p0 = curve.discount_factor(t).max(1e-300);
                let p1 = curve.discount_factor(t + dt).max(1e-300);
                // Half the increment in variance of the accumulated conditional mean.
                step_df_adj.push((p0 / p1).ln() + 0.5 * (std_x * bridge * weight).powi(2));
                weight = 2.0 + decay * weight;
                let row: [(f64, f64); 20] = std::array::from_fn(|i| {
                    let mat = t + 0.5 * (i + 1) as f64;
                    let base = hw.discount_bond(curve, t, mat, alphas[m]);
                    (base, hw.b_coeff(t, mat))
                });
                bonds.push(row);
            }

            let normals = generate_normals(half_n, n_months, cfg)?;
            let threads = resolve_threads(cfg.n_threads, half_n);

            // Row-major temp buffers per pair, then scatter into SoA for thread safety without locks.
            let mut pair_short = vec![0.0_f64; n_paths * n_months];
            let mut pair_cum = vec![0.0_f64; n_paths * n_months];
            let mut pair_bench = vec![0.0_f64; n_paths * n_months];

            let chunk_pairs = half_n.div_ceil(threads);
            std::thread::scope(|scope| {
                let s_chunks: Vec<&mut [f64]> = pair_short
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();
                let c_chunks: Vec<&mut [f64]> = pair_cum
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();
                let b_chunks: Vec<&mut [f64]> = pair_bench
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();

                for (tid, ((sc, cc), bc)) in
                    s_chunks.into_iter().zip(c_chunks).zip(b_chunks).enumerate()
                {
                    let pair_start = tid * chunk_pairs;
                    let normals_ref = &normals;
                    let alphas_ref = &alphas;
                    let bond_ref = &bonds;
                    let step_adj_ref = &step_df_adj;
                    scope.spawn(move || {
                        let stride = if cfg.antithetic { 2 } else { 1 };
                        let n_local_pairs = sc.len().div_ceil(stride * n_months);
                        for lp in 0..n_local_pairs {
                            let pair_idx = pair_start + lp;
                            let z_slice =
                                &normals_ref[pair_idx * n_months..(pair_idx + 1) * n_months];
                            for sign_idx in 0..stride {
                                let p_global = pair_idx * stride + sign_idx;
                                if p_global >= n_paths {
                                    continue;
                                }
                                let sign = if sign_idx == 0 { 1.0 } else { -1.0 };
                                let off = (lp * stride + sign_idx) * n_months;
                                let mut x = 0.0_f64;
                                let mut cum_r = 0.0_f64;
                                for m in 0..n_months {
                                    let r_t = alphas_ref[m] + x;
                                    let mut annuity = 0.0;
                                    let mut end = 0.0;
                                    for &(base, b) in &bond_ref[m] {
                                        end = base * (-b * x).exp();
                                        annuity += 0.5 * end;
                                    }
                                    let bench = ((1.0 - end) / annuity).max(1e-4);
                                    let next = x * decay + std_x * sign * z_slice[m];
                                    cum_r += step_adj_ref[m] + bridge * (x + next);
                                    sc[off + m] = r_t;
                                    cc[off + m] = cum_r;
                                    bc[off + m] = bench;
                                    x = next;
                                }
                            }
                        }
                    });
                }
            });

            for p in 0..n_paths {
                let row_off = p * n_months;
                for m in 0..n_months {
                    let dst = m * n_paths + p;
                    short_rates[dst] = pair_short[row_off + m];
                    cum_short_rates[dst] = pair_cum[row_off + m];
                    refi_bench_rates[dst] = pair_bench[row_off + m];
                }
            }
        }
        RateModel::Lmm(lmm) => {
            // Simulate n_months + 120 monthly forward rates so 10Y par yield at month 360 is defined.
            let n_fwd = n_months + 120;
            let loadings = lmm.factor_loadings(n_fwd);
            let k_fac = loadings[0].len();
            let mut l0 = Vec::with_capacity(n_fwd);
            for k in 0..n_fwd {
                let t0 = (k as f64) * dt;
                let t1 = t0 + dt;
                let fwd = curve.forward_rate(t0, t1);
                if !fwd.is_finite() || fwd <= 0.0 {
                    return Err(MbsError::InvalidInput(format!(
                        "lognormal LMM requires positive forwards (month {}), use Hull-White",
                        k + 1
                    )));
                }
                l0.push(fwd);
            }
            let dim_per_path = n_months * k_fac;
            let normals = generate_normals(half_n, dim_per_path, cfg)?;
            let threads = resolve_threads(cfg.n_threads, half_n);

            let mut pair_short = vec![0.0_f64; n_paths * n_months];
            let mut pair_cum = vec![0.0_f64; n_paths * n_months];
            let mut pair_bench = vec![0.0_f64; n_paths * n_months];
            let chunk_pairs = half_n.div_ceil(threads);
            let sqrt_dt = dt.sqrt();
            let vols: Vec<_> = (0..n_fwd).map(|k| lmm.inst_vol(k as f64 * dt)).collect();

            std::thread::scope(|scope| {
                let s_chunks: Vec<&mut [f64]> = pair_short
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();
                let c_chunks: Vec<&mut [f64]> = pair_cum
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();
                let b_chunks: Vec<&mut [f64]> = pair_bench
                    .chunks_mut(chunk_pairs * (if cfg.antithetic { 2 } else { 1 }) * n_months)
                    .collect();

                for (tid, ((sc, cc), bc)) in
                    s_chunks.into_iter().zip(c_chunks).zip(b_chunks).enumerate()
                {
                    let pair_start = tid * chunk_pairs;
                    let normals_ref = &normals;
                    let l0_ref = &l0;
                    let load_ref = &loadings;
                    let vols = &vols;
                    scope.spawn(move || {
                        let stride = if cfg.antithetic { 2 } else { 1 };
                        let n_local_pairs = sc.len().div_ceil(stride * n_months);
                        let mut l_curr = vec![0.0_f64; n_fwd];
                        let mut l_pred = vec![0.0_f64; n_fwd];
                        let mut mu_buf = vec![0.0_f64; n_fwd];

                        for lp in 0..n_local_pairs {
                            let pair_idx = pair_start + lp;
                            let z_slice = &normals_ref
                                [pair_idx * dim_per_path..(pair_idx + 1) * dim_per_path];
                            for sign_idx in 0..stride {
                                let p_global = pair_idx * stride + sign_idx;
                                if p_global >= n_paths {
                                    continue;
                                }
                                let sign = if sign_idx == 0 { 1.0 } else { -1.0 };
                                let off = (lp * stride + sign_idx) * n_months;
                                l_curr.copy_from_slice(l0_ref);
                                let mut cum_r = 0.0_f64;

                                for m in 0..n_months {
                                    let r_m = (1.0 + dt * l_curr[m]).ln() / dt;
                                    cum_r += r_m * dt;
                                    sc[off + m] = r_m;
                                    cc[off + m] = cum_r;

                                    // Compute 10Y semiannual par swap rate from forward rates l_curr[m..m+120]
                                    let mut p_disc = 1.0_f64;
                                    let mut annuity = 0.0_f64;
                                    for step in 1..=120 {
                                        let fk = l_curr[m + step - 1];
                                        p_disc /= 1.0 + dt * fk;
                                        if step % 6 == 0 {
                                            annuity += 0.5 * p_disc;
                                        }
                                    }
                                    bc[off + m] = ((1.0 - p_disc) / annuity.max(1e-12)).max(1e-4);

                                    if m + 1 < n_months {
                                        let z_step = &z_slice[m * k_fac..(m + 1) * k_fac];

                                        // Spot-measure drift accumulation (forward k = m+1..n_fwd)
                                        let mut acc_f = [0.0_f64; 16];
                                        for k in (m + 1)..n_fwd {
                                            let sig = vols[k - m];
                                            let weight =
                                                (dt * l_curr[k] * sig) / (1.0 + dt * l_curr[k]);
                                            let mut dot = 0.0;
                                            for f in 0..k_fac {
                                                acc_f[f] += weight * load_ref[k][f];
                                                dot += load_ref[k][f] * acc_f[f];
                                            }
                                            mu_buf[k] = sig * dot;
                                            // Predictor step
                                            let mut dw = 0.0;
                                            for f in 0..k_fac {
                                                dw += load_ref[k][f] * sign * z_step[f];
                                            }
                                            let step_log = (mu_buf[k] - 0.5 * sig * sig) * dt
                                                + sig * sqrt_dt * dw;
                                            l_pred[k] = l_curr[k] * step_log.exp();
                                        }
                                        // Corrector drift at predicted rates
                                        acc_f.fill(0.0);
                                        for k in (m + 1)..n_fwd {
                                            let sig = vols[k - m];
                                            let weight =
                                                (dt * l_pred[k] * sig) / (1.0 + dt * l_pred[k]);
                                            let mut dot = 0.0;
                                            for f in 0..k_fac {
                                                acc_f[f] += weight * load_ref[k][f];
                                                dot += load_ref[k][f] * acc_f[f];
                                            }
                                            let mu_mid = 0.5 * (mu_buf[k] + sig * dot);
                                            let mut dw = 0.0;
                                            for f in 0..k_fac {
                                                dw += load_ref[k][f] * sign * z_step[f];
                                            }
                                            let step_log = (mu_mid - 0.5 * sig * sig) * dt
                                                + sig * sqrt_dt * dw;
                                            l_curr[k] *= step_log.exp();
                                        }
                                    }
                                }
                            }
                        }
                    });
                }
            });

            for p in 0..n_paths {
                let row_off = p * n_months;
                for m in 0..n_months {
                    let dst = m * n_paths + p;
                    short_rates[dst] = pair_short[row_off + m];
                    cum_short_rates[dst] = pair_cum[row_off + m];
                    refi_bench_rates[dst] = pair_bench[row_off + m];
                }
            }
        }
    }

    if short_rates
        .iter()
        .chain(&cum_short_rates)
        .chain(&refi_bench_rates)
        .any(|v| !v.is_finite())
    {
        return Err(MbsError::InvalidInput("non-finite simulated rates".into()));
    }
    Ok(RatePaths {
        n_paths,
        n_months,
        short_rates,
        cum_short_rates,
        refi_bench_rates,
    })
}

fn resolve_threads(requested: usize, work_items: usize) -> usize {
    let hw = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let base = if requested == 0 { hw } else { requested };
    base.max(1).min(hw).min(work_items.max(1))
}

fn generate_normals(n_rows: usize, dim: usize, cfg: &McConfig) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; n_rows * dim];
    let mut rng = Xoshiro256Pp::from_seed(cfg.seed);
    if cfg.use_sobol {
        let k = dim.min(1111);
        let sobol = SobolSequence::new(k)?;
        let shifts: Vec<u32> = (0..k).map(|_| (rng.next_u64() >> 32) as u32).collect();
        for (r, row) in out.chunks_exact_mut(dim).enumerate() {
            sobol.point_into((r + 1) as u32, row);
            for (u, shift) in row.iter_mut().zip(&shifts) {
                let bits = ((*u * 4294967296.0) as u32) ^ shift;
                *u = norm_inv_cdf((bits as f64 + 0.5) / 4294967296.0);
            }
            for u in &mut row[k..] {
                *u = norm_inv_cdf(rng.next_uniform());
            }
        }
    } else {
        for val in &mut out {
            *val = norm_inv_cdf(rng.next_uniform());
        }
    }
    Ok(out)
}

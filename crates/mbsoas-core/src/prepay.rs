//! Path-dependent Agency MBS prepayment models (PSA, Richard-Roll, Hayre S-curve)
//! and monthly level-pay mortgage pool amortization with Agency delay-days conventions.

use crate::error::{MbsError, Result};

/// Default 12-month US mortgage housing-turnover seasonality multipliers (Jan..Dec).
pub const DEFAULT_SEASONALITY: [f64; 12] = [
    0.85, 0.88, 0.96, 1.02, 1.09, 1.15, 1.16, 1.13, 1.04, 0.96, 0.89, 0.87,
];

/// Agency pass-through issuer convention governing payment delay days and servicing structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgencyType {
    /// Fannie Mae (FNMA) UMBS pass-through (54 stated delay days -> 24 effective delay days).
    Fnma,
    /// Freddie Mac (FHLMC) UMBS pass-through (54 stated delay days).
    Fhlmc,
    /// Freddie Mac Legacy PC (75 stated delay days -> 45 effective delay days).
    FhlmcLegacyPc,
    /// Ginnie Mae I (GNMA I) pass-through (45 stated delay days -> 15 effective delay days).
    GnmaI,
    /// Ginnie Mae II (GNMA II) pass-through (50 stated delay days -> 20 effective delay days).
    GnmaII,
}

impl AgencyType {
    /// Stated payment delay in days from the 1st of the accrual month to distribution date.
    pub fn stated_delay_days(self) -> u32 {
        match self {
            Self::Fnma | Self::Fhlmc => 54,
            Self::FhlmcLegacyPc => 75,
            Self::GnmaI => 45,
            Self::GnmaII => 50,
        }
    }

    /// Effective delay days beyond standard 30-day month-end payment convention.
    pub fn effective_delay_days(self) -> f64 {
        (self.stated_delay_days().saturating_sub(30)) as f64
    }

    /// Delay adjustment in years (`effective_delay_days / 365.0`) added to cashflow discount time.
    pub fn delay_years(self) -> f64 {
        self.effective_delay_days() / 365.0
    }
}

/// Parameters for the Richard & Roll (1989) arctan prepayment model.
#[derive(Debug, Clone, PartialEq)]
pub struct RichardRollParams {
    /// Baseline arctan offset `a` (typically ~0.24).
    pub a: f64,
    /// Arctan amplitude `b` (typically ~0.14).
    pub b: f64,
    /// Arctan steepness `c` (typically ~10.0).
    pub c: f64,
    /// Ratio threshold `d` on `WAC / R_t` (typically ~1.10).
    pub d: f64,
    /// Seasoning ramp length in months (standard = 30.0).
    pub seasoning_months: f64,
    /// Minimum burnout factor floor in `(0, 1]` (e.g., 0.35).
    pub burn_floor: f64,
    /// Exponential decay rate on cumulative positive refinancing incentive `sum max(0, WAC - R_t) dt`.
    pub burn_decay: f64,
    /// Optional pool-factor power weight (Richard-Roll `factor^burn_power`, 0.0 disables factor term).
    pub factor_power: f64,
    /// Maximum annual CPR cap (`< 1.0`, e.g., 0.90).
    pub cpr_cap: f64,
    /// 12-month seasonality multipliers (Jan..Dec).
    pub seasonality: [f64; 12],
}

impl Default for RichardRollParams {
    fn default() -> Self {
        Self {
            a: 0.24,
            b: 0.134,
            c: 12.0,
            d: 1.08,
            seasoning_months: 30.0,
            burn_floor: 0.35,
            burn_decay: 6.5,
            factor_power: 0.0,
            cpr_cap: 0.85,
            seasonality: DEFAULT_SEASONALITY,
        }
    }
}

/// Parameters for the Hayre (2001) logistic S-curve refinancing prepayment model.
#[derive(Debug, Clone, PartialEq)]
pub struct HayreParams {
    /// Floor turnover CPR at deep out-of-the-money rates (e.g., 0.04 = 4% CPR).
    pub cpr_min: f64,
    /// Ceiling CPR at deep in-the-money rates (e.g., 0.55 = 55% CPR).
    pub cpr_max: f64,
    /// S-curve steepness on `(WAC - R_t - refi_thresh)` (e.g., 160.0 for decimal rates).
    pub slope: f64,
    /// Refinancing rate-incentive inflection point in decimal (e.g., 0.005 = 50 bps).
    pub refi_thresh: f64,
    /// Seasoning ramp length in months (standard = 30.0).
    pub seasoning_months: f64,
    /// Burnout floor multiplier in `(0, 1]` (e.g., 0.35).
    pub burn_floor: f64,
    /// Burnout exponential decay per unit integrated positive rate incentive.
    pub burn_decay: f64,
    /// Maximum annual CPR cap (`< 1.0`).
    pub cpr_cap: f64,
    /// 12-month seasonality multipliers (Jan..Dec).
    pub seasonality: [f64; 12],
}

impl Default for HayreParams {
    fn default() -> Self {
        Self {
            cpr_min: 0.04,
            cpr_max: 0.55,
            slope: 180.0,
            refi_thresh: 0.005,
            seasoning_months: 30.0,
            burn_floor: 0.35,
            burn_decay: 6.0,
            cpr_cap: 0.90,
            seasonality: DEFAULT_SEASONALITY,
        }
    }
}

/// Prepayment speed model for residential mortgage pools.
#[derive(Debug, Clone, PartialEq)]
pub enum PrepayModel {
    /// Standard PSA benchmark scaled by `multiplier` (`1.0` = 100% PSA, `1.5` = 150% PSA, `0.0` = 0% CPR).
    Psa {
        /// PSA multiplier (`1.0` means 100% PSA; `2.0` means 200% PSA).
        multiplier: f64,
    },
    /// Constant annual Conditional Prepayment Rate (CPR in `[0, 0.999]`).
    FixedCpr {
        /// Constant annual CPR.
        cpr: f64,
    },
    /// Richard & Roll (1989) arctan refinancing incentive with seasoning, burnout, and seasonality.
    RichardRoll(RichardRollParams),
    /// Hayre logistic S-curve refinancing incentive with seasoning, burnout, and seasonality.
    HayreSCurve(HayreParams),
}

/// Agency residential mortgage pass-through pool specification.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolSpec {
    /// Initial current face balance (typically `100.0`).
    pub initial_balance: f64,
    /// Gross Weighted Average Coupon (decimal, e.g. `0.06` for `6.0%`).
    pub wac: f64,
    /// Net pass-through investor coupon (decimal, e.g. `0.055` for `5.5%`).
    pub pass_through_coupon: f64,
    /// Weighted Average Maturity remaining in months (`1..=360`).
    pub wam: usize,
    /// Weighted Average Loan Age in months at valuation (`0..=360`).
    pub wala: usize,
    /// Starting calendar month index (`0 = Jan .. 11 = Dec`).
    pub start_month_of_year: usize,
    /// Agency issuer convention.
    pub agency: AgencyType,
    /// Prepayment model specification.
    pub prepay_model: PrepayModel,
    /// Primary-secondary mortgage rate spread added to 10Y benchmark rate (decimal, e.g. `0.015` = 150 bps).
    pub refi_spread: f64,
}

impl PoolSpec {
    /// Validate pool specification parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.initial_balance.is_finite() || self.initial_balance <= 0.0 {
            return Err(MbsError::InvalidInput(
                "initial_balance must be finite and positive".to_string(),
            ));
        }
        if !self.wac.is_finite() || self.wac <= 0.0 || self.wac >= 0.50 {
            return Err(MbsError::InvalidInput(
                "wac must be in (0.0, 0.50)".to_string(),
            ));
        }
        if !self.pass_through_coupon.is_finite()
            || self.pass_through_coupon < 0.0
            || self.pass_through_coupon > self.wac + 1e-12
        {
            return Err(MbsError::InvalidInput(
                "pass_through_coupon must be in [0.0, wac]".to_string(),
            ));
        }
        if self.wala > 360 || self.start_month_of_year >= 12 {
            return Err(MbsError::InvalidInput(
                "WALA must be <= 360 and starting month in 0..12".into(),
            ));
        }
        if self.wam == 0 || self.wam > 360 {
            return Err(MbsError::InvalidInput(
                "wam must be in 1..=360 months".to_string(),
            ));
        }
        if !self.refi_spread.is_finite() || self.refi_spread < -0.05 || self.refi_spread > 0.15 {
            return Err(MbsError::InvalidInput(
                "refi_spread must be in [-0.05, 0.15]".to_string(),
            ));
        }
        match &self.prepay_model {
            PrepayModel::Psa { multiplier } => {
                if !multiplier.is_finite() || *multiplier < 0.0 || *multiplier > 20.0 {
                    return Err(MbsError::InvalidInput(
                        "PSA multiplier must be in [0.0, 20.0]".to_string(),
                    ));
                }
            }
            PrepayModel::FixedCpr { cpr } => {
                if !cpr.is_finite() || *cpr < 0.0 || *cpr >= 1.0 {
                    return Err(MbsError::InvalidInput(
                        "Fixed CPR must be in [0.0, 1.0)".to_string(),
                    ));
                }
            }
            PrepayModel::RichardRoll(p) => {
                if !p.a.is_finite()
                    || !p.b.is_finite()
                    || !p.c.is_finite()
                    || !p.d.is_finite()
                    || !p.seasoning_months.is_finite()
                    || !p.burn_floor.is_finite()
                    || !p.burn_decay.is_finite()
                    || !p.factor_power.is_finite()
                    || !p.cpr_cap.is_finite()
                    || p.c <= 0.0
                    || p.seasoning_months <= 0.0
                    || p.burn_floor <= 0.0
                    || p.burn_floor > 1.0
                    || p.burn_decay < 0.0
                    || p.factor_power < 0.0
                    || p.cpr_cap <= 0.0
                    || p.cpr_cap >= 1.0
                    || p.seasonality.iter().any(|&s| !s.is_finite() || s < 0.0)
                {
                    return Err(MbsError::InvalidInput(
                        "invalid RichardRoll parameters".to_string(),
                    ));
                }
            }
            PrepayModel::HayreSCurve(p) => {
                if !p.cpr_min.is_finite()
                    || !p.cpr_max.is_finite()
                    || !p.slope.is_finite()
                    || !p.refi_thresh.is_finite()
                    || !p.seasoning_months.is_finite()
                    || !p.burn_floor.is_finite()
                    || !p.burn_decay.is_finite()
                    || !p.cpr_cap.is_finite()
                    || p.cpr_min < 0.0
                    || p.cpr_max < p.cpr_min
                    || p.slope < 0.0
                    || p.seasoning_months <= 0.0
                    || p.burn_floor <= 0.0
                    || p.burn_floor > 1.0
                    || p.burn_decay < 0.0
                    || p.cpr_cap <= 0.0
                    || p.cpr_cap >= 1.0
                    || p.seasonality.iter().any(|&s| !s.is_finite() || s < 0.0)
                {
                    return Err(MbsError::InvalidInput(
                        "invalid HayreSCurve parameters".to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Convert annual CPR (`0 <= cpr < 1`) into Single Monthly Mortality `SMM = 1 - (1 - CPR)^(1/12)`.
#[inline]
pub fn cpr_to_smm(cpr: f64) -> f64 {
    if !(0.0..=0.65).contains(&cpr) {
        return -((-cpr.clamp(0.0, 1.0)).ln_1p() / 12.0).exp_m1();
    }
    // z = tanh(-log(1-CPR)/2). For a=1/12, SMM=2h/(1+h), h=tanh(a atanh z).
    // Evaluate the continued fraction h = az/(1+(a²-1)z²/(3+(a²-4)z²/(5+...)))
    // through k=13 as two independent polynomials, normalized to unit constants.
    const P: [f64; 7] = [
        1.0,
        -3.036008230452675,
        3.5229803717040085,
        -1.9476120948073155,
        0.5186422325406946,
        -0.058523929468085094,
        0.001859749622546503,
    ];
    const Q: [f64; 8] = [
        1.0,
        -3.3670267489711936,
        4.439836962734339,
        -2.8923547398523732,
        0.9629911562848147,
        -0.1518616729833696,
        0.008921086170290516,
        -8.483972611767776e-05,
    ];
    let z = cpr / (2.0 - cpr);
    let poly = |coeff: &[f64]| {
        coeff
            .iter()
            .rev()
            .fold(0.0_f64, |v, &c| v.mul_add(z * z, c))
    };
    let top = z * poly(&P);
    (2.0 * top) / (12.0 * poly(&Q) + top)
}

/// Standard 100% PSA annual CPR at loan age `age_months` (1-indexed: month 1 -> 0.2% .. month 30 -> 6.0%).
pub fn psa_100_cpr(age_months: usize) -> f64 {
    let age = age_months.max(1) as f64;
    if age < 30.0 {
        0.002 * age
    } else {
        0.06
    }
}

/// Scheduled level-pay mortgage payment rate `r_m / (1 - (1 + r_m)^(-rem_months))`.
pub fn scheduled_payment_rate(wac_monthly: f64, rem_months: usize) -> f64 {
    if rem_months == 0 {
        return 1.0;
    }
    if wac_monthly <= 1e-12 {
        return 1.0 / (rem_months as f64);
    }
    let denom = -(-(rem_months as f64) * wac_monthly.ln_1p()).exp_m1();
    wac_monthly / denom
}

/// Detailed monthly pool cashflow record along a single simulation path.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolMonthCashflow {
    /// 1-based projection month (`1..=wam`).
    pub month: usize,
    /// Annualized CPR for the month.
    pub cpr: f64,
    /// Single Monthly Mortality (`SMM`) for the month.
    pub smm: f64,
    /// Burnout multiplier applied in the month.
    pub burnout: f64,
    /// Beginning principal balance.
    pub beginning_balance: f64,
    /// Scheduled principal amortization.
    pub scheduled_principal: f64,
    /// Unscheduled prepayment principal.
    pub prepay_principal: f64,
    /// Total principal returned to investors.
    pub total_principal: f64,
    /// Net pass-through coupon interest paid to investors.
    pub interest: f64,
    /// Total investor cashflow (`total_principal + interest`).
    pub total_cashflow: f64,
    /// Ending pool principal balance.
    pub ending_balance: f64,
}

/// Simulate monthly pool cashflows given a path of benchmark mortgage refinancing rates `refi_rates[0..wam]`.
pub fn simulate_pool_path(pool: &PoolSpec, refi_rates: &[f64]) -> Result<Vec<PoolMonthCashflow>> {
    pool.validate()?;
    if refi_rates.len() < pool.wam {
        return Err(MbsError::InvalidInput(format!(
            "refi_rates len {} < pool.wam {}",
            refi_rates.len(),
            pool.wam
        )));
    }

    if refi_rates[..pool.wam].iter().any(|v| !v.is_finite()) {
        return Err(MbsError::InvalidInput("non-finite refinancing rate".into()));
    }
    let mut state = PoolState::new(pool);
    Ok(refi_rates[..pool.wam]
        .iter()
        .enumerate()
        .map(|(t, &refi)| {
            let payment = scheduled_payment_rate(pool.wac / 12.0, pool.wam - t);
            state.step(pool, t, refi, payment)
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(crate) struct PoolState {
    balance: f64,
    incentive: f64,
}

impl PoolState {
    pub(crate) fn new(pool: &PoolSpec) -> Self {
        Self {
            balance: pool.initial_balance,
            incentive: 0.0,
        }
    }

    #[inline]
    pub(crate) fn step(
        &mut self,
        pool: &PoolSpec,
        t: usize,
        raw_refi: f64,
        pmt_rate: f64,
    ) -> PoolMonthCashflow {
        let wac_m = pool.wac / 12.0;
        let cpn_m = pool.pass_through_coupon / 12.0;
        let bal = self.balance;
        let rem = pool.wam - t;
        let age = pool.wala + t + 1;
        let cal_month = (pool.start_month_of_year + t) % 12;
        let refi_rate = raw_refi.max(1e-4);

        let (cpr, burnout) = match &pool.prepay_model {
            PrepayModel::Psa { multiplier } => {
                let cpr = (psa_100_cpr(age) * multiplier).clamp(0.0, 0.999);
                (cpr, 1.0)
            }
            PrepayModel::FixedCpr { cpr } => (*cpr, 1.0),
            PrepayModel::RichardRoll(p) => {
                let ratio = pool.wac / refi_rate;
                let ri = (p.a + p.b * (p.c * (ratio - p.d)).atan()).max(0.0);
                let age_ramp = ((age as f64) / p.seasoning_months).min(1.0);
                let factor = (bal / pool.initial_balance).clamp(0.0, 1.0);
                let burn_inc =
                    p.burn_floor + (1.0 - p.burn_floor) * (-p.burn_decay * self.incentive).exp();
                let burn_fac = if p.factor_power > 0.0 {
                    p.burn_floor + (1.0 - p.burn_floor) * factor.powf(p.factor_power)
                } else {
                    1.0
                };
                let burnout = burn_inc * burn_fac;
                let seas = p.seasonality[cal_month];
                let cpr = (ri * age_ramp * burnout * seas).clamp(0.0, p.cpr_cap);
                let pos_inc = (pool.wac - refi_rate).max(0.0) * (1.0 / 12.0);
                self.incentive += pos_inc;
                (cpr, burnout)
            }
            PrepayModel::HayreSCurve(p) => {
                let inc = pool.wac - refi_rate - p.refi_thresh;
                let ri = p.cpr_min + (p.cpr_max - p.cpr_min) / (1.0 + (-p.slope * inc).exp());
                let age_ramp = ((age as f64) / p.seasoning_months).min(1.0);
                let burnout =
                    p.burn_floor + (1.0 - p.burn_floor) * (-p.burn_decay * self.incentive).exp();
                let seas = p.seasonality[cal_month];
                let cpr = (ri * age_ramp * burnout * seas).clamp(0.0, p.cpr_cap);
                let pos_inc = (pool.wac - refi_rate).max(0.0) * (1.0 / 12.0);
                self.incentive += pos_inc;
                (cpr, burnout)
            }
        };

        let smm = if rem == 1 { 0.0 } else { cpr_to_smm(cpr) };
        let sched_pmt = bal * pmt_rate;
        let gross_int = bal * wac_m;
        let sched_prin = if rem == 1 {
            bal
        } else {
            (sched_pmt - gross_int).clamp(0.0, bal)
        };
        let rem_after_sched = (bal - sched_prin).max(0.0);
        let prepay_prin = rem_after_sched * smm;
        let total_prin = (sched_prin + prepay_prin).min(bal);
        let interest = bal * cpn_m;
        let total_cf = total_prin + interest;
        let end_bal = (bal - total_prin).max(0.0);

        self.balance = end_bal;
        PoolMonthCashflow {
            month: t + 1,
            cpr,
            smm,
            burnout,
            beginning_balance: bal,
            scheduled_principal: sched_prin,
            prepay_principal: prepay_prin,
            total_principal: total_prin,
            interest,
            total_cashflow: total_cf,
            ending_balance: end_bal,
        }
    }
}

#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Pure-Rust (`std`-only) Agency MBS/CMO path-dependent prepayment, Hull-White / LMM
//! short-rate Monte Carlo, Brent/Secant OAS, Z-spread, OAD, OAC, and bucketed KRD engine.

pub mod binary;
pub mod cmo;
pub mod curve;
pub mod error;
pub mod prepay;
pub mod rates;
pub mod valuation;

pub use binary::{MbsoasBenchResult, MbsoasBinaryDataset, MBSOAS_MAGIC};
pub use cmo::{
    compute_pac_schedule, run_cmo_waterfall, CmoPathCashflows, CmoStructure, CmoTrancheSpec,
};
pub use curve::{key_rate_tent_weight, YieldCurve, KRD_LABELS, KRD_TENORS};
pub use error::{MbsError, Result};
pub use prepay::{
    cpr_to_smm, psa_100_cpr, scheduled_payment_rate, simulate_pool_path, AgencyType, HayreParams,
    PoolMonthCashflow, PoolSpec, PrepayModel, RichardRollParams, DEFAULT_SEASONALITY,
};
pub use rates::{
    norm_inv_cdf, simulate_rate_paths, HullWhite1F, LmmModel, McConfig, RateModel, RatePaths,
    SobolSequence,
};
pub use valuation::{
    brent_solve, evaluate_cmo_tranches, evaluate_pool_risk, project_pool, solve_z_spread,
    PoolProjection, RiskReport,
};

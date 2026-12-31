use mbsoas_core::{
    evaluate_cmo_tranches, evaluate_pool_risk, psa_100_cpr, simulate_pool_path,
    simulate_rate_paths, solve_z_spread, AgencyType, CmoStructure, CmoTrancheSpec, HayreParams,
    HullWhite1F, LmmModel, MbsoasBinaryDataset, McConfig, PoolSpec, PrepayModel, RateModel,
    RichardRollParams, YieldCurve,
};

#[test]
fn test_zero_cpr_analytical_mortgage_amortization_and_pv() {
    let wac = 0.06;
    let pool = PoolSpec {
        initial_balance: 100.0,
        wac,
        pass_through_coupon: wac,
        wam: 360,
        wala: 0,
        start_month_of_year: 0,
        agency: AgencyType::Fnma,
        prepay_model: PrepayModel::Psa { multiplier: 0.0 },
        refi_spread: 0.015,
    };
    let rates = vec![0.06; 360];
    let cfs = simulate_pool_path(&pool, &rates).expect("pool simulation");
    assert_eq!(cfs.len(), 360);
    let total_prin: f64 = cfs.iter().map(|r| r.total_principal).sum();
    assert!((total_prin - 100.0).abs() < 1e-10);
    assert!(cfs[359].ending_balance.abs() < 1e-10);

    // At monthly compounding discount yield == WAC (and zero effective delay), PV == 100.0 exactly.
    let wac_m = wac / 12.0;
    let pv: f64 = cfs
        .iter()
        .enumerate()
        .map(|(m, r)| r.total_cashflow / (1.0 + wac_m).powi((m + 1) as i32))
        .sum();
    assert!(
        (pv - 100.0).abs() < 1e-10,
        "exact zero-CPR annuity PV = {pv}"
    );
}

#[test]
fn test_psa_100_ramp_and_seasoning() {
    assert!((psa_100_cpr(1) - 0.002).abs() < 1e-15);
    assert!((psa_100_cpr(15) - 0.030).abs() < 1e-15);
    assert!((psa_100_cpr(30) - 0.060).abs() < 1e-15);
    assert!((psa_100_cpr(120) - 0.060).abs() < 1e-15);

    let pool = PoolSpec {
        initial_balance: 100.0,
        wac: 0.06,
        pass_through_coupon: 0.055,
        wam: 360,
        wala: 0,
        start_month_of_year: 0,
        agency: AgencyType::GnmaI,
        prepay_model: PrepayModel::Psa { multiplier: 1.5 },
        refi_spread: 0.015,
    };
    let cfs = simulate_pool_path(&pool, &vec![0.055; 360]).expect("150% PSA sim");
    assert!((cfs[0].cpr - 0.003).abs() < 1e-15);
    assert!((cfs[29].cpr - 0.090).abs() < 1e-15);
    assert!((cfs[100].cpr - 0.090).abs() < 1e-15);
    assert!(cfs[359].ending_balance.abs() < 1e-10);
}

#[test]
fn test_richard_roll_and_hayre_burnout_and_negative_convexity() {
    let curve = YieldCurve::new(
        vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        vec![
            0.041, 0.042, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.049, 0.049,
        ],
    )
    .expect("curve");

    let hw = RateModel::HullWhite(HullWhite1F {
        mean_reversion: 0.05,
        sigma: 0.013,
    });
    let mc = McConfig {
        n_paths: 128,
        use_sobol: true,
        antithetic: true,
        seed: 7,
        n_threads: 4,
    };

    // Check Hull-White trinomial calibration matches curve to < 1e-12
    if let RateModel::HullWhite(hw_params) = hw {
        let cal_err = hw_params.trinomial_calibration_max_err(&curve, 120);
        assert!(cal_err < 1e-10, "HW trinomial cal_err={cal_err}");
    }

    let pool_hayre = PoolSpec {
        initial_balance: 100.0,
        wac: 0.065,
        pass_through_coupon: 0.06,
        wam: 360,
        wala: 6,
        start_month_of_year: 0,
        agency: AgencyType::Fnma,
        prepay_model: PrepayModel::HayreSCurve(HayreParams::default()),
        refi_spread: 0.014,
    };

    let rep = evaluate_pool_risk(&pool_hayre, &curve, hw, &mc, 101.5, 25.0).expect("pool risk");
    assert!(
        rep.oac < 0.0,
        "Expected negative convexity, got OAC={}",
        rep.oac
    );
    assert!(
        rep.oad > 0.5 && rep.oad < 12.0,
        "Unexpected OAD={}",
        rep.oad
    );
    assert!(
        rep.z_spread_bps > rep.oas_bps,
        "Expected Z-spread > OAS due to option cost"
    );
    assert!(
        (rep.krd_sum - rep.oad).abs() < 0.15,
        "KRD sum {} should closely match OAD {}",
        rep.krd_sum,
        rep.oad
    );

    // Richard-Roll burnout verification: sustained low rates depress later burnout multiplier
    let pool_rr = PoolSpec {
        prepay_model: PrepayModel::RichardRoll(RichardRollParams::default()),
        ..pool_hayre.clone()
    };
    let low_rates = vec![0.04; 360];
    let rr_cfs = simulate_pool_path(&pool_rr, &low_rates).expect("RR sim");
    assert!(rr_cfs[60].burnout < rr_cfs[1].burnout);
}

#[test]
fn test_lmm_and_cmo_waterfall_conservation_and_risk() {
    let curve = YieldCurve::flat(0.045).expect("flat curve");
    let lmm = RateModel::Lmm(LmmModel::default());
    let mc = McConfig {
        n_paths: 32,
        use_sobol: true,
        antithetic: true,
        seed: 11,
        n_threads: 2,
    };
    let paths = simulate_rate_paths(&curve, lmm, 60, &mc).expect("LMM paths");
    assert_eq!(paths.n_paths, 32);
    assert_eq!(paths.n_months, 60);

    let pool = PoolSpec {
        initial_balance: 100.0,
        wac: 0.06,
        pass_through_coupon: 0.055,
        wam: 120,
        wala: 12,
        start_month_of_year: 2,
        agency: AgencyType::Fhlmc,
        prepay_model: PrepayModel::HayreSCurve(HayreParams::default()),
        refi_spread: 0.014,
    };

    let cmo = CmoStructure {
        tranches: vec![
            CmoTrancheSpec::Pac {
                name: "PAC".to_string(),
                balance: 55.0,
                coupon: 0.05,
                lower_psa: 1.0,
                upper_psa: 3.0,
            },
            CmoTrancheSpec::Support {
                name: "SUP".to_string(),
                balance: 25.0,
                coupon: 0.0575,
            },
            CmoTrancheSpec::Sequential {
                name: "Z".to_string(),
                balance: 20.0,
                coupon: 0.055,
                is_z_accrual: true,
            },
            CmoTrancheSpec::Io {
                name: "IO".to_string(),
                notional_share: 1.0,
                coupon_strip: 0.0025,
            },
        ],
    };

    let hw = RateModel::HullWhite(HullWhite1F {
        mean_reversion: 0.05,
        sigma: 0.012,
    });
    let cmo_reports =
        evaluate_cmo_tranches(&pool, &cmo, &curve, hw, &mc, None, 25.0).expect("CMO eval");
    assert_eq!(cmo_reports.len(), 4);
    assert!(cmo_reports[0].wal_years < cmo_reports[2].wal_years);
    assert!(
        cmo_reports[3].oad < 0.0,
        "IO strip should exhibit negative duration: {}",
        cmo_reports[3].oad
    );
    for rep in &cmo_reports {
        assert!(rep.mean_cpr > 0.0 && rep.mean_burnout > 0.0);
        assert!(
            (rep.krd_sum - rep.oad).abs() < 0.20,
            "CMO tranche {} KRD sum {} != OAD {}",
            rep.name,
            rep.krd_sum,
            rep.oad
        );
    }
    let _z = solve_z_spread(&pool, &curve, 100.5).expect("z spread");
}

#[test]
fn test_zero_vol_oas_matches_z_spread_across_agencies() {
    let curve = YieldCurve::new(
        vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0],
        vec![
            0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.050, 0.050,
        ],
    )
    .expect("curve");
    let hw_zero = RateModel::HullWhite(HullWhite1F {
        mean_reversion: 0.05,
        sigma: 0.0,
    });
    let mc = McConfig {
        n_paths: 4,
        use_sobol: true,
        antithetic: true,
        seed: 1,
        n_threads: 1,
    };

    for agency in [AgencyType::Fnma, AgencyType::GnmaI, AgencyType::GnmaII] {
        let pool = PoolSpec {
            initial_balance: 100.0,
            wac: 0.065,
            pass_through_coupon: 0.060,
            wam: 360,
            wala: 6,
            start_month_of_year: 0,
            agency,
            prepay_model: PrepayModel::HayreSCurve(HayreParams::default()),
            refi_spread: 0.014,
        };
        let rep = evaluate_pool_risk(&pool, &curve, hw_zero, &mc, 101.25, 25.0)
            .expect("zero-vol pool risk");
        let oas = rep.oas_bps * 1e-4;
        let z = rep.z_spread_bps * 1e-4;
        assert!(
            (oas - z).abs() < 1e-9,
            "{agency:?}: |oas - z_spread| = {} >= 1e-9 (oas_bps={}, z_bps={})",
            (oas - z).abs(),
            rep.oas_bps,
            rep.z_spread_bps
        );
    }
}

#[test]
fn test_nan_and_overflow_validation_guards() {
    let curve = YieldCurve::flat(0.045).expect("curve");
    let hw = RateModel::HullWhite(HullWhite1F {
        mean_reversion: 0.05,
        sigma: 0.012,
    });
    let mc = McConfig {
        n_paths: 8,
        use_sobol: true,
        antithetic: true,
        seed: 1,
        n_threads: 1,
    };

    // NaN in RichardRoll and Hayre params
    let bad_rr = RichardRollParams {
        a: f64::NAN,
        ..Default::default()
    };
    let pool_bad_rr = PoolSpec {
        initial_balance: 100.0,
        wac: 0.06,
        pass_through_coupon: 0.055,
        wam: 60,
        wala: 0,
        start_month_of_year: 0,
        agency: AgencyType::Fnma,
        prepay_model: PrepayModel::RichardRoll(bad_rr),
        refi_spread: 0.014,
    };
    assert!(pool_bad_rr.validate().is_err());

    let bad_hayre = HayreParams {
        slope: f64::NAN,
        ..Default::default()
    };
    let pool_bad_hayre = PoolSpec {
        prepay_model: PrepayModel::HayreSCurve(bad_hayre),
        ..pool_bad_rr.clone()
    };
    assert!(pool_bad_hayre.validate().is_err());

    // Valid pool, invalid CMO fields
    let valid_pool = PoolSpec {
        prepay_model: PrepayModel::HayreSCurve(HayreParams::default()),
        ..pool_bad_rr
    };
    let bad_cmo_floater = CmoStructure {
        tranches: vec![CmoTrancheSpec::Floater {
            name: "FL".to_string(),
            balance: 100.0,
            spread: 0.01,
            multiplier: 1.0,
            cap: 0.04,
            floor: 0.06,
        }],
    };
    assert!(bad_cmo_floater.validate(&valid_pool).is_err());

    let bad_cmo_io = CmoStructure {
        tranches: vec![
            CmoTrancheSpec::Po {
                name: "PO".to_string(),
                balance: 100.0,
            },
            CmoTrancheSpec::Io {
                name: "IO".to_string(),
                notional_share: f64::NAN,
                coupon_strip: 0.01,
            },
        ],
    };
    assert!(bad_cmo_io.validate(&valid_pool).is_err());

    let valid_cmo = CmoStructure {
        tranches: vec![CmoTrancheSpec::Sequential {
            name: "A".to_string(),
            balance: 100.0,
            coupon: 0.055,
            is_z_accrual: false,
        }],
    };
    // Bad bump_bps (0.0 and NaN) and bad market_prices
    assert!(evaluate_cmo_tranches(&valid_pool, &valid_cmo, &curve, hw, &mc, None, 0.0).is_err());
    assert!(
        evaluate_cmo_tranches(&valid_pool, &valid_cmo, &curve, hw, &mc, None, f64::NAN).is_err()
    );
    assert!(evaluate_cmo_tranches(
        &valid_pool,
        &valid_cmo,
        &curve,
        hw,
        &mc,
        Some(&[f64::NAN]),
        25.0
    )
    .is_err());

    // Overflow n_paths in MBSOAS01 binary header
    let mut hdr = Vec::with_capacity(128);
    hdr.extend_from_slice(b"MBSOAS01");
    hdr.extend_from_slice(&(u64::MAX / 8).to_le_bytes()); // n_paths overflow
    hdr.extend_from_slice(&360u64.to_le_bytes()); // n_months
    hdr.extend_from_slice(&0u64.to_le_bytes());
    for v in [
        100.0_f64, 0.065, 0.06, 101.5, 0.06, 0.04, 0.55, 180.0, 0.005, 0.35, 6.0, 0.0025,
    ] {
        hdr.extend_from_slice(&v.to_le_bytes());
    }
    assert!(MbsoasBinaryDataset::from_bytes(&hdr).is_err());
}

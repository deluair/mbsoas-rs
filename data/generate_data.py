"""Deterministic MBSOAS01 binary fixture generator and SHA-256 manifest verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = DATA_DIR / "manifest.json"
DEFAULT_SEASONALITY = np.array(
    [0.85, 0.88, 0.96, 1.02, 1.09, 1.15, 1.16, 1.13, 1.04, 0.96, 0.89, 0.87],
    dtype=np.float64,
)


def generate_hull_white_paths(
    n_paths: int,
    n_months: int,
    seed: int,
    r0: float = 0.044,
    a: float = 0.05,
    sigma: float = 0.013,
    refi_spread: float = 0.014,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate antithetic Hull-White 1F short-rate and 10Y mortgage benchmark paths (SoA)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 12.0
    half = (n_paths + 1) // 2
    z_half = rng.standard_normal((n_months, half), dtype=np.float64)
    z_all = np.empty((n_months, n_paths), dtype=np.float64)
    z_all[:, 0 : 2 * (n_paths // 2) : 2] = z_half[:, : n_paths // 2]
    z_all[:, 1 : 2 * (n_paths // 2) : 2] = -z_half[:, : n_paths // 2]
    if n_paths % 2 == 1:
        z_all[:, -1] = z_half[:, -1]

    decay = float(np.exp(-a * dt))
    std_x = float(sigma * np.sqrt((1.0 - np.exp(-2.0 * a * dt)) / (2.0 * a)))

    # Slight upward-sloping initial forward curve
    t_grid = np.arange(n_months, dtype=np.float64) * dt
    f0 = r0 + 0.006 * (1.0 - np.exp(-0.25 * t_grid))
    alphas = f0 + (sigma * sigma / (2.0 * a * a)) * ((1.0 - np.exp(-a * t_grid)) ** 2)

    # 10Y par-rate sensitivity coefficient under Hull-White
    b_10 = (1.0 - np.exp(-a * 10.0)) / (a * 10.0)
    base_10y = r0 + 0.0045 + 0.003 * (1.0 - np.exp(-0.15 * t_grid))

    r_short = np.empty((n_months, n_paths), dtype=np.float64)
    refi_rate = np.empty((n_months, n_paths), dtype=np.float64)

    x = np.zeros(n_paths, dtype=np.float64)
    for m in range(n_months):
        r_m = alphas[m] + x
        r_short[m, :] = r_m
        refi_rate[m, :] = np.maximum(1e-4, base_10y[m] + b_10 * x + refi_spread)
        x = x * decay + std_x * z_all[m, :]

    return r_short, refi_rate


def write_fixture(
    out_path: pathlib.Path,
    n_paths: int,
    n_months: int,
    seed: int,
    wala: int = 0,
    wac: float = 0.065,
    coupon: float = 0.060,
    market_price: float = 101.50,
    delay_days: float = 54.0,
) -> dict:
    """Write an MBSOAS01 binary fixture and return metadata."""
    initial_balance = 100.0
    delay_years = max(0.0, delay_days - 30.0) / 365.0
    cpr_min = 0.04
    cpr_max = 0.55
    refi_slope = 180.0
    refi_thresh = 0.005
    burn_floor = 0.35
    burn_decay = 6.0
    dy_shift = 0.0025

    months = np.arange(n_months, dtype=np.float64)
    age_ramp = np.minimum(1.0, (wala + months + 1.0) / 30.0)
    seasonality = DEFAULT_SEASONALITY[np.arange(n_months) % 12]
    wac_m = wac / 12.0
    rem = n_months - months
    sched_pmt_rate = wac_m / (1.0 - (1.0 + wac_m) ** (-rem))
    t_pay = (months + 1.0) / 12.0 + delay_years

    r_short, refi_rate = generate_hull_white_paths(n_paths, n_months, seed)

    hdr = struct.pack(
        "<8s3Q12d",
        b"MBSOAS01",
        n_paths,
        n_months,
        0,
        initial_balance,
        wac,
        coupon,
        market_price,
        delay_years,
        cpr_min,
        cpr_max,
        refi_slope,
        refi_thresh,
        burn_floor,
        burn_decay,
        dy_shift,
    )
    assert len(hdr) == 128
    payload = (
        hdr
        + age_ramp.astype("<f8").tobytes()
        + seasonality.astype("<f8").tobytes()
        + sched_pmt_rate.astype("<f8").tobytes()
        + t_pay.astype("<f8").tobytes()
        + r_short.astype("<f8").tobytes()
        + refi_rate.astype("<f8").tobytes()
    )
    out_path.write_bytes(payload)
    return {
        "file": f"data/{out_path.name}",
        "n_paths": n_paths,
        "n_months": n_months,
        "seed": seed,
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify MBSOAS01 binary fixtures")
    parser.add_argument("--check", action="store_true", help="Verify existing files match manifest.json")
    args = parser.parse_args()

    specs = [
        ("mbsoas_parity.bin", 64, 360, 101, 0, 0.065, 0.060, 101.50, 54.0),
        ("mbsoas_odd.bin", 65, 180, 202, 12, 0.0625, 0.055, 99.80, 45.0),
        ("mbsoas_scale.bin", 1024, 360, 303, 6, 0.065, 0.060, 101.25, 54.0),
    ]

    if args.check:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        scale = DATA_DIR / "mbsoas_scale.bin"
        if not scale.exists():
            write_fixture(scale, *specs[-1][1:])
        for entry in manifest["files"]:
            fp = DATA_DIR.parent / entry["file"]
            raw = fp.read_bytes()
            if len(raw) != entry["size_bytes"]:
                raise RuntimeError(f"Size mismatch for {entry['file']}")
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {entry['file']}")
        print(f"[data] Verified {len(manifest['files'])} MBSOAS01 fixtures against manifest.json")
        return

    entries = []
    for name, np_cnt, nm_cnt, seed, wala, wac, cpn, mkt, dly in specs:
        entries.append(
            write_fixture(DATA_DIR / name, np_cnt, nm_cnt, seed, wala, wac, cpn, mkt, dly)
        )
    MANIFEST_PATH.write_text(json.dumps({"files": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"[data] Generated {len(entries)} fixtures and updated {MANIFEST_PATH}")


if __name__ == "__main__":
    main()

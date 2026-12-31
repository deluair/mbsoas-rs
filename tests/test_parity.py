"""Numerical Class A parity, analytical bond/PSA checks, KRD/OAC identities, and edge-case tests."""

from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = ROOT / "build" / "silicon_mbsoas"
C_BIN = ROOT / "build" / "c_mbsoas"
RUST_BIN = ROOT / "target" / "release" / "mbsoas"


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


@pytest.mark.parametrize(
    "fixture_name",
    ["mbsoas_parity.bin", "mbsoas_odd.bin", "mbsoas_scale.bin"],
)
def test_class_a_parity_silicon_c_rust(fixture_name: str) -> None:
    fixture = ROOT / "data" / fixture_name
    si = parse_kv(subprocess.check_output([str(SILICON_BIN), str(fixture)], text=True))
    ci = parse_kv(subprocess.check_output([str(C_BIN), str(fixture)], text=True))
    ri = parse_kv(subprocess.check_output([str(RUST_BIN), "bench-bin", str(fixture)], text=True))

    compare_keys = [k for k in ci if k in si and k not in {"TICKS_TOTAL", "CNTFRQ"}]
    assert len(compare_keys) == 10
    for key in compare_keys:
        diff_sc = abs(si[key] - ci[key])
        diff_sr = abs(si[key] - ri[key])
        diff_cr = abs(ci[key] - ri[key])
        scale = max(1.0, abs(ci[key]))
        assert diff_sc / scale <= 1e-10, f"{fixture_name} {key}: Silicon={si[key]} vs C={ci[key]}"
        assert diff_sr / scale <= 1e-10, f"{fixture_name} {key}: Silicon={si[key]} vs Rust={ri[key]}"
        assert diff_cr / scale <= 1e-10, f"{fixture_name} {key}: C={ci[key]} vs Rust={ri[key]}"
    # Direct absolute diff <= 1e-10 on PV, OAS_BPS, OAD, WAL, CPR, Burnout
    for key in ("BASE_PV_0", "PRICE_AT_OAS", "OAS_BPS", "PRICE_UP", "PRICE_DN", "OAD", "WAL", "MEAN_CPR", "MEAN_BURNOUT"):
        assert abs(si[key] - ci[key]) <= 1e-10, f"{fixture_name} abs {key}: {abs(si[key] - ci[key])}"
        assert abs(si[key] - ri[key]) <= 1e-10, f"{fixture_name} abs {key}: {abs(si[key] - ri[key])}"


def test_deterministic_zero_cpr_and_100_psa_analytical_checks() -> None:
    # CPR = 0% (0% PSA): exact level-pay amortization and PV at yield == WAC == 100.0
    csv_0 = subprocess.check_output(
        [
            str(RUST_BIN),
            "prepay",
            "--wac",
            "0.06",
            "--coupon",
            "0.06",
            "--wam",
            "360",
            "--prepay",
            "psa",
            "--psa",
            "0.0",
        ],
        text=True,
    )
    rows_0 = list(csv.DictReader(io.StringIO(csv_0)))
    assert len(rows_0) == 360
    assert float(rows_0[-1]["end_bal"]) < 1e-7
    tot_prin = sum(float(r["sched_prin"]) + float(r["prepay_prin"]) for r in rows_0)
    assert abs(tot_prin - 100.0) < 1e-6
    wac_m = 0.06 / 12.0
    pv_exact = sum(float(r["total_cf"]) / ((1.0 + wac_m) ** (i + 1)) for i, r in enumerate(rows_0))
    assert abs(pv_exact - 100.0) < 1e-6

    # 100% PSA benchmark: month 1 CPR=0.2%, month 15 CPR=3.0%, month 30+ CPR=6.0%
    csv_100 = subprocess.check_output(
        [
            str(RUST_BIN),
            "prepay",
            "--wac",
            "0.06",
            "--coupon",
            "0.055",
            "--wam",
            "360",
            "--prepay",
            "psa",
            "--psa",
            "1.0",
        ],
        text=True,
    )
    rows_100 = list(csv.DictReader(io.StringIO(csv_100)))
    assert abs(float(rows_100[0]["cpr"]) - 0.002) < 1e-7
    assert abs(float(rows_100[14]["cpr"]) - 0.030) < 1e-7
    assert abs(float(rows_100[29]["cpr"]) - 0.060) < 1e-7
    assert abs(float(rows_100[119]["cpr"]) - 0.060) < 1e-7


def test_krd_sum_equals_oad_and_negative_convexity() -> None:
    for model in ("hw", "lmm"):
        out = json.loads(
            subprocess.check_output(
                [
                    str(RUST_BIN),
                    "pool",
                    "--wac",
                    "0.065",
                    "--coupon",
                    "0.060",
                    "--price",
                    "101.5",
                    "--wam",
                    "360",
                    "--prepay",
                    "hayre",
                    "--model",
                    model,
                    "--paths",
                    "128",
                ],
                text=True,
            )
        )
        assert out["oac"] < 0.0, f"{model} expected negative convexity, got OAC={out['oac']}"
        assert abs(out["krd_sum"] - out["oad"]) <= 0.15, f"{model} krd_sum != oad"
        assert len(out["krd"]) == 10


def test_malformed_and_truncated_input_guards(tmp_path: pathlib.Path) -> None:
    bad_file = tmp_path / "bad_magic.bin"
    bad_file.write_bytes(b"NOTVALID" + b"\x00" * 256)
    for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
        proc = subprocess.run([*binary_cmd, str(bad_file)], check=False, capture_output=True, text=True)
        assert proc.returncode != 0

    trunc_file = tmp_path / "truncated.bin"
    src = (ROOT / "data" / "mbsoas_parity.bin").read_bytes()
    trunc_file.write_bytes(src[:256])
    for binary_cmd in ([str(SILICON_BIN)], [str(C_BIN)], [str(RUST_BIN), "bench-bin"]):
        proc = subprocess.run([*binary_cmd, str(trunc_file)], check=False, capture_output=True, text=True)
        assert proc.returncode != 0

    # Verify numpy finite check on parity binary
    arr = np.frombuffer(src[128:], dtype="<f8")
    assert np.all(np.isfinite(arr))

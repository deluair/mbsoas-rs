"""Compare in-process monthly projections on common, untimed Hull-White scenarios."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/gsw.csv"
RECEIPT = ROOT / "benchmarks/results.json"
FIELDS = [
    "pv",
    "oas_bps",
    "price_at_oas",
    "up",
    "down",
    "oad",
    "oac",
    "wal_years",
    "mean_cpr",
    "mean_burnout",
]
P, M = 256, 360
DY, PRICE = 0.01, 101.5
SEAS = np.array(
    [0.85, 0.88, 0.96, 1.02, 1.09, 1.15, 1.16, 1.13, 1.04, 0.96, 0.89, 0.87]
)


def output(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def history():
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    valid = [
        r
        for r in rows
        if "NA" not in r.values()
        and all(math.isfinite(float(r[f"SVENY{k:02}"])) for k in range(1, 31))
    ]
    ends = {r["Date"][:7]: r for r in valid}

    def ten(r):
        return float(r["SVENY10"])

    selected = [valid[0], max(valid, key=ten), min(valid, key=ten), valid[-1]]
    data = {
        "sha256": digest(DATA),
        "rows": len(rows),
        "columns": len(rows[0]),
        "complete": len(valid),
        "months": len(ends),
        "observed_percent": [
            {k: r[k] for k in ["Date", "SVENY01", "SVENY10", "SVENY30"]}
            for r in selected
        ],
    }
    if (
        data["sha256"] not in (ROOT / "data/MANIFEST.md").read_text()
        or len(ends) != 324
    ):
        raise ValueError("unexpected empirical panel")
    return data, list(ends.values())


def read_scenarios(path, n):
    panel = np.fromfile(path, dtype="<f8").reshape(n, -1)
    start = panel[:, 0].astype(int)
    blocks = panel[:, 1:].reshape(n, 3, M + 2 * M * P)
    # Contiguous month-major panels for the vectorized Python loop.
    delay = blocks[:, :, :M].copy()
    rates = blocks[:, :, M:].reshape(n, 3, 2, M, P).transpose(2, 3, 0, 1, 4).copy()
    return start, delay, *rates


def python_kernel(start, delay, bench, cum):
    n = len(start)
    tpay = np.arange(1, M + 1) / 12 + 24 / 365
    balance = np.full((n, 3, P), 100.0)
    incentive = np.zeros_like(balance)
    monthly = np.empty_like(delay)
    wal = np.zeros(n)
    cpr_sum = np.zeros(n)
    burn_sum = np.zeros(n)
    rate = 0.065 / 12
    payments = -rate / np.expm1(-np.arange(M, 0, -1) * np.log1p(rate))
    for m in range(M):
        refi = np.maximum(0.0001, bench[m] + 0.014)
        ri = 0.04 + 0.51 / (1 + np.exp(-180 * (0.065 - refi - 0.005)))
        burn = 0.35 + 0.65 * np.exp(-6 * incentive)
        cpr = np.minimum(
            0.90, ri * min(1, (m + 1) / 30) * burn * SEAS[(start + m) % 12, None, None]
        )
        cpr_sum += cpr[:, 0].sum(axis=1)
        burn_sum += burn[:, 0].sum(axis=1)
        incentive += np.maximum(0, 0.065 - refi) / 12
        smm = -np.expm1(np.log1p(-cpr) / 12)
        scheduled = np.clip(balance * payments[m] - balance * rate, 0, balance)
        pay = (
            np.minimum(balance, scheduled + (balance - scheduled) * smm)
            if m < M - 1
            else balance
        )
        monthly[:, :, m] = ((pay + balance * (0.06 / 12)) * np.exp(-cum[m])).mean(
            axis=-1
        ) * delay[:, :, m]
        wal += pay[:, 0].sum(axis=-1) * tpay[m]
        balance -= pay
    root = np.array(
        [
            brentq(
                lambda s, base=base: np.sum(base * np.exp(-s * tpay)) - PRICE,
                -0.05,
                0.20,
                xtol=1e-15,
            )
            for base in monthly[:, 0]
        ]
    )
    pv, up, down = (monthly * np.exp(-root[:, None, None] * tpay)).sum(axis=-1).T
    return np.column_stack(
        (
            monthly[:, 0].sum(axis=1),
            root * 1e4,
            pv,
            up,
            down,
            (down - up) / (2 * DY * pv),
            ((up - pv) + (down - pv)) / (DY * DY * pv),
            wal / (100 * P),
            cpr_sum / (M * P),
            burn_sum / (M * P),
        )
    )


def python_runs(args):
    samples = []
    for run in range(10):
        start = time.perf_counter_ns()
        values = python_kernel(*args)
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        if run:
            samples.append(elapsed)
    return {"values": values, "times_ms": samples}


def compare(runs, n):
    values = {k: np.asarray(v.pop("values")) for k, v in runs.items()}
    ref = values["rust"]
    for k, a in values.items():
        if (
            a.shape != (n, len(FIELDS))
            or not np.isfinite(a).all()
            or np.max(abs(a[:, 2] - PRICE)) > 1e-10
        ):
            raise ValueError(f"{k} invalid output or price residual")
        info = runs[k]
        info["max_price_residual"] = float(np.max(abs(a[:, 2] - PRICE)))
        info["median_ms"] = statistics.median(info["times_ms"])
        info["mean_checksum"] = dict(zip(FIELDS, a.mean(axis=0).tolist()))
        info["output_sha256"] = hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()
        info["max_abs_vs_rust"] = dict(zip(FIELDS, abs(a - ref).max(axis=0).tolist()))
    pairwise = {
        f"{a}_vs_{b}": float(abs(x - y).max())
        for i, (a, x) in enumerate(values.items())
        for b, y in list(values.items())[i + 1 :]
    }
    if max(pairwise.values()) > 1e-10:
        raise ValueError(f"failed numerical parity {pairwise}")
    for info in runs.values():
        info["speedup_rust"] = info["median_ms"] / runs["rust"]["median_ms"]
    return {"pairwise": pairwise, "max_abs_diff": max(pairwise.values())}, ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data, ends = history()
    workers = 18
    flags = ["-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror"]
    version = output("rustc", "--version")
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--example", "history"],
        cwd=ROOT,
        check=True,
        env={**os.environ, "RUSTFLAGS": "-C target-cpu=native"},
    )
    with tempfile.TemporaryDirectory() as folder:
        paths = Path(folder) / "scenarios"
        c = Path(folder) / "history"
        subprocess.run(
            ["clang", *flags, "baselines/c/history.c", "-lm", "-pthread", "-o", c],
            cwd=ROOT,
            check=True,
        )
        rust = json.loads(
            output("target/release/examples/history", DATA, paths, str(workers))
        )
        clang = json.loads(output(c, paths, str(len(ends)), str(workers)))
        inputs = read_scenarios(paths, len(ends))
        python = python_runs(inputs)
        data["scenario_sha256"] = digest(paths)
    if rust.pop("dates") != [r["Date"] for r in ends]:
        raise ValueError("inconsistent month selection")
    fit = rust.pop("attribution")
    engines = {"rust": rust, "clang": clang, "python": python}
    parity, results = compare(engines, len(ends))
    receipt = {
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "host": {
            "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
            "logical_cpus": os.cpu_count(),
            "memory_bytes": int(output("sysctl", "-n", "hw.memsize")),
            "system": platform.platform(),
        },
        "versions": {
            "rustc": version,
            "clang": output("clang", "--version").splitlines()[0],
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "Rscript": output("Rscript", "--version")
            if shutil.which("Rscript")
            else None,
        },
        "dataset": data,
        "kernel": {
            "paths": P,
            "months": M,
            "scenarios": 3,
            "path_months": P * M * 3 * len(ends),
            "price": PRICE,
            "bump_bps": 100,
            "native_workers": workers,
            "clang_flags": flags,
            "rust_flags": "-C target-cpu=native",
            "warmups": 1,
            "repeats": 9,
            "includes": "pool projection, spread solve, scenario pricing, OAD, OAC, WAL, mean CPR, mean burnout and native thread startup",
            "excludes": "process startup, parsing, Hull-White and delay factor preparation, serialization, regression",
        },
        "model": {
            "face": 100,
            "wac": 0.065,
            "coupon": 0.06,
            "agency": "FNMA",
            "refi_spread": 0.014,
            "prepay": "HayreParams::default",
            "rate": "HullWhite1F",
            "mean_reversion": 0.05,
            "sigma": 0.012,
            "seed": 42,
            "sobol": True,
            "antithetic": True,
        },
        "attribution": fit,
        "engines": engines,
        "parity": parity,
        "month_end": {
            row["Date"]: dict(zip(FIELDS, values.tolist()))
            for row, values in zip(ends, results)
        },
    }
    for k, v in engines.items():
        print(k, v["median_ms"], "ms", v["speedup_rust"], "x", v["max_abs_vs_rust"])
    if args.check:
        check(receipt)
    else:
        RECEIPT.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def benchmark_rows(receipt):
    for engine, label in (
        ("rust", "Rust"),
        ("clang", "Clang C"),
        ("python", "NumPy / SciPy"),
    ):
        v = receipt["engines"][engine]
        diff = max(v["max_abs_vs_rust"].values())
        yield (
            f"| {label} | {v['median_ms']:.6f} | {v['speedup_rust']:.3f}x | "
            f"{v['mean_checksum']['oas_bps']:.12f} | {diff:.6e} |"
        )


def check(live):
    saved = json.loads(RECEIPT.read_text())
    readme = (ROOT / "README.md").read_text().splitlines()
    for row in benchmark_rows(saved):
        if readme.count(row) != 1:
            raise ValueError(f"README benchmark mismatch: {row}")
    for key in ["dataset", "kernel", "model", "attribution", "month_end", "parity"]:
        if saved[key] != live[key]:
            raise ValueError(f"stale {key} in {RECEIPT.name}")
    for k, actual in live["engines"].items():
        rec = saved["engines"][k]
        samples = rec["times_ms"]
        if (
            len(samples) != 9
            or not all(math.isfinite(x) and x > 0 for x in samples)
            or rec["median_ms"] != statistics.median(samples)
        ):
            raise ValueError(f"invalid timings for {k}")
        if (
            rec["speedup_rust"]
            != rec["median_ms"] / saved["engines"]["rust"]["median_ms"]
        ):
            raise ValueError(f"invalid speedup for {k}")
        for key in [
            "mean_checksum",
            "max_abs_vs_rust",
            "output_sha256",
            "max_price_residual",
        ]:
            if rec[key] != actual[key]:
                raise ValueError(f"{k} stale {key}")


if __name__ == "__main__":
    main()

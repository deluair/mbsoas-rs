"""Unified 4-way benchmark & parity receipt runner for mbsoas-rs (Silicon, Pure Rust, C -O3, Python/NumPy)."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OUTPUT_JSON = ROOT / "benchmarks" / "results.json"
MAXRSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def parse_kv(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            out[k.strip()] = float(v.strip())
        except ValueError:
            pass
    return out


def run_timed(cmd: list[str], warmup: int, repeats: int) -> dict[str, Any]:
    last_stdout = ""
    for _ in range(max(1, warmup)):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        last_stdout = res.stdout

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
        last_stdout = res.stdout

    rss_res = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    m = MAXRSS_RE.search(rss_res.stderr)
    if not m:
        raise RuntimeError(f"Failed to parse maxrss from /usr/bin/time -l:\n{rss_res.stderr}")
    maxrss_bytes = int(m.group(1))
    return {
        "median_ms": round(statistics.median(times_ms), 4),
        "min_ms": round(min(times_ms), 4),
        "max_ms": round(max(times_ms), 4),
        "peak_rss_mib": round(maxrss_bytes / (1024 * 1024), 3),
        "kv": parse_kv(last_stdout),
    }


def count_disassembly_insns(binary_path: pathlib.Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tvj", str(binary_path)], text=True)
    lines = dis.splitlines()
    insns = sum(1 for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln))
    neon_insns = sum(1 for ln in lines if ".2d" in ln)
    return insns, neon_insns


def read_meta(path: pathlib.Path) -> tuple[int, int]:
    raw = path.read_bytes()
    _magic, n_paths, n_months, _flags = struct.unpack("<8s3Q", raw[:32])
    return n_paths, n_months


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mbsoas-rs 4-way scale benchmark")
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run full benchmark into a temporary receipt without overwriting benchmarks/results.json",
    )
    args = parser.parse_args()

    silicon_bin = BUILD_DIR / "silicon_mbsoas"
    c_bin = BUILD_DIR / "c_mbsoas"
    rust_bin = ROOT / "target" / "release" / "mbsoas"
    dataset = DATA_DIR / "mbsoas_scale.bin"

    for req in (silicon_bin, c_bin, rust_bin, dataset):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required benchmark artifact: {req}")

    print("[bench] Running Silicon ARM64+NEON, Pure Rust, and C -O3 on mbsoas_scale.bin...")
    si_res = run_timed([str(silicon_bin), str(dataset)], warmup=1, repeats=5)
    rs_res = run_timed([str(rust_bin), "bench-bin", str(dataset)], warmup=1, repeats=5)
    c_res = run_timed([str(c_bin), str(dataset)], warmup=1, repeats=5)

    compare_keys = [k for k in c_res["kv"] if k in si_res["kv"] and k not in {"TICKS_TOTAL", "CNTFRQ"}]
    pv_keys = [k for k in compare_keys if k != "OAC"]
    max_abs_diff = max(
        max(abs(si_res["kv"][k] - c_res["kv"][k]), abs(si_res["kv"][k] - rs_res["kv"][k]))
        for k in pv_keys
    )
    max_rel_diff = max(
        max(
            abs(si_res["kv"][k] - c_res["kv"][k]) / max(1.0, abs(c_res["kv"][k])),
            abs(si_res["kv"][k] - rs_res["kv"][k]) / max(1.0, abs(rs_res["kv"][k])),
        )
        for k in compare_keys
    )

    n_paths, n_months = read_meta(dataset)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        py_script = tmp / "bench_py.py"
        py_script.write_text(
            f"""
import math, struct, numpy as np

raw = open("{dataset}", "rb").read()
(
    _magic, n_paths, n_months, _flags, init_bal, wac, coupon, mkt_price,
    _delay_yrs, cpr_min, cpr_max, refi_slope, refi_thresh, burn_floor, burn_decay, dy_shift
) = struct.unpack("<8s3Q12d", raw[:128])
off = 128
age_ramp = np.frombuffer(raw, "<f8", n_months, off); off += n_months * 8
seas = np.frombuffer(raw, "<f8", n_months, off); off += n_months * 8
srate = np.frombuffer(raw, "<f8", n_months, off); off += n_months * 8
t_pay = np.frombuffer(raw, "<f8", n_months, off); off += n_months * 8
r_short = np.frombuffer(raw, "<f8", n_months * n_paths, off).reshape(n_months, n_paths); off += n_months * n_paths * 8
refi_rate = np.frombuffer(raw, "<f8", n_months * n_paths, off).reshape(n_months, n_paths)

wac_m = wac / 12.0
cpn_m = coupon / 12.0
inv12 = 1.0 / 12.0
cpr_span = cpr_max - cpr_min
burn_span = 1.0 - burn_floor

def sweep(shift, oas=0.0, cum_r_in=None):
    bal = np.full(n_paths, init_bal, dtype=np.float64)
    cum_inc = np.zeros(n_paths, dtype=np.float64)
    cum_r = np.zeros(n_paths, dtype=np.float64)
    cf_mat = np.empty((n_months, n_paths), dtype=np.float64) if cum_r_in is None else None
    cr_mat = np.empty((n_months, n_paths), dtype=np.float64) if cum_r_in is None else None
    pv = 0.0
    for m in range(n_months):
        refi = refi_rate[m] + shift
        sig = 1.0 / (1.0 + np.exp(-refi_slope * (wac - refi - refi_thresh)))
        ri = cpr_min + cpr_span * sig
        burnout = burn_floor + burn_span * np.exp(-burn_decay * cum_inc)
        cpr = np.clip(ri * age_ramp[m] * burnout * seas[m], 0.0, 0.90)
        cum_inc += np.maximum(0.0, wac - refi) * inv12
        smm = 0.0 if (m + 1 == n_months) else (1.0 - np.exp(inv12 * np.log(1.0 - cpr)))
        sched_prin = np.clip(bal * srate[m] - bal * wac_m, 0.0, bal)
        prepay = np.maximum(0.0, bal - sched_prin) * smm
        tot_prin = np.minimum(bal, sched_prin + prepay)
        cf = tot_prin + bal * cpn_m
        bal = np.maximum(0.0, bal - tot_prin)
        if cum_r_in is None:
            cum_r += r_short[m] * inv12
            cf_mat[m] = cf
            cr_mat[m] = cum_r
            pv += float(np.sum(cf * np.exp(-cum_r)))
        else:
            pv += float(np.sum(cf * np.exp(-(cum_r_in[m] + (shift + oas) * t_pay[m]))))
    return pv / n_paths, cf_mat, cr_mat

pv0, cf_base, cr_base = sweep(0.0)
def f_oas(s):
    return float(np.sum(cf_base * np.exp(-(cr_base + s * t_pay[:, None])))) / n_paths - mkt_price

# Brent root-find
a, b = -0.20, 0.30
fa, fb = f_oas(a), f_oas(b)
if abs(fa) < abs(fb):
    a, b = b, a; fa, fb = fb, fa
c, fc, d, mflag = a, fa, b - a, True
for _ in range(100):
    if abs(fb) <= 1e-13 or abs(b - a) <= 1e-13:
        break
    if abs(fa - fc) > 1e-15 and abs(fb - fc) > 1e-15:
        s = a*fb*fc/((fa-fb)*(fa-fc)) + b*fa*fc/((fb-fa)*(fb-fc)) + c*fa*fb/((fc-fa)*(fc-fb))
    else:
        s = b - fb*(b - a)/(fb - fa)
    lim = (3.0*a + b)/4.0
    if not ((lim < s < b) or (b < s < lim)) or (mflag and abs(s-b) >= 0.5*abs(b-c)) or (not mflag and abs(s-b) >= 0.5*abs(c-d)) or (mflag and abs(b-c) < 1e-13) or (not mflag and abs(c-d) < 1e-13):
        s = 0.5*(a + b); mflag = True
    else:
        mflag = False
    fs = f_oas(s); d, c, fc = c, b, fb
    if fa * fs < 0.0: b, fb = s, fs
    else: a, fa = s, fs
    if abs(fa) < abs(fb): a, b = b, a; fa, fb = fb, fa

oas = b
p0 = f_oas(oas) + mkt_price
pup, _, _ = sweep(dy_shift, oas, cr_base)
pdn, _, _ = sweep(-dy_shift, oas, cr_base)
oad = (pdn - pup) / (2.0 * p0 * dy_shift)
oac = (pdn + pup - 2.0 * p0) / (p0 * dy_shift * dy_shift)
print(f"BASE_PV_0={{pv0:.12f}}")
print(f"OAS_BPS={{oas*10000:.12f}}")
print(f"OAD={{oad:.12f}}")
print(f"OAC={{oac:.12f}}")
""",
            encoding="utf-8",
        )
        print("[bench] Running Python NumPy vectorized baseline on 1,024 paths x 360 months...")
        py_res = run_timed([sys.executable, str(py_script)], warmup=1, repeats=3)

    insns, neon_insns = count_disassembly_insns(silicon_bin)
    bin_bytes = silicon_bin.stat().st_size
    hw_threads = os.cpu_count() or 1

    payload = {
        "repo": "mbsoas-rs",
        "crate": "mbsoas",
        "domain": "finance",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "primary_host": "m5",
        "dataset": {
            "name": "mbsoas_scale",
            "n_paths": n_paths,
            "n_months": n_months,
            "rust_threads": hw_threads,
        },
        "engines": {
            "rust_m5": {
                "median_ms": rs_res["median_ms"],
                "scale_ms_median": rs_res["median_ms"],
                "peak_rss_mib": rs_res["peak_rss_mib"],
            },
            "silicon_m5": {
                "median_ms": si_res["median_ms"],
                "scale_ms_median": si_res["median_ms"],
                "peak_rss_mib": si_res["peak_rss_mib"],
            },
            "c_m5": {
                "median_ms": c_res["median_ms"],
                "scale_ms_median": c_res["median_ms"],
                "peak_rss_mib": c_res["peak_rss_mib"],
            },
            "python_m5": {
                "median_ms": py_res["median_ms"],
                "scale_ms_median": py_res["median_ms"],
                "peak_rss_mib": py_res["peak_rss_mib"],
            },
        },
        "workloads": {
            "scale": {
                "raw_arm64": {
                    "median_ms": si_res["median_ms"],
                    "peak_rss_mib": si_res["peak_rss_mib"],
                },
                "rust": {
                    "median_ms": rs_res["median_ms"],
                    "peak_rss_mib": rs_res["peak_rss_mib"],
                },
                "c_o3": {
                    "median_ms": c_res["median_ms"],
                    "peak_rss_mib": c_res["peak_rss_mib"],
                },
                "python": {
                    "median_ms": py_res["median_ms"],
                    "peak_rss_mib": py_res["peak_rss_mib"],
                },
            }
        },
        "speedups": {
            "rust_vs_python": round(py_res["median_ms"] / rs_res["median_ms"], 2),
            "rust_vs_c": round(c_res["median_ms"] / rs_res["median_ms"], 2),
            "silicon_vs_python": round(py_res["median_ms"] / si_res["median_ms"], 2),
            "silicon_vs_c": round(c_res["median_ms"] / si_res["median_ms"], 2),
        },
        "parity": {
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        },
        "silicon": {
            "binary_bytes": bin_bytes,
            "binary_kib": round(bin_bytes / 1024.0, 2),
            "instructions": insns,
            "neon_instructions": neon_insns,
        },
    }

    if args.check:
        with tempfile.TemporaryDirectory() as tmp_out_dir:
            tmp_out = pathlib.Path(tmp_out_dir) / "results.json"
            tmp_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            check_data = json.loads(tmp_out.read_text(encoding="utf-8"))
            for eng, vals in check_data["engines"].items():
                ms = vals["median_ms"]
                if not (np.isfinite(ms) and ms > 0.0):
                    raise RuntimeError(f"Invalid live timing for {eng}: {ms}")
            if not (np.isfinite(max_abs_diff) and max_abs_diff <= 1e-10):
                raise RuntimeError(f"Parity max_abs_diff={max_abs_diff} > 1e-10")
        committed = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
        for eng in payload["engines"]:
            if eng not in committed.get("engines", {}):
                raise RuntimeError(f"Committed results.json missing engine {eng}")
        print(f"[check] Live benchmark & committed {OUTPUT_JSON} verified (max_abs_diff={max_abs_diff:.3e})")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(args.output, 0o644)
        print(f"[bench] Wrote {args.output}")

    print(
        f"  Silicon={si_res['median_ms']}ms | Rust({hw_threads}T)={rs_res['median_ms']}ms | "
        f"C={c_res['median_ms']}ms | Python={py_res['median_ms']}ms"
    )
    print(f"  Parity max_abs_diff={max_abs_diff:.3e}, max_rel_diff={max_rel_diff:.3e}")


if __name__ == "__main__":
    main()

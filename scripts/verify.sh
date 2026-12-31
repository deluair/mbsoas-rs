#!/usr/bin/env bash
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[Gate 1/6] Zero hosted CI check"
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi
if [[ -n "$(git ls-files .github/workflows)" ]]; then
    echo "Hosted workflows must not be tracked." >&2
    exit 1
fi

echo "[Gate 2/6] Tracked-file hygiene and zero-leakage scan"
if git ls-files | grep -E '(^|/)(\.(status|prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md)|.*\.(log|dta|DONE)|target/.*|__pycache__/.*)$'; then
    echo "Tracked runner or build artifacts" >&2
    exit 1
fi
git ls-files -z | python3 -c 'import pathlib,sys
for name in sys.stdin.buffer.read().split(b"\0"):
    if name and pathlib.Path(name.decode()).stat().st_size>3000000:
        raise SystemExit(f"oversized file: {name!r}")'

python3 - <<'EOF'
import pathlib
import re
import sys

root = pathlib.Path(".")
p_users = "/" + "Users" + "/[A-Za-z0-9_.-]+"
p_vols = "/" + "Volumes" + "/[A-Za-z0-9_.-]+"
private_path_re = re.compile(p_users + "|" + p_vols)
email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
u1 = "rat" + "na"
u2 = "mddeluair" + "hossen"
u3 = "dulalm" + "[45]"
u4 = "mac" + "mini"
u5 = "agent" + "box[23]?"
private_user_re = re.compile(r"\b(" + "|".join((u1, u2, u3, u4, u5)) + r")\b", re.IGNORECASE)
text_suffixes = {".py", ".c", ".h", ".rs", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}

leaks = []
for p in root.rglob("*"):
    if not p.is_file():
        continue
    rel = p.relative_to(root)
    if any(part in {".git", "target", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"} for part in rel.parts):
        continue
    if p.suffix.lower() not in text_suffixes:
        continue
    if rel == pathlib.Path("tests/test_binary_hygiene.py"):
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for label, pat in (("path", private_path_re), ("email", email_re), ("user", private_user_re)):
        for m in pat.finditer(txt):
            leaks.append(f"{rel} [{label}]: {m.group(0)}")
if leaks:
    print("ERROR: Private leaks detected:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)
print("Zero-leakage scan clean.")
EOF

echo "[Gate 3/6] Rust fmt, clippy, release tests, and std-only purity check"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release --locked
cargo build --workspace --release --locked

echo "[Gate 4/6] Silicon ARM64+NEON emission, reproducibility, C -O3 baseline, and dataset manifest"
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_mbsoas.py
TMP_ARM="$(mktemp /tmp/silicon_mbsoas_repro.XXXXXX)"
trap 'rm -f "$TMP_ARM"' EXIT
PYTHONPATH=. python3 silicon/kernel_mbsoas.py --out "$TMP_ARM" > /dev/null
cmp -s build/silicon_mbsoas "$TMP_ARM" || {
    echo "ERROR: silicon_mbsoas binary is not byte-reproducible" >&2
    exit 1
}
rm -f "$TMP_ARM"
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/mbsoas.c -lm -o build/c_mbsoas
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/mbsoas-uv-$UID}"
uv_cmd=(uv run --no-project --python 3.12 --with numpy==2.6.0 --with scipy==1.18.1 --with pytest --with ruff)
"${uv_cmd[@]}" python data/generate_data.py --check

echo "[Gate 5/6] Python lint (ruff) and pytest (binary hygiene + Class A parity)"
"${uv_cmd[@]}" ruff check silicon/ baselines/ tests/ benchmarks/ data/
PYTHONPATH=. "${uv_cmd[@]}" pytest -q tests/

echo "[Gate 6/6] Live benchmark & parity receipt verification (idempotent --check)"
"${uv_cmd[@]}" python benchmarks/run_benchmarks.py --check
python3 - <<'EOF'
import json
import math
import pathlib
import sys

res = json.loads(pathlib.Path("benchmarks/results.json").read_text(encoding="utf-8"))
for eng, vals in res["engines"].items():
    ms = vals["median_ms"]
    if not (math.isfinite(ms) and ms > 0.0):
        print(f"ERROR: invalid timing for {eng}: {ms}", file=sys.stderr)
        sys.exit(1)
max_abs = res["parity"]["max_abs_diff"]
if not (math.isfinite(max_abs) and max_abs <= 1e-10):
    print(f"ERROR: parity max_abs_diff={max_abs} > 1e-10", file=sys.stderr)
    sys.exit(1)
print(f"Verified benchmarks/results.json (max_abs_diff={max_abs:.3e}).")
EOF

echo "ALL 6 GATES PASSED."

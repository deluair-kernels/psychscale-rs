#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/6] Zero hosted GitHub Actions CI & clean repo guard"
if compgen -G ".github/workflows/*.yml" >/dev/null || compgen -G ".github/workflows/*.yaml" >/dev/null; then
    echo "FAIL: Hosted GitHub Actions workflow files detected under .github/workflows/" >&2
    exit 1
fi
JUNK=$(git ls-files | grep -E '(^\.status$|^\.prompt\.txt$|^\.runner\.sh$|^\.run\.log$|^\.events\.jsonl$|^\.last\.md$|\.DONE$|\.log$|\.dta$)' || true)
if [ -n "$JUNK" ]; then
    echo "FAIL: Runner or temporary junk tracked in git: $JUNK" >&2
    exit 1
fi
echo "PASS: Zero hosted CI workflows and zero tracked junk."

echo "==> [2/6] Verify real empirical data files exist in data/"
for f in data/MANIFEST.md data/sipp1991_401k.csv data/nlsw88.csv data/harman74_cor.csv data/us_judge_ratings.csv data/cms_hcris_fy2024_sth.csv; do
    if [ ! -s "$f" ]; then
        echo "FAIL: Missing empirical data file: $f" >&2
        exit 1
    fi
done
echo "PASS: All 5 canonical real empirical datasets and MANIFEST.md present."

echo "==> [3/6] Build & run Rust release tests (cargo test --release with native CPU tuning)"
RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" cargo build --release --bins

echo "==> [4/6] Compile Clang -O3 -mcpu=native C99 reference benchmark"
clang -O3 -mcpu=native -std=c99 -Wall -Wextra -o benchmarks/reference_c benchmarks/reference.c -lm

echo "==> [5/6] Locate Python with NumPy, SciPy & Pandas"
PY_BIN=""
for candidate in "${PYTHON:-}" /tmp/sota-venv/bin/python /usr/local/bin/python3.13 python3.13 python3.12 python3.11 python3; do
    [ -z "$candidate" ] && continue
    if [ -x "$candidate" ] || command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c "import numpy, scipy, pandas" >/dev/null 2>&1; then
            PY_BIN="$candidate"
            break
        fi
    fi
done
if [ -z "$PY_BIN" ]; then
    echo "FAIL: No Python interpreter with numpy, scipy, and pandas found." >&2
    exit 1
fi
echo "Using Python: $PY_BIN"

echo "==> [6/6] Run 5-engine parity & benchmark suite (Rust vs Clang -O3 -mcpu=native vs Python vs R vs StataNow 19.5 SE)"
"$PY_BIN" benchmarks/check.py

echo "ALL LOCAL CI GATES PASSED."

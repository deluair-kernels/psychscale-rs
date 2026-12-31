#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/5] Zero hosted GitHub Actions CI guard"
if compgen -G ".github/workflows/*.yml" >/dev/null || compgen -G ".github/workflows/*.yaml" >/dev/null; then
    echo "FAIL: Hosted GitHub Actions workflow files detected under .github/workflows/" >&2
    exit 1
fi
echo "PASS: Zero hosted CI workflow files."

echo "==> [2/5] Build & run Rust release tests (cargo test --release)"
cargo test --release
cargo build --release --bins

echo "==> [3/5] Compile Clang -O3 C99 reference benchmark"
clang -O3 -std=c99 -Wall -Wextra -o benchmarks/reference_c benchmarks/reference.c -lm

echo "==> [4/5] Locate Python with NumPy & SciPy"
PY_BIN=""
for candidate in "${PYTHON:-}" /usr/local/bin/python3.13 python3.13 python3.12 python3.11 python3; do
    [ -z "$candidate" ] && continue
    if command -v "$candidate" >/dev/null 2>&1; then
        if "$candidate" -c "import numpy, scipy" >/dev/null 2>&1; then
            PY_BIN="$candidate"
            break
        fi
    fi
done
if [ -z "$PY_BIN" ]; then
    echo "FAIL: No Python interpreter with numpy and scipy found." >&2
    exit 1
fi
echo "Using Python: $PY_BIN"

echo "==> [5/5] Run Rust vs Clang -O3 vs Python/NumPy/SciPy parity & benchmark suite"
"$PY_BIN" benchmarks/check.py

echo "ALL LOCAL CI GATES PASSED."

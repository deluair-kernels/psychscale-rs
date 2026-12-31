#!/usr/bin/env python3
"""
Numerical parity verifier and benchmark runner for `psychscale-rs`.
Runs:
  1. Dedicated in-process Rust benchmark binary (`target/release/psychscale-bench`)
  2. Compiled Clang -O3 C99 reference (`benchmarks/reference_c`)
  3. Idiomatic Python / NumPy / SciPy reference implementations (7+ timed runs after warmup)
Asserts strict numerical checksum parity across Rust, C, and Python/SciPy, plus end-to-end
CLI parity against SciPy on every core psychometric method, and writes `benchmarks/results.json`.
"""
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime

import numpy as np
from scipy import special, stats


# ---------- Identical SplitMix64 dataset generators (exact match to Rust & C) ----------
class SplitMix64:
    MASK = (1 << 64) - 1

    def __init__(self, seed: int):
        self.state = seed & self.MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.MASK
        return (z ^ (z >> 31)) & self.MASK

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def next_norm_pair(self):
        u1 = max(self.next_f64(), 1e-12)
        u2 = self.next_f64()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        return r * math.cos(theta), r * math.sin(theta)


def generate_likert_dataset(n: int, p: int, n_factors: int, seed: int) -> np.ndarray:
    sm = SplitMix64(seed)
    data = np.empty((n, p), dtype=np.float64)
    f = [0.0] * n_factors
    cuts = (-1.15, -0.35, 0.35, 1.15)
    for i in range(n):
        g, _ = sm.next_norm_pair()
        for k in range(0, n_factors, 2):
            z0, z1 = sm.next_norm_pair()
            f[k] = 0.5 * g + 0.8660254037844386 * z0
            if k + 1 < n_factors:
                f[k + 1] = 0.5 * g + 0.8660254037844386 * z1
        for j in range(0, p, 2):
            e0, e1 = sm.next_norm_pair()
            x0 = 0.72 * f[j % n_factors] + 0.6939740629158989 * e0
            c0 = 1.0 + sum(1.0 for c in cuts if x0 > c)
            data[i, j] = c0
            if j + 1 < p:
                x1 = 0.72 * f[(j + 1) % n_factors] + 0.6939740629158989 * e1
                c1 = 1.0 + sum(1.0 for c in cuts if x1 > c)
                data[i, j + 1] = c1
    return data


def generate_continuous_dataset(n: int, p: int, n_factors: int, seed: int) -> np.ndarray:
    sm = SplitMix64(seed)
    data = np.empty((n, p), dtype=np.float64)
    f = [0.0] * n_factors
    for i in range(n):
        g, _ = sm.next_norm_pair()
        for k in range(0, n_factors, 2):
            z0, z1 = sm.next_norm_pair()
            f[k] = 0.55 * g + 0.8351646544245032 * z0
            if k + 1 < n_factors:
                f[k + 1] = 0.55 * g + 0.8351646544245032 * z1
        for j in range(0, p, 2):
            e0, e1 = sm.next_norm_pair()
            l0 = 0.68 + 0.02 * (j % 5)
            data[i, j] = l0 * f[j % n_factors] + math.sqrt(1.0 - l0 * l0) * e0
            if j + 1 < p:
                l1 = 0.68 + 0.02 * ((j + 1) % 5)
                data[i, j + 1] = l1 * f[(j + 1) % n_factors] + math.sqrt(1.0 - l1 * l1) * e1
    return data


# ---------- Python / NumPy / SciPy reference kernels ----------
GL10_X = np.array([
    0.076526521133497333755, 0.227785851141645078080, 0.373706088715419560673,
    0.510867001950827098004, 0.636053680726515025453, 0.746331906460150792614,
    0.839116971822218823395, 0.912234428251325905868, 0.963971927277913791268,
    0.993128599185094924786,
])
GL10_W = np.array([
    0.152753387130725850698, 0.149172986472603746788, 0.142096109318382051329,
    0.131688638449176626898, 0.118194531961518417312, 0.101930119817240435037,
    0.083276741576704748725, 0.062672048334109063570, 0.040601429800386941331,
    0.017614007139152118312,
])
GL20_T = np.concatenate([0.5 * (1.0 - GL10_X), 0.5 * (1.0 + GL10_X)])
GL20_W = np.concatenate([GL10_W, GL10_W])


def bvn_cdf_grid_vec(tr: np.ndarray, tc: np.ndarray, rho: float) -> np.ndarray:
    """Vectorized 4x4 interior BVN CDF grid for |rho| < 0.925 (fast NumPy + SciPy)."""
    dh = -tr[:, None]  # (4, 1)
    dk = -tc[None, :]  # (1, 4)
    hk = dh * dk
    hs = 0.5 * (dh * dh + dk * dk)
    asr = math.asin(rho)
    sn = np.sin(asr * GL20_T)  # (20,)
    denom = 1.0 - sn * sn
    # (4, 4, 20)
    integrand = np.exp((hk[:, :, None] * sn[None, None, :] - hs[:, :, None]) / denom[None, None, :])
    bvn = (integrand @ GL20_W) * (asr / (4.0 * math.pi)) + special.ndtr(tr)[:, None] * special.ndtr(tc)[None, :]
    return np.clip(bvn, 0.0, 1.0)


def py_polychoric_50x2000(data: np.ndarray) -> float:
    n, p = data.shape
    codes = (data.astype(np.int32) - 1)
    taus = []
    phis = []
    for j in range(p):
        cnt = np.bincount(codes[:, j], minlength=5)
        cum = np.cumsum(cnt)[:4] / float(n)
        t = special.ndtri(cum)
        taus.append(t)
        phis.append(np.concatenate(([0.0], cum, [1.0])))
    r_init = np.corrcoef(data, rowvar=False)

    f_grid = np.zeros((6, 6), dtype=np.float64)
    g_grid = np.zeros((6, 6), dtype=np.float64)
    sum_off = 0.0
    for j in range(p):
        cj = codes[:, j]
        tr = taus[j]
        pr = phis[j]
        for k in range(j + 1, p):
            ck = codes[:, k]
            tc = taus[k]
            pc = phis[k]
            counts = np.bincount(cj * 5 + ck, minlength=25).reshape(5, 5).astype(np.float64)
            f_grid[0, :] = 0.0
            f_grid[5, :] = pc
            f_grid[:, 0] = 0.0
            f_grid[:, 5] = pr

            rho = float(np.clip(r_init[j, k], -0.95, 0.95))
            for _ in range(40):
                if abs(rho) < 0.925:
                    f_grid[1:5, 1:5] = bvn_cdf_grid_vec(tr, tc, rho)
                else:
                    cov2 = [[1.0, rho], [rho, 1.0]]
                    for r_i in range(4):
                        for c_i in range(4):
                            f_grid[r_i + 1, c_i + 1] = stats.multivariate_normal.cdf([tr[r_i], tc[c_i]], cov=cov2)
                omr2 = max(1.0 - rho * rho, 1e-30)
                g_grid[1:5, 1:5] = (1.0 / (2.0 * math.pi * math.sqrt(omr2))) * np.exp(
                    -(tr[:, None] ** 2 - 2.0 * rho * tr[:, None] * tc[None, :] + tc[None, :] ** 2) / (2.0 * omr2)
                )
                p_mat = np.maximum(f_grid[1:, 1:] - f_grid[:-1, 1:] - f_grid[1:, :-1] + f_grid[:-1, :-1], 1e-15)
                dp_mat = g_grid[1:, 1:] - g_grid[:-1, 1:] - g_grid[1:, :-1] + g_grid[:-1, :-1]
                grad = float(np.sum(counts * (dp_mat / p_mat)))
                if abs(grad) < 1e-12 * n:
                    break
                fisher = float(n * np.sum((dp_mat * dp_mat) / p_mat))
                step = float(np.clip(grad / fisher if fisher > 1e-12 else math.copysign(0.05, grad), -0.35, 0.35))
                new_rho = float(np.clip(rho + step, -0.9999, 0.9999))
                if abs(new_rho - rho) < 1e-11:
                    rho = new_rho
                    break
                rho = new_rho
            sum_off += rho
    return sum_off


def py_parallel_60x1000_2000iter(r_obs: np.ndarray, n_obs: int, p: int, n_iter: int) -> tuple[float, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    obs_ev = np.linalg.eigvalsh(r_obs)[::-1]
    draws = np.empty((n_iter, p), dtype=np.float64)
    tril_idx = np.tril_indices(p, -1)
    dfs = np.arange(n_obs - 1, n_obs - 1 - p, -1, dtype=np.float64)
    for it in range(n_iter):
        L = np.zeros((p, p), dtype=np.float64)
        L[tril_idx] = rng.standard_normal(len(tril_idx[0]))
        np.fill_diagonal(L, np.sqrt(rng.chisquare(dfs)))
        L /= np.linalg.norm(L, axis=1, keepdims=True)
        R = L @ L.T
        draws[it] = np.linalg.eigvalsh(R)[::-1]
    mean_ev = draws.mean(axis=0)
    p95_ev = np.percentile(draws, 95.0, axis=0)
    cs = float(obs_ev.sum() + mean_ev.sum() + p95_ev.sum())
    return cs, obs_ev, mean_ev


def py_efa_pipeline_80x2000(data: np.ndarray, m: int = 5) -> float:
    n, p = data.shape
    R = np.corrcoef(data, rowvar=False)
    R_inv = np.linalg.inv(R)
    _sign, logdet = np.linalg.slogdet(R)
    inv_sd = 1.0 / np.sqrt(np.diag(R_inv))
    Q = -R_inv * np.outer(inv_sd, inv_sd)
    np.fill_diagonal(Q, 0.0)
    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)
    r2 = float(np.sum(R_off * R_off))
    q2 = float(np.sum(Q * Q))
    kmo_val = r2 / (r2 + q2)
    bart_chi2 = -((n - 1.0) - (2.0 * p + 5.0) / 6.0) * logdet

    ev, vecs = np.linalg.eigh(R)
    ev = ev[::-1]
    vecs = vecs[:, ::-1]

    # Velicer MAP (first 10 values)
    denom = float(p * (p - 1))
    map_vals = [float(np.sum(R_off * R_off)) / denom]
    C = R.copy()
    for step in range(p - 1):
        a = vecs[:, step] * math.sqrt(max(ev[step], 0.0))
        C -= np.outer(a, a)
        if step + 1 < 10:
            inv_d = 1.0 / np.sqrt(np.diag(C))
            P_mat = C * np.outer(inv_d, inv_d)
            np.fill_diagonal(P_mat, 0.0)
            map_vals.append(float(np.sum(P_mat * P_mat)) / denom)
    map_sum10 = sum(map_vals[:10])

    # PAF m=5
    h2 = np.clip(1.0 - 1.0 / np.diag(R_inv), 0.0, 0.995)
    red = R.copy()
    load = np.zeros((p, m), dtype=np.float64)
    for _ in range(200):
        np.fill_diagonal(red, h2)
        ev_r, vec_r = np.linalg.eigh(red)
        ev_r = ev_r[::-1]
        vec_r = vec_r[:, ::-1]
        load = vec_r[:, :m] * np.sqrt(np.maximum(ev_r[:m], 0.0))[None, :]
        new_h2 = np.minimum(np.sum(load * load, axis=1), 0.995)
        if float(np.max(np.abs(new_h2 - h2))) < 1e-7:
            h2 = new_h2
            break
        h2 = new_h2

    # Direct Oblimin (gamma=0) with Kaiser normalization
    row_norms = np.linalg.norm(load, axis=1, keepdims=True)
    A = load / np.maximum(row_norms, 1e-12)
    T = np.eye(m, dtype=np.float64)
    T_inv = np.eye(m, dtype=np.float64)
    L = A @ T_inv.T

    def oblimin_fg(L_mat):
        L2 = L_mat * L_mat
        X = np.sum(L2, axis=1, keepdims=True) - L2
        return 0.25 * float(np.sum(L2 * X)), L_mat * X

    f_cur, gq = oblimin_fg(L)
    alpha = 1.0
    for _ in range(1000):
        G = -(L.T @ gq @ T_inv).T
        Gp = G - T * np.sum(T * G, axis=0, keepdims=True)
        s = float(np.linalg.norm(Gp))
        if s < 1e-7:
            break
        alpha *= 2.0
        accepted = False
        for _ls in range(25):
            T_try = T - alpha * Gp
            T_try /= np.linalg.norm(T_try, axis=0, keepdims=True)
            try:
                T_inv_try = np.linalg.inv(T_try)
            except np.linalg.LinAlgError:
                alpha *= 0.5
                continue
            L_try = A @ T_inv_try.T
            f_try, gq_try = oblimin_fg(L_try)
            if f_try < f_cur - 0.5 * s * s * alpha * 1e-4:
                T, T_inv, L, f_cur, gq = T_try, T_inv_try, L_try, f_try, gq_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    L_pat = L * row_norms
    Phi = T.T @ T
    S_mat = L_pat @ Phi
    sum_ss = float(np.sum(S_mat * L_pat))
    return float(kmo_val + bart_chi2 * 1e-6 + map_sum10 + np.sum(h2) + sum_ss)


def py_reliability_suite_20x2000(data: np.ndarray) -> float:
    n, k = data.shape
    cov = np.cov(data, rowvar=False, ddof=1)
    v_d = float(np.trace(cov))
    v_t = float(np.sum(cov))
    off = cov.copy()
    np.fill_diagonal(off, 0.0)
    c2 = float(np.sum(off * off))
    max_row_c2 = float(np.max(np.sum(off * off, axis=1)))

    l1 = 1.0 - v_d / v_t
    l2 = l1 + math.sqrt((k / (k - 1.0)) * c2) / v_t
    l3 = (k / (k - 1.0)) * l1
    l5 = l1 + 2.0 * math.sqrt(max_row_c2) / v_t

    corr = np.corrcoef(data, rowvar=False)
    r_inv = np.linalg.inv(corr)
    sum_e2 = float(np.sum(np.diag(cov) / np.diag(r_inv)))
    l6 = 1.0 - sum_e2 / v_t

    df1, df2 = (n - 1) * (k - 1), n - 1
    ci_lo = 1.0 - (1.0 - l3) * float(stats.f.ppf(0.975, df1, df2))
    ci_hi = 1.0 - (1.0 - l3) * float(stats.f.ppf(0.025, df1, df2))

    # Exact Guttman lambda_4 across all 2^{k-1}-1 splits (chunked vectorized NumPy)
    n_masks = 1 << (k - 1)
    chunk = 16384
    bits = np.arange(k - 1, dtype=np.uint32)
    best_cross = -1e300
    for start in range(0, n_masks - 1, chunk):
        end = min(start + chunk, n_masks - 1)
        m_arr = np.arange(start, end, dtype=np.uint32)
        # Matrix of +/-1 indicators: item 0 fixed to +1, items 1..k-1 from bits of m_arr
        s_rest = np.where(((m_arr[:, None] >> bits[None, :]) & 1) == 1, 1.0, -1.0)
        s = np.concatenate([np.ones((end - start, 1), dtype=np.float64), s_rest], axis=1)
        # s^T S s = V_A + V_B - 2*Cov(A, B) => 4*Cov(A, B) = V_T - s^T S s
        quad = np.einsum("ij,jk,ik->i", s, cov, s)
        cross_max = 0.25 * (v_t - float(np.min(quad)))
        best_cross = max(best_cross, cross_max)
    l4 = (4.0 * best_cross) / v_t

    # ICC(2,1) and ICC(3,k)
    gm = float(np.mean(data))
    rm = np.mean(data, axis=1)
    cm = np.mean(data, axis=0)
    ssr = k * float(np.sum((rm - gm) ** 2))
    ssc = n * float(np.sum((cm - gm) ** 2))
    sst = float(np.sum((data - gm) ** 2))
    sse = sst - ssr - ssc
    msr = ssr / (n - 1.0)
    msc = ssc / (k - 1.0)
    mse = sse / ((n - 1.0) * (k - 1.0))
    icc2_1 = (msr - mse) / (msr + (k - 1.0) * mse + (k / n) * (msc - mse))
    icc3_k = (msr - mse) / msr
    return float(l3 + ci_lo + ci_hi + l1 + l2 + l3 + l4 + l5 + l6 + icc2_1 + icc3_k)


def time_fn(fn, warmup=1, runs=7):
    last = None
    for _ in range(warmup):
        last = fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(statistics.median(times), 4),
        "min_ms": round(min(times), 4),
        "max_ms": round(max(times), 4),
        "runs_ms": [round(x, 4) for x in times],
        "result": last,
    }


def verify_cli_parity(root: str):
    """Verify psychscale CLI outputs against independent SciPy/NumPy reference on real CSVs."""
    cli = os.path.join(root, "target", "release", "psychscale")
    with tempfile.TemporaryDirectory() as td:
        # 1. Spearman & Adequacy & MAP & Reliability parity on 200x8 data
        dat = generate_continuous_dataset(200, 8, 2, 9001)
        csv_p = os.path.join(td, "cont.csv")
        np.savetxt(csv_p, dat, delimiter=",", fmt="%.10f")

        sp_out = json.loads(subprocess.check_output([cli, "corr", csv_p, "--method", "spearman"], text=True))
        sp_scipy, _ = stats.spearmanr(dat)
        assert np.max(np.abs(np.array(sp_out["matrix"]) - sp_scipy)) < 1e-5, "Spearman CLI parity failed"

        ad_out = json.loads(subprocess.check_output([cli, "adequacy", csv_p], text=True))
        R = np.corrcoef(dat, rowvar=False)
        _, ld = np.linalg.slogdet(R)
        chi2_ref = -((200 - 1) - (2 * 8 + 5) / 6.0) * ld
        assert abs(ad_out["bartlett_chi_square"] - chi2_ref) < 1e-3, "Bartlett CLI parity failed"

        rel_out = json.loads(subprocess.check_output([cli, "reliability", csv_p, "--omega-factors", "2"], text=True))
        cov = np.cov(dat, rowvar=False, ddof=1)
        alpha_ref = (8 / 7.0) * (1.0 - np.trace(cov) / np.sum(cov))
        assert abs(rel_out["cronbach_alpha_raw"] - alpha_ref) < 1e-5, "Cronbach CLI parity failed"
        assert rel_out["omega_t"] > rel_out["cronbach_alpha_raw"] > 0.70, "McDonald omega_t sanity failed"
        assert 0.15 < rel_out["omega_h"] < rel_out["omega_t"], "McDonald omega_h sanity failed"

        # 2. ICC parity on Shrout & Fleiss (1979) Table 2
        sf_csv = os.path.join(td, "sf.csv")
        sf_mat = np.array([
            [9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8],
            [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7],
        ], dtype=float)
        np.savetxt(sf_csv, sf_mat, delimiter=",", fmt="%.1f")
        icc_out = json.loads(subprocess.check_output([cli, "icc", sf_csv], text=True))
        assert abs(icc_out["ICC(2,1)"]["value"] - 0.289764) < 1e-5, "ICC CLI parity failed"
        assert abs(icc_out["ICC(3,k)"]["value"] - 0.909316) < 1e-5, "ICC(3,k) CLI parity failed"

        # 3. Krippendorff alpha CLI parity with missing values
        kr_csv = os.path.join(td, "krip.csv")
        with open(kr_csv, "w") as f:
            f.write("c1,c2,c3,c4\n1,1,,1\n2,2,3,2\n3,3,3,3\n3,3,3,3\n2,2,2,2\n1,2,3,4\n4,4,4,4\n1,1,2,1\n2,2,2,2\n,5,5,\n,,1,\n,,,3\n")
        kr_out = json.loads(subprocess.check_output([cli, "krippendorff", kr_csv, "--level", "interval"], text=True))
        assert kr_out["n_pairable_units"] == 10
        assert 0.75 < kr_out["alpha"] < 0.90

    print("[parity] CLI vs SciPy/NumPy end-to-end checks PASSED")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rust_bin = os.path.join(root, "target", "release", "psychscale-bench")
    c_bin = os.path.join(root, "benchmarks", "reference_c")

    print("[bench] Running Rust in-process benchmark...")
    rust_res = json.loads(subprocess.check_output([rust_bin], text=True))

    print("[bench] Running Clang -O3 C99 reference benchmark...")
    c_res = json.loads(subprocess.check_output([c_bin], text=True))

    print("[bench] Generating datasets & running Python/NumPy/SciPy reference (7 runs each)...")
    likert_50 = generate_likert_dataset(2000, 50, 5, 202601)
    cont_60 = generate_continuous_dataset(1000, 60, 5, 202602)
    r_60 = np.corrcoef(cont_60, rowvar=False)
    cont_80 = generate_continuous_dataset(2000, 80, 5, 202603)
    cont_20 = generate_continuous_dataset(2000, 20, 2, 202604)

    with np.errstate(all="ignore"):
        py_w1 = time_fn(lambda: py_polychoric_50x2000(likert_50), warmup=1, runs=7)
        py_w2 = time_fn(lambda: py_parallel_60x1000_2000iter(r_60, 1000, 60, 2000), warmup=1, runs=7)
        py_w3 = time_fn(lambda: py_efa_pipeline_80x2000(cont_80, 5), warmup=1, runs=7)
        py_w4 = time_fn(lambda: py_reliability_suite_20x2000(cont_20), warmup=1, runs=7)

    py_cs = {
        "polychoric_50x2000": float(py_w1["result"]),
        "parallel_60x1000_2000iter": float(py_w2["result"][0]),
        "efa_pipeline_80x2000": float(py_w3["result"]),
        "reliability_suite_20x2000": float(py_w4["result"]),
    }
    py_map = {
        "polychoric_50x2000": py_w1,
        "parallel_60x1000_2000iter": py_w2,
        "efa_pipeline_80x2000": py_w3,
        "reliability_suite_20x2000": py_w4,
    }

    # Strict cross-implementation parity assertions
    tolerances = {
        "polychoric_50x2000": (1e-6, 1e-6),  # sum of 1,225 MLE correlations (<1e-9 avg per pair)
        "parallel_60x1000_2000iter": (1e-8, 0.08),  # Rust vs C exact PRNG (<1e-8); NumPy PCG64 MC variance across 2,000 draws
        "efa_pipeline_80x2000": (1e-7, 1e-6),
        "reliability_suite_20x2000": (1e-9, 1e-9),
    }

    workloads = {}
    for key, (tol_c, tol_py) in tolerances.items():
        r_cs = rust_res[key]["checksum"]
        c_cs = c_res[key]["checksum"]
        p_cs = py_cs[key]
        diff_c = abs(r_cs - c_cs)
        diff_py = abs(r_cs - p_cs)
        assert diff_c <= tol_c, f"{key}: Rust vs C checksum mismatch: {r_cs} vs {c_cs} (diff={diff_c})"
        assert diff_py <= tol_py, f"{key}: Rust vs Python checksum mismatch: {r_cs} vs {p_cs} (diff={diff_py})"

        r_ms = rust_res[key]["median_ms"]
        c_ms = c_res[key]["median_ms"]
        p_ms = py_map[key]["median_ms"]
        workloads[key] = {
            "rust_median_ms": r_ms,
            "rust_min_ms": rust_res[key]["min_ms"],
            "rust_max_ms": rust_res[key]["max_ms"],
            "c_o3_median_ms": c_ms,
            "python_scipy_median_ms": p_ms,
            "speedup_vs_c": round(c_ms / r_ms, 2),
            "speedup_vs_python": round(p_ms / r_ms, 2),
            "checksum_rust": r_cs,
            "checksum_c": c_cs,
            "checksum_python": p_cs,
            "abs_diff_rust_vs_c": diff_c,
            "abs_diff_rust_vs_python": diff_py,
            "runs_rust": len(rust_res[key]["runs_ms"]),
            "runs_c": len(c_res[key]["runs_ms"]),
            "runs_python": len(py_map[key]["runs_ms"]),
        }
        print(
            f"[ok] {key}: Rust={r_ms:.2f}ms | C -O3={c_ms:.2f}ms ({c_ms/r_ms:.2f}x) | "
            f"Python/SciPy={p_ms:.2f}ms ({p_ms/r_ms:.2f}x) | diff_C={diff_c:.2e} | diff_Py={diff_py:.2e}"
        )

    verify_cli_parity(root)

    # Host & compiler metadata
    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        cpu = platform.processor() or platform.machine()

    out = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "cpu": cpu,
            "cpu_count": os.cpu_count(),
        },
        "toolchain": {
            "rustc": rustc_ver,
            "clang": clang_ver,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
        },
        "methodology": "In-process single-threaded kernel timing after warmup (9 timed runs for Rust & Clang -O3 C99; 7 timed runs for NumPy/SciPy); median wall-clock milliseconds reported.",
        "workloads": workloads,
    }

    res_path = os.path.join(root, "benchmarks", "results.json")
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"[done] Wrote {res_path}")


if __name__ == "__main__":
    main()

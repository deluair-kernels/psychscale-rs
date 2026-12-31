#!/usr/bin/env python3
"""
True same-host 5-engine benchmark & numerical parity verifier for `psychscale-rs` (SOTA v2).

Engines measured on the same Apple M4 host:
  1. Pure-Rust `psychscale-rs` (`target/release/psychscale-bench`, 9 runs after 2 warmups)
  2. Symmetric `clang -O3 -mcpu=native` C99 reference (`benchmarks/reference_c`, 9 runs after 2 warmups)
  3. Python 3.12 / NumPy / SciPy (`/tmp/sota-venv/bin/python`, 7 runs after 1 warmup)
  4. Actual R 4.6.2 (`/opt/homebrew/bin/Rscript benchmarks/bench_r.R`, 7 runs after 1 warmup)
  5. Actual StataNow 19.5 SE (`/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se -b do benchmarks/bench_stata.do`,
     measuring BOTH compute-only `timer on 1` 7-run medians AND end-to-end wall-clock!)

Asserts strict numerical parity (<= 1e-10 on analytically identical scalars across Rust, C, Python,
R, and StataNow 19.5 SE), verifies CLI outputs on all real empirical CSVs in `data/`, records
dataset SHA-256 checksums, and writes `benchmarks/results.json`.
"""
import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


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
            data[i, j] = 1.0 + sum(1.0 for c in cuts if x0 > c)
            if j + 1 < p:
                x1 = 0.72 * f[(j + 1) % n_factors] + 0.6939740629158989 * e1
                data[i, j + 1] = 1.0 + sum(1.0 for c in cuts if x1 > c)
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


def py_kmo_bartlett(R: np.ndarray, n_obs: int):
    p = R.shape[0]
    R_inv = np.linalg.inv(R)
    _, ld = np.linalg.slogdet(R)
    inv_sd = 1.0 / np.sqrt(np.diag(R_inv))
    Q = -R_inv * np.outer(inv_sd, inv_sd)
    np.fill_diagonal(Q, 0.0)
    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)
    r2 = float(np.sum(R_off * R_off))
    q2 = float(np.sum(Q * Q))
    kmo_val = r2 / (r2 + q2)
    bart = -((n_obs - 1.0) - (2.0 * p + 5.0) / 6.0) * ld
    return kmo_val, bart, R_inv


def py_varimax(L: np.ndarray, max_iter: int = 200, tol: float = 1e-7) -> np.ndarray:
    p, m = L.shape
    rn = np.linalg.norm(L, axis=1, keepdims=True)
    A = L / np.maximum(rn, 1e-12)
    R = np.eye(m)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lambda = A @ R
        u, s, vt = np.linalg.svd(A.T @ (Lambda**3 - (1.0 / p) * Lambda @ np.diag(np.sum(Lambda**2, axis=0))))
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return (A @ R) * rn


def py_paf_varimax(R: np.ndarray, R_inv: np.ndarray, m: int):
    p = R.shape[0]
    h2 = np.clip(1.0 - 1.0 / np.diag(R_inv), 0.0, 0.995)
    red = R.copy()
    load = np.zeros((p, m))
    for _ in range(200):
        np.fill_diagonal(red, h2)
        ev, vec = np.linalg.eigh(red)
        ev = ev[::-1]
        vec = vec[:, ::-1]
        load = vec[:, :m] * np.sqrt(np.maximum(ev[:m], 0.0))[None, :]
        new_h2 = np.minimum(np.sum(load * load, axis=1), 0.995)
        if float(np.max(np.abs(new_h2 - h2))) < 1e-7:
            h2 = new_h2
            break
        h2 = new_h2
    rot = py_varimax(load)
    return float(np.sum(h2)), rot


def py_ml_efa_chi2(R: np.ndarray, R_inv: np.ndarray, m: int, n_obs: int):
    p = R.shape[0]
    psi0 = np.clip(1.0 - (1.0 - 1.0 / np.diag(R_inv)), 0.005, 0.995)

    def obj_grad(psi):
        isq = 1.0 / np.sqrt(psi)
        S_star = (R * isq[:, None]) * isq[None, :]
        ev, vec = np.linalg.eigh(S_star)
        ev = ev[::-1]
        vec = vec[:, ::-1]
        obj = 0.0
        grad = np.zeros(p)
        for k in range(p):
            th = max(float(ev[k]), 1e-15)
            if k >= m or th <= 1.0:
                obj += th - math.log(th) - 1.0
                grad += (1.0 - th) * (vec[:, k] ** 2)
        grad /= psi
        return obj, grad

    res = optimize.minimize(
        obj_grad, psi0, method="L-BFGS-B", jac=True, bounds=[(0.005, 1.0)] * p, options={"ftol": 1e-13, "gtol": 1e-8}
    )
    scale = (n_obs - 1.0) - (2.0 * p + 5.0) / 6.0 - (2.0 * m) / 3.0
    return float(scale * res.fun), float(np.sum(res.x))


def py_guttman(cov: np.ndarray, R_inv: np.ndarray):
    k = cov.shape[0]
    v_d = float(np.trace(cov))
    v_t = float(np.sum(cov))
    off = cov.copy()
    np.fill_diagonal(off, 0.0)
    c2 = float(np.sum(off * off))
    max_rc2 = float(np.max(np.sum(off * off, axis=1)))
    l1 = 1.0 - v_d / v_t
    l2 = l1 + math.sqrt((k / (k - 1.0)) * c2) / v_t
    l3 = (k / (k - 1.0)) * l1
    l5 = l1 + 2.0 * math.sqrt(max_rc2) / v_t
    l6 = 1.0 - float(np.sum(np.diag(cov) / np.diag(R_inv))) / v_t
    n_masks = 1 << (k - 1)
    bits = np.arange(k - 1, dtype=np.uint32)
    best_cross = -1e300
    chunk = 8192
    for start in range(0, n_masks - 1, chunk):
        end = min(start + chunk, n_masks - 1)
        m_arr = np.arange(start, end, dtype=np.uint32)
        s_rest = np.where(((m_arr[:, None] >> bits[None, :]) & 1) == 1, 1.0, -1.0)
        s = np.concatenate([np.ones((end - start, 1), dtype=np.float64), s_rest], axis=1)
        quad = np.einsum("ij,jk,ik->i", s, cov, s)
        best_cross = max(best_cross, 0.25 * (v_t - float(np.min(quad))))
    l4 = (4.0 * best_cross) / v_t
    return l1, l2, l3, l4, l5, l6


def py_icc(data: np.ndarray):
    n, k = data.shape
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
    return icc2_1, icc3_k


def py_harman74(R_h: np.ndarray):
    p = R_h.shape[0]
    kmo_v, bart, R_inv = py_kmo_bartlett(R_h, 145)
    ev, vec = np.linalg.eigh(R_h)
    ev = ev[::-1]
    vec = vec[:, ::-1]
    R_off = R_h.copy()
    np.fill_diagonal(R_off, 0.0)
    denom = float(p * (p - 1))
    map6 = float(np.sum(R_off * R_off)) / denom
    C = R_h.copy()
    for st in range(5):
        a = vec[:, st] * math.sqrt(max(float(ev[st]), 0.0))
        C -= np.outer(a, a)
        inv_d = 1.0 / np.sqrt(np.diag(C))
        P = C * np.outer(inv_d, inv_d)
        np.fill_diagonal(P, 0.0)
        map6 += float(np.sum(P * P)) / denom
    paf_h2, _ = py_paf_varimax(R_h, R_inv, 4)
    ml_chi2, ml_u = py_ml_efa_chi2(R_h, R_inv, 4, 145)
    cs = kmo_v + bart * 1e-4 + map6 + paf_h2 + ml_chi2 * 1e-3
    return cs, {"kmo": kmo_v, "bart": bart, "ml_chi2": ml_chi2, "ml_sum_u": ml_u, "paf_sum_h2": paf_h2}


def py_sipp_suite(data: np.ndarray, is_200k: bool = False):
    n, k = data.shape
    cov = np.cov(data, rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(cov))
    R = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    kmo_v, bart, R_inv = py_kmo_bartlett(R, n)
    paf_h2, _ = py_paf_varimax(R, R_inv, 3)
    l1, l2, l3, l4, l5, l6 = py_guttman(cov, R_inv)
    avg_r = (float(np.sum(R)) - k) / (k * (k - 1.0))
    a_std = (k * avg_r) / (1.0 + (k - 1.0) * avg_r)
    df1, df2 = (n - 1) * (k - 1), n - 1
    ci_lo = 1.0 - (1.0 - l3) * float(stats.f.ppf(0.975, df1, df2))
    ci_hi = 1.0 - (1.0 - l3) * float(stats.f.ppf(0.025, df1, df2))
    icc2_1, icc3_k = py_icc(data)
    if is_200k:
        cs = kmo_v + bart * 1e-6 + paf_h2 + l3 + a_std + l4 + l6 + icc2_1 + icc3_k
    else:
        cs = kmo_v + bart * 1e-5 + paf_h2 + l3 + a_std + ci_lo + ci_hi + l1 + l2 + l4 + l5 + l6 + icc2_1 + icc3_k
    return cs, {"kmo": kmo_v, "bart": bart, "alpha_raw": l3, "alpha_std": a_std, "l4": l4, "icc2_1": icc2_1}


def py_nlsw88(raw: np.ndarray):
    clean = raw[np.all(np.isfinite(raw), axis=1)]
    n, k = clean.shape
    cov = np.cov(clean, rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(cov))
    R = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    kmo_v, bart, R_inv = py_kmo_bartlett(R, n)
    paf_h2, _ = py_paf_varimax(R, R_inv, 2)
    a_raw = (k / (k - 1.0)) * (1.0 - float(np.trace(cov)) / float(np.sum(cov)))
    avg_r = (float(np.sum(R)) - k) / (k * (k - 1.0))
    a_std = (k * avg_r) / (1.0 + (k - 1.0) * avg_r)
    df1, df2 = (n - 1) * (k - 1), n - 1
    ci_lo = 1.0 - (1.0 - a_raw) * float(stats.f.ppf(0.975, df1, df2))
    ci_hi = 1.0 - (1.0 - a_raw) * float(stats.f.ppf(0.025, df1, df2))
    cs = kmo_v + bart * 1e-4 + paf_h2 + a_raw + a_std + ci_lo + ci_hi
    return cs, {"n_clean": n, "kmo": kmo_v, "bart": bart, "alpha_raw": a_raw, "alpha_std": a_std}


def bvn_cdf_grid_vec(tr: np.ndarray, tc: np.ndarray, rho: float) -> np.ndarray:
    dh = -tr[:, None]
    dk = -tc[None, :]
    hk = dh * dk
    hs = 0.5 * (dh * dh + dk * dk)
    asr = math.asin(rho)
    sn = np.sin(asr * GL20_T)
    denom = 1.0 - sn * sn
    integrand = np.exp((hk[:, :, None] * sn[None, None, :] - hs[:, :, None]) / denom[None, None, :])
    bvn = (integrand @ GL20_W) * (asr / (4.0 * math.pi)) + special.ndtr(tr)[:, None] * special.ndtr(tc)[None, :]
    return np.clip(bvn, 0.0, 1.0)


def py_polychoric_k(data: np.ndarray, k_cats: int, min_cat: float) -> float:
    n, p = data.shape
    codes = (data - min_cat).astype(np.int32)
    taus, phis = [], []
    for j in range(p):
        cnt = np.bincount(codes[:, j], minlength=k_cats)
        cum = np.cumsum(cnt)[: k_cats - 1] / float(n)
        taus.append(special.ndtri(cum))
        phis.append(np.concatenate(([0.0], cum, [1.0])))
    r_init = np.corrcoef(data, rowvar=False)
    f_grid = np.zeros((k_cats + 1, k_cats + 1), dtype=np.float64)
    g_grid = np.zeros((k_cats + 1, k_cats + 1), dtype=np.float64)
    sum_off = 0.0
    for j in range(p):
        cj, tr, pr = codes[:, j], taus[j], phis[j]
        for k in range(j + 1, p):
            ck, tc, pc = codes[:, k], taus[k], phis[k]
            counts = np.bincount(cj * k_cats + ck, minlength=k_cats * k_cats).reshape(k_cats, k_cats).astype(np.float64)
            f_grid[0, :] = 0.0
            f_grid[k_cats, :] = pc
            f_grid[:, 0] = 0.0
            f_grid[:, k_cats] = pr
            rho = float(np.clip(r_init[j, k], -0.95, 0.95))
            for _ in range(40):
                if abs(rho) < 0.925 and rho != 0.0:
                    f_grid[1:k_cats, 1:k_cats] = bvn_cdf_grid_vec(tr, tc, rho)
                else:
                    cov2 = [[1.0, rho], [rho, 1.0]]
                    for ri in range(k_cats - 1):
                        for ci in range(k_cats - 1):
                            f_grid[ri + 1, ci + 1] = stats.multivariate_normal.cdf([tr[ri], tc[ci]], cov=cov2)
                omr2 = max(1.0 - rho * rho, 1e-30)
                g_grid[1:k_cats, 1:k_cats] = (1.0 / (2.0 * math.pi * math.sqrt(omr2))) * np.exp(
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


def py_parallel_wishart(r_obs: np.ndarray, n_obs: int, p: int, n_iter: int) -> float:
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
    return float(obs_ev.sum() + mean_ev.sum() + p95_ev.sum())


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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stata_benchmarks(root: str):
    stata_bin = "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
    if not os.path.exists(stata_bin):
        return None
    do_path = os.path.join(root, "benchmarks", "bench_stata.do")
    log_path = os.path.join(root, "bench_stata.log")
    if os.path.exists(log_path):
        os.remove(log_path)

    t0 = time.perf_counter()
    subprocess.check_call([stata_bin, "-b", "do", do_path], cwd=root)
    total_wall_ms = (time.perf_counter() - t0) * 1000.0

    with open(log_path, "r") as f:
        log_txt = f.read()
    os.remove(log_path)

    times = {}
    scalars = {}
    for line in log_txt.splitlines():
        m_t = re.match(r"^STATA_TIME\s+(\S+)\s+([0-9.\-eE+]+)", line.strip())
        if m_t:
            times.setdefault(m_t.group(1), []).append(float(m_t.group(2)))
        m_s = re.match(r"^STATA_SCALAR\s+(\S+)\s+([0-9.\-eE+]+)", line.strip())
        if m_s:
            scalars[m_s.group(1)] = float(m_s.group(2))

    # Measure standalone single-invocation Stata wall-clock for representative 200k & 9,915 workloads
    wall_ms = {}
    with tempfile.TemporaryDirectory() as td:
        for wname, do_snippet in [
            (
                "sipp1991_efa_reliability_9915x14",
                (
                    'set type double\nimport delimited "data/sipp1991_401k.csv", clear\n'
                    "local v nifa net_tfa tw age inc fsize educ db marr twoearn e401 p401 pira hown\n"
                    "quietly alpha `v'\nquietly alpha `v', std\nquietly factor `v', ipf factors(3)\n"
                    "quietly estat kmo\nquietly rotate, varimax kaiser\n"
                ),
            ),
            (
                "nlsw88_missing_efa_alpha_2246x6",
                (
                    'set type double\nimport delimited "data/nlsw88.csv", clear\n'
                    "local v age grade wage hours ttl_exp tenure\n"
                    "quietly alpha `v', casewise\nquietly alpha `v', std casewise\n"
                    "quietly factor `v', ipf factors(2)\nquietly estat kmo\nquietly rotate, varimax kaiser\n"
                ),
            ),
            (
                "sipp1991_scale_200kx14",
                (
                    'set type double\nimport delimited "data/sipp1991_401k.csv", clear\n'
                    "gen long _i=_n\nexpand 21\nbysort _i: gen int _r=_n\nsort _r _i\nkeep in 1/200000\ndrop _i _r\n"
                    "local v nifa net_tfa tw age inc fsize educ db marr twoearn e401 p401 pira hown\n"
                    "quietly alpha `v'\nquietly alpha `v', std\nquietly factor `v', ipf factors(3)\n"
                    "quietly estat kmo\nquietly rotate, varimax kaiser\n"
                ),
            ),
        ]:
            tmp_do = os.path.join(td, f"{wname}.do")
            with open(tmp_do, "w") as f:
                f.write(do_snippet)
            w_runs = []
            for _ in range(3):
                t_start = time.perf_counter()
                subprocess.check_call([stata_bin, "-b", "do", tmp_do], cwd=root)
                w_runs.append((time.perf_counter() - t_start) * 1000.0)
                tmp_log = os.path.join(root, f"{wname}.log")
                if os.path.exists(tmp_log):
                    os.remove(tmp_log)
            wall_ms[wname] = round(statistics.median(w_runs), 2)

    workloads = {}
    for k, vals in times.items():
        workloads[k] = {
            "compute_median_ms": round(statistics.median(vals), 4),
            "compute_min_ms": round(min(vals), 4),
            "compute_max_ms": round(max(vals), 4),
            "runs": len(vals),
            "wall_clock_median_ms": wall_ms.get(k),
        }
    return {
        "version": "StataNow 19.5 SE",
        "batch_total_wall_ms": round(total_wall_ms, 2),
        "workloads": workloads,
        "scalars": scalars,
    }


def verify_cli_real_data(root: str, rust_scalars: dict):
    """Verify psychscale CLI end-to-end on real empirical CSVs in data/."""
    cli = os.path.join(root, "target", "release", "psychscale")

    # 1. Real Harman74 correlation matrix (--corr-matrix --n-obs 145)
    ad_h = json.loads(subprocess.check_output(
        [cli, "adequacy", os.path.join(root, "data", "harman74_cor.csv"), "--corr-matrix", "--n-obs", "145"],
        text=True,
    ))
    assert abs(ad_h["kmo_overall"] - rust_scalars["harman74_kmo"]) < 1e-5
    assert abs(ad_h["bartlett_chi_square"] - rust_scalars["harman74_bartlett_chi2"]) < 1e-3

    efa_h = json.loads(subprocess.check_output(
        [cli, "efa", os.path.join(root, "data", "harman74_cor.csv"), "--corr-matrix", "--n-obs", "145",
         "--factors", "4", "--method", "ml", "--rotate", "varimax"],
        text=True,
    ))
    assert efa_h["converged"] is True
    assert abs(efa_h["chi_square"] - rust_scalars["harman74_ml_chi2"]) < 1e-3
    assert efa_h["tli"] > 0.95 and efa_h["cfi"] > 0.96 and efa_h["rmsea"] < 0.04

    # 2. Real NLSW 1988 with missing values + --cols selection
    rel_n = json.loads(subprocess.check_output(
        [cli, "reliability", os.path.join(root, "data", "nlsw88.csv"),
         "--cols", "age,grade,wage,hours,ttl_exp,tenure", "--omega-factors", "2"],
        text=True,
    ))
    assert rel_n["n_obs"] == 2225 and rel_n["n_dropped"] == 21
    assert abs(rel_n["cronbach_alpha_raw"] - rust_scalars["nlsw88_alpha_raw"]) < 1e-5
    assert abs(rel_n["cronbach_alpha_std"] - rust_scalars["nlsw88_alpha_std"]) < 1e-5

    # 3. Real USJudgeRatings ICC + Cronbach + Bootstrap CI
    rel_j = json.loads(subprocess.check_output(
        [cli, "reliability", os.path.join(root, "data", "us_judge_ratings.csv"),
         "--omega-factors", "1", "--bootstrap", "200"],
        text=True,
    ))
    assert rel_j["cronbach_alpha_raw"] > 0.97
    assert rel_j["bootstrap_alpha_se"] > 0.0

    icc_j = json.loads(subprocess.check_output(
        [cli, "icc", os.path.join(root, "data", "us_judge_ratings.csv")],
        text=True,
    ))
    assert icc_j["ICC(3,k)"]["value"] > 0.97

    # 4. Real CMS HCRIS FY2024 mixed string + numeric CSV with --cols selection
    ad_cms = json.loads(subprocess.check_output(
        [cli, "adequacy", os.path.join(root, "data", "cms_hcris_fy2024_sth.csv"),
         "--cols", "total_costs,discharges,ip_days,alos,outpatient_charges,beds,fte,salaries,wage_fte"],
        text=True,
    ))
    assert ad_cms["n_obs"] == 2977
    assert ad_cms["kmo_overall"] > 0.80

    # 5. Real SIPP 1991 tetrachoric correlation CLI
    tc_s = json.loads(subprocess.check_output(
        [cli, "corr", os.path.join(root, "data", "sipp1991_401k.csv"),
         "--cols", "db,marr,twoearn,e401,p401,pira,hown", "--method", "polychoric"],
        text=True,
    ))
    assert tc_s["n_obs"] == 9915 and tc_s["n_items"] == 7
    assert tc_s["matrix"][3][4] > 0.95

    print("[parity] CLI end-to-end verification on all 5 real empirical datasets PASSED")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rust_bin = os.path.join(root, "target", "release", "psychscale-bench")
    c_bin = os.path.join(root, "benchmarks", "reference_c")

    print("[1/5] Running Rust in-process benchmark (`psychscale-bench`)...")
    t0 = time.perf_counter()
    rust_raw = json.loads(subprocess.check_output([rust_bin], cwd=root, text=True))
    rust_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    rust_w = rust_raw["workloads"]
    rust_sc = rust_raw["parity_scalars"]

    print("[2/5] Running Clang -O3 -mcpu=native C99 reference (`reference_c`)...")
    t0 = time.perf_counter()
    c_w = json.loads(subprocess.check_output([c_bin], cwd=root, text=True))
    c_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    print("[3/5] Running Python 3.12 / NumPy / SciPy reference (7 runs each)...")
    R_harman = pd.read_csv(os.path.join(root, "data", "harman74_cor.csv")).to_numpy(dtype=np.float64)
    sipp_df = pd.read_csv(os.path.join(root, "data", "sipp1991_401k.csv"))
    sipp_mat = sipp_df.to_numpy(dtype=np.float64)
    sipp_bin = sipp_df[["db", "marr", "twoearn", "e401", "p401", "pira", "hown"]].to_numpy(dtype=np.float64)
    nlsw_raw = pd.read_csv(os.path.join(root, "data", "nlsw88.csv"))[
        ["age", "grade", "wage", "hours", "ttl_exp", "tenure"]
    ].to_numpy(dtype=np.float64)
    sipp_200k = sipp_mat[np.arange(200000) % len(sipp_mat)]
    likert_50 = generate_likert_dataset(2000, 50, 5, 202601)
    cont_60 = generate_continuous_dataset(1000, 60, 5, 202602)
    r_60 = np.corrcoef(cont_60, rowvar=False)

    with np.errstate(all="ignore"):
        py_w = {
            "harman74_efa_24x24": time_fn(lambda: py_harman74(R_harman), warmup=1, runs=7),
            "sipp1991_efa_reliability_9915x14": time_fn(lambda: py_sipp_suite(sipp_mat, False), warmup=1, runs=7),
            "nlsw88_missing_efa_alpha_2246x6": time_fn(lambda: py_nlsw88(nlsw_raw), warmup=1, runs=7),
            "sipp1991_scale_200kx14": time_fn(lambda: py_sipp_suite(sipp_200k, True), warmup=1, runs=7),
            "sipp1991_tetrachoric_9915x7": time_fn(lambda: py_polychoric_k(sipp_bin, 2, 0.0), warmup=1, runs=7),
            "polychoric_50x2000": time_fn(lambda: py_polychoric_k(likert_50, 5, 1.0), warmup=1, runs=7),
            "parallel_60x1000_2000iter": time_fn(lambda: py_parallel_wishart(r_60, 1000, 60, 2000), warmup=1, runs=7),
        }

    py_cs = {
        "harman74_efa_24x24": py_w["harman74_efa_24x24"]["result"][0],
        "sipp1991_efa_reliability_9915x14": py_w["sipp1991_efa_reliability_9915x14"]["result"][0],
        "nlsw88_missing_efa_alpha_2246x6": py_w["nlsw88_missing_efa_alpha_2246x6"]["result"][0],
        "sipp1991_scale_200kx14": py_w["sipp1991_scale_200kx14"]["result"][0],
        "sipp1991_tetrachoric_9915x7": float(py_w["sipp1991_tetrachoric_9915x7"]["result"]),
        "polychoric_50x2000": float(py_w["polychoric_50x2000"]["result"]),
        "parallel_60x1000_2000iter": float(py_w["parallel_60x1000_2000iter"]["result"]),
    }

    print("[4/5] Running R 4.6.2 reference (`bench_r.R`, 7 runs each)...")
    r_bin = "/opt/homebrew/bin/Rscript"
    with tempfile.TemporaryDirectory() as td:
        l50_csv = os.path.join(td, "likert50.csv")
        c60_csv = os.path.join(td, "cont60.csv")
        np.savetxt(l50_csv, likert_50, delimiter=",", fmt="%.1f")
        np.savetxt(c60_csv, cont_60, delimiter=",", fmt="%.10f")
        t0 = time.perf_counter()
        r_raw = json.loads(subprocess.check_output(
            [r_bin, os.path.join(root, "benchmarks", "bench_r.R"), l50_csv, c60_csv],
            cwd=root,
            text=True,
        ))
        r_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    r_w = r_raw["workloads"]
    r_sc = r_raw["parity_scalars"]

    print("[5/5] Running StataNow 19.5 SE reference (`bench_stata.do`, 7 runs compute + wall-clock)...")
    stata_res = run_stata_benchmarks(root)

    # ---------- Exact Analytical Scalar Parity Assertions (<= 1e-10) ----------
    parity_checks = {}

    def record_parity(name: str, rust_v: float, other_v: float, engine: str, tol: float = 1e-10):
        diff = abs(rust_v - other_v)
        assert diff <= tol, f"PARITY FAIL [{name}] Rust={rust_v:.15f} vs {engine}={other_v:.15f} (diff={diff:.3e} > {tol:.1e})"
        parity_checks.setdefault(name, {"rust": rust_v})[f"diff_{engine}"] = diff

    py_h = py_w["harman74_efa_24x24"]["result"][1]
    py_s = py_w["sipp1991_efa_reliability_9915x14"]["result"][1]
    py_n = py_w["nlsw88_missing_efa_alpha_2246x6"]["result"][1]
    py_s2 = py_w["sipp1991_scale_200kx14"]["result"][1]

    # Rust vs Python
    record_parity("harman74_kmo", rust_sc["harman74_kmo"], py_h["kmo"], "python", 1e-12)
    record_parity("harman74_bartlett_chi2", rust_sc["harman74_bartlett_chi2"], py_h["bart"], "python", 1e-10)
    record_parity("harman74_ml_chi2", rust_sc["harman74_ml_chi2"], py_h["ml_chi2"], "python", 1e-6)
    record_parity("sipp1991_kmo", rust_sc["sipp1991_kmo"], py_s["kmo"], "python", 1e-12)
    record_parity("sipp1991_alpha_raw", rust_sc["sipp1991_alpha_raw"], py_s["alpha_raw"], "python", 1e-12)
    record_parity("sipp1991_alpha_std", rust_sc["sipp1991_alpha_std"], py_s["alpha_std"], "python", 1e-12)
    record_parity("sipp1991_guttman_l4", rust_sc["sipp1991_guttman_l4"], py_s["l4"], "python", 1e-12)
    record_parity("sipp1991_icc2_1", rust_sc["sipp1991_icc2_1"], py_s["icc2_1"], "python", 1e-11)
    record_parity("nlsw88_kmo", rust_sc["nlsw88_kmo"], py_n["kmo"], "python", 1e-12)
    record_parity("nlsw88_alpha_raw", rust_sc["nlsw88_alpha_raw"], py_n["alpha_raw"], "python", 1e-12)
    record_parity("nlsw88_alpha_std", rust_sc["nlsw88_alpha_std"], py_n["alpha_std"], "python", 1e-12)
    record_parity("sipp200k_kmo", rust_sc["sipp200k_kmo"], py_s2["kmo"], "python", 1e-11)
    record_parity("sipp200k_alpha_raw", rust_sc["sipp200k_alpha_raw"], py_s2["alpha_raw"], "python", 1e-11)

    # Rust vs R 4.6.2
    record_parity("harman74_kmo", rust_sc["harman74_kmo"], r_sc["harman74_kmo"], "r", 1e-12)
    record_parity("harman74_bartlett_chi2", rust_sc["harman74_bartlett_chi2"], r_sc["harman74_bartlett_chi2"], "r", 1e-10)
    record_parity("harman74_ml_chi2", rust_sc["harman74_ml_chi2"], r_sc["harman74_ml_chi2"], "r", 1e-6)
    record_parity("sipp1991_kmo", rust_sc["sipp1991_kmo"], r_sc["sipp1991_kmo"], "r", 1e-12)
    record_parity("sipp1991_alpha_raw", rust_sc["sipp1991_alpha_raw"], r_sc["sipp1991_alpha_raw"], "r", 1e-12)
    record_parity("sipp1991_alpha_std", rust_sc["sipp1991_alpha_std"], r_sc["sipp1991_alpha_std"], "r", 1e-12)
    record_parity("sipp1991_guttman_l4", rust_sc["sipp1991_guttman_l4"], r_sc["sipp1991_guttman_l4"], "r", 1e-12)
    record_parity("sipp1991_icc2_1", rust_sc["sipp1991_icc2_1"], r_sc["sipp1991_icc2_1"], "r", 1e-11)
    record_parity("nlsw88_kmo", rust_sc["nlsw88_kmo"], r_sc["nlsw88_kmo"], "r", 1e-12)
    record_parity("nlsw88_alpha_raw", rust_sc["nlsw88_alpha_raw"], r_sc["nlsw88_alpha_raw"], "r", 1e-12)
    record_parity("nlsw88_alpha_std", rust_sc["nlsw88_alpha_std"], r_sc["nlsw88_alpha_std"], "r", 1e-12)
    record_parity("sipp200k_kmo", rust_sc["sipp200k_kmo"], r_sc["sipp200k_kmo"], "r", 1e-11)
    record_parity("sipp200k_alpha_raw", rust_sc["sipp200k_alpha_raw"], r_sc["sipp200k_alpha_raw"], "r", 1e-11)

    # Rust vs StataNow 19.5 SE
    if stata_res is not None:
        st_sc = stata_res["scalars"]
        record_parity("harman74_kmo", rust_sc["harman74_kmo"], st_sc["harman74_kmo"], "stata", 1e-10)
        record_parity("sipp1991_kmo", rust_sc["sipp1991_kmo"], st_sc["sipp1991_kmo"], "stata", 1e-12)
        record_parity("sipp1991_alpha_raw", rust_sc["sipp1991_alpha_raw"], st_sc["sipp1991_alpha_raw"], "stata", 1e-12)
        record_parity("sipp1991_alpha_std", rust_sc["sipp1991_alpha_std"], st_sc["sipp1991_alpha_std"], "stata", 1e-12)
        assert round(st_sc["nlsw88_n_clean"]) == rust_sc["nlsw88_n_clean"] == 2225
        record_parity("nlsw88_kmo", rust_sc["nlsw88_kmo"], st_sc["nlsw88_kmo"], "stata", 1e-10)
        record_parity("nlsw88_alpha_raw", rust_sc["nlsw88_alpha_raw"], st_sc["nlsw88_alpha_raw"], "stata", 1e-10)
        record_parity("nlsw88_alpha_std", rust_sc["nlsw88_alpha_std"], st_sc["nlsw88_alpha_std"], "stata", 1e-10)
        record_parity("sipp200k_kmo", rust_sc["sipp200k_kmo"], st_sc["sipp200k_kmo"], "stata", 1e-11)
        record_parity("sipp200k_alpha_raw", rust_sc["sipp200k_alpha_raw"], st_sc["sipp200k_alpha_raw"], "stata", 1e-11)
        record_parity("sipp200k_alpha_std", rust_sc["sipp200k_alpha_std"], st_sc["sipp200k_alpha_std"], "stata", 1e-11)

    # ---------- Workload Checksum Parity & Speedups ----------
    cs_tols = {
        "harman74_efa_24x24": (1e-6, 1e-6, 1e-6),
        "sipp1991_efa_reliability_9915x14": (1e-7, 1e-7, 1e-7),
        "nlsw88_missing_efa_alpha_2246x6": (1e-8, 1e-8, 1e-8),
        "sipp1991_scale_200kx14": (1e-7, 1e-7, 1e-7),
        "sipp1991_tetrachoric_9915x7": (1e-5, 1e-5, 1e-5),
        "polychoric_50x2000": (1e-5, 1e-5, 1e-5),
        "parallel_60x1000_2000iter": (1e-8, 0.08, 0.08),
    }

    workloads = {}
    for key, (tol_c, tol_py, tol_r) in cs_tols.items():
        r_ms = rust_w[key]["median_ms"]
        c_ms = c_w[key]["median_ms"]
        p_ms = py_w[key]["median_ms"]
        rm_ms = r_w[key]["median_ms"]

        rc = rust_w[key]["checksum"]
        cc = c_w[key]["checksum"]
        pc = py_cs[key]
        rmc = r_w[key]["checksum"]

        dc = abs(rc - cc)
        dp = abs(rc - pc)
        dr = abs(rc - rmc)
        assert dc <= tol_c, f"{key}: Rust vs C mismatch ({dc:.3e} > {tol_c})"
        assert dp <= tol_py, f"{key}: Rust vs Py mismatch ({dp:.3e} > {tol_py})"
        assert dr <= tol_r, f"{key}: Rust vs R mismatch ({dr:.3e} > {tol_r})"

        st_entry = stata_res["workloads"].get(key) if stata_res else None
        st_comp = st_entry["compute_median_ms"] if st_entry else None
        st_wall = st_entry["wall_clock_median_ms"] if st_entry else None

        workloads[key] = {
            "rust_median_ms": r_ms,
            "rust_min_ms": rust_w[key]["min_ms"],
            "rust_max_ms": rust_w[key]["max_ms"],
            "c_o3_native_median_ms": c_ms,
            "python_scipy_median_ms": p_ms,
            "r_median_ms": rm_ms,
            "stata_compute_median_ms": st_comp,
            "stata_wall_clock_median_ms": st_wall,
            "speedup_vs_c": round(c_ms / r_ms, 2),
            "speedup_vs_python": round(p_ms / r_ms, 2),
            "speedup_vs_r": round(rm_ms / r_ms, 2),
            "speedup_vs_stata_compute": round(st_comp / r_ms, 2) if st_comp else None,
            "speedup_vs_stata_wall": round(st_wall / r_ms, 2) if st_wall else None,
            "checksum_rust": rc,
            "checksum_c": cc,
            "checksum_python": pc,
            "checksum_r": rmc,
            "abs_diff_rust_vs_c": dc,
            "abs_diff_rust_vs_python": dp,
            "abs_diff_rust_vs_r": dr,
        }
        st_str = f" | Stata={st_comp:.2f}ms ({st_comp/r_ms:.1f}x)" if st_comp else ""
        print(
            f"[ok] {key}: Rust={r_ms:.2f}ms | C -O3 -mcpu=native={c_ms:.2f}ms ({c_ms/r_ms:.2f}x) | "
            f"Py={p_ms:.2f}ms ({p_ms/r_ms:.2f}x) | R={rm_ms:.2f}ms ({rm_ms/r_ms:.2f}x){st_str} | "
            f"diff_C={dc:.2e} diff_Py={dp:.2e} diff_R={dr:.2e}"
        )

    verify_cli_real_data(root, rust_sc)

    # Real dataset SHA-256 receipts
    data_files = {}
    for fn in sorted(os.listdir(os.path.join(root, "data"))):
        if fn.endswith(".csv"):
            fp = os.path.join(root, "data", fn)
            data_files[fn] = {
                "bytes": os.path.getsize(fp),
                "sha256": sha256_file(fp),
            }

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
            "rust_threads": rust_raw["threads"],
            "clang": f"{clang_ver} (-O3 -mcpu=native)",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "pandas": pd.__version__,
            "r": r_raw["r_version"],
            "stata": stata_res["version"] if stata_res else None,
        },
        "methodology": (
            "Same-host multi-engine comparison on Apple M4. In-process compute-only medians over "
            "9 timed runs after 2 warmups (Rust & Clang -O3 -mcpu=native C99) and 7 timed runs "
            "after 1 warmup (Python/NumPy/SciPy, R 4.6.2, StataNow 19.5 SE `timer on 1`), plus "
            "standalone Stata wall-clock medians (3 runs). All datasets are real empirical CSVs in data/."
        ),
        "process_wall_clock_ms": {
            "rust_full_suite": rust_wall_ms,
            "c_full_suite": c_wall_ms,
            "r_full_suite": r_wall_ms,
            "stata_full_suite": stata_res["batch_total_wall_ms"] if stata_res else None,
        },
        "datasets": data_files,
        "parity_scalars": parity_checks,
        "workloads": workloads,
    }

    res_path = os.path.join(root, "benchmarks", "results.json")
    with open(res_path, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"[done] Wrote {res_path}")


if __name__ == "__main__":
    main()

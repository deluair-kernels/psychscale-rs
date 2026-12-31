* Actual StataNow 19.5 SE same-host psychometric benchmark & parity script.
* Runs 7 timed compute-only iterations (after 1 warmup) per real empirical workload
* using Stata's native built-in `factormat`, `factor`, `rotate`, `estat kmo`, and `alpha`.
* Note: run via `stata-se -b do benchmarks/bench_stata.do`.

version 19.5
set more off
set type double
set matsize 800

* ============================================================================
* W1: Real Harman74 (24x24, N=145) — factormat ML(4) + estat kmo + Varimax
* ============================================================================
import delimited "data/harman74_cor.csv", clear
mkmat _all, matrix(R_raw)
matrix R_h = 0.5 * (R_raw + R_raw')
local cnames : colnames R_h
matrix rownames R_h = `cnames'

* Warmup
quietly factormat R_h, n(145) ml factors(4)
quietly estat kmo
quietly rotate, varimax kaiser

forvalues run = 1/7 {
    timer clear 1
    timer on 1
    quietly factormat R_h, n(145) ml factors(4)
    quietly estat kmo
    local h_kmo = r(kmo)
    local h_chi2 = e(chi2_1)
    quietly rotate, varimax kaiser
    timer off 1
    quietly timer list 1
    display "STATA_TIME harman74_efa_24x24 " %14.6f (r(t1) * 1000.0)
}
display "STATA_SCALAR harman74_kmo " %20.15f `h_kmo'
display "STATA_SCALAR harman74_ml_chi2 " %20.15f `h_chi2'

* ============================================================================
* W2: Real SIPP 1991 (9,915 x 14) — alpha (raw + std) + factor IPF(3) + estat kmo + Varimax
* ============================================================================
import delimited "data/sipp1991_401k.csv", clear
local sippvars nifa net_tfa tw age inc fsize educ db marr twoearn e401 p401 pira hown

* Warmup
quietly alpha `sippvars'
quietly alpha `sippvars', std
quietly factor `sippvars', ipf factors(3)
quietly estat kmo
quietly rotate, varimax kaiser

forvalues run = 1/7 {
    timer clear 1
    timer on 1
    quietly alpha `sippvars'
    local s_araw = r(alpha)
    quietly alpha `sippvars', std
    local s_astd = r(alpha)
    quietly factor `sippvars', ipf factors(3)
    quietly estat kmo
    local s_kmo = r(kmo)
    quietly rotate, varimax kaiser
    timer off 1
    quietly timer list 1
    display "STATA_TIME sipp1991_efa_reliability_9915x14 " %14.6f (r(t1) * 1000.0)
}
display "STATA_SCALAR sipp1991_kmo " %20.15f `s_kmo'
display "STATA_SCALAR sipp1991_alpha_raw " %20.15f `s_araw'
display "STATA_SCALAR sipp1991_alpha_std " %20.15f `s_astd'

* ============================================================================
* W3: Real NLSW 1988 (2,246 -> 2,225 listwise, 6 items) — alpha casewise + factor IPF(2) + estat kmo + Varimax
* ============================================================================
import delimited "data/nlsw88.csv", clear
local nlswvars age grade wage hours ttl_exp tenure

* Warmup
quietly alpha `nlswvars', casewise
quietly alpha `nlswvars', std casewise
quietly factor `nlswvars', ipf factors(2)
quietly estat kmo
quietly rotate, varimax kaiser

forvalues run = 1/7 {
    timer clear 1
    timer on 1
    quietly alpha `nlswvars', casewise
    local n_araw = r(alpha)
    quietly alpha `nlswvars', std casewise
    local n_astd = r(alpha)
    quietly factor `nlswvars', ipf factors(2)
    local n_obs = e(N)
    quietly estat kmo
    local n_kmo = r(kmo)
    quietly rotate, varimax kaiser
    timer off 1
    quietly timer list 1
    display "STATA_TIME nlsw88_missing_efa_alpha_2246x6 " %14.6f (r(t1) * 1000.0)
}
display "STATA_SCALAR nlsw88_n_clean " %12.0f `n_obs'
display "STATA_SCALAR nlsw88_kmo " %20.15f `n_kmo'
display "STATA_SCALAR nlsw88_alpha_raw " %20.15f `n_araw'
display "STATA_SCALAR nlsw88_alpha_std " %20.15f `n_astd'

* ============================================================================
* W4: Large-Scale Empirical Stress Workload — Real SIPP 1991 expanded to N=200,000 x 14
*     (exact modulo tiling matching Rust, C, Python, and R: row i = base[i mod 9915])
* ============================================================================
import delimited "data/sipp1991_401k.csv", clear
gen long _orig_idx = _n
expand 21
bysort _orig_idx: gen int _rep = _n
sort _rep _orig_idx
keep in 1/200000
drop _orig_idx _rep

* Warmup
quietly alpha `sippvars'
quietly alpha `sippvars', std
quietly factor `sippvars', ipf factors(3)
quietly estat kmo
quietly rotate, varimax kaiser

forvalues run = 1/7 {
    timer clear 1
    timer on 1
    quietly alpha `sippvars'
    local s2_araw = r(alpha)
    quietly alpha `sippvars', std
    local s2_astd = r(alpha)
    quietly factor `sippvars', ipf factors(3)
    quietly estat kmo
    local s2_kmo = r(kmo)
    quietly rotate, varimax kaiser
    timer off 1
    quietly timer list 1
    display "STATA_TIME sipp1991_scale_200kx14 " %14.6f (r(t1) * 1000.0)
}
display "STATA_SCALAR sipp200k_kmo " %20.15f `s2_kmo'
display "STATA_SCALAR sipp200k_alpha_raw " %20.15f `s2_araw'
display "STATA_SCALAR sipp200k_alpha_std " %20.15f `s2_astd'

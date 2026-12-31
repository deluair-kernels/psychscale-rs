#!/usr/bin/env Rscript
# Actual R 4.6.2 multi-engine benchmark & parity script for psychscale-rs (SOTA v2).
# Uses base R stats (cor, cov, factanal, varimax, eigen, qf) + data.table::fread.
# Times 7 runs after 1 warmup per workload (in-process compute-only) and prints JSON.

suppressPackageStartupMessages({
  library(data.table)
})

# ---------- Core R psychometric kernels ----------
r_kmo <- function(R) {
  Rinv <- solve(R)
  inv_sd <- 1.0 / sqrt(diag(Rinv))
  Q <- -Rinv * outer(inv_sd, inv_sd)
  diag(Q) <- 0.0
  Roff <- R
  diag(Roff) <- 0.0
  r2 <- sum(Roff * Roff)
  q2 <- sum(Q * Q)
  r2 / (r2 + q2)
}

r_bartlett <- function(R, n_obs) {
  p <- nrow(R)
  ld <- as.numeric(determinant(R, logarithm = TRUE)$modulus)
  -((n_obs - 1.0) - (2.0 * p + 5.0) / 6.0) * ld
}

r_velicer_map_first6 <- function(R) {
  p <- nrow(R)
  eig <- eigen(R, symmetric = TRUE)
  denom <- p * (p - 1.0)
  Roff <- R
  diag(Roff) <- 0.0
  out <- numeric(6)
  out[1] <- sum(Roff * Roff) / denom
  C <- R
  for (m in 1:5) {
    a <- eig$vectors[, m] * sqrt(max(eig$values[m], 0.0))
    C <- C - tcrossprod(a)
    inv_d <- 1.0 / sqrt(diag(C))
    P <- C * outer(inv_d, inv_d)
    diag(P) <- 0.0
    out[m + 1] <- sum(P * P) / denom
  }
  out
}

r_paf <- function(R, m, max_iter = 200L, tol = 1e-7) {
  p <- nrow(R)
  Rinv <- solve(R)
  h2 <- pmin(pmax(1.0 - 1.0 / diag(Rinv), 0.0), 0.995)
  red <- R
  load <- matrix(0.0, p, m)
  for (it in seq_len(max_iter)) {
    diag(red) <- h2
    eig <- eigen(red, symmetric = TRUE)
    ev <- pmax(eig$values[seq_len(m)], 0.0)
    load <- eig$vectors[, seq_len(m), drop = FALSE] %*% diag(sqrt(ev), m)
    new_h2 <- pmin(rowSums(load * load), 0.995)
    if (max(abs(new_h2 - h2)) < tol) {
      h2 <- new_h2
      break
    }
    h2 <- new_h2
  }
  list(loadings = load, communalities = h2)
}

r_cronbach_feldt <- function(X, conf = 0.95) {
  n <- nrow(X); k <- ncol(X)
  S <- cov(X)
  v_d <- sum(diag(S))
  v_t <- sum(S)
  raw_a <- (k / (k - 1.0)) * (1.0 - v_d / v_t)
  R <- cov2cor(S)
  avg_r <- (sum(R) - k) / (k * (k - 1.0))
  std_a <- (k * avg_r) / (1.0 + (k - 1.0) * avg_r)
  sig <- 1.0 - conf
  df1 <- (n - 1.0) * (k - 1.0)
  df2 <- n - 1.0
  ci_lo <- 1.0 - (1.0 - raw_a) * qf(1.0 - 0.5 * sig, df1, df2)
  ci_hi <- 1.0 - (1.0 - raw_a) * qf(0.5 * sig, df1, df2)
  list(raw = raw_a, std = std_a, ci_lo = ci_lo, ci_hi = ci_hi, cov = S, corr = R)
}

r_guttman <- function(S, R) {
  k <- nrow(S)
  v_d <- sum(diag(S))
  v_t <- sum(S)
  Soff <- S; diag(Soff) <- 0.0
  c2 <- sum(Soff * Soff)
  max_rc2 <- max(rowSums(Soff * Soff))
  l1 <- 1.0 - v_d / v_t
  l2 <- l1 + sqrt((k / (k - 1.0)) * c2) / v_t
  l3 <- (k / (k - 1.0)) * l1
  l5 <- l1 + 2.0 * sqrt(max_rc2) / v_t
  Rinv <- solve(R)
  l6 <- 1.0 - sum(diag(S) / diag(Rinv)) / v_t
  # Exact lambda_4 over all 2^{k-1}-1 splits (chunked vectorized)
  n_masks <- bitwShiftL(1L, k - 1L)
  best_cross <- -1e300
  bits <- 0:(k - 2L)
  chunk <- 4096L
  start <- 0L
  while (start < n_masks - 1L) {
    end <- min(start + chunk - 1L, n_masks - 2L)
    m_vec <- start:end
    nr <- length(m_vec)
    Smat <- matrix(1.0, nrow = nr, ncol = k)
    for (b in bits) {
      Smat[, b + 2L] <- ifelse(bitwAnd(bitwShiftR(m_vec, b), 1L) == 1L, 1.0, -1.0)
    }
    quad <- rowSums((Smat %*% S) * Smat)
    best_cross <- max(best_cross, 0.25 * (v_t - min(quad)))
    start <- end + 1L
  }
  l4 <- (4.0 * best_cross) / v_t
  list(l1 = l1, l2 = l2, l3 = l3, l4 = l4, l5 = l5, l6 = l6)
}

r_icc <- function(X) {
  n <- nrow(X); k <- ncol(X)
  gm <- mean(X)
  rm <- rowMeans(X)
  cm <- colMeans(X)
  ssr <- k * sum((rm - gm)^2)
  ssc <- n * sum((cm - gm)^2)
  sst <- sum((X - gm)^2)
  sse <- sst - ssr - ssc
  msr <- ssr / (n - 1.0)
  msc <- ssc / (k - 1.0)
  mse <- sse / ((n - 1.0) * (k - 1.0))
  icc2_1 <- (msr - mse) / (msr + (k - 1.0) * mse + (k / n) * (msc - mse))
  icc3_k <- (msr - mse) / msr
  list(icc2_1 = icc2_1, icc3_k = icc3_k)
}

# Bivariate normal CDF + PDF grid (20-pt GL, matching Rust/C/Python)
GL10_X <- c(
  0.076526521133497333755, 0.227785851141645078080, 0.373706088715419560673,
  0.510867001950827098004, 0.636053680726515025453, 0.746331906460150792614,
  0.839116971822218823395, 0.912234428251325905868, 0.963971927277913791268,
  0.993128599185094924786
)
GL10_W <- c(
  0.152753387130725850698, 0.149172986472603746788, 0.142096109318382051329,
  0.131688638449176626898, 0.118194531961518417312, 0.101930119817240435037,
  0.083276741576704748725, 0.062672048334109063570, 0.040601429800386941331,
  0.017614007139152118312
)
GL20_T <- c(0.5 * (1.0 - GL10_X), 0.5 * (1.0 + GL10_X))
GL20_W <- c(GL10_W, GL10_W)

r_bvn_cdf_scalar <- function(h, k, rho) {
  if (rho == 0.0) return(pnorm(h) * pnorm(k))
  dh <- -h; dk <- -k; hk <- dh * dk
  if (abs(rho) < 0.925) {
    hs <- 0.5 * (dh * dh + dk * dk)
    asr <- asin(rho)
    sn <- sin(asr * GL20_T)
    val <- sum(GL20_W * exp((sn * hk - hs) / (1.0 - sn * sn))) * asr / (4.0 * pi) + pnorm(h) * pnorm(k)
    return(min(max(val, 0.0), 1.0))
  }
  # High-rho Genz (2004) branch
  dh_eff <- dh; dk_eff <- dk; hk_eff <- hk
  if (rho < 0.0) { dk_eff <- -dk_eff; hk_eff <- -hk_eff }
  ass <- (1.0 - rho) * (1.0 + rho); a <- sqrt(ass)
  bs <- (dh_eff - dk_eff)^2
  cc <- (4.0 - hk_eff) / 8.0; dd <- (12.0 - hk_eff) / 16.0
  asr <- -(bs / ass + hk_eff) / 2.0
  bvn <- 0.0
  if (asr > -100.0) bvn <- a * exp(asr) * (1.0 - cc * (bs - ass) * (1.0 - dd * bs / 5.0) / 3.0 + cc * dd * ass * ass / 5.0)
  if (-hk_eff < 100.0) {
    bb <- sqrt(bs)
    bvn <- bvn - exp(-hk_eff / 2.0) * sqrt(2.0 * pi) * pnorm(-bb / a) * bb * (1.0 - cc * bs * (1.0 - dd * bs / 5.0) / 3.0)
  }
  xs <- a * GL20_T
  xs2 <- xs * xs
  rs <- sqrt(1.0 - xs2)
  asr_i <- -(bs / xs2 + hk_eff) / 2.0
  ok <- asr_i > -100.0
  if (any(ok)) {
    term <- exp(-hk_eff * (1.0 - rs[ok]) / (2.0 * (1.0 + rs[ok]))) / rs[ok] - (1.0 + cc * xs2[ok] * (1.0 + dd * xs2[ok]))
    bvn <- bvn + 0.5 * a * sum(GL20_W[ok] * exp(asr_i[ok]) * term)
  }
  bvn <- -bvn / (2.0 * pi)
  if (rho > 0.0) {
    bvn <- bvn + pnorm(-max(dh_eff, dk_eff))
  } else {
    bvn <- -bvn
    if (dk_eff > dh_eff) bvn <- bvn + pnorm(dk_eff) - pnorm(dh_eff)
  }
  min(max(bvn, 0.0), 1.0)
}

r_polychoric_matrix <- function(X) {
  n <- nrow(X); p <- ncol(X)
  cats <- vector("list", p); taus <- vector("list", p); phis <- vector("list", p)
  codes <- matrix(0L, n, p)
  for (j in seq_len(p)) {
    u <- sort(unique(X[, j]))
    cats[[j]] <- u
    idx <- match(X[, j], u)
    codes[, j] <- idx
    cnt <- tabulate(idx, nbins = length(u))
    cum <- cumsum(cnt)[-length(u)] / n
    taus[[j]] <- qnorm(cum)
    phis[[j]] <- c(0.0, cum, 1.0)
  }
  r_init <- cor(X)
  sum_off <- 0.0
  for (j in seq_len(p - 1L)) {
    kr <- length(cats[[j]]); tr <- taus[[j]]; pr <- phis[[j]]; cj <- codes[, j]
    for (k in (j + 1L):p) {
      kc <- length(cats[[k]]); tc <- taus[[k]]; pc <- phis[[k]]; ck <- codes[, k]
      tbl <- matrix(as.numeric(tabulate((cj - 1L) * kc + ck, nbins = kr * kc)), nrow = kr, ncol = kc, byrow = TRUE)
      fg <- matrix(0.0, kr + 1L, kc + 1L)
      gg <- matrix(0.0, kr + 1L, kc + 1L)
      fg[kr + 1L, ] <- pc
      fg[, kc + 1L] <- pr
      rho <- min(max(r_init[j, k], -0.95), 0.95)
      for (it in 1:40) {
        omr2 <- max(1.0 - rho * rho, 1e-30)
        if (abs(rho) < 0.925 && rho != 0.0) {
          asr <- asin(rho); sn <- sin(asr * GL20_T); den <- 1.0 - sn * sn
          for (ri in seq_len(kr - 1L)) {
            h <- tr[ri]
            for (ci in seq_len(kc - 1L)) {
              kv <- tc[ci]; hk <- h * kv; hs <- 0.5 * (h * h + kv * kv)
              fg[ri + 1L, ci + 1L] <- min(max(sum(GL20_W * exp((hk * sn - hs) / den)) * asr / (4.0 * pi) + pr[ri + 1L] * pc[ci + 1L], 0.0), 1.0)
              gg[ri + 1L, ci + 1L] <- (1.0 / (2.0 * pi * sqrt(omr2))) * exp(-(h * h - 2.0 * rho * hk + kv * kv) / (2.0 * omr2))
            }
          }
        } else {
          for (ri in seq_len(kr - 1L)) {
            h <- tr[ri]
            for (ci in seq_len(kc - 1L)) {
              kv <- tc[ci]
              fg[ri + 1L, ci + 1L] <- r_bvn_cdf_scalar(h, kv, rho)
              gg[ri + 1L, ci + 1L] <- (1.0 / (2.0 * pi * sqrt(omr2))) * exp(-(h * h - 2.0 * rho * h * kv + kv * kv) / (2.0 * omr2))
            }
          }
        }
        p_mat <- pmax(fg[-1L, -1L, drop = FALSE] - fg[-(kr + 1L), -1L, drop = FALSE] - fg[-1L, -(kc + 1L), drop = FALSE] + fg[-(kr + 1L), -(kc + 1L), drop = FALSE], 1e-15)
        dp_mat <- gg[-1L, -1L, drop = FALSE] - gg[-(kr + 1L), -1L, drop = FALSE] - gg[-1L, -(kc + 1L), drop = FALSE] + gg[-(kr + 1L), -(kc + 1L), drop = FALSE]
        grad <- sum(tbl * (dp_mat / p_mat))
        if (abs(grad) < 1e-12 * n) break
        fisher <- n * sum((dp_mat * dp_mat) / p_mat)
        step <- min(max(if (fisher > 1e-12) grad / fisher else sign(grad) * 0.05, -0.35), 0.35)
        new_rho <- min(max(rho + step, -0.9999), 0.9999)
        if (abs(new_rho - rho) < 1e-11) { rho <- new_rho; break }
        rho <- new_rho
      }
      sum_off <- sum_off + rho
    }
  }
  sum_off
}

r_parallel_wishart <- function(R_obs, n_obs, p, n_iter) {
  set.seed(42)
  obs_ev <- eigen(R_obs, symmetric = TRUE, only.values = TRUE)$values
  draws <- matrix(0.0, nrow = n_iter, ncol = p)
  dfs <- seq(n_obs - 1L, n_obs - p, by = -1L)
  lt_idx <- which(lower.tri(matrix(0, p, p)))
  n_lt <- length(lt_idx)
  for (it in seq_len(n_iter)) {
    L <- matrix(0.0, p, p)
    L[lt_idx] <- rnorm(n_lt)
    diag(L) <- sqrt(rchisq(p, dfs))
    L <- L / sqrt(rowSums(L * L))
    R <- tcrossprod(L)
    draws[it, ] <- eigen(R, symmetric = TRUE, only.values = TRUE)$values
  }
  mean_ev <- colMeans(draws)
  p95_ev <- apply(draws, 2, quantile, probs = 0.95, names = FALSE)
  sum(obs_ev) + sum(mean_ev) + sum(p95_ev)
}

time_fn <- function(fn, warmup = 1L, runs = 7L) {
  last <- NULL
  for (w in seq_len(warmup)) last <- fn()
  times <- numeric(runs)
  for (r in seq_len(runs)) {
    t0 <- as.numeric(Sys.time())
    last <- fn()
    times[r] <- (as.numeric(Sys.time()) - t0) * 1000.0
  }
  list(median_ms = median(times), min_ms = min(times), max_ms = max(times), result = last)
}

# ---------- Load real empirical datasets ----------
args <- commandArgs(trailingOnly = TRUE)
likert_csv <- if (length(args) >= 1L) args[1] else ""
cont60_csv <- if (length(args) >= 2L) args[2] else ""

R_harman <- as.matrix(fread("data/harman74_cor.csv"))
sipp_mat <- as.matrix(fread("data/sipp1991_401k.csv"))
sipp_bin <- sipp_mat[, c("db", "marr", "twoearn", "e401", "p401", "pira", "hown")]
nlsw_dt <- fread("data/nlsw88.csv", select = c("age", "grade", "wage", "hours", "ttl_exp", "tenure"))
nlsw_raw <- as.matrix(nlsw_dt)
idx200k <- ((0:199999) %% nrow(sipp_mat)) + 1L
sipp_200k <- sipp_mat[idx200k, , drop = FALSE]

# W1: Harman74 (24x24, N=145)
h_sc <- list()
w1 <- time_fn(function() {
  k <- r_kmo(R_harman)
  b <- r_bartlett(R_harman, 145)
  m6 <- r_velicer_map_first6(R_harman)
  paf <- r_paf(R_harman, 4L)
  vr <- varimax(paf$loadings, normalize = TRUE)
  fa <- factanal(covmat = R_harman, factors = 4L, n.obs = 145L, rotation = "varimax")
  h_sc <<- list(kmo = k, bart = b, ml_chi2 = as.numeric(fa$STATISTIC), ml_sum_u = sum(fa$uniquenesses), paf_sum_h2 = sum(paf$communalities))
  k + b * 1e-4 + sum(m6) + sum(paf$communalities) + as.numeric(fa$STATISTIC) * 1e-3
}, warmup = 1L, runs = 7L)

# W2: SIPP 1991 (9,915 x 14)
s_sc <- list()
w2 <- time_fn(function() {
  R <- cor(sipp_mat)
  k <- r_kmo(R)
  b <- r_bartlett(R, nrow(sipp_mat))
  paf <- r_paf(R, 3L)
  vr <- varimax(paf$loadings, normalize = TRUE)
  a <- r_cronbach_feldt(sipp_mat, 0.95)
  g <- r_guttman(a$cov, a$corr)
  ic <- r_icc(sipp_mat)
  s_sc <<- list(kmo = k, bart = b, alpha_raw = a$raw, alpha_std = a$std, l4 = g$l4, icc2_1 = ic$icc2_1)
  k + b * 1e-5 + sum(paf$communalities) + a$raw + a$std + a$ci_lo + a$ci_hi + g$l1 + g$l2 + g$l4 + g$l5 + g$l6 + ic$icc2_1 + ic$icc3_k
}, warmup = 1L, runs = 7L)

# W3: NLSW 1988 (2,246 -> 2,225 listwise, 6 items)
n_sc <- list()
w3 <- time_fn(function() {
  clean <- nlsw_raw[complete.cases(nlsw_raw), , drop = FALSE]
  R <- cor(clean)
  k <- r_kmo(R)
  b <- r_bartlett(R, nrow(clean))
  paf <- r_paf(R, 2L)
  vr <- varimax(paf$loadings, normalize = TRUE)
  a <- r_cronbach_feldt(clean, 0.95)
  n_sc <<- list(n_clean = nrow(clean), kmo = k, bart = b, alpha_raw = a$raw, alpha_std = a$std)
  k + b * 1e-4 + sum(paf$communalities) + a$raw + a$std + a$ci_lo + a$ci_hi
}, warmup = 1L, runs = 7L)

# W4: SIPP 1991 200k x 14
s200_sc <- list()
w4 <- time_fn(function() {
  R <- cor(sipp_200k)
  k <- r_kmo(R)
  b <- r_bartlett(R, nrow(sipp_200k))
  paf <- r_paf(R, 3L)
  vr <- varimax(paf$loadings, normalize = TRUE)
  a <- r_cronbach_feldt(sipp_200k, 0.95)
  g <- r_guttman(a$cov, a$corr)
  ic <- r_icc(sipp_200k)
  s200_sc <<- list(kmo = k, alpha_raw = a$raw, alpha_std = a$std)
  k + b * 1e-6 + sum(paf$communalities) + a$raw + a$std + g$l4 + g$l6 + ic$icc2_1 + ic$icc3_k
}, warmup = 1L, runs = 7L)

# W5a: SIPP 1991 Tetrachoric (9,915 x 7 binary)
w5a <- time_fn(function() r_polychoric_matrix(sipp_bin), warmup = 1L, runs = 7L)

# W5b & W6 (optional temp CSVs passed by check.py so exact same matrices as Rust/C/Py)
w5b <- if (nzchar(likert_csv) && file.exists(likert_csv)) {
  L50 <- as.matrix(fread(likert_csv))
  time_fn(function() r_polychoric_matrix(L50), warmup = 1L, runs = 7L)
} else list(median_ms = NA_real_, min_ms = NA_real_, max_ms = NA_real_, result = NA_real_)

w6 <- if (nzchar(cont60_csv) && file.exists(cont60_csv)) {
  C60 <- as.matrix(fread(cont60_csv))
  R60 <- cor(C60)
  time_fn(function() r_parallel_wishart(R60, 1000L, 60L, 2000L), warmup = 1L, runs = 7L)
} else list(median_ms = NA_real_, min_ms = NA_real_, max_ms = NA_real_, result = NA_real_)

fmt_w <- function(w) {
  if (is.na(w$median_ms)) return("null")
  sprintf('{ "median_ms": %.4f, "min_ms": %.4f, "max_ms": %.4f, "checksum": %.12f }', w$median_ms, w$min_ms, w$max_ms, w$result)
}

cat(sprintf('{
  "r_version": "%s",
  "workloads": {
    "harman74_efa_24x24": %s,
    "sipp1991_efa_reliability_9915x14": %s,
    "nlsw88_missing_efa_alpha_2246x6": %s,
    "sipp1991_scale_200kx14": %s,
    "sipp1991_tetrachoric_9915x7": %s,
    "polychoric_50x2000": %s,
    "parallel_60x1000_2000iter": %s
  },
  "parity_scalars": {
    "harman74_kmo": %.15f,
    "harman74_bartlett_chi2": %.15f,
    "harman74_ml_chi2": %.15f,
    "harman74_ml_sum_uniq": %.15f,
    "harman74_paf_sum_h2": %.15f,
    "sipp1991_kmo": %.15f,
    "sipp1991_bartlett_chi2": %.15f,
    "sipp1991_alpha_raw": %.15f,
    "sipp1991_alpha_std": %.15f,
    "sipp1991_guttman_l4": %.15f,
    "sipp1991_icc2_1": %.15f,
    "nlsw88_n_clean": %d,
    "nlsw88_kmo": %.15f,
    "nlsw88_bartlett_chi2": %.15f,
    "nlsw88_alpha_raw": %.15f,
    "nlsw88_alpha_std": %.15f,
    "sipp200k_kmo": %.15f,
    "sipp200k_alpha_raw": %.15f,
    "sipp200k_alpha_std": %.15f
  }
}\n',
  R.version.string,
  fmt_w(w1), fmt_w(w2), fmt_w(w3), fmt_w(w4), fmt_w(w5a), fmt_w(w5b), fmt_w(w6),
  h_sc$kmo, h_sc$bart, h_sc$ml_chi2, h_sc$ml_sum_u, h_sc$paf_sum_h2,
  s_sc$kmo, s_sc$bart, s_sc$alpha_raw, s_sc$alpha_std, s_sc$l4, s_sc$icc2_1,
  n_sc$n_clean, n_sc$kmo, n_sc$bart, n_sc$alpha_raw, n_sc$alpha_std,
  s200_sc$kmo, s200_sc$alpha_raw, s200_sc$alpha_std
))

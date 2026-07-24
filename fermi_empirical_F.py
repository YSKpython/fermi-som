import numpy as np

# =====================================================================
# SOM v2 — FULL FORWARD SIMULATION (corrected)
# Fixes vs previous version:
#   (1) P_SIGNAL was missing from the per-source weight K  -> x10 error
#   (2) luminosity was mean-preserving; must be median-preserving so the
#       baseline d_max=1000 ly is the MEDIAN luminosity and the lognormal
#       spread raises <ell> by exp(sigma^2/2)
#   (3) p_space_extended is now the exact closed form the MC targets
# =====================================================================

T_G      = 13.0e9
R_G      = 50_000.0
H_SLAB   = 300.0
P_SIGNAL = 0.1
P_SURVEY = 0.01
P_RECOG  = 0.5
D_MED    = 1_000.0        # MEDIAN detection horizon (ly)
LN10     = np.log(10.0)

SIGMA_LN = 0.5
LN_CORR  = np.exp(0.5 * SIGMA_LN**2)     # <ell>/ell_median = exp(sigma^2/2) = 1.13315


def p_space_thindisk(d):
    return min((float(d) / R_G) ** 2, 1.0)


def p_space_slab_fixed(d):
    d = float(d)
    if d <= H_SLAB:
        return (2.0 / 3.0) * d**3 / (H_SLAB * R_G**2)
    if d <= R_G:
        return min((d**2 - H_SLAB**2 / 3.0) / R_G**2, 1.0)
    return 1.0


def p_space_extended(sigma=SIGMA_LN):
    # (3) Exact closed form the MC targets:
    # E[p_space_slab(d_max_i)] = (D_MED^2 * exp(sigma^2/2) - h^2/3) / R_G^2
    # (valid since d_max_i >> h always here)
    return min((D_MED**2 * np.exp(0.5 * sigma**2) - H_SLAB**2 / 3.0) / R_G**2, 1.0)


SLAB_RATIO = p_space_slab_fixed(D_MED) / p_space_thindisk(D_MED)   # 0.9700
EXT_RATIO  = p_space_extended() / p_space_thindisk(D_MED)          # 1.10315


def lambda_factorized(N, L):
    return float(N) * min(float(L) / T_G, 1.0) * p_space_thindisk(D_MED) \
           * P_SIGNAL * P_SURVEY * P_RECOG


def lambda_extended_analytic(N, L):
    return float(N) * min(float(L) / T_G, 1.0) * p_space_extended() \
           * P_SIGNAL * P_SURVEY * P_RECOG


def forward_mc(N, L, M=10_000_000, seed=20260725, sigma=SIGMA_LN):
    rng = np.random.default_rng(seed)
    p_sync = min(float(L) / T_G, 1.0)
    K = p_sync * P_SIGNAL * P_SURVEY * P_RECOG        # (1) P_SIGNAL included

    r = R_G * np.sqrt(rng.random(M))
    z = H_SLAB * (2.0 * rng.random(M) - 1.0)
    d = np.sqrt(r * r + z * z)

    # (2) median-preserving lognormal: median(ell) = 4*pi*D_MED^2,
    #     <ell> = 4*pi*D_MED^2 * exp(sigma^2/2)
    ell = (4.0 * np.pi * D_MED**2) * np.exp(sigma * rng.standard_normal(M))
    d_max_i = np.sqrt(ell / (4.0 * np.pi))
    passed = (d < d_max_i)

    contrib = passed * K
    kappa_hat = contrib.mean()
    var_contrib = passed.mean() * K**2
    se_kappa = np.sqrt(var_contrib / M)
    rel_se = se_kappa / kappa_hat if kappa_hat > 0 else np.inf

    p_space_mc = passed.mean()
    lam_mc = float(N) * kappa_hat
    return lam_mc, rel_se, p_space_mc


if __name__ == "__main__":
    rows = [(1e8, 1e6), (1e10, 1e4), (1e10, 1e6), (1e10, 1e7)]

    print(f"ln-correction exp(sigma^2/2) = {LN_CORR:.5f}  (sigma_ln={SIGMA_LN})")
    print(f"slab/thindisk ratio at {D_MED:.0f} ly = {SLAB_RATIO:.4f}")
    print(f"=> extended / factorized = {EXT_RATIO:.5f}  (i.e. +{(EXT_RATIO-1)*100:.1f}%)\n")

    print(f"{'N_ever':>8} {'L_eff':>8} {'lam_fac':>11} {'lam_ext':>11} "
          f"{'lam_MC':>11} {'reldev%':>8} {'MCrelSE%':>9} {'P0_ext':>9}")
    print("-" * 86)
    tex_rows = []
    for i, (N, L) in enumerate(rows):
        lf = lambda_factorized(N, L)
        le = lambda_extended_analytic(N, L)
        lm, rse, _ = forward_mc(N, L, M=10_000_000, seed=7000 + i)
        reldev = (lm - lf) / lf * 100.0
        p0e = float(np.exp(-le))
        print(f"{N:8.0e} {L:8.0e} {lf:11.4e} {le:11.4e} {lm:11.4e} "
              f"{reldev:8.2f} {rse*100:9.2f} {p0e:9.5f}")
        tex_rows.append((N, L, lf, le, p0e, reldev))

    print("\n% --- paste into Table 2 ---")
    for (N, L, lf, le, p0e, rd) in tex_rows:
        print(f"${N:.0e}$ & ${L:.0e}$ & ${lf:.3e}$ & ${le:.3e}$ & "
              f"${p0e:.4f}$ & $+{rd:.1f}\\%$ \\\\")

    # Wright comparison: search-space sub-product (NO p_sync).
    # Per Table 6, p_sync is a source property, not a search-space axis,
    # so it is excluded from any product compared with Wright's haystack.
    prod_search_axes = (p_space_thindisk(D_MED) * 1e-3 * 2.5e-6 * P_RECOG)  # no p_sync
    print(f"\nSearch-space sub-product (no p_sync) at SC-pessimistic coverage "
          f"& narrow signal prior = {prod_search_axes:.2e}")
    print("(Wright's unconditional haystack fraction is ~1e-18; the gap reflects "
          "modulation/bandwidth axes the SOM folds only qualitatively into p_recog, "
          "plus the model-dependence of the haystack normalization -> structural, "
          "not numerical, agreement.)")

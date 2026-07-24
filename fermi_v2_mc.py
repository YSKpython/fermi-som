import numpy as np

# =====================================================
# SOM v2: non-circular spacetime Monte Carlo validation
# Communication paradox only
# =====================================================

# Galactic parameters
T_G = 13.0e9              # yr
R_G = 50_000.0            # ly
C_LY_PER_YR = 1.0         # c in ly/yr

# Baseline non-synchronization factors
P_SIGNAL = 0.1
P_SURVEY = 0.01
P_RECOG = 0.5
K_NON_SYNC = P_SIGNAL * P_SURVEY * P_RECOG


def p_space_thin_disk(d_max):
    """
    Thin-disk geometric factor for a central observer.
    Valid when d_max << R_G and disk thickness effects are negligible.
    """
    return min((float(d_max) / R_G) ** 2, 1.0)


def p_space_slab(d_max, h=300.0):
    """
    Approximate geometric factor for a cylindrical slab Galaxy:
    radius R_G, half-thickness h, observer at midplane center.

    For d_max <= h, the accessible volume is approximately spherical.
    For h < d_max <= R_G, it is a spherical slice inside the slab.
    """
    d = float(d_max)
    if d <= 0.0:
        return 0.0

    if d <= h:
        return (2.0 / 3.0) * d**3 / (h * R_G**2)

    if d <= R_G:
        return min((d**2 - h**2 / 3.0) / (R_G**2), 1.0)

    return 1.0


def lambda_factorized(N_ever, L_eff, d_max, p_space_func=p_space_thin_disk):
    """
    Factorized analytic lambda under the minimal SOM.
    """
    p_sync = min(float(L_eff) / T_G, 1.0)
    return float(N_ever) * p_sync * p_space_func(d_max) * K_NON_SYNC


def fermi_tension_index(lam):
    """
    F = -log10 P(D=0) = lambda / ln(10)
    """
    return lam / np.log(10.0)


def mc_retarded_time(N_ever, L_eff, d_max, M=500_000, seed=20260724,
                     p_space_func=p_space_thin_disk):
    """
    Non-circular Monte Carlo over spatial position and retarded time.

    This version Rao-Blackwellizes the birth-time probability:
    for each sampled distance d, it computes analytically the probability
    that a uniformly born civilization is active at retarded time t_e.

    This is much more efficient than explicit tau sampling for small L_eff,
    while still testing the spacetime synchronization geometry.
    """
    rng = np.random.default_rng(seed)

    # Sample distances conditional on being inside the detection horizon.
    # For a uniform thin disk, r = d_cap * sqrt(U).
    d_cap = min(float(d_max), R_G)
    d = d_cap * np.sqrt(rng.random(M))

    # Retarded emission time observed at present Galactic age T_G.
    t_e = T_G - d / C_LY_PER_YR

    # Civilization birth time tau is uniform on [0, T_G].
    # It is active at t_e if tau <= t_e <= tau + L_eff.
    # The length of allowed tau intervals is:
    # [max(0, t_e - L_eff), min(T_G, t_e)].
    lower = np.maximum(0.0, t_e - float(L_eff))
    upper = np.minimum(T_G, t_e)
    p_active = np.maximum(0.0, upper - lower) / T_G

    p_sync_mc = float(p_active.mean())
    se_p_sync = float(p_active.std(ddof=1) / np.sqrt(M))

    p_space = p_space_func(d_max)

    p_detect = p_space * p_sync_mc * K_NON_SYNC
    se_p_detect = p_space * K_NON_SYNC * se_p_sync

    lam = float(N_ever) * p_detect
    se_lam = float(N_ever) * se_p_detect

    p0 = float(np.exp(-lam))
    se_p0 = p0 * se_lam

    return {
        "lambda_mc": lam,
        "lambda_se": se_lam,
        "p0_mc": p0,
        "p0_se": se_p0,
        "p_sync_mc": p_sync_mc,
        "p_space": p_space,
        "F_mc": fermi_tension_index(lam),
    }


def mc_direct_audit(N_ever, L_eff, d_max, M=2_000_000, seed=999,
                    p_space_func=p_space_thin_disk):
    """
    Direct audit version: explicitly samples birth times tau.

    This is less efficient for very small L_eff, but useful as a check
    that the Rao-Blackwellized version is not hiding an assumption.
    """
    rng = np.random.default_rng(seed)

    d_cap = min(float(d_max), R_G)
    d = d_cap * np.sqrt(rng.random(M))

    t_e = T_G - d / C_LY_PER_YR
    tau = rng.uniform(0.0, T_G, size=M)

    active = (tau <= t_e) & (t_e <= tau + float(L_eff))

    p_sync_mc = float(active.mean())
    if p_sync_mc > 0.0:
        se_p_sync = float(np.sqrt(p_sync_mc * (1.0 - p_sync_mc) / M))
    else:
        se_p_sync = 0.0

    p_space = p_space_func(d_max)

    p_detect = p_space * p_sync_mc * K_NON_SYNC
    se_p_detect = p_space * K_NON_SYNC * se_p_sync

    lam = float(N_ever) * p_detect
    se_lam = float(N_ever) * se_p_detect

    return {
        "lambda_mc_direct": lam,
        "lambda_se_direct": se_lam,
        "p_sync_mc_direct": p_sync_mc,
        "F_mc_direct": fermi_tension_index(lam),
    }


if __name__ == "__main__":
    points = [
        (1e8, 1e6, 1_000),
        (1e10, 1e4, 1_000),
        (1e10, 1e6, 1_000),
        (1e10, 1e7, 1_000),
    ]

    header = (
        f"{'N_ever':>10} {'L_eff':>10} {'d_max':>8} "
        f"{'lambda_fac':>14} {'lambda_mc':>14} {'mc_se':>12} "
        f"{'P0_fac':>12} {'P0_mc':>12} {'F_mc':>10}"
    )
    print(header)

    for i, (N, L, dmax) in enumerate(points):
        lam_a = lambda_factorized(N, L, dmax)
        p0_a = np.exp(-lam_a)

        res = mc_retarded_time(
            N,
            L,
            dmax,
            M=200_000,
            seed=1000 + i,
            p_space_func=p_space_thin_disk
        )

        print(
            f"{N:10.2e} {L:10.2e} {dmax:8d} "
            f"{lam_a:14.6e} {res['lambda_mc']:14.6e} {res['lambda_se']:12.3e} "
            f"{p0_a:12.6f} {res['p0_mc']:12.6f} {res['F_mc']:10.4f}"
        )

    # Example: compare thin disk vs slab geometry for small horizon
    print("\nGeometry comparison for d_max = 100 ly, 1000 ly, 10000 ly")
    for dmax in [100, 1000, 10000]:
        p2 = p_space_thin_disk(dmax)
        p3 = p_space_slab(dmax, h=300.0)
        print(f"d_max={dmax:6d} ly | thin_disk p_space={p2:.3e} | slab p_space={p3:.3e}")
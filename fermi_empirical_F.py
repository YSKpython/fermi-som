import numpy as np

# =====================================================================
# SOM — Structure-anchored Fermi Tension Index F
# =====================================================================
# HONESTY CONTRACT (read before trusting any number below):
#   The p_survey values produced here are ILLUSTRATIVE PLACEHOLDERS,
#   built from the Wright, Kanodia & Lubar (2018) "Cosmic Haystack"
#   multiplicative structure with representative per-factor values.
#   They are NOT read off a published table. A Breakthrough-Listen
#   log calibration can be substituted by editing the SC_OPT / SC_PESS
#   input block below; the framework (and Table 7 of the paper) is
#   unchanged by that substitution.
#
#   IMPORTANT (per the paper's dimensional allocation, Table 6):
#   p_survey is the FOUR observer-controlled factors f_sky*f_nu*f_t*f_pol.
#   Sensitivity (eta_sens) is EXCLUDED from p_survey because it sets
#   d_max and lives in p_space/p_flux. The source window p_sync is a
#   SOURCE property and is EXCLUDED from the Wright comparison.
# =====================================================================

T_G      = 13.0e9          # yr
R_G      = 50_000.0        # ly
P_SIGNAL = 0.1
P_RECOG  = 0.5
LN10     = np.log(10.0)


def p_space(d_max):
    return min((float(d_max) / R_G) ** 2, 1.0)


def survey_coverage(f_sky, f_nu, f_t, f_pol):
    """Four-factor survey coverage (Wright et al. 2018 structure).
    Sensitivity is deliberately excluded (it defines d_max)."""
    return float(f_sky) * float(f_nu) * float(f_t) * float(f_pol)


# Two representative factor sets -> bracket the plausible p_survey.
# (eta_sens removed: sensitivity lives in p_space, not p_survey.)
SC_OPT  = dict(f_sky=0.30, f_nu=1.0e-2, f_t=0.30, f_pol=0.5)   # -> 4.5e-4
SC_PESS = dict(f_sky=0.05, f_nu=1.0e-3, f_t=0.10, f_pol=0.5)   # -> 2.5e-6

p_sc_opt  = survey_coverage(**SC_OPT)
p_sc_pess = survey_coverage(**SC_PESS)


def fermi_F(N_ever, L_eff, d_max, p_survey):
    lam = (float(N_ever) * min(float(L_eff) / T_G, 1.0)
           * p_space(d_max) * P_SIGNAL * p_survey * P_RECOG)
    return lam / LN10, lam


# ---------------------------------------------------------------------
# Table 7: F across scenarios (rows) x p_survey (columns)
# Columns = a clean 1e-3..1e-6 grid PLUS the two structure-consistent
# bracket values (SC-opt, SC-pess).
# ---------------------------------------------------------------------
scenarios = [
    ("S1 baseline, isotropic-leakage horizon", 1e10, 1e6, 1_000),
    ("S2 short-lived, same horizon",           1e10, 1e4, 1_000),
    ("S3 deliberate-beacon horizon",           1e10, 1e6, 10_000),
    ("S4 abundant + beacon horizon",           1e12, 1e5, 10_000),
]
grid = [1e-3, 1e-4, 1e-5, 1e-6]

print(f"Structure-consistent bracket:  p_survey_opt = {p_sc_opt:.2e}   "
      f"p_survey_pess = {p_sc_pess:.2e}\n")

header = f"{'scenario':<38} | " + " ".join(f"{'p='+f'{p:.0e}':>10}" for p in grid) \
         + f" | {'SC-opt':>10} {'SC-pess':>10}"
print(header)
print("-" * len(header))
for name, N, L, dmax in scenarios:
    row = f"{name:<38} | "
    for p in grid:
        F, _ = fermi_F(N, L, dmax, p)
        row += f"{F:10.3e} "
    Fo, _ = fermi_F(N, L, dmax, p_sc_opt)
    Fp, _ = fermi_F(N, L, dmax, p_sc_pess)
    row += f"| {Fo:10.3e} {Fp:10.3e}"
    print(row)

# ---------------------------------------------------------------------
# Scaling audit: d_max x10  =>  p_space x100  =>  F x100  (fixed p_survey)
# ---------------------------------------------------------------------
print("\n=== Scaling audit (N_ever=1e10, L_eff=1e6, p_survey=1e-3) ===")
for dmax in [1_000, 10_000]:
    F, lam = fermi_F(1e10, 1e6, dmax, 1e-3)
    print(f"d_max={dmax:>6} ly  ->  lambda={lam:.4e}  F={F:.4e}")
print("(expect F to grow by exactly 100x when d_max grows by 10x)")

# ---------------------------------------------------------------------
# Wright comparison: search-space sub-product (NO p_sync)
# Per Table 6, p_sync is a source property, not a search-space axis,
# so it is excluded from any product compared with Wright's haystack.
# ---------------------------------------------------------------------
prod_search_axes = (p_space(1_000) * 1e-3 * p_sc_pess * P_RECOG)  # no p_sync
print(f"\nSearch-space sub-product (no p_sync) at SC-pessimistic coverage "
      f"& narrow signal prior = {prod_search_axes:.2e}")
print("(Wright's unconditional haystack fraction is ~1e-18; the gap reflects "
      "modulation/bandwidth axes the SOM folds only qualitatively into p_recog, "
      "plus the model-dependence of the haystack normalization -> structural, "
      "not numerical, agreement.)")

# ---------------------------------------------------------------------
# Self-correction of Table 1: Wright structure vs the old upper bound 0.1
# ---------------------------------------------------------------------
print("\n=== Table-1 self-correction ===")
print(f"Old p_survey plausible range upper bound : 0.1")
print(f"Structure-consistent optimistic product  : {p_sc_opt:.2e}")
print("=> values above ~1e-2 require an implausibly large searched fraction")
print("   of the conditional volume; revise Table-1 upper bound 0.1 -> 1e-2.")
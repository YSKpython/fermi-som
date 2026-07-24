import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# SOM - Sensitivity / robustness analysis  (figure 2)
# RIGHT panel updated: p_survey in {1e-2, 1e-3, 1e-4}
#   to match the revised plausible range (Table 1) and
#   the revised Table 5 (the old 0.1 row is dropped).
# LEFT panel keeps the thin-disk model; the quasi-spherical
#   overestimate at d_max=100 ly is flagged in the caption.
# =====================================================
T_G = 13e9
R_G = 50_000.0

p_signal_base = 0.1
p_recog       = 0.5

def p_space_from_dmax(d_max):
    return min((d_max / R_G)**2, 1.0)

def factor_no_sync(d_max, p_survey, p_signal=p_signal_base):
    return p_space_from_dmax(d_max) * p_signal * p_survey * p_recog

def L_crit_vec(N_arr, target, fns):
    N_arr = np.asarray(N_arr, dtype=float)
    denom = N_arr * fns
    with np.errstate(divide="ignore", invalid="ignore"):
        out = target * T_G / denom
    out = np.where(denom > 0, out, np.inf)
    return out

N_curve = np.logspace(2, 12, 400)
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))

# ---- LEFT panel: d_max sensitivity ----
ax = axes[0]
dmax_scenarios = [100, 1_000, 10_000, 100_000]
colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
for dmax, col in zip(dmax_scenarios, colors):
    fns = factor_no_sync(dmax, p_survey=0.01)
    L1 = L_crit_vec(N_curve, 1.0, fns)
    L3 = L_crit_vec(N_curve, 3.0, fns)
    ax.plot(N_curve, L1, color=col, lw=2.0,
            label=rf"$d_{{max}}$={dmax:,} ly  ($\lambda$=1)")
    ax.plot(N_curve, L3, color=col, lw=1.0, ls=":")
ax.axhline(T_G, color="black", lw=1.2, ls="--",
           label=r"Physical upper bound $L_{\rm eff}=T_G$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e2, 1e12); ax.set_ylim(1e1, 2e10)
ax.set_xlabel(r"$N_{\rm ever}$")
ax.set_ylabel(r"$L_{\rm eff}$ (yr)")
ax.set_title(r"Sensitivity: detection horizon $d_{\max}$" + "\n" +
             r"(dotted curves = $\lambda=3$)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, which="both", alpha=0.3)

# ---- RIGHT panel: p_survey sensitivity (REVISED: within plausible range) ----
ax = axes[1]
survey_scenarios = [0.01, 0.001, 0.0001]      # was [0.001, 0.01, 0.1]
colors2 = ["#1b9e77", "#d95f02", "#7570b3"]
for ps, col in zip(survey_scenarios, colors2):
    fns = factor_no_sync(d_max=1_000, p_survey=ps)
    L1 = L_crit_vec(N_curve, 1.0, fns)
    L3 = L_crit_vec(N_curve, 3.0, fns)
    ax.plot(N_curve, L1, color=col, lw=2.0,
            label=rf"$p_{{survey}}$={ps}  ($\lambda$=1)")
    ax.plot(N_curve, L3, color=col, lw=1.0, ls=":")
ax.axhline(T_G, color="black", lw=1.2, ls="--",
           label=r"Physical upper bound $L_{\rm eff}=T_G$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1e2, 1e12); ax.set_ylim(1e1, 2e10)
ax.set_xlabel(r"$N_{\rm ever}$")
ax.set_title(r"Sensitivity: survey coverage $p_{\rm survey}$" + "\n" +
             r"(dotted lines = $\lambda=3$)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, which="both", alpha=0.3)

plt.suptitle("SOM Robustness Test: How does the tension boundary depend on the parameters?",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("fig2.png", dpi=200, bbox_inches="tight")
plt.show()

# ---- console summary (not used in paper) ----
print("\n=== d_max sensitivity (N_ever=1e10 fixed) ===")
print("d_max(ly)   p_space      L_crit(lambda=1)   L_crit(lambda=3)")
for dmax in dmax_scenarios:
    fns = factor_no_sync(dmax, 0.01)
    L1 = L_crit_vec(np.array([1e10]), 1.0, fns)[0]
    L3 = L_crit_vec(np.array([1e10]), 3.0, fns)[0]
    print(f"{dmax:<11,} {p_space_from_dmax(dmax):<12.3e} "
          f"{L1:<18.3e} {L3:<18.3e}")
print("\n=== p_survey sensitivity (N_ever=1e10, d_max=1000 fixed) ===")
print("p_survey    L_crit(lambda=1)   L_crit(lambda=3)")
for ps in survey_scenarios:
    fns = factor_no_sync(1_000, ps)
    L1 = L_crit_vec(np.array([1e10]), 1.0, fns)[0]
    L3 = L_crit_vec(np.array([1e10]), 3.0, fns)[0]
    print(f"{ps:<11} {L1:<18.3e} {L3:<18.3e}")
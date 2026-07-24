import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# SOM: Synchronized Observability Model
# Minimal Fermi-paradox simulation  (figure 1 = heatmap)
# =====================================================
rng = np.random.default_rng(2026)

# Galactic parameters
T_G = 13e9              # yr
R_G = 50_000.0          # ly

# Observation / signal parameters
d_max = 1_000.0         # ly
p_space = (d_max / R_G)**2
p_signal = 0.1
p_survey = 0.01
p_recog = 0.5

# Non-synchronization product
factor_no_sync = p_space * p_signal * p_survey * p_recog

print("Baseline factors")
print("p_space        =", p_space)
print("p_signal       =", p_signal)
print("p_survey       =", p_survey)
print("p_recog        =", p_recog)
print("factor_no_sync =", factor_no_sync)
print()

# =====================================================
# Analytic model
# =====================================================
def lambda_analytic(N_ever, L_eff):
    p_sync = np.minimum(L_eff / T_G, 1.0)
    return N_ever * p_sync * factor_no_sync

def p_null(N_ever, L_eff):
    lam = lambda_analytic(N_ever, L_eff)
    return np.exp(-lam)

def fermi_tension_index(N_ever, L_eff):
    p0 = p_null(N_ever, L_eff)
    p0 = np.clip(p0, 1e-300, 1.0)
    return -np.log10(p0)

# =====================================================
# Representative tables (console only; not used in paper)
# =====================================================
N_values = [1e4, 1e6, 1e8, 1e10]
L_values = [100, 1_000, 10_000, 1_000_000]

print("P(no detection) table")
header = "N_ever \\ L_eff".ljust(18)
for L in L_values:
    header += f"{L:.2e}".rjust(16)
print(header)
for N in N_values:
    row = f"{N:.2e}".ljust(18)
    for L in L_values:
        row += f"{p_null(N, L):.3e}".rjust(16)
    print(row)
print()

# =====================================================
# Heatmap: P(no detection)  ->  fig1.png
# =====================================================
N_plot = np.logspace(2, 12, 300)
L_plot = np.logspace(1, 7, 300)
N_mesh, L_mesh = np.meshgrid(N_plot, L_plot)
P0_mesh = p_null(N_mesh, L_mesh)

plt.figure(figsize=(9, 6))
levels = [0, 0.01, 0.05, 0.37, 0.75, 0.95, 1.0]
contour = plt.contourf(N_mesh, L_mesh, P0_mesh, levels=levels, cmap="RdYlGn_r")
plt.colorbar(contour, label="P(no detection)")

def L_crit(N_ever, target_lambda=1.0):
    scalar_input = np.isscalar(N_ever)
    N_arr = np.asarray(N_ever, dtype=float)
    denom = N_arr * factor_no_sync
    with np.errstate(divide="ignore", invalid="ignore"):
        out = target_lambda * T_G / denom
    out = np.where(denom > 0, out, np.inf)
    if scalar_input:
        return float(out)
    return out

N_curve = np.logspace(2, 12, 300)
L_lambda_1 = L_crit(N_curve, 1.0)
L_lambda_3 = L_crit(N_curve, 3.0)
plt.plot(N_curve, L_lambda_1, "k--", label=r"$\lambda=1$  $(P_0 \approx 0.37)$")
plt.plot(N_curve, L_lambda_3, "k:",  label=r"$\lambda=3$  $(P_0 \approx 0.05)$")

plt.xscale("log"); plt.yscale("log")
plt.xlim(1e2, 1e12); plt.ylim(1e1, 1e8)
plt.xlabel(r"$N_{\rm ever}$: total number of civilizations over Galactic history")
plt.ylabel(r"$L_{\rm eff}$: effective observability lifetime (yr)")
plt.title("SOM Minimal Model: Probability of Zero Detections")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("fig1.png", dpi=200)     # <-- matches \includegraphics{fig1.png}
plt.show()
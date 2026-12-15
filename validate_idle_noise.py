#!/usr/bin/env python3
"""
Part 2: 
    End-to-end validation of p_idle and p_readout via T1 coherence idle decay
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import time
import tracemalloc

from sim import parse_circuit, simulate
start = time.perf_counter()
tracemalloc.start()

def build_idle_circuit(m: int):
    """Prepares |1> with X|0>=|1>, then m idle time steps."""
    lines = ["QUBITS 1", "X 0"]
    lines.extend(["TICK"] * m) # TICK starts a new idle step
    return parse_circuit("\n".join(lines))


def expected_prob_1(m: np.ndarray, p_idle: float, p_readout: float) -> np.ndarray:
    """Exact analytical P(1 | m) under 1Q depolarizing idle noise and symmetric readout flip."""
    base = 1.0 - (4.0 / 3.0) * p_idle
    # Guard against negative base if optimizer explores p_idle > 3/4
    decay = np.sign(base) ** m * (np.abs(base) ** m)
    return 0.5 + 0.5 * (1.0 - 2.0 * p_readout) * decay


def run_validation():
    true_p_idle = 0.01
    true_p_readout = 0.02
    shots = 10_000
    m_values = np.array([0, 5, 10, 20, 35, 50, 75, 100, 150, 200], dtype=int)

    p_hat = np.zeros_like(m_values, dtype=float)
    sigma_p = np.zeros_like(m_values, dtype=float)

    for i, m in enumerate(m_values):
        circ = build_idle_circuit(int(m))
        counts = simulate(
            circ,
            shots=shots,
            p_gate=0.0,
            p_idle=true_p_idle,
            p_readout=true_p_readout,
            seed=1000 + int(m),
        )
        frac_1 = counts.get("1", 0) / shots # counts all the '1' bitstring then normalizes to the nshots: $$\hat{p}(m) = \frac{N_1(m)}{N_{\text{shots}}}$$
        p_hat[i] = frac_1
        # Binomial standard error (with small-sample floor if 0 or 1 ever occurs)
        sigma_p[i] = max(math.sqrt(frac_1 * (1.0 - frac_1) / shots), 1.0 / shots)

    # 1) Joint 2-parameter fit: fit both p_idle and p_readout
    popt_joint, pcov_joint = curve_fit(
        expected_prob_1,
        m_values,
        p_hat,
        p0=[0.015, 0.01],
        sigma=sigma_p,
        absolute_sigma=True,
        bounds=([0.0, 0.0], [1.0, 0.5]),
    )
    fit_p_idle_joint, fit_p_ro_joint = popt_joint
    err_p_idle_joint, err_p_ro_joint = np.sqrt(np.diag(pcov_joint))

    # 2) 1-parameter fit: treat p_readout as known
    popt_known, pcov_known = curve_fit(
        lambda m, p_id: expected_prob_1(m, p_id, true_p_readout),
        m_values,
        p_hat,
        p0=[0.015],
        sigma=sigma_p,
        absolute_sigma=True,
        bounds=([0.0], [1.0]),
    )
    fit_p_idle_known = popt_known[0]
    err_p_idle_known = math.sqrt(pcov_known[0, 0])

    # Chi-squared goodness-of-fit for the joint model
    residuals = (p_hat - expected_prob_1(m_values, *popt_joint)) / sigma_p
    chi2 = float(np.sum(residuals**2))
    dof = len(m_values) - 2

    print("=== Idle Noise Validation Results ===")
    print(f"Injected parameters : p_idle = {true_p_idle:.6f}, p_readout = {true_p_readout:.6f}")
    print(f"Shots per m         : {shots}")
    print("\n--- Joint Fit (p_idle and p_readout free) ---")
    print(f"Fitted p_idle       : {fit_p_idle_joint:.6f} +/- {err_p_idle_joint:.6f}")
    print(f"Fitted p_readout    : {fit_p_ro_joint:.6f} +/- {err_p_ro_joint:.6f}")
    print(f"Chi2 / dof          : {chi2:.2f} / {dof} (reduced chi2 = {chi2/dof:.2f})")
    print("\n--- Fixed-Readout Fit (p_readout known) ---")
    print(f"Fitted p_idle       : {fit_p_idle_known:.6f} +/- {err_p_idle_known:.6f}")

    # Plot data with error bars, true curve, and fitted curve
    m_dense = np.linspace(0, m_values.max(), 400)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.errorbar(
        m_values,
        p_hat,
        yerr=sigma_p,
        fmt="o",
        color="#1f77b4",
        ecolor="#1f77b4",
        capsize=3,
        label=f"Simulated data ($N={shots}$ shots/pt)",
    )
    ax1.plot(
        m_dense,
        expected_prob_1(m_dense, true_p_idle, true_p_readout),
        "--",
        color="black",
        linewidth=1.5,
        label=f"True curve ($p_{{\\mathrm{{idle}}}}={true_p_idle}$, $p_{{\\mathrm{{ro}}}}={true_p_readout}$)",
    )
    ax1.plot(
        m_dense,
        expected_prob_1(m_dense, fit_p_idle_joint, fit_p_ro_joint),
        "-",
        color="#d62728",
        linewidth=1.8,
        label=(
            f"Joint fit: $\\hat{{p}}_{{\\mathrm{{idle}}}}={fit_p_idle_joint:.5f} \\pm {err_p_idle_joint:.5f}$, "
            f"$\\hat{{p}}_{{\\mathrm{{ro}}}}={fit_p_ro_joint:.5f} \\pm {err_p_ro_joint:.5f}$"
        ),
    )
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Asymptotic limit ($0.5$)")
    ax1.set_ylabel("Fraction of shots returning 1")
    ax1.set_title("End-to-End Validation of Idle Depolarizing and Readout Noise")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)
    #ax1.set_yscale('log')

    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    ax2.errorbar(m_values, residuals, yerr=np.ones_like(residuals), fmt="o", color="#1f77b4", capsize=3)
    ax2.set_xlabel("Number of idle time steps ($m$)")
    ax2.set_ylabel("Normalized Residual\n $(y - f)/\\sigma$")
    ax2.set_ylim(-3.5, 3.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/idle_noise_validation.png", dpi=150)
    print("\nSaved plot to idle_noise_validation.png")

    # tracing time to run and memory to run
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(f"Current memory: {current / 1024**2:.2f} MB")
    print(f"Peak memory: {peak / 1024**2:.2f} MB")
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")


if __name__ == "__main__":
    run_validation()

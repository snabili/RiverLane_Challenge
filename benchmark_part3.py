#!/usr/bin/env python3
"""
Part 3 Benchmark, Profiling, Equivalence Testing, and Scaling Predictor.
"""

import cProfile
import io
import os
import platform
import pstats
import resource
import subprocess
import sys
import time
import math
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from gen_brickwork import generate_brickwork_circuit
from sim import parse_circuit, simulate as simulate_ref
from sim_fast import simulate_fast, simulate_statevector_fast


def get_system_info() -> Dict[str, str]:
    info = {
        "os": platform.platform(),
        "processor": platform.processor() or "unknown",
        "machine": platform.machine(),
        "cpu_cores_logical": str(os.cpu_count() or 1),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    # Try macOS sysctl for CPU brand and RAM size if available
    if sys.platform == "darwin":
        for key, label in [("machdep.cpu.brand_string", "cpu_brand"), ("hw.memsize", "mem_bytes")]:
            try:
                out = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
                if label == "mem_bytes":
                    gib = int(out) / (1024**3)
                    info["memory"] = f"{gib:.1f} GiB"
                else:
                    info[label] = out
            except Exception:
                pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        info["memory"] = f"{kb / (1024**2):.1f} GiB"
                        break
        except Exception:
            pass
    return info


def peak_rss_mb() -> float: # rss: residence set size
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux it is in KiB
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024.0

# quantifies differences among two bitstring measurements 
def total_variation_distance(counts_a: Dict[str, int], counts_b: Dict[str, int]) -> float:
    tot_a = sum(counts_a.values())
    tot_b = sum(counts_b.values())
    if tot_a == 0 or tot_b == 0:
        return 0.0
    keys = set(counts_a.keys()) | set(counts_b.keys())
    return 0.5 * sum(abs(counts_a.get(k, 0) / tot_a - counts_b.get(k, 0) / tot_b) for k in keys)


def max_marginal_bit_diff(counts_a: Dict[str, int], counts_b: Dict[str, int], n: int) -> float:
    tot_a = sum(counts_a.values())
    tot_b = sum(counts_b.values())
    if tot_a == 0 or tot_b == 0:
        return 0.0
    max_diff = 0.0
    for q in range(n):
        p_a = sum(cnt for bs, cnt in counts_a.items() if bs[q] == "1") / tot_a
        p_b = sum(cnt for bs, cnt in counts_b.items() if bs[q] == "1") / tot_b
        max_diff = max(max_diff, abs(p_a - p_b))
    return max_diff


def verify_equivalence() -> None:
    print("=== 1. Equivalence Verification (Reference vs. Fast) ===")
    # Noiseless parity check on n=8, D=10
    circ_8 = parse_circuit(generate_brickwork_circuit(num_qubits=8, depth=10, seed=101))
    ref_counts = simulate_ref(circ_8, shots=2000, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=7)
    fast_counts = simulate_fast(circ_8, shots=2000, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=7)
    tvd_noiseless = total_variation_distance(ref_counts, fast_counts)
    print(f"Noiseless (n=8, D=10, 2000 shots) TVD = {tvd_noiseless:.5f}")

    # Noisy statistical equivalence across multiple independent seeds (n=6, D=8)
    circ_6 = parse_circuit(generate_brickwork_circuit(num_qubits=6, depth=8, seed=202))
    shots = 8000
    agg_ref: Dict[str, int] = {}
    agg_fast: Dict[str, int] = {}
    for s in range(5):
        c_r = simulate_ref(circ_6, shots=shots, p_gate=0.005, p_idle=0.005, p_readout=0.02, seed=10 + s)
        c_f = simulate_fast(circ_6, shots=shots, p_gate=0.005, p_idle=0.005, p_readout=0.02, seed=500 + s)
        for k, v in c_r.items():
            agg_ref[k] = agg_ref.get(k, 0) + v
        for k, v in c_f.items():
            agg_fast[k] = agg_fast.get(k, 0) + v

    tvd_noisy = total_variation_distance(agg_ref, agg_fast)
    max_bit_diff = max_marginal_bit_diff(agg_ref, agg_fast, 6)
    # Expected sampling fluctuation for 40,000 shots is ~1/sqrt(40000) ~ 0.005 per bit
    print(f"Noisy (n=6, D=8, 40k total shots) TVD = {tvd_noisy:.5f}, max |dP(bit=1)| = {max_bit_diff:.5f}")
    assert max_bit_diff < 0.02, f"Marginal bit probabilities diverged unexpectedly: {max_bit_diff}" # 4xsigma statistical sanity check: 0.005*4


# measures where CPU time was spent & give stats on 6 highest CPU time consuming functions
def profile_hotspots() -> None:
    print("\n=== 2. Profiling Hotspots (cProfile) ===")
    circ_shots = parse_circuit(generate_brickwork_circuit(num_qubits=12, depth=20, seed=303))

    pr_ref = cProfile.Profile()
    pr_ref.enable()
    simulate_ref(circ_shots, shots=500, p_gate=1e-3, p_idle=1e-3, p_readout=1e-2, seed=1)
    pr_ref.disable()
    s_ref = io.StringIO()
    pstats.Stats(pr_ref, stream=s_ref).sort_stats("tottime").print_stats(6)
    print("Reference (sim.py) top hotspots (500 noisy shots, n=12, D=20):")
    print(s_ref.getvalue())

    pr_fast = cProfile.Profile()
    pr_fast.enable()
    simulate_fast(circ_shots, shots=5000, p_gate=1e-3, p_idle=1e-3, p_readout=1e-2, seed=1)
    pr_fast.disable()
    s_fast = io.StringIO()
    pstats.Stats(pr_fast, stream=s_fast).sort_stats("tottime").print_stats(6)
    print("Fast (sim_fast.py) top hotspots (5000 noisy shots, n=12, D=20):")
    print(s_fast.getvalue())


def benchmark_many_qubits(
    q_values: List[int], ref_max_q: int = 16, depth: int = 20
) -> Tuple[List[int], List[float], List[float], List[float], float, float]:
    print("\n=== 3. Regime 1: Many Qubits (1 shot, D=20, noiseless) ===")
    ref_times: List[float] = []
    fast_times: List[float] = []
    rss_vals: List[float] = []

    fit_qs: List[float] = []
    fit_log_t: List[float] = []

    for idx, n in enumerate(q_values):
        circ = parse_circuit(generate_brickwork_circuit(num_qubits=n, depth=depth, seed=400 + n))

        # Before running the final (largest) n, predict runtime from earlier points
        if idx == len(q_values) - 1 and len(fit_qs) >= 2:
            slope, intercept = np.polyfit(fit_qs, fit_log_t, 1)
            pred_t = math.exp(slope * n + intercept)
            print(f"[Prediction BEFORE running n={n}] Predicted fast runtime = {pred_t:.4f} s")

        if n <= ref_max_q: # --> running refernce simulator
            t0 = time.perf_counter()
            simulate_ref(circ, shots=1, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=1)
            ref_times.append(time.perf_counter() - t0)
        else:
            ref_times.append(float("nan"))

        # running fast simulator
        t0 = time.perf_counter()
        _ = simulate_statevector_fast(circ)
        dt_fast = time.perf_counter() - t0
        fast_times.append(dt_fast)
        cur_rss = peak_rss_mb() # querries maximum physical RAM
        rss_vals.append(cur_rss)

        # Estimate bytes moved per shot: ~30*n gates * 32 bytes/element * 2^n elements
        est_gates = depth * (n + n // 2)
        bytes_moved = est_gates * 32.0 * (1 << n)
        bw_gbps = (bytes_moved / dt_fast) / 1e9 # memory traffic

        speedup_str = (
            f"{ref_times[-1] / dt_fast:.1f}x vs ref"
            if not math.isnan(ref_times[-1])
            else "ref skipped (too slow)"
        )
        print(
            f"n={n:2d} | fast_time={dt_fast:.5f} s ({speedup_str}) | "
            f"est_BW={bw_gbps:.2f} GB/s | peak_RSS={cur_rss:.1f} MB"
        )

        # Fit on intermediate/large-cache-escaping points (e.g., n >= 10)
        if n >= 10 and idx < len(q_values) - 1: # skips tiny statevectors: 2**10 = 512
            fit_qs.append(float(n))
            fit_log_t.append(math.log(max(dt_fast, 1e-9)))

    actual_largest_t = fast_times[-1]
    if len(fit_qs) >= 2:
        slope, intercept = np.polyfit(fit_qs, fit_log_t, 1)
        pred_largest_t = math.exp(slope * q_values[-1] + intercept)
        print(
            f"Largest n={q_values[-1]} comparison: predicted={pred_largest_t:.4f} s, "
            f"actual={actual_largest_t:.4f} s"
        )
    else:
        pred_largest_t = actual_largest_t

    return q_values, ref_times, fast_times, rss_vals, pred_largest_t, actual_largest_t


def benchmark_many_shots(num_shots: int = 100_000, depth: int = 20) -> Tuple[float, float]:
    print("\n=== 4. Regime 2: Many Shots (n=12, D=20, p_gate=p_idle=1e-3, p_readout=1e-2) ===")
    circ = parse_circuit(generate_brickwork_circuit(num_qubits=12, depth=depth, seed=505))

    # Measure reference on a smaller sample (e.g. 2,000 shots) and scale to estimate 100k time
    ref_sample_shots = 500
    t0 = time.perf_counter()
    simulate_ref(circ, shots=ref_sample_shots, p_gate=1e-3, p_idle=1e-3, p_readout=1e-2, seed=1)
    dt_ref_sample = time.perf_counter() - t0
    ref_sps = ref_sample_shots / dt_ref_sample # shot per sample
    est_ref_100k = num_shots / ref_sps

    # Measure fast simulator on full num_shots
    t0 = time.perf_counter()
    simulate_fast(circ, shots=num_shots, p_gate=1e-3, p_idle=1e-3, p_readout=1e-2, seed=1, batch_size=10)
    dt_fast_full = time.perf_counter() - t0
    fast_sps = num_shots / dt_fast_full

    print(
        f"Reference (est. from {ref_sample_shots} shots): {ref_sps:,.1f} shots/s "
        f"(est. {est_ref_100k:.2f} s for {num_shots:,} shots)"
    )
    print(
        f"Fast ({num_shots:,} shots): {fast_sps:,.1f} shots/s "
        f"({dt_fast_full:.3f} s total, {fast_sps / ref_sps:.1f}x throughput)"
    )
    return ref_sps, fast_sps


def plot_results(
    q_values: List[int],
    ref_times: List[float],
    fast_times: List[float],
    pred_largest_t: float,
    ref_sps: float,
    fast_sps: float,
) -> None:
    # Plot 1: Many qubits wall-clock time on log scale
    plt.figure(figsize=(8, 5))
    valid_ref_q = [q for q, t in zip(q_values, ref_times) if not math.isnan(t)]
    valid_ref_t = [t for t in ref_times if not math.isnan(t)]
    if valid_ref_q:
        plt.loglog(valid_ref_q, valid_ref_t, "o--", label="Part 1 Reference (sim.py)")
    plt.loglog(q_values, fast_times, "s-", label="Fast Simulator (sim_fast.py)")
    plt.scatter([q_values[-1]], [pred_largest_t], marker="x", s=90, zorder=5, label=f"Predicted n={q_values[-1]}")
    plt.xlabel("Number of qubits n (log scale)")
    plt.ylabel("Wall-clock time [s] (log scale)")
    plt.title("Many-Qubits Scaling (1 shot, D=20, noiseless)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/many_qubits_scaling.png", dpi=150)

    # Plot 2: Many shots throughput (shots/sec)
    plt.figure(figsize=(6.5, 4.5))
    labels = ["Part 1 Reference\n(sim.py)", "Fast Batched\n(sim_fast.py)"]
    vals = [ref_sps, fast_sps]
    bars = plt.bar(labels, vals, width=0.45)
    for bar, v in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width() / 2, v * 1.03, f"{v:,.0f}/s", ha="center", va="bottom", fontsize=10)
    plt.ylabel("Throughput (shots / s)")
    plt.title("Many-Shots Throughput (n=12, D=20, 100k shots, noisy)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/many_shots_throughput.png", dpi=150)
    print("\nSaved many_qubits_scaling.png and many_shots_throughput.png")


def main() -> None:
    sys_info = get_system_info()
    print("=== Hardware & Environment ===")
    for k, v in sys_info.items():
        print(f"  {k}: {v}")

    verify_equivalence()
    profile_hotspots()

    # Adjust upper qubit bound to match your machine's RAM (e.g., 4..20 on 8-16 GiB RAM)
    q_vals = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    q_vals, ref_t, fast_t, _, pred_t, _ = benchmark_many_qubits(q_vals, ref_max_q=14, depth=20)
    ref_sps, fast_sps = benchmark_many_shots(num_shots=100_000, depth=20)
    plot_results(q_vals, ref_t, fast_t, pred_t, ref_sps, fast_sps)


if __name__ == "__main__":
    main()

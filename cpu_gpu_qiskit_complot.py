#!/usr/bin/env python3
"""Generate comparison plot from saved CPU and GPU+Qiskit JSON result files."""

import argparse
import json
import math
from typing import Any, Dict, List

import matplotlib.pyplot as plt


def _finite_pairs(qs: List[int], vals: List[float]):
    out_q: List[int] = []
    out_v: List[float] = []
    for q, v in zip(qs, vals):
        if v is not None and not math.isnan(float(v)):
            out_q.append(q)
            out_v.append(float(v))
    return out_q, out_v


def make_plot(cpu_json: str, gpu_qiskit_json: str, out_png: str) -> None:
    with open(cpu_json, "r", encoding="utf-8") as f:
        cpu_data: Dict[str, Any] = json.load(f)
    with open(gpu_qiskit_json, "r", encoding="utf-8") as f:
        gq_data: Dict[str, Any] = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Panel 1: 1-shot statevector scaling
    c_mq = cpu_data.get("many_qubits", {})
    c_qs = c_mq.get("q_values", [])
    rq, rt = _finite_pairs(c_qs, c_mq.get("ref_times_s", []))
    fq, ft = _finite_pairs(c_qs, c_mq.get("fast_cpu_times_s", []))
    if rq:
        ax1.loglog(rq, rt, "o--", label="Reference CPU (sim.py)")
    if fq:
        ax1.loglog(fq, ft, "d-.", label="Fast CPU (sim_fast.py)")

    g_mq = gq_data.get("gpu_many_qubits", {})
    g_qs = g_mq.get("q_values", c_qs)
    gq, gt = _finite_pairs(g_qs, g_mq.get("gpu_sv_times_s", []))
    if gq:
        ax1.loglog(gq, gt, "s-", label="Torch GPU Statevector")

    ax1.set_xlabel("Number of qubits n (log scale)")
    ax1.set_ylabel("Wall-clock time [s] (log scale)")
    ax1.set_title("Statevector Scaling (1 shot)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    # Panel 2: Noisy shot throughput (shots/s)
    labels: List[str] = []
    values: List[float] = []

    c_ms = cpu_data.get("many_shots", {})
    if c_ms.get("ref_sps") is not None and not math.isnan(float(c_ms["ref_sps"])):
        labels.append("Ref CPU\n(est.)")
        values.append(float(c_ms["ref_sps"]))
    if c_ms.get("fast_cpu_sps") is not None and not math.isnan(float(c_ms["fast_cpu_sps"])):
        labels.append("Fast CPU\n(sim_fast)")
        values.append(float(c_ms["fast_cpu_sps"]))

    g_ms = gq_data.get("gpu_many_shots", {})
    if g_ms.get("gpu_sps") is not None and not math.isnan(float(g_ms["gpu_sps"])):
        labels.append("Torch GPU\nBatched")
        values.append(float(g_ms["gpu_sps"]))

    aer_info = gq_data.get("qiskit_aer", {})
    if aer_info.get("qiskit_aer_noisy_sps") is not None and not math.isnan(float(aer_info["qiskit_aer_noisy_sps"])):
        labels.append("Qiskit Aer\nNoisy")
        values.append(float(aer_info["qiskit_aer_noisy_sps"]))

    bars = ax2.bar(labels, values, width=0.5)
    for bar, val in zip(bars, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.03,
            f"{val:,.0f}/s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    tvd = aer_info.get("tvd_aer_vs_fast")
    title_suffix = f" | TVD={tvd:.4f}" if isinstance(tvd, (int, float)) and not math.isnan(tvd) else ""
    ax2.set_ylabel("Throughput (shots / s)")
    ax2.set_title(f"Noisy Shot Throughput{title_suffix}")
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Saved comparison plot to {out_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot CPU vs GPU vs Qiskit Aer from saved JSON results.")
    parser.add_argument("--cpu-json", type=str, default="json_files/results_cpu.json", help="Saved CPU JSON file.")
    parser.add_argument("--gpu-qiskit-json", type=str, default="json_files/results_gpu_qiskit.json", help="Saved GPU+Qiskit JSON.")
    parser.add_argument("--out-png", type=str, default="plots/comparison_cpu_gpu_qiskit.png", help="Output plot filename.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    make_plot(args.cpu_json, args.gpu_qiskit_json, args.out_png)


if __name__ == "__main__":
    main()

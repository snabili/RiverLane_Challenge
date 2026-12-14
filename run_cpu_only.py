#!/usr/bin/env python3
"""Run CPU-only benchmarks using functions from benchmark_part3.py and save to JSON."""

import argparse
import inspect
import json
from typing import Any, Dict, List

import benchmark_part3 as bp3

try:
    from benchmark_part3_gpu import TorchDeviceBackend as _GpuTorchDeviceBackend
except ImportError:
    _GpuTorchDeviceBackend = None  # type: ignore


class _CpuOnlyBackend:
    """Minimal CPU fallback when benchmark_part3_gpu is not imported."""

    kind: str = "cpu"
    device_name: str = "CPU only"
    torch_version: str = "not loaded"
    is_gpu: bool = False

    def synchronize(self) -> None:
        pass

    def reset_peak_memory(self) -> None:
        pass

    def gpu_mem_mb(self) -> float:
        return 0.0


def _make_cpu_backend() -> Any:
    if _GpuTorchDeviceBackend is not None:
        return _GpuTorchDeviceBackend("cpu")
    return _CpuOnlyBackend()


def _call_compatible(fn: Any, candidates: Dict[str, Any]) -> Any:
    """Call `fn` passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(**candidates)
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    return fn(**kwargs)


def run_cpu_benchmarks(
    q_values: List[int],
    depth: int,
    shots: int,
    batch_size: int,
    out_json: str,
) -> Dict[str, Any]:
    backend = _make_cpu_backend()

    # 1. System info (0 args in benchmark_part3.py, optional backend in benchmark_part3_gpu.py)
    sys_info = _call_compatible(bp3.get_system_info, {"backend": backend})

    # 2. Many-qubits benchmark
    ref_max_q = min(14, max(q_values)) if q_values else 14
    mq_res = _call_compatible(
        bp3.benchmark_many_qubits,
        {
            "q_values": q_values,
            "backend": backend,
            "ref_max_q": ref_max_q,
            "depth": depth,
        },
    )
    # Normalize return tuple regardless of whether gpu_times is included
    if isinstance(mq_res, tuple):
        if len(mq_res) == 7:
            q_vals, ref_t, fast_cpu_t, _, rss_vals, pred_t, actual_t = mq_res
        elif len(mq_res) == 6:
            q_vals, ref_t, fast_cpu_t, rss_vals, pred_t, actual_t = mq_res
        else:
            raise ValueError(f"Unexpected benchmark_many_qubits return length: {len(mq_res)}")
    else:
        raise TypeError("benchmark_many_qubits must return a tuple.")

    # 3. Many-shots benchmark
    ms_res = _call_compatible(
        bp3.benchmark_many_shots,
        {
            "backend": backend,
            "num_shots": shots,
            "depth": depth,
            "batch_size": batch_size,
            "gpu_chunk_size": 1,
        },
    )
    if isinstance(ms_res, tuple):
        if len(ms_res) == 3:
            ref_sps, fast_sps, _ = ms_res
        elif len(ms_res) == 2:
            ref_sps, fast_sps = ms_res
        else:
            raise ValueError(f"Unexpected benchmark_many_shots return length: {len(ms_res)}")
    else:
        raise TypeError("benchmark_many_shots must return a tuple.")

    payload: Dict[str, Any] = {
        "system_info": sys_info,
        "config": {
            "q_values": q_vals,
            "depth": depth,
            "shots": shots,
            "batch_size": batch_size,
        },
        "many_qubits": {
            "q_values": q_vals,
            "ref_times_s": ref_t,
            "fast_cpu_times_s": fast_cpu_t,
            "rss_mb": rss_vals,
            "pred_largest_s": pred_t,
            "actual_largest_s": actual_t,
        },
        "many_shots": {
            "ref_sps": ref_sps,
            "fast_cpu_sps": fast_sps,
        },
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved CPU results to {out_json}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only benchmark runner reusing benchmark_part3.py.")
    parser.add_argument("--qubits", type=str, default="4,6,8,10,12,14,16", help="Comma-separated qubit counts.")
    parser.add_argument("--depth", type=int, default=20, help="Circuit depth.")
    parser.add_argument("--shots", type=int, default=100_000, help="Shots for many-shots benchmark.")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for simulate_fast.")
    parser.add_argument("--out-json", type=str, default="json_files/results_cpu.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q_values = [int(x.strip()) for x in args.qubits.split(",") if x.strip()]
    run_cpu_benchmarks(
        q_values=q_values,
        depth=args.depth,
        shots=args.shots,
        batch_size=args.batch_size,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()

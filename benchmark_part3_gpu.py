#!/usr/bin/env python3
"""
Part 3 Benchmark, Profiling, Equivalence Testing, and Scaling Predictor
with PyTorch GPU (MPS / CUDA) loading, GPU warm-up, sim_fast comparison,
and batched shot simulation on Torch GPU.
"""

import argparse
import cProfile
import io
import math
import os
import platform
import pstats
import resource
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from gen_brickwork import generate_brickwork_circuit
from sim import parse_circuit, simulate as simulate_ref
from sim_fast import simulate_fast, simulate_statevector_fast


class TorchDeviceBackend:
    """Wrapper for PyTorch execution on MPS (Apple Silicon), CUDA, or CPU."""

    def __init__(self, requested_device: str = "cpu") -> None:
        self.requested = requested_device
        self.kind: str = "cpu"
        self.device_name: str = "CPU only"
        self.torch = None
        self.torch_device = None
        self.torch_version: str = "not loaded"

        if requested_device == "cpu":
            return

        try:
            import torch  # type: ignore
        except ImportError:
            if requested_device == "gpu":
                print("[Warning] PyTorch is not installed; falling back to CPU.")
            return

        self.torch = torch
        self.torch_version = torch.__version__

        if torch.cuda.is_available():
            self.kind = "torch_cuda"
            self.device_name = torch.cuda.get_device_name(0)
            self.torch_device = torch.device("cuda")
            return

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.kind = "torch_mps"
            self.device_name = "Apple Silicon MPS"
            self.torch_device = torch.device("mps")
            return

        if requested_device == "gpu":
            print("[Warning] --device gpu requested, but no MPS or CUDA GPU is available; falling back to CPU.")

    @property
    def is_gpu(self) -> bool:
        return self.kind in ("torch_cuda", "torch_mps")

    def synchronize(self) -> None:
        if self.torch is None:
            return
        if self.kind == "torch_cuda":
            self.torch.cuda.synchronize()
        elif self.kind == "torch_mps":
            self.torch.mps.synchronize()

    def reset_peak_memory(self) -> None:
        if self.torch is None:
            return
        if self.kind == "torch_cuda":
            self.torch.cuda.reset_peak_memory_stats()
        elif self.kind == "torch_mps" and hasattr(self.torch.mps, "reset_peak_memory_stats"):
            try:
                self.torch.mps.reset_peak_memory_stats()
            except Exception:
                pass

    def gpu_mem_mb(self) -> float:
        if self.torch is None:
            return 0.0
        if self.kind == "torch_cuda":
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
        if self.kind == "torch_mps" and hasattr(self.torch.mps, "current_allocated_memory"):
            return self.torch.mps.current_allocated_memory() / (1024 * 1024)
        return 0.0


def get_system_info(backend: Optional[TorchDeviceBackend] = None) -> Dict[str, str]:
    info = {
        "os": platform.platform(),
        "processor": platform.processor() or "unknown",
        "machine": platform.machine(),
        "cpu_cores_logical": str(os.cpu_count() or 1),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": backend.torch_version if backend else "not loaded",
        "backend": backend.kind if backend else "cpu",
        "device": backend.device_name if backend else "CPU only",
    }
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


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024.0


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
    circ_8 = parse_circuit(generate_brickwork_circuit(num_qubits=8, depth=10, seed=101))
    ref_counts = simulate_ref(circ_8, shots=2000, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=7)
    fast_counts = simulate_fast(circ_8, shots=2000, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=7)
    tvd_noiseless = total_variation_distance(ref_counts, fast_counts)
    print(f"Noiseless (n=8, D=10, 2000 shots) TVD = {tvd_noiseless:.5f}") # smaller nshots --> higher TVD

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
    print(f"Noisy (n=6, D=8, 40k total shots) TVD = {tvd_noisy:.5f}, max |dP(bit=1)| = {max_bit_diff:.5f}") # # higher nshots --> lower TVD
    assert max_bit_diff < 0.02, f"Marginal bit probabilities diverged unexpectedly: {max_bit_diff}"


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


def _flatten_ops(container: Any) -> List[Any]:
    out: List[Any] = []
    if isinstance(container, (list, tuple)):
        for item in container:
            if isinstance(item, (list, tuple)):
                out.extend(_flatten_ops(item))
            else:
                out.append(item)
        return out
    for sub_attr in ("ops", "gates", "operations"):
        sub_val = getattr(container, sub_attr, None)
        if sub_val is not None:
            return _flatten_ops(sub_val)
    try:
        for item in container:
            out.extend(_flatten_ops(item))
        return out
    except TypeError:
        return [container]


def _extract_gates(circ: Any) -> List[Any]:
    for attr in ("steps", "layers", "moments", "slices", "gates", "ops", "operations", "instructions"):
        val = getattr(circ, attr, None)
        if val is not None:
            ops = _flatten_ops(val)
            if ops:
                return ops
    try:
        return _flatten_ops(list(circ))
    except TypeError as exc:
        raise AttributeError(
            f"Cannot extract operations from {type(circ).__name__}; inspect vars(circ) in sim.py."
        ) from exc


def _parse_gate_entry(gate: Any) -> Tuple[str, Tuple[int, ...], Optional[float], Optional[np.ndarray]]:
    if isinstance(gate, (tuple, list)) and len(gate) >= 2:
        name = str(gate[0])
        if isinstance(gate[1], (tuple, list)):
            qubits = tuple(int(q) for q in gate[1])
            angle: Optional[float] = None
            mat: Optional[np.ndarray] = None
            for extra in gate[2:]:
                if extra is None:
                    continue
                if isinstance(extra, (int, float, np.floating, np.integer)):
                    angle = float(extra)
                else:
                    mat = np.asarray(extra)
            return name, qubits, angle, mat

        q_list: List[int] = []
        angle = None
        mat = None
        for item in gate[1:]:
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                q_list.append(int(item))
            elif isinstance(item, (float, np.floating)):
                angle = float(item)
            elif item is not None:
                mat = np.asarray(item)
        return name, tuple(q_list), angle, mat

    name = str(getattr(gate, "name", getattr(gate, "gate", getattr(gate, "kind", ""))))
    for q_attr in ("qubits", "targets"):
        q_val = getattr(gate, q_attr, None)
        if q_val is not None:
            if isinstance(q_val, int):
                qubits = (int(q_val),)
            else:
                qubits = tuple(int(q) for q in q_val)
            break
    else:
        if hasattr(gate, "target") and hasattr(gate, "control"):
            qubits = (int(gate.control), int(gate.target))
        elif hasattr(gate, "target"):
            qubits = (int(gate.target),)
        else:
            raise ValueError(f"Unrecognized gate/operation format: {gate!r}")

    angle = None
    for a_attr in ("angle", "theta", "param", "phi"):
        a_val = getattr(gate, a_attr, None)
        if a_val is not None:
            angle = float(a_val)
            break

    raw_mat = getattr(gate, "matrix", None)
    mat = np.asarray(raw_mat) if raw_mat is not None else None
    return name, qubits, angle, mat


def _gate_matrix_numpy(name: str, angle: Optional[float], mat: Optional[np.ndarray]) -> np.ndarray:
    if mat is not None and mat.shape == (2, 2):
        return np.asarray(mat, dtype=np.complex128)

    g = name.upper()
    if g in ("I", "ID", "IDLE"):
        return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]], dtype=np.complex128)
    if g == "X":
        return np.array([[0.0 + 0.0j, 1.0 + 0.0j], [1.0 + 0.0j, 0.0 + 0.0j]], dtype=np.complex128)
    if g == "Y":
        return np.array([[0.0 + 0.0j, -1.0j], [1.0j, 0.0 + 0.0j]], dtype=np.complex128)
    if g == "Z":
        return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, -1.0 + 0.0j]], dtype=np.complex128)
    if g == "H":
        s = 1.0 / math.sqrt(2.0)
        return np.array([[s + 0.0j, s + 0.0j], [s + 0.0j, -s + 0.0j]], dtype=np.complex128)
    if g == "S":
        return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0j]], dtype=np.complex128)
    if g == "SDG":
        return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, -1.0j]], dtype=np.complex128)
    if g == "T":
        t_phase = complex(math.cos(math.pi / 4), math.sin(math.pi / 4))
        return np.array([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, t_phase]], dtype=np.complex128)
    if g in ("RX", "RY", "RZ"):
        theta = 0.0 if angle is None else float(angle)
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        if g == "RX":
            return np.array([[complex(c, 0.0), complex(0.0, -s)], [complex(0.0, -s), complex(c, 0.0)]], dtype=np.complex128)
        if g == "RY":
            return np.array([[complex(c, 0.0), complex(-s, 0.0)], [complex(s, 0.0), complex(c, 0.0)]], dtype=np.complex128)
        e_neg = complex(math.cos(-0.5 * theta), math.sin(-0.5 * theta))
        e_pos = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
        return np.array([[e_neg, 0.0 + 0.0j], [0.0 + 0.0j, e_pos]], dtype=np.complex128)
    raise ValueError(f"Unsupported 1-qubit gate {name!r}")


def _gate_matrix_torch(
    torch_mod: Any, name: str, angle: Optional[float], mat: Optional[np.ndarray], cdtype: Any, dev: Any
) -> Any:
    np_mat = _gate_matrix_numpy(name, angle, mat)
    return torch_mod.as_tensor(np_mat, dtype=cdtype, device=dev)


def _apply_1q_3d_torch(torch_mod: Any, state_1d: Any, q: int, num_qubits: int, t_mat: Any) -> Any:
    """Applies a 2x2 matrix to a 1D statevector using a rank-3 view (safe for MPS up to n=20+)."""
    dim = 1 << num_qubits
    step = 1 << (num_qubits - 1 - q)
    view3 = state_1d.reshape(-1, 2, step)
    a0 = view3[:, 0, :]
    a1 = view3[:, 1, :]
    new0 = t_mat[0, 0] * a0 + t_mat[0, 1] * a1
    new1 = t_mat[1, 0] * a0 + t_mat[1, 1] * a1
    return torch_mod.stack((new0, new1), dim=1).reshape(dim)


def _apply_cx_3d_torch(torch_mod: Any, state_1d: Any, ctrl: int, tgt: int, num_qubits: int) -> Any:
    """Applies CNOT(ctrl, tgt) on a 1D statevector without torch.nonzero or rank-n tensors."""
    dim = 1 << num_qubits
    c_step = 1 << (num_qubits - 1 - ctrl)
    t_step = 1 << (num_qubits - 1 - tgt)
    out = state_1d.clone()

    if ctrl < tgt:
        # Layout: (outer_c, 2_c, mid, 2_t, inner_t)
        mid = max(1, c_step // (2 * t_step))
        v5 = out.reshape(-1, 2, mid, 2, t_step)
        # Swap target bit 0 and 1 where control bit == 1
        t0 = v5[:, 1, :, 0, :].clone()
        t1 = v5[:, 1, :, 1, :].clone()
        v5[:, 1, :, 0, :] = t1
        v5[:, 1, :, 1, :] = t0
        return v5.reshape(dim)

    # ctrl > tgt: target bit sits at a larger stride than control bit
    # Layout: (outer_t, 2_t, mid, 2_c, inner_c)
    mid = max(1, t_step // (2 * c_step))
    v5 = out.reshape(-1, 2, mid, 2, c_step)
    t0 = v5[:, 0, :, 1, :].clone()
    t1 = v5[:, 1, :, 1, :].clone()
    v5[:, 0, :, 1, :] = t1
    v5[:, 1, :, 1, :] = t0
    return v5.reshape(dim)


def simulate_statevector_torch(circ: Any, backend: TorchDeviceBackend) -> Any:
    torch_mod = backend.torch
    assert torch_mod is not None and backend.torch_device is not None
    num_qubits = int(getattr(circ, "num_qubits"))
    dim = 1 << num_qubits
    dev = backend.torch_device
    cdtype = torch_mod.complex64 if backend.kind == "torch_mps" else torch_mod.complex128

    raw_gates = _extract_gates(circ)
    prepared: List[Tuple[str, Tuple[int, ...], Any]] = []
    for raw_g in raw_gates:
        name, qubits, angle, mat = _parse_gate_entry(raw_g)
        if len(qubits) == 1:
            prepared.append(("1q", qubits, _gate_matrix_torch(torch_mod, name, angle, mat, cdtype, dev)))
        elif len(qubits) == 2 and name.upper() in ("CX", "CNOT"):
            prepared.append(("cx", qubits, None))
        else:
            raise ValueError(f"Unsupported gate in Torch statevector runner: {raw_g!r}")

    state = torch_mod.zeros(dim, dtype=cdtype, device=dev)
    state[0] = 1.0 + 0.0j

    backend.synchronize()
    for kind, qubits, t_mat in prepared:
        if kind == "1q":
            state = _apply_1q_3d_torch(torch_mod, state, qubits[0], num_qubits, t_mat)
        elif kind == "cx":
            state = _apply_cx_3d_torch(torch_mod, state, qubits[0], qubits[1], num_qubits)

    backend.synchronize()
    return state


def simulate_shots_torch(
    circ: Any,
    shots: int,
    p_gate: float,
    p_idle: float,
    p_readout: float,
    seed: int,
    backend: TorchDeviceBackend,
    shot_chunk_size: int = 2048,
) -> Dict[str, int]:
    """
    Runs noisy Monte Carlo shots in batches across a (B, dim) tensor on Torch GPU.
    """
    torch_mod = backend.torch
    assert torch_mod is not None and backend.torch_device is not None
    num_qubits = int(getattr(circ, "num_qubits"))
    dim = 1 << num_qubits
    dev = backend.torch_device
    cdtype = torch_mod.complex64 if backend.kind == "torch_mps" else torch_mod.complex128

    raw_gates = _extract_gates(circ)
    parsed_ops: List[Tuple[str, Tuple[int, ...], Any]] = []
    for raw_g in raw_gates:
        name, qubits, angle, mat = _parse_gate_entry(raw_g)
        if len(qubits) == 1:
            parsed_ops.append(("1q", qubits, _gate_matrix_torch(torch_mod, name, angle, mat, cdtype, dev)))
        elif len(qubits) == 2 and name.upper() in ("CX", "CNOT"):
            parsed_ops.append(("cx", qubits, None))
        else:
            raise ValueError(f"Unsupported gate in Torch shot runner: {raw_g!r}")

    pauli_mats = [
        _gate_matrix_torch(torch_mod, "X", None, None, cdtype, dev),
        _gate_matrix_torch(torch_mod, "Y", None, None, cdtype, dev),
        _gate_matrix_torch(torch_mod, "Z", None, None, cdtype, dev),
    ]

    rng = np.random.default_rng(seed)
    counts: Dict[str, int] = {}

    backend.synchronize()
    remaining = shots
    while remaining > 0:
        b = min(shot_chunk_size, remaining)
        remaining -= b

        # Batch state shape: (b, dim)
        state = torch_mod.zeros((b, dim), dtype=cdtype, device=dev)
        state[:, 0] = 1.0 + 0.0j

        for kind, qubits, t_mat in parsed_ops:
            if kind == "1q":
                q = qubits[0]
                step = 1 << (num_qubits - 1 - q)
                v3 = state.reshape(b, -1, 2, step)
                a0 = v3[:, :, 0, :]
                a1 = v3[:, :, 1, :]
                n0 = t_mat[0, 0] * a0 + t_mat[0, 1] * a1
                n1 = t_mat[1, 0] * a0 + t_mat[1, 1] * a1
                state = torch_mod.stack((n0, n1), dim=2).reshape(b, dim)

                if p_gate > 0.0:
                    r_vals = rng.random(b)
                    for shot_i in np.flatnonzero(r_vals < p_gate):
                        p_idx = int(r_vals[shot_i] / (p_gate / 3.0)) % 3
                        state[shot_i] = _apply_1q_3d_torch(torch_mod, state[shot_i], q, num_qubits, pauli_mats[p_idx])

            elif kind == "cx":
                ctrl, tgt = qubits[0], qubits[1]
                for shot_i in range(b):
                    state[shot_i] = _apply_cx_3d_torch(torch_mod, state[shot_i], ctrl, tgt, num_qubits)

                if p_gate > 0.0:
                    for q in (ctrl, tgt):
                        r_vals = rng.random(b)
                        for shot_i in np.flatnonzero(r_vals < p_gate):
                            p_idx = int(r_vals[shot_i] / (p_gate / 3.0)) % 3
                            state[shot_i] = _apply_1q_3d_torch(
                                torch_mod, state[shot_i], q, num_qubits, pauli_mats[p_idx]
                            )

            if p_idle > 0.0:
                active = set(qubits)
                for q in range(num_qubits):
                    if q in active:
                        continue
                    r_vals = rng.random(b)
                    for shot_i in np.flatnonzero(r_vals < p_idle):
                        p_idx = int(r_vals[shot_i] / (p_idle / 3.0)) % 3
                        state[shot_i] = _apply_1q_3d_torch(torch_mod, state[shot_i], q, num_qubits, pauli_mats[p_idx])

        probs = (state.real * state.real + state.imag * state.imag).detach().cpu().numpy()
        probs = np.clip(probs, 0.0, None)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        probs = probs / row_sums
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0

        u_draws = rng.random((b, 1))
        outcome_indices = (u_draws > cdf).sum(axis=1)
        outcome_indices = np.clip(outcome_indices, 0, dim - 1)

        if p_readout > 0.0:
            flips = rng.random((b, num_qubits)) < p_readout
            weights = (1 << np.arange(num_qubits - 1, -1, -1, dtype=np.int64))[None, :]
            bit_arr = ((outcome_indices[:, None] & weights) != 0).astype(np.int64)
            bit_arr = np.bitwise_xor(bit_arr, flips.astype(np.int64))
            outcome_indices = (bit_arr * weights).sum(axis=1)

        for idx_val in outcome_indices:
            bs = format(int(idx_val), f"0{num_qubits}b")
            counts[bs] = counts.get(bs, 0) + 1

    backend.synchronize()
    return counts


def benchmark_many_qubits(
    q_values: List[int],
    backend: TorchDeviceBackend,
    ref_max_q: int = 14,
    depth: int = 20,
) -> Tuple[List[int], List[float], List[float], List[float], List[float], float, float]:
    print("\n=== 3. Regime 1: Many Qubits (1 shot, D=20, noiseless) ===")
    ref_times: List[float] = []
    fast_cpu_times: List[float] = []
    gpu_times: List[float] = []
    rss_vals: List[float] = []

    fit_qs: List[float] = []
    fit_log_t_cpu: List[float] = []
    fit_log_t_gpu: List[float] = []
    backend.reset_peak_memory()

    # Warm-up pass on smallest circuit so MPS shader compilation is not timed
    if backend.is_gpu and q_values:
        warmup_circ = parse_circuit(generate_brickwork_circuit(num_qubits=q_values[0], depth=depth, seed=999))
        _ = simulate_statevector_torch(warmup_circ, backend)
        _ = simulate_statevector_fast(warmup_circ)

    for idx, n in enumerate(q_values):
        circ = parse_circuit(generate_brickwork_circuit(num_qubits=n, depth=depth, seed=400 + n))

        if idx == len(q_values) - 1 and len(fit_qs) >= 2:
            slope_c, int_c = np.polyfit(fit_qs, fit_log_t_cpu, 1)
            pred_c = math.exp(slope_c * n + int_c)
            if backend.is_gpu:
                slope_g, int_g = np.polyfit(fit_qs, fit_log_t_gpu, 1)
                pred_g = math.exp(slope_g * n + int_g)
                print(f"[Prediction BEFORE running n={n}] fast_CPU={pred_c:.4f} s | Torch_GPU={pred_g:.4f} s")
            else:
                print(f"[Prediction BEFORE running n={n}] fast_CPU={pred_c:.4f} s")

        if n <= ref_max_q:
            t0 = time.perf_counter()
            simulate_ref(circ, shots=1, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=1)
            ref_times.append(time.perf_counter() - t0)
        else:
            ref_times.append(float("nan"))

        t0 = time.perf_counter()
        _ = simulate_statevector_fast(circ)
        dt_fast_cpu = time.perf_counter() - t0
        fast_cpu_times.append(dt_fast_cpu)

        if backend.is_gpu:
            t0 = time.perf_counter()
            _ = simulate_statevector_torch(circ, backend)
            dt_gpu = time.perf_counter() - t0
        else:
            dt_gpu = float("nan")
        gpu_times.append(dt_gpu)

        cur_rss = peak_rss_mb()
        rss_vals.append(cur_rss)

        active_dt = dt_gpu if backend.is_gpu else dt_fast_cpu
        est_gates = depth * (n + n // 2)
        bytes_moved = est_gates * 32.0 * (1 << n)
        bw_gbps = (bytes_moved / max(active_dt, 1e-12)) / 1e9

        ref_ratio = (
            f"{ref_times[-1] / max(active_dt, 1e-12):.1f}x vs ref"
            if not math.isnan(ref_times[-1])
            else "ref skipped"
        )
        gpu_str = f" | torch_GPU={dt_gpu:.5f} s" if backend.is_gpu else ""
        gpu_mem_str = f" | GPU_mem={backend.gpu_mem_mb():.1f} MB" if backend.is_gpu else ""
        print(
            f"n={n:2d} | fast_CPU={dt_fast_cpu:.5f} s{gpu_str} ({ref_ratio}) | "
            f"est_BW={bw_gbps:.2f} GB/s | peak_RSS={cur_rss:.1f} MB{gpu_mem_str}"
        )

        if n >= 10 and idx < len(q_values) - 1:
            fit_qs.append(float(n))
            fit_log_t_cpu.append(math.log(max(dt_fast_cpu, 1e-9)))
            if backend.is_gpu:
                fit_log_t_gpu.append(math.log(max(dt_gpu, 1e-9)))

    primary_times = gpu_times if backend.is_gpu else fast_cpu_times
    fit_log_primary = fit_log_t_gpu if backend.is_gpu else fit_log_t_cpu
    actual_largest_t = primary_times[-1]
    if len(fit_qs) >= 2:
        slope, intercept = np.polyfit(fit_qs, fit_log_primary, 1)
        pred_largest_t = math.exp(slope * q_values[-1] + intercept)
        print(
            f"Largest n={q_values[-1]} comparison: predicted={pred_largest_t:.4f} s, "
            f"actual={actual_largest_t:.4f} s"
        )
    else:
        pred_largest_t = actual_largest_t

    return q_values, ref_times, fast_cpu_times, gpu_times, rss_vals, pred_largest_t, actual_largest_t


def benchmark_many_shots(
    backend: TorchDeviceBackend,
    num_shots: int = 100_000,
    depth: int = 20,
    batch_size: int = 10,
    gpu_chunk_size: int = 2048,
) -> Tuple[float, float, float]:
    print(f"\n=== 4. Regime 2: Many Shots (n=12, D=20, p_gate=p_idle=1e-3, p_readout=1e-2) ===")
    circ = parse_circuit(generate_brickwork_circuit(num_qubits=12, depth=depth, seed=505))

    if backend.is_gpu:
        _ = simulate_shots_torch(
            circ,
            shots=min(256, num_shots),
            p_gate=1e-3,
            p_idle=1e-3,
            p_readout=1e-2,
            seed=99,
            backend=backend,
            shot_chunk_size=min(256, gpu_chunk_size),
        )

    ref_sample_shots = 500
    t0 = time.perf_counter()
    simulate_ref(circ, shots=ref_sample_shots, p_gate=1e-3, p_idle=1e-3, p_readout=1e-2, seed=1)
    dt_ref_sample = time.perf_counter() - t0
    ref_sps = ref_sample_shots / dt_ref_sample
    est_ref_100k = num_shots / ref_sps

    t0 = time.perf_counter()
    simulate_fast(
        circ,
        shots=num_shots,
        p_gate=1e-3,
        p_idle=1e-3,
        p_readout=1e-2,
        seed=1,
        batch_size=batch_size,
    )
    dt_fast_full = time.perf_counter() - t0
    fast_sps = num_shots / dt_fast_full

    print(
        f"Reference (est. from {ref_sample_shots} shots): {ref_sps:,.1f} shots/s "
        f"(est. {est_ref_100k:.2f} s for {num_shots:,} shots)"
    )
    print(
        f"Fast CPU ({num_shots:,} shots): {fast_sps:,.1f} shots/s "
        f"({dt_fast_full:.3f} s total, {fast_sps / ref_sps:.1f}x throughput)"
    )

    if backend.is_gpu:
        t0 = time.perf_counter()
        _ = simulate_shots_torch(
            circ,
            shots=num_shots,
            p_gate=1e-3,
            p_idle=1e-3,
            p_readout=1e-2,
            seed=1,
            backend=backend,
            shot_chunk_size=gpu_chunk_size,
        )
        dt_gpu_full = time.perf_counter() - t0
        gpu_sps = num_shots / dt_gpu_full
        print(
            f"Torch GPU batched ({num_shots:,} shots, chunk={gpu_chunk_size}): {gpu_sps:,.1f} shots/s "
            f"({dt_gpu_full:.3f} s total, {gpu_sps / ref_sps:.1f}x vs ref, {gpu_sps / fast_sps:.2f}x vs fast_CPU)"
        )
    else:
        gpu_sps = float("nan")

    return ref_sps, fast_sps, gpu_sps


def plot_results(
    q_values: List[int],
    ref_times: List[float],
    fast_cpu_times: List[float],
    gpu_times: List[float],
    pred_largest_t: float,
    ref_sps: float,
    fast_sps: float,
    gpu_sps: float,
) -> None:
    plt.figure(figsize=(8, 5))
    valid_ref_q = [q for q, t in zip(q_values, ref_times) if not math.isnan(t)]
    valid_ref_t = [t for t in ref_times if not math.isnan(t)]
    if valid_ref_q:
        plt.loglog(valid_ref_q, valid_ref_t, "o--", label="Part 1 Reference (sim.py)")
    plt.loglog(q_values, fast_cpu_times, "d-.", label="Fast Simulator (sim_fast.py CPU)")
    if any(not math.isnan(t) for t in gpu_times):
        valid_gpu_q = [q for q, t in zip(q_values, gpu_times) if not math.isnan(t)]
        valid_gpu_t = [t for t in gpu_times if not math.isnan(t)]
        plt.loglog(valid_gpu_q, valid_gpu_t, "s-", label="Torch GPU Statevector")
    plt.scatter([q_values[-1]], [pred_largest_t], marker="x", s=90, zorder=5, label=f"Predicted n={q_values[-1]}")
    plt.xlabel("Number of qubits n (log scale)")
    plt.ylabel("Wall-clock time [s] (log scale)")
    plt.title("Many-Qubits Scaling (1 shot, D=20, noiseless)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/many_qubits_scaling_gpu.png", dpi=150)

    plt.figure(figsize=(7.0, 4.5))
    labels = ["Part 1 Reference\n(sim.py)", "Fast Batched\n(sim_fast.py)"]
    vals = [ref_sps, fast_sps]
    if not math.isnan(gpu_sps):
        labels.append("Torch GPU\nBatched Shots")
        vals.append(gpu_sps)
    bars = plt.bar(labels, vals, width=0.45)
    for bar, v in zip(bars, vals):
        plt.text(bar.get_x() + bar.get_width() / 2, v * 1.03, f"{v:,.0f}/s", ha="center", va="bottom", fontsize=10)
    plt.ylabel("Throughput (shots / s)")
    plt.title("Many-Shots Throughput (n=12, D=20, 100k shots, noisy)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/many_shots_throughput_gpu.png", dpi=150)
    print("\nSaved many_qubits_scaling_gpu.png and many_shots_throughput_gpu.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark quantum circuit simulator with PyTorch/CPU.")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="cpu",
        help="Execution target: 'cpu' (default, skips importing torch), 'gpu' (Torch MPS/CUDA), or 'auto'.",
    )
    parser.add_argument(
        "--max-qubits",
        type=int,
        default=20,
        help="Maximum qubit count for scaling benchmark (default: 20).",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=100_000,
        help="Number of shots for many-shots benchmark (default: 100000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size passed to simulate_fast (default: 10).",
    )
    parser.add_argument(
        "--gpu-chunk-size",
        type=int,
        default=2048,
        help="Number of shots processed per GPU batch in simulate_shots_torch (default: 2048).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = TorchDeviceBackend(args.device)

    sys_info = get_system_info(backend)
    print("=== Hardware & Environment ===")
    for k, v in sys_info.items():
        print(f"  {k}: {v}")

    verify_equivalence()
    profile_hotspots()

    q_vals = [q for q in [4, 6, 8, 10, 12, 14, 16, 18, 20] if q <= args.max_qubits]
    q_vals, ref_t, fast_cpu_t, gpu_t, _, pred_t, _ = benchmark_many_qubits(
        q_vals, backend=backend, ref_max_q=min(14, args.max_qubits), depth=20
    )
    ref_sps, fast_sps, gpu_sps = benchmark_many_shots(
        backend=backend,
        num_shots=args.shots,
        depth=20,
        batch_size=args.batch_size,
        gpu_chunk_size=args.gpu_chunk_size,
    )
    plot_results(q_vals, ref_t, fast_cpu_t, gpu_t, pred_t, ref_sps, fast_sps, gpu_sps)


if __name__ == "__main__":
    main()
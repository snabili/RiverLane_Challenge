#!/usr/bin/env python3
"""Run Torch GPU and Qiskit Aer benchmarks reusing existing modules and save to JSON."""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if sys.platform == "darwin" and "KMP_DUPLICATE_LIB_OK" not in os.environ:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

import benchmark_part3 as bp3
import benchmark_part3_gpu as bpg
from sim_fast import simulate_fast


def _extract_gates(circ: Any) -> List[Any]:
    if hasattr(bp3, "_extract_gates"):
        return bp3._extract_gates(circ)
    for attr in ("steps", "layers", "moments", "slices", "gates", "ops", "operations", "instructions"):
        val = getattr(circ, attr, None)
        if val is not None:
            out: List[Any] = []
            stack = list(val) if isinstance(val, (list, tuple)) else [val]
            while stack:
                item = stack.pop(0)
                if isinstance(item, (list, tuple)):
                    stack = list(item) + stack
                else:
                    for sub_attr in ("ops", "gates", "operations"):
                        sub_val = getattr(item, sub_attr, None)
                        if sub_val is not None:
                            sub_list = list(sub_val) if isinstance(sub_val, (list, tuple)) else [sub_val]
                            stack = sub_list + stack
                            break
                    else:
                        out.append(item)
            if out:
                return out
    raise AttributeError(f"Cannot extract operations from {type(circ).__name__}.")


def _parse_gate_entry(gate: Any) -> Tuple[str, Tuple[int, ...], Optional[float], Optional[np.ndarray]]:
    if hasattr(bp3, "_parse_gate_entry"):
        try:
            return bp3._parse_gate_entry(gate)
        except Exception:
            pass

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

    raw_name = getattr(gate, "gate", getattr(gate, "name", getattr(gate, "kind", None)))
    if raw_name is None:
        raise ValueError(f"Unrecognized gate format: {gate!r}")
    name = str(raw_name)

    qubits: Optional[Tuple[int, ...]] = None
    for q_attr in ("qubits", "targets", "qubit"):
        q_val = getattr(gate, q_attr, None)
        if q_val is not None:
            if isinstance(q_val, (int, np.integer)):
                qubits = (int(q_val),)
            else:
                qubits = tuple(int(q) for q in q_val)
            break

    if qubits is None:
        if hasattr(gate, "control") and hasattr(gate, "target"):
            qubits = (int(getattr(gate, "control")), int(getattr(gate, "target")))
        elif hasattr(gate, "target"):
            qubits = (int(getattr(gate, "target")),)
        else:
            raise ValueError(f"Cannot determine qubits for gate: {gate!r}")

    angle: Optional[float] = None
    for a_attr in ("angle", "theta", "param", "phi"):
        a_val = getattr(gate, a_attr, None)
        if a_val is not None:
            angle = float(a_val)
            break

    raw_mat = getattr(gate, "matrix", None)
    mat = np.asarray(raw_mat) if raw_mat is not None else None
    return name, qubits, angle, mat
def _tvd(counts_a: Dict[str, int], counts_b: Dict[str, int]) -> float:
    if hasattr(bp3, "total_variation_distance"):
        return float(bp3.total_variation_distance(counts_a, counts_b))
    tot_a = sum(counts_a.values())
    tot_b = sum(counts_b.values())
    if tot_a == 0 or tot_b == 0:
        return 0.0
    keys = set(counts_a.keys()) | set(counts_b.keys())
    return 0.5 * sum(abs(counts_a.get(k, 0) / tot_a - counts_b.get(k, 0) / tot_b) for k in keys)


def _circ_to_qiskit(circ: Any, include_measure: bool = True):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    num_qubits = int(getattr(circ, "num_qubits"))
    qc = QuantumCircuit(num_qubits)

    for raw_g in _extract_gates(circ):
        name, qubits, angle, mat = _parse_gate_entry(raw_g)
        g = name.upper()
        if len(qubits) == 1:
            q = qubits[0]
            if mat is not None and np.asarray(mat).shape == (2, 2):
                qc.append(UnitaryGate(np.asarray(mat, dtype=np.complex128)), [q])
            elif g in ("I", "ID", "IDLE"):
                qc.id(q)
            elif g == "X":
                qc.x(q)
            elif g == "Y":
                qc.y(q)
            elif g == "Z":
                qc.z(q)
            elif g == "H":
                qc.h(q)
            elif g == "S":
                qc.s(q)
            elif g == "SDG":
                qc.sdg(q)
            elif g == "T":
                qc.t(q)
            elif g == "RX":
                qc.rx(0.0 if angle is None else float(angle), q)
            elif g == "RY":
                qc.ry(0.0 if angle is None else float(angle), q)
            elif g == "RZ":
                qc.rz(0.0 if angle is None else float(angle), q)
            else:
                raise ValueError(f"Unsupported 1-qubit gate {name!r}.")
        elif len(qubits) == 2 and g in ("CX", "CNOT"):
            qc.cx(qubits[0], qubits[1])
        else:
            raise ValueError(f"Unsupported gate {raw_g!r}.")

    if include_measure:
        qc.measure_all()
    return qc


def _build_aer_noise_model(p_gate: float, p_idle: float, p_readout: float):
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    noise_model = NoiseModel()
    one_q_gates = ["ry", "rx", "rz", "x", "y", "z", "h", "s", "sdg", "t", "unitary"]
    if p_gate > 0.0:
        noise_model.add_all_qubit_quantum_error(depolarizing_error(min(p_gate, 1.0), 1), one_q_gates)
        noise_model.add_all_qubit_quantum_error(depolarizing_error(min(p_gate, 1.0), 2), ["cx"])
    if p_idle > 0.0:
        noise_model.add_all_qubit_quantum_error(depolarizing_error(min(p_idle, 1.0), 1), ["id"])
    if p_readout > 0.0:
        p = min(max(p_readout, 0.0), 0.5)
        ro_err = ReadoutError([[1.0 - p, p], [p, 1.0 - p]])
        noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def run_gpu_and_qiskit(
    q_values: List[int],
    depth: int,
    shots: int,
    tvd_shots: int,
    gpu_chunk_size: int,
    batch_size: int,
    p_gate: float,
    p_idle: float,
    p_readout: float,
    out_json: str,
) -> Dict[str, Any]:
    from qiskit_aer import AerSimulator

    backend = bpg.TorchDeviceBackend("gpu")
    sys_info = bpg.get_system_info(backend)

    # 1. Torch GPU many-qubits statevector (1 shot)
    gpu_sv_times: List[float] = []
    if backend.is_gpu and q_values:
        w_circ = bp3.parse_circuit(bp3.generate_brickwork_circuit(num_qubits=q_values[0], depth=depth, seed=999))
        _ = bpg.simulate_statevector_torch(w_circ, backend)

    for n in q_values:
        circ_n = bp3.parse_circuit(bp3.generate_brickwork_circuit(num_qubits=n, depth=depth, seed=400 + n))
        if backend.is_gpu:
            t0 = time.perf_counter()
            _ = bpg.simulate_statevector_torch(circ_n, backend)
            dt_g = max(time.perf_counter() - t0, 1e-12)
        else:
            dt_g = float("nan")
        gpu_sv_times.append(dt_g)
        print(f"[GPU SV] n={n:2d}: {dt_g:.5f} s")

    # 2. Torch GPU many-shots noisy throughput (n=12 default circuit)
    circ_12 = bp3.parse_circuit(bp3.generate_brickwork_circuit(num_qubits=12, depth=depth, seed=505))
    if backend.is_gpu:
        _ = bpg.simulate_shots_torch(
            circ_12,
            shots=min(256, shots),
            p_gate=p_gate,
            p_idle=p_idle,
            p_readout=p_readout,
            seed=99,
            backend=backend,
            shot_chunk_size=min(256, gpu_chunk_size),
        )
        t0 = time.perf_counter()
        _ = bpg.simulate_shots_torch(
            circ_12,
            shots=shots,
            p_gate=p_gate,
            p_idle=p_idle,
            p_readout=p_readout,
            seed=1,
            backend=backend,
            shot_chunk_size=gpu_chunk_size,
        )
        dt_gpu_shots = max(time.perf_counter() - t0, 1e-12)
        gpu_sps = shots / dt_gpu_shots
    else:
        dt_gpu_shots = float("nan")
        gpu_sps = float("nan")

    # 3. Qiskit Aer noisy throughput + TVD vs simulate_fast
    qc_12 = _circ_to_qiskit(circ_12, include_measure=True)
    noise_model = _build_aer_noise_model(p_gate, p_idle, p_readout)
    sim_aer = AerSimulator(method="statevector", noise_model=noise_model)
    sim_aer.run(qc_12, shots=min(256, shots), seed_simulator=77).result()

    t0 = time.perf_counter()
    res_tp = sim_aer.run(qc_12, shots=shots, seed_simulator=505).result()
    _ = res_tp.get_counts()
    dt_aer_shots = max(time.perf_counter() - t0, 1e-12)
    aer_sps = shots / dt_aer_shots

    res_tvd = sim_aer.run(qc_12, shots=tvd_shots, seed_simulator=42).result()
    aer_counts = {k.replace(" ", ""): int(v) for k, v in res_tvd.get_counts().items()}
    fast_counts = simulate_fast(
        circ_12,
        shots=tvd_shots,
        p_gate=p_gate,
        p_idle=p_idle,
        p_readout=p_readout,
        seed=43,
        batch_size=batch_size,
    )
    tvd_val = _tvd(aer_counts, fast_counts)
    print(f"[Qiskit Aer] throughput={aer_sps:,.1f} shots/s ({dt_aer_shots:.3f} s) | TVD={tvd_val:.5f}")

    payload: Dict[str, Any] = {
        "system_info": sys_info,
        "config": {
            "q_values": q_values,
            "depth": depth,
            "shots": shots,
            "tvd_shots": tvd_shots,
            "gpu_chunk_size": gpu_chunk_size,
            "p_gate": p_gate,
            "p_idle": p_idle,
            "p_readout": p_readout,
        },
        "gpu_many_qubits": {
            "q_values": q_values,
            "gpu_sv_times_s": gpu_sv_times,
        },
        "gpu_many_shots": {
            "gpu_sps": gpu_sps,
            "gpu_shots_time_s": dt_gpu_shots,
        },
        "qiskit_aer": {
            "qiskit_aer_noisy_sps": aer_sps,
            "qiskit_aer_noisy_time_s": dt_aer_shots,
            "tvd_aer_vs_fast": tvd_val,
            "tvd_shots": tvd_shots,
        },
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved GPU + Qiskit results to {out_json}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU and Qiskit Aer benchmark runner reusing existing modules.")
    parser.add_argument("--qubits", type=str, default="4,6,8,10,12,14,16", help="Comma-separated qubit counts.")
    parser.add_argument("--depth", type=int, default=20, help="Circuit depth.")
    parser.add_argument("--shots", type=int, default=100_000, help="Shots for throughput benchmark.")
    parser.add_argument("--tvd-shots", type=int, default=20_000, help="Shots for TVD comparison.")
    parser.add_argument("--gpu-chunk-size", type=int, default=2048, help="Shot chunk size on Torch GPU.")
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size for simulate_fast in TVD.")
    parser.add_argument("--p-gate", type=float, default=1e-3, help="Gate depolarizing error probability.")
    parser.add_argument("--p-idle", type=float, default=1e-3, help="Idle depolarizing error probability.")
    parser.add_argument("--p-readout", type=float, default=1e-2, help="Readout bit-flip probability.")
    parser.add_argument("--out-json", type=str, default="json_files/results_gpu_qiskit.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q_values = [int(x.strip()) for x in args.qubits.split(",") if x.strip()]
    run_gpu_and_qiskit(
        q_values=q_values,
        depth=args.depth,
        shots=args.shots,
        tvd_shots=args.tvd_shots,
        gpu_chunk_size=args.gpu_chunk_size,
        batch_size=args.batch_size,
        p_gate=args.p_gate,
        p_idle=args.p_idle,
        p_readout=args.p_readout,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()

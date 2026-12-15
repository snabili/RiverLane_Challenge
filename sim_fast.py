#!/usr/bin/env python3
"""
Fast NumPy-vectorized and shot-batched quantum circuit simulator.
Preserves the Part 1 circuit format, CLI flags, and noise definitions.
"""

import argparse
import cmath
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from sim import (
    Circuit,
    Operation,
    ROTATION_GATES,
    SINGLE_QUBIT_GATES,
    TWO_QUBIT_GATES,
    get_single_qubit_matrix,
    parse_circuit,
)


def _apply_1q_on_tensor(
    psi: np.ndarray, num_qubits: int, target: int, mat: Tuple[Tuple[complex, complex], Tuple[complex, complex]]
) -> np.ndarray:
    """
    Applies a 2x2 matrix to `target` qubit on a state array whose trailing axis is
    basis state of length 2**num_qubits (leading axes may be batch dimensions).
    """
    leading = psi.shape[:-1]
    pre = 1 << target
    post = 1 << (num_qubits - 1 - target)
    view = psi.reshape(*leading, pre, 2, post)

    u00, u01 = mat[0]
    u10, u11 = mat[1]

    s0 = view[..., 0, :]
    s1 = view[..., 1, :]

    out0 = u00 * s0 + u01 * s1
    out1 = u10 * s0 + u11 * s1

    out = np.empty_like(view)
    out[..., 0, :] = out0
    out[..., 1, :] = out1
    return out.reshape(*leading, 1 << num_qubits)


def _apply_ry_fast(psi: np.ndarray, num_qubits: int, target: int, angle: float) -> np.ndarray:
    """Fast real-trig RY(angle) update without complex cmath calls per step."""
    c = math.cos(0.5 * angle)
    s = math.sin(0.5 * angle)
    return _apply_1q_on_tensor(psi, num_qubits, target, ((c + 0j, -s + 0j), (s + 0j, c + 0j)))


def _apply_cnot_on_tensor(psi: np.ndarray, num_qubits: int, control: int, target: int) -> np.ndarray:
    """Applies CNOT(control, target) across trailing state axis of length 2**num_qubits."""
    dim = 1 << num_qubits
    c_mask = 1 << (num_qubits - 1 - control)
    t_mask = 1 << (num_qubits - 1 - target)
    idx = np.arange(dim, dtype=np.intp)
    swap_idx = np.where((idx & c_mask) != 0, idx ^ t_mask, idx)
    return psi[..., swap_idx]


def _apply_cz_on_tensor(psi: np.ndarray, num_qubits: int, control: int, target: int) -> np.ndarray:
    """Applies CZ(control, target) across trailing state axis of length 2**num_qubits."""
    dim = 1 << num_qubits
    c_mask = 1 << (num_qubits - 1 - control)
    t_mask = 1 << (num_qubits - 1 - target)
    idx = np.arange(dim, dtype=np.intp)
    flip_mask = ((idx & c_mask) != 0) & ((idx & t_mask) != 0)
    out = psi.copy()
    out[..., flip_mask] *= -1.0
    return out


def _apply_swap_on_tensor(psi: np.ndarray, num_qubits: int, q1: int, q2: int) -> np.ndarray:
    """Applies SWAP(q1, q2) across trailing state axis of length 2**num_qubits."""
    dim = 1 << num_qubits
    b1 = 1 << (num_qubits - 1 - q1)
    b2 = 1 << (num_qubits - 1 - q2)
    idx = np.arange(dim, dtype=np.intp)
    diff = (((idx & b1) != 0) ^ ((idx & b2) != 0))
    swap_idx = np.where(diff, idx ^ (b1 | b2), idx)
    return psi[..., swap_idx]


def _apply_op_tensor(psi: np.ndarray, num_qubits: int, op: Operation) -> np.ndarray:
    if op.gate == "I":
        return psi
    if op.gate == "RY" and op.angle is not None:
        return _apply_ry_fast(psi, num_qubits, op.qubits[0], op.angle)
    if op.gate in SINGLE_QUBIT_GATES or op.gate in ROTATION_GATES:
        mat = get_single_qubit_matrix(op.gate, op.angle)
        return _apply_1q_on_tensor(psi, num_qubits, op.qubits[0], mat)
    if op.gate == "CNOT":
        return _apply_cnot_on_tensor(psi, num_qubits, op.qubits[0], op.qubits[1])
    if op.gate == "CZ":
        return _apply_cz_on_tensor(psi, num_qubits, op.qubits[0], op.qubits[1])
    if op.gate == "SWAP":
        return _apply_swap_on_tensor(psi, num_qubits, op.qubits[0], op.qubits[1])
    raise ValueError(f"Unsupported gate: {op.gate}")


def _pauli_1q_matrix(pauli_code: int) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
    """pauli_code: 0=I, 1=X, 2=Y, 3=Z."""
    if pauli_code == 0:
        return ((1 + 0j, 0j), (0j, 1 + 0j))
    if pauli_code == 1:
        return ((0j, 1 + 0j), (1 + 0j, 0j))
    if pauli_code == 2:
        return ((0j, -1j), (1j, 0j))
    if pauli_code == 3:
        return ((1 + 0j, 0j), (0j, -1 + 0j))
    raise ValueError(f"Invalid Pauli code: {pauli_code}")


def _apply_batched_1q_depolarizing(
    psi_batch: np.ndarray,
    num_qubits: int,
    qubit: int,
    p: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Applies single-qubit depolarizing noise with probability p across a batch of states
    `psi_batch` of shape (Batch, 2**n).
    """
    if p <= 0.0:
        return psi_batch
    batch_size = psi_batch.shape[0]
    r = rng.random(batch_size)
    err_mask = r < p
    if not np.any(err_mask):
        return psi_batch

    # Choose uniformly among X (1), Y (2), Z (3) conditioned on error occurring
    pauli_choice = np.floor(r[err_mask] / (p / 3.0)).astype(np.int64) % 3 + 1
    out = psi_batch.copy()
    sub = out[err_mask]

    for p_code in (1, 2, 3):
        sel = pauli_choice == p_code
        if np.any(sel):
            sub[sel] = _apply_1q_on_tensor(sub[sel], num_qubits, qubit, _pauli_1q_matrix(p_code))

    out[err_mask] = sub
    return out


def _apply_batched_2q_depolarizing(
    psi_batch: np.ndarray,
    num_qubits: int,
    q1: int,
    q2: int,
    p: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Applies two-qubit depolarizing noise with probability p across `psi_batch` of shape (Batch, 2**n),
    matching the 15 non-identity Pauli pairs (1..15) in `sim.py`.
    """
    if p <= 0.0:
        return psi_batch
    batch_size = psi_batch.shape[0]
    r = rng.random(batch_size)
    err_mask = r < p
    if not np.any(err_mask):
        return psi_batch

    idx15 = np.floor(r[err_mask] / (p / 15.0)).astype(np.int64) % 15 + 1
    p1_arr = idx15 // 4
    p2_arr = idx15 % 4

    out = psi_batch.copy()
    sub = out[err_mask]

    for p1 in (0, 1, 2, 3):
        m1 = p1_arr == p1
        if not np.any(m1):
            continue
        if p1 != 0:
            sub[m1] = _apply_1q_on_tensor(sub[m1], num_qubits, q1, _pauli_1q_matrix(p1))
        sub_p2 = p2_arr[m1]
        tmp = sub[m1]
        for p2 in (1, 2, 3):
            m2 = sub_p2 == p2
            if np.any(m2):
                tmp[m2] = _apply_1q_on_tensor(tmp[m2], num_qubits, q2, _pauli_1q_matrix(p2))
        sub[m1] = tmp

    out[err_mask] = sub
    return out


def simulate_statevector_fast(circuit: Circuit) -> np.ndarray:
    """Noiseless statevector evolution for a single state of shape (2**n,)."""
    dim = 1 << circuit.num_qubits
    psi = np.zeros(dim, dtype=np.complex128)
    psi[0] = 1.0 + 0.0j
    for step in circuit.steps:
        for op in step:
            psi = _apply_op_tensor(psi, circuit.num_qubits, op)
    return psi


def _default_batch_size(num_qubits: int, shots: int) -> int:
    if shots <= 0:
        return 1
    # Keep working batch memory around ~64 MB max for complex128 statevectors
    bytes_per_state = 16 * (1 << num_qubits)
    target_bytes = 64 * 1024 * 1024
    bs = max(1, min(shots, target_bytes // max(bytes_per_state, 16)))
    return min(bs, 512)


def simulate_fast(
    circuit: Circuit,
    shots: int,
    p_gate: float = 0.0,
    p_idle: float = 0.0,
    p_readout: float = 0.0,
    seed: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Dict[str, int]:
    """
    Fast vectorized and shot-batched simulation returning sorted {bitstring: count}.
    """
    for name, val in (("p_gate", p_gate), ("p_idle", p_idle), ("p_readout", p_readout)):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}.")
    if shots < 0:
        raise ValueError("shots must be non-negative.")
    if shots == 0:
        return {}

    rng = np.random.Generator(np.random.PCG64(seed))
    n = circuit.num_qubits
    dim = 1 << n
    all_qubits = set(range(n))

    # Fast noiseless path: compute single statevector once and sample `shots` outcomes
    if p_gate == 0.0 and p_idle == 0.0: # same as simulate_statevector_fast function above
        psi = simulate_statevector_fast(circuit)
        probs = (psi.real * psi.real + psi.imag * psi.imag)
        probs = probs / np.sum(probs)
        outcomes = rng.choice(dim, size=shots, p=probs) # draws shots integers from 0 to 2**n with probabilities=prob
    else:
        bs = batch_size if batch_size is not None else _default_batch_size(n, shots)
        outcomes_list: List[np.ndarray] = []

        remaining = shots
        while remaining > 0:
            cur_b = min(bs, remaining)
            psi_b = np.zeros((cur_b, dim), dtype=np.complex128)
            psi_b[:, 0] = 1.0 + 0.0j

            for step in circuit.steps:
                acted: set[int] = set()
                for op in step:
                    psi_b = _apply_op_tensor(psi_b, n, op)
                    if len(op.qubits) == 1:
                        psi_b = _apply_batched_1q_depolarizing(psi_b, n, op.qubits[0], p_gate, rng)
                    elif len(op.qubits) == 2:
                        psi_b = _apply_batched_2q_depolarizing(
                            psi_b, n, op.qubits[0], op.qubits[1], p_gate, rng
                        )
                    else:
                        raise ValueError(f"Unsupported qubits: {op.qubits}")
                    acted.update(op.qubits)

                for idle_q in all_qubits - acted:
                    psi_b = _apply_batched_1q_depolarizing(psi_b, n, idle_q, p_idle, rng)

            # Vectorized per-shot sampling from |psi_b|^2
            probs_b = psi_b.real * psi_b.real + psi_b.imag * psi_b.imag
            probs_b = probs_b / np.sum(probs_b, axis=1, keepdims=True)
            cdf_b = np.cumsum(probs_b, axis=1)
            cdf_b[:, -1] = 1.0
            u = rng.random((cur_b, 1))
            batch_outcomes = np.argmax(u <= cdf_b, axis=1)
            outcomes_list.append(batch_outcomes)
            remaining -= cur_b

        outcomes = np.concatenate(outcomes_list)

    # Apply symmetric readout bit-flips across all shots
    if p_readout > 0.0 and n > 0:
        flips = rng.random((shots, n)) < p_readout
        bit_weights = (1 << np.arange(n - 1, -1, -1, dtype=np.int64))
        flip_xor = flips.astype(np.int64) @ bit_weights
        outcomes = outcomes ^ flip_xor

    unique_idx, unique_counts = np.unique(outcomes, return_counts=True)
    result: Dict[str, int] = {
        format(int(idx), f"0{n}b"): int(cnt) for idx, cnt in zip(unique_idx, unique_counts)
    }
    return dict(sorted(result.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast quantum circuit simulator.")
    parser.add_argument("circuit_file", help="Path to circuit definition file.")
    parser.add_argument("--shots", type=int, default=1000, help="Number of measurement shots.")
    parser.add_argument("--p-gate", type=float, default=0.0, help="Gate depolarizing error probability.")
    parser.add_argument("--p-idle", type=float, default=0.0, help="Idle depolarizing error probability.")
    parser.add_argument("--p-readout", type=float, default=0.0, help="Readout bit-flip probability.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--batch-size", type=int, default=None, help="Shot batch size.")
    args = parser.parse_args()

    with open(args.circuit_file, "r", encoding="utf-8") as f:
        circuit = parse_circuit(f.read())

    counts = simulate_fast(
        circuit=circuit,
        shots=args.shots,
        p_gate=args.p_gate,
        p_idle=args.p_idle,
        p_readout=args.p_readout,
        seed=args.seed,
        batch_size=args.batch_size,
    )
    for bitstring, count in counts.items():
        print(f"{bitstring}: {count}")


if __name__ == "__main__":
    main()

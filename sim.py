#!/usr/bin/env python3
"""
QC Simulation by reading circuit file and returning measurement counts 
Circuit Noises: Gate, Idle, and Readout
Puropose: Simplicity and Correctness!
"""

import argparse
import cmath
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# implements class decorators to generate operation and circuit
@dataclass(frozen=True)
class Operation:
    gate: str
    qubits: Tuple[int, ...]
    angle: Optional[float] = None


@dataclass
class Circuit:
    num_qubits: int
    steps: List[List[Operation]]


# Gates definition
SINGLE_QUBIT_GATES = {"I", "X", "Y", "Z", "H", "S", "SDG", "T", "TDG"}
ROTATION_GATES = {"RX", "RY", "RZ"}
TWO_QUBIT_GATES = {"CNOT", "CX", "CZ", "SWAP"}


def parse_circuit(text: str) -> Circuit:
    """
    read circuit txt-file and returns time-stepped operations
    """
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not lines:
        raise ValueError("Circuit is empty.")

    header = lines[0].split()
    if len(header) != 2 or header[0].upper() != "QUBITS":
        raise ValueError(f"First non-comment line must be 'QUBITS <n>', got: {lines[0]}")

    num_qubits = int(header[1])
    if num_qubits <= 0:
        raise ValueError("Number of qubits must be positive.")

    # initialize steps
    steps: List[List[Operation]] = []
    current_step: List[Operation] = []
    active_qubits: set[int] = set()

    for line_num, line in enumerate(lines[1:], start=2):
        # Allow inline comments if present
        line = line.split("#", 1)[0].strip()
        if not line:
            continue

        tokens = line.split()
        op_name = tokens[0].upper()

        if op_name == "TICK":
            if len(tokens) != 1:
                raise ValueError(f"Line {line_num}: TICK takes no arguments.")
            steps.append(current_step)
            current_step = []
            active_qubits = set()
            continue

        if op_name in SINGLE_QUBIT_GATES:
            if len(tokens) != 2:
                raise ValueError(f"Line {line_num}: {op_name} requires 1 qubit index.")
            q = int(tokens[1])
            _validate_qubits(num_qubits, (q,), active_qubits, line_num)
            active_qubits.add(q)
            current_step.append(Operation(gate=op_name, qubits=(q,)))

        elif op_name in ROTATION_GATES:
            if len(tokens) != 3:
                raise ValueError(
                    f"Line {line_num}: {op_name} requires an angle and 1 qubit index."
                )
            angle = float(tokens[1])
            q = int(tokens[2])
            _validate_qubits(num_qubits, (q,), active_qubits, line_num)
            active_qubits.add(q)
            current_step.append(Operation(gate=op_name, qubits=(q,), angle=angle))

        elif op_name in TWO_QUBIT_GATES:
            if len(tokens) != 3:
                raise ValueError(
                    f"Line {line_num}: {op_name} requires control and target qubit indices."
                )
            q1, q2 = int(tokens[1]), int(tokens[2])
            if q1 == q2:
                raise ValueError(f"Line {line_num}: Two-qubit gate qubits must be distinct.")
            _validate_qubits(num_qubits, (q1, q2), active_qubits, line_num)
            active_qubits.update((q1, q2))
            norm_name = "CNOT" if op_name == "CX" else op_name
            current_step.append(Operation(gate=norm_name, qubits=(q1, q2)))

        else:
            raise ValueError(f"Line {line_num}: Unknown gate '{op_name}'.")

    steps.append(current_step) # all operations saved and returned as Circuit class
    return Circuit(num_qubits=num_qubits, steps=steps)


# Helper function to validate qubit existence and availability during the step
def _validate_qubits(num_qubits: int, qubits: Tuple[int, ...], active_qubits: set[int], line_num: int) -> None:
    for q in qubits:
        if not (0 <= q < num_qubits):
            raise ValueError(
                f"Line {line_num}: Qubit index {q} out of range [0, {num_qubits - 1}]."
            )
        if q in active_qubits:
            raise ValueError(
                f"Line {line_num}: Qubit {q} acted on more than once in the same time step."
            )


def get_single_qubit_matrix(gate: str, angle: Optional[float] = None) -> Tuple[Tuple[complex, complex], Tuple[complex, complex]]:
    """
    Returns the 2x2 unitary matrix for a single-qubit gate
    """
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if gate == "I":
        return ((1 + 0j, 0j), (0j, 1 + 0j))
    if gate == "X":
        return ((0j, 1 + 0j), (1 + 0j, 0j))
    if gate == "Y":
        return ((0j, -1j), (1j, 0j))
    if gate == "Z":
        return ((1 + 0j, 0j), (0j, -1 + 0j))
    if gate == "H":
        return ((inv_sqrt2, inv_sqrt2), (inv_sqrt2, -inv_sqrt2))
    if gate == "S":
        return ((1 + 0j, 0j), (0j, 1j))
    if gate == "SDG":
        return ((1 + 0j, 0j), (0j, -1j))
    if gate == "T":
        return ((1 + 0j, 0j), (0j, cmath.exp(1j * math.pi / 4.0)))
    if gate == "TDG":
        return ((1 + 0j, 0j), (0j, cmath.exp(-1j * math.pi / 4.0)))
    if gate == "RX":
        assert angle is not None
        c = math.cos(angle / 2.0)
        s = -1j * math.sin(angle / 2.0)
        return ((c, s), (s, c))
    if gate == "RY":
        assert angle is not None
        c = math.cos(angle / 2.0)
        s = math.sin(angle / 2.0)
        return ((c, -s), (s, c))
    if gate == "RZ":
        assert angle is not None
        return ((cmath.exp(-0.5j * angle), 0j), (0j, cmath.exp(0.5j * angle)))
    raise ValueError(f"Unsupported single-qubit gate: {gate}")


class StatevectorSimulator:
    """
    Python refernce statevector engine
    Big-endian qubit ordering: |q0q1..qn>
    Supports: 
        unitary gate application, Monte Carlo single and double-qubit depolarizing noise, norm calculation, and cumulative-probability readout sampling
    """

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.dim = 1 << num_qubits # size of the Hilber space
        self.state: List[complex] = [0j] * self.dim
        self.state[0] = 1.0 + 0j

    def apply_1q_matrix(self, target: int, mat: Tuple[Tuple[complex, complex], Tuple[complex, complex]]) -> None:
        '''
        applies a 2×2 single-qubit unitary matrix to a single target qubit inside statevector 
        (self.state) of size dim = 2 ** num_qubits
        '''
        bit = 1 << (self.num_qubits - 1 - target)
        u00, u01 = mat[0]
        u10, u11 = mat[1]
        for i in range(0, self.dim, 2 * bit):
            for j in range(i, i + bit):
                a0 = self.state[j]
                a1 = self.state[j + bit]
                self.state[j] = u00 * a0 + u01 * a1
                self.state[j + bit] = u10 * a0 + u11 * a1

    def apply_cnot(self, control: int, target: int) -> None:
        c_bit = 1 << (self.num_qubits - 1 - control)
        t_bit = 1 << (self.num_qubits - 1 - target)
        for idx in range(self.dim):
            if (idx & c_bit) and not (idx & t_bit):
                partner = idx | t_bit
                self.state[idx], self.state[partner] = self.state[partner], self.state[idx]

    def apply_cz(self, control: int, target: int) -> None:
        c_bit = 1 << (self.num_qubits - 1 - control)
        t_bit = 1 << (self.num_qubits - 1 - target)
        for idx in range(self.dim):
            if (idx & c_bit) and (idx & t_bit):
                self.state[idx] = -self.state[idx]

    def apply_swap(self, q1: int, q2: int) -> None:
        b1 = 1 << (self.num_qubits - 1 - q1)
        b2 = 1 << (self.num_qubits - 1 - q2)
        for idx in range(self.dim):
            bit1_set = bool(idx & b1)
            bit2_set = bool(idx & b2)
            if bit1_set and not bit2_set:
                partner = (idx ^ b1) | b2
                self.state[idx], self.state[partner] = self.state[partner], self.state[idx]

    def apply_operation(self, op: Operation) -> None:
        if op.gate in SINGLE_QUBIT_GATES or op.gate in ROTATION_GATES:
            mat = get_single_qubit_matrix(op.gate, op.angle)
            self.apply_1q_matrix(op.qubits[0], mat)
        elif op.gate == "CNOT":
            self.apply_cnot(op.qubits[0], op.qubits[1])
        elif op.gate == "CZ":
            self.apply_cz(op.qubits[0], op.qubits[1])
        elif op.gate == "SWAP":
            self.apply_swap(op.qubits[0], op.qubits[1])
        else:
            raise ValueError(f"Unknown operation: {op.gate}")

    def apply_1q_depolarizing(self, qubit: int, p: float, rng: random.Random) -> None:
        '''
        Monte Carlo sim with Pauli depolarizing channel: 
            E(ro) = (1 - p)ro + p/3 x (X ro X + Y ro Y + Z ro Z)
        '''
        if p <= 0.0:
            return
        r = rng.random() # applies MonteCarlo method
        if r < p:
            pauli = ("X", "Y", "Z")[int(r / (p / 3.0)) % 3]
            self.apply_1q_matrix(qubit, get_single_qubit_matrix(pauli))

    def apply_2q_depolarizing(self, q1: int, q2: int, p: float, rng: random.Random) -> None:
        if p <= 0.0:
            return
        r = rng.random()
        if r < p:
            # 15 non-identity two-qubit Pauli pairs
            idx = int(r / (p / 15.0)) % 15 + 1
            paulis = ("I", "X", "Y", "Z")
            p1, p2 = paulis[idx // 4], paulis[idx % 4]
            if p1 != "I":
                self.apply_1q_matrix(q1, get_single_qubit_matrix(p1))
            if p2 != "I":
                self.apply_1q_matrix(q2, get_single_qubit_matrix(p2))

    def norm_squared(self) -> float:
        return sum((amp.real * amp.real + amp.imag * amp.imag) for amp in self.state)

    def sample_measurement(self, p_readout: float, rng: random.Random) -> str:
        '''
        Cumulative probability sampling; readout measurement
        '''
        r = rng.random()
        cumulative = 0.0
        outcome_idx = self.dim - 1
        for idx, amp in enumerate(self.state):
            cumulative += amp.real * amp.real + amp.imag * amp.imag
            if r <= cumulative:
                outcome_idx = idx
                break

        bits = list(format(outcome_idx, f"0{self.num_qubits}b"))
        if p_readout > 0.0:
            for i in range(self.num_qubits):
                if rng.random() < p_readout:
                    bits[i] = "1" if bits[i] == "0" else "0"
        return "".join(bits)


def run_shot(
    circuit: Circuit,
    p_gate: float,
    p_idle: float,
    p_readout: float,
    rng: random.Random,
) -> Tuple[str, StatevectorSimulator]:
    """
    Executes a single noisy trajectory;
        returns (bitstring, final_simulator)
    """
    sim = StatevectorSimulator(circuit.num_qubits)
    all_qubits = set(range(circuit.num_qubits))

    for step in circuit.steps:
        acted_qubits: set[int] = set()
        for op in step:
            sim.apply_operation(op)
            if len(op.qubits) == 1:
                sim.apply_1q_depolarizing(op.qubits[0], p_gate, rng)
            elif len(op.qubits) == 2:
                sim.apply_2q_depolarizing(op.qubits[0], op.qubits[1], p_gate, rng)
            else:
                raise ValueError(f"Unsupported qubits: {op.qubits}")
            acted_qubits.update(op.qubits)

        # Idle noise applies to every qubit not acted on in this time step
        for idle_q in all_qubits - acted_qubits:
            sim.apply_1q_depolarizing(idle_q, p_idle, rng)

    bitstring = sim.sample_measurement(p_readout, rng)
    return bitstring, sim


def simulate(
    circuit: Circuit,
    shots: int,
    p_gate: float = 0.0,
    p_idle: float = 0.0,
    p_readout: float = 0.0,
    seed: Optional[int] = None,
) -> Dict[str, int]:
    """
    Runs the circuit for `shots` trajectories;
        returns sorted measurement counts
    """
    for name, val in (("p_gate", p_gate), ("p_idle", p_idle), ("p_readout", p_readout)):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {val}.")
    if shots < 0:
        raise ValueError("shots must be non-negative.")

    rng = random.Random(seed)
    counts: Dict[str, int] = {}

    # Fast path when noise is completely disabled: compute statevector once
    if p_gate == 0.0 and p_idle == 0.0:
        _, sim = run_shot(circuit, 0.0, 0.0, 0.0, rng)
        for _ in range(shots):
            outcome = sim.sample_measurement(p_readout, rng)
            counts[outcome] = counts.get(outcome, 0) + 1
    else:
        for _ in range(shots):
            outcome, _ = run_shot(circuit, p_gate, p_idle, p_readout, rng)
            counts[outcome] = counts.get(outcome, 0) + 1

    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Noisy quantum circuit simulator.")
    parser.add_argument("circuit_file", help="Path to circuit definition file.")
    parser.add_argument("--shots", type=int, default=1000, help="Number of measurement shots.")
    parser.add_argument("--p-gate", type=float, default=0.0, help="Gate depolarizing error probability.")
    parser.add_argument("--p-idle", type=float, default=0.0, help="Idle depolarizing error probability.")
    parser.add_argument("--p-readout", type=float, default=0.0, help="Readout bit-flip probability.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    args = parser.parse_args()

    with open(args.circuit_file, "r", encoding="utf-8") as f:
        circuit = parse_circuit(f.read())

    counts = simulate(
        circuit=circuit,
        shots=args.shots,
        p_gate=args.p_gate,
        p_idle=args.p_idle,
        p_readout=args.p_readout,
        seed=args.seed,
    )
    for bitstring, count in counts.items():
        print(f"{bitstring}: {count}")


if __name__ == "__main__":
    main()

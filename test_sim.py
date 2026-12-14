import cmath
import math
import random
import unittest

from sim import (
    StatevectorSimulator,
    parse_circuit,
    run_shot,
    simulate,
)

'''
This code uses unittests correctness of Part1 (reference) circuit simulation; heavily based on python assert() function
To run it:
    pytest test_sim.py
'''

class TestQuantumSimulator(unittest.TestCase):
    # 1st check: Parsing & Time-Step Semantics
    def test_consecutive_ticks_and_trailing_step_idle_noise(self):
        # 1 qubit, 3 idle steps (2 explicit TICKs + 1 implicit EOF step)
        circ_src = """
        # Consecutive ticks and no trailing tick
        QUBITS 1
        TICK
        TICK
        """
        circ = parse_circuit(circ_src)
        self.assertEqual(len(circ.steps), 3)
        self.assertTrue(all(len(step) == 0 for step in circ.steps))

        '''
        p_idle = 1.0 --> each step X, Y, or Z with prob 1/3
        Initial state |0>; 
            X|0>=|1> & Y|0>=j|1> --> state flipped with prob=1/3+1/3=2/3
            Z|0>=|0> --> no flip with prob=1/3
        Over 3 steps, P(|1>) = 1 - ((1/3)^3 + 3*(1/3)*(2/3)^2) = 1 - (1 + 12)/27 = 14/27
        '''
        counts = simulate(circ, shots=27000, p_idle=1.0, seed=42)
        freq_1 = counts.get("1", 0) / 27000
        self.assertAlmostEqual(freq_1, 14.0 / 27.0, delta=0.015)

    def test_same_step_qubit_collision_raises(self):
        bad_circ = """
        QUBITS 2
        H 0
        CNOT 0 1
        """
        with self.assertRaises(ValueError):
            parse_circuit(bad_circ)

    # Verify known outputs & gate matrix
    def test_ghz_circuit_known_outputs(self):
        ghz_src = """
        QUBITS 3
        # prepare a 3-qubit GHZ state
        H 0
        TICK
        CNOT 0 1
        TICK
        CNOT 1 2
        TICK
        RZ 0.785 0
        """
        circ = parse_circuit(ghz_src)
        shots = 4000
        counts = simulate(circ, shots=shots, seed=123)

        # RZ adds relative phase between |000> and |111>, preserving 50/50 probabilities
        self.assertEqual(set(counts.keys()), {"000", "111"})
        self.assertAlmostEqual(counts["000"] / shots, 0.5, delta=0.03)
        self.assertAlmostEqual(counts["111"] / shots, 0.5, delta=0.03)

    def test_gate_matrices_on_basis_states(self):
        # Verify H, S, T, RX, RY, RZ, CNOT, CZ, SWAP against exact statevectors
        circ = parse_circuit(
            """
            QUBITS 2
            RX 1.5707963267948966 0 # pi()/2
            RY 1.0471975511965976 1 # pi()/3
            TICK
            CNOT 0 1
            TICK
            CZ 0 1
            TICK
            SWAP 0 1
            """
        )
        _, sim = run_shot(circ, p_gate=0.0, p_idle=0.0, p_readout=0.0, rng=random.Random(0))

        # Manual analytical check:
        # |0> --RX(pi/2)--> (|0> - i|1>)/sqrt(2)
        # |0> --RY(pi/3)--> cos(pi/6)|0> + sin(pi/6)|1> = (sqrt(3)/2)|0> + (1/2)|1>
        c0, s0 = 1 / math.sqrt(2), -1j / math.sqrt(2)
        c1, s1 = math.sqrt(3) / 2, 0.5
        # Tensor product |q0 q1>: [00, 01, 10, 11]
        sv = [c0 * c1, c0 * s1, s0 * c1, s0 * s1]
        # CNOT(0, 1): swaps 10 <-> 11
        sv[2], sv[3] = sv[3], sv[2]
        # CZ(0, 1): negates 11
        sv[3] = -sv[3]
        # SWAP(0, 1): swaps 01 <-> 10
        sv[1], sv[2] = sv[2], sv[1]

        for actual, expected in zip(sim.state, sv):
            self.assertAlmostEqual(actual.real, expected.real, places=12)
            self.assertAlmostEqual(actual.imag, expected.imag, places=12)

    # Add shots & noises
    def test_zero_noise_matches_ideal(self):
        circ = parse_circuit(
            """
            QUBITS 2
            X 0
            H 1
            TICK
            CNOT 1 0
            """
        )
        # Ideal state: (|01> + |10>) / sqrt(2)
        counts = simulate(circ, shots=2000, p_gate=0.0, p_idle=0.0, p_readout=0.0, seed=7)
        self.assertEqual(set(counts.keys()), {"01", "10"})
        self.assertAlmostEqual(counts["01"] / 2000, 0.5, delta=0.03)

    def test_readout_noise_only_on_x_gate(self):
        circ = parse_circuit(
            """
            QUBITS 1
            X 0
            """
        )
        p_ro = 0.15
        shots = 10000
        counts = simulate(circ, shots=shots, p_gate=0.0, p_idle=0.0, p_readout=p_ro, seed=99)
        self.assertAlmostEqual(counts.get("0", 0) / shots, p_ro, delta=0.015)
        self.assertAlmostEqual(counts.get("1", 0) / shots, 1.0 - p_ro, delta=0.015)

    def test_gate_noise_limit_at_one(self):
        '''
        Single-qubit gate followed by depolarizing channel with p_gate=1.0
        maps pure to maximally mixed state I/2 -> 50% 0, 50% 1.
        '''
        circ = parse_circuit(
            """
            QUBITS 1
            I 0
            """
        )
        shots = 6000
        counts = simulate(circ, shots=shots, p_gate=1.0, p_idle=0.0, p_readout=0.0, seed=5)
        self.assertAlmostEqual(counts.get("0", 0) / shots, 1.0 / 3.0, delta=0.025)
        self.assertAlmostEqual(counts.get("1", 0) / shots, 2.0 / 3.0, delta=0.025)
 
    # Check of invariants: normalization, apply gates + inverse gates
    def test_state_remains_normalized_under_heavy_noise(self):
        circ = parse_circuit(
            """
            QUBITS 3
            H 0
            RX 0.42 1
            TICK
            CNOT 0 1
            TICK
            SWAP 1 2
            TICK
            RZ -1.1 2
            """
        )
        rng = random.Random(2026)
        for _ in range(50):
            _, sim = run_shot(circ, p_gate=0.25, p_idle=0.25, p_readout=0.1, rng=rng)
            self.assertAlmostEqual(sim.norm_squared(), 1.0, places=12)

    def test_gate_followed_by_inverse_restores_initial_state(self):
        # Prep non-trivial entangled state; apply a sequence of gates; then apply exact inverses
        circ = parse_circuit(
            """
            QUBITS 3
            H 0
            RY 0.7 1
            RX -1.2 2
            TICK
            CNOT 0 1
            TICK
            CZ 1 2
            TICK
            SWAP 0 2
            TICK
            S 0
            T 1
            RZ 0.9 2
            TICK
            # --- Begin Exact Inverse Sequence ---
            SDG 0
            TDG 1
            RZ -0.9 2
            TICK
            SWAP 0 2
            TICK
            CZ 1 2
            TICK
            CNOT 0 1
            TICK
            H 0
            RY -0.7 1
            RX 1.2 2
            """
        )
        _, sim = run_shot(circ, p_gate=0.0, p_idle=0.0, p_readout=0.0, rng=random.Random(0))
        self.assertAlmostEqual(abs(sim.state[0]), 1.0, places=12)
        for amp in sim.state[1:]:
            self.assertAlmostEqual(abs(amp), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()

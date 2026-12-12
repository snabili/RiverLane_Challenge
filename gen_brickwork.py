#!/usr/bin/env python3
"""
Generator for brickwork benchmark circuits on n qubits with depth D.
To run for nqubits=5 and depths=5 and write the result to circuit_gen.txt file do:
    python gen_brickwork.py -n 5 -d 5 -o circuit_gen.txt
"""

import argparse
import random
from pathlib import Path
from typing import Optional


def generate_brickwork_circuit(
    num_qubits: int, depth: int, seed: Optional[int] = None
) -> str:
    if num_qubits < 2:
        raise ValueError("num_qubits must be >= 2 for brickwork CNOT layers.")
    if depth < 0:
        raise ValueError("depth must be >= 0.")

    rng = random.Random(seed)
    lines = [f"QUBITS {num_qubits}", f"# Brickwork circuit: n={num_qubits}, D={depth}"]

    for layer in range(1, depth + 1):
        lines.append(f"# Layer {layer} ({'odd' if layer % 2 == 1 else 'even'})")
        for q in range(num_qubits):
            theta = rng.uniform(0.0, 2.0 * 3.141592653589793)
            lines.append(f"RY {theta:.12f} {q}")
        lines.append("TICK")

        start = 0 if (layer % 2 == 1) else 1
        for q in range(start, num_qubits - 1, 2):
            lines.append(f"CNOT {q} {q + 1}")
        lines.append("TICK")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a brickwork circuit file.")
    parser.add_argument("--qubits", "-n", type=int, required=True, help="Number of qubits.")
    parser.add_argument("--depth", "-d", type=int, required=True, help="Number of brickwork layers.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for angles.")
    parser.add_argument("--out", "-o", type=Path, default=None, help="Output file path (stdout if omitted).")
    args = parser.parse_args()

    text = generate_brickwork_circuit(args.qubits, args.depth, seed=args.seed)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

# RiverLane Technical Chanllenge:
This repository is made to upload and document the RiverLane Technical Chanllenge. It is divided in three parts: building a simulator, validating it with a noise, and optimization. The code is written in python.

## Part1:
The code `sim.py` is the main part of this section. The Monte Carlo simulator is a python statevector, that reads a txt circuit file, and executes the operation accordingly. The simulation 

Python statevector Monte Carlo simulator that parses time-stepped circuit files starting with $\mathrm{n}$ qubits, and executes operations `(I, X, Y, Z, H, S, SDG, T, TDG, RX, RY, RZ, CNOT/CX, CZ, SWAP)` grouped into time steps using `TICK` lines.

It simulates gate depolarizing noise, single-qubit depolarizing idle noise on untouched qubits at the end of each step with `--p-idle`, and independent measurement noise via `--p-readout`, returning sorted big-endian $\vert{}q_0q_1\dots q_n\rangle$ for $\mathrm{n}$ qubits measurement and counts over `--shots` trajectories with optional `--seed` for reproducibility. It is written for fast executation  when gate and idle noise are both zero.

To execute and run:
```
chmod +x sim.py
./sim.py circuit.txt --shots 1000 --p-gate 0.001 --p-idle 0.001 --p-readout 0.01 --seed 1
```
To run automated software test for `sim.py` run the code `test_sim.py` with `pytest`:
```
pytest test_sim.py
```

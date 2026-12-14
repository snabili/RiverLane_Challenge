# RiverLane Technical Chanllenge:
This repository is made to upload and document the RiverLane Technical Chanllenge. It is divided in three parts: building a simulator, validating it with a noise, and optimization. The code is written in python

## Clone & Setting Environment:
To clone this repository to your area:
```
git clone https://github.com/snabili/RiverLane_Challenge.git
```

To setup the proper environment for the first time, create a conda environment using the `rl_env.yml` yaml file, and to buid the environment in one run:

```
conda env create -f rl_env.yml
```

For the later use:

```
conda activate env
```

## Code Structure:
```
├── benchmark_part3.py
├── brickwork_12_20.txt
├── circuit_gen.txt
├── circuit.txt
├── gen_brickwork.py
├── idle_noise_validation.png
├── many_qubits_scaling.png
├── many_shots_throughput.png
├── README.md
├── rl_env.yml
├── sim_fast.py
├── sim.py
├── test_sim.py
└── validate_idle_noise.py
```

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

## Part2: 
The code `validate_idle_noise.py` validates `p_idle`(idle depolarizing noise) and `p_readout` (readout error) in sim.py by simulating X state preparation in a sequence of `m` depths with `shots=10,000` while keeping p_gate = 0.0. At each depth, it computes the empirical fraction `p_hat` of `1` outcomes and binomial standard error `sigma_p`, and compares it against the analytical survival model `0.5 + 0.5 * (1 - 2 * p_readout) * (1 - (4 / 3) * p_idle) ** m` using weighted nonlinear least squares (`scipy.optimize.curve_fit`) for both a joint two-parameter fit and a one-parameter fit with `p_readout` held fixed.

To run the code:
```
python validate_idle_noise.py
```

It produces the plot of the simulated data along with the fit using `scipy` as:

<img src="idle_noise_validation.png" alt="Idle noise validation plot" width="600" />

## Part3:
The steps to accomplish part3:
- Brickwork circuit generator to match requested specs. Run the following to produce circuit using 4 qubits and 2 layers, the output is written in `circuit_gen.txt` file for later use.

 ```
 gen_brickwork.py -n 4 -d 2 -o circuit_gen.txt
 ```

- Iterative fast simulator keeping part1 noise semantics and CLI interface by adding NumPy-vectorization and phase mask while keeping Part1's noise model in batches. Circuits apply single or two-qubits gate depolarizing noise across acted qubits and single-qubit depolarizing noise across idle qubits.

Run it from CLI using:
```
python sim_fast.py circuit.txt --shots 10000 --p-gate 0.001 --p-idle 0.0005 --p-readout 0.01 --batch-size 256 --seed 42
```
- Validating `sim.py` versus `fast_sim.py` using `benchmark_part3.py` by benchmarking the scale across qubit counts and shot counts. It logs hardware and runtime environment details via `get_system_info`, tracks peak memory (`MB`), and checks statistical agreement across noiseless and noisy runs. It profiles function-level execution time, benchmarks noiseless statevector runtime with exponential runtime prediction and estimated memory bandwidth across qubit counts, and measures noisy shot throughput (shots/s) at scale. To run it do:

```
python benchmark_part3.py
```

The code produces two plots that shows the comparison for number of qubits and shots scaling. The plot for qubit scaling is:

<img src="many_qubits_scaling.png" alt="Idle noise validation plot" width="600" />

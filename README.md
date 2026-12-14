# RiverLane Technical Chanllenge:
This repository is made to upload and document the RiverLane Technical Chanllenge. It is divided in three parts: building a simulator, validating it with a noise, and optimization. The code is written in python

# General Info:
## Machine Specs:
The project runs on an Apple M1 machine (8 logical CPU cores, 8.0 GiB unified memory) with macOS 27.2.1 (`arm64`), using `Python 3.10.22`, `NumPy 2.2.6`, and `PyTorch 2.14.1` configured for the Apple Silicon MPS backend (`torch_mps`). Because unified memory is capped at `8.0 GiB`, batch sizes, model dimensions, and tensor allocations are kept modest to avoid memory pressure or swap slowdowns.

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
conda activate rl_env
```

## Code Structure:
```
├── benchmark_part3.py
├── brickwork_12_20.txt
├── circuit_gen.txt
├── circuit.txt
├── cpu_gpu_qiskit_complot.py
├── gen_brickwork.py
├── json_files/
├── plots/
├── README.md
├── rl_env.yml
├── run_cpu_only.py
├── run_gpu_and_qiskit.py
├── sim_fast.py
├── sim.py
├── test_sim.py
└── validate_idle_noise.py
```

# Part1:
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

# Part2: 
The code `validate_idle_noise.py` validates `p_idle`(idle depolarizing noise) and `p_readout` (readout error) in sim.py by simulating X state preparation in a sequence of `m` depths with `shots=10,000` while keeping p_gate = 0.0. At each depth, it computes the empirical fraction `p_hat` of `1` outcomes and binomial standard error `sigma_p`, and compares it against the analytical survival model `0.5 + 0.5 * (1 - 2 * p_readout) * (1 - (4 / 3) * p_idle) ** m` using weighted nonlinear least squares (`scipy.optimize.curve_fit`) for both a joint two-parameter fit and a one-parameter fit with `p_readout` held fixed.

To run the code:
```
python validate_idle_noise.py
```

It produces the plot of the simulated data along with the fit using `scipy` as:

<img src="plots/idle_noise_validation.png" alt="Idle noise validation plot" width="450" />

# Part3:
The steps to accomplish part3:
## Circuit Generator: 
Brickwork circuit generator to match requested specs. Run the following to produce circuit using 4 qubits and 2 layers, the output is written in `circuit_gen.txt` file for later use.
 ```
 gen_brickwork.py -n 4 -d 2 -o circuit_gen.txt
 ```
 ## Fast Simulation:
- Iterative fast simulator keeping part1 noise semantics and CLI interface by adding NumPy-vectorization and phase mask while keeping Part1's noise model in batches. Circuits apply single or two-qubits gate depolarizing noise across acted qubits and single-qubit depolarizing noise across idle qubits. To run from CLI:
```
python sim_fast.py circuit.txt --shots 10000 --p-gate 0.001 --p-idle 0.0005 --p-readout 0.01 --batch-size 256 --seed 42
```
## Validation: Reference vs Fast Simulation:
Validating `sim.py` versus `fast_sim.py` using `benchmark_part3.py` by benchmarking the scale across qubit counts and shot counts. It logs hardware and runtime environment details via `get_system_info`, tracks peak memory (`MB`), and checks statistical agreement across noiseless and noisy runs. It profiles function-level execution time, benchmarks noiseless statevector runtime with exponential runtime prediction and estimated memory bandwidth across qubit counts, and measures noisy shot throughput (shots/s) at scale as a printout while running the code by:
```
python benchmark_part3.py
```
To save CPU fast simulation for later use into a json file:
```
python run_cpu_only.py --qubits 4,6,8,10,12,14 --shots 50000 --out-json results_cpu.json
```

## Reference & Fast CPU and GPU
Used GPU to validate `sim.py` and `fast_sim.py` using `benchmark_part3_gpu.py` by improving the speed using GPU for higher dimensions. To run the code with the comparison between the reference and fast simulation codes with the use of GPU for higher dimension do:

```
KMP_DUPLICATE_LIB_OK=TRUE python benchmark_part3_gpu.py --device gpu
```
The comparison between reference, cpu, and gpu (generated by running the code above) is shown below:

<img src="plots/many_qubits_scaling_gpu.png" alt="Idle noise validation plot" width="450" />

The comparison of the many shots performance (printed as running `benchmark_part3_gpu.py`) is as follow:
```
Reference (est. from 500 shots): 6.7 shots/s (est. 14883.82 s for 100,000 shots)
Fast CPU (100,000 shots): 182.6 shots/s (547.671 s total, 27.2x throughput)
Torch GPU batched (100,000 shots, chunk=2048): 144.4 shots/s (692.580 s total, 21.5x vs ref, 0.79x vs fast_CPU)
```
N.B.: To make the best use of CPU and GPU, an optimization for number of qubits should be investigated as for lower `nqubits` CPU outperforms GPU
 
## IBM Simulator and Reference & Fast CPU and GPU 
To add an extra layer of comparison, the IBM `qiskit` is used to assess the performance of the codes above. First the GPU and qiskit results are saved into a json file using `run_gpu_and_qiskit.py` as follow:
```
KMP_DUPLICATE_LIB_OK=TRUE python run_gpu_and_qiskit.py --qubits 4,6,8,10,12,14 --shots 50000 --tvd-shots 20000 --gpu-chunk-size 256 --out-json results_gpu_qiskit.json
```

To compare the results: CPU reference, CPU fast, GPU, and `qiskit`, run:
```
python cpu_gpu_qiskit_complot.py
```
The comparison plot is shown below:

<img src="plots/comparison_cpu_gpu_qiskit.png" alt="Idle noise validation plot" width="800" />

The GPU parameters such as `chunck_size` are not optimized and requires furthere invesitigation.

## Future Improvements

Planned optimizations and packaging milestones for the simulator include:

- **Memory & Allocation Optimization:** Reduce per-gate tensor allocations, copies, and layout conversions across brickwork circuit layers, and tune `batch_size` and `gpu_chunk_size` to match target CPU/GPU memory budgets and shot counts.
- **Multi-Threading:** Add multi-threaded execution (e.g., OpenMP or thread-pool batching) to accelerate trajectory sampling and reduce per-gate orchestration overhead.
- **Distributed & Multi-Cluster Execution:** Scale noisy trajectory sampling and parameter sweeps across multiple workers, nodes, or cluster resources.
- **PyPI Packaging:** Structure the simulator into a clean, versioned, installable PyPI package with type annotations, unit tests, and automated CI/CD.


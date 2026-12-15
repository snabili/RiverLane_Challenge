# RiverLane Technical Challenge:
This repository contains the Python implementation, validation, and documentation for the Riverlane technical challenge. The work is organized into three stages—simulator, validation, and optimization—with final performance benchmarked against IBM `Qiskit`.

## General Info:
### Machine Specs:
The project runs on an Apple M1 machine (8 logical CPU cores, 8.0 GiB unified memory) with macOS 27.2.1 (`arm64`), using `Python 3.10.22`, `NumPy 2.2.6`, and `PyTorch 2.14.1` configured for the Apple Silicon MPS backend (`torch_mps`). Because unified memory is capped at `8.0 GiB`, batch sizes, model dimensions, and tensor allocations are kept modest to avoid memory pressure or swap slowdowns.

### Setup
```
git clone https://github.com/snabili/RiverLane_Challenge.git
cd RiverLane_Challenge
conda env create -f rl_env.yml
conda activate rl_env
```
### Repository Structure:
```
├── benchmark_part3.py
├── benchmark_part3_gpu.py
├── cpu_gpu_qiskit_complot.py
├── circuit.txt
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

## Part1: Statevector Simulation

`sim.py` is a Python Monte Carlo statevector simulator that parses time-stepped circuit files (e.g., `circuit.txt`) initialized on $n$ qubits and executes gate operations (`I, X, Y, Z, H, S, SDG, T, TDG, RX, RY, RZ, CNOT/CX, CZ, SWAP`) grouped into time steps via `TICK` lines.

It models three depolarizing noise channels:
* **Gate noise (`--p-gate`):** Single- and two-qubit depolarizing errors after gate operations.
* **Idle noise (`--p-idle`):** Single-qubit depolarizing errors on untouched qubits at the end of each `TICK` step.
* **Readout noise (`--p-readout`):** Independent bit-flip measurement errors.

The simulator samples `--shots` trajectories (with optional `--seed` for reproducibility) and outputs sorted big-endian measurement bitstrings $\lvert q_0 q_1 \dots q_{n-1} \rangle$ and their counts. When both gate and idle noise are zero, it switches to a fast noiseless statevector path.

**Usage:**
```
chmod +x sim.py
./sim.py circuit.txt --shots 1000 --p-gate 0.001 --p-idle 0.001 --p-readout 0.01 --seed 1
```
For automated `unittest` for `sim.py` :
```
pytest test_sim.py
```

## Part 2: Validation

`validate_idle_noise.py` validates `p_idle` (single-qubit idle depolarizing noise) and `p_readout` (bit-flip readout error) in `sim.py` by simulating $X$ state preparation across circuit depths $m$ with `shots=10,000` and `p_gate = 0.0`.

At each depth $m$, the script computes:
* The empirical fraction $\hat{p}$ of `1` measurement outcomes and its binomial standard error $\sigma_p$.
* A weighted nonlinear least-squares fit (`scipy.optimize.curve_fit`) against the analytical model:

$$P(1 \mid m) = \frac{1}{2} + \frac{1}{2}(1 - 2p_{\text{readout}})\left(1 - \frac{4}{3}p_{\text{idle}}\right)^m$$

It performs both a joint two-parameter fit and a one-parameter fit with `p_readout` held fixed.

**Usage:**
```
python validate_idle_noise.py
```
The script saves and displays the data and curve fits in `plots/idle_noise_validation.png` as:
<img src="plots/idle_noise_validation.png" alt="Idle noise validation plot" width="450" />

## Part 3: Optimization, GPU Acceleration, and Qiskit Benchmarks
### Brickwork Circuit Generator
`gen_brickwork.py` generates brickwork circuits for specified qubit counts and layer depths. For example, to generate a 4-qubit, 2-layer circuit to `circuit_gen.txt`:

```
python gen_brickwork.py -n 4 -d 2 -o circuit_gen.txt
```

 ### Fast Simulation:
`sim_fast.py` is an iterative, NumPy-vectorized simulator using phase masks and batched trajectory execution while preserving the CLI interface and noise semantics of `sim.py` (single- and two-qubit gate depolarizing noise, single-qubit idle depolarizing noise on untouched qubits per step, and independent readout bit-flip errors). To run copy:
```
python sim_fast.py circuit.txt --shots 10000 --p-gate 0.001 --p-idle 0.0005 --p-readout 0.01 --batch-size 256 --seed 42
```
### Reference vs. Fast CPU Validation and Scaling:
`benchmark_part3.py` validates `sim.py` against `sim_fast.py` across qubit counts and shot budgets. It logs hardware and runtime details via `get_system_info`, tracks peak memory (MB), verifies statistical agreement on noiseless and noisy runs, profiles function-level execution times, estimates noiseless statevector scaling and memory bandwidth across qubit counts, and reports noisy throughput (`shots/s`):
```
python benchmark_part3.py
```
To export fast CPU benchmark results to JSON for downstream analysis:
```
python run_cpu_only.py --qubits 4,6,8,10,12,14 --shots 50000 --out-json json_files/results_cpu.json
```

### Reference, Fast CPU, and GPU Comparison
`benchmark_part3_gpu.py` extends validation and scaling benchmarks to GPU execution for larger statevectors and shot counts. To run use `KMP_DUPLICATE_LIB_OK` to avoid OpenMP runtime conflict between `numpy & pytorch`:

```
KMP_DUPLICATE_LIB_OK=TRUE python benchmark_part3_gpu.py --device gpu
```
For high-shot execution, benchmark_part3_gpu.py outputs the following throughput summary:
```
Reference (est. from 500 shots): 6.7 shots/s (est. 14883.82 s for 100,000 shots)
Fast CPU (100,000 shots): 182.6 shots/s (547.671 s total, 27.2x throughput)
Torch GPU batched (100,000 shots, chunk=2048): 144.4 shots/s (692.580 s total, 21.5x vs ref, 0.79x vs fast_CPU)
```

The comparison between reference, cpu, and gpu (generated by running the code above) is shown below:

<img src="plots/many_qubits_scaling_gpu.png" alt="gpu" width="450" />

 **Note:** At smaller qubit counts, CPU execution outperforms GPU execution due to host-device transfer and kernel-launch overhead; selecting backends dynamically by qubit count is left for future optimization.

### Comparison Against IBM Qiskit:
To benchmark against IBM Qiskit alongside the reference, fast CPU, and GPU implementations, first generate and save the GPU and Qiskit benchmark metrics to JSON:
```
KMP_DUPLICATE_LIB_OK=TRUE python run_gpu_and_qiskit.py --qubits 4,6,8,10,12,14 --shots 50000 --tvd-shots 20000 --gpu-chunk-size 256 --out-json json_files/results_gpu_qiskit.json
```
Then generate the combined comparison plot across reference CPU, fast CPU, GPU, and Qiskit:
```
python cpu_gpu_qiskit_complot.py
```

The comparison plots (`depth=20`) are shown below:

<img src="plots/comparison_cpu_gpu_qiskit.png" alt="cpu gpu qiskit comparison" width="800" />

**Notes:**
- For single-shot statevector scaling, `sim_fast.py` consistently outperforms `sim.py` across qubit counts while Torch GPU has higher baseline overhead at small $n$ but flattens more slowly than CPU scaling as qubits grow. 
- For noisy shot throughput, Qiskit Aer leads at 1,188 `shots/s`—well ahead of sim_fast.py (187 shots/s) and Torch GPU (164 shots/s)—though the TVD = 0.6787 (title) flags a distribution mismatch that warrants checking noise-model or sampling alignment before treating the throughput comparison as apples-to-apples.
- GPU batching parameters, e.g., chunk_size, are unoptimized in the current runs and require further tuning across qubit counts and hardware configurations.

## Future Improvements

Planned optimizations and packaging milestones for the simulator include:

- **Memory & Allocation Optimization:** Reduce per-gate tensor allocations, copies, and layout conversions across brickwork circuit layers, and tune `batch_size` and `gpu_chunk_size` to match target CPU/GPU memory budgets and shot counts.
- **Multi-Threading:** Add multi-threaded execution (e.g., OpenMP or thread-pool batching) to accelerate trajectory sampling and reduce per-gate orchestration overhead.
- **Distributed & Multi-Cluster Execution:** Scale noisy trajectory sampling and parameter sweeps across multiple workers, nodes, or cluster resources.
- **PyPI Packaging:** Structure the simulator into a clean, versioned, installable PyPI package with type annotations, unit tests, and automated CI/CD.
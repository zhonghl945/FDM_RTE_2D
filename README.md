# FDM+: A Framework for Constrained Control of the 2D Radiative Transport Equation

**Hualing Zhong, Shuai Wang, Hui Xie, and Heng Yong**

Given a desired radiation field in part of a medium, what boundary inflow would produce it? This repository contains the five numerical experiments from the paper, including the forward solvers, training code, and evaluation scripts. To run the experiments, generate the datasets and train the models locally. The repository does not include data or pretrained weights.

FDM+ extends the frozen diffusion model by predicting state noise and clean controls with separate output heads. It keeps the prescribed state values fixed during training and sampling. For boundary control, the network predicts inflow values at selected time nodes. The code interpolates these values onto the solver grid and solves the transport equation again to check the resulting scalar flux.

The final experiment asks a related question: can different spatial heat sources produce the same final temperature in a target region? It uses a nonlinear radiative diffusion solver to evaluate each proposed source.

## Experiments

| Paper | Task | What changes | `--variants` |
|---|---|---|---|
| §4.1.1 | `node_scan` | Number of control nodes in a homogeneous medium | `8` `16` `32` `64` `128` `256` |
| §4.1.2 | `ablation` | Prediction architecture and control parameterization | `dc_p` `dc_up` `c_p` `c_up` |
| §4.2.1 | `center` | Four methods in a medium with a strong central absorber | `fdm_plus` `diffphycon` `fno` `deeponet` |
| §4.2.2 | `tophat` | The same four methods in the Tophat maze | `fdm_plus` `diffphycon` `fno` `deeponet` |
| §4.3 | `design` | Multiple sources for one prescribed final temperature | `fdm_plus` |

In `ablation`, `dc` and `c` denote decoupled and coupled prediction. `p` uses 64 control nodes; `up` predicts all 128 solver steps. All four variants are evaluated on the same 128-step grid.

The two heterogeneous media are trained and evaluated separately. Our **DiffPhyCon** baseline trains one unconditional model and uses the gradient of the target mismatch during sampling. **FNO** and **DeepONet** take the full scalar flux field with zeros outside the target region and predict the control directly.

## Setup

Run the commands below from the repository root in a Python environment with PyTorch installed. The paper used PyTorch 2.0.1, CUDA 11.8, and one NVIDIA A100-SXM4-80GB GPU. Training and evaluation select CUDA when available; use `--device cpu` to run on the CPU.

```bash
python -m pip install "numpy<2" scipy numba h5py tqdm ema-pytorch==0.4.8 perlin-noise matplotlib
```

`perlin-noise` is used for source generation in `design`. Matplotlib is needed only for `--plot`.

### Check the installation on CPU

Generate two training examples and run one optimizer update in a separate directory:

```bash
python Data_Generation.py design --root demo --count 2 --workers 1
python Main_Train.py design --root demo --steps 1 --batch-size 1 --device cpu
```

Look for `model.pt` and `training.json` in `demo/runs/design/fdm_plus/seed_42/`. This checks data generation and training only. Use the full training budget before evaluating solution quality.

## Run an experiment

For example, to train and evaluate **FDM+ on the central absorber** with one training seed:

```bash
python Data_Generation.py center
python Main_Train.py center --variants fdm_plus --seeds 42
python Main_Test.py center --variants fdm_plus --seeds 42 --plot
```

Generate each task's dataset once. All variants and seeds for that task share it. The default output directory is `outputs/`. To keep a separate run, pass the same `--root` to all three scripts. Data generation refuses to overwrite an existing HDF5 file. When testing a subset of models, specify the same variants and seeds you trained.

### Run all variants and seeds for a task

Omit `--variants` and `--seeds` to use the defaults. For example, the full node scan trains six node counts with three seeds each:

```bash
python Data_Generation.py node_scan
python Main_Train.py node_scan
python Main_Test.py node_scan --plot
```

Replace `node_scan` in all three commands with any task from the table. Omit `--plot` for `ablation`. The node scan plot requires at least two seeds; plots for `center` and `tophat` require `fdm_plus`.

| Model and task | Training examples | Training budget per seed | Batch size | Training seeds |
|---|---:|---:|---:|---|
| Diffusion models, transport | 1,000 | 100,000 updates | 8 | 42, 123, 2026 |
| FNO and DeepONet, `center` and `tophat` | 1,000 | 4,000 epochs | 32 | 42, 123, 2026 |
| FDM+, `design` | 50,000 | 200,000 updates | 8 | 42 |

`--steps` changes the number of training updates for diffusion models. `--epochs` applies to FNO and DeepONet. Each diffusion sample uses 1,000 reverse steps. `--samples` changes the number of independent draws per target.

### Guidance and timing

After training the corresponding models, use these optional commands:

```bash
python Main_Test.py center --tune --seeds 42
python Main_Test.py tophat --tune --seeds 42
python Main_Test.py center --benchmark --seeds 42
```

`--tune` compares constant and cosine guidance schedules on three validation targets and saves `guidance.json`. It does not change the evaluation defaults: constant weights of 0.5 for `center` and 2.0 for `tophat`.

`--benchmark` measures single-sample inference after warm-up, separately from forward verification. It expects all four models by default. Add `--variants fdm_plus` to time only FDM+ in the central absorber example.

## Reading the results

**Radiative transport.** The reported error is the relative L2 error of the **solver-computed scalar flux** over the target cells and stored times. For each test case and training seed, the code averages errors over 10 diffusion samples or evaluates one deterministic prediction. It then reports the mean and sample standard deviation across training seeds. The overall statistic averages cases within each seed first. Fields ending in `_pct` are percentages.

**Source design.** The solver evaluates 50 candidate sources by default. A source is accepted if the relative L2 error of its final temperature in the target region is at most 3%. Here `relative_error` is a fraction (`0.03` means 3%). Among accepted sources, the code separately identifies the minimum squared L2 norm, minimum squared gradient norm, and minimum peak magnitude.

| Location under `--root` | Contents |
|---|---|
| `data/<task>.h5` | Paired controls and states, split by purpose |
| `runs/<task>/<variant>/seed_<seed>/` | `model.pt`, `training.json`, and predicted `controls.npz` for transport |
| `runs/<task>/<variant>/evaluation.json` | Transport errors by seed and case, summary statistics, and timing |
| `runs/design/fdm_plus/seed_<seed>/` | `ensemble.npz` with sources and temperatures, and `evaluation.json` with accepted indices and minimizers |
| `runs/node_scan/node_scan.png` | Error and training time versus node count, generated with `--plot` |

## Code guide

- [Data_Generation.py](Data_Generation.py) builds datasets using [the transport solver](fdm/transport.py) or [the nonlinear diffusion solver](fdm/design.py). [fdm/data.py](fdm/data.py) handles HDF5 storage and loading.
- [Main_Train.py](Main_Train.py) runs the [training loops](fdm/training.py). The models are defined in [diffusion.py](fdm/diffusion.py), [unet.py](fdm/unet.py), and [operators.py](fdm/operators.py).
- [Main_Test.py](Main_Test.py) runs [sampling and forward verification](fdm/evaluation.py) and optionally [generates figures](fdm/plots.py).
- [fdm/config.py](fdm/config.py) defines the experiment defaults. Run any entry point with `--help` to see its command-line options.

<div align="center">

# DynaPilot: Dynamics-Driven Trajectory Generation and Selection through Vehicle Footprint Evaluation

Yichi Zhang, Jianshan Zhou, Daxin Tian, Xuting Duan, Chunmian Lin, Kaige Qu,
Ferheen Ayaz, Ruizhong Du, and Xiaofei Wang

### [Video](https://github.com/user-attachments/assets/98bd4142-7fe2-4eb6-8a87-a0563d4a382d) | [Method](#method) | [Results](#results) | [Getting Started](docs/GETTING_STARTED.md) | [License](#license)

</div>

https://github.com/user-attachments/assets/98bd4142-7fe2-4eb6-8a87-a0563d4a382d

DynaPilot is a two-stage visual trajectory planner that connects multi-trajectory generation and vehicle-footprint evaluation through a shared history memory. Its Future-Tube evaluator gathers local scene evidence at the positions and arrival times of each candidate's future vehicle footprint.

## Highlights

- **Dynamics-driven generation.** Causal visual modeling, an inverse–forward latent cycle and feedback refinement build a shared memory from five front-camera observations to generate six candidate trajectories.
- **Footprint-aligned evaluation.** Future-Tube samples scene features at the vehicle center and four corners, then queries the history memory to predict candidate gain and feasibility costs.
- **Monocular planning.** DynaPilot achieves 1.995 m FDE@3s with one front camera and a route command in the comparison below.

![DynaPilot framework](docs/assets/method.png)

## Contents

- [Highlights](#highlights)
- [Results](#results)
- [Method](#method)
- [Getting Started](#getting-started)
- [Code](#code)
- [License](#license)

## Results

### Trajectory selection

On the same fixed candidate bank, DynaPilot reduces FDE@3s by **43.2%** and ADE@6s by **49.1%** relative to the anchor. Errors are in metres; lower is better.

| Output | FDE@1s ↓ | FDE@3s ↓ | FDE@6s ↓ | ADE@6s ↓ |
|---|---:|---:|---:|---:|
| Anchor | 1.2762 | 3.5115 | 6.5936 | 3.5830 |
| **DynaPilot** | **0.9794** | **1.9953** | **5.1583** | **1.8232** |
| Bank Oracle | 0.5218 | 1.5693 | 3.2597 | 1.7405 |

DynaPilot selects at inference; Bank Oracle uses ground truth to minimize each metric over the candidates. ADE averages displacement errors every 0.5 s through 6 s.

### Monocular trajectory planning

DynaPilot reaches 1.995 m FDE@3s with one front camera, compared with 2.373 m for six-camera SparseDrive under the input configurations below.

| Method | Cameras | Future command | FDE@3s ↓ (m) |
|---|---|---|---:|
| DiffusionDrive | 6 | Yes | 1.846 |
| SparseDrive | 6 | No | 2.373 |
| Openpilot | 1 front | No | 4.905 |
| **DynaPilot** | **1 front** | **No** | **1.995** |

Future command denotes a driving command derived from future ground truth.

## Method

### Dynamics-driven trajectory generation

The generator models visual motion with causal convolutions and an inverse–forward latent cycle. Feedback-refined attention builds the history memory, which mode–point queries use to decode six trajectories.

![Trajectory generator](docs/assets/generator.png)

### Vehicle footprint evaluation

Future-Tube indexes local scene features by candidate geometry and arrival time. Its footprint tokens query the shared history memory and combine with global scene context to estimate anchor-relative gain and feasibility costs. The evaluator selects an alternative when its score exceeds the switching margin.

![Candidate evaluator](docs/assets/evaluator.png)

## Getting Started

```bash
git clone https://github.com/Klu999/DynaPilot_github_release.git DynaPilot
cd DynaPilot
bash scripts/setup_env.sh
source .venv/bin/activate
```

See [Getting Started](docs/GETTING_STARTED.md) for data inputs, training, evaluation and visualization.

## Code

| Component | Entry points |
|---|---|
| Trajectory generator and visual evaluator | `dynapilot_model.py`, `pure_visual_experiment.py` |
| Inference runtime | `runtime.py`, `exploration_planner.py`, `progress_planner.py` |
| Evaluation and visualization | `evaluate.py`, `visualize.py` |
| Core training | `train_core.py` |

## License

This project is licensed under the [MIT License](LICENSE).

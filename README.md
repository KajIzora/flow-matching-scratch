# Flow Matching from scratch

A from-scratch implementation of **Continuous Normalizing Flows (CNFs) trained
with flow-matching objectives**, in PyTorch. The repo builds the idea up from the
simplest possible 2D transport task to conditional flows that approximate
posteriors — each example is a thin notebook backed by reusable modules.

<p align="center">
  <img src="assets/flow-matching-vector-field.gif" alt="Learned velocity field transporting a Gaussian to a trimodal Gaussian mixture" width="520">
</p>

> The animation above is the **"Flow matching from scratch"** asset on my
> personal site. A small MLP learns a time-dependent
> velocity field $v_\theta(x, t)$ that transports a standard 2D Gaussian (grey,
> $t{=}0$) onto a trimodal Gaussian mixture (greens, $t{=}1$). Training is
> simulation-free — the network regresses onto the known path velocity — while
> sampling integrates the learned ODE $\tfrac{dx}{dt} = v_\theta(x, t)$ forward
> in time.

## The featured asset

`Examples/Website_FlowMatching_GIF.ipynb` is the notebook that produces the
website GIFs. It trains the velocity field, then renders two views of the same
flow:

| | |
|---|---|
| **Vector field** — arrows showing the learned field over time | **Optimal-transport paths** — sample trajectories under an OT coupling |
| ![vector field](assets/flow-matching-vector-field.gif) | ![OT paths](assets/flow-matching-ot.gif) |

All rendering/export lives in `flow_matching/Website_FlowMatching_GIF/render.py`;
the notebook only handles model/data setup and calls into it.

## What else is here

The rest of the repo is the work that made the asset above possible — building
intuition for each piece of the flow-matching mechanism.

**Core mechanism**
- `Examples/Velocity_Linear_Flow.ipynb` — the linear probability path
  $x_t = (1{-}t)x_0 + t x_1$ and its target velocity $u_t = x_1 - x_0$.
- `Examples/OT_2D_Gaussian_to_Bimodal.ipynb` — transporting a 2D Gaussian to a
  bimodal target.

**Couplings and vector fields**
- `Examples/CouplingDemo.ipynb` — how the source→target coupling pairs points.
- `Examples/OT_vs_Random_Coupling_Vector_Fields.ipynb` — how optimal-transport
  coupling vs. independent (random) coupling change the *learned* field.

**Transport as geometry**
- `Examples/OT_Jacobian_Visualization.ipynb` — the Jacobian of the transport map.
- `Examples/OT_Mesh_Deformation_Visualization.ipynb` and
  `Examples/Random_Coupling_Mesh_Deformation.ipynb` — transport visualized as a
  deforming grid.

**Conditional flow matching (the bridge to posterior estimation)**
- `Examples/ConditionalFlowMatching/01_training.ipynb`
- `Examples/ConditionalFlowMatching/02_posterior_sampling.ipynb`
- `Examples/ConditionalFlowMatching/03_posterior_diagnostics.ipynb`

  A conditional field $v_\theta(x, t, c)$ whose samples approximate a conditional
  target — the same idea used for flow-matching posterior estimation.

**Higher dimensions**
- `Examples/3D_FlowMatching.ipynb` — the same machinery in 3D.

**Reading**
- `Explanations/` — prose study notes on optimal transport, velocity fields,
  density evaluation, and how flow matching relates to classic CNFs.
- `Notes/` — introductory and warm-up notebooks (1D flow, intro to FM/CFM).
- `ROADMAP.md` — the step-by-step plan this repo was built against.

## Setup

```bash
# conda (recommended)
conda env create -f environment.yml
conda activate torchenv

# or pip
pip install -r requirements.txt
```

Then open any notebook in `Examples/`. Developed on Apple Silicon — PyTorch uses
the `mps` device when available and falls back to CPU; no CUDA required.

## Repository layout

```
Examples/        thin notebooks, one per concept
flow_matching/   reusable code backing each notebook (one folder per notebook)
Explanations/    prose study notes on the underlying math
Notes/           introductory and warm-up notebooks
Scripts/         small notebook-maintenance utilities
assets/          vendored GIFs used by this README
ROADMAP.md       the step-by-step plan this repo was built against
```

Large generated artifacts (model checkpoints, cached datasets, exported media)
are reproducible by running the notebooks and are excluded via `.gitignore`.

## License

[MIT](LICENSE) © 2026 Kaj Hansteen Izora

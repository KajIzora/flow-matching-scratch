# Repository conventions

Flow Matching and Continuous Normalizing Flows, implemented from scratch in
PyTorch. The repo is organized so that each example is a thin, readable notebook
backed by reusable Python modules.

## Layout conventions

- **Notebooks live in `Examples/`.** Keep notebooks lightweight — narrative,
  figures, and a few calls into supporting code.
- **Supporting code lives in `flow_matching/<NotebookName>/`.** For a notebook
  `Examples/OT_Transport_Example.ipynb`, its helpers go in
  `flow_matching/OT_Transport_Example/`. Notebooks import these functions
  rather than inlining everything.
- **`Explanations/`** holds prose study notes on the math (optimal transport,
  velocity fields, density evaluation, FM vs. CNFs).

## Math rendering in notebooks

- Inline LaTeX: `$ ... $`
- Display LaTeX: `$$ ... $$`

## Code

- Python + PyTorch.
- Developed on Apple Silicon; uses the `mps` device when available (falls back
  to CPU). Set up the environment with `environment.yml` or `requirements.txt`.

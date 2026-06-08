# Random Coupling (Addendum)

> Study notes written while implementing this repo. Distilled from working sessions; kept for reference, not a polished reference text.

# Goal of the new section

Add a new notebook section to Examples/Random_Coupling_Mesh_Deformation.ipynb that:

1. uses the same random couplings as supervision,
2. trains a small neural net $v_\theta(x,t)$,
3. integrates the mesh vertices through the learned ODE,
4. compares the resulting deformation against the existing random-pair mesh deformation.

This gives you a direct visual answer to:
- what information from random coupling survives after enforcing one global field?
- does the mesh stop folding?
- how different is the learned transport from the raw pairwise interpolation?

---

# High-level notebook structure

## Section A — Motivation cell
Add a markdown cell explaining:

- The current notebook shows **raw pairwise straight-line interpolation** under random couplings.
- That construction is not generally a single invertible ODE flow.
- New goal: learn a **single smooth vector field** from those same random couplings and visualize the induced mesh deformation.

A good framing sentence:

> The random coupling defines noisy local motion suggestions, but not necessarily one valid deterministic transport. Here we train a vector field to approximate those motions and inspect the resulting ODE-induced mesh deformation.

---

## Section B — Build training data from the random couplings

Reuse the same random-coupling artifact object.

From your current setup, you already have:

- `source_vertices`
- `target_vertices`
- `particle_source`
- `particle_target`
- `t_eval`

For each random pair $(x_0, x_1)$, define straight interpolation:

$$
x_t = (1-t)x_0 + t x_1
$$

and target velocity:

$$
u_t = x_1 - x_0
$$

So your supervised dataset is:

- input: $(x_t, t)$
- target: $u_t$

This is exactly the “flow matching from random couplings” dataset.

### Recommended implementation
Create a function like:

```python
make_random_coupling_velocity_dataset(
    x0, x1, n_time_samples, rng
)
```

that returns tensors:

- `xt` shape `(N, 2)`
- `t` shape `(N, 1)`
- `ut` shape `(N, 2)`

Use the particles, not the mesh vertices, for training.

---

## Section C — Train a small vector field network

Train a toy MLP:

$$
v_\theta(x,t): \mathbb{R}^2 \times [0,1] \to \mathbb{R}^2
$$

Input:
- $x \in \mathbb{R}^2$
- $t \in \mathbb{R}$

Output:
- 2D velocity

Loss:
$$
\mathcal{L} = \mathbb{E}\|v_\theta(x_t,t) - (x_1-x_0)\|^2
$$

This is the simplest possible version.

### Architecture
Keep it small and readable:
- input dim 3
- 2–3 hidden layers
- width 64 or 128
- tanh or SiLU

### Why this works pedagogically
It shows that:
- the pairwise random transport is inconsistent,
- but the model is forced to compress that into one smooth field.

---

## Section D — ODE rollout of mesh vertices

This is the main new visualization.

Take your original mesh vertices at $t=0$, and integrate:

$$
\frac{dx}{dt} = v_\theta(x,t)
$$

across the same `t_eval`.

Do this for:
- all mesh vertices
- maybe also a cloud of particles for comparison

Use a simple solver first:
- Euler is fine for notebook intuition
- RK4 if you want cleaner results

Store:

- `mesh_traj_learned`
- `particle_traj_learned`

This is the learned coherent transport.

---

## Section E — Compute the same mesh metrics on learned trajectories

Reuse your existing metrics pipeline:

- signed area ratio
- absolute area ratio
- log area ratio
- density proxy
- flipped triangle fraction

Your current `cell_metrics_from_random_vertices(...)` already does exactly what you need. The function is generic enough to reuse on the learned mesh frames too. fileciteturnt because then the comparison is apples-to-apples.

---

## Section F — Add side-by-side comparison visualizations

This is where the notebook becomes really strong.

## Visualization 1: side-by-side frame comparison
At a chosen time $t$, show:

- **left:** raw random-pair mesh interpolation
- **right:** learned ODE mesh deformation

Color both with the same metric:
- signed area ratio is best first
- then maybe density proxy

This will directly show whether the learned field removes folds.

---

## Visualization 2: folded-cell fraction vs time
Plot over time:

- random interpolation folded-cell fraction
- learned-flow folded-cell fraction

Expected result:
- random interpolation likely spikes
- learned flow should be much lower or zero if training and integration are smooth enough

This is probably the single most convincing summary plot.

---

## Visualization 3: endpoint line sample vs learned velocity field
Overlay:

- a small sample of random endpoint lines
- a quiver plot of the learned field at a fixed time

This helps show:
- the raw pairwise paths are noisy/inconsistent
- the learned field smooths them into one coherent motion pattern

---

## Visualization 4: particle trajectories comparison
Show a small number of particles:

- raw straight-line interpolation paths
- learned ODE paths

This is useful because the learned paths will usually curve or smooth out, even though the supervision came from straight lines.

That makes the “one global field” idea concrete.

---

# Best notebook flow

I’d structure the added section like this:

### 1. “Why learn a field from the random couplings?”
Markdown

### 2. Build supervised velocity dataset
Code

### 3. Train small MLP $v_\theta(x,t)$
Code + training loss plot

### 4. Roll out mesh under learned ODE
Code

### 5. Compare deformation metrics
Code + plots

### 6. Interactive explorer
Optional widget

---

# Recommended code organization

Since you want notebook logic pushed into `flow_matching`, I’d split it like this:

## `flow_matching/Random_Coupling_Field_Visualization/`
Add a new folder with files like:

### `training_data.py`
- build $(x_t,t,u_t)$ dataset from random couplings

### `velocity_model.py`
- small MLP definition

### `train_velocity_model.py`
- training loop

### `ode_rollout.py`
- Euler / RK4 rollout for particles and mesh

### `learned_field_metrics.py`
- wrappers around existing metric computation

### `learned_field_viz.py`
- side-by-side plots
- trajectory comparisons
- fold-fraction-over-time plot

This keeps the notebook clean.

---

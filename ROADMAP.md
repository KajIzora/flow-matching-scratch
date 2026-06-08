## Project: Build Flow Matching from scratch on a 2D transport task

The whole point is to make Flow Matching feel concrete before you move to conditional posteriors.

Use a very simple setting:

* source distribution: standard 2D Gaussian
* target distribution: two moons, two blobs, or a ring
* model: a small MLP that predicts velocity $v_\theta(x,t)$
* training objective: regress to the **target velocity** induced by a chosen probability path

Do not start with images, encoders, or conditioning yet. Phase 3 should make the FM mechanism obvious.

* * *

## What this project teaches

By the end, you should be able to say:

1. what a probability path is,
2. how a path gives a target velocity field,
3. why FM training is supervised regression,
4. why it is called simulation-free during training,
5. how learned velocities generate transport at sampling time.

That is the bridge your Phase 3 is supposed to build.

FlowMatchingProject

* * *

## Deliverable structure

Make this as 6 notebook sections or 6 scripts.

### Step 1: Build the dataset and visualize source vs target

**What you do**

* Sample $x_0 \sim p_0$ from a standard Gaussian.
* Sample $x_1 \sim p_1$ from your target distribution.
* Plot both clouds.

**What this teaches**

* Flow Matching is about learning how to move mass from $p_0$ to $p_1$.
* The model is not learning density first. It is learning motion.

**Checkpoint**  
You can explain:

* “These are endpoint distributions.”
* “FM will define a path between them and learn the velocity along that path.”

**Best target choice**  
Start with:

* two Gaussian blobs if you want the simplest case,  
    then
* two moons if you want slightly more interesting geometry.

* * *

### Step 2: Choose a simple probability path

Use the simplest interpolation first:

$$x_t = (1-t)x_0 + tx_1$$

with $t \sim \text{Uniform}(0,1)$.

**What you do**

* For paired samples $(x_0,x_1)$, compute interpolated points $x_t$.
* Visualize the cloud for several times $t = 0, 0.25, 0.5, 0.75, 1$.

**What this teaches**

* A probability path is just a family of intermediate distributions $p_t$.
* You are choosing the path. FM does not discover the path first; it trains a model to match the velocity field for the chosen path.

**Checkpoint**  
You can explain:

* “This interpolation defines where points should be at time $t$.”
* “Different paths would give different training targets.”

* * *

### Step 3: Derive the target velocity by hand

For the linear path above,

$$x_t = (1-t)x_0 + tx_1$$

differentiate with respect to $t$:

$$u_t(x_0,x_1) = \frac{d}{dt}x_t = x_1 - x_0$$

This is the simplest possible target velocity.

**What you do**

* Compute target velocity $u_t = x_1 - x_0$.
* For a batch of samples, plot arrows at $x_t$ pointing in direction $u_t$.

**What this teaches**

* Flow Matching is literally velocity supervision.
* The target is not a score and not noise. It is a vector telling the sample how to move.

**Checkpoint**  
You can explain in plain language:

* “At this intermediate point $x_t$, the correct answer is the velocity that moves this sample from source toward target along the chosen path.”

This is the heart of Phase 3.

FlowMatchingProject

* * *

### Step 4: Train a neural network to predict velocity

Now define a small model:

$$v_\theta(x,t): \mathbb{R}^2 \times [0,1] \to \mathbb{R}^2$$

Input:

* current location $x_t$
* time $t$

Output:

* predicted velocity vector

Use a simple MLP:

* input dimension 3: $(x_1, x_2, t)$
* 2–3 hidden layers
* output dimension 2

Loss:

$$\mathcal{L}_{FM} = \mathbb{E}\left[\|v_\theta(x_t,t) - u_t\|^2\right]$$

**What you do**

* Sample minibatches of $(x_0,x_1,t)$
* build $x_t$
* compute target $u_t$
* regress $v_\theta(x_t,t)$ onto $u_t$

**What this teaches**

* FM training is just supervised regression on velocities.
* No ODE solve is needed during training for the basic formulation.
* That is why it is called simulation-free training for CNFs.
    
    FlowMatchingProject
    

**Checkpoint**  
You can explain:

* “Training does not require simulating my model’s own trajectories.”
* “I sample a point on the path, compute the correct velocity, and train the network to match it.”

That sentence is the key insight.

* * *

### Step 5: Visualize the learned vector field

After training, freeze the network and inspect it.

**What you do**

* Create a grid over 2D space.
* For several values of $t$, evaluate $v_\theta(x,t)$ on the grid.
* Plot the vector field with arrows.

Do this for:

* $$t=0.1$$
* $$t=0.5$$
* $$t=0.9$$

**What this teaches**

* The model learned a time-dependent vector field.
* Flow Matching learns a global motion rule, not just isolated pointwise mappings.

**Checkpoint**  
You can explain:

* “The field changes over time.”
* “At early time it organizes source samples, and at late time it refines them toward target structure.”

* * *

### Step 6: Generate samples by solving the ODE

Now use the learned field as a CNF-style transport model.

Sample $z_0 \sim p_0$, then solve:

$$\frac{dx}{dt} = v_\theta(x,t), \quad x(0)=z_0$$

Integrate from $t=0$ to $t=1$.

Use Euler first. Then maybe RK4.

**What you do**

* Start with Gaussian samples.
* Integrate trajectories forward using learned $v_\theta$.
* Plot trajectories and final endpoints.

**What this teaches**

* FM is simulation-free at training time, not at sampling time.
* At generation time, you still solve an ODE to transport samples.

**Checkpoint**  
You can explain:

* “Training avoided trajectory simulation, but sampling still uses the learned dynamics.”

That will clear up one of the most common confusions.

* * *

## Then do the “understanding upgrades”

Once the basic version works, add these one at a time.

### Upgrade 1: Compare predicted velocity vs target velocity directly

For random samples:

* plot target arrow
* plot predicted arrow
* inspect error over training

**Teaches**

* whether the model is learning local motion correctly

* * *

### Upgrade 2: Compare Euler vs RK4 sampling

Use the same trained field and integrate with:

* coarse Euler
* fine Euler
* RK4

**Teaches**

* FM gives a velocity field, but numerical integration quality still matters

* * *

### Upgrade 3: Try a nonlinear path

Instead of plain linear interpolation, define a curved path.

For example:

$$x_t = (1-t)x_0 + tx_1 + \alpha \sin(\pi t)\,r(x_0,x_1)$$

where $r(\cdot)$ adds a perpendicular offset.

Then derive:

$$u_t = \frac{d}{dt}x_t$$

**Teaches**

* FM depends on the chosen path
* different paths imply different target velocities
* the model is learning transport under your path design, not some universal “truth”

This is a very important lesson.

* * *

### Upgrade 4: Add time ablation

Train:

* one model with $x$ only
* one model with $(x,t)$

**Teaches**

* why time conditioning matters
* why a static vector field may be too weak for nontrivial transport

* * *

### Upgrade 5: Move from unconditional to conditional FM

After the 2D unconditional project works, make the target conditional.

Example:

* observation $c \in \{0,1\}$
* if $c=0$, target is left blob
* if $c=1$, target is right blob

Now train:

$$v_\theta(x,t,c)$$

**Teaches**

* the exact bridge to FMPE
* conditioning changes the velocity field
* the posterior generator is just a conditional flow model

This is where Phase 4 will start to feel natural.

FlowMatchingProject

* * *

## Recommended notebook outline

### Notebook A — Endpoint distributions

* sample Gaussian
* sample target blobs/moons
* visualize

### Notebook B — Probability path

* linear interpolation
* intermediate distributions over time
* visualize

### Notebook C — Target velocity

* derive $u_t = x_1 - x_0$
* plot arrows at $x_t$

### Notebook D — FM training

* MLP
* MSE loss on velocity
* training loop
* loss curve

### Notebook E — Learned dynamics

* vector-field plots at several times
* sample trajectories from the ODE

### Notebook F — Variants

* nonlinear path
* conditional version
* integrator comparison

* * *

## Concrete training loop

For each minibatch:

1. sample $x_0 \sim p_0$
2. sample $x_1 \sim p_1$
3. sample $t \sim U[0,1]$
4. compute $x_t = (1-t)x_0 + tx_1$
5. compute target velocity $u_t = x_1 - x_0$
6. predict $\hat u_t = v_\theta(x_t,t)$
7. minimize $$\| \hat u_t - u_t \|^2$$

That is the whole core project.

* * *

## What each step is really teaching under the hood

Step 1 teaches **what transport is trying to achieve**.  
Step 2 teaches **what a probability path is**.  
Step 3 teaches **where the supervision signal comes from**.  
Step 4 teaches **why FM is stable and simple to train**.  
Step 5 teaches **that the learned object is a time-dependent vector field**.  
Step 6 teaches **how generation works after training**.  
Upgrade 5 teaches **the bridge from transport to posterior estimation**.

That is a clean pedagogical ladder.

* * *

## What not to do for this project

Do not:

* add density estimation yet
* add log-likelihood derivations yet
* add images yet
* add SE(3) yet
* jump to FMPE papers before the basic regression picture is obvious

Right now you want one thing burned into your brain:

**Flow Matching training = choose a path, derive the path velocity, regress a network onto that velocity.**

If that becomes intuitive, the rest gets much easier.

* * *

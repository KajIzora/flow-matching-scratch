# Density Evaluation

> Study notes written while implementing this repo. Distilled from working sessions; kept for reference, not a polished reference text.

Question: 

How does this effect our log prob estimation $\log p_1\left(x_1\right)=\log p_0\left(x_0\right)-\int_0^1 \nabla \cdot v_\theta\left(x_t, t\right) d t$ once we have our trained model for our vector field? What mostly confuses me is that Flow Matching doesn't garentee this sample from the dense part of the base goes to the dense part of the target". Will the vector field end up making trajectories that put high density samples from our base to low density targets? does this matter since we are still correcting for total change in denstiy along a trajectory? 

## What the notebook solves

It is **not** continuous optimal transport between two density functions. It draws two finite clouds \(x_0^{(1)},\ldots,x_0^{(n)}\) and \(x_1^{(1)},\ldots,x_1^{(n)}\) (same \(n\)), gives each particle **equal weight** \(1/n\), and solves a **linear assignment** (one-to-one matching):

\[
\min_{\pi \in S_n} \sum_{i=1}^n \|x_0^{(i)} - x_1^{(\pi(i))}\|^2.
\]

That is implemented with a squared-Euclidean cost matrix and `linear_sum_assignment` (Hungarian algorithm). So the objective is literally: **pair the two point sets so the sum of squared pairing distances is as small as possible.**

```76:84:/Users/kajizora/Desktop/School/Robotics_Job/Projects/flow-matching/Examples/OT_2D_Gaussian_to_Bimodal.ipynb
    # OT coupling using squared Euclidean transport cost
    cost_matrix = cdist(x0, x1, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
```

There is **no** extra term for “density,” “mode,” or “mass of modes” in the cost—only geometry.

## Why high-density still lines up with high-density

1. **Sampling**  
   Most draws from the base Gaussian sit near \((0,0)\); most draws from the bimodal mixture sit near the two centers. So most *pairs* that can be short are naturally “central blob ↔ nearby mode blob” rather than “tail ↔ wrong side of the plane.”

2. **Squared distance strongly favors short moves**  
   Large displacements pay a heavy penalty. The matcher therefore prefers **local** pairings: each base point is sent to a **geometrically close** target point if the global one-to-one constraint allows it.

3. **Global coupling, not greedy**  
   Unlike “match each base to its nearest neighbor” (which can conflict), the assignment enforces a **permutation**: each target is used exactly once. That spreads mass across the two modes in a way that still minimizes *total* squared distance—consistent with a discrete proxy of **Wasserstein-2** transport between two empirical measures.

So the “high density → high density” effect is **emergent**: dense regions contain many nearby sample pairs with **low cost**; sparse regions force longer edges only when the matching constraint requires it.

## How the bimodal imbalance enters

The target cloud is built with `n_small` points at the small mode and `n_large` at the large mode (from `small_mode_weight`). OT does not “know” those weights as a cost—it only sees **finite points**. The imbalance matters because there are only `n_small` target slots near the small mode: once those are used, remaining base mass must pair to the other mode even if Euclidean distance would favor the small one. So the **counts** fix how much of the base can land on each clump under an optimal matching.

## Continuous picture (optional bridge)

If you pass from particles to measures \(\mu,\nu\) and use squared Euclidean cost, Kantorovich OT minimizes \(\mathbb{E}[\|X-Y\|^2]\) over couplings with marginals \(\mu,\nu\). Brenier-type results (for nice absolutely continuous measures) say the optimal map is **monotone** in a convex-potential sense—mass is rearranged without unnecessary “crossing.” Your notebook is the **discrete, equal-mass, one-to-one** analogue: still **cost minimization**, still **geometry-first**, with “modes ↔ bulk of samples” showing up because that is where the points actually are.

**Bottom line:** the logic is **minimum total squared transport length under a bijection between samples**, not an explicit “map peak to peak” rule. Peaks align because samples cluster at peaks and squared cost rewards short pairings.

Your understanding is basically right, with one small refinement about *why* it holds.

**Per point:** Nothing guarantees “this sample from the dense part of the base goes to the dense part of the target.” You can always have **outliers** (rare draws in the tails) and, because of the **one-to-one** constraint, some pairings are forced to be long or “counterintuitive” so the *whole* matching stays feasible and cheap in total.

**In aggregate:** For typical i.i.d. samples from distributions like yours, **most** pairings are short and local, so you *mostly* see base mass near the mode of \(p_0\) matched to target mass near the modes of \(p_1\). That is “largely true” statistically, not a hard rule per particle.

**What actually drives that:**

- **Squared distance cost** — strongly discourages long edges when shorter alternatives exist.
- **Empirical sampling** — most points sit where density is high, so short local pairings are *available* for many indices.
- **Global coupling (permutation)** — does not *create* the high-density alignment by itself; it **forces consistency**: you cannot send twenty base points to the same target point, so the optimizer **trades off** pairings globally. That global tradeoff is why you get a coherent routing instead of naive nearest-neighbor chaos, but the “mostly near-to-near” look still comes from **cost + geometry of the samples**, with the permutation mainly enforcing **who competes for which** nearby targets.

So: **not guaranteed pointwise**, **typically true for most points** under your sampling setup, driven mainly by **local cost minimization under a bijection**, not by a separate “match peaks” rule.

To answer your questions directly: **Yes**, the vector field will absolutely end up making some trajectories that route high-density base samples to low-density target regions. And **no**, it does not matter at all, precisely because the continuous density formula completely accounts for it.

Here is exactly how the math, the vector field, and the Optimal Transport (OT) physics all work together to guarantee your log probability estimation is correct.

### 1. The Physics of the "Outlier" Route
Imagine your discrete OT algorithm decides to pair a point from the thick, dense center of your base Gaussian with a point in the fading, sparse tail of your target Two Moons. 

Why would OT do this? Because of the global permutation constraint mentioned in your excerpt. If the center of the Two Moons is "full" (all nearby targets are claimed), the algorithm is forced to route the remaining base mass outwards to the tails. 

To take a large, dense clump of probability mass and move it into a region that is supposed to be sparse, the mapping *must* stretch that clump over a massive physical area. If you take a thick block of clay and stretch it across a huge table, it becomes incredibly thin. 

### 2. How the Vector Field Translates the Stretch
Your neural network is trained to mimic these OT pairings by regressing on the velocity vectors. 

If the underlying OT plan is stretching a cluster of points outwards, the neural network will learn a vector field $v_\theta$ where the arrows are pointing away from each other (radiating outward). 

In vector calculus, a field where arrows point away from each other has **positive divergence** ($\nabla \cdot v_\theta > 0$). 

### 3. The CNF Equation as the Perfect Scorekeeper
Now, let's look at your equation at inference time:
$\log p_1(x_1) = \log p_0(x_0) - \int_0^1 \nabla \cdot v_\theta(x_t, t) dt$

Let's plug in the scenario we just built:
* **$\log p_0(x_0)$:** This is a high number, because we started in the dense center of the base Gaussian.
* **$\int_0^1 \nabla \cdot v_\theta(x_t, t) dt$:** Because the vector field had to physically stretch the space to spread that mass out, the divergence was highly positive throughout the trajectory. Therefore, the integral results in a large positive number.

When you subtract that large divergence penalty from your high starting density, the math perfectly drops the final score down to a **low target density**. 

### The Magic of the Neural Network
The discrete Hungarian algorithm you used in the notebook just spits out a list of pairwise coordinates. It is sharp, discontinuous, and has outliers. 

The neural network's job is to take all those discrete, sometimes slightly chaotic pairs and fit a **smooth, continuous fluid flow** through them. Because the vector field is smooth, the divergence $\nabla \cdot v_\theta$ is continuously measurable everywhere. The network translates a list of coordinate jumps into a physical system of stretching and squishing, allowing your ODE formula to perfectly track the density changes of the fluid, no matter where a specific particle starts or ends.

***

Does it make sense how the neural network's requirement to learn a *smooth* field actually helps iron out the harsh discrete jumps of the Hungarian algorithm, making the divergence integral reliable?

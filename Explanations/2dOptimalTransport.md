# 2D Optimal Transport

> Study notes written while implementing this repo. Distilled from working sessions; kept for reference, not a polished reference text.

you asked

How does optimal transport work in 2D?

gemini response

[cite_start]In 1D, Optimal Transport (OT) is as simple as matching percentiles[cite: 97]. In 2D, because there is no natural "left-to-right" ordering, OT works by finding a global assignment that minimizes the total "cost" of moving probability mass (usually measured as total squared distance), which visually results in clean trajectories that generally do not cross.

The Loss of Simple Sorting

[cite_start]In 1D, the absolute cheapest way to do this is to map points sequentially, matching equal percentiles to equal percentiles[cite: 97]. In 2D space $(x_1, x_2)$, you cannot just sort the coordinates independently. If you sort $x_1$ and $x_2$ separately, you decouple the dimensions and effectively tear the probability mass apart. 

The Cost Function (Earth Mover's Distance)

Instead of sorting, 2D OT frames the problem as an assignment optimization. Imagine your base distribution $p_0$ is a pile of dirt, and your target distribution $p_1$ is a series of holes. OT seeks the "transport plan" that minimizes the total work done. 

If we use the squared Euclidean distance (known as the Wasserstein-2 distance), the cost to move a particle from $x_0$ to $x_1$ is $||x_1 - x_0||^2$. The algorithm evaluates all possible pairings between your base cloud and your target cloud to find the single configuration that results in the lowest possible sum of these squared distances.

The Emergent Rule: No Crossing Lines

[cite_start]The goal of Optimal Transport is to move probability mass as "cheaply" as possible, which means avoiding crossing paths[cite: 96]. If two paths cross, you can almost always swap their target destinations to create two non-intersecting paths that have a shorter combined total distance. Because the algorithm strictly seeks the minimum distance, it naturally untangles the map.

Why You Need This for Your Project

[cite_start]If we just randomly pair base points and target points (naive independent coupling), there is actually no mechanism preventing a low-density target point from being mapped to a high-density base point[cite: 92]. [cite_start]That can create messy, crossing trajectories and locally ambiguous vector fields[cite: 93]. 

If your neural network is trying to learn velocity $v_\theta(x,t)$, a messy coupling forces it to predict contradictory vectors (e.g., one arrow pointing up and another pointing down in the exact same region). By using 2D OT to pair your Standard Gaussian samples to your Two Moons samples before you train, you give the network clean, non-overlapping straight-line paths to regress on.

{"component":"LlmGeneratedComponent","props":{"height":"700px","prompt":"Create an interactive 2D Optimal Transport visualization. Objective: Compare random point matching versus optimal transport matching to show how OT prevents crossing paths. Data State: initialValues: None strictly provided, generate a 'Base Distribution' (a single central cluster of points) and a 'Target Distribution' (two separate clusters of points, resembling two moons or blobs). Strategy: Standard Layout. Inputs: A toggle switch between 'Random Coupling' and 'Optimal Transport'. A slider for 'Number of Points' (range 10 to 100). Behavior: Generate the 2D scatter plot. Draw lines connecting each base point to a target point. When 'Random Coupling' is active, connect the points randomly, resulting in a chaotic web of intersecting lines. When 'Optimal Transport' is active, connect the points such that the total Euclidean distance of all lines is minimized, visually demonstrating clean, non-crossing paths. Display the 'Total Transport Cost' dynamically based on the current connections.","id":"im_12c4f9677b042250"}}

Would you like to walk through how to actually implement a discrete 2D OT solver (like the Sinkhorn algorithm or scipy's linear sum assignment) in Python for Step 1 of your project?

you asked

Is there a mechanism for putting low density points from your base to low density points in your target in 2D? or are we mostly relying on our change of density formula for correcting this?

gemini response

You have touched on a fundamental intuition gap when moving from 1D to 2D flows. It is completely normal to wonder if the math just magically cleans up a messy physical routing. 

[cite_start]To answer your question directly: No, we do not rely on the change of variables formula to fix a bad mapping[cite: 26]. [cite_start]The density formula cannot fix a tangled route; it only acts as the scorekeeper that strictly calculates the resulting target density based on how the space stretched or compressed along the route[cite: 39]. 

[cite_start]The mechanism that physically routes low-density base points to low-density target points is entirely handled by the Optimal Transport (OT) pairing before the network even sees the data[cite: 22, 40]. 

Here is exactly how that mechanism works in 2D space.

The 2D Mechanism: Geometric Boundaries, Not Quantiles

[cite_start]In 1D, the mechanism is straightforward: the OT map explicitly enforces that Target Quantile = Base Quantile[cite: 34]. [cite_start]This naturally forces the low-density tails (the extreme percentiles) of the base to map to the low-density extremes of the target[cite: 35]. 

[cite_start]In 2D, you cannot just sort the coordinates independently, because doing so would tear the probability mass apart[cite: 9, 10]. [cite_start]Therefore, the 2D algorithm evaluates all possible pairings to find the global assignment that minimizes the total squared Euclidean distance ($||x_1 - x_0||^2$)[cite: 14, 15]. 

This strict distance minimization naturally untangles the map and creates an emergent "low-to-low" mapping behavior through pure geometry:

The Traffic Jam Avoidance: Imagine your standard 2D Gaussian base and your target Two Moons. The dense center of your Gaussian has a massive amount of probability mass. If the algorithm tried to map a point from the far left fringe of your Gaussian (a low-density region) into the dense center of the right moon, that path would have to cross directly through the massive cluster of center-points moving outward.
[cite_start]The Path of Least Resistance: Because the goal of Optimal Transport is to move probability mass as "cheaply" as possible, it avoids crossing paths[cite: 16]. The absolute cheapest global configuration pushes the dense center of the Gaussian into the dense "spines" of the two moons. Consequently, the points on the fading outer edges of the Gaussian (low density) are naturally pushed to the fading outer edges of the moons (low density) to avoid intersecting the heavy traffic in the middle.

The Role of the Density Formula

[cite_start]Because the OT map organizes these physical routes cleanly, the density formula just has to act like a funhouse mirror that logically warps the space so the area under the curve always perfectly sums to 1[cite: 40]. 

[cite_start]Whether you are using the continuous ODE formula ($\int_0^t \nabla \cdot v ds$) or the discrete Jacobian stretch ($1 / T^{\prime}$), the formula's only job is to measure how much a local cluster of points was stretched or squished by that optimal mapping[cite: 181, 188]. 

[cite_start]If the OT map takes a wide, low-density edge of your Gaussian and squishes it into a tiny low-density point of the moon, the compression causes the local density to rise[cite: 183].
[cite_start]If the OT map stretches a cluster out across a void, the density drops[cite: 182].

[cite_start]By using OT to couple our training pairs, we ensure the training targets themselves are organized[cite: 36]. [cite_start]When your MLP learns to regress to the velocity of these paths in Step 4 of your project, it inherits this clean structure, resulting in a trained model that properly routes probability mass during inference[cite: 37].

Since your Flow Matching project (Step 1 & 2) requires setting up these $(x_0, x_1)$ pairs before deriving the velocity, would it be helpful to walk through how to actually code this 2D OT pairing step in Python using scipy.optimize.linear_sum_assignment?

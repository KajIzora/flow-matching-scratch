# Optimal Transport

> Study notes written while implementing this repo. Distilled from working sessions; kept for reference, not a polished reference text.

you asked

FM_Confusion is a conversation I am having trying to understand how flow matching works. Classic CNF's make sense to me. Our objective function of trying to minimize NLL makes sense for updating our density. But its not clicking with flows. Maybe its that the vector field is learned in batch esof data and im thinking in terms of individual data points too much? I just cant get the idea of being able to ensure we get a distribution where we will get correct density evaluations for our target data set with flow matching.

gemini response

It is completely normal to feel a disconnect here. You have hit the exact conceptual wall that makes Flow Matching (FM) feel a bit like magic compared to classic Continuous Normalizing Flows (CNFs). 

With a classic CNF, the loss function (Negative Log-Likelihood) explicitly forces the model to care about the density. You simulate the trajectory, calculate the divergence, and update the weights to maximize the probability of the target data.

In FM, it feels like we are just drawing arrows and hoping the probability mass magically lands in the right place. Your intuition about batches is actually the key to untangling this. You are right: you are thinking in terms of individual data points too much, and the mathematical guarantee lies in the aggregate "fluid dynamics" of the whole system.

Here is how the vector field guarantees correct density evaluation.

The Missing Link: The Continuity Equation

The reason we can stop worrying about directly optimizing NLL is because of a fundamental law of physics and probability: The Continuity Equation. 

[cite_start]The continuity equation is a partial differential equation that mathematically guarantees a specific vector field $v_t$ will generate a specific probability density path $p_t$[cite: 1972, 1973, 1974]:
$$\frac{d}{dt}p_t(x) + \text{div}(p_t(x)v_t(x)) = 0$$

In Flow Matching, instead of guessing a vector field and checking the resulting density (like a classic CNF), we reverse the process:

[cite_start]We explicitly define a target probability path $p_t(x)$ that starts at our simple prior $p_0$ and ends at our target data distribution $p_1$[cite: 1564].
[cite_start]We mathematically derive the "target" vector field $u_t(x)$ that perfectly satisfies the continuity equation for that path[cite: 1570].
[cite_start]We train the neural network $v_\theta(x, t)$ to simply copy $u_t(x)$[cite: 1574].

Because of the continuity equation, if your neural network successfully learns the vector field ($v_\theta \approx u_t$), it is mathematically guaranteed to push the base density $p_0$ into the exact target density $p_1$.

Why Your Batch Intuition is Spot On

You asked: "Maybe its that the vector field is learned in batches of data and im thinking in terms of individual data points too much?"

Yes, exactly! If you only look at one point $x_0$ going to one point $x_1$, density means nothing. Density only exists in the context of the whole cloud. 

When mapping simple priors to complex, multimodal distributions—like those encountered in sim-to-real transfer or robotic pose estimation—the flow needs to understand how the entire space stretches and compresses. Flow Matching achieves this through marginalization:

The model does not learn individual $x_0 \to x_1$ routes. 
[cite_start]By sampling batches of conditional paths $p_t(x|x_1)$ over and over, the model learns the marginal vector field $u_t(x)$[cite: 1588]. 
[cite_start]The FM paper proves a crucial theorem: the marginal vector field is guaranteed to generate the correct marginal probability path $p_t(x)$[cite: 1593, 1597].

The network learns the average local motion required for the entire distribution to morph correctly. It learns the fluid dynamics of the probability mass, not the GPS route of a single particle.

Density Evaluation at Inference

Because the learned vector field correctly transports the probability mass, you can evaluate the exact density of any target point using the exact same ODE mechanics as a classic CNF. 

[cite_start]At inference time, you use the instantaneous change of variables formula[cite: 1980]:
$$\log p_1(\phi_1(x)) - \log p_0(\phi_0(x)) = -\int_0^1 \text{div}(v_t(\phi_t(x))) dt$$

[cite_start]You take your target point $x_1$ and flow it backward through the ODE to find its origin point $x_0$ in the base distribution[cite: 1997, 1998].
[cite_start]You calculate the base probability $p_0(x_0)$[cite: 2008].
[cite_start]You track the divergence ($\text{div}$) of the vector field along that path, which tells you exactly how much the space compressed or expanded[cite: 1984, 1994].

The vector field dictates the divergence. Because the field was trained to trace a valid probability path, the divergence integral perfectly accounts for the density changes, ensuring your final NLL evaluation is accurate.

{"component":"LlmGeneratedComponent","props":{"height":"700px","prompt":"Interactive 2D simulator. Objective: Visualize how a continuous vector field transports a base probability density to a target probability density over time. initialValues: Base distribution is a Gaussian cloud on the left, Target distribution is a Bimodal cloud on the right. Strategy: Standard Layout. Inputs: A time slider 't' from 0 to 1. A toggle button for 'Show Vector Field'. Behavior: Display a dense cloud of particles representing probability mass. As the 't' slider increases, move the particles along paths interpolated between the base and target distributions. When 'Show Vector Field' is active, display the local velocity vectors (arrows) at the current time 't', illustrating the instantaneous flow. Allow the user to click a specific particle to highlight its individual trajectory, distinguishing it visually from the overall macroscopic density cloud.","id":"im_d1c0e4c31a0b73f8"}}

Does seeing the continuity equation as the bridge between the vector field and the probability density help clarify why directly minimizing NLL isn't required during training?

you asked

Can you show me a 2D example of using the contnuity equation?

gemini response

Let's make this perfectly concrete. We will use the simplest possible 2D example: sliding a Gaussian cloud across a 2D plane at a constant speed. 

We are going to define the Probability Path (how the cloud moves) and the Vector Field (the arrows pushing the cloud), and then use the Continuity Equation to prove that they perfectly match.

1. The Setup

Let's define a 2D space with coordinates $x = \begin{bmatrix} x_1 \ x_2 \end{bmatrix}$.

Base Distribution ($p_0$): A standard 2D Gaussian centered at the origin $(0,0)$.
Target Distribution ($p_1$): The exact same Gaussian cloud, but shifted to a new center $\mu = \begin{bmatrix} 5 \ 5 \end{bmatrix}$.

2. Defining the Probability Path ($p_t$)

In Flow Matching, we choose the path first. We want the entire cloud to slide in a straight line from $(0,0)$ to $(5,5)$ over time $t \in [0,1]$. 

At any time $t$, the center of the cloud will be at $t\mu$. Therefore, the probability density function at time $t$ is just a Gaussian centered at $t\mu$:

$$p_t(x) = \frac{1}{2\pi} \exp\left(-\frac{1}{2} |x - t\mu|^2\right)$$

3. Defining the Vector Field ($v_t$)

If we want the entire cloud to move rigidly from the origin to $(5,5)$ in 1 unit of time, every single particle simply needs to move at a constant velocity of $5$ in the $x_1$ direction and $5$ in the $x_2$ direction. 

So, our vector field is a constant:

$$v_t(x) = \mu = \begin{bmatrix} 5 \ 5 \end{bmatrix}$$

4. The Continuity Equation Proof

The continuity equation states that mass is neither created nor destroyed, only moved:
$$\frac{\partial}{\partial t}p_t(x) + \nabla \cdot (p_t(x)v_t(x)) = 0$$

Let's calculate both parts to see if our vector field $v_t$ genuinely generates our path $p_t$.

Part A: How does the density change over time? ($\frac{\partial}{\partial t}p_t(x)$)

If we take the derivative of our Gaussian path $p_t(x)$ with respect to time $t$ using the chain rule:

$$\frac{\partial}{\partial t}p_t(x) = p_t(x) \cdot \left[ 5(x_1 - 5t) + 5(x_2 - 5t) \right]$$

Part B: How does density flow out of a region? ($\nabla \cdot (p_t(x)v_t(x))$)

First, multiply the density by our constant vector field:

$$p_t(x)v_t(x) = \begin{bmatrix} 5 p_t(x) \ 5 p_t(x) \end{bmatrix}$$

Now, take the divergence ($\nabla \cdot$), which is the sum of the partial derivatives with respect to $x_1$ and $x_2$:

$$\nabla \cdot (p_t(x)v_t(x)) = \frac{\partial}{\partial x_1}(5 p_t(x)) + \frac{\partial}{\partial x_2}(5 p_t(x))$$

Taking those spatial derivatives yields:

$$\nabla \cdot (p_t(x)v_t(x)) = p_t(x) \cdot \left[ -5(x_1 - 5t) - 5(x_2 - 5t) \right]$$

Part C: Putting it together

Substitute Part A and Part B back into the continuity equation:

$$ \underbrace{p_t(x) \left[ 5(x_1 - 5t) + 5(x_2 - 5t) \right]}{\text{Time Derivative}} + \underbrace{p_t(x) \left[ -5(x_1 - 5t) - 5(x_2 - 5t) \right]}{\text{Divergence}} = 0$$

They cancel each other out perfectly. $0 = 0$.

Why this matters for Flow Matching

You just proved that the constant vector field $v_t = [5, 5]^T$ perfectly generates the probability path of the sliding Gaussian. 

In classic CNF training, the network guesses a complicated $v_t$, and you have to simulate trajectories and compute divergence iteratively to see if the resulting $p_1$ matches the data. 

In Flow Matching, we do what we just did above: we choose the path $p_t$, analytically calculate that the required vector field is $u_t = [5, 5]^T$, and then tell the neural network: "Hey, no matter what time $t$ it is, or where you are in the cloud $x_t$, just output $[5, 5]^T$." It reduces generative modeling to a simple supervised regression problem. 

{"component":"LlmGeneratedComponent","props":{"height":"700px","prompt":"Interactive 2D simulator. Objective: Visualize a 2D Gaussian cloud translating to a new center, illustrating a simple continuous vector field and density path. initialValues: Base center (0,0), Target center (5,5). Strategy: Standard Layout. Inputs: A time slider 't' from 0 to 1. A toggle button for 'Show Vector Field'. Behavior: Render a 2D space. Draw a cloud of 400 small particles initially distributed as a Gaussian near the bottom-left corner. As the 't' slider increases, translate all particles linearly towards the top-right corner. Highlight a single particle in a distinct style (e.g., larger or distinct border) to allow tracking of its individual straight-line path versus the movement of the whole probability cloud. When 'Show Vector Field' is active, display a static grid of arrows across the canvas all pointing uniformly up and right, representing the constant velocity field v = [5, 5]^T. Ensure the visualization clearly separates the macroscopic movement of the distribution (the cloud) from the microscopic movement governed by the vector field (the arrows).","id":"im_9a0ea5ba6c38e118"}}

you asked

I can understand how the probability path would result in the same amount of probability mass from our base to our target distribution. What confuses me is the mechanism that ensures we push our distribution in the right way, so that when we have a trained model, we get the same kind of behavior where low probability regions of our target distribution follow a trajectory that puts them in a low probability region of our base.

gemini response

You have hit the exact limitation of basic Flow Matching. [cite_start]If we just randomly pair base points and target points (naive independent coupling), there is actually no mechanism preventing a low-density target point from being mapped to a high-density base point[cite: 1095, 1111]. [cite_start]That can create messy, crossing trajectories and locally ambiguous vector fields[cite: 1112, 1121].

To ensure the "correct parts go to the correct parts," the mechanism we rely on isn't inside the neural network itself—it is in how we construct the training pairs before the network even sees them. [cite_start]We use a smarter Coupling method, specifically Optimal Transport (OT)[cite: 1254, 1258].

The Mechanism: Quantile Matching via Optimal Transport

[cite_start]The goal of Optimal Transport is to move probability mass as "cheaply" as possible, which means avoiding crossing paths[cite: 1399, 1400]. [cite_start]In 1D, the absolute cheapest way to do this is to map points sequentially, matching equal percentiles to equal percentiles[cite: 1409, 1420].

Here is how that emergent behavior links to your question about density:

[cite_start]The algorithm does not have a hardcoded rule that explicitly says "low density must go to low density"[cite: 1418, 1419]. 
[cite_start]Instead, the 1D OT map simply enforces: Target Quantile = Base Quantile[cite: 1420].
[cite_start]Because the low-density tails of a distribution inherently correspond to its extreme quantiles (e.g., the 1st or 99th percentile) [cite: 1421][cite_start], matching the 1st percentile of the base to the 1st percentile of the target naturally forces the low-density tail of the source to map to the low-density extreme of the target[cite: 1422, 1423, 1464].

[cite_start]By using OT to couple our training pairs, we ensure the training targets themselves are organized and monotone[cite: 1451, 1453]. [cite_start]When the neural network learns to regress to the velocity of these paths, it inherits this clean, quantile-preserving structure, resulting in a trained model that properly routes probability mass during inference[cite: 1451, 1452, 1453].

Here is an interactive visualization of how this 1D OT quantile matching works, mapping a simple Gaussian to an 80/20 bimodal target:

{"component":"LlmGeneratedComponent","props":{"height":"600px","prompt":"Objective: Visualize 1D Optimal Transport quantile matching between a unimodal base and a bimodal target to demonstrate how extreme quantiles map to low-density regions.\nData State: Base distribution: Standard Normal. Target distribution: Bimodal (80% mass at +5, 20% mass at -5).\nStrategy: Standard Layout.\nInputs: A slider for 'Probability Quantile' from 1% to 99%.\nBehavior: Display two 1D density plots stacked vertically: the base Gaussian on top and the bimodal target on the bottom. As the user adjusts the quantile slider, calculate the corresponding x-value for that cumulative probability (CDF) on both distributions. Highlight these specific points on the density curves to distinguish them visually, and draw a connecting line or arrow from the base point down to the target point. This allows the user to visually confirm that extreme quantiles (e.g., 5% or 95%) land in the low-density tails of both distributions, while median quantiles map into high-mass regions.","id":"im_675b907436db49f4"}}

you asked

Can you make quantile matching via optimal transport clear with an example? Lets say our base is standard gaussian and our target is some unknown distribution. We will say that is bimodel with 80% of the data around 5, but around 20% around -5.

gemini response

This is the perfect way to make it click. Let’s walk through the exact mechanics of 1D Optimal Transport (OT) using your 80/20 bimodal target.

The golden rule of 1D Optimal Transport is this: match equal percentiles. Mathematically, the OT map $T(x)$ takes a base point, calculates its Cumulative Distribution Function (CDF) value (its percentile), and maps it to the point in the target distribution that has the exact same CDF value. 

The Setup

Base Distribution: Standard Gaussian $\mathcal{N}(0,1)$. Most of its mass is near $0$, and its tails stretch out to the left and right.
Target Distribution: Bimodal. The first $20%$ of the probability mass makes up the left mode (near $-5$). The remaining $80%$ of the probability mass makes up the right mode (near $+5$).

The Percentile Walkthrough

Let's track five specific points from the base Gaussian and see exactly where the OT map sends them.

Base Percentile Base Value ($x_0$) Target Percentile Target Destination ($x_1$) Why it lands there
5th $\approx -1.64$ 5th Deep in the left mode $5%$ is less than $20%$. This point has only a little mass to its left, so it maps to the left side of the left bump.
20th $\approx -0.84$ 20th The valley / boundary $20%$ is the exact cutoff between your two modes. This point maps to the far right edge of the left mode, right before the empty space starts.
50th $0.00$ 50th Center-left of the right mode $50%$ is well past the $20%$ cutoff. It has exhausted the left mode and is now cutting into the right mode. It lands near the thickest, highest-density part of the right bump.
80th $\approx 0.84$ 80th Right shoulder of the right mode $80%$ is deep into the right mode. It maps past the peak, landing on the descending right side of the $+5$ bump.
95th $\approx 1.64$ 95th Far right tail of the right mode $95%$ is an extreme upper tail. It maps to the extreme upper tail of the target distribution.

Why This Solves the "Low Density" Problem

Notice what happened to the 95th percentile point:

In the base Gaussian, $x_0 = 1.64$ is in the tail, so it has low density.
It maps to the 95th percentile of the target.
Because the target is a localized bump near $+5$, the 95th percentile of the entire distribution lands on the fading outer right edge of that bump—which is also an area of low density.

The OT map didn't need a label that said "send low density to low density." By strictly preserving the order of the probability mass (percentiles), the thick, high-density center of the Gaussian gets stretched across the thick, high-density centers of your target modes, and the fading tails map to fading tails.

Here is an interactive visualization so you can slide through the quantiles yourself and see how the base mass stretches across that 80/20 split.

{"component":"LlmGeneratedComponent","props":{"height":"600px","prompt":"Objective: Visualize 1D Optimal Transport quantile matching between a standard Gaussian base and an 80/20 bimodal target.\nData State: Base distribution is Standard Normal N(0,1). Target distribution is a mixture of two Gaussians: 20% weight centered at -5, and 80% weight centered at 5.\nStrategy: Standard Layout.\nInputs: A slider labeled 'Quantile (%)' ranging from 1 to 99.\nBehavior: Render two horizontally aligned 1D density plots stacked vertically (Base on top, Target on bottom). As the user moves the 'Quantile' slider, calculate the x-value corresponding to that cumulative probability for both distributions. Visually distinguish these two points on their respective density curves. Draw a clear vertical line or arrow connecting the point on the base curve to the point on the target curve to illustrate the direct mapping. Shade the area under the curve to the left of the selected quantile on both plots to visually reinforce that the cumulative probability mass is identical.","id":"im_191e74365693f3aa"}}

Does seeing the exact percentile mapping help clarify why the right mode doesn't just absorb everything into a single point?

you asked

Whats confusing is the 20th percentile cut off. So like if we look at the 10th percentile, x1=-5, that maps to about x0=-1.28 on base. But then if we look at the 19th pecentile, x1=-3.36 and x0=-0.88. Under our gaussian, x0=-0.88 has higher density then x0=-1.28. But x0=-0.88 maps to a lower density region of our left mode on our bimodal mixture. What am I missing here? am I not thinking about density correctly?

gemini response

You are absolutely brilliant for catching this. Your numbers are 100% correct, and you have stumbled onto one of the most counter-intuitive but beautiful mechanics of normalizing flows. 

You correctly observed that:

At the 19th percentile, the base point has higher density than at the 10th percentile.
But it maps to a target point with lower density than the 10th percentile.

What you are missing is the Jacobian—the stretching and compressing of space. 

You are thinking of density as just "how much probability mass is attached to this specific point." But in continuous space, density is "how much probability mass is in this region, divided by how physically wide that region is."

The Change of Variables Formula

In a normalizing flow, the final target density $p_1(x_1)$ is not just the base density $p_0(x_0)$. It is governed by this exact formula:

$$p_1(x_1) = p_0(x_0) \times \left| \frac{dx_0}{dx_1} \right|$$

The term $\left| \frac{dx_0}{dx_1} \right|$ is the compression/expansion factor. 

If the map takes a wide region of the base and compresses it into a tiny target region, the density spikes.
If the map takes a narrow region of the base and stretches it across a massive target region, the density plummets.

Walkthrough: The 10th Percentile (The Peak)

Base Point: $x_0 \approx -1.28$ (moderate/low base density).
Target Point: $x_1 = -5$ (the peak of the left mode).

Around the 10th percentile, you are right in the thickest part of the left target mode. To accumulate just $1%$ of probability mass here (say, moving from the 10th to the 11th percentile), you barely have to move along the x-axis because the probability is piled up so high. 

Because the target region is so physically narrow, the flow takes a relatively wide chunk of the base Gaussian and squishes it down. 

Low Base Density $\times$ Massive Compression = High Target Density.

Walkthrough: The 19th Percentile (The Valley)

Base Point: $x_0 \approx -0.88$ (higher base density).
Target Point: $x_1 = -3.36$ (the far fading edge of the left mode).

Here is where the magic happens. $x_1 = -3.36$ is in the "no man's land" fading out toward the empty valley between your two modes. To accumulate $1%$ of probability mass here (moving from the 19th to the 20th percentile), you have to travel a huge physical distance along the x-axis, because there is almost no probability mass around.

The flow takes a narrow chunk of the base Gaussian (which has high density) and stretches it out across a massive void to cover that distance. 

High Base Density $\times$ Massive Stretching = Low Target Density.

The Rubber Band Analogy

Imagine a rubber band where the thickness of the rubber represents the base density.

If you take a moderately thin section of the rubber band (the 10th percentile) and scrunch it together, it bunches up and becomes very thick (high target density).
If you take a thicker section of the rubber band (the 19th percentile) and stretch it as hard as you can across a wide gap, the rubber becomes paper-thin (low target density).

The OT map doesn't just move points; it acts like a funhouse mirror, warping the space itself to ensure the area under the curve always perfectly sums to 1.

{"component":"LlmGeneratedComponent","props":{"height":"600px","prompt":"Objective: Visualize how stretching and compressing space (the Jacobian) alters density in 1D Optimal Transport.\nData State: Base distribution is Standard Normal N(0,1). Target distribution is an 80/20 bimodal mixture (20% at -5, 80% at 5).\nStrategy: Standard Layout.\nInputs: A 'Quantile' slider from 1 to 99, and a 'Slice Width' slider (e.g., 1% to 5%).\nBehavior: Display the base density curve on top and the target density curve on the bottom. Based on the selected Quantile (q) and Slice Width (w), highlight the area from q to q+w on both the base and target curves. Connect the left and right edges of the base slice to the corresponding edges of the target slice with lines. This visually demonstrates the Jacobian: if a narrow base slice maps to a wide target slice, the space is stretched and density drops (even if the initial base density was high). If a wide base slice maps to a narrow target slice, space is compressed and density spikes.","id":"im_427cb7e5f0585717"}}

Does seeing the map as something that actively stretches and squishes space—rather than just a teleporter for points—help resolve the paradox of how a high-density base point can become a low-density target point?

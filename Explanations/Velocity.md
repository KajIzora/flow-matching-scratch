# Velocity Fields

> Study notes written while implementing this repo. Distilled from working sessions; kept for reference, not a polished reference text.

This is exactly the "aha!" moment of Phase 3 in your project. It is the core mechanism that makes Flow Matching so much simpler to train than classic Continuous Normalizing Flows. 

Instead of asking a neural network to guess a complicated routing and checking if the resulting density is correct, Flow Matching lets you draw a straight line between a starting point and an ending point, calculate the exact speed and direction needed to travel that line in 1 unit of time, and then tells the network: *"Just learn to output this exact speed and direction."*

Here is a numerical example to make the math concrete.

### **The Numerical Example**

Let’s define a single particle's journey:
* **Source point ($x_0$):** (2, 4)
* **Target point ($x_1$):** (8, 10)

**1. The Probability Path (Position over time)**
Your chosen path is linear interpolation: 
$$x_t = (1-t)x_0 + tx_1$$

Let's see where the particle is at a few different times ($t$):
* At **$t = 0$**: $x_0 = 1(2, 4) + 0(8, 10) =$ **(2, 4)**
* At **$t = 0.5$**: $x_{0.5} = 0.5(2, 4) + 0.5(8, 10) = (1, 2) + (4, 5) =$ **(5, 7)**
* At **$t = 1$**: $x_1 = 0(2, 4) + 1(8, 10) =$ **(8, 10)**

**2. The Target Velocity (Derivative over time)**
Now, we take the derivative of the path with respect to time $t$ to find the velocity:
$$u_t = \frac{d}{dt} x_t = x_1 - x_0$$

Let's plug in our numbers:
$$u_t = (8, 10) - (2, 4) = (6, 6)$$

Notice that time $t$ is completely gone from the final velocity formula. This means the target velocity is **constant** along this specific trajectory. 

**3. The Sanity Check**
If you start at position (2, 4) and travel at a constant velocity of +6 units on the x-axis and +6 units on the y-axis for exactly 1 unit of time, where do you end up?
(2 + 6, 4 + 6) = **(8, 10)**. 

During training, your neural network $v_\theta(x_t, t)$ will be fed the intermediate position (like **(5, 7)**) and the time (like **0.5**), and its only job is to output the vector **(6, 6)**. It is just supervised regression.

---

### **Visualizing the Flow**

To truly see how this works, we can simulate this exact numerical example. The interactive visualization below plots the journey from $x_0$ to $x_1$. As you adjust the time parameter $t$, watch how the position $x_t$ updates while the required velocity vector $u_t$ driving that movement remains perfectly constant.

```json?chameleon
{"component":"LlmGeneratedComponent","props":{"height":"600px","prompt":"Create an interactive 2D Cartesian plot to visualize linear interpolation in Flow Matching. \n\nObjective: Allow the user to scrub time 't' to see how position changes while velocity remains constant.\nData State: initialValues: x0 = (2, 4), x1 = (8, 10).\nStrategy: Standard Layout.\nInputs: A slider control for time 't' ranging from 0 to 1, starting at 0.\nBehavior: Display a 2D coordinate system. Plot a distinct point for x0 at (2, 4) and x1 at (8, 10). As the user adjusts the 't' slider, calculate and plot the intermediate point xt = (1-t)*x0 + t*x1. Draw a directed arrow originating from xt representing the constant velocity vector ut = x1 - x0. Display the current numerical values of t, the coordinates of xt, and the vector ut dynamically below the plot to reinforce the mathematical relationship.","id":"im_dab1a8547aef6158"}}
```

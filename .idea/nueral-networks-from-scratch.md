# Neural networks from scratch

![alt text](image.png)

## From Rules to Patterns: A Quick Recap

### Traditional Programming

- Rules do not scale: Humans cannot write rules for every possible scenario in complex tasks.
- Rigid logic: Systems fail when data does not fit predefined rules.

### Machine Learning

- Pattern discovery: Finds consistent mathematical relationships in large datasets.
- Goal: Understand how this discovery happens and how models learn from data.

![alt text](image-1.png)

## The Simplest Prediction Problem

Neural networks solve familiar prediction problems, such as learning the relationship between house size and house price.

| Size (sq ft) | Price |
| --- | --- |
| 1000 | $200,000 |
| 1500 | $300,000 |
| 2000 | $400,000 |
| 2500 | ? |

The challenge is to teach a machine to discover the mapping automatically (for example, around $200 per sq ft in this toy dataset).

![alt text](image-2.png)

## Machine Learning in One Sentence

Training is an iterative loop of guessing and correcting.

1. Start with a guess
	- Initialize parameters (weights and bias) with random values.
2. Measure error
	- Compare prediction with ground truth using a loss function.
3. Adjust
	- Update parameters to reduce the error.
4. Repeat
	- Continue until loss is minimized (or sufficiently small).

### Training Flow

- Forward propagation: Inputs flow through layers to produce predictions.
- Loss computation: Predictions are compared with true values.
- Backward propagation: Gradients flow backward to update weights via an optimizer.

![alt text](image-5.png)

## The Neuron: A Tiny Decision Maker

A neuron is a simple mathematical function that takes numbers in, performs weighted summation, applies non-linearity, and outputs a signal.

### Core Parts

1. Inputs
	- Feature values such as size, pixels, temperature, etc.
2. Weights and summation
	- Each input is scaled by a weight and added together.
3. Bias
	- A shift term that moves the decision boundary.
4. Activation
	- A non-linear function deciding how strongly the neuron fires.

### Compact Equation

- Weighted sum: $z = \sum_i w_i x_i + b$
- Output: $\hat{y} = f(z)$

Where:

- $x_i$ are inputs
- $w_i$ are learnable weights
- $b$ is bias
- $f$ is the activation function

![alt text](image-6.png)

## Why We Need Activation Functions

### The Linearity Problem

- Layer 1: $y = W_1 x + b_1$
- Layer 2: $z = W_2 y + b_2$

Combined:
- $z = W_2 (W_1 x + b_1) + b_2$
- $z = (W_2 W_1)x + (W_2 b_1 + b_2)$

**Mathematical Collapse:** Stacking linear layers just results in another linear function. 100 layers are equivalent to just one.

### The Non-linear Solution

- **Breaking Linearity:** Activation functions add "bends" to the math, preventing layers from collapsing into each other.
- **Enabling Depth:** This is the "secret sauce" that allows deep networks to learn complex, multi-layered representations.
- **Universal Approximation:** Non-linearity allows networks to model any continuous function, no matter how complex.

## XOR Problem: The Need for Non-Linearity

The XOR problem demonstrates that a single straight line cannot separate certain classes (red vs blue). Hidden layers and non-linear activation functions are needed to create non-linear boundaries.

---

## The Activation Function Menu

**Sigmoid**
- Classic S-curve (0 to 1). Historically the default, ideal for probability outputs.

**Tanh**
- Zero-centered (-1 to 1). Often provides faster convergence than sigmoid.

**ReLU**
- The breakthrough: $\max(0, x)$. Simple, efficient, and enabled deep networks.

**Modern Variants**
- GELU & Swish: Smooth versions of ReLU used in state-of-the-art LLMs.\

## The Loss Function

Loss = A single number measuring how wrong we are.

- Lower loss = better predictions
- Training goal = minimize loss

**Mean Squared Error (MSE):**

$$L = \frac{1}{n} \sum (\text{prediction} - \text{target})^2$$

- Squares make all errors positive
- Big errors penalized more than small errors
- Good for regression tasks

Example:
- Predicted: $350,000$
- Actual: $400,000$
- Error: $50,000$
- Squared: $2,500,000,000$


## Backpropagation: Assigning Blame

### The Chain of Responsibility

- **The Question:** "The prediction was wrong. Which specific weights are responsible for this error?"
- **The Flow:** Error signals travel backward from the output layer through the hidden layers to the input.
- **Adjustment:** Each weight is adjusted proportionally to its contribution to the final mistake.

---


## Learning Rate

The learning rate controls how much we adjust weights at each step.

- Too low: Slow progress, many updates needed to reach the minimum.
- Just right: Swiftly reaches the minimum point.
- Too high: Drastic updates, may diverge or oscillate.
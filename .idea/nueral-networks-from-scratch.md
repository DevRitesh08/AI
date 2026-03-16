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
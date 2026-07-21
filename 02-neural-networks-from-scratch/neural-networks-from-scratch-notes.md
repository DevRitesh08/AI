# Neural Networks From Scratch

These notes explain the full path from a single artificial neuron to a trainable multilayer network. The aim is to understand what happens when a framework runs `loss.backward()` and `optimizer.step()`.

Module guide: [README.md](README.md) · Hands-on companion: [neural-networks-from-scratch-lab.ipynb](neural-networks-from-scratch-lab.ipynb) · [Interview Q&A](neural-networks-from-scratch-interview-qna.md)

~~~mermaid
flowchart LR
    D["Training data"] --> F["Forward pass"]
    F --> P["Predictions"]
    P --> L["Loss"]
    L --> B["Backpropagation"]
    B --> G["Parameter gradients"]
    G --> U["Optimizer update"]
    U --> F
~~~

---

## 1. Why neural networks exist

### What it is

A feed-forward neural network is a parameterized function built by composing affine transformations and nonlinear activations:

\[
f_\theta(x)=f^{(L)}\!\left(f^{(L-1)}\!\left(\cdots f^{(1)}(x)\right)\right)
\]

The parameters \(\theta\) are learned weights and biases. A **multilayer perceptron (MLP)** is the fully connected form: each unit in one layer connects to every unit in the next.

### Why it exists

Handwritten rules work when logic is explicit and the input space is manageable. They become impractical for face recognition, speech, and other tasks with continuous variation and interacting patterns. Linear models learn coefficients from examples, but one affine boundary cannot represent every relationship.

Neural networks extend linear models by learning nonlinear feature transformations. Google describes this as learning nonlinear feature interactions instead of manually inventing every feature cross ([Google ML Crash Course](https://developers.google.com/machine-learning/crash-course/neural-networks)).

### How it actually works

Training alternates between:

1. evaluating the current function on a batch;
2. measuring a scalar loss;
3. differentiating that loss with respect to parameters;
4. updating the parameters.

The network does not recover a human-readable rulebook. It learns numerical representations that reduce its objective on the available data.

> **In plain English:** A rule-based system receives a handbook. A neural network receives examples, a score for its mistakes, and a mechanism for adjusting many numerical knobs.

### Where it is used in practice

MLPs are used directly for tabular prediction and as feed-forward submodules in larger vision, language, and multimodal architectures.

---

## 2. The artificial neuron

### What it is

An artificial neuron computes:

\[
z=w^\top x+b,\qquad a=\phi(z)
\]

- \(x\in\mathbb R^d\): input features
- \(w\in\mathbb R^d\): weights
- \(b\in\mathbb R\): bias
- \(z\): pre-activation, or a **logit** at an output layer
- \(\phi\): activation
- \(a\): neuron output

~~~mermaid
flowchart LR
    X1["x₁"] --> M1["× w₁"]
    X2["x₂"] --> M2["× w₂"]
    XN["xₙ"] --> MN["× wₙ"]
    M1 --> S["Σ + b"]
    M2 --> S
    MN --> S
    S --> A["Activation φ(z)"]
    A --> O["Output a"]
~~~

### Why it exists

Weights let the model learn which features matter and in what direction. Bias shifts the response instead of forcing the decision boundary through the origin. The activation lets networks represent nonlinear functions.

### How it actually works

For \(x=[2,1]\), \(w=[0.8,-0.3]\), and \(b=0.2\):

\[
z=(0.8)(2)+(-0.3)(1)+0.2=1.5
\]

A ReLU neuron returns \(1.5\). A sigmoid neuron returns about \(0.818\). A weight has no absolute meaning by itself; its effect depends on feature scaling and surrounding layers.

> **In plain English:** Each input casts a weighted vote. The bias adjusts the starting point, and the activation controls how the total vote is passed onward.

### Where it is used in practice

A regression output can return an unrestricted real value. A binary classifier can return one logit. Hidden layers evaluate many neurons together.

---

## 3. Dense layers, shapes, and parameter counts

### What it is

A dense layer evaluates neurons for a batch:

\[
Z=XW+b,\qquad A=\phi(Z)
\]

For batch size \(m\), input width \(d_{in}\), and output width \(d_{out}\):

| Tensor | Shape |
|---|---|
| \(X\) | \([m,d_{in}]\) |
| \(W\) | \([d_{in},d_{out}]\) |
| \(b\) | \([1,d_{out}]\) |
| \(Z,A\) | \([m,d_{out}]\) |

### Why it exists

Matrix form evaluates all examples and neurons using optimized linear algebra. Explicit shape reasoning catches broadcasting and transpose mistakes before training.

### How it actually works

A dense layer contains:

\[
d_{in}d_{out}+d_{out}
\]

parameters. For a \(2\rightarrow4\rightarrow1\) XOR network:

\[
(2\cdot4+4)+(4\cdot1+1)=17
\]

The input layer is data and adds no trainable parameters.

~~~mermaid
flowchart LR
    subgraph I["2 inputs"]
        I1["x₁"]
        I2["x₂"]
    end
    subgraph H["4 hidden units"]
        H1["h₁"]
        H2["h₂"]
        H3["h₃"]
        H4["h₄"]
    end
    O["1 output logit"]
    I1 --> H1
    I1 --> H2
    I1 --> H3
    I1 --> H4
    I2 --> H1
    I2 --> H2
    I2 --> H3
    I2 --> H4
    H1 --> O
    H2 --> O
    H3 --> O
    H4 --> O
~~~

> **In plain English:** Parameter counting means counting every connection and one adjustable offset for each destination neuron.

### Where it is used in practice

Dense layers appear in MLPs, classifier heads, recommenders, and feed-forward blocks. Shape and parameter-count questions are common interview checks.

---

## 4. Why nonlinear activations are necessary

### What it is

An activation function is a nonlinear transformation applied after an affine layer. Without it, any stack of affine layers is still one affine transformation.

### Why it exists

For two layers without activation:

\[
h=W_1x+b_1
\]

\[
y=W_2h+b_2=(W_2W_1)x+(W_2b_1+b_2)=W'x+b'
\]

Adding more linear layers only changes \(W'\) and \(b'\). It does not create a nonlinear boundary.

### How it actually works

Each nonlinearity reshapes the representation before the next linear boundary. Universal approximation results show that sufficiently wide networks can approximate continuous functions under specific conditions. This is an expressivity result, not a guarantee that optimization will find the parameters or that the result will generalize.

> **In plain English:** Stacking transparent sheets containing straight lines still produces straight lines. An activation bends the coordinate system between sheets.

### Where it is used in practice

Hidden layers almost always contain nonlinearities. Output-layer treatment depends on the task and whether the loss expects probabilities or raw logits.

---

## 5. XOR and linear separability

### What it is

XOR returns 1 when two binary inputs differ:

| \(x_1\) | \(x_2\) | XOR |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The positive points occupy opposite corners, so one straight line cannot separate them from the negative points.

### Why it exists

XOR is the smallest useful demonstration of a linear model’s representational limit. It explains why a hidden nonlinear transformation may be necessary even for four examples.

### How it actually works

A hidden layer learns intermediate boundaries and combines them. Two nonlinear hidden units are sufficient in principle for XOR. A wider layer may optimize more reliably, but one failed two-unit run does not prove insufficient capacity.

The 1969 analysis of perceptrons publicized single-layer limitations, but XOR alone did not “cause the first AI winter.” The funding contraction had several technical and institutional causes.

> **In plain English:** XOR colors opposite corners of a square alike. One ruler cannot separate the colors, but multiple cuts followed by a combination can.

### Where it is used in practice

XOR is a useful unit test for nonlinear forward propagation, backpropagation, and updates. It is not a generalization benchmark because all four possible inputs are normally used for training.

---

## 6. Activation functions

### What it is

| Activation | Formula | Gradient behavior | Typical role |
|---|---|---|---|
| Sigmoid | \(\sigma(z)=1/(1+e^{-z})\) | At most \(0.25\); saturates | Binary probability |
| Tanh | \(\tanh(z)\) | At most \(1\); saturates | Small classical hidden layers |
| ReLU | \(\max(0,z)\) | \(0\) negative, \(1\) positive | Common hidden activation |
| Leaky ReLU | \(\max(\alpha z,z)\) | Small negative slope | Mitigate dying ReLU |
| GELU | \(z\Phi(z)\) | Smooth gate | Transformer feed-forward layers |
| Softmax | \(e^{z_i}/\sum_j e^{z_j}\) | Couples class logits | Exclusive class probabilities |

Softmax is normally an output transformation, not a hidden-layer activation.

### Why it exists

Activations balance expressivity, gradient flow, compute, and output semantics. Sigmoid produces a probability-like scalar but saturates for large \(|z|\). ReLU avoids positive-side saturation and is cheap, but its negative branch has zero gradient.

### How it actually works

Backprop multiplies upstream gradients by activation derivatives and weight matrices. Sigmoid can contribute to vanishing gradients in saturated regions. ReLU reduces that issue for positive inputs; it does **not** guarantee gradients never vanish. Inactive ReLUs, small weights, and deep products can still suppress gradients.

At \(z=0\), ReLU is not differentiable. Frameworks choose a conventional subgradient, commonly 0.

> **In plain English:** An activation controls both the signal traveling forward and how much learning signal can travel backward.

### Where it is used in practice

- Regression output: normally linear.
- Binary or multi-label output: sigmoid conceptually, often fused with the loss.
- Single-label multiclass output: softmax conceptually, normally fused with cross-entropy.
- Hidden layers: ReLU-family, GELU, or related nonlinearities.

---

## 7. Forward propagation

### What it is

Forward propagation evaluates the network from input to output. For a one-hidden-layer binary classifier:

\[
Z_1=XW_1+b_1,\qquad A_1=\tanh(Z_1)
\]

\[
Z_2=A_1W_2+b_2,\qquad \hat Y=\sigma(Z_2)
\]

### Why it exists

The network needs a prediction before error can be measured. Intermediate tensors are also needed to compute derivatives.

### How it actually works

Every operation creates a value and has a local derivative rule. A manual implementation stores intermediates explicitly. An autodiff framework records the operation graph during execution.

Forward propagation runs during training and inference. Backpropagation runs only when gradients are requested.

> **In plain English:** The forward pass is the network showing its work. Training keeps the intermediate steps so the backward pass can retrace them.

### Where it is used in practice

During evaluation, gradient recording is disabled to save memory. PyTorch’s `model.eval()` changes modules such as dropout and batch normalization but does not itself disable autograd ([PyTorch autograd mechanics](https://docs.pytorch.org/docs/main/notes/autograd.html)).

---

## 8. Loss functions and output layers

### What it is

A loss maps predictions and targets to a scalar objective.

| Task | Output | Common loss |
|---|---|---|
| Regression | Real values | MSE or MAE |
| Binary classification | One logit per label | Binary cross-entropy |
| Single-label multiclass | One logit per class | Multiclass cross-entropy |

\[
\mathcal L_{\text{MSE}}=\frac1m\sum_i(\hat y_i-y_i)^2
\]

\[
\mathcal L_{\text{BCE}}
=-\frac1m\sum_i[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)]
\]

### Why it exists

Backprop needs a differentiable scalar definition of “better.” MSE measures squared numeric distance. Cross-entropy measures probability assigned to the observed class.

### How it actually works

For sigmoid followed by BCE:

\[
\frac{\partial\mathcal L}{\partial Z_2}=\frac{\hat Y-Y}{m}
\]

Computing sigmoid and logarithms separately can overflow or produce `log(0)`. PyTorch’s `BCEWithLogitsLoss` combines sigmoid and BCE using a stable log-sum-exp formulation ([PyTorch documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)).

MSE can train a classifier, especially a toy one, but BCE is normally better matched to Bernoulli targets. “MSE never works for classification” is false.

> **In plain English:** The loss is the training scoreboard. The right scoreboard rewards the behavior the task actually needs.

### Where it is used in practice

MSE is common for continuous prediction; MAE is more robust to outliers. BCE handles binary or independent labels. Multiclass cross-entropy handles one class among several.

---

## 9. Backpropagation

### What it is

Backpropagation is reverse-mode differentiation on a computational graph. It computes the gradient of a scalar loss with respect to every trainable parameter.

The classic 1986 paper showed how back-propagated errors let hidden units learn useful representations ([Rumelhart, Hinton, and Williams](https://doi.org/10.1038/323533a0)).

### Why it exists

Finite-differencing every parameter would require extra forward evaluations per parameter and introduces approximation error. Backprop reuses intermediate derivatives and computes all parameter gradients efficiently.

### How it actually works

For tanh hidden units, sigmoid output, and BCE:

\[
dZ_2=(\hat Y-Y)/m
\]

\[
dW_2=A_1^\top dZ_2,\qquad db_2=\sum_i dZ_{2,i}
\]

\[
dA_1=dZ_2W_2^\top
\]

\[
dZ_1=dA_1\odot(1-A_1^2)
\]

\[
dW_1=X^\top dZ_1,\qquad db_1=\sum_i dZ_{1,i}
\]

\(\odot\) means elementwise multiplication. Implementations propagate vector-Jacobian products rather than materializing every Jacobian.

~~~mermaid
flowchart LR
    X["X"] --> Z1["Z₁ = XW₁+b₁"]
    Z1 --> A1["A₁ = tanh(Z₁)"]
    A1 --> Z2["Z₂ = A₁W₂+b₂"]
    Z2 --> YH["Ŷ = sigmoid(Z₂)"]
    YH --> L["BCE loss"]
    L -. "gradient" .-> Z2
    Z2 -. "gradient" .-> A1
    A1 -. "gradient" .-> Z1
    Z1 -. "gradient" .-> X
~~~

Backpropagation computes gradients. The optimizer applies updates.

> **In plain English:** Backprop starts from the final error and retraces the calculation, asking how sensitive that error was to every earlier value.

### Where it is used in practice

PyTorch records a dynamic graph and applies the chain rule in reverse when `backward()` is called ([PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)). Manual derivatives remain useful for learning, custom operations, debugging, and interviews.

---

## 10. Gradient descent, learning rate, batches, and optimizers

### What it is

\[
\theta_{t+1}=\theta_t-\eta\nabla_\theta\mathcal L(\theta_t)
\]

\(\eta\) is the learning rate.

| Term | Meaning |
|---|---|
| Batch | Examples used for one gradient estimate |
| Iteration or step | One forward, backward, and update |
| Epoch | One pass through the dataset |
| Full-batch GD | Full dataset per update |
| SGD | One example per update in the strict definition |
| Mini-batch SGD | A subset per update |

For the four-row XOR dataset trained as one full batch, every update is also one epoch.

### Why it exists

Backprop gives a direction, not a step policy. The optimizer converts gradients into changes. Mini-batches make updates affordable and map well to accelerator hardware.

### How it actually works

A learning rate that is too high can overshoot, oscillate, saturate units, or diverge. One that is too low can make progress impractically slow.

Adam maintains exponential moving averages:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

After bias correction, the update uses \(\hat m_t/(\sqrt{\hat v_t}+\epsilon)\). Adam is adaptive, but it does not remove learning-rate tuning or universally outperform SGD ([Adam paper](https://arxiv.org/abs/1412.6980)).

> **In plain English:** The gradient points downhill. The optimizer chooses the stride and may remember recent terrain.

### Where it is used in practice

Mini-batch training is standard. SGD with momentum remains strong in many settings; Adam-family optimizers are common for noisy or differently scaled gradients. A fair optimizer comparison holds architecture, loss, data, and training budget constant.

---

## 11. Initialization and gradient health

### What it is

Initialization chooses parameters before training. It should break hidden-unit symmetry and keep activations and gradients at usable scales.

### Why it exists

Identical hidden weights receive identical gradients and remain identical. Depth also multiplies transformations, so poorly scaled weights can make signals shrink or explode.

### How it actually works

Zero biases are usually fine because random weights break symmetry. Zero hidden weights are not.

- **Xavier/Glorot:** balances fan-in and fan-out; commonly paired with tanh-like activations.
- **He/Kaiming:** accounts for rectifier behavior; a common normal form has variance \(2/\text{fan-in}\).

Glorot and Bengio studied saturation and badly scaled Jacobians ([AISTATS 2010](https://proceedings.mlr.press/v9/glorot10a)). He et al. derived rectifier-aware initialization ([ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html)).

Vanishing gradients are products of activation derivatives and weight matrices, not simply \(0.25^L\). A finite-difference check can validate manual gradients:

\[
\frac{\partial\mathcal L}{\partial\theta_i}
\approx
\frac{\mathcal L(\theta_i+\epsilon)-\mathcal L(\theta_i-\epsilon)}
{2\epsilon}
\]

> **In plain English:** Initialization sets the starting signal volume. Too quiet and learning disappears; too loud and values become unstable.

### Where it is used in practice

Framework layers provide defaults, but custom layers still need deliberate initialization. Gradient norms, activation statistics, NaN checks, and finite differences are core debugging tools.

---

## 12. A correct NumPy XOR implementation

### What it is

This \(2\rightarrow4\rightarrow1\) MLP uses tanh hidden units, sigmoid output, BCE, manual backprop, and full-batch gradient descent.

### Why it exists

A small implementation exposes every tensor, derivative, and shape that a framework normally hides.

### How it actually works

~~~python
import numpy as np

rng = np.random.default_rng(42)
X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([[0.], [1.], [1.], [0.]])

m, input_dim = X.shape
hidden_dim = 4

W1 = rng.normal(0, np.sqrt(1 / input_dim), (input_dim, hidden_dim))
b1 = np.zeros((1, hidden_dim))
W2 = rng.normal(0, np.sqrt(1 / hidden_dim), (hidden_dim, 1))
b2 = np.zeros((1, 1))

def sigmoid(z):
    z = np.clip(z, -50, 50)
    return 1 / (1 + np.exp(-z))

def forward(X):
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)
    return Z1, A1, Z2, A2

def bce(p, target):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(target * np.log(p) + (1 - target) * np.log(1 - p))

lr = 0.5
for step in range(10_000):
    Z1, A1, Z2, A2 = forward(X)

    dZ2 = (A2 - y) / m
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (1 - A1**2)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if step % 2_000 == 0:
        print(step, bce(A2, y))

_, _, logits, probabilities = forward(X)
print(np.c_[X, y, probabilities, probabilities >= 0.5])
~~~

Implementation checks:

- Average a gradient once, not once per helper function.
- If the declared loss is MSE, its derivative contains the matching \(2/m\) factor. Omitting 2 only rescales the effective learning rate, but it is not the exact derivative of the stated loss.
- Compute every gradient from the same forward-pass parameters before updating any weight.
- High-rate sigmoid training can saturate or oscillate. With bounded sigmoid predictions, MSE cannot literally explode to infinity.

> **In plain English:** The code is the training diagram written as matrix operations: calculate, score, differentiate, update, repeat.

### Where it is used in practice

This is a learning and debugging exercise. Experiment with initialization, learning rate, width, and deliberate derivative errors, then verify gradients numerically.

---

## 13. From manual derivatives to PyTorch

### What it is

Automatic differentiation records differentiable tensor operations and evaluates their derivatives in reverse. It automates backpropagation, not model design.

### Why it exists

Manual derivatives become difficult to maintain as graphs branch, share parameters, and grow. Autodiff makes local derivative rules composable.

### How it actually works

~~~python
import torch
from torch import nn

X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.Tanh(),
    nn.Linear(4, 1),  # raw logits
)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for step in range(10_000):
    optimizer.zero_grad()
    logits = model(X)
    loss = loss_fn(logits, y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    probabilities = torch.sigmoid(model(X))
~~~

PyTorch accumulates into parameter `.grad` fields, so `zero_grad()` is required unless deliberate accumulation is intended.

> **In plain English:** Autograd remembers the forward calculation and runs the chain rule backward. It does not decide what should be optimized.

### Where it is used in practice

Autodiff is standard in deep-learning frameworks. Manual gradients remain useful for custom operations, research kernels, debugging, and interviews.

---

## 14. Underfitting, overfitting, and regularization

### What it is

- **Underfitting:** the model misses important training structure.
- **Overfitting:** training performance improves while held-out performance degrades.
- **Regularization:** techniques that encourage useful generalization.

### Why it exists

A flexible network can learn noise or shortcuts. Training loss measures fit to observed examples, not performance on future data.

### How it actually works

| Technique | Mechanism | Caution |
|---|---|---|
| Weight decay | Penalizes large parameter norms | Strength must be tuned |
| Dropout | Randomly removes units during training | Disabled for evaluation |
| Early stopping | Selects the best validation checkpoint | Validation guides selection |
| Data augmentation | Adds label-preserving variations | Transform must preserve label |
| Batch normalization | Uses batch statistics in training and running statistics in evaluation | Train/eval behavior differs |

Dropout reduces co-adaptation by randomly dropping units ([JMLR](https://www.jmlr.org/papers/v15/srivastava14a.html)). Batch normalization often stabilizes and accelerates optimization, but its benefit should not be reduced to one settled causal explanation ([original paper](https://proceedings.mlr.press/v37/ioffe15)).

> **In plain English:** Training loss asks whether the model learned the practice set. Validation performance asks whether that learning survives a new exam.

### Where it is used in practice

Learning curves comparing training and validation loss are the first diagnostic. Regularization depends on data size, architecture, and augmentation.

---

## 15. What depth and scale change

### What it is

Depth composes representation stages. Scale adds capacity through width, depth, or architecture-specific components.

### Why it exists

Some functions are represented efficiently as compositions of simpler functions. Earlier layers can learn reusable patterns that later layers combine.

### How it actually works

Vision networks often progress from edge- or texture-sensitive features toward more class-specific representations. This is a common pattern, not a guarantee that each neuron has one human-readable role.

Large models still use forward evaluation, a loss, reverse-mode differentiation, and optimizer updates. Training is not “identical except for parameter count”: architecture, objective, data pipeline, normalization, parallelism, precision, and optimizer state all matter.

Do not present proprietary model parameter or layer counts as confirmed unless published.

> **In plain English:** The learning loop remains recognizable at scale, but turning a toy design into a production model involves more than adding knobs.

### Where it is used in practice

Deep networks learn vision, language, audio, and multimodal representations. Model size is constrained by data, latency, memory, stability, and cost.

---

## 16. Debugging a network that does not learn

### What it is

A debugging sequence isolates data, forward computation, loss, gradients, and updates.

### Why it exists

A flat loss can come from a shape bug, impossible target, saturation, bad initialization, detached graph, unsuitable learning rate, or insufficient capacity. Changing everything at once hides the cause.

### How it actually works

1. Overfit one tiny batch.
2. Check shapes and target encoding.
3. Inspect initial logits, probabilities, and loss.
4. Confirm gradients exist, are finite, and are not all zero.
5. Compare manual gradients with finite differences.
6. Confirm parameters change after the optimizer step.
7. Sweep the learning rate.
8. Then change width, depth, regularization, or optimizer.

For XOR, two hidden units can represent the function but may optimize sensitively. Updating output weights before computing hidden gradients mixes parameter versions and is incorrect.

> **In plain English:** Debug training like a pipeline: prove the data, calculation, error signal, and update work one at a time.

### Where it is used in practice

Tiny-batch overfitting and gradient inspection are fast ways to distinguish code bugs from modeling problems in both NumPy and framework code.

---

## 17. Equation reference

| Concept | Equation |
|---|---|
| Neuron | \(z=w^\top x+b,\;a=\phi(z)\) |
| Dense layer | \(Z=XW+b\) |
| Parameter count | \(d_{in}d_{out}+d_{out}\) |
| MSE | \(\frac1m\sum_i(\hat y_i-y_i)^2\) |
| BCE | \(-\frac1m\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]\) |
| Gradient descent | \(\theta\leftarrow\theta-\eta\nabla_\theta\mathcal L\) |
| Sigmoid derivative | \(\sigma'(z)=\sigma(z)(1-\sigma(z))\) |
| Tanh derivative | \(1-\tanh^2(z)\) |
| Finite difference | \(\frac{\mathcal L(\theta_i+\epsilon)-\mathcal L(\theta_i-\epsilon)}{2\epsilon}\) |

## Final mental model

1. A neuron is affine computation plus an optional nonlinearity.
2. Dense layers evaluate many neurons with matrix multiplication.
3. Without nonlinear activations, depth collapses to one affine map.
4. XOR demonstrates why hidden nonlinear representations matter.
5. The forward pass produces predictions and caches intermediates.
6. The loss defines what better means.
7. Backprop computes gradients; an optimizer applies updates.
8. Learning rate, batching, initialization, and activations shape optimization.
9. Autodiff automates derivative bookkeeping, not modeling judgment.
10. Training fit and held-out generalization are different measurements.

## Core references

- [Google: Neural networks](https://developers.google.com/machine-learning/crash-course/neural-networks)
- [Google: Activation functions](https://developers.google.com/machine-learning/crash-course/neural-networks/activation-functions)
- [Rumelhart, Hinton, and Williams: Back-propagating errors](https://doi.org/10.1038/323533a0)
- [Glorot and Bengio: Training deep feed-forward networks](https://proceedings.mlr.press/v9/glorot10a)
- [He et al.: Delving Deep into Rectifiers](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html)
- [Kingma and Ba: Adam](https://arxiv.org/abs/1412.6980)
- [Srivastava et al.: Dropout](https://www.jmlr.org/papers/v15/srivastava14a.html)
- [Ioffe and Szegedy: Batch Normalization](https://proceedings.mlr.press/v37/ioffe15)
- [PyTorch: Automatic differentiation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html)
- [PyTorch: BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)

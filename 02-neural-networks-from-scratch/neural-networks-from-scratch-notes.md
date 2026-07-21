# Neural Networks from Scratch

> Build the smallest useful neural network in your head before asking a framework to build it on a GPU.

[Previous: Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](neural-networks-from-scratch-lab.ipynb) · [Interview guide](neural-networks-from-scratch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Text representations](../03-text-representations-to-attention/README.md)

## Scope

This chapter covers the foundations an AI engineer should be able to explain, derive, implement, and debug:

- a neuron and a dense layer;
- why nonlinear activations are necessary;
- a constructive solution to XOR;
- logits, probabilities, targets, and fused losses;
- a complete two-layer backpropagation trace with tensor shapes;
- initialization, gradient health, and optimizers;
- a reliable “overfit one batch” debugging workflow;
- fair experimental comparisons.

The boundary is deliberate: these primitives are the bridge to later architectures, but convolution, recurrence, attention, and Transformers belong in later modules.

### Prerequisites

You should be comfortable with vectors, matrices, derivatives, the chain rule, NumPy-style broadcasting, and basic PyTorch tensors. The convention throughout is row-major batching:

- examples are rows;
- features are columns;
- `X` has shape `[B, D_in]`.

### Why learn a function instead of hand-writing every rule?

Hand-written rules work when the boundary is crisp and stable. They become brittle when useful signals interact, measurements are noisy, or thousands of exceptions accumulate. A neural network replaces a long exception list with a parameterized function whose parameters are estimated from examples.

| Approach | Strength | Failure mode |
|---|---|---|
| Explicit rules | Auditable and exact for known cases | Unseen combinations require more rules |
| Learned model | Can fit complex, interacting patterns | Needs representative data, an objective, and held-out evaluation |

The choice is not ideological: production systems often combine both—learn a score, then enforce hard safety or business constraints with explicit rules.

## 0. The whole training loop

A neural network is a parameterized function. Training repeatedly asks, “How wrong was the output, which parameters contributed to that error, and how should they move?”

![Closed neural-network training loop from a batch through forward pass, loss, backpropagation, gradients, optimizer step, and updated parameters](assets/training-loop.svg)

*Figure: one optimizer step closes the loop; evaluation is separate and does not update parameters.*

Keep four nouns separate:

- **model:** the function and its parameters;
- **loss:** the scalar objective being minimized;
- **backpropagation:** the chain-rule procedure that computes gradients;
- **optimizer:** the rule that uses those gradients to update parameters.

A common interview mistake is to use these words as if they mean the same thing.

---

## 1. From one neuron to a dense layer

### One neuron

For an input vector \(x \in \mathbb{R}^{D}\), weights \(w \in \mathbb{R}^{D}\), and scalar bias \(b\),

\[
z = x^\top w + b,
\qquad
a = \phi(z).
\]

The affine part \(z\) combines evidence. The activation \(\phi\) decides how that evidence is transformed.

![A single neuron showing weighted inputs and bias entering an affine sum, followed by a nonlinear activation](assets/neuron-affine-activation.svg)

*Figure: distinguish the affine pre-activation \(z\) from the post-activation \(a\).*

**Desi intuition — kirana reorder score.** A shopkeeper might combine current stock, recent sales, festival demand, and delivery delay. Each signal gets a weight; the bias represents the default tendency to reorder. The result is then passed through a rule such as “only act when the score is positive.”

**Worked scalar example — monthly rent.** Suppose an illustrative regression neuron outputs rent in thousands of rupees from (x=[0.9,2,0.5]): floor area in thousands of square feet, bedroom count, and a 0–1 metro-proximity score. With (w=[12,4,3]) and (b=5),

\[
z=0.9(12)+2(4)+0.5(3)+5=25.3.
\]

The prediction is ₹25.3k per month. The numbers are illustrative rather than fitted; the point is that every weight has units that convert its feature into the output scale, while the bias supplies a baseline.

### A dense layer

A dense layer computes many neurons at once:

\[
Z = XW + b.
\]

With

- \(X \in \mathbb{R}^{B \times D_{\text{in}}}\),
- \(W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}\),
- \(b \in \mathbb{R}^{D_{\text{out}}}\),

the output is

\[
Z \in \mathbb{R}^{B \times D_{\text{out}}}.
\]

The bias broadcasts across the \(B\) rows.

**Convention bridge to PyTorch.** This from-scratch derivation stores (W_{\text{math}}) as `[D_in, D_out]` and computes `X @ W_math + b`. PyTorch stores `nn.Linear.weight` as (W_{\text{torch}}): `[D_out, D_in]`, so `F.linear(X, W_torch, b)` computes `X @ W_torch.T + b`. Therefore the lab copies `W_math.T` into `nn.Linear.weight`. The equations use (b): `[D_out]`; the NumPy implementation sometimes stores the same bias as `[1, D_out]` to make row-wise broadcasting explicit, then flattens it when copying into PyTorch.

![Dense-layer tensor shapes showing X of shape B by D-in multiplied by W of shape D-in by D-out, with a broadcast bias, producing Z of shape B by D-out](assets/dense-layer-shapes.svg)

*Figure: the inner dimensions \(D_{\text{in}}\) cancel; the bias broadcasts over the batch rows.*

Parameter count:

\[
D_{\text{in}}D_{\text{out}} + D_{\text{out}}.
\]

The first term counts weights; the second counts biases.

### Why the bias matters

Without a bias, every neuron's pre-activation must pass through the origin. The bias shifts the decision boundary or activation threshold. It is similar to the intercept in linear regression: inputs determine the slope of the response, while the bias sets its baseline location.

---

## 2. Why depth needs nonlinearity

Suppose two layers contain no activation:

\[
h = XW_1 + b_1,
\qquad
Z = hW_2 + b_2.
\]

Substituting \(h\),

\[
Z = X(W_1W_2) + (b_1W_2 + b_2).
\]

Define

\[
W^\* = W_1W_2,
\qquad
b^\* = b_1W_2 + b_2.
\]

Then

\[
Z = XW^\* + b^\*.
\]

So any stack of affine layers without nonlinear activations is still one affine transformation. It may be harder to optimize, but it is not more expressive.

An activation between layers breaks this collapse:

\[
A_1 = \phi(XW_1+b_1),
\qquad
Z_2 = A_1W_2+b_2.
\]

### Activation functions at a glance

| Activation | Formula / behavior | Strength | Watch-out |
|---|---|---|---|
| ReLU | \(\max(0,z)\) | Cheap; positive side has derivative 1 | Negative units can receive zero gradient |
| Leaky ReLU | \(\max(\alpha z,z)\) | Keeps a small negative-side gradient | Adds a slope choice; not a universal cure |
| Sigmoid | \(1/(1+e^{-z})\) | Maps to \((0,1)\); useful for binary probabilities | Saturates at large \(|z|\); not zero-centered |
| Tanh | \(\tanh(z)\) | Zero-centered output in \((-1,1)\) | Also saturates |
| GELU | Smooth input-dependent gating | Common in modern deep models | More expensive than ReLU |

ReLU helps gradient flow compared with saturating activations on its positive branch, but it does **not** guarantee healthy gradients at arbitrary depth. Gradients still multiply through weight matrices and activation gates; poor scale, dead units, or long chains can still make them vanish or explode.

---

## 3. XOR: a tiny test of representation capacity

XOR returns 1 when exactly one input is 1:

| \(x_1\) | \(x_2\) | XOR |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

No single line can separate the positive points \((0,1),(1,0)\) from the negative points \((0,0),(1,1)\). Therefore, a single affine classifier cannot represent XOR.

A hidden layer can create features that make it linearly readable. For binary inputs, let

\[
h_1=\operatorname{ReLU}(x_1-x_2),
\qquad
h_2=\operatorname{ReLU}(x_2-x_1).
\]

Then define

\[
\hat y=h_1+h_2.
\]

Check every input:

| \((x_1,x_2)\) | \(x_1-x_2\) | \(h_1\) | \(h_2\) | \(h_1+h_2\) |
|---|---:|---:|---:|---:|
| (0,0) | 0 | 0 | 0 | 0 |
| (0,1) | -1 | 0 | 1 | 1 |
| (1,0) | 1 | 1 | 0 | 1 |
| (1,1) | 0 | 0 | 0 | 0 |

This is a constructive proof that **two hidden ReLU units suffice to represent XOR on the four binary inputs**.

![XOR points in input space contrasted with hidden features that make the labels linearly readable](assets/xor-hidden-space.svg)

*Figure: the hidden layer changes the representation; it does not move a straight line around unchanged inputs.*

That does not prove every randomly initialized two-unit network will learn XOR. Separate two questions:

1. **Capacity:** can some parameter setting represent the function?
2. **Optimization:** will the training procedure find such a setting?

**High-recall hook:** the hidden layer “folds” the input space; the output layer then reads the folded representation with a line.

---

## 4. Forward pass: tensors, logits, and loss contracts

Consider a two-layer multilayer perceptron (MLP):

\[
Z_1=XW_1+b_1,
\qquad
A_1=\phi(Z_1),
\qquad
Z_2=A_1W_2+b_2.
\]

Shapes:

| Tensor | Shape |
|---|---|
| \(X\) | \([B,D_{\text{in}}]\) |
| \(W_1\) | \([D_{\text{in}},D_h]\) |
| \(b_1\) | \([D_h]\) |
| \(Z_1,A_1\) | \([B,D_h]\) |
| \(W_2\) | \([D_h,D_{\text{out}}]\) |
| \(b_2\) | \([D_{\text{out}}]\) |
| \(Z_2\) | \([B,D_{\text{out}}]\) |

\(Z_2\) is normally a tensor of **raw scores**, or logits. A logit is not constrained to \([0,1]\) and is not yet a probability.

### Choose the head, target, and loss together

| Task | Model output | Target | PyTorch loss | Prediction-time transform |
|---|---|---|---|---|
| Regression | raw values `[B, K]` | float values `[B, K]` | `MSELoss` or task-appropriate alternative | usually none |
| Binary classification | one raw logit per example `[B,1]` or `[B]` | floats 0/1 with matching shape | `BCEWithLogitsLoss` | sigmoid, then threshold |
| Multilabel classification | one raw logit per label `[B,C]` | multi-hot floats `[B,C]` | `BCEWithLogitsLoss` | elementwise sigmoid |
| Single-label multiclass | class logits `[B,C]` | integer class index `[B]`, usually `long` | `CrossEntropyLoss` | softmax for probabilities; argmax for label |

Two important negative rules:

- Do **not** apply sigmoid before `BCEWithLogitsLoss`.
- Do **not** apply softmax before ordinary class-index `CrossEntropyLoss`.

These losses consume logits directly and use numerically stable fused formulations. PyTorch documents that `BCEWithLogitsLoss` combines sigmoid and binary cross-entropy using the log-sum-exp trick, while `CrossEntropyLoss` accepts unnormalized logits. See [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) and [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

### Binary cross-entropy from logits

For one binary label \(y\in\{0,1\}\) and logit \(z\),

\[
\ell(z,y)=\max(z,0)-zy+\log(1+e^{-|z|}).
\]

This equals binary cross-entropy after a sigmoid, but avoids unstable operations such as taking \(\log(0)\) after separately forming a rounded probability.

### Training output versus serving output

- **During training:** feed raw logits to the fused loss.
- **For metrics or serving:** transform logits to probabilities if the product needs calibrated scores or thresholds.
- **For a hard multiclass label:** `argmax(logits, dim=-1)` is enough; softmax does not change the argmax.

---

## 5. Backpropagation, end to end

Backpropagation is reverse-mode automatic differentiation applied to a computational graph. It reuses intermediate derivatives so that the gradient of one scalar loss can be computed efficiently for many parameters. The classic backpropagation paper describes learning internal features through repeated weight adjustment to reduce output error: [Rumelhart, Hinton, and Williams (1986)](https://www.nature.com/articles/323533a0).

### Scalar chain-rule intuition

If

\[
x \rightarrow z \rightarrow a \rightarrow L,
\]

then

\[
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial a}
\frac{\partial a}{\partial z}
\frac{\partial z}{\partial x}.
\]

Each local derivative says how sensitive its output is to its input. Backprop multiplies these sensitivities in reverse.

**Desi intuition — bill correction.** If the final restaurant bill is wrong, trace backward: total \(\leftarrow\) item totals \(\leftarrow\) quantities and rates. Each stage receives its share of responsibility. That is the chain rule, not blame by guesswork.

### Full two-layer shape trace

Use a binary classifier with one output logit:

\[
\begin{aligned}
Z_1 &= XW_1+b_1 && [B,D_h],\\
A_1 &= \phi(Z_1) && [B,D_h],\\
Z_2 &= A_1W_2+b_2 && [B,1].
\end{aligned}
\]

Let the loss be mean fused sigmoid plus binary cross-entropy, and let \(Y\) have shape \([B,1]\). Then

\[
dZ_2 = \frac{\sigma(Z_2)-Y}{B}
\qquad [B,1].
\]

The remaining gradients are

\[
dW_2=A_1^\top dZ_2
\qquad [D_h,1],
\]

\[
db_2=\sum_{i=1}^{B} dZ_{2,i}
\qquad [1],
\]

\[
dA_1=dZ_2W_2^\top
\qquad [B,D_h],
\]

\[
dZ_1=dA_1\odot\phi'(Z_1)
\qquad [B,D_h],
\]

\[
dW_1=X^\top dZ_1
\qquad [D_{\text{in}},D_h],
\]

\[
db_1=\sum_{i=1}^{B} dZ_{1,i}
\qquad [D_h].
\]

Here \(\odot\) is elementwise multiplication. The division by \(B\) appears once because the loss is a batch mean. If a library loss uses a different reduction, the scale changes accordingly.

![Two-layer neural-network computation graph with a solid forward path to fused binary cross-entropy and a reverse gradient path through both layers](assets/backprop-computation-graph.svg)

*Figure: solid arrows carry activations forward; the reverse path applies local derivatives to produce parameter gradients.*

### The snapshot rule

All gradients for a step must correspond to the **same forward-pass parameter values**. Compute the entire backward pass before changing any weight. If `W2` is updated before calculating `dA1 = dZ2 W2.T`, the chain mixes two different parameter snapshots and no longer matches the derivative of the recorded forward pass.

The safe order is:

1. forward pass;
2. loss;
3. all gradients;
4. all parameter updates.

### Activation derivatives

For ReLU,

\[
\phi'(z)=
\begin{cases}
1,&z>0\\
0,&z<0
\end{cases}
\]

and a subgradient convention is chosen at \(z=0\); PyTorch uses 0. For continuous random pre-activations that exact point has probability zero, but it can matter in deliberately constructed or discrete examples.

For sigmoid,

\[
\sigma'(z)=\sigma(z)(1-\sigma(z)).
\]

This derivative becomes small when the sigmoid saturates near 0 or 1.

### Gradient checking

For a small model and one scalar parameter \(\theta\), compare the analytic gradient with a centered finite difference:

\[
g_{\text{num}}
\approx
\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon}.
\]

Use double precision, a moderate \(\varepsilon\), deterministic behavior, and a tiny problem. Numerical checks are slow and approximate, so they are debugging tools—not the training algorithm. PyTorch provides [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html).

---

## 6. What autograd does—and does not do

Autograd records differentiable tensor operations in a graph and applies the chain rule when `backward()` is called. PyTorch explains that the graph is recreated after each backward pass, which supports ordinary Python control flow: [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).

Autograd can correctly differentiate the wrong computation. It does not verify that:

- labels are aligned with inputs;
- the output/loss pairing matches the task;
- the reduction is intended;
- the data split is leakage-free;
- the metric answers the product question.

A valid gradient is not proof of a valid experiment.

---

## 7. Optimization: how gradients become updates

### Basic gradient descent

For parameter \(\theta\),

\[
\theta_{t+1}
=
\theta_t-\eta\nabla_\theta L_t,
\]

where \(\eta\) is the learning rate.

- Too small: loss decreases painfully slowly or appears flat.
- Too large: loss oscillates, diverges, or becomes non-finite.
- Reasonable: training improves with stable gradient and activation statistics.

### Batch, step, and epoch

- **Batch:** examples used for one gradient estimate.
- **Step / iteration:** one optimizer update.
- **Epoch:** one pass through the training set, approximately \(N/B\) steps when dataset size is \(N\).

Full-batch gradients are less noisy but expensive. Single-example updates are noisy and hardware-inefficient. Mini-batches are the usual compromise.

### Optimizer comparison

| Optimizer | Core idea | Useful when | Main caution |
|---|---|---|---|
| SGD | Follow current gradient | Strong baseline; simple dynamics | Learning rate often needs tuning |
| SGD + momentum | Accumulate a velocity | Damp zig-zagging; accelerate consistent directions | Adds momentum state and coefficient |
| Adam | Adaptive update from first and second moment estimates | Fast practical baseline; sparse/noisy gradients | Defaults are not universally optimal |
| AdamW | Adam-style update with decoupled weight decay | Common when weight decay is desired with Adam | Weight decay still needs tuning |

Adam estimates lower-order gradient moments and adapts per-parameter steps: [Kingma and Ba (2014)](https://arxiv.org/abs/1412.6980). AdamW separates weight decay from the gradient-based update; for adaptive optimizers, ordinary L2 regularization and weight decay are not generally equivalent: [Loshchilov and Hutter (2017)](https://arxiv.org/abs/1711.05101).

No optimizer is “best” independent of model, data, schedule, batch size, and evaluation budget.

---

## 8. Initialization and gradient health

Initialization is not random decoration. It chooses the scale and symmetry of the signal at step zero.

### Why all-zero weights fail in hidden layers

If all neurons in one hidden layer start with identical weights and biases, they receive identical gradients and remain identical. Width is wasted because the neurons cannot break symmetry.

A useful nuance: a zero bias is usually fine when the weights are independently randomized. The symmetry problem is caused by identical units, not by the number zero itself.

### Variance-aware initialization

If activations or gradients grow or shrink badly at every layer, deep networks become difficult to optimize.

- **Xavier/Glorot initialization** scales weights using fan-in and fan-out and is commonly associated with tanh-like or linear activations. The original analysis connects learning difficulty to saturation and singular values of layer Jacobians: [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html).
- **He/Kaiming initialization** accounts for rectifier behavior and is a natural starting point for ReLU-family networks: [He et al. (2015)](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html).

These are principled starting points, not guarantees.

### Diagnose gradient problems with measurements

Inspect per layer:

- activation mean, standard deviation, and fraction of zeros;
- gradient norm and parameter norm;
- update-to-parameter ratio;
- non-finite values;
- whether learning differs between the first and last layers.

If every ReLU output is zero, its upstream gradient can be zero. If norms grow rapidly with depth, check initialization, learning rate, input scaling, normalization, and precision.

---

## 9. Generalization and regularization

Training loss measures fit on training examples. Generalization asks how the learned function behaves on unseen data drawn from the intended distribution.

Do not define overfitting as “training loss became zero.” A tiny clean dataset may be memorized legitimately, and a model can overfit even with nonzero training loss. Diagnose with held-out performance and the train–validation gap.

| Pattern | Likely interpretation | Next check |
|---|---|---|
| Train poor, validation poor | Underfitting, optimization failure, or bad data | Capacity, learning rate, labels, features |
| Train strong, validation weak | Overfitting or distribution mismatch | Split quality, leakage, regularization, more representative data |
| Both strong | Promising, not deployment proof | Robustness, calibration, latency, drift, slices |
| Validation suspiciously better | Leakage, easier validation set, train-only augmentation, or noise | Audit pipeline and evaluation mode |

![Training and validation loss curves contrasting healthy learning, underfitting, and overfitting](assets/train-validation-curves.svg)

*Figure: overfitting is diagnosed from held-out behavior and a widening gap, not from low training loss alone.*

Regularization options include:

- weight decay;
- dropout;
- early stopping;
- data augmentation where semantics permit;
- smaller capacity;
- more or better data.

Dropout randomly removes units and their connections during training to reduce co-adaptation: [Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html). It behaves differently during training and evaluation, so mode switching matters.

Batch normalization normalizes using mini-batch statistics during training and maintains running statistics for evaluation. It can improve optimization, but avoid treating the original “internal covariate shift” story as the only accepted explanation. See the original [Batch Normalization paper](https://proceedings.mlr.press/v37/ioffe15.html).

---

## 10. PyTorch mapping

A minimal binary classifier:

```python
import torch
from torch import nn

class BinaryMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, 1),  # raw logit
        )

    def forward(self, x):
        return self.net(x)

model = BinaryMLP(d_in=2, d_hidden=8)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for x, y in train_loader:
    y = y.float().view(-1, 1)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = loss_fn(logits, y)
    loss.backward()
    optimizer.step()
```

Why the order matters:

1. `zero_grad` removes gradients left from the prior step because PyTorch accumulates them by default.
2. `model(x)` runs the forward pass.
3. `loss_fn` creates one scalar objective.
4. `backward` populates parameter gradients.
5. `step` updates parameters.

### Evaluation mode and gradient mode are different switches

```python
model.eval()
with torch.no_grad():
    logits = model(x_val)
    probabilities = torch.sigmoid(logits)
```

- `model.eval()` changes modules such as dropout and batch normalization.
- `torch.no_grad()` prevents gradient recording and saves memory.
- One does not imply the other.

`nn.Linear` follows an input shape `(*, H_in)` and output shape `(*, H_out)` contract; see the stable [PyTorch `Linear` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html). The official [optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) shows the standard training-loop responsibilities.

---

## 11. Debugging: overfit one tiny batch first

Before tuning a full run, make the model memorize one tiny, fixed batch with augmentation and shuffling disabled. This isolates the mechanics from generalization.

**Coaching-centre intuition:** if a student cannot solve the exact five questions they just practised, buying fifty more mock tests will not fix the immediate problem. First verify the answer key, method, and feedback loop.

```mermaid
flowchart TD
    A["Loss does not fall"] --> B["1. Inspect raw examples and labels"]
    B --> C["2. Assert shapes, dtypes, ranges, devices"]
    C --> D["3. Check logits, target, loss contract"]
    D --> E["4. Overfit one tiny fixed batch"]
    E --> F["5. Inspect graph and gradients"]
    F --> G["6. Verify optimizer actually updates"]
    G --> H["7. Sweep learning rate / initialization"]
    H --> I["8. Return to full data and generalization"]
```

### A practical failure table

| Symptom | Likely causes | Direct checks |
|---|---|---|
| Loss exactly flat | detached graph, no update, wrong labels, saturated/dead path | `grad is None`, parameter delta, label samples |
| Loss noisy but not trending | learning rate, batch variance, scaling, weak signal | smoothed curve, LR sweep, input statistics |
| Loss becomes NaN/Inf | exploding values, invalid log/division, excessive LR, bad data | first non-finite tensor, anomaly detection, gradient norms |
| Accuracy stuck at chance | class mapping, loss/head mismatch, imbalance, constant predictions | confusion matrix, logits histogram, baseline |
| Tiny batch cannot be memorized | implementation or capacity problem | disable regularization; simplify to smallest case |
| Tiny batch memorized, validation poor | generalization, split, leakage, shift | audit split and slices; regularize; collect data |

### Three invariants worth asserting

```python
assert logits.shape == targets.shape
assert torch.isfinite(logits).all()
assert torch.isfinite(loss)

loss.backward()

for name, p in model.named_parameters():
    if p.requires_grad:
        assert p.grad is not None, f"missing gradient: {name}"
        assert torch.isfinite(p.grad).all(), f"bad gradient: {name}"
```

For multiclass `CrossEntropyLoss`, the logits and targets intentionally have different ranks—`[B,C]` and `[B]`—so assertions must follow the chosen loss contract rather than a universal same-shape rule.

---

## 12. Fair ablations

An ablation asks what happens when one factor changes. It is only informative if competing explanations are controlled.

For “activation A versus activation B”:

1. keep the data split and preprocessing fixed;
2. keep architecture and parameter budget comparable;
3. use the same initial weights where shapes permit;
4. keep batch order, number of examples or steps, and evaluation protocol fixed;
5. change only the activation;
6. run multiple seeds when stochastic variation matters;
7. report uncertainty and cost, not only the best score.

**Desi intuition — cricket bat trial.** If one bat is tested on a wet pitch against spin and another on a dry pitch against pace, the score does not isolate the bat. Same pitch, bowler, balls, and batter; then change the bat.

A fair comparison may track:

- validation metric;
- training time and peak memory;
- convergence speed;
- gradient or activation health;
- mean and spread across seeds.

“Same epochs” is not always the same compute: batch size, dataset size, sequence length, and hardware utilization can change the number or cost of updates. State the actual budget.

---

## 13. Minimal from-scratch NumPy skeleton

This skeleton makes the data flow visible. It omits production concerns and uses full-batch training for clarity.

```python
import numpy as np

X = np.array([[0., 0.],
              [0., 1.],
              [1., 0.],
              [1., 1.]])
Y = np.array([[0.], [1.], [1.], [0.]])

rng = np.random.default_rng(7)
W1 = rng.normal(0, np.sqrt(2 / 2), size=(2, 4))
b1 = np.zeros((1, 4))
W2 = rng.normal(0, np.sqrt(2 / 4), size=(4, 1))
b2 = np.zeros((1, 1))

def relu(z):
    return np.maximum(z, 0.0)

def sigmoid(z):
    """Stable sigmoid for both positive and negative inputs."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out

lr = 0.05

for _ in range(5000):
    # Forward
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    Z2 = A1 @ W2 + b2
    P = sigmoid(Z2)

    # Backward for mean sigmoid + BCE
    B = X.shape[0]
    dZ2 = (P - Y) / B
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)

    # Use the same forward-pass W2 before any update
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (Z1 > 0)
    dW1 = X.T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2
```

The code is useful because each line maps to the equations. It is not evidence that one learning rate, hidden width, seed, or optimizer is universally correct.

---

## 14. Interview-ready mental model

When asked to explain neural-network training, walk through this chain:

\[
\text{inputs}
\rightarrow
\text{affine transform}
\rightarrow
\text{nonlinearity}
\rightarrow
\text{logits}
\rightarrow
\text{fused loss}
\rightarrow
\text{backprop gradients}
\rightarrow
\text{optimizer update}
\rightarrow
\text{held-out evaluation}.
\]

Then add three engineering checks:

1. Does every tensor obey the intended shape, dtype, and device contract?
2. Can the model overfit one tiny batch?
3. Was the comparison controlled fairly?

### Ten high-recall facts

1. A dense layer is `XW + b`; verify the inner dimensions before coding.
2. Stacked affine maps collapse to one affine map.
3. Nonlinear activations create new representation capacity.
4. Two hidden ReLU units can represent XOR on binary inputs.
5. Capacity does not guarantee optimization success.
6. Training losses usually consume raw logits, not rounded probabilities.
7. Backprop computes gradients; the optimizer applies updates.
8. All gradients in one step must use one parameter snapshot.
9. ReLU helps but does not make vanishing or exploding gradients impossible.
10. A tiny-batch memorization test is the fastest checkpoint for training mechanics.

## Primary references

- [Rumelhart, Hinton, and Williams — Learning representations by back-propagating errors (1986)](https://www.nature.com/articles/323533a0)
- [Glorot and Bengio — Understanding the difficulty of training deep feedforward neural networks (2010)](https://proceedings.mlr.press/v9/glorot10a.html)
- [He et al. — Delving Deep into Rectifiers (2015)](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html)
- [Kingma and Ba — Adam (2014)](https://arxiv.org/abs/1412.6980)
- [Loshchilov and Hutter — Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101)
- [PyTorch stable documentation](https://docs.pytorch.org/docs/stable/index.html)

## Further learning

- [3Blue1Brown — Neural networks](https://www.3blue1brown.com/topics/neural-networks) for geometric intuition.
- [Michael Nielsen — Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) for an open, derivation-led treatment.
- [Stanford CS231n — Neural Networks, Part 1](https://cs231n.github.io/neural-networks-1/) for concise neuron, activation, architecture, and representational-power notes.
- [TensorFlow Playground](https://playground.tensorflow.org/) for an interactive view of hidden features and decision boundaries.

---

[Previous: Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](neural-networks-from-scratch-lab.ipynb) · [Interview guide](neural-networks-from-scratch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Text representations](../03-text-representations-to-attention/README.md)

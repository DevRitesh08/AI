# Neural Networks From Scratch: Interview Questions and Answers

This set focuses on questions that test whether I understand the computation beneath a neural-network framework: shapes, forward propagation, activation/loss pairing, backpropagation, initialization, optimization, and debugging.

---

## 1. What exactly does an artificial neuron compute?

### Technical answer

A neuron computes an affine transformation followed by an optional activation:

\[
z=w^\top x+b,\qquad a=\phi(z)
\]

Weights determine how each feature contributes. Bias shifts the response and allows a linear boundary that is not forced through the origin. The activation determines whether the neuron participates in a nonlinear mapping.

### Layman's answer

Weights are volume knobs, bias sets the baseline, and the activation controls what signal leaves the neuron.

---

## 2. For a \(2\rightarrow4\rightarrow1\) network, what are the tensor shapes and parameter count?

### Technical answer

Using examples as rows and batch size 4:

- \(X:[4,2]\)
- \(W_1:[2,4]\), \(b_1:[1,4]\)
- \(Z_1,A_1:[4,4]\)
- \(W_2:[4,1]\), \(b_2:[1,1]\)
- \(Z_2,A_2:[4,1]\)

The count is:

\[
2\cdot4+4+4\cdot1+1=17
\]

NumPy commonly stores a dense weight matrix as `[in,out]`. PyTorch’s `nn.Linear` stores it as `[out,in]` and evaluates \(xW^\top+b\).

### Layman's answer

Every connection gets one weight and every destination neuron gets one bias.

---

## 3. Walk through forward propagation. Why cache intermediate values?

### Technical answer

For a one-hidden-layer network:

\[
Z_1=XW_1+b_1,\quad A_1=\phi(Z_1)
\]

\[
Z_2=A_1W_2+b_2,\quad \hat Y=g(Z_2)
\]

The forward pass only evaluates the current model. It does not update parameters. \(Z\) and \(A\) tensors are cached because the backward pass needs them to evaluate local derivatives.

### Layman's answer

The forward pass builds the answer, and the cache keeps the receipts needed to retrace how it was built.

---

## 4. Why do hidden layers need nonlinear activation functions?

### Technical answer

Two affine layers collapse:

\[
W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)
\]

Therefore, any number of purely affine layers is equivalent to one affine layer. Nonlinear activations prevent this collapse and let the network create nonlinear decision regions.

Universal approximation is an existence theorem under conditions. It does not guarantee easy training, a compact network, or good generalization.

### Layman's answer

Stacking rulers still draws straight lines; nonlinear activations let the network bend the drawing.

---

## 5. Why can’t one linear neuron solve XOR?

### Technical answer

XOR’s positive points occupy opposite corners of the input square. No single hyperplane separates them from the two negative corners. A nonlinear hidden layer transforms the input into features that an output unit can separate.

Two suitable nonlinear hidden units are sufficient for the four XOR points. If a two-unit model fails, that can be an optimization, initialization, learning-rate, or training-duration problem rather than a capacity proof.

### Layman's answer

XOR cannot be split with one straight cut; the hidden layer reshapes the space before the final cut.

---

## 6. Why shouldn’t all hidden weights be initialized to zero?

### Technical answer

Hidden neurons with identical weights produce identical activations and receive identical gradients. They remain copies and waste width. Random weights break this symmetry. Biases may start at zero because distinct weights already distinguish the neurons.

Xavier/Glorot initialization is commonly paired with tanh-like activations. He/Kaiming initialization uses variance near \(2/\text{fan-in}\) for ReLU-family activations.

### Layman's answer

Hidden neurons need different starting viewpoints; otherwise every neuron learns the same feature.

---

## 7. Compare sigmoid, tanh, ReLU, and leaky ReLU.

### Technical answer

- **Sigmoid:** range \((0,1)\), useful for binary probabilities, but saturates and is not zero-centered.
- **Tanh:** range \((-1,1)\), zero-centered, but still saturates.
- **ReLU:** \(\max(0,z)\), cheap and non-saturating on the positive side, but has zero negative-side gradient.
- **Leaky ReLU:** keeps a small negative slope, reducing permanently inactive units.

Activation choice affects representation and gradient flow; it is not cosmetic.

### Layman's answer

Sigmoid squeezes, tanh squeezes around zero, ReLU cuts negatives off, and leaky ReLU leaves negatives a small route through.

---

## 8. Does ReLU completely solve the vanishing-gradient problem?

### Technical answer

No. Sigmoid contributes to vanishing gradients because its derivative is at most \(0.25\) and approaches zero in saturation. ReLU avoids positive-side saturation because its derivative is 1 for positive inputs.

The complete gradient also contains products of weight matrices and activation gates. Inactive ReLUs have zero derivative, and poor initialization can still shrink or amplify gradients. ReLU reduces one important cause; it does not guarantee gradient preservation.

### Layman's answer

ReLU keeps one signal path open but completely closes another, and the weights between layers can still weaken the message.

---

## 9. How do you choose an output activation?

### Technical answer

- Regression: linear output.
- Binary classification: one sigmoid probability, or preferably one raw logit passed to a fused BCE-with-logits loss.
- Mutually exclusive multiclass classification: softmax conceptually, usually fused with cross-entropy.
- Multi-label classification: one independent sigmoid per label.

Hidden activation and output activation solve different problems.

### Layman's answer

Match the output to the answer type: a number, one yes/no, one-of-many, or several independent yes/no decisions.

---

## 10. When should you use MSE versus cross-entropy?

### Technical answer

MSE measures squared numeric error and naturally fits regression. Binary cross-entropy matches a Bernoulli target and strongly penalizes confidently wrong probabilities. With sigmoid plus BCE, the derivative with respect to the output logit simplifies to \(p-y\).

MSE is not incapable of classification; a toy XOR network can learn with it. It is usually a weaker statistical and gradient match than cross-entropy. Treating raw class IDs as regression targets is especially wrong because numeric distance between class IDs has no class meaning.

### Layman's answer

MSE asks how far a number was from the target; cross-entropy asks how much probability the model gave the correct class.

---

## 11. Explain backpropagation without calling it “magic.”

### Technical answer

Backpropagation is reverse-mode automatic differentiation. It starts with the derivative of the scalar loss and moves backward through the computational graph. At each operation it combines the upstream gradient with the operation’s local derivative. When paths branch, gradient contributions add.

It computes gradients such as \(\partial\mathcal L/\partial W_l\). It does not choose the model or update the weights.

### Layman's answer

Backprop traces the final error backward through every calculation and assigns each earlier value its share of sensitivity.

---

## 12. Derive backpropagation for a tanh hidden layer with sigmoid plus BCE output.

### Technical answer

Given:

\[
Z_1=XW_1+b_1,\quad A_1=\tanh(Z_1)
\]

\[
Z_2=A_1W_2+b_2,\quad A_2=\sigma(Z_2)
\]

the gradients are:

\[
dZ_2=(A_2-Y)/m
\]

\[
dW_2=A_1^\top dZ_2,\quad db_2=\sum_i dZ_{2,i}
\]

\[
dA_1=dZ_2W_2^\top
\]

\[
dZ_1=dA_1\odot(1-A_1^2)
\]

\[
dW_1=X^\top dZ_1,\quad db_1=\sum_i dZ_{1,i}
\]

Every gradient must use the same forward-pass parameter snapshot. Update only after all gradients have been calculated.

### Layman's answer

Start with output error, pass it through the output weights, then through the hidden activation slope, collecting each weight’s gradient on the way.

---

## 13. What is the difference between a loss, backpropagation, and gradient descent?

### Technical answer

The loss defines what wrong means. Backpropagation computes the gradient of that loss with respect to parameters. Gradient descent or another optimizer uses the gradients to update parameters:

\[
\theta\leftarrow\theta-\eta\nabla_\theta\mathcal L
\]

Conflating these hides which part is responsible when training fails.

### Layman's answer

Loss gives the score, backprop gives directions, and the optimizer takes the step.

---

## 14. What happens when the learning rate is too high or too low?

### Technical answer

A rate that is too high can overshoot minima, oscillate, diverge, or push sigmoid units into saturation. A rate that is too low may move in the correct direction but take impractically many steps.

Scaling the loss or omitting a constant derivative factor also scales the gradient, which changes the effective learning rate.

### Layman's answer

Tiny steps take forever; giant steps jump across the valley.

---

## 15. Explain full-batch GD, SGD, mini-batch GD, epochs, and iterations.

### Technical answer

Full-batch gradient descent uses all examples per update. Strict SGD uses one example. Mini-batch SGD uses \(B\) examples and balances noisy frequent updates with efficient matrix operations.

An iteration is one parameter update. An epoch is one pass through all \(N\) examples, so iterations per epoch are about \(\lceil N/B\rceil\). When all four XOR examples form one batch, every update is also one epoch.

### Layman's answer

A batch is one handful, an iteration learns from that handful, and an epoch finishes the full deck.

---

## 16. How do SGD, momentum, RMSprop, and Adam differ?

### Technical answer

SGD uses the current gradient. Momentum tracks a running direction. RMSprop tracks squared-gradient scale and normalizes parameter steps. Adam combines bias-corrected first- and second-moment estimates.

Adam still has a global learning rate and does not guarantee faster convergence or better generalization. A fair optimizer comparison keeps architecture, loss, data order, initialization, and training budget controlled.

### Layman's answer

SGD follows today’s slope, momentum remembers direction, RMSprop remembers scale, and Adam remembers both.

---

## 17. Why do PyTorch training loops call `zero_grad()`, `backward()`, and `step()`?

### Technical answer

`zero_grad()` clears gradients because PyTorch accumulates into `.grad` by default. `loss.backward()` traverses the recorded graph and computes gradients. `optimizer.step()` reads those gradients and updates parameters.

`torch.no_grad()` disables gradient recording for inference. `model.eval()` is separate: it switches train/evaluation behavior for modules such as dropout and batch normalization.

### Layman's answer

Erase the old scorecard, calculate today’s corrections, then apply them.

---

## 18. How do you diagnose underfitting and overfitting?

### Technical answer

Underfitting usually shows poor training and validation performance. Overfitting shows improving training performance while validation performance stalls or worsens.

Underfitting may require more capacity, more training, or an optimization fix. Overfitting mitigations include weight decay, dropout, early stopping, and valid data augmentation. Near-zero training loss by itself is not evidence of overfitting; the held-out gap is.

### Layman's answer

Underfitting never learned the lesson; overfitting memorized the practice sheet.

---

## 19. Your XOR network is not learning. How do you debug it?

### Technical answer

I would check in this order:

1. labels, tensor orientation, shapes, and bias broadcasting;
2. initial logits, probabilities, and loss;
3. whether the loss derivative matches the declared loss;
4. gradient existence, magnitude, finiteness, and sign;
5. whether parameters actually change;
6. random symmetry-breaking initialization;
7. learning rate, seed, and number of steps;
8. agreement with finite-difference gradients;
9. agreement with the equivalent PyTorch model.

I would not infer insufficient capacity from one failed two-hidden-unit run, because two hidden units can represent XOR.

### Layman's answer

Debug in order: data, forward values, gradients, updates, then hyperparameters.

---

## 20. How do you verify that a manual backpropagation implementation is correct?

### Technical answer

Use central finite differences on a tiny deterministic network:

\[
g_i^{num}=
\frac{\mathcal L(\theta_i+\epsilon)-\mathcal L(\theta_i-\epsilon)}
{2\epsilon}
\]

Compare \(g^{num}\) with the analytic gradient using relative error. Use double precision, a small network, no dropout, fixed data, and an \(\epsilon\) that is small but not dominated by floating-point cancellation.

Also compare manual predictions, loss, and updates with an autodiff implementation using identical parameters. Compute every analytic gradient before mutating any parameter.

### Layman's answer

Nudge each knob slightly and check that the measured loss change agrees with the derivative your code predicted.

---

## Rapid-recall table

| Prompt | Anchor |
|---|---|
| Neuron | Affine transformation plus activation |
| Bias | Shifts the boundary away from the origin |
| Linear layers | Collapse without nonlinear activations |
| XOR | Not linearly separable |
| Parameter count | Connections plus one bias per destination |
| Forward pass | Evaluate and cache |
| Loss | Defines wrong |
| Backprop | Computes gradients |
| Optimizer | Applies parameter updates |
| ReLU | Positive derivative 1, negative derivative 0 |
| BCE with logits | Stable binary classification pairing |
| Zero weights | Hidden-unit symmetry |
| Learning rate | Step size, still required by Adam |
| Epoch | One pass through the dataset |
| `zero_grad()` | Gradients accumulate by default |
| Overfitting | Train improves while validation degrades |
| Gradient check | Analytic derivative versus finite difference |

## Question-selection and fact-check references

- [Neural-network interview questions](https://www.coursera.org/articles/neural-network-interview-questions)
- [ML Interviews: Training neural networks](https://huyenchip.com/ml-interviews-book/contents/8.3-training-neural-networks.html)
- [Backpropagation from scratch interview prompt](https://prachub.com/interview-questions/implement-and-derive-backprop-from-scratch)
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/main/notes/autograd.html)
- [PyTorch BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- [Rumelhart, Hinton, and Williams: Back-propagating errors](https://doi.org/10.1038/323533a0)
- [Glorot and Bengio: Xavier initialization](https://proceedings.mlr.press/v9/glorot10a)
- [He et al.: Rectifiers and initialization](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html)
- [Kingma and Ba: Adam](https://arxiv.org/abs/1412.6980)

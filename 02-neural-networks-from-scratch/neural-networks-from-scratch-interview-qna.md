# Neural Networks from Scratch — Interview Q&A

[Module guide](README.md) · [Canonical notes](neural-networks-from-scratch-notes.md) · [Companion lab](neural-networks-from-scratch-lab.ipynb)

Use this file for active recall. Give the **Short answer** first, then expand only when the interviewer asks. The **Build the answer** section contains the technical spine; the other two views make it easier to remember without weakening the explanation.

---

## 1. What does a neuron compute?

**Short answer:** A neuron computes an affine transformation followed by an optional nonlinear activation: \(z=x^\top w+b\), then \(a=\phi(z)\). The weights scale input evidence, the bias shifts the threshold, and the activation changes the representation.

**Build the answer:** For \(x,w\in\mathbb{R}^{D}\), the dot product produces one scalar. A dense layer vectorizes many neurons as \(Z=XW+b\). The word “linear layer” in libraries usually includes a bias, so mathematically it is affine. An output neuron may omit an activation during training when a fused logits loss supplies the appropriate transformation internally.

**Layman's answer:** It is a scorecard: multiply each signal by its importance, add the scores, add a baseline, and pass the result through a response rule.

**Desi hook:** A kirana owner can combine stock left, recent sales, festival demand, and delivery delay into one reorder score.

---

## 2. Derive the shapes and parameter count of a dense layer.

**Short answer:** If \(X\) is \([B,D_{\text{in}}]\) and the layer has \(D_{\text{out}}\) units, then \(W\) is \([D_{\text{in}},D_{\text{out}}]\), \(b\) is \([D_{\text{out}}]\), and \(Z=XW+b\) is \([B,D_{\text{out}}]\). The parameter count is \(D_{\text{in}}D_{\text{out}}+D_{\text{out}}\).

**Build the answer:** Matrix multiplication requires the inner dimensions to match:

\[
[B,D_{\text{in}}]\,[D_{\text{in}},D_{\text{out}}]
=
[B,D_{\text{out}}].
\]

The bias broadcasts across the batch dimension. For a 128-to-64 layer, the count is \(128\times64+64=8{,}256\). Batch size changes activation memory and compute, but not the layer's parameter count.

**Layman's answer:** Each output unit needs one adjustable connection from every input plus one personal baseline knob.

**Desi hook:** If 11 cricket-player features feed 3 selection scores, the layer needs \(11\times3\) connections and 3 baselines; the number of players in today's batch adds no new knobs.

---

## 3. Why is the bias term needed?

**Short answer:** The bias lets a neuron shift its activation or decision boundary instead of forcing it through the origin. It plays the role of an intercept.

**Build the answer:** A linear decision boundary without bias is \(w^\top x=0\), which must pass through the origin. With bias it becomes \(w^\top x+b=0\), allowing translation. Biases also let a neuron activate even when all inputs are zero. A zero bias initialization is usually safe if weights differ across neurons; “never initialize anything to zero” is an incorrect overgeneralization.

**Layman's answer:** Weights decide how strongly evidence matters; the bias decides the starting position before any evidence arrives.

**Desi hook:** A delivery charge can have a fixed base fare plus a distance-dependent amount—the base fare is the bias.

---

## 4. Why do neural networks need nonlinear activations?

**Short answer:** Without nonlinear activations, any stack of affine layers collapses into one affine layer, so depth adds parameterization but no new function class.

**Build the answer:** For two layers,

\[
(XW_1+b_1)W_2+b_2
=
X(W_1W_2)+(b_1W_2+b_2).
\]

The right-hand side is another affine map. Inserting \(A_1=\phi(XW_1+b_1)\) prevents that algebraic collapse and lets the network build piecewise or curved decision regions. Nonlinearity is therefore about representation capacity, not just training speed.

**Layman's answer:** Stacking only straight rulers still draws a straight line; a bend between rulers lets the path change shape.

**Desi hook:** Multiple flat fare multipliers still reduce to one formula; a rule such as “festival surcharge only after demand crosses a threshold” introduces a genuine bend.

---

## 5. Why can a single linear classifier not solve XOR, and how can two ReLU units do it?

**Short answer:** XOR is not linearly separable, but two hidden ReLU features can represent it on binary inputs. Let \(h_1=\operatorname{ReLU}(x_1-x_2)\), \(h_2=\operatorname{ReLU}(x_2-x_1)\), and output \(h_1+h_2\); the results are \(0,1,1,0\).

**Build the answer:** The positive XOR points \((0,1)\) and \((1,0)\) lie on opposite corners from the negative points \((0,0)\) and \((1,1)\), so no single line separates the classes. The first hidden unit activates only when \(x_1>x_2\); the second activates only when \(x_2>x_1\). Their sum is therefore 1 exactly when the binary inputs differ. This proves **representational sufficiency** for the four binary inputs. It does not guarantee that a particular initialization and optimizer will discover those weights.

**Layman's answer:** One boundary cannot group opposite corners, so the hidden layer redraws the map into features that one final line can read.

**Desi hook:** Think of two staircase switches: one feature detects “left differs from right,” the other detects “right differs from left”; either mismatch turns the light on.

---

## 6. How do you choose among ReLU, sigmoid, tanh, Leaky ReLU, and GELU?

**Short answer:** Use the activation whose range and gradient behavior fit the layer's role. ReLU-family or GELU activations are common in hidden layers; sigmoid is useful for independent binary probabilities; tanh is bounded and zero-centered but saturates.

**Build the answer:** ReLU is cheap and has derivative 1 for positive inputs, but negative units can become inactive. Leaky ReLU keeps a small negative slope. Sigmoid maps to \((0,1)\), yet its derivative becomes tiny in saturated regions. Tanh maps to \((-1,1)\) and is zero-centered, but also saturates. GELU is smooth and widely used in modern deep architectures. Activation choice interacts with initialization, normalization, depth, and task; it is not a leaderboard independent of context.

**Layman's answer:** Different gates respond differently: hard cutoff, small leak, smooth squeeze, or bounded response. Pick the gate that matches where it is used.

**Desi hook:** A metro gate, a dimmer switch, and a pressure cooker valve all control flow, but their response curves serve different jobs.

---

## 7. What is a logit, and when should it become a probability?

**Short answer:** A logit is an unconstrained raw model score. During training, fused classification losses usually consume logits directly; convert them to probabilities only for interpretation, thresholds, metrics, or serving.

**Build the answer:** Apply sigmoid to one or many independent binary logits and softmax across mutually exclusive class logits. For a hard multiclass prediction, `argmax(logits)` equals `argmax(softmax(logits))`, so softmax is unnecessary. A logit of zero maps to binary probability 0.5; larger positive and negative logits indicate stronger evidence for and against the positive class.

**Layman's answer:** The model first writes raw marks. A probability conversion turns those marks into percentages people can interpret.

**Desi hook:** Raw exam scores become percentile-like outputs only after a conversion rule; do not confuse the marks with the final reported scale.

---

## 8. How do you pair an output layer, target tensor, and loss?

**Short answer:** Treat them as one contract: regression uses raw values and a regression loss; binary or multilabel classification uses raw logits and `BCEWithLogitsLoss`; single-label multiclass classification uses \([B,C]\) logits, \([B]\) integer class indices, and `CrossEntropyLoss`.

**Build the answer:**

| Task | Output | Target | Loss |
|---|---|---|---|
| Regression | `[B,K]` float values | `[B,K]` floats | MSE/MAE/task loss |
| Binary | `[B]` or `[B,1]` logits | matching 0/1 floats | `BCEWithLogitsLoss` |
| Multilabel | `[B,C]` logits | `[B,C]` multi-hot floats | `BCEWithLogitsLoss` |
| Single-label multiclass | `[B,C]` logits | `[B]` class indices, usually `long` | `CrossEntropyLoss` |

A shape that broadcasts without error can still express the wrong learning problem. Verify shapes, dtype, reduction, label encoding, and class semantics. PyTorch documents both the [binary fused loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) and [multiclass cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).

**Layman's answer:** The answer format, answer key, and marking scheme must agree.

**Desi hook:** You cannot grade a multiple-choice OMR sheet with the rubric for a 10-mark essay even if both contain numbers.

---

## 9. Why are fused logits losses more numerically stable?

**Short answer:** They combine the probability transform and loss algebra before floating-point rounding creates extreme zeros or ones. This avoids unstable operations such as separately computing sigmoid and then taking \(\log(1-p)\) or \(\log(p)\).

**Build the answer:** For binary classification, a stable per-example form is

\[
\ell(z,y)=\max(z,0)-zy+\log(1+e^{-|z|}).
\]

It is mathematically equivalent to sigmoid followed by binary cross-entropy but remains stable for large-magnitude logits. Therefore, pass raw logits to `BCEWithLogitsLoss` and do not apply sigmoid first. Likewise, ordinary class-index `CrossEntropyLoss` consumes raw class logits; do not softmax them first.

**Layman's answer:** Instead of converting a huge number into a rounded percentage and then taking a fragile logarithm, the fused calculation rearranges the same math into safer arithmetic.

**Desi hook:** Add a long grocery bill using sensible subtotals instead of rounding every item to the nearest hundred first.

---

## 10. What happens during a forward pass, and what should be cached for backpropagation?

**Short answer:** The forward pass applies each layer in order to produce logits and loss. Backprop needs relevant inputs and pre-activations from that same pass, such as \(X\), \(Z_1\), and \(A_1\).

**Build the answer:** For a two-layer MLP,

\[
Z_1=XW_1+b_1,\quad
A_1=\phi(Z_1),\quad
Z_2=A_1W_2+b_2.
\]

\(X\) is needed for \(dW_1\), \(A_1\) for \(dW_2\), and \(Z_1\) for \(\phi'(Z_1)\). Autograd frameworks retain the graph and saved tensors needed by backward. In manual implementations, forgetting or overwriting a cached tensor is a common bug.

**Layman's answer:** To explain the final answer, keep the intermediate workings—not only the last number.

**Desi hook:** A maths teacher can award step marks only if the student's intermediate calculations are still visible.

---

## 11. What is backpropagation, and how is it different from gradient descent?

**Short answer:** Backpropagation efficiently computes gradients using the chain rule; gradient descent or another optimizer uses those gradients to update parameters. One measures sensitivity, the other chooses the movement.

**Build the answer:** Reverse-mode differentiation starts from a scalar loss and propagates vector–Jacobian products backward through the computation graph. Once gradients exist, SGD applies \(\theta\leftarrow\theta-\eta\nabla_\theta L\); momentum, Adam, and AdamW transform or accumulate gradient information differently. The classic description is [Rumelhart, Hinton, and Williams (1986)](https://www.nature.com/articles/323533a0).

**Layman's answer:** Backprop says which knobs caused how much error. The optimizer decides how far and in what manner to turn them.

**Desi hook:** A CA traces which invoice entries caused a mismatch; the business owner then decides the correction policy.

---

## 12. Derive the backpropagation shapes for a two-layer binary MLP.

**Short answer:** Starting from \(dZ_2=(\sigma(Z_2)-Y)/B\), multiply by transposed activations or weights so every gradient matches its parameter. Compute all gradients before updating anything.

**Build the answer:** With

- \(X:[B,D_{\text{in}}]\),
- \(W_1:[D_{\text{in}},D_h]\),
- \(A_1,Z_1:[B,D_h]\),
- \(W_2:[D_h,1]\),
- \(Z_2,Y:[B,1]\),

the gradients are

\[
\begin{aligned}
dZ_2 &= (\sigma(Z_2)-Y)/B && [B,1],\\
dW_2 &= A_1^\top dZ_2 && [D_h,1],\\
db_2 &= \sum_B dZ_2 && [1],\\
dA_1 &= dZ_2W_2^\top && [B,D_h],\\
dZ_1 &= dA_1\odot\phi'(Z_1) && [B,D_h],\\
dW_1 &= X^\top dZ_1 && [D_{\text{in}},D_h],\\
db_1 &= \sum_B dZ_1 && [D_h].
\end{aligned}
\]

The \(1/B\) factor assumes a mean loss. Do not update \(W_2\) before computing \(dA_1\); otherwise backward uses a different parameter snapshot from forward.

**Layman's answer:** Move backward one operation at a time, and make every correction sheet the same size as the knob it corrects.

**Desi hook:** During bill reconciliation, finish tracing every dependent subtotal before editing the original rate card.

---

## 13. What is automatic differentiation, and how would you verify a custom gradient?

**Short answer:** Automatic differentiation applies exact chain-rule operations to a recorded computation graph. Verify a custom backward rule on a tiny deterministic problem with a centered finite-difference check.

**Build the answer:** For scalar parameter \(\theta\),

\[
g_{\text{num}}
\approx
\frac{L(\theta+\varepsilon)-L(\theta-\varepsilon)}{2\varepsilon}.
\]

Compare it with the analytic or autograd gradient using a relative error, double precision, and a moderate \(\varepsilon\). Finite differences suffer truncation and floating-point error and cost multiple forward passes per parameter, so they are a test, not a training method. PyTorch provides [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html).

**Layman's answer:** Autograd keeps an exact receipt of operations; finite differences nudge one knob slightly and see whether the loss changes by the predicted amount.

**Desi hook:** It is like checking an electricity meter by switching on one known appliance and comparing the measured increase with its rated load.

---

## 14. Why is initialization important, and why do all-zero hidden weights fail?

**Short answer:** Initialization sets initial signal and gradient scales and must break symmetry between hidden units. All-zero hidden weights make same-layer neurons receive identical gradients, so they remain clones.

**Build the answer:** Independent random weights break symmetry; biases may safely start at zero. Xavier/Glorot scaling is a common starting point for linear or tanh-like activations, while He/Kaiming scaling accounts for rectifiers. The goal is not merely “small random values,” but reasonable forward activation and backward gradient variance. See [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html) and [He et al. (2015)](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html).

**Layman's answer:** If every team member starts identically and receives identical feedback, they never specialize.

**Desi hook:** Giving every fielder the same starting position leaves most of the ground uncovered; different starting positions let roles emerge.

---

## 15. What causes vanishing or exploding gradients? Does ReLU solve the problem?

**Short answer:** Gradients repeatedly multiply through layer Jacobians. If typical singular values or gates shrink the signal, gradients vanish; if they amplify it, gradients explode. ReLU helps on its positive branch but does not guarantee either problem disappears.

**Build the answer:** The backward chain contains weight matrices, activation derivatives, and possibly normalization or residual paths. Sigmoid and tanh can contribute tiny derivatives in saturated regions. ReLU contributes 1 for positive inputs but 0 for negative inputs, and weight products can still shrink or grow. Diagnose with per-layer gradient norms, activation statistics, zero fractions, and update-to-parameter ratios. Remedies may include appropriate initialization, normalization, residual paths, learning-rate changes, clipping for explosion, and architecture changes.

**Layman's answer:** Passing a message through many people can make it fade or become exaggerated; a clearer messenger helps but cannot control every handoff.

**Desi hook:** A rumour moving through a long mohalla chain may become whisper-quiet or masala-amplified even if some neighbours repeat it perfectly.

---

## 16. What happens when the learning rate is too high or too low?

**Short answer:** Too high causes overshooting, oscillation, divergence, or NaNs; too low makes progress slow and may look flat. The useful range depends on optimizer, batch size, scale, schedule, and model.

**Build the answer:** The update magnitude is roughly learning rate times the optimizer-transformed gradient. Check the loss curve, gradient norm, parameter norm, and update-to-parameter ratio. A short logarithmic learning-rate sweep is more informative than guessing one decimal. If loss is flat, first verify gradients and parameter changes—an extremely low learning rate is only one possible cause.

**Layman's answer:** Steps that are too large jump past the valley; steps that are too small barely move.

**Desi hook:** Adjusting a scooter handle sharply at speed causes weaving, while microscopic corrections never complete the turn.

---

## 17. Distinguish batch, step, and epoch. Why use mini-batches?

**Short answer:** A batch is the data used for one gradient estimate, a step is one parameter update, and an epoch is roughly one pass through the training set. Mini-batches balance gradient noise, memory, and hardware efficiency.

**Build the answer:** For \(N\) examples and batch size \(B\), one epoch has approximately \(\lceil N/B\rceil\) steps. Full-batch training gives a less noisy gradient but can be expensive and update infrequently. Single-example updates are noisy and often inefficient on accelerators. Mini-batch size can change optimization and generalization, so comparisons should match examples, steps, or compute—not rely on the word “epoch” alone.

**Layman's answer:** Read a few answer sheets, update your teaching method, then take the next bundle; an epoch means you have seen the whole stack once.

**Desi hook:** A chai stall restocks after small waves of customers instead of after every cup or only once at closing time.

---

## 18. Compare SGD, momentum, Adam, and AdamW.

**Short answer:** SGD follows the current gradient; momentum accumulates a velocity; Adam adapts per-parameter updates from first and second gradient moments; AdamW adds decoupled weight decay to Adam-style optimization.

**Build the answer:** SGD is a strong, transparent baseline but can zig-zag in narrow valleys. Momentum smooths noisy directions and accelerates consistent movement. Adam often reaches a useful solution quickly and handles differing gradient scales, but its defaults are not universally optimal. AdamW is often preferred when applying weight decay with Adam because decay is separated from the adaptive gradient calculation. Adam is described in [Kingma and Ba (2014)](https://arxiv.org/abs/1412.6980); AdamW in [Loshchilov and Hutter (2017)](https://arxiv.org/abs/1711.05101).

**Layman's answer:** One walker follows today's slope, one remembers recent direction, and one also adjusts step size separately for each dimension.

**Desi hook:** Navigating a crowded bazaar may use the current opening, recent walking momentum, and lane-specific caution; no single strategy wins on every street.

---

## 19. Is L2 regularization the same as weight decay?

**Short answer:** They are equivalent for plain SGD under the usual formulation, but generally not for adaptive optimizers. AdamW explicitly decouples weight decay from the gradient update.

**Build the answer:** L2 regularization adds \(\lambda\|\theta\|_2^2\) to the objective, so its derivative enters the gradient before the optimizer's transformation. Weight decay directly shrinks parameters. With SGD, these can yield the same update after matching constants. With coordinate-wise adaptive scaling, the optimizer transforms the L2 gradient, breaking the equivalence. AdamW restores a direct decay step; the distinction is derived in the [AdamW paper](https://arxiv.org/abs/1711.05101).

**Layman's answer:** One method adds a “large knob” penalty to the score before deciding movement; the other directly turns every knob slightly toward zero.

**Desi hook:** A bank can account for a fee inside the interest calculation or deduct it separately; identical-looking charges need not produce the same balance under a complex formula.

---

## 20. What is overfitting, and how would you improve generalization?

**Short answer:** Overfitting means the learned function performs much better on training data than on representative unseen data. Diagnose with held-out metrics and slices, then address data, capacity, regularization, or distribution mismatch.

**Build the answer:** Low or even zero training loss alone is not the definition. First audit leakage and split quality. Possible interventions include more representative data, valid augmentation, weight decay, dropout, early stopping, smaller capacity, and better task-aligned evaluation. Dropout randomly removes units during training and must be disabled for evaluation; see [Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html). Strong train and validation scores still do not prove production readiness—check calibration, robustness, latency, drift, and important subgroups.

**Layman's answer:** Memorizing solved questions is not the same as learning the method for a new paper.

**Desi hook:** A coaching student who tops the practised worksheet but struggles on an unseen mock has learned the sheet more than the concept.

---

## 21. Explain the correct PyTorch training-loop order.

**Short answer:** Set training mode, clear old gradients, run the forward pass, compute a scalar loss, call `backward()`, and then call `optimizer.step()`.

**Build the answer:**

```python
model.train()
optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = loss_fn(logits, y)
loss.backward()
optimizer.step()
```

PyTorch accumulates gradients by default, so failing to clear them unintentionally sums across steps. Calling `step` before `backward` uses stale or absent gradients. Detaching logits, converting the loss to a Python number before backward, or placing the forward pass inside `no_grad` breaks the graph. The official [optimization tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) demonstrates these responsibilities.

**Layman's answer:** Erase yesterday's correction marks, solve today's batch, calculate the error, trace responsibility, then change the knobs.

**Desi hook:** A shop ledger must close the previous day's adjustment before today's entries drive a new stock order.

---

## 22. What is the difference between `model.eval()` and `torch.no_grad()`?

**Short answer:** `model.eval()` changes the behavior of stateful modules such as dropout and batch normalization; `torch.no_grad()` disables gradient recording. Evaluation commonly needs both, but neither implies the other.

**Build the answer:** During evaluation:

```python
model.eval()
with torch.no_grad():
    logits = model(x_val)
```

Dropout stops dropping activations in evaluation mode. Batch normalization uses stored running statistics instead of current-batch statistics. `no_grad` reduces memory and computation when gradients are unnecessary. Conversely, an evaluation-mode model can still build a graph, which is useful for input gradients or interpretability; a training-mode model inside `no_grad` still behaves as training mode for dropout and batch normalization.

**Layman's answer:** One switch changes how the machine behaves; the other stops it from keeping a derivative diary.

**Desi hook:** Closing a classroom for an exam changes student behavior; turning off CCTV recording changes what is stored. They are separate switches.

---

## 23. A network is not learning—or the loss becomes NaN. How do you debug it?

**Short answer:** Inspect data and contracts first, then make the model overfit one tiny fixed batch. If that fails, check logits and loss, graph connectivity, gradients, parameter updates, learning rate, initialization, and the first non-finite tensor.

**Build the answer:** A reliable order is:

1. print raw examples and labels; verify alignment and leakage;
2. assert shapes, dtypes, ranges, and devices;
3. verify the task–logit–target–loss contract;
4. disable augmentation and regularization, then overfit one tiny batch;
5. inspect `grad is None`, gradient norms, activation statistics, and dead units;
6. compare parameters before and after `step`;
7. locate the first NaN/Inf, not only the final loss;
8. sweep learning rate and revisit initialization;
9. only after mechanics pass, return to full-data generalization.

A model that cannot memorize a tiny batch usually has a pipeline, graph, update, numerical, or capacity problem. A model that can memorize it but fails validation has moved the investigation toward data and generalization.

**Layman's answer:** First prove the engine can move the car around one small parking lot; only then diagnose highway performance.

**Desi hook:** If a student cannot reproduce five just-solved questions, adding fifty mock papers hides the real issue instead of fixing it.

---

## 24. How would you design a fair ablation?

**Short answer:** Change one factor while holding data, initialization where possible, training budget, and evaluation fixed. Repeat across seeds and report both quality and cost with uncertainty.

**Build the answer:** For comparing two activations, use the same split, preprocessing, architecture, initial weights where shapes permit, batch order, number of examples or optimizer steps, checkpoint-selection rule, and metric. Record time and memory as well as score. Multiple seeds reveal whether a claimed improvement exceeds run-to-run noise. “Same epochs” may not mean same compute when batch size, dataset size, or sequence length differs. State the actual budget and every changed variable.

**Layman's answer:** A fair experiment keeps the test conditions constant so the result can be attributed to the one thing changed.

**Desi hook:** Test two cricket bats with the same batter, bowler, pitch, and number of balls; otherwise the score cannot isolate the bat.

---

## Rapid-fire closing checks

- **Can a deep network without activations beat one affine layer in expressivity?** No.
- **Does ReLU eliminate vanishing gradients?** No.
- **Should sigmoid precede `BCEWithLogitsLoss`?** No.
- **Should softmax precede class-index `CrossEntropyLoss`?** No.
- **Does zero training loss prove overfitting?** No.
- **Can a valid autograd result still train the wrong objective?** Yes.
- **Should weights update midway through manual backprop?** No.
- **Can two ReLU hidden units represent binary XOR?** Yes.
- **What is the first high-value training sanity check?** Overfit one tiny fixed batch.
- **What makes an ablation credible?** One controlled change, repeated evaluation, and an explicit budget.

Return to the [canonical notes](neural-networks-from-scratch-notes.md), practise the equations in the [companion lab](neural-networks-from-scratch-lab.ipynb), or use the [module guide](README.md) to continue.

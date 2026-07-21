# Tensor and PyTorch Foundations

> **Core mental model:** for the common dense-strided case, a tensor is storage interpreted through metadata. Shape gives meaning to the axes; stride maps indices to storage; dtype and device constrain valid computation; autograd state records how a result was produced.

[Previous: Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](tensors-and-pytorch-lab.ipynb) · [Interview guide](tensors-and-pytorch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Neural networks](../02-neural-networks-from-scratch/README.md)

## The map

```mermaid
flowchart LR
    D["Data in storage"] --> M["Metadata: shape, stride, dtype, device"]
    M --> O["Tensor operations"]
    O --> L["Scalar loss"]
    L --> G["Autograd gradients"]
    G --> U["Parameter update"]
    U -. "repeat" .-> O
```

Read the diagram left to right. Storage holds values. Metadata says how to read them. Operations create predictions. A scalar loss measures error. Autograd calculates responsibility for that error, and an optimizer updates the parameters.

## 1. A tensor is a container plus a contract

A typical dense PyTorch tensor combines several properties that matter in practice. PyTorch also supports sparse and other layouts, so “one dense array in ordinary strided storage” is a useful default model, not the definition of every tensor.

| Property | Question it answers | PyTorch |
|---|---|---|
| storage | Where are the values physically held? | underlying storage |
| shape | How are values grouped into axes? | `x.shape` |
| stride | How does an index move through storage? | `x.stride()` |
| scalar type | How is each value represented? | `x.dtype` |
| device | Where is computation performed? | `x.device` |
| layout | How is storage organized, such as strided or sparse? | `x.layout` |
| history | Should operations be recorded for gradients? | `x.requires_grad`, `x.grad_fn` |

### A practical tensor-contract check

When a tensor behaves unexpectedly, inspect **shape → stride → dtype → device → layout → graph**. These are standard PyTorch properties; the arrow is only a debugging order. The official reference treats dtype, device, and layout as tensor attributes and notes that non-scalar tensors are not moved between devices automatically ([PyTorch tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html)).

```mermaid
flowchart TB
    T["Tensor"] --> S["Shape: axis lengths"]
    T --> R["Stride: index-to-storage jumps"]
    T --> D["Dtype: representation and precision"]
    T --> V["Device: CPU / accelerator / meta"]
    T --> L["Layout: strided / sparse / other"]
    T --> G["Graph state: requires_grad / grad_fn"]
```

The visual is a checklist, not a claim that all properties are independent. For example, a transpose changes shape and stride together, while `.to(device)` may allocate new storage.

### Rank, shape, axes, and size

- **rank / `ndim`**: number of axes;
- **shape**: length of each axis;
- **axis**: one direction along which indices vary;
- **number of elements**: product of the shape entries.

| Mathematical view | Example shape | Typical interpretation |
|---|---:|---|
| scalar | `[]` | one loss or temperature |
| vector | `[D]` | one token embedding |
| matrix | `[T, D]` | one sequence of token embeddings |
| rank-3 tensor | `[B, T, D]` | batch of embedded sequences |
| rank-4 tensor | `[B, H, T, Dh]` | multi-head attention representation |

Here `B` is batch size, `T` sequence length, `D` model width, `H` number of heads, and `Dh = D/H` head width.

> **Important:** “dimension” is overloaded. It can mean number of axes (`ndim`), an axis index (`dim=1`), or a feature width (`embedding dimension`). Prefer the precise term.

### Creating a tensor: copy, reuse, or share?

Construction APIs differ in ownership and autograd behavior:

| Operation | Typical storage behavior | Practical use |
|---|---|---|
| `torch.tensor(data)` | copies the input data into a new leaf tensor | make an independent tensor from Python/array-like data |
| `torch.as_tensor(data)` | reuses compatible storage when possible | avoid an unnecessary copy when sharing is acceptable |
| `torch.from_numpy(array)` | shares CPU storage with a compatible NumPy array | zero-copy interop; mutations can be visible from both sides |
| `x.clone()` | copies values while preserving an autograd connection by default | independent storage that still participates in the graph |
| `x.detach()` | shares storage but cuts the current autograd history | use a value outside the graph; clone as well if later mutation must be isolated |

**Common trap:** `detach()` is not a defensive copy. An in-place write through the detached view can still alter the shared values.

## 2. Shape behaves like a runtime type contract

Normal Python types only tell us “this is a tensor.” The shape tells us what role it can play.

```mermaid
flowchart LR
    IDs["token IDs\n[B,T]"] --> EMB["embedding lookup\n[B,T,D]"]
    EMB --> SPLIT["split heads\n[B,H,T,Dh]"]
    SPLIT --> ATTN["attention\n[B,H,T,Dh]"]
    ATTN --> MERGE["merge heads\n[B,T,D]"]
    MERGE --> LOGITS["vocabulary projection\n[B,T,V]"]
```

The arrows do not merely change notation. They constrain the valid operations. For example, attention requires the query and key head widths to match so that `Q @ K.transpose(-2, -1)` is defined.

### A reliable habit

Annotate important transformations directly in code:

```python
# x: [batch, tokens, model_dim]
q = q_proj(x)                                      # [B, T, D]
q = q.view(B, T, n_heads, head_dim).transpose(1, 2)  # [B, H, T, Dh]
```

This catches more errors than memorizing individual APIs.

### Shape operations worth recognizing on sight

| Operation | Meaning | Shape example |
|---|---|---|
| indexing | select part of one or more axes | `[B,T,D] → [T,D]` for one batch item |
| `unsqueeze(dim)` | insert a size-1 axis | `[T,D] → [1,T,D]` |
| `squeeze(dim)` | remove a known size-1 axis | `[B,1,D] → [B,D]` |
| `stack(xs, dim)` | create a new axis | `N × [T,D] → [N,T,D]` |
| `cat(xs, dim)` | extend an existing axis | `[B,T1,D] + [B,T2,D] → [B,T1+T2,D]` |
| reduction | remove or retain a summarized axis | `[B,T,D] → [B,D]`, or `[B,1,D]` with `keepdim=True` |

Use `squeeze(dim)` rather than unrestricted `squeeze()` when a batch of size one must remain a batch. `keepdim=True` is often valuable because it preserves broadcasting intent.

## 3. Matrices are transformations

For \(A\in\mathbb{R}^{m\times k}\) and \(B\in\mathbb{R}^{k\times n}\),

\[
C=AB, \qquad C_{ij}=\sum_{r=1}^{k}A_{ir}B_{rj}.
\]

The inner dimensions must agree. A useful shape rule is:

```text
[m, k] @ [k, n] -> [m, n]
         └─┬─┘
       must match
```

A linear layer computes

\[
y=xW^T+b.
\]

Each row of \(W\) defines a learned direction. The corresponding output component measures how strongly the input aligns with that direction, then adds a bias.

### Geometric intuition

A 2×2 matrix can rotate, scale, shear, or reflect 2D vectors. In a neural network the same idea operates in hundreds or thousands of dimensions: a weight matrix changes the coordinate system in which features are represented.

### Dot products: alignment plus magnitude

\[
a\cdot b=\sum_i a_ib_i=\lVert a\rVert\lVert b\rVert\cos\theta.
\]

- positive and large: similar direction and/or large norms;
- near zero: orthogonal or small magnitude;
- negative: opposing directions.

Cosine similarity removes magnitude:

\[
\operatorname{cos}(a,b)=\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}.
\]

> **Mnemonic:** **dot asks “same direction?”; matrix multiplication asks that question many times at once.**

## 4. Preview: attention is matrix multiplication with a purpose

This is a shape-and-matmul preview, not the full attention lesson. Week 04 derives masking, batching, multiple heads, and a framework implementation.

For one attention head:

\[
S=\frac{QK^T}{\sqrt{d_h}}, \qquad
A=\operatorname{softmax}(S+M), \qquad
O=AV.
\]

| Symbol | Role | Intuition |
|---|---|---|
| \(Q\) | queries | what each token is looking for |
| \(K\) | keys | what each token advertises |
| \(V\) | values | information each token can send |
| \(M\) | mask | which communication links are forbidden |
| \(A\) | weights | normalized routing strengths |

Why divide by \(\sqrt{d_h}\)? If query and key components have roughly unit variance, their dot-product variance grows with \(d_h\). Scaling keeps logits in a range where softmax is less likely to saturate. This is the scaled dot-product attention defined in the original Transformer work ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

> **Mnemonic:** **Q asks, K matches, V answers.**

## 5. Broadcasting: align from the right

PyTorch follows NumPy-style broadcasting. Compare shapes from the trailing axis. Each pair must be:

1. equal;
2. one of them is `1`; or
3. missing from the shorter shape.

```text
activations  [B, T, D]
bias             [D]
aligned      [B, T, D]   ✓
```

```text
attention scores [B, H, T, T]
causal mask             [T, T]
aligned          [B, H, T, T]   ✓
```

Broadcasting **logically expands the operands without copying their data**. The operation's output is still normally a newly allocated tensor. An explicit `expand` can expose size-1 axes with stride zero, meaning several logical indices refer to the same stored value. Do not write different values through such aliases; clone first when independent writable storage is required. In-place operations are stricter because the destination tensor cannot change shape. See the official [PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html).

> **Mnemonic:** **right-align; same or singleton.** “Singleton” means a size-1 axis.

### Common broadcasting bug

`[4, 1] + [4]` produces `[4, 4]`, not `[4, 1]`. Right alignment makes the shapes `[4,1]` and `[1,4]`. Add explicit axes with `unsqueeze` when meaning is ambiguous.

```mermaid
flowchart LR
    A["Kirana prices\n[shops, items] = [3,4]"] --> OK["+ item discount [4]\nvalid → [3,4]"]
    B["Column totals\n[4,1]"] --> BUG["+ vector [4]\naccidental → [4,4]"]
```

The kirana example preserves the mechanism: one item-wise adjustment is reused for every shop. It does not imply that PyTorch knows what shops or items mean; axis meaning comes from the program.

## 6. Views, strides, and contiguity

A view shares storage with another tensor. It changes metadata rather than copying values. PyTorch documents which operations return views and warns that views can be non-contiguous ([Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)).

For a simple strided layout, the storage address is conceptually:

\[
\text{offset}+\sum_i \text{index}_i\times\text{stride}_i.
\]

Example:

```python
x = torch.arange(12).reshape(3, 4)
# shape=(3,4), stride=(4,1)

y = x.T
# shape=(4,3), stride=(1,4), usually non-contiguous
```

The transpose is cheap because it swaps shape and stride metadata. It does not rearrange storage.

| Operation | Key behavior |
|---|---|
| `view` | never silently copies; requires compatible strides |
| `reshape` | returns a view when possible, otherwise copies |
| `transpose` | swaps two axes and usually returns a view |
| `permute` | reorders several axes and returns a view |
| `contiguous` | creates contiguous storage if needed |

The exact `view` compatibility condition is documented in [`Tensor.view`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html).

Do not write code that depends on `reshape` returning a view. PyTorch documents that `reshape` may return either a view or a new tensor. Test the semantic result, not a particular storage pointer.

```python
x = torch.arange(12).reshape(3, 4)
y = x.transpose(0, 1)          # [4,3], non-contiguous view

try:
    y.view(-1)                 # incompatible stride pattern
except RuntimeError:
    pass

flat = y.reshape(-1)           # succeeds; may allocate
assert flat.shape == (12,)
```

> **Intuition:** shape is the table of contents; stride is the page-jump needed to reach the next item.

> **Desi recall:** an IRCTC reservation chart can be read coach-first or berth-first without rewriting the passenger list. That is the view idea. Printing a physically reordered chart is the copy.

## 7. Dtype and device are execution contracts

`dtype` controls representation, range, precision, and kernel availability. `device` controls where storage and computation live.

- Floating-point and complex tensors can participate in autograd; integer tensors do not represent differentiable parameters.
- Classification targets containing class indices are commonly `torch.long`; regression and one-hot/probability targets normally use a floating dtype required by the loss.
- PyTorch does not generally move non-scalar tensors between devices automatically. Model parameters, inputs, targets, and persistent state must be placed deliberately.
- Lower precision can reduce memory and increase accelerator throughput, but smaller range or mantissa can underflow, overflow, or round away signal.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
features = features.to(device=device, dtype=torch.float32)
class_ids = class_ids.to(device=device, dtype=torch.long)
model = model.to(device)

assert next(model.parameters()).device == features.device
```

An error such as “expected all tensors to be on the same device” is a contract failure, not a reason to scatter `.cuda()` calls randomly. Choose the device once and move every participating tensor intentionally.

## 8. Autograd: record forward, replay responsibility backward

The following openly licensed diagram shows the two passes at network scale.

![Forward evaluation travels from inputs to loss; backpropagation travels backward through layer derivatives to obtain parameter gradients.](assets/backpropagation-layer-derivatives.svg)

*Figure: forward and backward paths through a network. Local copy of “Back Propagation Example” by Andreas Maier, Christopher Syben, Tobias Lasser, and Christian Riess; [source page](https://commons.wikimedia.org/wiki/File:Back_Propagation_Example.svg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No changes were made to the SVG.*

Read the top path left to right: layers transform inputs into predictions and a loss. Read the derivative paths in reverse: every operation receives an upstream gradient and applies its local derivative. The diagram is architectural; PyTorch builds the exact graph dynamically from the operations executed in the current forward pass.

PyTorch autograd is reverse-mode automatic differentiation. If

\[
y=f(g(x)),
\]

then

\[
\frac{dy}{dx}=\frac{dy}{dg}\frac{dg}{dx}.
\]

The forward pass computes values and records a graph of `Function` objects. `.backward()` traverses the graph from output to leaves and accumulates gradients in leaf `.grad` fields. A model parameter is normally a leaf with `requires_grad=True`; an intermediate result is non-leaf and carries a `grad_fn`. Non-leaf gradients are used during backward but are not retained in `.grad` unless explicitly requested. This behavior is described in the official [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).

### Worked scalar example

\[
y=x^2+2x+1,\qquad \frac{dy}{dx}=2x+2.
\]

At \(x=3\), the derivative is `8`:

```python
x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2*x + 1
y.backward()
print(x.grad)  # tensor(8.)
```

### Non-scalar outputs need an upstream vector

Calling `.backward()` on a scalar implicitly starts with an upstream gradient of one. If `y` is a vector, reverse-mode autodiff needs a vector `v` and computes the vector–Jacobian product \(v^T J\):

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x**2
y.backward(torch.tensor([1.0, 0.5]))
assert torch.allclose(x.grad, torch.tensor([2.0, 2.0]))
```

This is why training code usually reduces per-example losses to one scalar before calling `backward()`.

### Gradients accumulate

Calling `.backward()` twice adds to `.grad`. That supports gradient accumulation, but it also causes bugs when accidental.

```python
optimizer.zero_grad(set_to_none=True)
prediction = model(x)
loss = criterion(prediction, target)
loss.backward()
optimizer.step()
```

> **Mnemonic:** **forward computes; backward credits/blames.**

### Graph lifetime, detaching, and gradient checks

- A normal backward pass frees saved intermediates when possible. Reusing the same graph for another backward requires `retain_graph=True`, but rebuilding the forward graph is usually cleaner.
- `detach()` cuts the graph but shares storage. Use `detach().clone()` when later mutation must be isolated.
- Finite differences provide an independent check: perturb a scalar input by `+eps` and `-eps`, estimate the slope, and compare it with autograd. Use float64 and tolerances rather than expecting bitwise equality.
- PyTorch also provides `gradcheck` for suitable double-precision functions.

### `no_grad`, `inference_mode`, and `eval` are not synonyms

- `torch.no_grad()` stops recording operations for autograd.
- `torch.inference_mode()` is a more restrictive evaluation mode with extra overhead reductions.
- `model.eval()` changes module behavior such as dropout and running-statistic normalization.

Evaluation often needs `model.eval()` **and** a no-gradient context.

`inference_mode()` can reduce more overhead than `no_grad()`, but tensors created inside it are more restricted if later used in a recorded autograd computation. Use the less restrictive `no_grad()` when those values must re-enter grad mode.

## 9. The training loop that scales from tiny to huge

```mermaid
flowchart LR
    B["batch"] --> Z["zero old gradients"]
    Z --> F["forward"]
    F --> L["loss"]
    L --> BP["backward"]
    BP --> C["optional clipping"]
    C --> S["optimizer step"]
    S -.-> B
```

A large language model adds distributed execution, mixed precision, schedulers, and checkpointing, but the logical loop remains recognizable.

### Parameters, buffers, and ordinary tensors

An `nn.Module` registers state so it can move devices and appear in a `state_dict`:

| State | Trained by optimizer? | Included in `state_dict`? | Example |
|---|---:|---:|---|
| `nn.Parameter` | normally yes | yes | linear-layer weight |
| registered buffer | no | yes by default | running statistic or fixed table |
| ordinary tensor attribute | no | no | temporary scratch value |

Calling a module as `model(x)` invokes its managed forward path; do not call `model.forward(x)` directly. The official [PyTorch module tutorial](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) shows how nested modules register and manage model state.

### A minimal train/validation contract

```python
for features, targets in train_loader:
    model.train()
    features, targets = features.to(device), targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    prediction = model(features)
    loss = criterion(prediction, targets)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

model.eval()
with torch.inference_mode():
    validation_prediction = model(validation_features.to(device))
    validation_loss = criterion(validation_prediction, validation_targets.to(device))
```

`train()` and `eval()` set module behavior. The grad-mode context separately controls graph recording. Restore the intended mode explicitly instead of relying on a previous cell or function call.

### Canonical order

**Zero old gradients → Forward → Loss → Backward → Step.** Optional clipping belongs after gradients exist and before the optimizer step. Clearing immediately before `backward()` is also mathematically valid, but this course uses the earlier placement consistently because it makes each iteration self-contained.

## 10. GPU intuition: throughput, not magic

GPUs win when there is enough parallel work to amortize overhead.

- large matrix multiplication: usually GPU-friendly;
- many tiny operations: launch overhead can dominate;
- repeated CPU↔GPU copies: often destroy the speedup;
- timing without synchronization: misleading because GPU execution is asynchronous;
- memory layout and dtype: can determine whether optimized kernels are available.

For a fair CUDA timing:

```python
torch.cuda.synchronize()
start = time.perf_counter()
result = a @ b
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
```

Warm up first. Compare identical dtypes and include transfers only when they are part of the real workload.

Fixed seeds improve repeatability within a controlled setup; they do not guarantee identical results across PyTorch releases, devices, or platforms. Floating-point reductions may also differ because addition is not associative. See [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) and [numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html).

## 11. Debugging ladder

Use this order; it avoids inspecting gradients when the data is already wrong.

1. **Values:** are there NaNs, infinities, or impossible ranges?
2. **Shape:** do axis meanings match the operation?
3. **Dtype:** are indices integers and floating computations in a sensible dtype?
4. **Device:** are all operands and parameters on the same device?
5. **Layout:** did a transpose create a non-contiguous view?
6. **Graph:** is the tensor attached to autograd and are gradients cleared intentionally?

### Fast invariants

```python
assert x.shape[-1] == model_dim
assert model_dim % n_heads == 0
assert torch.isfinite(loss)
# For next-token classification only:
assert logits.shape[:-1] == targets.shape
```

## Best references

- [PyTorch tensor attributes](https://docs.pytorch.org/docs/stable/tensor_attributes.html)
- [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html)
- [PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch module tutorial](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html)
- [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — useful for connecting equations to code
- [MicroGPT Visualized](https://microgpt.jtauber.com/) — useful for an interactive path from scalar operations to attention

## One-screen recall

```text
Tensor contract = shape + stride + dtype + device + layout + graph state
Matmul = many dot products = learned transformation
Broadcast = right-align; same or singleton
View = new interpretation of shared storage
Attention = Q asks, K matches, V answers
Autograd = record forward, propagate responsibility backward
Training = Zero old gradients → Forward → Loss → Backward → Step
```

[Previous: Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](tensors-and-pytorch-lab.ipynb) · [Interview guide](tensors-and-pytorch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Neural networks](../02-neural-networks-from-scratch/README.md)

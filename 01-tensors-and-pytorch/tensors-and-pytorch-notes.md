# Tensor and PyTorch Foundations

> **Core mental model:** a tensor is not just numbers. It is **storage interpreted through metadata**, and tensor operations are controlled by shape.

Module guide: [README.md](README.md) · Companion lab: [tensors-and-pytorch-lab.ipynb](tensors-and-pytorch-lab.ipynb) · [Interview Q&A](tensors-and-pytorch-interview-qna.md)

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

A tensor combines six things that matter in practice:

| Property | Question it answers | PyTorch |
|---|---|---|
| storage | Where are the values physically held? | underlying storage |
| shape | How are values grouped into axes? | `x.shape` |
| stride | How does an index move through storage? | `x.stride()` |
| scalar type | How is each value represented? | `x.dtype` |
| site | Where is computation performed? | `x.device` |
| history | Should operations be recorded for gradients? | `x.requires_grad`, `x.grad_fn` |

### Memory aid: **the 5 S check**

When a tensor behaves unexpectedly, inspect **Storage, Shape, Stride, Scalar type, Site**. Then check gradient **history** if training is involved. This is a memory aid, not PyTorch terminology.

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

## 2. Shape is the type system of deep learning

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

## 3. Matrices are transformations

For (A\in\mathbb{R}^{m\times k}) and (B\in\mathbb{R}^{k\times n}),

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

Each row of (W) defines a learned direction. The corresponding output component measures how strongly the input aligns with that direction, then adds a bias.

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

## 4. Attention is matrix multiplication with a purpose

For one attention head:

\[
S=\frac{QK^T}{\sqrt{d_h}}, \qquad
A=\operatorname{softmax}(S+M), \qquad
O=AV.
\]

| Symbol | Role | Intuition |
|---|---|---|
| (Q) | queries | what each token is looking for |
| (K) | keys | what each token advertises |
| (V) | values | information each token can send |
| (M) | mask | which communication links are forbidden |
| (A) | weights | normalized routing strengths |

Why divide by (\sqrt{d_h})? If query and key components have roughly unit variance, their dot product variance grows with (d_h). Scaling keeps logits in a range where softmax is less likely to saturate. This is the scaled dot-product attention defined in the original Transformer work ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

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

The expanded view normally avoids copying data. In-place operations are stricter because the destination tensor cannot change shape. See the official [PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html).

> **Mnemonic:** **right-align; same or singleton.** “Singleton” means a size-1 axis.

### Common broadcasting bug

`[4, 1] + [4]` produces `[4, 4]`, not `[4, 1]`. Right alignment makes the shapes `[4,1]` and `[1,4]`. Add explicit axes with `unsqueeze` when meaning is ambiguous.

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

> **Intuition:** shape is the table of contents; stride is the page-jump needed to reach the next item.

## 7. Autograd: record forward, replay responsibility backward

The following openly licensed diagram shows the two passes at network scale.

![Forward evaluation travels from inputs to loss; backpropagation travels backward through layer derivatives to obtain parameter gradients.](https://upload.wikimedia.org/wikipedia/commons/e/ec/Back_Propagation_Example.svg)

*Figure: forward and backward paths through a network. Andreas Maier et al., [source page](https://commons.wikimedia.org/wiki/File:Back_Propagation_Example.svg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Read the top path left to right: layers transform inputs into predictions and a loss. Read the derivative paths in reverse: every operation receives an upstream gradient and applies its local derivative. The diagram is architectural; PyTorch builds the exact graph dynamically from the operations executed in the current forward pass.

PyTorch autograd is reverse-mode automatic differentiation. If

\[
y=f(g(x)),
\]

then

\[
\frac{dy}{dx}=\frac{dy}{dg}\frac{dg}{dx}.
\]

The forward pass computes values and records a graph of `Function` objects. `.backward()` traverses the graph from output to leaves and accumulates gradients in leaf `.grad` fields. This behavior is described in the official [autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html).

### Worked scalar example

\[
y=x^2+2x+1,\qquad \frac{dy}{dx}=2x+2.
\]

At (x=3), the derivative is `8`:

```python
x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2*x + 1
y.backward()
print(x.grad)  # tensor(8.)
```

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

### `no_grad`, `inference_mode`, and `eval` are not synonyms

- `torch.no_grad()` stops recording operations for autograd.
- `torch.inference_mode()` is a more restrictive evaluation mode with extra overhead reductions.
- `model.eval()` changes module behavior such as dropout and running-statistic normalization.

Evaluation often needs `model.eval()` **and** a no-gradient context.

## 8. The training loop that scales from tiny to huge

```mermaid
flowchart LR
    B["batch"] --> F["forward"]
    F --> L["loss"]
    L --> Z["zero old gradients"]
    Z --> BP["backward"]
    BP --> C["optional clipping"]
    C --> S["optimizer step"]
    S -.-> B
```

A large language model adds distributed execution, mixed precision, schedulers, and checkpointing, but the logical loop remains recognizable.

### Memory aid: **FLoZBaS**

**F**orward → **Lo**ss → **Z**ero → **Ba**ckward → **S**tep. Clipping can be inserted before the step. This is an original pronunciation aid for the standard loop.

## 9. GPU intuition: throughput, not magic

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

## 10. Debugging ladder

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
assert logits.shape[:-1] == targets.shape
```

## Best references

- [PyTorch tensor reference](https://docs.pytorch.org/docs/stable/tensors.html)
- [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html)
- [PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) — useful for connecting equations to code
- [MicroGPT Visualized](https://microgpt.jtauber.com/) — useful for an interactive path from scalar operations to attention

## One-screen recall

```text
Tensor = storage + shape/stride + dtype/device + optional history
Matmul = many dot products = learned transformation
Broadcast = right-align; same or singleton
View = new interpretation of shared storage
Attention = Q asks, K matches, V answers
Autograd = record forward, propagate responsibility backward
Training = Forward → Loss → Zero → Backward → Step
```

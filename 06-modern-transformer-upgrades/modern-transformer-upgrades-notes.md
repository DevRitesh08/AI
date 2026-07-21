# Modern Transformer Upgrades: From the 2017 Block to RMSNorm, RoPE, GQA, and SwiGLU

> **Core mental model:** the Transformer did not get replaced. Its residual attention/MLP skeleton stayed, while individual components were changed to improve optimization, representation, and inference efficiency.

Module guide: [README.md](README.md) · Companion lab: [modern-transformer-upgrades-lab.ipynb](modern-transformer-upgrades-lab.ipynb) · [Interview Q&A](modern-transformer-upgrades-interview-qna.md)

## The original skeleton

The 2017 Transformer replaced recurrence with attention, making sequence processing far more parallel during training ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)). A decoder block still has two jobs:

1. **attention:** mix information across token positions;
2. **feed-forward network:** transform features independently at each position.

Residual paths carry the representation around both sublayers.

![A single attention head projects token representations into queries, keys, and values; query-key scores become softmax weights that combine the values.](https://upload.wikimedia.org/wikipedia/commons/c/c0/Process_of_a_Single_Attention_Head_in_a_Transformer_Model.jpg)

*Figure: the data flow of one attention head. [Wikimedia Commons source page](https://commons.wikimedia.org/wiki/File:Process_of_a_Single_Attention_Head_in_a_Transformer_Model.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Read the figure from input to output. Each token produces Q, K, and V. Every query is compared with keys. Softmax converts those scores into routing weights, and the weighted sum of values carries information into the output. Multi-head attention repeats this process in several learned subspaces.

## The four upgrades at a glance

| Concern | Classic choice | Common modern choice | Main effect |
|---|---|---|---|
| normalization | LayerNorm, often post-norm | RMSNorm, often pre-norm | simpler scale control and a cleaner residual path |
| positional information | additive sinusoidal vectors | RoPE applied to Q and K | position enters the similarity calculation |
| attention heads | one K/V head per Q head | grouped-query attention | smaller KV cache and lower decode bandwidth |
| token-wise MLP | ReLU FFN | SwiGLU | input-dependent feature gating |

### Memory aid: **Normalize, Rotate, Group, Gate**

- **Normalize** with RMSNorm.
- **Rotate** Q and K with RoPE.
- **Group** query heads around shared K/V heads.
- **Gate** the feed-forward path with SwiGLU.

This follows the approximate order in which the ideas appear inside a pre-norm block. It is a memory aid, not a universal architecture specification.

```mermaid
flowchart TD
    X["residual stream x"] --> N1["RMSNorm"]
    N1 --> QKV["Q, K, V projections"]
    QKV --> R["RoPE on Q and K"]
    R --> G["GQA + causal mask"]
    G --> A1["add residual"]
    X --> A1
    A1 --> N2["RMSNorm"]
    N2 --> S["SwiGLU"]
    S --> A2["add residual"]
    A1 --> A2
```

The diagram is the backbone of these notes. The first branch changes how tokens communicate. The second branch changes how each token processes its own features.

## 1. RMSNorm and pre-normalization: protect the residual highway

### From LayerNorm to RMSNorm

LayerNorm centers and scales a feature vector:

\[
\operatorname{LN}(x)=\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
\]

RMSNorm removes mean subtraction and usually the learned bias:

\[
\operatorname{RMS}(x)=\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon},
\qquad
\operatorname{RMSNorm}(x)=\gamma\odot\frac{x}{\operatorname{RMS}(x)}.
\]

The RMSNorm paper asks whether re-centering invariance is necessary and retains re-scaling invariance with a simpler calculation ([Root Mean Square Layer Normalization](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)). PyTorch exposes the same operation as [`nn.RMSNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html).

### The geometric difference

For a feature vector (x):

- LayerNorm translates it so the coordinate mean is zero, then rescales it;
- RMSNorm only rescales its length-like RMS statistic.

If (x=[1,1,1,1]), LayerNorm's centered numerator becomes all zeros. RMSNorm keeps the direction and scales the vector to unit RMS. Therefore RMSNorm is **not** numerically interchangeable with LayerNorm.

### Why pre-norm matters

Post-norm:

\[
x_{l+1}=\operatorname{Norm}(x_l+F(x_l)).
\]

Pre-norm:

\[
x_{l+1}=x_l+F(\operatorname{Norm}(x_l)).
\]

In the pre-norm form, the residual branch contains a direct identity path. Gradients can travel through the addition without repeatedly passing through a normalizer.

> **Intuition:** the residual stream is a highway. Pre-norm places the checkpoint on the side road (F), not across the highway itself.

### Implementation shape

RMSNorm normally reduces over the last dimension:

```python
# x: [batch, tokens, model_dim]
inv_rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt()
out = x * inv_rms.to(x.dtype) * weight
```

Compute the statistic in float32 when using lower-precision activations unless a fused kernel already handles accumulation safely.

### Failure modes

- omitting `eps` and creating division-by-zero risk;
- normalizing across tokens instead of features;
- assuming RMSNorm forces zero mean;
- swapping normalization in an existing checkpoint without retraining or adaptation.

## 2. RoPE: position as phase in the attention score

Self-attention without positional information cannot distinguish permutations containing the same token representations. The 2017 design added a sinusoidal vector to each token embedding. RoPE instead rotates Q and K using position-dependent angles ([RoFormer](https://arxiv.org/abs/2104.09864)).

### One pair of dimensions

Split the head vector into adjacent pairs. At position (m), rotate one pair by (m\theta):

\[
R(m\theta)=
\begin{bmatrix}
\cos(m\theta)&-\sin(m\theta)\\
\sin(m\theta)& \cos(m\theta)
\end{bmatrix}.
\]

```mermaid
flowchart LR
    X["pair (x₀,x₁)"] --> P["position m"]
    P --> R["rotate by mθ"]
    R --> XR["rotated pair (x'₀,x'₁)"]
    XR --> S["Q·K similarity"]
```

Different pairs use different frequencies. Fast-rotating pairs can represent short-range phase changes; slow-rotating pairs vary over longer ranges. This is an intuition, not a guarantee that a specific dimension learns a single linguistic distance.

### Why relative displacement appears

Rotations are orthogonal, so

\[
(R_mq)^T(R_nk)=q^TR_m^TR_nk=q^TR_{n-m}k.
\]

The dot product depends on the position difference (n-m). RoPE uses absolute indices to choose rotations while creating an explicit relative-position structure inside the query-key score.

> **Clock intuition:** position turns several clock hands at different speeds. Attention compares the angle between Q's hands and K's hands; equal gaps produce equal relative rotations.

### Why rotate Q and K, not usually V?

Position needs to influence **who attends to whom**, which is determined by (QK^T). Values contain the information to be mixed after those routing weights are chosen.

### Implementation invariants

- `head_dim` must be even for adjacent pairs;
- Q and K must use identical frequency tables;
- cache cosine/sine tables rather than recomputing every forward pass;
- apply RoPE after splitting heads and before `Q @ Kᵀ`;
- context extension beyond training length is not automatically safe.

Long-context RoPE scaling methods change the frequency schedule. They are additional techniques, not a free property of base RoPE.

## 3. GQA: keep every question, share filing cabinets

During autoregressive decoding, a model caches past K and V tensors for every layer. For batch (B), sequence length (T), KV heads (H_{kv}), head width (d_h), and element size (s), the approximate KV-cache storage per layer is

\[
2BTH_{kv}d_hs.
\]

The factor 2 is for K and V.

### MHA, GQA, and MQA

```mermaid
flowchart LR
    subgraph MHA["MHA: Hq = Hkv"]
      Q1["Q₀"] --- KV1["K₀,V₀"]
      Q2["Q₁"] --- KV2["K₁,V₁"]
      Q3["Q₂"] --- KV3["K₂,V₂"]
      Q4["Q₃"] --- KV4["K₃,V₃"]
    end
    subgraph GQA["GQA: 4 query heads, 2 KV heads"]
      G1["Q₀,Q₁"] --- GK1["K₀,V₀"]
      G2["Q₂,Q₃"] --- GK2["K₁,V₁"]
    end
    subgraph MQA["MQA: one KV head"]
      M1["Q₀,Q₁,Q₂,Q₃"] --- MK1["K₀,V₀"]
    end
```

- **MHA:** maximum K/V diversity, largest cache.
- **MQA:** smallest cache, one K/V head shared by all query heads.
- **GQA:** intermediate number of KV heads.

The GQA paper defines this middle point and reports quality close to MHA with speed comparable to MQA in its evaluated uptraining setting ([GQA paper](https://arxiv.org/abs/2305.13245)). That empirical result is not a universal guarantee.

### Cache reduction

With 8 query heads and 2 KV heads, the KV cache is approximately (8/2=4\times) smaller than MHA with the same head width. Q is not cached across decoding steps; K and V are.

> **Intuition:** each query head keeps its own question, but groups share the same filing cabinet of remembered keys and values.

### The compute detail people miss

A teaching implementation may logically repeat K/V heads before attention. The `expand` call can create a zero-stride view, but a later reshape or naive kernel may materialize data. Production benefit requires a kernel that understands GQA directly. PyTorch's scaled-dot-product attention exposes `enable_gqa=True` on supported implementations ([PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)).

### What GQA does not solve

- it does not remove the (T^2) attention-score matrix during full-sequence training;
- it does not guarantee equal quality;
- it does not help if the runtime expands and copies K/V inefficiently;
- it primarily targets KV-cache capacity and decode memory bandwidth.

## 4. SwiGLU: a learned valve in the token-wise MLP

A classic Transformer FFN is

\[
\operatorname{FFN}(x)=W_2\operatorname{ReLU}(W_1x+b_1)+b_2.
\]

A common bias-free SwiGLU form is

\[
\operatorname{SwiGLU}(x)
=W_d\left(\operatorname{SiLU}(W_gx)\odot W_vx\right),
\qquad \operatorname{SiLU}(z)=z\sigma(z).
\]

```mermaid
flowchart LR
    X["x"] --> WG["gate projection Wg"]
    X --> WV["value projection Wv"]
    WG --> SILU["SiLU"]
    SILU --> MUL["elementwise ×"]
    WV --> MUL
    MUL --> WD["down projection Wd"]
    WD --> O["output"]
```

The value branch carries candidate features. The gate branch decides, continuously and per input, how much of each candidate feature should pass. The gate is not binary: SiLU can produce small negative values as well as positive values.

The GLU-variant study found gated variants including SwiGLU competitive with standard Transformer FFNs when widths were adjusted to keep parameter and compute budgets comparable ([GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)).

### Fair parameter comparison

Ignoring biases:

- ordinary FFN with hidden width (h): about (2dh) parameters;
- SwiGLU with hidden width (h_g): about (3dh_g) parameters.

For a roughly matched budget, (h_g\approx\frac{2}{3}h). If the classic FFN uses (h=4d), the matched gated width is near (8d/3), often rounded to a hardware-friendly multiple.

> **Mnemonic:** **gate × value → down.** Two paths enter, one gated representation leaves.

### Failure modes

- using the same hidden width as a two-matrix FFN and claiming a fair comparison;
- forgetting the elementwise multiplication;
- applying activation to both branches without intending a different GLU variant;
- projecting to a hidden width that is inefficient for the target hardware.

## 5. The complete modern decoder block

Let (N) be RMSNorm, (A) be causal GQA containing RoPE, and (F) be SwiGLU:

\[
x' = x + A(N(x)),
\qquad
y = x' + F(N(x')).
\]

Attention changes information **across positions**. SwiGLU changes information **within each position**. Residual additions preserve the stream shape `[B,T,D]`.

After several blocks, a representative decoder-only model uses:

```mermaid
flowchart LR
    IDs["token IDs"] --> E["token embedding"]
    E --> B1["modern block × N"]
    B1 --> FN["final RMSNorm"]
    FN --> H["LM head"]
    H --> L["next-token logits"]
```

Some models tie the LM-head weight to the token-embedding matrix. Architectural details vary: “modern Transformer” is a family resemblance, not one specification. The original LLaMA work is a concrete example using pre-normalization with RMSNorm, SwiGLU, and RoPE ([LLaMA paper](https://arxiv.org/abs/2302.13971)); later model families also use grouped-query attention in selected sizes.

## 6. Shape trace for the companion notebook

Configuration: `B=2`, `T=16`, `D=256`, `Hq=8`, `Hkv=2`, `Dh=32`.

| Stage | Shape |
|---|---:|
| residual stream | `[2,16,256]` |
| Q after split | `[2,8,16,32]` |
| K/V before sharing | `[2,2,16,32]` |
| K/V as seen by query heads | logically `[2,8,16,32]` |
| attention scores | `[2,8,16,16]` |
| merged attention output | `[2,16,256]` |
| SwiGLU hidden paths | `[2,16,680]` each |
| block output | `[2,16,256]` |

If a block changes `[B,T,D]`, the residual addition cannot work.

## 7. High-value checks and interview traps

1. **RMSNorm vs LayerNorm:** RMSNorm does not subtract the mean.
2. **pre-norm vs post-norm:** placement is independent of which normalizer is used.
3. **RoPE:** absolute positions select rotations; Q-K dot products acquire relative displacement structure.
4. **GQA:** reduces KV heads, not query heads.
5. **KV cache:** affects autoregressive inference economics, not only parameter count.
6. **SwiGLU:** has three matrices, so hidden widths must be budget-matched.
7. **causality:** the mask is still required; RoPE does not prevent future attention.

## Best references

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- [Root Mean Square Layer Normalization](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864)
- [GQA](https://arxiv.org/abs/2305.13245)
- [LLaMA](https://arxiv.org/abs/2302.13971)
- [PyTorch scaled-dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## One-screen recall

```text
2017 skeleton: attention + FFN, each wrapped by residual structure

Normalize: RMSNorm controls scale; pre-norm protects the residual highway
Rotate:    RoPE turns Q/K pairs; Q·K reveals relative displacement
Group:     GQA keeps Q heads but shares fewer K/V heads; cache shrinks
Gate:      SwiGLU = SiLU(gate) × value, then project down

Attention mixes tokens. SwiGLU mixes features. Residuals carry state.
```

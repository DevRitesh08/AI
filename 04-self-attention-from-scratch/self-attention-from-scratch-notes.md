# Self-Attention from Scratch — Notes

[Previous: Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Lab](self-attention-from-scratch-lab.ipynb) · [Interview guide](self-attention-from-scratch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Transformers end to end](../05-transformers-end-to-end/README.md)

Self-attention is a learned routing-and-mixing operation. It lets every query position construct a new vector from value vectors at allowed key positions. The mechanism is powerful, but it does **not** guarantee language understanding, reference resolution, calibrated confidence, or a faithful explanation of a model's decision.

This week builds one attention sublayer and stops at its output projection. Week 05 adds the residual path, normalization, feed-forward network, complete Transformer block, training/generation distinction, and KV cache.

---

## 1. The exact input contract

Week 03 hands us:

- position-aware hidden states `X:[B,T,D]`;
- token IDs `input_ids:[B,T]`;
- validity metadata `valid:[B,T]`, where `True` means a real token and `False` means padding.

Our axis names are:

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `T_q` | number of query positions |
| `T_k` | number of key/value positions |
| `D` | model width |
| `H` | number of heads |
| `D_h` | width per head, commonly `D/H` |

For self-attention, queries, keys, and values originate from the same sequence, so `T_q=T_k=T`. That is what **self** means here; it does not mean a token can only attend to itself.

![Week 03 to Week 05 boundary: position-aware inputs enter an attention sublayer, whose output is handed to a later complete Transformer block.](assets/week04-boundary.svg)

### What “contextual” means—and does not mean

Before attention, `X[b,t]` already contains token and position information but has not yet mixed information from other positions in this layer. After attention, the output at query row `t` is constructed from allowed value rows. It is therefore context-mixed.

That algebraic fact is weaker than “the model understood the sentence.” Random projections also mix context; usefulness emerges only after training under an objective and must be measured on relevant evaluations.

---

## 2. Q, K, and V are learned projections

For one head:

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

with:

$$
X:[B,T,D],\quad W_Q,W_K:[D,D_h],\quad W_V:[D,D_v]
$$

so:

$$
Q,K:[B,T,D_h],\qquad V:[B,T,D_v].
$$

In the usual equal-width case, `D_v=D_h`. Bias terms may also be present.

![Each input row is linearly projected into query, key, and value roles with explicit tensor shapes.](assets/qkv-role-projections.svg)

### Why three projections?

The projections let the layer learn separate feature spaces for:

- producing a query used to score source positions;
- producing a key against which queries are scored;
- producing a value whose information is mixed into outputs.

The familiar “query asks, key advertises, value carries content” story is a memory aid—not a literal transcript of what a vector says. A trained query coordinate does not necessarily mean “find my noun,” and a key is not a human-readable database label.

**Desi hook:** At a chai counter, an order slip, the stall's item code, and the prepared cup play different operational roles. That helps recall Q/K/V, but attention is *soft learned compatibility*, not an exact menu lookup.

### A common implementation detail

Libraries often store one fused projection:

$$
[Q\mid K\mid V]=XW_{QKV},\qquad W_{QKV}:[D,3D].
$$

Fusing the matrix multiplication does not change the underlying mathematics. Also remember the Week 01 convention: mathematical right-multiplication uses `W:[D_in,D_out]`, while `nn.Linear.weight` is stored as `[D_out,D_in]` and applies its transpose.

---

## 3. Query-key compatibility scores

For one head, every query row is compared with every key row:

$$
S=QK^\top.
$$

With batches and heads:

$$
Q:[B,H,T_q,D_h],\quad K:[B,H,T_k,D_h]
$$

$$
S:[B,H,T_q,T_k].
$$

![Shape flow from Q and K through compatibility, scaling, masking, softmax, value mixing, and context output.](assets/attention-shape-flow.svg)

The indexing contract is:

$$
S_{b,h,i,j}=Q_{b,h,i,:}\cdot K_{b,h,j,:}.
$$

- row `i` is the **query** or destination position;
- column `j` is the **key/value** or source position;
- larger values mean stronger learned compatibility *for that head at that layer before masking and normalization*.

Call this **compatibility**, not automatically cosine similarity, semantic similarity, importance, or explanation. The dot product is generally asymmetric because `W_Q` and `W_K` differ: the score from position `i` to `j` need not equal the score from `j` to `i`.

**Desi hook:** Read a score matrix like a railway enquiry board: choose the passenger/request row first, then scan candidate platform/source columns. Swapping the axes answers a different question.

---

## 4. Why divide by `sqrt(D_h)`?

Scaled dot-product attention uses:

$$
\widetilde{S}=\frac{QK^\top}{\sqrt{D_h}}.
$$

The original Transformer paper gives a useful variance argument. Suppose query and key components are independent with mean zero and variance one. For one pair:

$$
q\cdot k=\sum_{r=1}^{D_h}q_rk_r.
$$

Then approximately:

$$
\operatorname{Var}(q\cdot k)=D_h.
$$

Dividing by `sqrt(D_h)` brings the variance back near one:

$$
\operatorname{Var}\left(\frac{q\cdot k}{\sqrt{D_h}}\right)\approx 1.
$$

Without scaling, increasing `D_h` tends to produce larger-magnitude logits. Softmax can become very sharp, and its Jacobian can have very small entries away from boundaries, making learning poorly conditioned. This is a variance-and-saturation argument—not merely prevention of floating-point overflow and not a universal guarantee against “vanishing gradients.”

![As head width grows, unscaled score variance grows while square-root scaling keeps it near one and reduces premature softmax saturation.](assets/scaling-and-softmax.svg)

The assumptions are an explanatory approximation. Trained Q/K components are neither perfectly independent nor permanently unit variance, but the scaling remains the standard contract.

---

## 5. Mask first, softmax second

An attention mask controls which source positions each query may use. Let `A:[B,H,T_q,T_k]` be an **allow mask**, where `True` means the connection may participate.

The conceptual sequence is:

$$
S'=\operatorname{where}(A,\widetilde{S},-\infty)
$$

$$
P=\operatorname{softmax}(S',\text{ along }T_k).
$$

Blocked logits become `-inf`, so their exponentials become zero. Applying a mask after softmax leaves the remaining row under-normalized unless it is explicitly renormalized. Multiplying logits by zero before softmax is worse: a blocked logit becomes `0`, which can receive positive weight.

![Correct masking inserts negative infinity before softmax; two common wrong orders either leak weight or shrink the remaining row.](assets/mask-before-softmax.svg)

### 5.1 Padding mask

Right padding makes a rectangular batch. If:

```text
valid[b,j] = False
```

then key/value column `j` should not contribute. Broadcast a key-validity mask as:

```text
[B,T_k] -> [B,1,1,T_k] -> [B,H,T_q,T_k]
```

Masking padded **keys** does not automatically zero the output at padded **query rows**. Many APIs still compute those rows from valid keys. If the surrounding system requires padded hidden states to remain zero, apply a query-validity mask to the output or exclude those rows from the loss.

### 5.2 Causal mask

For left-to-right prediction, query position `i` may only use source positions `j<=i`:

$$
A^{causal}_{i,j}=[j\le i].
$$

This is a lower-triangular **allow** matrix. It prevents future-token leakage during parallel training. A causal mask is about information flow, not padding.

### 5.3 Combined mask

For self-attention with right padding:

$$
A_{b,h,i,j}=A^{causal}_{i,j}\land valid_{b,j}.
$$

If padded query rows must also be forbidden:

$$
A'_{b,h,i,j}=valid_{b,i}\land A^{causal}_{i,j}\land valid_{b,j}.
$$

![Padding blocks source columns, causal masking blocks future columns, and their conjunction gives the combined allow grid.](assets/causal-padding-mask-grid.svg)

**Desi hook:** Think of a live cricket scorecard. Padding is an empty seat that contains no player data; causality is the rule that over 12 cannot consult the score from over 18. Different reasons, same blocked connection.

### 5.4 The fully masked row

If every logit in a row becomes `-inf`, ordinary softmax computes an undefined `0/0` normalization and may return `NaN`. A robust system needs an explicit policy:

- prevent all-masked rows by construction;
- return a zero-weight/zero-output row;
- use an API/kernel with documented behavior and test it on the deployed version.

Do not silently replace `-inf` with a moderate negative constant and assume every dtype/backend behaves identically. In low precision, the representable range and kernel behavior matter.

---

## 6. Softmax weights are mixing coefficients

For an allowed row `i`:

$$
P_{i,j}=\frac{\exp(S'_{i,j}-m_i)}{\sum_{\ell}\exp(S'_{i,\ell}-m_i)},
\qquad m_i=\max_j S'_{i,j}.
$$

Subtracting the row maximum is algebraically neutral and numerically safer. For a non-empty allowed row:

- `P[i,j]>=0`;
- blocked entries are zero;
- `sum_j P[i,j]=1`.

The row therefore resembles a categorical distribution, but it is better described as normalized **mixing coefficients**. It is not a calibrated probability that token `j` is “the correct explanation,” and comparing magnitudes across unrelated heads/layers is risky.

Research has found linguistically recognizable patterns in some heads, but also redundancy and cases where attention magnitudes are not faithful explanations of predictions. Inspect attention as a diagnostic signal, not as standalone proof.

---

## 7. The weighted sum of values

The context output for one head is:

$$
C=PV.
$$

Shapes:

$$
P:[B,H,T_q,T_k],\quad V:[B,H,T_k,D_v],\quad C:[B,H,T_q,D_v].
$$

For one query row:

$$
C_{b,h,i,:}=\sum_{j=1}^{T_k}P_{b,h,i,j}V_{b,h,j,:}.
$$

With non-negative weights summing to one and no attention dropout, this is a convex combination of the allowed value rows. It mixes **values**, not token IDs and not keys.

**Desi hook:** A thali analogy is exact only at this step: the output is a weighted mixture of value dishes. The recipe weights say how much is mixed; they do not prove which dish “caused” the diner's final review.

Attention dropout complicates the convex-combination story during training: selected weights are randomly zeroed and the survivors are rescaled, so a realized dropped row need not sum to one. Evaluation uses zero dropout.

---

## 8. From one head to multi-head attention

In the common equal-width design:

$$
D_h=D/H,\qquad D\bmod H=0.
$$

Starting from fused projections `Q,K,V:[B,T,D]`, reshape and transpose:

```text
[B,T,D]
  -> view [B,T,H,D_h]
  -> transpose [B,H,T,D_h]
```

Each head computes scaled dot-product attention. Merge the outputs:

```text
[B,H,T,D_h]
  -> transpose [B,T,H,D_h]
  -> contiguous/reshape [B,T,D]
```

Then apply the learned output projection:

$$
Y=\operatorname{Concat}(C_1,\ldots,C_H)W_O,\qquad W_O:[D,D].
$$

![Multi-head attention projects once, splits the model width into heads, performs parallel attention, merges the heads, and applies W_O.](assets/multi-head-split-merge.svg)

`W_O` is not decorative. It learns how to recombine information from head subspaces and returns the model-width contract `[B,T,D]` needed by the next sublayer.

### What multiple heads buy—and what they do not guarantee

Multiple heads provide multiple learned compatibility spaces and multiple value projections in parallel. Some trained heads correlate with positional or linguistic patterns. However:

- no head is assigned “syntax” or “coreference” by architecture;
- one head is not mathematically limited to exactly one relationship;
- different heads can be redundant;
- more heads are not automatically better;
- keeping `D` fixed means increasing `H` reduces `D_h` in the common split.

Head count is a model-design choice tested through controlled evaluation, not a universal range to memorize.

### Parameter count in the common design

Ignoring biases, four dense projections contribute:

$$
3D^2+D^2=4D^2
$$

parameters. Splitting into more heads while keeping `D` fixed does **not** by itself change this projection count. It changes the grouping and attention computation, not the total size of the fused dense matrices.

---

## 9. Self-attention versus cross-attention

The same scaled dot-product operation can use different sources:

| Mechanism | Query source | Key/value source | Typical shape relation |
|---|---|---|---|
| Self-attention | sequence `X` | same sequence `X` | often `T_q=T_k` |
| Cross-attention | sequence `X_q` | another memory `X_{kv}` | `T_q` may differ from `T_k` |

In cross-attention the score tensor is `[B,H,T_q,T_k]`, often rectangular. Week 04 needs this distinction to reason about shapes, but full encoder-decoder architecture belongs to Week 05.

---

## 10. Compute and memory

For explicit full attention, the score tensor contains:

$$
BHT_qT_k
$$

elements. Self-attention with `T_q=T_k=T` therefore needs `O(BHT^2)` score/weight storage if materialized.

The two large attention matrix multiplications cost approximately:

$$
O(BHT_qT_kD_h)
$$

each: once for `QK^T`, once for `PV`. With `HD_h=D`, self-attention is often summarized as `O(BT^2D)` attention compute, plus `O(BTD^2)` for dense projections.

Three cautions:

1. Big-O hides dtype, kernels, hardware, layout, and constant factors.
2. Optimized kernels can avoid materializing the entire score/weight matrix in high-bandwidth memory, but exact full attention still has quadratic pairwise arithmetic in `T`.
3. This is the full-sequence attention analysis. Incremental generation and KV-cache accounting are Week 05 topics.

**Desi hook:** Doubling guests at a wedding does not merely double possible pairwise greetings; it roughly quadruples them. That is the `T^2` pressure. The analogy ends there—real kernels process blocks rather than literal guest pairs.

---

## 11. PyTorch contracts that cause real bugs

### 11.1 `torch.nn.functional.scaled_dot_product_attention`

For Boolean `attn_mask`, PyTorch SDPA uses:

```text
True = allowed to participate
False = blocked
```

The mask must broadcast to the attention-weight shape `[B,...,H,T_q,T_k]`. A floating mask is added to logits instead.

Functional SDPA always applies dropout according to `dropout_p`. It does not inspect a surrounding module's `training` flag. A module wrapper must call:

```python
dropout_p = self.p if self.training else 0.0
```

### 11.2 `torch.nn.MultiheadAttention`

With `batch_first=True`, inputs and outputs use `[B,T,D]`. Its Boolean masks use the opposite convention:

- `key_padding_mask:[B,T_k]`: `True` means ignore/block this key;
- `attn_mask:[T_q,T_k]` or `[B*H,T_q,T_k]`: `True` means block this connection.

If both masks are supplied, their types should match. Set `average_attn_weights=False` to inspect `[B,H,T_q,T_k]`; otherwise returned weights are averaged across heads. Set `need_weights=False` when weights are unnecessary and optimized execution is preferred.

| API | Boolean `True` means |
|---|---|
| `F.scaled_dot_product_attention(..., attn_mask=...)` | allow |
| `nn.MultiheadAttention(..., key_padding_mask=...)` | block |
| `nn.MultiheadAttention(..., attn_mask=...)` | block |

Never trust a variable named `mask` without writing its shape and Boolean meaning beside it.

---

## 12. Debugging attention systematically

### Shape failures

- **Wrong transpose:** `Q @ K` instead of `Q @ K.transpose(-2,-1)`.
- **Head split error:** reshaping directly to `[B,H,T,D_h]` without first forming `[B,T,H,D_h]` and transposing.
- **Non-contiguous merge:** using `view` after transpose without `contiguous()`, or without a safe `reshape`.
- **Wrong scale:** dividing by `sqrt(D)` instead of `sqrt(D_h)`.

### Mask failures

- inverted Boolean convention across APIs;
- padding mask broadcast across query columns instead of key columns;
- masking after softmax;
- multiplying blocked logits by zero;
- accidental all-masked rows;
- assuming padded query outputs are automatically zero;
- float mask on a mismatched dtype/device.

### Numerical and training failures

- hand-written unstable softmax without maximum subtraction;
- comparing dropout-enabled outputs for parity;
- forgetting `.eval()` for `nn.MultiheadAttention` **and** forgetting `dropout_p=0.0` for functional SDPA;
- expecting exact equality across different optimized kernels/dtypes;
- interpreting a random-projection heatmap as learned language behavior.

### A useful verification ladder

1. Assert every named shape.
2. Verify one score with a manual dot product.
3. Check allowed weight rows for finiteness, non-negativity, and sum one.
4. Check blocked entries are zero.
5. Verify one context row with an explicit weighted sum.
6. Test padding-only, causal-only, combined, and fully masked cases.
7. Load identical weights into the reference code and PyTorch.
8. Disable dropout and compare outputs and per-head weights within a stated tolerance.
9. Run the same checks after changing `B`, `T`, `H`, and padding pattern.

---

## 13. One complete shape trace

Let:

```text
B=2, T=4, D=8, H=2, D_h=4
```

Then:

| Operation | Result shape |
|---|---|
| input | `X:[2,4,8]` |
| fused projections | `Q,K,V:[2,4,8]` |
| split heads | `Q,K,V:[2,2,4,4]` |
| `Q @ K^T` | scores `[2,2,4,4]` |
| broadcast padding + causal allow mask | `[2,1,4,4]`, reused across heads |
| softmax over key axis | weights `[2,2,4,4]` |
| `weights @ V` | head contexts `[2,2,4,4]` |
| transpose + merge | `[2,4,8]` |
| output projection `W_O` | `Y:[2,4,8]` |

The output has the same outer shape as the input, but equality of shape does not mean equality of meaning or values.

---

## 14. What Week 04 deliberately does not cover

We now have an attention sublayer output `Y:[B,T,D]`. A complete Transformer block still needs architectural choices around residual connections, normalization, feed-forward transformations, and dropout placement. A language model also needs an output head, objective, training loop, and a generation procedure.

Stop here. The dependency order is:

```text
Week 03: position-aware X and valid mask
    -> Week 04: attention sublayer through W_O
        -> Week 05: complete Transformer block and end-to-end flow
            -> Week 06: modern upgrades
                -> Week 07: train the first model
```

RoPE, ALiBi, MQA, GQA, FlashAttention internals, paged attention, and KV caching are important, but adding them here would blur the mechanism being learned.

---

## 15. High-recall summary

1. `Q`, `K`, and `V` are learned projections, not literal natural-language questions, labels, and content.
2. `QK^T` produces directed compatibility scores `[B,H,T_q,T_k]`.
3. Divide by `sqrt(D_h)` to control score variance and softmax saturation.
4. Apply padding/causal restrictions to logits **before** softmax.
5. Softmax produces normalized mixing coefficients, not calibrated explanation probabilities.
6. Multiply by `V` to form context vectors.
7. Multi-head attention splits into `[B,H,T,D_h]`, merges back to `[B,T,D]`, then applies `W_O`.
8. SDPA Boolean `True` means allow; `MultiheadAttention` Boolean `True` means block.
9. Padding-key masks do not necessarily zero padded query outputs.
10. Week 04 ends at the attention output projection.

---

## Sources and further learning

Technical claims above are grounded in:

- [Attention Is All You Need](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) — scaled dot-product and multi-head attention, including the score-variance argument.
- [PyTorch 2.6 scaled dot-product attention](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html) — shapes, Boolean allow-mask semantics, float masks, and functional dropout behavior.
- [PyTorch 2.6 `MultiheadAttention`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.MultiheadAttention.html) — batch-first inputs, key-padding masks, attention masks, returned weights, and opposite Boolean semantics.
- [What Does BERT Look at?](https://aclanthology.org/W19-4828/) and [Analyzing Multi-Head Self-Attention](https://aclanthology.org/P19-1580/) — evidence for some recognizable head patterns together with redundancy.
- [Attention is not Explanation](https://arxiv.org/abs/1902.10186) — evidence against treating raw attention magnitude as a generally faithful explanation.

Optional intuition and implementation companions:

- [3Blue1Brown — Attention in transformers, step by step](https://www.3blue1brown.com/lessons/attention/)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

These secondary explainers are useful for intuition; the local equations, masks, and API behavior are checked against the primary paper and official PyTorch documentation.

[Previous: Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Lab](self-attention-from-scratch-lab.ipynb) · [Interview guide](self-attention-from-scratch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Transformers end to end](../05-transformers-end-to-end/README.md)

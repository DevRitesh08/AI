# Transformers End to End: From Residual Stream to Cached Generation

[Previous: Self-attention](../04-self-attention-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Visual resources](VISUAL_RESOURCES.md) · [Interview guide](transformers-end-to-end-interview-qna.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)

Week 04 built one attention sublayer. This week answers the larger AI-engineering question:

> How do attention, residuals, normalization, feed-forward computation, masks, the vocabulary head, decoding, and the KV cache cooperate as one Transformer system?

![Week 05 ownership between self-attention, modern upgrades, and training](assets/week05-boundary.svg)

## What you should be able to do

After this module, you should be able to:

1. draw a vanilla decoder block and trace every `[B,T,D]` residual addition;
2. distinguish original post-norm from pre-norm without mixing in RMSNorm;
3. follow token IDs through a block stack to vocabulary logits `[B,T,V]`;
4. choose encoder-only, decoder-only, or encoder–decoder information flow;
5. separate causal, padding, and loss masks;
6. explain why training positions can run in parallel but generated tokens cannot;
7. derive a layer-wise KV cache shape and memory estimate;
8. compare greedy, temperature, top-k, top-p, and beam decoding;
9. debug shape, masking, position, dropout, and cache-parity failures.

The runnable progression stays deliberate: use the [Week 04 lab](../04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb) for attention mechanics, Week 06 for a modern block, and Week 07 for the full training loop. A duplicate Week 05 notebook would add ceremony, not a missing skill.

---

## 0. The prerequisite contract in 90 seconds

The model never receives a word directly.

```text
raw text
  ↓ tokenizer (outside the neural network)
token IDs                       [B,T]
  ↓ token lookup + position
initial residual stream x₀      [B,T,D]
  ↓ L Transformer blocks
contextual hidden states        [B,T,D]
  ↓ final norm + LM head
vocabulary logits               [B,T,V]
```

- `B`: batch size
- `T`: token sequence length
- `D`: model or residual width
- `V`: vocabulary size
- `H`: attention heads
- `D_h = D/H`: head width in standard multi-head attention

Tokenization, byte/character/subword trade-offs, embeddings, and position are covered precisely in [Week 03](../03-text-representations-to-attention/README.md). Scaled dot-product attention, masks, multi-head reshaping, and `W_O` are covered in [Week 04](../04-self-attention-from-scratch/README.md).

High-recall prerequisite:

> IDs choose rows; position marks order; Q asks, K matches, V returns; `W_O` brings all heads back to `[B,T,D]`.

That last shape is important: it lets attention output rejoin the residual stream.

---

## 1. One decoder-only model call

![End-to-end decoder-only language-model flow](assets/end-to-end-lm-flow.svg)

For a decoder-only language model:

$$
X_0 = E_{token}[ids] + E_{position}
$$

$$
X_L = Block_L(\dots Block_2(Block_1(X_0)))
$$

$$
Z = \operatorname{LMHead}(\operatorname{FinalNorm}(X_L))
\in \mathbb{R}^{B\times T\times V}.
$$

`Z` contains **logits**: real-valued, unnormalized vocabulary scores. At position `t`, `Z[:,t,:]` scores the token that follows the prefix available at that position.

During generation, the outer loop usually uses the final position:

```python
while not stopped:
    logits = model(input_ids)          # [B,T,V]
    next_logits = logits[:, -1, :]     # [B,V]
    next_id = select(next_logits)      # greedy or sampling
    input_ids = append(input_ids, next_id)
```

The selection-and-append loop is not another Transformer layer. It is inference orchestration around repeated model calls.

### Desi recall: live cricket commentary

The model can score the next line from everything written so far. It cannot write the line after that until the current ball—and therefore the current token—has been decided.

---

## 2. The complete vanilla decoder block

An attention-only network is incomplete. A Transformer block alternates:

- **communication across token positions** through attention;
- **nonlinear computation within each token position** through the FFN;
- **state preservation** through residual connections;
- **scale control** through normalization;
- optional **regularization** through dropout during training.

![Vanilla decoder block with pre-norm and post-norm equations](assets/vanilla-decoder-block.svg)

### 2.1 The residual stream is the block's interface

If `x:[B,T,D]` and a sublayer `F` also returns `[B,T,D]`, then:

$$
y=x+F(x).
$$

The addition requires exact shape compatibility. It provides an identity route through depth: the sublayer learns a **change to the current state**, rather than reconstructing the entire state from zero.

The word “residual” does not mean the original embedding is preserved untouched. Every block adds updates, so the stream evolves. The important property is that there is a direct additive path.

**Desi hook:** the residual stream is the main Delhi–Jaipur highway; attention and the FFN are service lanes that process traffic before merging it back. If the service lane is temporarily unhelpful, the highway still carries the state forward.

### 2.2 LayerNorm controls features within each token

For one token vector `x∈R^D`, LayerNorm computes:

$$
\mu=\frac{1}{D}\sum_{i=1}^{D}x_i,
\qquad
\sigma^2=\frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2,
$$

$$
\operatorname{LN}(x)_i=
\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i.
$$

In the usual `[B,T,D]` language-model layout, statistics are computed over the final `D` features separately for every batch/token location. The output shape remains `[B,T,D]`. LayerNorm uses input statistics in both training and evaluation; it does not keep BatchNorm-style running averages ([Layer Normalization](https://arxiv.org/abs/1607.06450), [PyTorch `LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)).

### 2.3 Post-norm versus pre-norm

Let `A` be attention, `F` the FFN, and `Drop` dropout.

The **original 2017 Transformer** used post-norm:

$$
u=\operatorname{LN}(x+\operatorname{Drop}(A(x))),
$$

$$
y=\operatorname{LN}(u+\operatorname{Drop}(F(u))).
$$

A common **pre-norm** layout is:

$$
u=x+\operatorname{Drop}(A(\operatorname{LN}(x))),
$$

$$
y=u+\operatorname{Drop}(F(\operatorname{LN}(u))).
$$

Pre-norm leaves a cleaner identity route in the residual stream. Xiong et al. analyze how LayerNorm placement affects gradient behavior at initialization and why pre-norm can be easier to optimize in the settings they study ([On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)). This is evidence for a design trade-off, not a claim that pre-norm universally dominates.

Do not conflate **pre-norm** with **RMSNorm**. One describes *where* normalization occurs; the other changes *which normalization operation* is used. RMSNorm belongs to Week 06.

### 2.4 The position-wise FFN

The original Transformer FFN is:

$$
\operatorname{FFN}(x)=\operatorname{ReLU}(xW_1+b_1)W_2+b_2,
$$

with:

```text
[B,T,D] → [B,T,Dff] → [B,T,D]
```

The same weights are applied independently at every token position. The FFN does **not** mix tokens; attention already did that. Its wider hidden dimension lets the model form nonlinear feature combinations and then project them back to the residual width. The original architecture used `D_ff=2048` with `D=512`, but the concept is not tied to those numbers ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

**Desi hook:** attention is an apartment-society meeting; the FFN is each family going home and privately deciding what to do with the shared information.

### 2.5 Dropout changes behavior by mode

During training, dropout randomly zeros selected activations and rescales survivors according to the framework's convention. During evaluation, dropout becomes the identity function. Therefore:

- cached-vs-full logit comparisons require `eval()` mode;
- generation in training mode can be randomly inconsistent;
- calling `no_grad()` does not disable dropout—`eval()` does;
- calling `eval()` does not disable gradient recording—`no_grad()` or inference mode does.

### 2.6 One-block shape ledger

| Stage | Shape | Responsibility |
|---|---|---|
| residual input `x` | `[B,T,D]` | block state |
| normalized input | `[B,T,D]` | control feature scale |
| attention output | `[B,T,D]` | mix information across positions |
| first residual result `u` | `[B,T,D]` | preserve state plus attention update |
| normalized `u` | `[B,T,D]` | prepare FFN input |
| FFN hidden | `[B,T,Dff]` | nonlinear feature expansion |
| FFN output | `[B,T,D]` | return to residual width |
| block output `y` | `[B,T,D]` | input contract for the next block |

If a residual addition fails, inspect `W_O`, FFN down-projection, and tensor layout before blaming attention mathematics.

---

## 3. From the block stack to vocabulary logits

### 3.1 Final normalization and the LM head

Many pre-norm language models apply a final normalization after the last block. The LM head is a linear projection:

$$
Z=X_{final}W_{vocab}+b,
$$

where `X_final:[B,T,D]`, `W_vocab:[D,V]`, and `Z:[B,T,V]`.

The LM head does not “decode tokens into text.” It produces a score for every vocabulary ID. The tokenizer later maps selected IDs back to byte/string pieces.

### 3.2 Logits, probabilities, and loss

At inference, probabilities can be obtained with:

$$
p(v\mid x_{\le t})=\operatorname{softmax}(Z_t)_v.
$$

During training, stable cross-entropy consumes logits directly; manually applying softmax first is unnecessary and less stable. Week 07 derives and implements the full loss/optimizer loop. Week 05 only needs the contract:

```text
inputs:   token IDs [B,T]
targets:  next-token IDs [B,T]
logits:   [B,T,V]
loss:     compare each allowed target with its V logits
```

### 3.3 Weight tying

The input embedding table has shape `[V,D]`. The output projection effectively needs `[D,V]`. **Weight tying** reuses the embedding matrix transposed for the output head, reducing parameters and linking the input/output token spaces. It requires compatible dimensions and careful checkpoint construction; it is a design option, not a Transformer law ([Press & Wolf](https://arxiv.org/abs/1608.05859), [Inan et al.](https://arxiv.org/abs/1611.01462)).

### 3.4 Vanilla parameter estimate

Ignoring biases and LayerNorm vectors, standard multi-head attention has approximately:

$$
W_Q+W_K+W_V+W_O \approx 4D^2.
$$

A two-matrix FFN has:

$$
W_1+W_2 \approx 2DD_{ff}.
$$

So one block is approximately:

$$
4D^2+2DD_{ff}.
$$

For `D=768`, `Dff=3072`:

| Component | Approximate parameters |
|---|---:|
| attention projections | `4×768² = 2.36M` |
| FFN projections | `2×768×3072 = 4.72M` |
| one block | `7.08M` |
| 12 blocks | `84.93M` |
| token embedding, `V=50,000` | `38.40M` |

With a tied output head, this rough total is `123.33M` before small biases/norm terms. State assumptions in an interview: gated FFNs, grouped K/V heads, untied heads, and bias choices change the count.

---

## 4. Encoder-only, decoder-only, and encoder–decoder

“Transformer” describes a family of blocks. The information-flow rule determines the architecture.

![Transformer architecture families](assets/architecture-families.svg)

| Family | Attention permission | Common output pattern | Strong fit |
|---|---|---|---|
| encoder-only | bidirectional self-attention | label, span, or representation | classification, extraction, embeddings |
| decoder-only | causal self-attention | next token in one stream | completion, chat, code |
| encoder–decoder | bidirectional encoder; causal decoder; cross-attention | target sequence conditioned on source | translation, summarization, structured transformation |

[BERT](https://arxiv.org/abs/1810.04805) is the canonical encoder-style example. A GPT-style model uses a stack of Transformer decoder blocks for autoregressive language modeling ([OpenAI generative pre-training paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)). [T5](https://www.jmlr.org/papers/v21/20-074.html) is a canonical encoder–decoder text-to-text example.

### Self-attention versus cross-attention

- **Self-attention:** Q, K, and V are projected from one sequence.
- **Cross-attention:** Q comes from decoder states; K/V come from encoder outputs.

If decoder length is `T_d` and encoder length is `T_e`:

```text
Q:       [B,H,Td,Dh]
K,V:     [B,H,Te,Dh]
scores:  [B,H,Td,Te]
output:  [B,H,Td,Dh]
```

**Desi hook:** self-attention is solving from your current notebook. Cross-attention is writing an English answer while repeatedly consulting a fully read Hindi passage.

Architecture is not an absolute capability wall. A decoder-only model can translate when source and target are placed in one causal sequence. The question is which information-flow bias and serving/training interface best fits the job.

---

## 5. Mask taxonomy: reading versus grading

![Causal, padding, and loss mask taxonomy](assets/mask-taxonomy.svg)

### 5.1 Causal attention mask

For decoder self-attention, query position `t` may read keys `j≤t`. Future logits are blocked **before softmax**.

Purpose: prevent target leakage while preserving parallel computation over known training positions.

### 5.2 Key-padding mask

Batches are rectangular, so shorter examples may contain PAD positions. A key-padding mask prevents real queries from retrieving those artificial keys.

Purpose: keep rectangular storage from inventing content.

Whether padded query rows themselves need zeroing is a separate policy. Blocking PAD **keys** does not automatically erase outputs at padded **queries**; downstream loss masking and explicit zeroing may still matter.

### 5.3 Loss mask or `ignore_index`

The loss mask decides which target positions contribute to the objective. It may exclude:

- PAD targets;
- prompt tokens in response-only supervised training;
- separator or packed-boundary positions under a chosen objective.

It does not control which tokens attention may read.

### 5.4 Cross-attention and packed examples

An encoder–decoder model may need:

- encoder key-padding mask;
- decoder causal mask;
- decoder key-padding mask;
- cross-attention mask over source keys;
- loss mask over decoder targets.

Packing several documents into one window improves utilization, but an EOS token alone does not prevent cross-document attention. If isolation is required, use a block-diagonal attention policy or separately constructed examples.

### 5.5 Padding side and position IDs

Left versus right padding can affect:

- which column is the last real token;
- generated position IDs;
- cache offsets;
- batched next-token logit selection.

Follow the checkpoint/tokenizer contract rather than assuming every causal model expects the same padding side.

**Desi recall:** the padding mask tells the bus conductor not to question empty seats. The loss mask tells the examiner not to grade blank answer-sheet rows.

---

## 6. Training computation versus autoregressive decoding

![Teacher-forced training versus autoregressive decoding](assets/training-vs-decoding.svg)

For tokens `[z0,z1,…,zT]`:

```text
input:  [z0, z1, ..., z(T-1)]
target: [z1, z2, ..., zT]
```

### Teacher-forced training

The full correct sequence is already available. A causal mask ensures position `t` cannot read its future, yet matrix operations compute representations and losses for all positions in one forward pass.

“Training is parallel” therefore means **known positions are computed in parallel inside the forward pass**. It does not mean the dependency rule was removed.

### Generation

At inference, the next token is unknown. The model must:

1. produce logits for the current prefix;
2. select one token;
3. append it;
4. repeat until a stopping condition is met.

Work inside one step remains parallel across batch, heads, and matrix dimensions. Future output steps remain sequential.

### Exposure mismatch

Teacher forcing conditions training predictions on true previous tokens. Generation conditions later predictions on the model's own earlier choices. One wrong selection can therefore change the future input distribution. This is often called exposure bias or train–inference mismatch; the phrase identifies a mechanism, not a complete diagnosis of every generation failure.

---

## 7. KV cache: correct layer-wise reasoning

Without a cache, a naïve generation loop recomputes representations for the full prefix at every step. A KV cache reuses the prefix's projected keys and values.

![Layer-wise KV-cache flow](assets/kv-cache-layer-flow.svg)

### 7.1 Why past K/V remain valid

Consider layer `ℓ` and a causal model. The hidden state for an earlier position `i<t` at layer `ℓ−1` can depend only on positions `≤i`. Appending a future token at `t` does not change any of those permitted inputs. With fixed model weights, evaluation-mode behavior, and unchanged positions:

$$
h_i^{(\ell-1)} \text{ is unchanged for } i<t.
$$

Therefore its layer-specific projections are unchanged:

$$
k_i^{(\ell)}=h_i^{(\ell-1)}W_K^{(\ell)},
\qquad
v_i^{(\ell)}=h_i^{(\ell-1)}W_V^{(\ell)}.
$$

This is the real reason they can be cached. “The token ID is the same” is insufficient: hidden states are contextual, position-sensitive, and different at every layer.

### 7.2 What happens at one decode step

At every decoder layer:

1. receive only the new position's current hidden state `[B,1,D]`;
2. compute its fresh Q, K, and V;
3. combine new K/V with that layer's cached prefix K/V;
4. use the new Q to attend over cached-plus-new K/V;
5. produce the new position's layer output;
6. append new K/V to that layer's cache.

Past Q tensors are not required because old positions' outputs are not recomputed. Only the new query asks a new question of history.

### 7.3 Cache shape and memory

A common per-layer cache layout is:

```text
K cache: [B,Hkv,T,Dh]
V cache: [B,Hkv,T,Dh]
```

Approximate bytes across all decoder layers:

$$
\text{KV bytes}
=2\times L\times B\times T\times H_{kv}\times D_h\times \text{bytes/element}.
$$

The leading `2` is K and V. Do not multiply by both `D` and `Hkv`: for standard MHA, `D=H×D_h`, so that double-counts dimensions.

Worked example:

```text
L=24 layers, B=4, T=2048,
Hkv=16, Dh=64, bfloat16=2 bytes

2×24×4×2048×16×64×2
= 805,306,368 bytes
= 768 MiB
```

That is cache memory for the active batch under those assumptions—not parameter memory, not temporary workspace, and not total GPU usage.

Week 06 compares MHA, MQA, and GQA by changing `Hkv`. Week 05 keeps the general formula exact.

### 7.4 Prefill and decode

- **Prefill:** process prompt positions and populate every layer's cache. Long prompts increase this work.
- **Decode:** process newly generated positions one at a time while reading and extending the cache.

Time to first token (TTFT) includes more than prefill arithmetic: queueing, request transfer, batching/scheduling, kernel launch, and first-token selection can contribute. Time per output token (TPOT) or inter-token latency reflects decode, but cache bandwidth, active batch composition, kernels, and streaming also matter. Official TensorRT-LLM benchmarking documentation separates [TTFT and TPOT/ITL](https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html).

**Desi hook:** the first dhaba order fills the entire table's slip. When one cousin adds lassi, the waiter reads the slip and adds one line. The kitchen still has to scan the relevant order history; the slip does not make the next dish appear in constant time.

### 7.5 What the cache does not do

- It does not make future token choices parallel.
- It does not make attention over a growing prefix constant-time.
- It does not remove FFN/projection work for the new token.
- It does not remain valid after changing the prefix, model weights, layer configuration, position scheme, or certain masks.
- It should normally be used for inference, not ordinary training; official Hugging Face documentation warns that training with caching can cause unexpected behavior ([cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation)).

### 7.6 The highest-value cache correctness test

In evaluation mode and deterministic precision:

1. run the full prefix and record the final-position logits;
2. run the same prefix incrementally with a cache;
3. compare logits at every step;
4. assert close numerical agreement.

A mismatch usually points to position offsets, causal-mask length, cache concatenation axis, head layout, layer ordering, or accidentally stale cache state.

---

## 8. From logits to the next token

Generation controls modify selection from logits; they do not add knowledge or verify facts.

### 8.1 Greedy decoding

$$
token=\arg\max_v Z_v.
$$

It is deterministic for fixed logits and locally optimal. It may repeat or miss a better full sequence.

### 8.2 Temperature

Before softmax:

$$
p(v)=\operatorname{softmax}(Z/\tau)_v.
$$

- `0<τ<1`: sharper distribution;
- `τ>1`: flatter distribution;
- `τ=1`: unchanged;
- “temperature zero” should be implemented as greedy selection, not division by zero.

Temperature affects relative probability, not the ranking of finite logits.

### 8.3 Top-k and top-p

- **Top-k:** retain the `k` highest-logit tokens, mask the rest, then renormalize and sample.
- **Top-p (nucleus):** sort tokens by probability and retain the smallest prefix whose cumulative mass reaches `p`, then renormalize and sample.

Top-k fixes candidate count. Top-p adapts candidate count to confidence.

### 8.4 Beam search

Beam search retains several partial sequences and scores their continuations. It can help structured conditional tasks where sequence likelihood matters, but costs additional compute/memory and often produces conservative open-ended text. Length normalization and stopping rules matter.

### 8.5 Stopping and reproducibility

Specify:

- EOS token IDs;
- maximum new tokens;
- stop strings or structured constraints;
- random seed and sampling generator when reproducibility matters;
- whether repetition penalties or other logit processors run before filtering.

Different libraries may order processors differently. Record the complete generation configuration, not only “temperature 0.7.” See official [Hugging Face generation strategies](https://huggingface.co/docs/transformers/generation_strategies).

**Desi hook:** temperature changes how adventurous the dhaba order is. Top-k limits the menu to `k` dishes. Top-p keeps enough popular dishes to cover most demand. None checks whether the paneer is fresh—that requires evaluation.

---

## 9. Compute, memory, and latency are different ledgers

![Transformer memory buckets and serving latency metrics](assets/memory-latency-accounting.svg)

### 9.1 Dense attention and block compute

For full-sequence standard attention:

- Q/K/V/output projections: roughly `O(BTD²)`;
- attention score/value work: roughly `O(BT²D)`;
- vanilla FFN: roughly `O(BTDDff)`.

The conceptual score tensor is `[B,H,T,T]`, so doubling `T` quadruples pair entries. Optimized exact kernels may avoid materializing that full tensor in high-bandwidth memory; that does not change dense attention's pairwise arithmetic.

Cached decode uses one new query against the current prefix, so the attention part of one step scales linearly with current context length. Across many newly generated tokens, the growing-prefix work accumulates.

### 9.2 Memory buckets

- **weights:** model parameters;
- **activations:** intermediate values, especially expensive in training because backward needs them;
- **gradients and optimizer states:** training-only state;
- **attention temporaries:** score or kernel workspace;
- **KV cache:** inference state growing with active sequence lengths.

Parameter count alone cannot predict peak memory.

### 9.3 Serving clocks

- **TTFT:** request arrival to first output token;
- **TPOT/ITL:** delay for tokens after the first;
- **end-to-end latency:** request arrival to completion;
- **throughput:** total requests or tokens completed per time;
- **goodput:** useful work meeting a service-level target.

Increasing batching can improve throughput while worsening an individual's latency. Always report workload, input/output lengths, batch/concurrency, precision, hardware, software version, percentiles, and whether network/queue time is included.

**Desi hook:** a wedding budget has venue rent, catering, guest transport, decorations, and emergency cash. Reducing decorations does not help if transport is the real bottleneck.

---

## 10. Debugging the full system

### 10.1 Shape ladder

Assert these before large runs:

```text
ids                         [B,T]
residual stream             [B,T,D]
per-head Q/K/V              [B,H,T,Dh]
attention output            [B,T,D]
FFN hidden                  [B,T,Dff]
block output                [B,T,D]
logits                      [B,T,V]
cache K/V per layer         [B,Hkv,Tcache,Dh]
```

### 10.2 Symptom → likely cause

| Symptom | First checks |
|---|---|
| suspiciously excellent training loss, terrible generation | causal-mask direction; shifted targets; future leakage |
| residual-add shape error | head merge; `W_O`; FFN down-projection |
| padding changes real-token output | key-padding mask broadcasting; position IDs; last-real-token selection |
| cached logits differ from full-prefix logits | cache offset, append axis, layer/head order, train/eval mode |
| first cached step works, later steps drift | cache length/mask growth; position index; stale cache mutation |
| generation differs every identical greedy run | dropout still active; nondeterministic kernel; changed prompt formatting |
| all-NaN attention row | fully masked row without an explicit policy |
| NaN logits/loss | invalid mask values, unstable manual softmax, dtype overflow, corrupt weights |
| coherent tokens but wrong architecture behavior | accidental bidirectional attention or missing cross-attention |

### 10.3 Six checks worth memorizing

1. **Residual contract:** every sublayer returns `[B,T,D]`.
2. **Mask location:** block illegal logits before softmax.
3. **Mask meaning:** read permission is separate from loss permission.
4. **Mode:** `eval()` controls dropout; gradient context is separate.
5. **Cache parity:** incremental and full-prefix final-position logits must match closely.
6. **Positions:** cached token `t` must receive position `t`, not position `0`.

---

## 11. The 90-second interview explanation

> Text is tokenized into IDs `[B,T]`; token and position representations produce `[B,T,D]`. Each decoder block first uses masked multi-head self-attention to communicate across allowed earlier positions, then an FFN to compute within each position. Residual connections keep an identity path and LayerNorm controls feature scale; dropout is active only during training. After `L` blocks and a final norm, the LM head maps `[B,T,D]` to logits `[B,T,V]`. Training uses shifted targets and a causal mask so known positions run in parallel. Generation selects one next token at a time. A per-layer KV cache stores earlier contextual K/V tensors because causal future tokens cannot change earlier prefix states; cache memory is `2·L·B·T·Hkv·Dh·bytes`. Greedy or sampling rules convert the final logits into a token, and correctness is checked with shapes, mask tests, and cached-versus-full logit parity.

---

## 12. High-recall map

| Question | Technical answer | Recall hook |
|---|---|---|
| What survives through depth? | residual stream `[B,T,D]` | main highway |
| What mixes positions? | masked attention | society meeting |
| What computes per position? | FFN `D→Dff→D` | family thinks privately |
| What controls feature scale? | LayerNorm over `D` | reset speaking volume |
| What produces token scores? | LM head `D→V` | full menu of IDs |
| What blocks future reads? | causal mask before softmax | no tomorrow's answer key |
| What blocks PAD reads? | key-padding mask | empty bus seats |
| What blocks loss contribution? | loss mask / `ignore_index` | ungraded rows |
| Why is generation sequential? | next prefix depends on selected token | live ball-by-ball commentary |
| Why are K/V cacheable? | earlier causal layer states cannot change | retained dhaba order slip |
| Why can long context be costly? | pairwise attention and linearly growing cache | longer chart to scan/store |
| What changes creativity? | logits selection policy | menu adventurousness |

Reconstruct the system from four verbs:

> **Embed → communicate → compute → score; then select, append, and cache.**

---

## 13. Boundary and next steps

Week 05 is complete when you can reason about the vanilla system and its cache without hiding behind library calls.

Continue to [Week 06](../06-modern-transformer-upgrades/README.md) for:

- RMSNorm;
- RoPE and cached position offsets;
- MHA versus MQA versus GQA;
- SwiGLU;
- optimized attention paths and a complete modern block.

Continue to Week 07 only after that for data windows, cross-entropy implementation, optimizer steps, evaluation, checkpointing, and training the first small model.

Fine-tuning methods, LoRA/QLoRA, quantization, RAG, and serving schedulers are later topics. They are not required to understand this vanilla end-to-end contract.

## Primary and official references

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)
- [BERT](https://arxiv.org/abs/1810.04805)
- [OpenAI generative pre-training paper](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [T5](https://www.jmlr.org/papers/v21/20-074.html)
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859)
- [PyTorch `Transformer`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html)
- [PyTorch `LayerNorm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
- [Hugging Face cache explanation](https://huggingface.co/docs/transformers/main/cache_explanation)
- [Hugging Face cache strategies](https://huggingface.co/docs/transformers/kv_cache)
- [Hugging Face generation strategies](https://huggingface.co/docs/transformers/generation_strategies)
- [TensorRT-LLM serving benchmark metrics](https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html)

[Previous: Self-attention](../04-self-attention-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Visual resources](VISUAL_RESOURCES.md) · [Interview guide](transformers-end-to-end-interview-qna.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)

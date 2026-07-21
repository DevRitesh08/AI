# Building and Training a Small Modern Language Model

> **Core mental model:** language-model training repeatedly turns a text window into many next-token questions, scores the model's answers, and adjusts every parameter that contributed to the error.

Module guide: [README.md](README.md) · Companion lab: [small-modern-llm-training-lab.ipynb](small-modern-llm-training-lab.ipynb) · [Interview Q&A](small-modern-llm-training-interview-qna.md)

## The entire system in one picture

```mermaid
flowchart LR
    TXT["raw text"] --> TOK["tokenize"]
    TOK --> SPLIT["train/validation split"]
    SPLIT --> BATCH["shifted context-target batches"]
    BATCH --> MODEL["decoder-only Transformer"]
    MODEL --> LOGITS["next-token logits"]
    LOGITS --> LOSS["cross-entropy"]
    LOSS --> BACK["backpropagation"]
    BACK --> OPT["AdamW update"]
    OPT -. "repeat" .-> BATCH
    MODEL --> GEN["autoregressive generation"]
```

Read the upper path as training. Text becomes integer tokens, then input-target windows. The model produces logits, the loss measures incorrect probability assignments, and gradients drive an update. Generation reuses the same model one token at a time without targets.

The broader distinction between training and deployment is also captured by this openly licensed workflow:

![Training combines data and an objective to produce a model; inference applies the trained model to new inputs to produce outputs.](https://upload.wikimedia.org/wikipedia/commons/2/24/Workflow_of_a_machine-learning-based_AI_system.png)

*Figure: training versus inference in a machine-learning system. [Wikimedia Commons source page](https://commons.wikimedia.org/wiki/File:Workflow_of_a_machine-learning-based_AI_system.png), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

The figure is deliberately general. In this model, “data and objectives” are token windows plus next-token cross-entropy; “the trained model” is a decoder-only Transformer; and inference is autoregressive sampling.

## 1. The objective: turn one sequence into many questions

An autoregressive language model factorizes sequence probability as

\[
p(x_1,\ldots,x_T)=\prod_{t=1}^{T}p(x_t\mid x_{<t}).
\]

For the string `they enjoy`:

```text
input:   t h e y _ e n j o
target:  h e y _ e n j o y
```

At every column the model predicts the next character. A length-(T) training window therefore provides (T) supervised positions in one forward pass.

### Why the shift is exactly one

The task is (p(x_{t+1}\mid x_{\leq t})). Shifting by two would train a different objective. Not shifting at all would let the model learn to copy the visible token rather than predict its successor.

> **Mnemonic:** **context asks; the one-step shift answers.**

### Causality

A lower-triangular attention pattern ensures position (t) can use positions `≤ t` but not future positions.

```text
        key position
        0 1 2 3
query 0 ✓ · · ·
      1 ✓ ✓ · ·
      2 ✓ ✓ ✓ ·
      3 ✓ ✓ ✓ ✓
```

Masking must occur before softmax, normally by filling disallowed logits with `-inf`.

## 2. Tokenization: a reversible interface, not “understanding”

The notebook uses a character vocabulary:

```python
chars = sorted(set(text))
char_to_id = {ch: i for i, ch in enumerate(chars)}
id_to_char = {i: ch for i, ch in enumerate(chars)}
```

Encoding maps strings to IDs. Decoding reverses the map. The token ID itself has no metric meaning: ID 42 is not “twice” ID 21. The embedding lookup turns IDs into learned vectors.

### Character vs subword tokenization

| Character tokenizer | Subword tokenizer |
|---|---|
| tiny, transparent vocabulary | larger learned vocabulary |
| no unknown characters if vocabulary is complete | handles common fragments efficiently |
| long sequences | shorter sequences |
| must learn spelling and word pieces internally | begins with useful recurring pieces |
| excellent for a first implementation | typical for practical LLMs |

The tokenizer changes the sequence length, vocabulary size, loss scale, and compute budget. Perplexities from different tokenizations should not be compared naively.

### Round-trip invariant

Always verify:

```python
sample = "Hello"
assert decode(encode(sample)) == sample
```

## 3. Split before sampling

Convert the corpus into one integer stream, then split it into non-overlapping train and validation regions:

```text
full token stream
|-------------------- train --------------------|----- validation -----|
```

Random batches should draw wholly from one region. If overlapping windows are generated first and then randomly split, almost-identical contexts can leak across the boundary.

### Batch construction

For batch size (B) and context length (T):

```python
starts = torch.randint(0, len(source) - T, (B,))
x = torch.stack([source[i:i+T] for i in starts])
y = torch.stack([source[i+1:i+T+1] for i in starts])
```

Both `x` and `y` have shape `[B,T]`. The first debugging print should decode one row of each and visually confirm the one-character shift.

> **Intuition:** the batch sampler cuts random strips from a long tape; the target strip begins one notch later.

## 4. From IDs to logits: trace every shape

Use the notebook configuration as a running example:

```text
B=64, T=256, D=256, layers=4, query heads=8, KV heads=2, head width=32
```

```mermaid
flowchart TD
    IDs["IDs [B,T]"] --> E["token embedding [B,T,D]"]
    E --> N1["RMSNorm [B,T,D]"]
    N1 --> A["RoPE GQA [B,T,D]"]
    A --> R1["residual add [B,T,D]"]
    R1 --> N2["RMSNorm [B,T,D]"]
    N2 --> F["SwiGLU [B,T,D]"]
    F --> R2["residual add [B,T,D]"]
    R2 --> REP["repeat block × 4"]
    REP --> FN["final RMSNorm"]
    FN --> LM["LM head [B,T,V]"]
```

The residual stream always stays `[B,T,D]`. Attention temporarily splits it:

| Tensor | Shape |
|---|---:|
| Q | `[B,8,T,32]` |
| K, V before sharing | `[B,2,T,32]` |
| attention scores | `[B,8,T,T]` |
| attention output after merge | `[B,T,256]` |
| logits | `[B,T,V]` |

The architecture uses four common modern components: RMSNorm, RoPE, GQA, and SwiGLU. Their primary references are [RMSNorm](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html), [RoPE](https://arxiv.org/abs/2104.09864), [GQA](https://arxiv.org/abs/2305.13245), and [SwiGLU](https://arxiv.org/abs/2002.05202).

### Division of labor inside a block

- **attention:** communication between positions;
- **SwiGLU:** computation within each position;
- **residual paths:** persistent shared workspace;
- **RMSNorm:** scale control before each side branch;
- **RoPE:** position-dependent phase in Q/K similarity;
- **GQA:** fewer K/V heads than query heads.

> **Mnemonic:** **communicate, compute, carry.** Attention communicates; the MLP computes; residuals carry.

## 5. Cross-entropy: reward probability on the observed token

For vocabulary logits (z\in\mathbb{R}^{V}) and correct target (y),

\[
\mathcal{L}=-\log\frac{e^{z_y}}{\sum_j e^{z_j}}.
\]

`F.cross_entropy` performs log-softmax plus negative log-likelihood in a numerically stable form. The notebook flattens `[B,T,V]` logits to `[B×T,V]` and `[B,T]` targets to `[B×T]`.

### The random baseline

If the model assigns uniform probability (1/V), then

\[
\mathcal{L}_{\text{uniform}}=-\log(1/V)=\log V.
\]

For 65 characters, `log(65) ≈ 4.17`. An initial loss in that neighborhood is a useful wiring check. It is not required to be exact because random logits are not perfectly uniform.

### Perplexity

\[
\operatorname{PPL}=e^{\mathcal{L}}.
\]

Perplexity can be read as an effective branching factor under the model. It depends on tokenization, so compare it only when data processing and vocabulary are aligned.

> **Intuition:** cross-entropy asks, “how surprised was the model by the token that actually appeared?”

## 6. The six-step training dance

```mermaid
flowchart LR
    B["1. get batch"] --> F["2. forward"]
    F --> Z["3. zero gradients"]
    Z --> BP["4. backward"]
    BP --> C["5. clip"]
    C --> S["6. optimizer step"]
```

```python
x, y = get_batch("train", batch_size, context_length)
logits, loss = model(x, y)
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

### Memory aid: **Get → Guess → Clear → Blame → Guard → Nudge**

- **Get:** sample data.
- **Guess:** forward pass and loss.
- **Clear:** remove old gradients.
- **Blame:** backpropagate responsibility.
- **Guard:** clip an unusually large global gradient norm.
- **Nudge:** update the weights.

This is an intuition aid for the standard loop.

### Why clear gradients?

PyTorch accumulates into `.grad`. This is useful for deliberate gradient accumulation, but otherwise old gradients contaminate the next step.

### Why AdamW?

Adam keeps exponential moving averages of gradients and squared gradients, producing adaptive per-parameter updates. AdamW decouples weight decay from those moment estimates. See the official [`torch.optim.AdamW`](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

Weight decay is a hyperparameter, not a universal `0.1`. Biases and normalization parameters are often excluded in larger training recipes; the teaching notebook keeps one optimizer group for clarity.

### Why gradient clipping?

Global-norm clipping rescales gradients only when their combined norm exceeds a threshold. It is a guardrail for spikes, not a cure for a wrong learning rate, numerical overflow, broken data, or incorrect loss.

## 7. Evaluation: two switches, separate purpose

```python
@torch.no_grad()
def estimate_loss():
    model.eval()
    ...
    model.train()
```

- `model.eval()` disables training behavior such as dropout.
- `torch.no_grad()` avoids building a backward graph.

Use both. Average several independently sampled validation batches because one batch is noisy.

### Read train and validation together

| Observation | Likely interpretation |
|---|---|
| both losses high | underfitting, optimization issue, or insufficient training |
| train falls, validation also falls | useful learning |
| train falls, validation rises | overfitting |
| both become NaN | numerical instability or invalid data |
| loss never beats `log(V)` | wiring, optimization, or capacity problem |

Validation is an estimator. Small validation sets or too few evaluation batches produce high variance.

## 8. Debugging before scaling

Use a ladder. Do not launch a long run until every rung passes.

### Rung 1: data

- round-trip encode/decode works;
- one decoded target equals input shifted by one;
- train and validation regions are separate.

### Rung 2: shapes and causality

- logits are `[B,T,V]`;
- targets are `[B,T]`;
- `D % Hq == 0`;
- `Hq % Hkv == 0`;
- head width is even for RoPE;
- changing future tokens does not change earlier outputs in eval mode.

### Rung 3: one-batch overfit

Freeze one small batch and train until its loss becomes very small. If the model cannot memorize one batch, more data and more compute will not fix the implementation.

### Rung 4: tiny real run

Run a few hundred steps, log loss and gradient norm, evaluate periodically, and generate samples from a fixed prompt.

### Rung 5: only then scale

Increase model width, depth, context, batch size, and steps one at a time.

### Memory aid: **Data → Shapes → One batch → Tiny run → Scale**

This order localizes bugs quickly.

## 9. Autoregressive generation

Generation repeatedly feeds the current context into the model, reads only the last-position logits, samples a token, appends it, and repeats.

```mermaid
flowchart LR
    P["prompt"] --> M["model"]
    M --> L["last-position logits"]
    L --> T["temperature / filter"]
    T --> S["sample next token"]
    S --> A["append"]
    A -. "next step" .-> M
```

### Temperature

\[
p_i=\operatorname{softmax}(z_i/\tau).
\]

- (\tau<1): sharper, more repeatable distribution;
- (\tau=1): unchanged logits;
- (\tau>1): flatter, more random distribution.

Temperature does not add knowledge. It only changes how probability mass is distributed at sampling time.

> **Mnemonic:** **temperature changes courage, not competence.**

### Top-k

Top-k keeps only the (k) highest logits before sampling. It prevents very low-probability tokens from being selected but can create abrupt cutoffs. Top-p instead selects the smallest set whose cumulative probability reaches a threshold.

### Context window and KV cache

The teaching generator recomputes the active context at every step and crops to `max_seq_len`. A production decoder stores past K/V tensors so each new token does not reprocess the entire prefix. GQA reduces the size of that cache by using fewer KV heads.

## 10. Weight tying and parameter accounting

The notebook sets

```python
self.lm_head.weight = self.token_embedding.weight
```

Input embeddings and output vocabulary weights then refer to the same parameter. This reduces parameter count and uses one learned token geometry for lookup and scoring.

Do the assignment before optimizer creation so the optimizer sees the final parameter graph. When loading checkpoints, recreate the architecture and tying relationship consistently.

Parameter count is not runtime memory. Training also stores gradients, optimizer states, activations, temporary kernels, and the data batch. For AdamW in float32, optimizer states alone can consume roughly two additional parameter-sized buffers, before counting implementation details.

## 11. What this experiment teaches—and what it does not

It demonstrates:

- dense supervision from shifted text;
- causal self-attention;
- a complete forward/backward/update path;
- modern block components from first principles;
- validation and autoregressive sampling.

It does not demonstrate:

- production-scale data quality;
- broad factual knowledge or reasoning;
- competitive tokenization;
- long-context reliability;
- safe or aligned behavior;
- optimized inference.

A tiny Shakespeare model can imitate local character and formatting statistics. Fluent-looking samples are not evidence of general understanding.

## 12. Practical configuration guide

| Constraint | First knob to reduce | Consequence |
|---|---|---|
| out of memory | batch size | noisier gradient estimate |
| attention memory too high | context length | shorter dependencies |
| model too slow | width/layers | lower capacity |
| CPU-only | all three plus eval steps | faster feedback, weaker samples |
| severe overfitting | steps/model size; consider dropout | less memorization |
| unstable loss | learning rate, precision, clipping, data checks | slower but safer optimization |

Do not change five knobs simultaneously. Keep a small experiment log with configuration, seed, train loss, validation loss, runtime, and a fixed-prompt sample.

## Best references

- [nanoGPT](https://github.com/karpathy/nanoGPT) — compact practical training and Shakespeare examples
- [nanoGPT training loop](https://github.com/karpathy/nanoGPT/blob/master/train.py)
- [MicroGPT Visualized](https://microgpt.jtauber.com/) — interactive progression from counting to autograd and attention
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [PyTorch scaled-dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## One-screen recall

```text
Objective: predict the next token at every position
Targets:   the same sequence shifted left by one
Model:     embed → modern decoder blocks → norm → vocabulary logits
Loss:      cross-entropy; random baseline ≈ log(vocabulary size)
Train:     Get → Guess → Clear → Blame → Guard → Nudge
Validate:  eval mode + no gradients + several batches
Debug:     Data → Shapes → One batch → Tiny run → Scale
Generate:  last logits → temperature/filter → sample → append → repeat
```

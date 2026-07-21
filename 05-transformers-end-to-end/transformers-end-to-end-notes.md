# Transformers End to End: Text → Context → Next Token

These notes connect the full path from raw text to autoregressive generation. For spoken practice, use the [interview guide](transformers-end-to-end-interview-qna.md).

## The entire journey

The Transformer never receives words directly. It receives token IDs, turns them into vectors, adds position, repeatedly contextualizes those vectors, and predicts the next-token distribution.

```mermaid
flowchart LR
    A["Raw text"] --> B["Tokenizer"]
    B --> C["Token IDs<br/>[B,T]"]
    C --> D["Embeddings<br/>[B,T,D]"]
    D --> E["Position signal"]
    E --> F["N × Transformer blocks"]
    F --> G["LM head<br/>[B,T,V]"]
    G --> H["Next-token probabilities"]
    H -->|"sample and append"| A
```

`B` is batch size, `T` sequence length, `D` model width, and `V` vocabulary size. During training, every position predicts its known next token. During generation, the final arrow loops one token at a time.

### Desi memory scene

Imagine ordering at a busy dhaba:

- The **tokenizer** breaks the spoken order into items the kitchen recognizes.
- The **embedding** turns each item code into a rich recipe card.
- **Position** records the order sequence: starter before main course matters.
- **Attention** checks which earlier instructions affect the current dish.
- The **KV cache** is the waiter's order slip, so the whole table need not repeat its order.

---

## 1. Tokenization chooses the model's alphabet

| Unit | Strength | Weakness |
|---|---|---|
| Character or byte | Represents arbitrary text | Long sequences; basic patterns must be learned |
| Whole word | Short, readable sequences | Huge vocabulary; rare and new words are awkward |
| Subword | Reuses frequent pieces and decomposes rare strings | Splits can be unintuitive and language-dependent |

Subword tokenization lets common strings stay compact while uncommon strings decompose into reusable pieces. BPE was adapted to neural translation so rare words could be represented as subword sequences rather than one unknown symbol ([Sennrich, Haddow & Birch](https://arxiv.org/abs/1508.07909)).

```mermaid
flowchart TD
    A["Begin with small symbols"] --> B["Count adjacent pairs"]
    B --> C["Merge the most useful pair"]
    C --> D["Add it to the vocabulary"]
    D --> E{"Budget reached?"}
    E -->|"No"| B
    E -->|"Yes"| F["Freeze tokenizer"]
```

The diagram answers where subwords come from: corpus frequency, not hand-labelled grammar. A merge may resemble a root or suffix, but linguistic purity is not the objective.

> **Precise correction:** BPE alone does not guarantee zero unknown tokens. Byte-level coverage or an explicit character/byte fallback makes arbitrary input representable.

### Desi example: code-mixed text

For `Riya ka UPI payment fail ho gaya`, frequent pieces such as ` payment` may remain whole while a rarer transliterated word splits. A longer split does not prove that the model “doesn't know Hindi.” The real questions are token efficiency, training coverage, and how often those pieces appeared in useful contexts.

Tokenization affects cost and behavior:

- More tokens mean more attention work and less text in a fixed context.
- A larger vocabulary increases the embedding and output-head size.
- Names, code, numbers, and multilingual strings fragment differently.
- Number segmentation can make digit-level rules harder, but tokenization alone does not explain every arithmetic failure.
- The tokenizer is part of the checkpoint. Changing token-to-ID mappings invalidates learned embedding rows.

### Boundaries, spaces, and contractions

Tokenizers often encode word boundaries explicitly—for example with a leading-space marker—but the exact convention depends on the tokenizer. Therefore `cat` at the start of text and ` cat` after a space may map differently. Contractions may split into reusable pieces, but do not assume every split follows grammar. Always inspect the actual tokenizer when debugging prompts, offsets, or token budgets.

---

## 2. Embeddings give token IDs a starting meaning

A token ID is an address, not a meaningful magnitude. ID `900` is not “more semantic” than ID `12`. The trainable matrix `E ∈ R^(V×D)` stores one vector per vocabulary item.

```text
token IDs:       [B,T]
embedding table: [V,D]
lookup result:   [B,T,D]
```

During training, used rows receive gradient updates. Tokens appearing in similar predictive contexts often develop related geometry, as demonstrated by learned word vectors ([Mikolov et al.](https://arxiv.org/abs/1301.3781)). Individual dimensions usually do not have clean names; meaning is distributed across the vector.

Classic embedding analogies such as `king − man + woman ≈ queen` illustrate that some relationships can appear as approximate vector offsets. Treat this as a property observed in particular embedding spaces, not a guaranteed law. The same geometry can expose social bias—an important reminder that embeddings reflect training data rather than objective truth.

The same input row for `bank` is retrieved in:

- `The bank approved my UPI refund.`
- `We drank chai on the river bank.`

This is the **polysemy problem**: one surface form has multiple meanings. Attention later produces different contextual representations by mixing different neighbors.

> **High-recall line:** IDs choose a row; embeddings supply the starting card; attention rewrites the card using the current sentence.

Many models tie the input embedding weights to the final vocabulary projection. This saves parameters and connects the input and output spaces, though dimension and scaling details must match.

---

## 3. Position prevents order blindness

Content-only self-attention is **permutation-equivariant**: permuting input tokens permutes the corresponding outputs. It has no independent knowledge that one token was first and another fifth. Yet `dog bites man` and `man bites dog` describe different events.

The original Transformer added deterministic sinusoidal vectors ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)):

$$PE(pos,2i)=\sin\left(pos/10000^{2i/D}\right)$$

$$PE(pos,2i+1)=\cos\left(pos/10000^{2i/D}\right)$$

Different dimension pairs oscillate at different frequencies. The encoding adds no learned parameters. The mathematical function can be evaluated beyond the training length, but that does not guarantee the model will behave well there.

| Method | Where position enters | Main idea |
|---|---|---|
| Learned absolute | Added to the residual stream | Learn one vector per position |
| Sinusoidal | Added to the residual stream | Fixed multi-frequency signal |
| Relative bias | Added to attention scores | Represent token distance directly |
| RoPE | Rotates Q and K | Make matching depend on relative offset |
| ALiBi | Adds distance penalties to scores | Prefer nearby history by head |

RoPE is described in [RoFormer](https://arxiv.org/abs/2104.09864). During cached decoding, every position method must receive the correct new-token offset.

### Desi example: railway seats

The passenger name is content; coach and berth numbers are position. `RAC 12 in S3` and `RAC 12 in S8` are not interchangeable even though the passenger details are identical.

---

## 4. Self-attention is learned soft retrieval

Each token creates three projections:

$$Q=XW_Q, \qquad K=XW_K, \qquad V=XW_V$$

- **Query:** what this position seeks.
- **Key:** how this position can be matched.
- **Value:** the content returned if selected.

The memory hook is **Q asks, K matches, V answers**.

### Desi example: UPI support desk

A complaint saying “money deducted but merchant not paid” is the query. Ticket labels such as `deducted`, `pending`, and `merchant` are keys. The actual case details and resolution steps are values. Similar labels receive larger weights, and their resolution content is blended into the answer.

```mermaid
flowchart LR
    X["X [B,T,D]"] --> Q["Q [B,H,T,Dh]"]
    X --> K["K [B,H,T,Dh]"]
    X --> V["V [B,H,T,Dh]"]
    Q --> S["QKᵀ / √Dh<br/>[B,H,T,T]"]
    K --> S
    S --> M["Apply masks"]
    M --> P["Row-wise softmax"]
    P --> O["P × V<br/>[B,H,T,Dh]"]
    V --> O
```

The visual shows where the weights originate: Q and K form compatibility scores; masks remove illegal reads; softmax normalizes each query row; the weights retrieve a mixture of V.

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_h}}+M\right)V$$

If Q/K components have roughly unit variance, dot-product variance grows with head width `d_h`. Dividing by `sqrt(d_h)` helps prevent softmax saturation.

### Mask before softmax

In a decoder-only model, position `t` may read positions `≤t`, not the future. Blocked logits receive a very negative value before normalization.

```text
Railway-chart memory hook: a passenger may read rows already printed,
not future allocations.

query 0: ✓ · · ·
query 1: ✓ ✓ · ·
query 2: ✓ ✓ ✓ ·
query 3: ✓ ✓ ✓ ✓
```

Padding masks serve a different purpose: they block artificial padding positions. Some batches require both masks.

> Attention weights expose one mixing step, not the model's complete explanation. Residual paths, FFNs, other heads, and later layers also carry information.

### Original architecture image

The figure below provides the classical encoder–decoder map. Read each tall stack from bottom to top: embeddings and position enter repeated blocks; attention communicates across positions; the feed-forward sublayer transforms each position; the decoder also uses causal self-attention and cross-attention.

![Original Transformer encoder–decoder architecture with attention and feed-forward stacks](https://commons.wikimedia.org/wiki/Special:Redirect/file/Attention%20Is%20All%20You%20Need%20-%20Encoder-decoder%20Architecture.png?width=960)

*Figure: Transformer architecture from Vaswani et al. Reproduced via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Attention_Is_All_You_Need_-_Encoder-decoder_Architecture.png), credited to Google, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The original paper grants scholarly reproduction with attribution.*

---

## 5. Multi-head attention creates multiple matching spaces

With `H` heads and `D` divisible by `H`, each head width is `Dh=D/H`.

```text
X                    [B,T,D]
project Q/K/V        [B,T,D]
split heads          [B,H,T,Dh]
attention per head   [B,H,T,Dh]
concat heads         [B,T,D]
output projection    [B,T,D]
```

Different learned projections let heads form different similarity spaces. Some may capture local, positional, syntactic, or copying patterns, but roles are not assigned by humans and heads can be redundant.

### Desi example: cricket selection panel

One scout checks technique, another fitness, another spin performance. Their reports are combined. More scouts are not automatically better: at fixed total capacity, each scout receives a smaller notebook.

---

## 6. Attention is only half the block

```mermaid
flowchart TD
    X["Residual stream x<br/>[B,T,D]"] --> N1["Norm"]
    N1 --> A["Masked multi-head attention"]
    A --> R1["Add residual"]
    X --> R1
    R1 --> N2["Norm"]
    N2 --> F["FFN<br/>D → Dff → D"]
    F --> R2["Add residual"]
    R1 --> R2
    R2 --> Y["Next block"]
```

This pre-norm diagram shows how information survives depth. Residual paths provide an identity route. Attention communicates across token positions. The FFN performs nonlinear computation independently at each position using shared weights. Stacking blocks alternates **communication across tokens** with **computation within each token**.

### Desi memory hook

Think of an apartment society meeting. Attention is residents exchanging relevant information. The FFN is each resident privately processing what they heard. The residual connection keeps their original notes so useful information is not erased at every meeting.

Modern decoder-only models often use pre-norm, RMSNorm, RoPE, gated FFNs, and GQA. See [modern Transformer upgrades](../06-modern-transformer-upgrades/modern-transformer-upgrades-notes.md).

---

## 7. Training and generation use the model differently

For `[z0,z1,...,zT]`:

```text
input:  [z0, z1, ..., z(T-1)]
target: [z1, z2, ..., zT]
```

Training uses teacher forcing and a causal mask, so all positions can be computed in parallel without seeing future targets. Generation must choose one next token before the following position exists, so it is sequential.

---

## 8. KV cache: reuse the prefix, pay with memory

Past states at a layer cannot change when future tokens are appended in a causal model. Their projected K/V tensors can therefore be stored.

```mermaid
sequenceDiagram
    participant P as Prompt
    participant C as KV cache
    participant N as New token
    P->>C: Prefill and store prompt K,V
    N->>C: Compute new Q,K,V
    C-->>N: Return cached history
    N->>N: Attend and predict
    N->>C: Append new K,V
```

- **Prefill:** process the prompt and populate the cache. This strongly affects time to first token.
- **Decode:** read the cache, compute one new token, append its K/V. This affects inter-token latency.

### Desi example: dhaba order slip

When one cousin adds a lassi, the waiter reads the existing slip and adds one line. Retaking the entire family's order would be prefix recomputation.

Approximate cache elements:

$$2 \times L \times B \times T \times H_{kv} \times d_h$$

`2` is K and V, `L` layers, and `H_kv` key/value heads. Multiply by bytes per element. Do not multiply by both `D` and number of heads; `D=H×d_h`, so that double-counts.

Caching does not make decode attention constant-time: each new query still reads a growing history. GQA reduces cache memory by using fewer K/V than query heads ([GQA](https://arxiv.org/abs/2305.13245)).

---

## 9. Complexity and production reality

- Full training attention performs roughly `O(T²D)` score/value work.
- The conceptual score tensor is `[B,H,T,T]`.
- Fused attention can avoid writing that whole matrix to slow memory without changing the math. PyTorch SDPA can select optimized kernels ([PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)).
- Cached decode uses one new query against `T` history positions per step.
- Memory bandwidth, batch size, precision, cache layout, and kernels can dominate theoretical FLOPs.

---

## 10. Encoder, decoder, and encoder–decoder families

“Transformer” names a building block, not one single model layout. Interviewers often test whether the attention direction and training objective match the architecture.

```mermaid
flowchart TD
    T["Transformer family"] --> E["Encoder-only<br/>bidirectional self-attention"]
    T --> D["Decoder-only<br/>causal self-attention"]
    T --> ED["Encoder–decoder"]
    E --> EU["Understand or label complete input<br/>BERT-style masked-token objectives"]
    D --> DU["Continue a sequence<br/>GPT-style next-token objective"]
    ED --> EDU["Transform one sequence into another<br/>translation, summarization, T5-style text-to-text"]
```

The visual's decision is simple: can a position read both sides, only its past, or a separately encoded input?

| Family | Attention pattern | Typical training signal | Strong fit |
|---|---|---|---|
| Encoder-only | Bidirectional self-attention | Masked-token or supervised task loss | Classification, extraction, embeddings |
| Decoder-only | Causal self-attention | Next-token prediction | Completion, chat, code generation |
| Encoder–decoder | Bidirectional encoder + causal decoder + cross-attention | Conditional next-token prediction | Translation, summarization, structured transformation |

[BERT](https://arxiv.org/abs/1810.04805) is the classic encoder example. [T5](https://arxiv.org/abs/1910.10683) frames many tasks as text-to-text using an encoder–decoder.

### Self-attention versus cross-attention

- **Self-attention:** Q, K, and V come from the same sequence.
- **Cross-attention:** decoder Q comes from the current decoder states; K and V come from encoder outputs.

**Desi hook:** A student solving from memory uses self-attention. A student writing an answer while consulting a fully read passage uses cross-attention.

---

## 11. Padding, special tokens, and masks in real batches

Examples rarely have equal length, but accelerator tensors are rectangular. Padding fills shorter sequences to a common length; truncation cuts sequences that exceed a chosen budget ([Hugging Face padding and truncation](https://huggingface.co/docs/transformers/en/pad_truncation)).

```text
tokens:
[BOS, chai, please, EOS, PAD, PAD]
[BOS, one, masala, dosa, please, EOS]

attention_mask:
[ 1,    1,      1,   1,   0,   0]
[ 1,    1,      1,   1,      1,   1]
```

Important distinctions:

- A **padding mask** stops real tokens from reading fake padding keys.
- A **causal mask** stops tokens from reading future positions.
- A **loss mask** or `ignore_index` prevents padding or prompt-only positions from contributing to the objective.
- `BOS`, `EOS`, `PAD`, and separator tokens have model-specific meanings. Never assume their IDs.
- Left versus right padding can change generation position IDs and last-token selection. Follow the model's tokenizer contract.
- Truncation is semantic data loss. For paired inputs, decide which side may be shortened.
- Packing several documents into one window improves utilization, but document boundaries need EOS tokens and sometimes block-diagonal attention to prevent unintended cross-document leakage.

**Desi hook:** Padding adds empty seats so every bus row has the same width. The attention mask tells conductors not to ask empty seats for tickets; the loss mask tells the examiner not to grade them.

---

## 12. Parameter and memory accounting

Ignoring biases and grouped-query details, one standard attention layer with model width `D` has approximately:

$$W_Q+W_K+W_V+W_O \approx 4D^2$$

A plain FFN with hidden width `D_ff` has approximately:

$$W_{up}+W_{down} \approx 2D D_{ff}$$

The embedding table has `V×D` parameters. An untied output head adds another `D×V`; weight tying reuses the embedding matrix.

For `D=768`, `D_ff=3072`, and `V=50,000`:

| Component | Approximate parameters |
|---|---:|
| Attention per block | `4×768² ≈ 2.36M` |
| FFN per block | `2×768×3072 ≈ 4.72M` |
| Embedding table | `50,000×768 = 38.4M` |

This is why the FFN can hold more block parameters than attention even though attention receives more conceptual attention.

Memory has different buckets:

- **Weights:** dominant for single-request inference in large models.
- **KV cache:** grows with batch and active context.
- **Activations:** a major training cost because backward needs intermediate values.
- **Gradients and optimizer states:** training-only; often several times the weight storage depending on precision and optimizer.

**Desi hook:** A wedding budget is not only venue rent. Catering, guest transport, decorations, and emergency cash are separate memory buckets. Optimizing the wrong bucket may change nothing.

---

## 13. From logits to text: decoding controls

The LM head returns logits, not probabilities. During training, stable cross-entropy consumes logits directly. During generation, a decoding rule selects a token.

```mermaid
flowchart LR
    L["Logits over V tokens"] --> T["Temperature scaling"]
    T --> F["Optional top-k / top-p filter"]
    F --> S{"Selection"}
    S -->|"argmax"| G["Greedy token"]
    S -->|"sample"| R["Random token from filtered distribution"]
    S -->|"keep several paths"| B["Beam search"]
```

- **Greedy:** choose argmax. Deterministic and fast, but locally optimal only.
- **Temperature:** divide logits by `τ`. Lower than 1 sharpens; greater than 1 flattens. Treat `τ=0` as greedy instead of dividing by zero.
- **Top-k:** retain the `k` highest-scoring tokens.
- **Top-p:** retain the smallest sorted set reaching cumulative probability `p`.
- **Beam search:** keep multiple high-scoring sequences. Common in constrained sequence tasks; it can produce dull text and costs extra memory/compute for open-ended chat.
- **Stopping:** EOS, maximum new tokens, stop strings, or task-specific constraints must be handled explicitly.

These controls change diversity, not knowledge. A low temperature can make a wrong belief consistently wrong. See the official [generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies).

**Desi hook:** Temperature controls adventurousness at a dhaba. Top-k limits the menu to `k` dishes. Top-p keeps enough popular dishes to cover most demand. None checks whether the kitchen used fresh ingredients—that is an accuracy/evaluation problem.

---

## 14. Efficient attention and serving

Optimization names solve different bottlenecks; do not mix them together.

| Technique | What it changes | What it does **not** promise |
|---|---|---|
| FlashAttention | Tiles exact attention to reduce HBM↔SRAM traffic | Does not change dense attention's quadratic arithmetic |
| MQA | All query heads share one K/V head | May trade some quality/capacity for a much smaller cache |
| GQA | Groups query heads around fewer K/V heads | Does not remove attention over sequence length |
| Sliding-window attention | Restricts reads to nearby history | Can lose distant information |
| PagedAttention | Stores KV cache in non-contiguous blocks | Does not alter model mathematics |
| Continuous batching | Inserts/removes requests during serving | Adds scheduler and cache-management complexity |
| Quantization | Stores weights or cache in fewer bits | Can affect quality and may add dequantization overhead |

[FlashAttention](https://arxiv.org/abs/2205.14135) is an IO-aware **exact** attention algorithm. [GQA](https://arxiv.org/abs/2305.13245) uses an intermediate number of K/V heads between MHA and MQA. [PagedAttention](https://arxiv.org/abs/2309.06180) addresses KV-cache fragmentation for serving many variable-length requests.

```mermaid
flowchart LR
    R["Incoming requests"] --> B["Continuous batcher"]
    B --> P["Prefill work"]
    B --> D["Decode work"]
    P --> K["Paged / managed KV cache"]
    D <--> K
    D --> O["Stream tokens"]
```

Read this as a restaurant: the batcher seats new tables without waiting for every existing table to finish; prefill records the initial orders; decode delivers one next item; paged cache organizes order slips without reserving one huge contiguous cupboard per table.

Track at least four serving metrics:

- **TTFT:** time to first token; prompt/prefill sensitive.
- **Inter-token latency or TPS:** decode responsiveness.
- **Throughput:** total tokens or requests served per unit time.
- **Memory/cost per active request:** strongly affected by context and cache strategy.

Dynamic, static, offloaded, and quantized caches trade memory, compilation compatibility, and latency differently ([Hugging Face cache strategies](https://huggingface.co/docs/transformers/kv_cache)).

---

## 15. Fine-tuning and quantization boundary

Transformer interviews often move from architecture to “how would you adapt this model on limited hardware?”

| Method | Updated during training | Main tradeoff |
|---|---|---|
| Full fine-tuning | All model parameters | Highest memory and checkpoint cost; maximum freedom |
| LoRA | Small low-rank adapter matrices | Much fewer trainable parameters; rank/module choices matter |
| QLoRA | LoRA adapters over a frozen quantized base | Lower base-memory footprint; extra quantization and kernel constraints |

LoRA represents a weight update as a low-rank product, commonly written `ΔW=BA`, while freezing the original matrix ([LoRA](https://arxiv.org/abs/2106.09685)). QLoRA backpropagates through a frozen quantized model into trainable adapters ([QLoRA](https://arxiv.org/abs/2305.14314)). For deployment, adapters may be loaded separately or merged when compatible with the serving path.

**Desi hook:** Full fine-tuning rebuilds the entire kurta. LoRA stitches a small tailored panel onto it. QLoRA stores the base kurta tightly folded while tailoring only the added panel.

Quantization is not one switch. Weight-only quantization, activation quantization, and KV-cache quantization affect different memory and compute paths. Always report precision, calibration method, hardware/kernel support, latency, memory, and task-quality change.

> **Scope boundary:** These notes now cover the Transformer-specific foundation expected of an AI engineer. RAG design, evaluation, safety, data pipelines, distributed training, and agent/tool systems are separate interview domains and need their own notes.

---

## 16. Common traps corrected

| Tempting statement | Better version |
|---|---|
| “BPE never produces unknowns.” | Byte coverage or fallback prevents unknowns; BPE is the merge procedure. |
| “Attention sees an unordered set.” | Content-only attention is permutation-equivariant. |
| “Every token always gets some weight.” | Masks can force exact zeros. |
| “Each head has one clear role.” | Specialization is learned; redundancy is common. |
| “Old K/V stay valid because the ID is unchanged.” | Causal prefix states at that layer are unchanged by future tokens. |
| “KV cache makes decoding O(1).” | It avoids prefix recomputation; the new query still reads history. |
| “Attention is the whole Transformer.” | Blocks also need residuals, norms, and FFNs. |
| “Attention weights explain the prediction.” | They show one operation, not the complete causal path. |

---

## 17. Implementation skeleton and checks

```python
# x: [B,T,D]
qkv = qkv_proj(norm1(x))
q, k, v = qkv.chunk(3, dim=-1)
q, k, v = split_heads(q), split_heads(k), split_heads(v)
q, k = apply_position_method(q, k)
a = scaled_dot_product_attention(q, k, v, is_causal=True)
x = x + out_proj(merge_heads(a))
x = x + ffn(norm2(x))
```

Five high-value tests:

1. Assert every intermediate shape on a tiny batch.
2. Verify unmasked attention rows sum to approximately one.
3. Verify future-token weights are zero.
4. Compare cached token-by-token logits with full-prefix logits in evaluation mode.
5. Overfit one tiny sequence to validate the entire training path.

---

## 18. One-page recall map

| Stage | Shape change | Job | Desi hook |
|---|---|---|---|
| Tokenizer | text → `[B,T]` | Choose discrete units | Kitchen-recognized order items |
| Embedding | `[B,T]` → `[B,T,D]` | Starting vectors | Item code → recipe card |
| Position | shape unchanged | Encode order | Coach and berth number |
| Q/K/V | residual → heads | Search, match, content | UPI complaint desk |
| Attention | scores → mixed V | Contextualize | Ask, match, answer |
| FFN | `D→Dff→D` | Per-token computation | Resident thinks privately |
| LM head | `[B,T,D]→[B,T,V]` | Next-token logits | Menu of next choices |
| KV cache | stores past K/V | Avoid recomputation | Waiter's order slip |
| Model family | choose attention direction | Match task and objective | Read passage vs write continuation |
| Padding/masks | rectangular safe batches | Block fake/future positions | Empty bus seats |
| Decoding | logits → selected token | Control diversity and stopping | Dhaba menu filtering |
| Serving | schedule and manage cache | Balance latency/throughput | Seat many restaurant tables |
| LoRA/QLoRA | train small adapters | Adapt under memory limits | Tailor a panel, not whole kurta |

Reconstruct everything from four lines:

1. **Tokenizer chooses the alphabet.**
2. **Embedding gives a starting vector; position says where it sits.**
3. **Q asks, K matches, V answers; multiple heads do this in different spaces.**
4. **Residual blocks refine the sequence; the LM head and decoding rule choose the next token; cache and serving systems make repeated decoding practical.**

## Primary references

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
- [BERT](https://arxiv.org/abs/1810.04805)
- [T5](https://arxiv.org/abs/1910.10683)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [PagedAttention](https://arxiv.org/abs/2309.06180)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)

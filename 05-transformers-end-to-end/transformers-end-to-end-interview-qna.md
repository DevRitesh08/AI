# Transformers End to End — AI Engineering Interview Guide

[Previous: Self-attention interview guide](../04-self-attention-from-scratch/self-attention-from-scratch-interview-qna.md) · [Module guide](README.md) · [Notes](transformers-end-to-end-notes.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)

These questions focus on recurring **how, why, when, shape, cost, and failure** themes. The selection is informed by the [Machine Learning Interviews Book](https://huyenchip.com/ml-interviews-book/)—whose questions emphasize how/why/when and real failure cases—and [Deep Learning Interviews](https://arxiv.org/abs/2201.00650). Technical answers are checked against primary papers and official framework documentation.

Week 03 owns tokenization/embedding depth. Week 04 owns the Q/K/V derivation and attention implementation. This guide tests whether you can assemble and operate the complete vanilla Transformer system.

## Answer framework: **Purpose → Mechanism → Shape → Cost → Check**

A strong spoken answer usually does five things:

1. names the problem the component solves;
2. explains the data flow;
3. gives one decisive tensor shape;
4. states a trade-off or cost;
5. ends with a correctness test.

---

## Q1. Walk me through a decoder-only language model from text to the next token.

**Short answer — say this:** A tokenizer maps text to IDs `[B,T]`. Token and position representations create `[B,T,D]`. `L` causal Transformer blocks contextualize the sequence without changing that residual shape. A final norm and LM head produce logits `[B,T,V]`; a decoding rule selects from the final position, appends one token, and repeats.

**Build it out:** Each block contains masked multi-head self-attention for cross-token communication, an FFN for per-token nonlinear computation, residual additions, normalization, and training-time dropout. The LM head scores vocabulary IDs; it does not directly output text. Training can score all known positions together, while generation creates unknown positions sequentially.

**Layman's model:** Convert each order item into a kitchen code, let all allowed parts of the order coordinate, privately process each item, then score the full menu for what should be added next.

**Desi recall:** A live cricket commentator reads the scorecard, predicts the next line, writes it, and only then has the prefix for the following line.

**Trap / likely follow-up:** “The Transformer outputs probabilities.” Better: it outputs logits; softmax or stable cross-entropy interprets them later.

---

## Q2. What exactly is inside one vanilla decoder block?

**Short answer — say this:** A vanilla decoder block has causally masked multi-head self-attention, a position-wise FFN, two residual additions, two normalization sites, and usually dropout. Every sublayer returns `[B,T,D]` so it can rejoin the residual stream.

**Build it out:** Attention mixes information across permitted token positions. The FFN applies the same `D→Dff→D` nonlinear map independently at each position. Residuals provide additive identity paths, normalization controls feature scale, and dropout regularizes training. Ordering may be post-norm or pre-norm.

**Layman's model:** First the class discusses relevant earlier notes; then every student thinks privately; both results are written as additions into the student's existing notebook.

**Trap / likely follow-up:** Attention is not the whole Transformer. Omitting the FFN, residuals, or normalization changes the architecture substantially.

---

## Q3. Why are residual connections important, and what shape invariant do they impose?

**Short answer — say this:** Residuals let a sublayer learn an update `F(x)` while preserving an identity path `x+F(x)`. The two terms must have the same shape, normally `[B,T,D]`.

**Build it out:** The direct additive route helps information and gradients move through depth. It does not freeze the original embedding; every layer can keep modifying the stream. Attention therefore needs its output projection back to `D`, and the FFN needs a down-projection from `Dff` to `D`.

**Layman's model:** The main highway continues while a service lane processes some traffic and merges its changes back.

**Desi recall:** If the Delhi–Jaipur service lane returns with the wrong road width, the merge fails—exactly like a residual shape error.

**Trap / likely follow-up:** “Residuals prevent information loss.” Too absolute. They provide a route that can preserve information; learned updates may still alter or cancel it.

---

## Q4. How does LayerNorm operate on `[B,T,D]`, and why not use BatchNorm here?

**Short answer — say this:** Standard language-model LayerNorm computes mean and variance across the final `D` features separately for each batch/token position, then applies learned per-feature gain and bias. Input and output remain `[B,T,D]`.

**Build it out:** `LN(x)=γ⊙(x−μ)/sqrt(σ²+eps)+β`. Its statistics do not depend on other examples in the batch, and the operation is the same in training and evaluation. This fits variable sequence/batch conditions better than batch-dependent normalization and avoids running-statistics behavior ([Layer Normalization](https://arxiv.org/abs/1607.06450), [PyTorch docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)).

**Layman's model:** Adjust each speaker's feature mix using that speaker's own average and spread—not the average loudness of everyone in the hall.

**Trap / likely follow-up:** LayerNorm does not normalize across token positions when `normalized_shape=D`.

---

## Q5. Compare post-norm and pre-norm Transformers.

**Short answer — say this:** Post-norm applies normalization after the residual addition, as in the original Transformer. Pre-norm normalizes before the attention or FFN and then adds the result to an unnormalized residual path.

**Build it out:** Post-norm: `u=LN(x+A(x))`. Pre-norm: `u=x+A(LN(x))`, ignoring dropout for brevity. Pre-norm creates a cleaner identity route and often eases deep optimization; Xiong et al. analyze better-behaved initialization gradients in their setting. That is not a universal quality guarantee ([Xiong et al.](https://proceedings.mlr.press/v119/xiong20b.html)).

**Layman's model:** Post-norm checks the merged traffic after the service lane. Pre-norm checks cars before they enter the service lane while leaving the main highway untouched.

**Trap / likely follow-up:** Pre-norm is an ordering decision. RMSNorm is a different normalization operation and belongs to Week 06.

---

## Q6. What does the FFN contribute if attention already mixed the context?

**Short answer — say this:** Attention moves and combines information across positions; the FFN performs a nonlinear feature transformation independently within each position.

**Build it out:** A vanilla FFN is `W2 activation(W1x+b1)+b2` with `[B,T,D]→[B,T,Dff]→[B,T,D]`. The same parameters are shared across positions. Ignoring biases, it has about `2D·Dff` parameters—often more than the attention projections when `Dff≈4D`.

**Layman's model:** After a society meeting shares facts, each family privately decides what those facts mean for its own house.

**Desi recall:** Discussion is attention; ghar jaake decision lena is the FFN.

**Trap / likely follow-up:** The FFN is position-wise, not sequence-wise. Token mixing already occurred in attention.

---

## Q7. What is the difference among `eval()`, `no_grad()`, and dropout behavior?

**Short answer — say this:** `eval()` changes module behavior such as dropout to inference mode. `no_grad()` disables gradient recording. They solve different problems and are commonly used together for deterministic inference.

**Build it out:** Running cached-vs-full parity in training mode can fail because separate calls sample different dropout masks. Conversely, `eval()` alone still builds autograd graphs unless gradient tracking is disabled. LayerNorm itself uses input statistics in both modes.

**Layman's model:** `eval()` tells the student “exam rules now”; `no_grad()` tells the clerk “do not keep correction paperwork.”

**Trap / likely follow-up:** `no_grad()` does not automatically turn dropout off.

---

## Q8. What is the LM head, and why should cross-entropy receive logits rather than probabilities?

**Short answer — say this:** The LM head linearly maps `[B,T,D]` to vocabulary logits `[B,T,V]`. Stable cross-entropy combines log-softmax and negative log-likelihood internally, so passing already-softmaxed probabilities is unnecessary and can reduce numerical stability.

**Build it out:** At inference, `softmax(logits)` creates a vocabulary distribution. At training, each allowed target position supplies an integer ID to compare against its `V` logits. Week 07 implements the exact reshape and loss call.

**Layman's model:** The LM head writes raw marks for every menu item; the loss machinery converts marks into a stable penalty for the observed answer.

**Trap / likely follow-up:** Logits need not be positive or sum to one.

---

## Q9. What is weight tying, and what does it save?

**Short answer — say this:** Weight tying reuses the input embedding matrix `[V,D]` as the transpose of the output vocabulary projection, avoiding a separate `D×V` matrix.

**Build it out:** It reduces parameters and connects input and output token representations. Dimensions must match, and the tying relationship must be recreated consistently when building the optimizer or loading checkpoints ([Press & Wolf](https://arxiv.org/abs/1608.05859)).

**Layman's model:** The same bilingual dictionary is used to look up a word on input and score candidate words on output.

**Trap / likely follow-up:** Tying is optional; it does not mean the input embedding vector already contains the final contextual meaning.

---

## Q10. When would you choose encoder-only, decoder-only, or encoder–decoder?

**Short answer — say this:** Choose encoder-only when each input position may use both directions and the output is a label or representation. Choose decoder-only for one-stream autoregressive continuation. Choose encoder–decoder when a complete source conditions a separately generated target.

**Build it out:** BERT-style encoders fit classification/extraction; GPT-style causal LMs fit completion/chat; T5-style encoder–decoders fit translation and structured source-to-target tasks. This is an inductive and interface fit, not an absolute capability boundary ([BERT](https://arxiv.org/abs/1810.04805), [T5](https://www.jmlr.org/papers/v21/20-074.html)).

**Layman's model:** Read the whole paper and label it; write one line at a time; or read one document fully and write another while consulting it.

**Desi recall:** Swiggy-review sentiment → encoder; chat continuation → decoder; Hindi-to-English translation → encoder–decoder.

**Trap / likely follow-up:** A decoder-only model can translate by placing source and target in one causal stream.

---

## Q11. Self-attention versus cross-attention: what changes in the tensors?

**Short answer — say this:** Self-attention projects Q/K/V from one sequence. Cross-attention uses decoder states for Q and encoder outputs for K/V.

**Build it out:** With decoder length `Td` and encoder length `Te`, cross-attention Q is `[B,H,Td,Dh]`, K/V are `[B,H,Te,Dh]`, scores are `[B,H,Td,Te]`, and output returns to the decoder length. Encoder K/V can often be reused across decoder steps.

**Layman's model:** Self-attention consults your current notebook; cross-attention writes while consulting a separate reference book.

**Trap / likely follow-up:** A standard GPT-style decoder-only block normally has no encoder cross-attention.

---

## Q12. Explain causal masks, padding masks, and loss masks without mixing them up.

**Short answer — say this:** A causal mask blocks future keys in attention. A key-padding mask blocks artificial PAD keys in attention. A loss mask or `ignore_index` removes selected target positions from grading.

**Build it out:** The first two modify attention logits before softmax and may be combined. The third acts on per-token loss and does not change read permissions. Padding side also affects position IDs and selection of the last real token.

**Layman's model:** Hide tomorrow's answer key, ignore empty bus seats during discussion, and do not grade blank rows.

**Desi recall:** Future answer sheet, empty bus seat, examiner's red pen—three different permissions.

**Trap / likely follow-up:** Masking PAD keys does not automatically zero outputs for padded query rows.

---

## Q13. Why is causal language-model training parallel while generation is sequential?

**Short answer — say this:** During training the entire correct sequence is known, so a triangular mask enforces causality while matrix operations compute all positions together. During generation, token `t+1` cannot be formed until token `t` has been selected and appended.

**Build it out:** Parallelism remains inside each generation step across batch, heads, and matrix dimensions. The dependency across unknown output positions is sequential. Teacher forcing uses true previous targets; generation uses the model's own prior choices.

**Layman's model:** Analyze a recorded cricket match in parallel; commentate a live match ball by ball.

**Trap / likely follow-up:** Causality does not imply a Python loop over training positions.

---

## Q14. Why are old K/V tensors valid in a KV cache?

**Short answer — say this:** In a causal model, appending future tokens cannot change an earlier position's hidden state at any layer. With fixed weights, positions, masks, and evaluation behavior, that earlier layer's K/V projections therefore remain unchanged.

**Build it out:** `k_i^(ℓ)=h_i^(ℓ−1)W_K^(ℓ)` and `v_i^(ℓ)=h_i^(ℓ−1)W_V^(ℓ)`. Since `h_i` can depend only on positions `≤i`, a new position `t>i` is outside its dependency set. Cache validity is layer-specific and contextual.

**Layman's model:** The already-written order slip stays valid because a later item cannot rewrite what the waiter heard earlier under the established order rules.

**Desi recall:** Add lassi to the dhaba slip; do not retake every cousin's dosa order.

**Trap / likely follow-up:** “Because the token ID is unchanged” is wrong. The cached K/V came from contextual hidden states, not the raw ID alone.

---

## Q15. What is computed and stored during one cached decode step?

**Short answer — say this:** At each layer, compute fresh Q/K/V for the new position, attend its Q over cached-plus-new K/V, produce the new hidden state, and append the new K/V to that layer's cache.

**Build it out:** Past Q is unnecessary because past outputs are not recomputed. A common cache tensor per layer is `[B,Hkv,Tcache,Dh]` for K and the same for V. The new token's hidden state changes as it moves through layers, so every layer produces its own new projections.

**Layman's model:** Each floor has its own filing cabinet. The new form receives a fresh label and contents at every floor before that floor stores its copy.

**Trap / likely follow-up:** There is not one global K/V cache shared across all layers.

---

## Q16. Derive KV-cache memory and do a worked estimate.

**Short answer — say this:** Cache bytes are approximately `2·L·B·T·Hkv·Dh·bytes_per_element`; the leading two is K and V.

**Build it out:** For `L=24`, `B=4`, `T=2048`, `Hkv=16`, `Dh=64`, and two-byte values, memory is `805,306,368` bytes or `768 MiB`. This excludes weights, workspace, and allocator overhead.

**Layman's model:** Count two ledgers per layer, entries per active table, lines per context, fields per head, and bytes per field.

**Trap / likely follow-up:** Do not multiply by both `D` and the number of heads when `D=H·Dh`; that double-counts.

---

## Q17. Explain prefill, decode, TTFT, TPOT, and throughput.

**Short answer — say this:** Prefill processes the prompt and builds the cache; decode extends it one output token at a time. TTFT measures request-to-first-token delay, TPOT/ITL measures later-token delay, and throughput measures total work served per time.

**Build it out:** Prompt length strongly affects prefill, but TTFT can also include queueing, transfer, scheduling, and first selection. Decode reads a growing cache and is sensitive to memory bandwidth and active batching. Throughput can improve while an individual request's latency worsens ([TensorRT-LLM metrics](https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html)).

**Layman's model:** First record the entire table's order; then add dishes one by one. Restaurant throughput and one family's waiting time are different metrics.

**Trap / likely follow-up:** TTFT is not “only prompt matrix multiplication,” and TPS is not a model-only constant.

---

## Q18. Does a KV cache make decoding constant-time?

**Short answer — say this:** No. It avoids recomputing old prefix representations, but each new query still attends over a cache whose sequence axis grows with context.

**Build it out:** For dense attention, one new query's attention work is linear in current prefix length. The new token still needs per-layer projections, attention, FFN, residuals, and normalization. Across many generated tokens, growing-prefix work accumulates.

**Layman's model:** Keeping the railway chart avoids rewriting it, but adding a passenger may still require scanning the existing chart.

**Trap / likely follow-up:** Lower recomputation is not the same as `O(1)` decode attention.

---

## Q19. How would you test a KV-cache implementation?

**Short answer — say this:** In evaluation mode, compare each incremental cached step's logits with the same position's full-prefix logits and assert close agreement.

**Build it out:** Use a tiny deterministic batch and fixed precision. Check cache lengths, per-layer shapes, append axis, head order, causal-mask size, and position offsets. Reuse no stale cache across changed prefixes. Compare several steps, because an off-by-one bug may pass the first step.

**Layman's model:** Recalculate a four-entry bill from scratch and compare it line by line with the running-total method.

**Desi recall:** Match the dhaba's final handwritten bill against every saved order-slip update.

**Trap / likely follow-up:** A generated string match is too weak; different logits can accidentally choose the same greedy token.

---

## Q20. Compare greedy, temperature, top-k, and top-p sampling.

**Short answer — say this:** Greedy takes argmax. Temperature rescales logits by `1/τ`. Top-k retains a fixed number of highest candidates. Top-p retains the smallest sorted set whose probability mass reaches `p`; sampling then renormalizes the retained set.

**Build it out:** Lower temperature sharpens and higher temperature flattens without changing finite-logit ranking. Top-k has fixed candidate count; top-p adapts to distribution shape. These controls change diversity, not knowledge or factuality ([Hugging Face generation strategies](https://huggingface.co/docs/transformers/generation_strategies)).

**Layman's model:** Always order the favourite; change adventurousness; keep only `k` dishes; or keep enough popular dishes to cover most demand.

**Trap / likely follow-up:** Implement temperature zero as greedy; never divide logits by zero.

---

## Q21. When would you use beam search instead of sampling?

**Short answer — say this:** Beam search keeps several high-scoring partial sequences and fits tasks where sequence likelihood and structured conditional output matter. Sampling fits open-ended diversity.

**Build it out:** Beam search costs memory/compute proportional to beam count and needs careful length/stopping normalization. It can produce conservative or repetitive text in open-ended chat. Sampling is stochastic and needs seed/configuration capture for reproducibility.

**Layman's model:** Beam search carries several complete route plans before choosing; sampling deliberately rolls among allowed next turns.

**Trap / likely follow-up:** Beam search does not guarantee the globally best sequence unless exhaustive conditions are met.

---

## Q22. Estimate vanilla Transformer parameters on a whiteboard.

**Short answer — say this:** Standard MHA is about `4D²`; a two-matrix FFN is about `2D·Dff`; embeddings are `V·D`; an untied LM head adds another `D·V`.

**Build it out:** Multiply the per-block sum by layer count, then add embedding/head and small normalization/bias terms. With `D=768,Dff=3072`, attention is `2.36M`, FFN `4.72M`, one block `7.08M`. State whether weights are tied and whether K/V heads or gated FFNs differ.

**Layman's model:** Price one repeated floor, multiply by floor count, then add the shared lobby and storage.

**Trap / likely follow-up:** Parameter count does not determine runtime; sequence length, batch, precision, kernels, and memory traffic matter.

---

## Q23. Explain Transformer compute and memory without saying only “attention is quadratic.”

**Short answer — say this:** Projections are about `O(BTD²)`, full attention pair work is `O(BT²D)`, and the vanilla FFN is `O(BTDDff)`. Memory also includes weights, activations, training state, temporaries, and inference KV cache.

**Build it out:** The conceptual score tensor is `[B,H,T,T]`. Exact fused kernels can reduce materialization and memory traffic without removing dense pairwise arithmetic. Training activations/optimizer state and inference cache scale differently, so name the workload before naming the bottleneck.

**Layman's model:** Venue capacity, guest-to-seat comparisons, food preparation, and transport storage are separate wedding costs.

**Desi recall:** “Shaadi expensive hai” is not a diagnosis; identify whether venue, catering, transport, or guest list is dominant.

**Trap / likely follow-up:** Quadratic attention does not imply total runtime is always attention-dominated; short sequences may be projection/FFN heavy.

---

## Q24. A model trains well but generation is nonsense. How do you debug it?

**Short answer — say this:** First test for future leakage, shifted-target errors, train/eval mismatch, wrong final-token selection, position/cache offsets, and tokenizer/checkpoint mismatch.

**Build it out:** Use a tiny deterministic sequence. Verify causal and padding mask semantics, logits `[B,T,V]`, target shift, PAD loss masking, EOS/stopping, and greedy output without cache. Then compare cached versus full-prefix logits. Overfit one tiny batch only in Week 07's training workflow; if loss collapses suspiciously fast, assume leakage until disproved.

**Layman's model:** If practice answers look perfect but the live exam fails, check whether the answer key was visible during practice and whether the final answer sheet uses the same numbering system.

**Trap / likely follow-up:** Lower temperature cannot repair a broken causal mask, tokenizer mismatch, or stale cache.

---

## Rapid-recall table

| Cue | One-line answer | Production check |
|---|---|---|
| residual | `x+F(x)`, same `[B,T,D]` contract | output/down-projection shape |
| LayerNorm | normalize features within each token | final axis and `eps` |
| pre/post-norm | norm before/after residual sublayer | state exact equation |
| FFN | nonlinear `D→Dff→D` per position | same weights across tokens |
| LM head | `[B,T,D]→[B,T,V]` logits | do not softmax before CE |
| family | bidirectional / causal / source-conditioned | match information flow to task |
| masks | future reads / PAD reads / loss grading | do not reuse one name for all |
| teacher forcing | known targets, causal parallel forward | no future access |
| KV cache | per-layer past K/V reuse | full-prefix logit parity |
| cache bytes | `2LBTHkvDh·bytes` | no head-width double count |
| prefill/decode | build cache / extend one token | report TTFT and TPOT |
| decoding | logits manipulation and selection | record full generation config |
| memory | weights ≠ activations ≠ cache | measure the owning workload |

## Whiteboard and coding drills

1. Draw pre-norm and post-norm equations without looking.
2. Trace `[2,16,768]` through an FFN with `Dff=3072` and back.
3. Draw cross-attention shapes for `Td=6`, `Te=20`, `H=8`, `Dh=64`.
4. Construct causal, key-padding, and loss masks for two unequal sequences.
5. Compute cache MiB for a stated `L,B,T,Hkv,Dh,dtype`.
6. Design a cached-versus-full logit parity test that catches position off-by-one errors.
7. Estimate parameters for a 12-layer vanilla model with tied and untied LM heads.
8. Given a latency regression, separate TTFT, TPOT, queue time, and throughput evidence.
9. Explain why the same greedy output does not prove cache correctness.
10. Diagnose “training loss is almost zero immediately, generation is terrible.”

## Final interview rule

Do not answer “Transformers use attention.” Answer:

> **What moves across tokens, what computes within a token, what shape must survive, what information is forbidden, what is reused during decode, what it costs, and how you would prove correctness.**

[Previous: Self-attention interview guide](../04-self-attention-from-scratch/self-attention-from-scratch-interview-qna.md) · [Module guide](README.md) · [Notes](transformers-end-to-end-notes.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)
